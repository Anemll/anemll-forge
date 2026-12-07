"""Continuous batching scheduler and concurrent OpenAI HTTP handler (Phase 1A / 1B / 2 / 3).

Supports up to `max_batch` (default 2, up to 4) concurrent clients with:
- Dynamic join / leave at every cycle (no global `engine.lock` blocking HTTP handlers).
- Prefix-cache-aware slot acquisition and warm idle slot retention across multi-turn chats.
- Chunked prefill interleaving so a joining long prompt never stalls active decoding clients.
- Seamless single-client fast path when `active_decoding == 1`, and pluggable `batch_backend`
  (Step 1B GPU-mixer + ANE-FFN, Phase 2 TP2, Phase 3 ANE-only) when `active_decoding >= 2`.
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler
from typing import Any

import numpy as np

from batch_state import SlotPool, SlotState


@dataclass
class BatchRequest:
    rid: str
    created: int
    ids: list[int]
    max_tokens: int
    temp: float
    top_p: float
    top_k: int
    stop: list[str]
    seed: int | None
    presence: float
    dry: float | None
    think_budget: int
    min_p: float
    thinking: bool
    tools: Any
    stream: bool
    include_usage: bool
    is_summary: bool = False

    # Coordination with HTTP handler thread
    events: queue.Queue = field(default_factory=queue.Queue)
    cancel_event: threading.Event = field(default_factory=threading.Event)

    # Lifecycle & prefill state (owned exclusively by scheduler thread once admitted)
    slot_id: int = -1
    t_enqueued: float = field(default_factory=time.perf_counter)
    t_admitted: float = 0.0
    t_prefill_start: float = 0.0
    t_decode_start: float = 0.0
    prefill_initialized: bool = False
    prefill_cursor: int = 0
    prefill_reused: int = 0
    prefill_cold: bool = False
    prefill_cuts: list = field(default_factory=list)
    prefill_done_cuts: set = field(default_factory=set)
    prefill_ingest: Any = None
    prefill_slice: dict | None = None
    last_logits: Any = None

    # Decode & sampling state (owned exclusively by scheduler thread)
    rng: Any = None
    seen: Any = None
    samp: tuple = ()
    dry_cfg: tuple = ()
    out: list[int] = field(default_factory=list)
    text: str = ""
    detok: Any = None
    stop_w: int = 0
    finish: str = "length"
    stopped: bool = False
    done: bool = False
    anchor: int = -1
    cycles: int = 0
    acc_hist: list[int] = field(default_factory=lambda: [0] * 8)
    tm: dict[str, float] = field(default_factory=lambda: dict.fromkeys(("draft", "verify", "sample", "ctx", "host"), 0.0))
    think_forced: int = 0
    think_n: int | None = None
    loop: int = 0
    next_check: int = 64


class BatchScheduler:
    """Single-threaded engine driver serving up to `max_batch` concurrent client slots."""

    def __init__(
        self,
        engine: Any,
        server_mod: Any,
        max_batch: int = 2,
        kv_pool_tokens: int | None = None,
        slot_max_ctx: int | None = None,
        prefill_chunk: int = 1024,
        decode_steps_per_prefill: int = 3,
        prefill_duty: float = 0.4,
        batch_backend: Any = None,
        batch_drafter: Any = None,
        log=None,
    ):
        self.engine = engine
        self.S = server_mod
        self.log = log or getattr(server_mod, "log", print)
        self.pool = SlotPool(
            engine,
            max_batch=max_batch,
            kv_pool_tokens=kv_pool_tokens,
            slot_max_ctx=slot_max_ctx,
            log=self.log,
        )
        self.prefill_chunk = max(64, int(prefill_chunk))
        self.decode_steps_per_prefill = max(1, int(decode_steps_per_prefill))
        self.prefill_duty = min(1.0, max(0.05, float(prefill_duty)))
        self._pf_slice_enabled = os.environ.get("TP2_PF_SLICE", "1") != "0"
        self._pf_slice_layers_1k = max(4, min(64, int(os.environ.get("TP2_PF_SLICE_LAYERS_1K", "16"))))
        self._pf_slice_layers_2k = max(4, min(64, int(os.environ.get("TP2_PF_SLICE_LAYERS_2K", "8"))))
        self._dec_since_prefill = self.decode_steps_per_prefill
        self._prefill_not_before = 0.0
        self.batch_backend = batch_backend
        self.batch_drafter = batch_drafter

        self._q_lock = threading.Lock()
        self._q_cv = threading.Condition(self._q_lock)
        self._pending: list[BatchRequest] = []
        self._render_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        # Aggregate telemetry for /health
        self.total_requests = 0
        self.total_batch_cycles = 0
        self.total_single_cycles = 0
        self.last_batch_size = 0
        self.total_decode_tokens = 0
        self._agg_samples: deque[tuple[float, int]] = deque()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="batch-scheduler", daemon=True)
        self._thread.start()
        backend_name = type(self.batch_backend).__name__ if self.batch_backend is not None else "interleaved"
        self.log(
            f"[batch] scheduler started: max_batch={self.pool.max_batch}, backend={backend_name}, "
            f"kv_pool={self.pool.kv_pool_tokens}, slot_max_ctx={self.pool.slot_max_ctx}, "
            f"prefill_chunk={self.prefill_chunk}"
        )

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        with self._q_cv:
            self._q_cv.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def render_prompt(self, messages, tools, kw) -> list[int]:
        """Thread-safe prompt rendering using the engine's tokenizer (without mutating model state)."""
        with self._render_lock:
            return self.S.Engine.render(self.engine, messages, tools, kw)

    def submit(self, req: BatchRequest) -> None:
        with self._q_cv:
            self._pending.append(req)
            self.total_requests += 1
            self._q_cv.notify_all()

    def status(self) -> dict:
        with self._q_lock:
            queued = len(self._pending)
        st = self.pool.status()
        st.update({
            "backend": type(self.batch_backend).__name__ if self.batch_backend is not None else "interleaved",
            "queued": queued,
            "prefill_chunk": self.prefill_chunk,
            "decode_steps_per_prefill": self.decode_steps_per_prefill,
            "prefill_duty": self.prefill_duty,
            "total_requests": self.total_requests,
            "batch_cycles": self.total_batch_cycles,
            "single_cycles": self.total_single_cycles,
            "last_batch_size": self.last_batch_size,
        })
        return st

    # ---- Scheduler main loop ----
    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            did_work = self.step_once()
            if not did_work:
                with self._q_cv:
                    if not self._pending and not self.pool.active_slots() and not self._stop_event.is_set():
                        self._q_cv.wait(timeout=0.05)

    def _estimate_prefill_remaining(self, slot: SlotState) -> int:
        req = slot.request
        if req is None:
            return 0
        if req.prefill_initialized:
            return max(0, len(req.ids) - req.prefill_cursor)
        ids_p = req.ids
        reusable = 0
        for cand in self.pool.slots:
            if not cand.initialized:
                continue
            if cand is slot and len(cand.fed) > reusable and len(ids_p) > len(cand.fed) and ids_p[: len(cand.fed)] == cand.fed:
                reusable = len(cand.fed)
            for sk in ("system", "sys_static", "sysk"):
                ds = cand.snaps.get(sk)
                if ds and "ids" in ds:
                    ns = len(ds["ids"])
                    if ns > reusable and len(ids_p) > ns and ids_p[:ns] == ds["ids"]:
                        reusable = ns
        return max(0, len(ids_p) - reusable)

    def _pick_prefill_slot(self, prefilling: list[SlotState]) -> tuple[SlotState, int]:
        """Pick next prefilling slot without slot-ID starvation:
        1. Tiny continuations / cache-hits (rem_tok <= 128) go immediately (smallest rem, then FIFO).
        2. Short prompts / tool-result continuations (rem_tok <= 1024, <1s) jump ahead of multi-k cold
           prefills (strict FIFO within tier) so short turns enter batched decode in <1s instead of
           stalling 60s behind a 63k cold prefill.
        3. Long prefills (> 1024 tok): strict FIFO by request arrival (`t_enqueued`) so newer Slot 0/1
           turns never starve Slot 2/3.
        """
        scored = [(self._estimate_prefill_remaining(s), s.request.t_enqueued, s.slot_id, s) for s in prefilling]
        # 1. Tiny (<=128) and short (<=512, never touch x512!) fast-join continuations always go first
        tiny = [x for x in scored if x[0] <= 128 and x[3].request.prefill_slice is None]
        if tiny:
            tiny.sort(key=lambda x: (x[0], x[1], x[2]))
            return tiny[0][3], tiny[0][0]
        short_fast = [x for x in scored if x[0] <= 512 and x[3].request.prefill_slice is None]
        if short_fast:
            short_fast.sort(key=lambda x: (x[1], x[2]))
            return short_fast[0][3], short_fast[0][0]
        # 2. If any slot holds an in-progress layer-sliced pf2048 chunk in x512, finish its slices before
        #    allowing another >512-tok prefill to touch x512!
        sliced = [x for x in scored if x[3].request.prefill_slice is not None]
        if sliced:
            return sliced[0][3], sliced[0][0]
        short = [x for x in scored if x[0] <= 1024]
        if short:
            short.sort(key=lambda x: (x[1], x[2]))
            return short[0][3], short[0][0]
        scored.sort(key=lambda x: (x[1], x[2]))
        return scored[0][3], scored[0][0]

    def step_once(self) -> bool:
        """Execute one scheduling quantum: cancel check -> admit -> prefill chunk -> decode step.
        Returns True if any work was performed (exposed for deterministic unit testing)."""
        # 1. Reap cancelled requests from queue and active slots
        self._reap_cancelled()

        # 2. Admit queued requests into available slots
        admitted = self._admit_pending()

        active = self.pool.active_slots()
        if not active:
            self.engine.decode_live = None
            self._agg_samples.clear()
            return admitted > 0

        prefilling = [s for s in active if s.state == "prefilling"]
        decoding = [s for s in active if s.state == "decoding"]
        had_decoding_before = bool(decoding)

        # 3. Advance prefill:
        #    - When slots are already decoding, advance at most ONE chunk (prefill_chunk) so active
        #      decoders never stall behind a long prompt.
        #    - When NO slots were decoding yet (cold wave / burst arrival), coalesce any ready short
        #      prompts (<= prefill_chunk) before entering decode so all arriving clients join the first
        #      batched decode cycle together with zero single-client stagger or flush overhead.
        if prefilling:
            if had_decoding_before:
                slot, rem_tok = self._pick_prefill_slot(prefilling)
                # Run a prefill chunk immediately for tiny continuations (<=128 tok); otherwise pace by
                # both `decode_steps_per_prefill` AND fair wall-time `prefill_duty` scaled by (n_pf, n_dec):
                #   1pf/3dec -> 0.20 (80% decode, 1024-tok ~0.9s chunks so 3 decoders stay smooth!)
                #   1pf/2dec -> 0.25 (75% decode, 1024-tok chunks)
                #   1pf/1dec -> 0.40 (60% decode), 2pf/2dec -> 0.40
                #   2pf/1dec -> 0.57, 3pf/1dec -> 0.67 (2048-tok NP8=4/D=2 chunks for peak prefill)
                n_pf, n_dec = len(prefilling), len(decoding)
                if self.prefill_duty < 1.0:
                    eff_duty = max(0.20, min(0.70, n_pf / (n_pf + 1.5 * n_dec)))
                else:
                    eff_duty = 1.0
                now_pf = time.perf_counter()
                time_ok = eff_duty >= 1.0 or now_pf >= self._prefill_not_before
                fast_join_lim = 512 if self.prefill_chunk >= 1024 else 128
                if (self._dec_since_prefill >= self.decode_steps_per_prefill and time_ok) or rem_tok <= fast_join_lim:
                    self._dec_since_prefill = 0
                    t_pf0 = time.perf_counter()
                    step_chunk = self.prefill_chunk
                    pf_layer_step = 0
                    if step_chunk >= 1024:
                        if n_dec >= 2 or n_pf == 1:
                            step_chunk = 1024
                            pf_layer_step = self._pf_slice_layers_1k
                        else:
                            step_chunk = max(step_chunk, 2048)
                            pf_layer_step = self._pf_slice_layers_2k
                    try:
                        self._step_prefill(slot, slot.request, step_chunk, layer_step=pf_layer_step)
                    except Exception as exc:  # noqa: BLE001
                        slot.request.prefill_slice = None
                        self._fail_slot(slot, f"prefill error: {type(exc).__name__}: {exc}")
                    dt_pf = time.perf_counter() - t_pf0
                    if eff_duty < 1.0 and rem_tok > fast_join_lim:
                        dec_budget = min(dt_pf * (1.0 - eff_duty) / eff_duty, 8.0)
                        self._prefill_not_before = time.perf_counter() + dec_budget
            else:
                prefilled_slots = 0
                uncontended_chunk = max(self.prefill_chunk, 4096)
                while prefilling and prefilled_slots < self.pool.max_batch:
                    slot, rem_u = self._pick_prefill_slot(prefilling)
                    # First slot in an empty-decode wave runs at peak 4096-tok (2xT2048) chunks so /health
                    # stays live, cancellations reap promptly, and tiny continuations can join within ~3s;
                    # additional burst-arrival slots coalesce only if their prompt fits within one prefill_chunk.
                    if prefilled_slots > 0 and rem_u > self.prefill_chunk:
                        break
                    try:
                        self._step_prefill(slot, slot.request, uncontended_chunk if rem_u > uncontended_chunk else None, layer_step=0)
                    except Exception as exc:  # noqa: BLE001
                        slot.request.prefill_slice = None
                        self._fail_slot(slot, f"prefill error: {type(exc).__name__}: {exc}")
                    prefilled_slots += 1
                    # If the primary slot still needs more prefill chunks, yield to outer loop so
                    # /health, cancels, pending admissions, and tiny continuations run between 4k chunks.
                    if slot.state == "prefilling":
                        break
                    # Pick up sibling requests that arrived over HTTP during this slot's prefill
                    self._admit_pending()
                    prefilling = [s for s in self.pool.active_slots() if s.state == "prefilling"]
        else:
            self._dec_since_prefill = self.decode_steps_per_prefill
            self._prefill_not_before = 0.0

        # Refresh decoding list (prefilling slots may have just transitioned to decoding)
        decoding = [s for s in self.pool.active_slots() if s.state == "decoding"]
        if not decoding:
            return True

        # 4. Run one decode cycle across all currently decoding slots
        use_batch = self.batch_backend is not None and (
            len(decoding) >= 2 or getattr(self.batch_backend, "handle_single", False)
        )
        if use_batch:
            try:
                self._step_decode_batch(decoding)
            except Exception as exc:  # noqa: BLE001
                if getattr(self.batch_backend, "handle_single", False):
                    raise
                self.log(f"[batch] batched decode error ({type(exc).__name__}: {exc}); falling back to interleaved")
                for slot in list(decoding):
                    if slot.state == "decoding":
                        self._step_decode_single_safe(slot)
        else:
            for slot in list(decoding):
                if slot.state == "decoding":
                    self._step_decode_single_safe(slot)

        if any(s.state == "prefilling" for s in self.pool.active_slots()):
            self._dec_since_prefill += 1
        else:
            self._dec_since_prefill = self.decode_steps_per_prefill
            self._prefill_not_before = 0.0

        self._update_live_health()
        return True

    def _reap_cancelled(self) -> None:
        with self._q_lock:
            kept = []
            for req in self._pending:
                if req.cancel_event.is_set():
                    req.finish = "stop"
                    req.stopped = True
                    req.done = True
                    req.events.put(("done", self._build_result(req)))
                else:
                    kept.append(req)
            self._pending = kept

        for slot in self.pool.active_slots():
            req = slot.request
            if req is not None and req.cancel_event.is_set():
                mid_slice = req.prefill_slice is not None
                req.prefill_slice = None
                req.finish = "stop"
                req.stopped = True
                # If cancelled mid-layer-slice, layers 0..layer_cursor-1 advanced GDN while remaining layers
                # did not, so drop KV/GDN cache rather than retaining partial-layer state.
                self._finish_slot(slot, keep_cache=not mid_slice)

    def _admit_pending(self) -> int:
        admitted = 0
        with self._q_lock:
            pending_snapshot = list(self._pending)
        if not pending_snapshot:
            return 0

        room_pad = 192 if getattr(self.engine, "v8", None) is not None else (8 if self.engine.drafter is not None else 1)
        for req in pending_snapshot:
            if req.cancel_event.is_set():
                continue
            need_initial = len(req.ids) + room_pad
            if need_initial > self.pool.slot_max_ctx:
                with self._q_lock:
                    if req in self._pending:
                        self._pending.remove(req)
                req.events.put(("error", f"prompt ({len(req.ids)} tok) exceeds slot_max_ctx ({self.pool.slot_max_ctx})"))
                continue
            slot = self.pool.acquire(req.ids, need_initial)
            if slot is None:
                # Wait until an active slot completes or frees KV budget
                break
            with self._q_lock:
                if req in self._pending:
                    self._pending.remove(req)
            slot.request = req
            req.slot_id = slot.slot_id
            req.t_admitted = time.perf_counter()
            admitted += 1
        return admitted

    # ---- Chunked Prefill ----
    def _sync_slot_to_bridge(self, slot: SlotState) -> None:
        if self.batch_backend is not None and hasattr(self.batch_backend, "sync_slot_to_bridge"):
            self.batch_backend.sync_slot_to_bridge(slot)
            if self.pool.active_slot is slot:
                self.engine.model.pending = slot.pending

    _SYS_DYNAMIC_MARKERS = (
        "<cwd>",
        "<date>",
        "<current_date>",
        "<env>",
        "Current date:",
        "Current date and time:",
        "Current time:",
        "Current working directory:",
        "Today's date:",
        "\nDate:",
        "\nWorking directory:",
        "\n<env>",
        "\nSession ",
    )

    def _find_static_sys_cut(self, ids: list[int], sys_cut: int) -> int:
        """Find token boundary right before dynamic date/cwd/env lines inside ids[:sys_cut] so multiple
        sessions with different timestamps or working directories share the static system prefix."""
        if sys_cut < 512:
            return 0
        tok = getattr(self.engine, "tok", None)
        if tok is None or not hasattr(tok, "decode"):
            return 0
        win_start = max(0, sys_cut - 4096)
        try:
            tail = tok.decode(ids[win_start:sys_cut], skip_special_tokens=False)
        except Exception:
            return 0
        pos_char = -1
        for m in self._SYS_DYNAMIC_MARKERS:
            idx = tail.find(m)
            if idx > 0 and (pos_char < 0 or idx < pos_char):
                pos_char = idx
        if pos_char <= 0:
            return 0
        # Snap to preceding newline if one immediately precedes the marker
        if pos_char > 0 and tail[pos_char - 1] == "\n":
            pos_char -= 1
        target_prefix = tail[:pos_char]
        lo, hi = win_start, sys_cut
        while lo < hi:
            mid = (lo + hi + 1) // 2
            try:
                s = tok.decode(ids[win_start:mid], skip_special_tokens=False)
            except Exception:
                return 0
            if len(s) <= len(target_prefix) and target_prefix.startswith(s):
                lo = mid
            else:
                hi = mid - 1
        return lo if 256 <= lo <= sys_cut - 8 else 0

    def _try_clone_system_snapshot(self, slot: SlotState, ids: list[int]) -> tuple[int, str] | None:
        """Clone a matching 'system'/'sys_static'/'sysk' snapshot + KV rows from another warm slot into `slot`."""
        eng = self.engine
        is_tp2_local = bool(getattr(eng.model, "is_tp2_only", False) and getattr(eng.model, "has_multi_slot", False))
        if not is_tp2_local and not hasattr(eng, "_kv_rows"):
            return None
        best_donor: SlotState | None = None
        best_snap: dict | None = None
        best_key: str = "system"
        best_n = 0
        for donor in self.pool.slots:
            if donor is slot or not donor.initialized or not donor.snaps:
                continue
            for sk in ("system", "sys_static", "sysk"):
                ds = donor.snaps.get(sk)
                if not ds or "ids" not in ds:
                    continue
                ns = len(ds["ids"])
                if ns <= best_n or len(ids) <= ns or ids[:ns] != ds["ids"]:
                    continue
                if "kv" not in ds and (len(donor.fed) < ns or donor.fed[:ns] != ds["ids"]):
                    continue
                best_donor, best_snap, best_key, best_n = donor, ds, sk, ns
        if best_donor is None or best_snap is None:
            return None
        # Fast path for 2-Mac TP2 multi-slot: local GPU clone of KV[0..ns) + local GDN + drafter ring!
        saved_positions = getattr(eng.model, "_tp2_sys_positions", None)
        if saved_positions is None:
            p0_saved = int(getattr(eng.model, "_tp2_sys_pos", 0))
            saved_positions = [p0_saved] if p0_saved > 0 else []
        if (
            getattr(eng.model, "is_tp2_only", False)
            and getattr(eng.model, "has_multi_slot", False)
            and best_snap.get("tp2_sys_saved")
            and best_n in saved_positions
        ):
            try:
                self._sync_slot_to_bridge(best_donor)
                need_ctx = len(ids) + 192
                rung = max(int(slot.allocated_ctx or 0), self.pool._rung_for(need_ctx) or need_ctx)
                dst_lmax, dt_ms = eng.model.tp2_clone_slot(
                    best_donor.slot_id, slot.slot_id, best_n, need_ctx=rung, use_sys=True
                )
                slot.ctx = dst_lmax
                slot.allocated_ctx = dst_lmax
                self.pool.activate(slot)
                eng.model.Lmax = dst_lmax
                eng.model.ctx = dst_lmax
                eng.model.pos = best_n
                eng.model.hi = best_n
                eng.model.pending = 0
                eng.fed = list(ids[:best_n])
                eng.snaps[best_key] = dict(best_snap)
                if "dr" in best_snap and hasattr(eng, "_ring_restore"):
                    eng._ring_restore(best_snap["dr"])
                tp2 = getattr(eng, "tp2", None)
                if tp2 is not None:
                    tp2._deferred_commit = None
                    tp2._gpu_draft_pos = best_n
                    tp2._gpu_ring_gen = tp2._d_ring_gen
                self.pool._save_active()
                self.log(
                    f"[batch] slot {slot.slot_id}: TP2 local cloned '{best_key}' ({best_n} tok) "
                    f"from slot {best_donor.slot_id} in {dt_ms:.1f} ms"
                )
                return best_n, f"shared '{best_key}' TP2 (slot {best_donor.slot_id})"
            except Exception as exc:  # noqa: BLE001
                self.pool.activate(slot)
                self.log(f"[batch] slot {slot.slot_id}: TP2 '{best_key}' clone failed ({type(exc).__name__}: {exc}); fallback")
        t0 = time.perf_counter()
        try:
            if "kv" in best_snap:
                kv_copy = best_snap["kv"]
            else:
                self.pool.activate(best_donor)
                kv_copy = eng._kv_rows(best_n)
                self.pool.activate(slot)
            if not kv_copy:
                return None
            donor_snap = {**best_snap, "kv": kv_copy}
            eng._restore(donor_snap)
            if len(eng.fed) != best_n:
                return None
            dt_ms = 1e3 * (time.perf_counter() - t0)
            self.log(
                f"[batch] slot {slot.slot_id}: cloned 'system' ({best_n} tok) from slot {best_donor.slot_id} in {dt_ms:.0f} ms"
            )
            return best_n, f"shared 'system' (slot {best_donor.slot_id})"
        except Exception as exc:  # noqa: BLE001
            self.pool.activate(slot)
            self.log(f"[batch] slot {slot.slot_id}: shared 'system' clone failed ({type(exc).__name__}: {exc}); cold start")
            return None

    def _init_slot_prefill(self, slot: SlotState, req: BatchRequest) -> None:
        eng = self.engine
        self._sync_slot_to_bridge(slot)
        self.pool.activate(slot)
        ids = req.ids
        n = len(eng.fed)

        best = max(
            (s_ for s_ in eng.snaps.values() if len(ids) > len(s_["ids"]) and ids[: len(s_["ids"])] == s_["ids"]),
            key=lambda s_: len(s_["ids"]),
            default=None,
        )
        key = next((k for k, v in eng.snaps.items() if v is best), None)
        if (
            key != "sysk"
            and hasattr(eng, "_save_sysk")
            and not (getattr(eng.model, "is_tp2_only", False) and getattr(eng.model, "has_multi_slot", False))
        ):
            eng._save_sysk(ids)

        cold = False
        if n and len(ids) > n and ids[:n] == eng.fed and (best is None or n >= len(best["ids"])):
            reused, how = n, "continue"
        elif best is not None:
            eng._restore(best)
            reused, how = len(eng.fed), f"restore '{key}'"
            if self.batch_drafter is not None:
                self.batch_drafter.rewind_slot(slot.slot_id, reused)
        else:
            # Cross-slot 'system' prefix sharing: if another warm slot already holds a matching
            # 'system'/'sysk' snapshot + KV rows, clone it into this slot (~40 ms) instead of cold prefill.
            shared = self._try_clone_system_snapshot(slot, ids)
            if shared is not None:
                reused, how = shared
                if self.batch_drafter is not None:
                    self.batch_drafter.reset_slot(slot.slot_id)
            else:
                eng.model.reset()
                if eng.drafter is not None:
                    eng.drafter.reset()
                if self.batch_drafter is not None:
                    self.batch_drafter.reset_slot(slot.slot_id)
                eng.fed, reused, how, cold = [], 0, "cold", True
                if hasattr(eng, "_cold_scrub"):
                    eng._cold_scrub()

        if getattr(eng, "v8", None) is not None:
            eng.v8.rewind(reused)

        req.t_prefill_start = time.perf_counter()
        req.prefill_reused = reused
        req.prefill_cursor = reused
        req.prefill_cold = cold

        turn_cut = max((i for i, t in enumerate(ids) if t == eng.im_start), default=0)
        h = eng.user_hdr
        sys_cut = next((i for i in range(len(ids) - len(h) + 1) if ids[i : i + len(h)] == h), 0)
        cuts = []
        if not req.is_summary:
            static_cut = self._find_static_sys_cut(ids, sys_cut) if sys_cut > reused else 0
            if static_cut > reused and ("sys_static" not in eng.snaps or eng.snaps["sys_static"]["ids"] != ids[:static_cut]):
                cuts.append((static_cut, "sys_static"))
            if sys_cut > reused and ("system" not in eng.snaps or eng.snaps["system"]["ids"] != ids[:sys_cut]):
                cuts.append((sys_cut, "system"))
            if turn_cut > reused:
                cuts.append((turn_cut, "turn"))
        req.prefill_cuts = sorted(cuts)
        req.prefill_done_cuts = set()
        if eng.drafter is not None:
            ends = [c for c, _ in cuts] + [c // 128 * 128 for c, _ in cuts if c >= 128] + [len(ids)]
            base_ingest = (
                self.S.DraftIngestWindows(eng.drafter, ends)
                if hasattr(self.S, "DraftIngestWindows") and os.environ.get("DRAFT_INGEST", "window") != "all"
                else eng.drafter.add_context
            )
            if self.batch_drafter is not None:
                sid_cap = slot.slot_id
                bd_cap = self.batch_drafter

                class _DualIngest:
                    def __call__(self, feats, pos, **kw):
                        bd_cap.queue_context(sid_cap, feats, pos)
                        return base_ingest(feats, pos, **kw)

                    def wants(self, a, n):
                        return base_ingest.wants(a, n) if hasattr(base_ingest, "wants") else True

                req.prefill_ingest = _DualIngest()
            else:
                req.prefill_ingest = base_ingest
        else:
            req.prefill_ingest = None
        req.prefill_initialized = True
        self.log(
            f"[batch] slot {slot.slot_id} req {req.rid[:14]}: prompt {len(ids)} tok | "
            f"cache {how} (reused {reused}) | prefilling {len(ids) - reused} tok"
        )

    def _record_prefill_cut_snapshots(self, slot: SlotState, req: BatchRequest, cut_pos: int) -> None:
        eng = self.engine
        ids = req.ids
        for c, k in req.prefill_cuts:
            if c == cut_pos and k != "turn" and k not in req.prefill_done_cuts:
                eng._snapshot(k, ids[:c])
                if (
                    k in ("system", "sys_static")
                    and getattr(eng.model, "is_tp2_only", False)
                    and getattr(eng.model, "has_multi_slot", False)
                    and c >= 256
                ):
                    eng.model.tp2_save_sys(slot.slot_id, c)
                    eng.model._tp2_sys_pos = c
                    hist = list(getattr(eng.model, "_tp2_sys_positions", []))
                    if c in hist:
                        hist.remove(c)
                    hist.append(c)
                    eng.model._tp2_sys_positions = hist[-8:]
                    if k in eng.snaps:
                        eng.snaps[k]["tp2_sys_saved"] = True
                req.prefill_done_cuts.add(k)

    def _step_prefill(self, slot: SlotState, req: BatchRequest, chunk_limit: int | None, layer_step: int = 0) -> None:
        eng = self.engine
        self.pool.activate(slot)
        if not req.prefill_initialized:
            self._init_slot_prefill(slot, req)

        ids = req.ids
        end = len(ids)
        i = req.prefill_cursor
        if i >= end and req.prefill_slice is None:
            self._complete_prefill(slot, req)
            return

        # Fast path: Layer-sliced TP2_OP_PREFILL2048 so active decoders interleave every ~275 ms with 0 throughput loss!
        mb = eng.model
        can_slice = (
            self._pf_slice_enabled
            and getattr(mb, "is_tp2_only", False)
            and hasattr(mb, "feed_pf2048_slice")
            and bool(getattr(getattr(mb, "cli", None), "has_pf2048", False))
            and os.environ.get("TP2_PF2048", "1") == "1"
        )
        if req.prefill_slice is not None:
            sl = req.prefill_slice
            l0 = int(sl["layer_cursor"])
            step_use = int(layer_step) if (layer_step and 0 < layer_step < 64) else 64
            l1 = min(64, l0 + step_use)
            lg, ms = mb.feed_pf2048_slice(
                sl["ids_chunk"],
                layer_start=l0,
                layer_end=l1,
                on_features=req.prefill_ingest,
                logits=bool(sl["is_final"]),
            )
            sl["layer_cursor"] = l1
            sl["ms_acc"] += ms
            sl["n_slices"] += 1
            if l1 >= 64:
                if lg is not None:
                    req.last_logits = lg
                eng.fed.extend(sl["ids_chunk"])
                i = sl["end_pos"]
                req.prefill_cursor = i
                req.prefill_slice = None
                if sl["ms_acc"] > 0:
                    nv = len(sl["ids_chunk"])
                    self.log(
                        f"tp2_pf: {nv} tok (1xT2048 sliced {sl['n_slices']}xL) in {sl['ms_acc']:.0f} ms "
                        f"({nv * 1000.0 / max(sl['ms_acc'], 1e-3):.0f} tok/s)"
                    )
                if sl["cut_at_end"]:
                    self._record_prefill_cut_snapshots(slot, req, i)
            self.pool._save_active()
            if req.prefill_slice is None and req.prefill_cursor >= end:
                self._complete_prefill(slot, req)
            return

        target_end = end if chunk_limit is None else min(end, i + chunk_limit)
        if can_slice and layer_step and 0 < layer_step < 64:
            next_cut = next((c for c, k in req.prefill_cuts if k != "turn" and k not in req.prefill_done_cuts and i < c <= target_end), None)
            j = min(target_end, next_cut) if next_cut is not None else target_end
            nv = j - i
            np8 = (nv + 511) // 512
            if nv > 768 and nv <= 4096 and mb.pos + np8 * 512 <= getattr(mb, "Lmax", 0):
                ids_chunk = ids[i:j]
                is_final = (j == end)
                l1 = min(64, int(layer_step))
                lg, ms = mb.feed_pf2048_slice(
                    ids_chunk,
                    layer_start=0,
                    layer_end=l1,
                    on_features=req.prefill_ingest,
                    logits=is_final,
                )
                if l1 >= 64:
                    if lg is not None:
                        req.last_logits = lg
                    eng.fed.extend(ids_chunk)
                    req.prefill_cursor = j
                    if next_cut is not None and j == next_cut:
                        self._record_prefill_cut_snapshots(slot, req, j)
                else:
                    req.prefill_slice = {
                        "ids_chunk": ids_chunk,
                        "end_pos": j,
                        "is_final": is_final,
                        "cut_at_end": bool(next_cut is not None and j == next_cut),
                        "layer_cursor": l1,
                        "ms_acc": ms,
                        "n_slices": 1,
                    }
                self.pool._save_active()
                if req.prefill_slice is None and req.prefill_cursor >= end:
                    self._complete_prefill(slot, req)
                return

        v8 = getattr(eng, "v8", None)
        v8min = getattr(eng, "v8min", 256)
        A2 = 128

        # When unchunked and V8 is available, align cleanly and run V8 over the span.
        # When chunked, align chunk end to 128 when V8 handles it so the next chunk starts aligned!
        if v8 is not None and (target_end - i) >= v8min and hasattr(eng, "_v8_start"):
            try:
                v8_i = 0 if (req.prefill_cold and i == 0) else eng._v8_start(i, target_end)
                v8_rest_min = int(os.environ.get("V8_REST_MIN", "128"))
                if v8_i < target_end and (target_end - v8_i) >= v8_rest_min:
                    if v8_i > i:
                        req.last_logits = eng._feed_blocks(ids[i:v8_i], req.prefill_ingest)
                        eng.fed.extend(ids[i:v8_i])
                        i = v8_i
                    if not eng.model.pending:
                        # For intermediate chunks (target_end < end), end on a 128-token boundary so no padding is needed!
                        span_end = target_end
                        if span_end < end:
                            span_end = i + ((span_end - i) // A2) * A2
                        else:
                            pairs, tcalls = eng._v8_pairs(end - i)
                            if tcalls:
                                span_end = i + pairs * A2
                        if span_end > i and v8.can_start(i, span_end - i):
                            if not (req.prefill_cold and i == 0):
                                self._sync_slot_to_bridge(slot)
                                v8.sync_from_bridge()
                            i, lg = eng._v8_segments(ids, i, span_end, req.prefill_cuts, req.prefill_ingest, req.prefill_done_cuts)
                            if lg is not None:
                                req.last_logits = lg
                            if span_end < end:
                                # Stop intermediate chunks on the 128-token V8 boundary so we never fall
                                # through to the slow bridge and every subsequent chunk starts aligned.
                                target_end = i
            except Exception as exc:  # noqa: BLE001
                eng.v8err = getattr(eng, "v8err", 0) + 1
                self.log(f"[batch] slot {slot.slot_id}: v8 prefill chunk failed ({exc}); bridge fallback from {len(eng.fed)}")
                i = len(eng.fed)
                v8.gpu_pos = None

        # Finish any remainder of this chunk [i, target_end) via the bridge
        while i < target_end:
            next_cut = next((c for c, k in req.prefill_cuts if k != "turn" and k not in req.prefill_done_cuts and i < c <= target_end), None)
            j = min(target_end, next_cut) if next_cut is not None else target_end
            is_final = j == end
            kw = {"logits": is_final} if eng._feed_logits_kw() else {}
            lg = eng._feed(ids[i:j], req.prefill_ingest, **kw)
            if lg is not None:
                req.last_logits = lg
            eng.fed.extend(ids[i:j])
            i = j
            if next_cut is not None and i == next_cut:
                self._record_prefill_cut_snapshots(slot, req, next_cut)

        req.prefill_cursor = i
        self.pool._save_active()
        if i >= end:
            self._complete_prefill(slot, req)

    def _complete_prefill(self, slot: SlotState, req: BatchRequest) -> None:
        eng = self.engine
        self.pool.activate(slot)
        if not req.is_summary and not (getattr(eng.model, "is_tp2_only", False) and len(req.ids) < 256):
            eng._snapshot("gen", req.ids)
        if hasattr(eng, "_dec_last"):
            eng._dec_last = len(req.ids)
        if hasattr(eng, "_prune"):
            eng._prune()

        dt = time.perf_counter() - req.t_prefill_start
        new_tok = len(req.ids) - req.prefill_reused
        eng.prefill_stats = {
            "tokens": new_tok,
            "seconds": dt,
            "tokens_per_second": new_tok / max(dt, 1e-9),
            "cached_tokens": req.prefill_reused,
            "logits_finite": bool(np.isfinite(req.last_logits).all()) if req.last_logits is not None else None,
        }
        self.log(
            f"[batch] slot {slot.slot_id} req {req.rid[:14]}: prefill done ({new_tok} tok in {dt:.2f}s, "
            f"{new_tok / max(dt, 1e-9):.0f} tok/s) -> decoding"
        )

        # Initialize per-request decode state & sample first token (anchor)
        logits = req.last_logits
        req.rng = np.random.default_rng(req.seed)
        req.seen = np.zeros(len(logits), np.float64)
        req.samp = (req.temp, req.top_p, req.top_k, req.presence)
        dry_mult = eng.a.dry if req.dry is None else float(req.dry)
        req.dry_cfg = (dry_mult, eng.a.dry_base, eng.a.dry_allowed)
        req.detok = self.S.IncrementalDetokenizer(eng.tok)
        req.stop = [s_ for s_ in (req.stop or []) if s_]
        req.stop_w = max((len(s_) for s_ in req.stop), default=1) - 1
        req.t_decode_start = time.perf_counter()

        eng.min_p = float(req.min_p or 0.0)
        first_tok = eng.sample(logits, req.temp, req.top_p, req.top_k, req.rng, req.seen, req.presence, req.out, req.dry_cfg)
        slot.state = "decoding"
        self._emit_tokens(slot, req, [first_tok])
        if not req.done:
            req.anchor = first_tok

    # ---- Decode Steps ----
    def _maybe_close_thinking(self, slot: SlotState, req: BatchRequest) -> bool:
        """If thinking budget reached without </think>, inject THINK_STOP on this slot and emit it.
        Returns True if thinking was closed on this step (so caller skips normal verify for this slot)."""
        eng = self.engine
        if not (req.think_budget and not req.think_forced and len(req.out) >= req.think_budget and "</think>" not in req.text):
            return False
        self._sync_slot_to_bridge(slot)
        self.pool.activate(slot)
        req.think_forced = len(req.out)
        seq = [req.anchor] + eng.think_stop
        logits = eng._feed(seq)
        eng.fed.extend(seq)
        req.out.extend(eng.think_stop)
        req.seen[eng.think_stop] = 1.0
        delta = "".join(req.detok.add(t) for t in eng.think_stop)
        req.text += delta
        self.log(f"[batch] slot {slot.slot_id}: reasoning budget {req.think_budget} reached at {req.think_forced} tok")
        if delta:
            req.events.put(("delta", delta))
        eng.min_p = float(req.min_p or 0.0)
        nxt = eng.sample(logits, req.temp, req.top_p, req.top_k, req.rng, req.seen, req.presence, req.out, req.dry_cfg)
        self._emit_tokens(slot, req, [nxt])
        if not req.done:
            req.anchor = nxt
        return True

    def _step_decode_single_safe(self, slot: SlotState) -> None:
        req = slot.request
        try:
            self._step_decode_single(slot, req)
        except Exception as exc:  # noqa: BLE001
            self._fail_slot(slot, f"decode error: {type(exc).__name__}: {exc}")

    def _step_decode_single(self, slot: SlotState, req: BatchRequest) -> None:
        eng = self.engine
        if self._maybe_close_thinking(slot, req):
            return
        self._sync_slot_to_bridge(slot)
        self.pool.activate(slot)
        eng.min_p = float(req.min_p or 0.0)

        # Ensure slot KV room for the upcoming verify / step call
        step_pad = int(getattr(eng.model, "T", 8)) if eng.drafter is not None else 1
        need = eng.model.pos + max(step_pad, 8 if eng.drafter is not None else 1)
        if not self.pool.ensure_capacity(slot, need):
            req.finish = "length"
            self._finish_slot(slot, keep_cache=True)
            return

        if eng.drafter is not None:
            # Mirror per-request counters onto engine for compatibility with Engine.draft_cycle
            eng.cycles = req.cycles
            eng.acc_hist = req.acc_hist
            eng.tm = req.tm
            new, committed = eng.draft_cycle(req.anchor, req.samp, req.rng, req.seen, req.out, req.dry_cfg)
            req.cycles = eng.cycles
            eng.fed.extend(committed)
            if self.batch_drafter is not None and getattr(eng.drafter, "pending", None):
                p_items = eng.drafter.pending[-len(committed) :]
                if p_items:
                    self.batch_drafter.queue_context(
                        slot.slot_id,
                        np.stack([f_ for f_, _ in p_items], axis=0),
                        [p_ for _, p_ in p_items],
                    )
        else:
            t0 = time.perf_counter()
            logits = eng.model.step(req.anchor)
            req.tm["verify"] += time.perf_counter() - t0
            req.cycles += 1
            eng.fed.append(req.anchor)
            nxt = eng.sample(logits, req.temp, req.top_p, req.top_k, req.rng, req.seen, req.presence, req.out, req.dry_cfg)
            new = [nxt]

        self.pool._save_active()
        slot.tp2_last_was_single = True
        self.total_single_cycles += 1
        self.last_batch_size = 1
        self._emit_tokens(slot, req, new)
        if not req.done:
            req.anchor = new[-1]

    def _step_decode_batch(self, decoding: list[SlotState]) -> None:
        """True batched decode step across B >= 2 active slots via `self.batch_backend`."""
        self.pool._save_active()
        eng = self.engine
        ready: list[SlotState] = []
        for slot in decoding:
            req = slot.request
            if self._maybe_close_thinking(slot, req):
                continue
            need = slot.pos + (8 if eng.drafter is not None else 1)
            if not self.pool.ensure_capacity(slot, need):
                req.finish = "length"
                self._finish_slot(slot, keep_cache=True)
                continue
            ready.append(slot)

        # If any slot transitioned from single-client bridge decode with lazy-committed `pending > 0`,
        # flush it once via `prefill_block([anchor])` so its GDN state is exact (`pending == 0`) for GPU sync.
        if hasattr(self.batch_backend, "can_batch_slots") and not self.batch_backend.can_batch_slots(ready):
            flushed_any = False
            for slot in list(ready):
                if not self.batch_backend.can_batch_slots([slot]):
                    req = slot.request
                    self.pool.activate(slot)
                    if hasattr(eng.model, "has_prefill") and eng.model.has_prefill():
                        p0 = eng.model.pos
                        logits = eng.model.prefill_block([req.anchor], logits=True)
                        if eng.drafter is not None:
                            fp1 = eng.model.features_prefill(1)
                            eng.drafter.add_context(fp1, np.array([p0]), flush=False)
                            if self.batch_drafter is not None:
                                self.batch_drafter.queue_context(slot.slot_id, fp1, [p0])
                        eng.fed.append(req.anchor)
                        eng.min_p = float(req.min_p or 0.0)
                        nxt = eng.sample(logits, req.temp, req.top_p, req.top_k, req.rng, req.seen, req.presence, req.out, req.dry_cfg)
                        req.cycles += 1
                        self._emit_tokens(slot, req, [nxt])
                        if not req.done:
                            req.anchor = nxt
                        flushed_any = True
            if flushed_any:
                # Re-sync active slot state and let remaining ready slots step on next cycle
                self.pool._save_active()
                return

        if len(ready) < 2 and not getattr(self.batch_backend, "handle_single", False):
            for slot in ready:
                if slot.state == "decoding":
                    self._step_decode_single_safe(slot)
            return

        if hasattr(self.batch_backend, "step_decode"):
            self.batch_backend.step_decode(ready, self)
            return

        # 1. Draft per slot (DFlash2 tree8 when available + enabled, else chain8: 8 verify rows per slot)
        t_draft0 = time.perf_counter()
        blocks: list[list[int]] = []
        drafts_per_slot: list[list[int]] = []
        positions: list[int] = []
        tr = getattr(eng, "tree", None)
        can_tree = (
            tr is not None
            and eng.drafter is not None
            and getattr(self.batch_backend, "supports_tree", False)
            and os.environ.get("V8B_TREE", "1") != "0"
        )
        tv_mod = None
        if can_tree:
            import tree_verify as tv_mod  # noqa: PLC0415
        trees_spec: list[tuple[list[int], list[int], int, int]] = []
        tree_meta: list[tuple[np.ndarray, np.ndarray] | None] = []  # (parent, tok) if tree used for this slot
        any_tree = False

        if self.batch_drafter is not None and eng.drafter is not None:
            positions = [int(s.pos) for s in ready]
            batch_res = self.batch_drafter.propose_batch(
                [s.slot_id for s in ready],
                [s.request.anchor for s in ready],
                positions,
            )
            for idx, slot in enumerate(ready):
                req = slot.request
                drafts, cand, unary, hp = batch_res[idx]
                used_tree = False
                if can_tree and tv_mod is not None and (req.temp <= 0 or tv_mod.SAMPLED) and tv_mod.POLICY != "cap":
                    try:
                        parent, tok, depth, _prob, ctok, _cprob = tv_mod.build_tree(
                            req.anchor, cand, unary, hp, tr.pc, tr.sc
                        )
                        if len(tok) == 8 and (tv_mod.POLICY == "always" or not tv_mod.is_chain(parent, tok, ctok)):
                            _, _, lo, hi = tv_mod.masks(parent)
                            blocks.append([int(t) for t in tok])
                            drafts_per_slot.append(drafts)
                            trees_spec.append((parent.tolist(), depth.tolist(), int(lo), int(hi)))
                            tree_meta.append((parent, tok))
                            used_tree = True
                            any_tree = True
                    except Exception:  # noqa: BLE001
                        used_tree = False
                if not used_tree:
                    drafts_per_slot.append(drafts)
                    blocks.append([req.anchor] + drafts)
                    trees_spec.append(([-1, 0, 1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 4, 5, 6, 7], 0, 0))
                    tree_meta.append(None)
        else:
            for slot in ready:
                req = slot.request
                self.pool.activate(slot)
                p = eng.model.pos
                positions.append(p)
                if eng.drafter is not None:
                    d = eng.drafter
                    path0, info = d.propose(req.anchor, p)
                    drafts = [int(t) for t in path0]
                    used_tree = False
                    if can_tree and tv_mod is not None and (req.temp <= 0 or tv_mod.SAMPLED) and tv_mod.POLICY != "cap":
                        try:
                            f = info._make_logits
                            cl = dict(zip(f.__code__.co_freevars, (c.cell_contents for c in f.__closure__)))
                            raw, rr = cl["raw"], cl.get("r")
                            cand = info["cand"].numpy()
                            unary = np.take_along_axis(raw, cand, 1).astype(np.float32) * (
                                1.0 if rr is None else np.asarray(rr, np.float32)[:, None]
                            )
                            hp = info["hp"].numpy().astype(np.float32)
                            parent, tok, depth, _prob, ctok, _cprob = tv_mod.build_tree(
                                req.anchor, cand, unary, hp, tr.pc, tr.sc
                            )
                            if len(tok) == 8 and (tv_mod.POLICY == "always" or not tv_mod.is_chain(parent, tok, ctok)):
                                _, _, lo, hi = tv_mod.masks(parent)
                                blocks.append([int(t) for t in tok])
                                drafts_per_slot.append(drafts)
                                trees_spec.append((parent.tolist(), depth.tolist(), int(lo), int(hi)))
                                tree_meta.append((parent, tok))
                                used_tree = True
                                any_tree = True
                        except Exception:  # noqa: BLE001
                            used_tree = False
                    if not used_tree:
                        drafts_per_slot.append(drafts)
                        blocks.append([req.anchor] + drafts)
                        trees_spec.append(([-1, 0, 1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 4, 5, 6, 7], 0, 0))
                        tree_meta.append(None)
                else:
                    drafts_per_slot.append([])
                    blocks.append([req.anchor])
                    trees_spec.append(([-1, 0, 1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 4, 5, 6, 7], 0, 0))
                    tree_meta.append(None)
        dt_draft = time.perf_counter() - t_draft0

        # Ensure live slot state is saved before batch backend inspects all slots
        self.pool._save_active()

        # 2. ONE batched forward pass (GPU batched mixer + ANE FFN) across all `ready` slots!
        t_ver0 = time.perf_counter()
        if any_tree:
            logits_list, feats_list = self.batch_backend.verify_batch(ready, blocks, trees=trees_spec)
        else:
            logits_list, feats_list = self.batch_backend.verify_batch(ready, blocks)
        dt_ver = time.perf_counter() - t_ver0

        # 3. Speculative accept + sample per slot (tree walk when slot used tree8, else chain walk)
        t_samp0 = time.perf_counter()
        accepted_counts: list[int] = []
        accepted_paths: list[list[int]] = []
        emitted_per_slot: list[tuple[list[int], list[int]]] = []
        for idx, slot in enumerate(ready):
            req = slot.request
            lg = logits_list[idx]
            drafts = drafts_per_slot[idx]
            tm_slot = tree_meta[idx]
            eng.min_p = float(req.min_p or 0.0)
            if tm_slot is not None:
                parent, tok = tm_slot
                kids: dict[int, dict[int, int]] = {}
                for r_ in range(1, len(tok)):
                    kids.setdefault(int(parent[r_]), {})[int(tok[r_])] = r_
                if req.temp > 0 and tv_mod is not None:
                    temp, top_p, top_k, presence = req.samp

                    def _row_dist(v_, toks_, _lg=lg, _req=req, _t=temp, _tp=top_p, _tk=top_k, _pr=presence):
                        return eng.dist(_lg[v_], _t, _tp, _tk, _req.seen, _pr, _req.out + toks_, _req.dry_cfg)

                    def _on_accept(t_, _req=req):
                        _req.seen[t_] = 1.0

                    path, nxt, _ = tv_mod.walk_sampled(_row_dist, kids, req.rng, eng.stops, _on_accept)
                else:
                    v, path, nxt = 0, [0], None
                    while True:
                        a = self.S.argmax(lg[v])
                        c = kids.get(v, {}).get(a)
                        if c is None:
                            nxt = a
                            break
                        if a in eng.stops:
                            nxt = a
                            break
                        req.seen[a] = 1.0
                        path.append(c)
                        v = c
                k = len(path) - 1
                req.acc_hist[min(k, 7)] += 1
                accepted_counts.append(len(path))
                accepted_paths.append(path)
                acc_toks = [int(tok[r_]) for r_ in path[1:]]
                emitted_per_slot.append((acc_toks + [nxt], [req.anchor] + acc_toks))
            elif drafts:
                k, nxt = 0, None
                while k < len(drafts):
                    temp, top_p, top_k, presence = req.samp
                    h = req.out + drafts[:k]
                    dk = drafts[k]
                    dist = eng.dist(lg[k], temp, top_p, top_k, req.seen, presence, h, req.dry_cfg)
                    if dist is None:
                        top = self.S.argmax(lg[k])
                        ok = top == dk
                    else:
                        hit = np.where(dist[0] == dk)[0]
                        ok = bool(len(hit)) and req.rng.random() < float(dist[1][hit[0]])
                    if not ok:
                        if dist is None:
                            nxt = top
                        else:
                            ids_, pr = dist
                            if len(hit):
                                pr = pr.copy()
                                pr[hit[0]] = 0.0
                                pr /= pr.sum()
                            nxt = int(ids_[req.rng.choice(len(ids_), p=pr)])
                        break
                    if dk in eng.stops:
                        nxt = dk
                        break
                    req.seen[dk] = 1.0
                    k += 1
                if nxt is None:
                    nxt = eng.sample(lg[len(drafts)], *req.samp[:3], req.rng, req.seen, req.samp[3], req.out + drafts, req.dry_cfg)
                req.acc_hist[k] += 1
                accepted_counts.append(k + 1)
                accepted_paths.append(list(range(k + 1)))
                emitted_per_slot.append((drafts[:k] + [nxt], [req.anchor] + drafts[:k]))
            else:
                nxt = eng.sample(lg[0], req.temp, req.top_p, req.top_k, req.rng, req.seen, req.presence, req.out, req.dry_cfg)
                accepted_counts.append(1)
                accepted_paths.append([0])
                emitted_per_slot.append(([nxt], [req.anchor]))
        dt_samp = time.perf_counter() - t_samp0

        # 4. Commit accepted tokens into batch backend & drafter ring per slot
        t_ctx0 = time.perf_counter()
        if any_tree and getattr(self.batch_backend, "supports_tree", False):
            self.batch_backend.accept_batch(ready, accepted_counts, paths=accepted_paths)
        else:
            self.batch_backend.accept_batch(ready, accepted_counts)
        if self.pool.active_slot is not None and self.pool.active_slot in ready:
            s_act = self.pool.active_slot
            eng.model.pos = s_act.pos
            eng.model.pending = s_act.pending
            eng.model.hi = max(eng.model.hi, s_act.hi)
        for idx, slot in enumerate(ready):
            req = slot.request
            new, committed = emitted_per_slot[idx]
            n_acc = accepted_counts[idx]
            path_rows = accepted_paths[idx]
            p0 = positions[idx]
            slot.fed.extend(committed)
            if self.pool.active_slot is slot:
                eng.fed = list(slot.fed)
            if eng.drafter is not None and feats_list is not None and feats_list[idx] is not None:
                feats_sel = feats_list[idx][path_rows]
                pos_arr = np.arange(p0, p0 + n_acc)
                if self.batch_drafter is not None:
                    self.batch_drafter.queue_context(slot.slot_id, feats_sel, pos_arr)
                if not getattr(eng.drafter, "is_batch_only_shim", False):
                    self.pool.activate(slot)
                    lazy = hasattr(eng.drafter, "flush")
                    if lazy:
                        eng.drafter.add_context(feats_sel, pos_arr, flush=False)
                    else:
                        eng.drafter.add_context(feats_sel, pos_arr)
        self.pool._save_active()
        dt_ctx = time.perf_counter() - t_ctx0

        # 5. Update telemetry and stream deltas to every client concurrently
        B = len(ready)
        self.total_batch_cycles += 1
        self.last_batch_size = B
        if os.environ.get("V8B_PROF") == "1":
            self.log(
                f"[batch-prof] cyc={self.total_batch_cycles} B={B} "
                f"draft={dt_draft*1e3:.1f}ms ver={dt_ver*1e3:.1f}ms samp={dt_samp*1e3:.1f}ms "
                f"ctx={dt_ctx*1e3:.1f}ms acc={accepted_counts}"
            )
        for idx, slot in enumerate(ready):
            req = slot.request
            req.cycles += 1
            req.tm["draft"] += dt_draft / B
            req.tm["verify"] += dt_ver / B
            req.tm["sample"] += dt_samp / B
            req.tm["ctx"] += dt_ctx / B
            new, _ = emitted_per_slot[idx]
            self._emit_tokens(slot, req, new)
            if not req.done:
                req.anchor = new[-1]

    # ---- Token emission, stop detection, loop guard, completion ----
    def _emit_tokens(self, slot: SlotState, req: BatchRequest, tokens: list[int]) -> None:
        eng = self.engine
        for nxt in tokens:
            if nxt in eng.stops:
                req.finish, req.done = "stop", True
                break
            req.out.append(nxt)
            self.total_decode_tokens += 1
            req.seen[nxt] = 1.0
            delta = req.detok.add(nxt)
            req.text += delta
            if req.stop and delta and any(s_ in req.text[-(len(delta) + req.stop_w) :] for s_ in req.stop):
                req.text = req.text[: min(req.text.index(s_) for s_ in req.stop if s_ in req.text)]
                req.finish, req.done, req.stopped = "stop", True, True
                break
            if delta:
                req.events.put(("delta", delta))
            if len(req.out) >= req.max_tokens:
                req.finish, req.done = "length", True
                break

        if not req.done and len(req.out) >= req.next_check:
            req.next_check = len(req.out) + 32
            per = self.S.loop_period(req.out, eng.a.loop_guard, eng.a.loop_span)
            if per:
                req.loop, req.finish, req.done = per, "stop", True

        if req.done:
            # One-shot compaction/summary prompts are never continued: release KV immediately so waiting
            # compacting or coding sessions recover 64k-96k of KV pool right away instead of blocking.
            self._finish_slot(slot, keep_cache=(not req.is_summary))

    def _build_result(self, req: BatchRequest) -> dict:
        dt = max(time.perf_counter() - req.t_decode_start, 1e-9) if req.t_decode_start else 0.0
        eng = self.engine
        think_close = getattr(eng, "think_close", -1)
        req.think_n = req.out.index(think_close) if think_close in req.out else None
        return {
            "text": req.text,
            "finish": req.finish,
            "tokens": len(req.out),
            "reused": req.prefill_reused,
            "decode_seconds": dt,
            "cycles": req.cycles,
            "acc_hist": list(req.acc_hist),
            "tm": dict(req.tm),
            "loop": req.loop,
            "think_forced": req.think_forced,
            "think_n": req.think_n,
            "slot_id": req.slot_id,
        }

    def _finish_slot(self, slot: SlotState, keep_cache: bool = True) -> None:
        self._sync_slot_to_bridge(slot)
        req = slot.request
        if req is None:
            self.pool.release(slot, keep_cache=keep_cache)
            return
        if not req.stopped and req.detok is not None:
            rest = req.detok.final()
            if rest:
                req.text += rest
                req.events.put(("delta", rest))
        res = self._build_result(req)
        self.engine.decode_stats = {
            "tokens": res["tokens"],
            "seconds": res["decode_seconds"],
            "tokens_per_second": res["tokens"] / max(res["decode_seconds"], 1e-9),
            "cycles": res["cycles"],
            "tokens_per_call": res["tokens"] / res["cycles"] if res["cycles"] else None,
            "finish_reason": res["finish"],
            "slot_id": slot.slot_id,
        }
        req.events.put(("done", res))
        self.pool.release(slot, keep_cache=keep_cache)

    def _fail_slot(self, slot: SlotState, message: str) -> None:
        req = slot.request
        self.log(f"[batch] slot {slot.slot_id} failed: {message}")
        if req is not None:
            req.events.put(("error", message))
        self.pool.release(slot, keep_cache=False)

    def _update_live_health(self) -> None:
        decoding = [s for s in self.pool.slots if s.state == "decoding" and s.request is not None]
        if not decoding:
            self.engine.decode_live = None
            self._agg_samples.clear()
            return
        now = time.perf_counter()
        toks = sum(len(s.request.out) for s in decoding)
        secs = max(now - min(s.request.t_decode_start for s in decoding), 1e-9)
        self._agg_samples.append((now, self.total_decode_tokens))
        cutoff = now - 5.0
        while len(self._agg_samples) > 2 and self._agg_samples[1][0] <= cutoff:
            self._agg_samples.popleft()
        span = now - self._agg_samples[0][0]
        if len(self._agg_samples) >= 2 and span >= 0.5:
            agg_tps = max(0, self.total_decode_tokens - self._agg_samples[0][1]) / span
        else:
            agg_tps = toks / secs
        self.engine.decode_live = {
            "active": True,
            "batch_size": len(decoding),
            "tokens": toks,
            "seconds": secs,
            "tokens_per_second": toks / secs,
            "agg_tokens_per_second": agg_tps,
        }


def make_batched_handler(engine: Any, scheduler: BatchScheduler, server_mod: Any):
    """OpenAI-compatible HTTP handler supporting concurrent streaming across `max_batch` clients."""
    S = server_mod
    cors = {o.strip() for o in (engine.a.cors_origin or "").split(",") if o.strip()}

    class BatchedHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _cors(self):
            if not cors or self.command not in ("GET", "OPTIONS") or self.path.split("?")[0].rstrip("/") not in S.CORS_PATHS:
                return False
            origin = self.headers.get("Origin")
            if "*" in cors:
                self.send_header("Access-Control-Allow-Origin", "*")
            elif origin in cors:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            else:
                return False
            return True

        def _json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self._cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            ok = self.headers.get("Access-Control-Request-Method", "GET") == "GET"
            self.send_response(204 if ok else 403)
            if ok and self._cors():
                self.send_header("Access-Control-Allow-Methods", "GET")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            path = self.path.split("?", 1)[0].rstrip("/")
            if path in ("/v1/models", "/models"):
                self._json(200, {"object": "list", "data": [{"id": S.MODEL_ID, "object": "model", "owned_by": "anemll",
                                                             "max_model_len": scheduler.pool.slot_max_ctx}]})
            elif path in ("/health", "/v1/health"):
                self._json(200, {
                    "status": "ok",
                    "model": S.MODEL_ID,
                    "context": engine.ctx,
                    "position": engine.model.pos,
                    "kv_cache_dtype": getattr(engine.model, "kv_cache_dtype", "fp16"),
                    "kv_cache_formats": list(getattr(engine.model, "kv_cache_formats", ("fp16",))),
                    "model_release": getattr(engine.model, "release", None),
                    "model_build": str(engine.model.root) if hasattr(engine.model, "root") else None,
                    "target_graph": getattr(engine.model, "graph", None),
                    "soc_generation": getattr(getattr(engine.model, "soc", None), "generation", None),
                    "soc_class": getattr(getattr(engine.model, "soc", None), "klass", None),
                    "ane_bonded_compile_mode": getattr(engine.model, "bonded_compile_mode", None),
                    "active_context_entry": getattr(engine.model, "ctx", engine.ctx),
                    "prefill": getattr(engine, "prefill_stats", None),
                    "decode": getattr(engine, "decode_stats", None),
                    "decode_live": getattr(engine, "decode_live", None),
                    "power": engine.power_monitor.snapshot() if getattr(engine, "power_monitor", None) else None,
                    "batch": scheduler.status(),
                })
            else:
                self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
                return self._json(404, {"error": {"message": "not found"}})
            try:
                req_json = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except json.JSONDecodeError as e:
                return self._json(400, {"error": {"message": f"bad json: {e}"}})

            kw = dict(req_json.get("chat_template_kwargs") or {})
            kw.setdefault("enable_thinking", engine.a.think)
            effort = req_json.get("reasoning_effort") or kw.get("reasoning_effort")
            if effort:
                kw["reasoning_effort"] = {"minimal": "low", "low": "low", "medium": "medium"}.get(effort, "xhigh")
            is_summary = bool(S.is_summary_request(req_json.get("messages")))
            if not engine.a.summary_think and kw["enable_thinking"] and is_summary:
                kw["enable_thinking"] = False
                kw.pop("reasoning_effort", None)

            thinking = bool(kw["enable_thinking"])
            tools = req_json.get("tools") if req_json.get("tool_choice") != "none" else None
            stop = req_json.get("stop")
            stop = [stop] if isinstance(stop, str) else (stop or [])
            temp = req_json.get("temperature")
            temp = (1.0 if thinking else 0.7) if temp is None else float(temp)
            top_p = req_json.get("top_p")
            top_p = (0.95 if thinking else 0.8) if top_p is None else float(top_p)
            top_k = int(req_json.get("top_k") or 20)
            min_p = req_json.get("min_p")
            min_p = (engine.a.min_p if thinking else 0.0) if min_p is None else float(min_p)
            presence = req_json.get("presence_penalty")
            presence = (engine.a.presence if thinking else engine.a.presence_nothink) if presence is None else float(presence)
            dry = req_json.get("dry_multiplier")
            stream = bool(req_json.get("stream"))
            include_usage = bool((req_json.get("stream_options") or {}).get("include_usage"))
            rid, created = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time())

            try:
                ids = scheduler.render_prompt(req_json.get("messages", []), tools, kw)
            except Exception as e:  # noqa: BLE001
                return self._json(400, {"error": {"message": f"template error: {e}"}})

            room = scheduler.pool.slot_max_ctx - len(ids) - (8 if engine.drafter is not None else 1)
            if room <= 0:
                return self._json(400, {"error": {"message": f"prompt is {len(ids)} tokens; slot context is {scheduler.pool.slot_max_ctx}",
                                                  "code": "context_length_exceeded"}})
            max_tokens = min(req_json.get("max_completion_tokens") or req_json.get("max_tokens") or engine.a.max_tokens, room)
            budget = (
                int(req_json["thinking_budget"])
                if thinking and req_json.get("thinking_budget") is not None
                else engine.think_budget(thinking, kw.get("reasoning_effort"), max_tokens)
            )

            breq = BatchRequest(
                rid=rid,
                created=created,
                ids=ids,
                max_tokens=max_tokens,
                temp=temp,
                top_p=top_p,
                top_k=top_k,
                stop=stop,
                seed=req_json.get("seed"),
                presence=presence,
                dry=dry,
                think_budget=budget,
                min_p=min_p,
                thinking=thinking,
                tools=tools,
                stream=stream,
                include_usage=include_usage,
                is_summary=is_summary,
            )
            t0 = time.perf_counter()
            scheduler.submit(breq)

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def emit(delta, finish=None, usage=None):
                    chunk = {
                        "id": rid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": S.MODEL_ID,
                        "choices": [] if usage else [{"index": 0, "delta": delta, "finish_reason": finish}],
                    }
                    if usage:
                        chunk["usage"] = usage
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()

                splitter = S.StreamSplitter(thinking, tools)
                try:
                    emit({"role": "assistant", "content": ""})
                    res = None
                    while True:
                        kind, payload = breq.events.get()
                        if kind == "delta":
                            out = splitter.feed(payload)
                            if out:
                                emit(out)
                        elif kind == "done":
                            res = payload
                            break
                        elif kind == "error":
                            emit({"content": f"\n[server error: {payload}]"}, finish="stop")
                            self.wfile.write(b"data: [DONE]\n\n")
                            self.wfile.flush()
                            return
                    tail = splitter.feed("", final=True)
                    if tail:
                        emit(tail)
                    finish = res["finish"]
                    if splitter.calls:
                        finish = "tool_calls"
                    else:
                        _, _, calls = S.split_output(res["text"], thinking)
                        if calls:
                            emit({"tool_calls": [
                                {"index": i, "id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
                                 "function": {"name": fn, "arguments": json.dumps(S.typed_args(fn, p, tools))}}
                                for i, (fn, p) in enumerate(calls)
                            ]})
                            finish = "tool_calls"
                    emit({}, finish=finish)
                    if include_usage:
                        emit({}, usage={
                            "prompt_tokens": len(ids),
                            "completion_tokens": res["tokens"],
                            "total_tokens": len(ids) + res["tokens"],
                            "prompt_tokens_details": {"cached_tokens": res["reused"]},
                        })
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    breq.cancel_event.set()
                    return
            else:
                res = None
                while True:
                    kind, payload = breq.events.get()
                    if kind == "done":
                        res = payload
                        break
                    if kind == "error":
                        return self._json(500, {"error": {"message": payload}})
                reasoning, content, calls = S.split_output(res["text"], thinking)
                finish = res["finish"]
                msg = {"role": "assistant", "content": content or (None if calls else "")}
                if reasoning:
                    msg["reasoning_content"] = reasoning
                if calls:
                    msg["tool_calls"] = [
                        {"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
                         "function": {"name": fn, "arguments": json.dumps(S.typed_args(fn, p, tools))}}
                        for fn, p in calls
                    ]
                    finish = "tool_calls"
                self._json(200, {
                    "id": rid,
                    "object": "chat.completion",
                    "created": created,
                    "model": S.MODEL_ID,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                    "usage": {
                        "prompt_tokens": len(ids),
                        "completion_tokens": res["tokens"],
                        "total_tokens": len(ids) + res["tokens"],
                        "prompt_tokens_details": {"cached_tokens": res["reused"]},
                    },
                })

            dt_total = time.perf_counter() - t0
            dt_dec = res["decode_seconds"]
            n_tok = res["tokens"]
            reused = res["reused"]
            S.log(
                f"[batch] slot {res['slot_id']} done: prompt {len(ids)} (cached {reused}) | "
                f"gen {n_tok} in {dt_dec:.2f}s ({n_tok / max(dt_dec, 1e-9):.1f} tok/s, total {dt_total:.2f}s) | {res['finish']}"
            )

    return BatchedHandler
