"""Per-client slot state and dynamic KV8 pool for continuous batching (Phase 1A / 1B / 2 / 3).

Each active client slot owns:
- Isolated KV8 segment IOSurface buffers (allocated dynamically along the model's context ladder
  up to a shared total token cap `kv_pool_tokens`, with LRU reclamation of idle slots).
- Isolated DeltaNet (GDN) ping-pong state buffers (`stb` / `stw`, ~75 MiB per slot).
- Isolated CoreAI / DecSplit / Tree plan caches bound to that slot's buffers (zero-copy swap).
- Isolated DFlash2 drafter ring buffers (`kc0..4`, `vc0..4`, `slot_pos`, `pending`, ~40 MiB per slot).
- Isolated prefix-cache metadata (`fed`, `snaps`, `_tm_memo`, decode-snapshot cursors).

When `max_batch == 1`, this module is never activated and single-client behavior is untouched.
"""
from __future__ import annotations

import ctypes as C_
import gc
import os
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _prefix_match_len(prompt: list[int], cached: list[int]) -> int:
    """Return length of `cached` if it is a strict prefix of `prompt`, else 0."""
    n = len(cached)
    if n and len(prompt) > n and prompt[:n] == cached:
        return n
    return 0


def _best_slot_prefix(slot: "SlotState", prompt: list[int]) -> int:
    """Longest reusable prefix (in tokens) held by `slot` for `prompt`."""
    best = _prefix_match_len(prompt, slot.fed)
    for snap in slot.snaps.values():
        m = _prefix_match_len(prompt, snap.get("ids", ()))
        if m > best:
            best = m
    return best


@dataclass
class SlotState:
    slot_id: int
    state: str = "idle"  # "idle" | "prefilling" | "decoding"
    last_used: float = 0.0
    initialized: bool = False

    # Model bridge state (zero-copy IOSurface handles on CoreAIQwenBridge)
    ctx: int = 0
    allocated_ctx: int = 0  # currently allocated KV token budget counted in SlotPool
    pos: int = 0
    pending: int = 0
    hi: int = 0
    par: int = 0
    last_entry: Any = None
    last_n: int = 0
    last_prefill: bool = False
    kv: Any = None           # list[dict[str, (buf, np)]] matching CoreAIQwenBridge.kv
    mask: Any = None         # (buf, np) matching CoreAIQwenBridge.mask
    stb: Any = None          # list[list[dict[str, buf]]] per chunk, 2 ping-pong sets
    stw: Any = None          # list[list[dict[str, np]]] per chunk, 2 ping-pong sets
    plans: dict = field(default_factory=dict)

    # V8Prefill / DecSplit / Tree per-slot bindings
    v8_sth: Any = None       # wrapped GPU state handles for V8Prefill.sth
    v16_ok: int = 0          # K8V16 validity watermark (reset on cross-slot switch)
    dec8_plans: dict = field(default_factory=dict)
    tree_tplans: dict = field(default_factory=dict)

    # DFlash2 drafter per-slot ring state
    d_din: Any = None
    d_ring: Any = None
    d_draft_plan: Any = None
    d_slot_pos: Any = None
    d_pending: list = field(default_factory=list)

    # Engine prefix cache state
    fed: list[int] = field(default_factory=list)
    snaps: dict = field(default_factory=dict)
    tm_memo: Any = None
    dec_last: int = 0
    dec_slot: int = -1

    # TP2 per-slot GPU drafter & deferred commit state
    tp2_deferred_commit: Any = None
    tp2_gpu_draft_pos: int = -1
    tp2_d_ring_gen: int = 0
    tp2_gpu_ring_gen: int = -1
    tp2_last_was_single: bool = False

    # Active request pointer (set while state != "idle")
    request: Any = None


class SlotPool:
    """Manages `max_batch` isolated slots and a dynamic shared KV8 token budget."""

    def __init__(
        self,
        engine: Any,
        max_batch: int = 2,
        kv_pool_tokens: int | None = None,
        slot_max_ctx: int | None = None,
        log=print,
    ):
        if max_batch < 1:
            raise ValueError(f"max_batch must be >= 1, got {max_batch}")
        self.engine = engine
        self.mb = engine.model
        self.drafter = getattr(engine, "drafter", None)
        self.v8 = getattr(engine, "v8", None)
        self.dec8 = getattr(engine, "dec8", None)
        self.tree = getattr(engine, "tree", None)
        self.log = log
        self.max_batch = int(max_batch)

        ladder = list(getattr(self.mb, "ladder", [engine.ctx]))
        self.ladder = sorted(ladder)
        max_model_ctx = self.ladder[-1]
        self.kv_pool_tokens = int(kv_pool_tokens) if kv_pool_tokens else max_model_ctx
        if self.kv_pool_tokens < self.ladder[0]:
            raise ValueError(f"kv_pool_tokens ({self.kv_pool_tokens}) < smallest ladder rung ({self.ladder[0]})")
        self.slot_max_ctx = min(
            int(slot_max_ctx) if slot_max_ctx else engine.ctx,
            engine.ctx,
            self.kv_pool_tokens,
        )

        self.slots: list[SlotState] = [SlotState(slot_id=i) for i in range(self.max_batch)]
        self.active_slot: SlotState | None = None
        self._last_v8_slot_id: int | None = None
        self._installed_fit = False
        self._is_tp2_multi = bool(getattr(self.mb, "is_tp2_only", False) and getattr(self.mb, "has_multi_slot", False))
        self.engine._batch_pool = self

        # Slot 0 adopts the already-initialized live buffers from CoreAIQwenBridge / CoreAIDrafter.
        self._adopt_slot0()
        self._install_pool_hooks()

    # ---- Initialization & lazy allocation ----
    def _adopt_slot0(self) -> None:
        s0 = self.slots[0]
        mb = self.mb
        s0.ctx = getattr(mb, "ctx", self.engine.ctx)
        s0.allocated_ctx = s0.ctx
        s0.pos = getattr(mb, "pos", 0)
        s0.pending = getattr(mb, "pending", 0)
        s0.hi = getattr(mb, "hi", 0)
        s0.par = getattr(mb, "par", 0)
        s0.last_entry = getattr(mb, "_last", None)
        s0.last_n = getattr(mb, "_n", 0)
        s0.last_prefill = getattr(mb, "_prefill", False)
        if hasattr(mb, "kv"):
            s0.kv = mb.kv
        if hasattr(mb, "mask"):
            s0.mask = mb.mask
        if hasattr(mb, "chunks") and mb.chunks and "stb" in mb.chunks[0]:
            s0.stb = [ch["stb"] for ch in mb.chunks]
            s0.stw = [ch["stw"] for ch in mb.chunks]
        if hasattr(mb, "_plans"):
            s0.plans = mb._plans
        if self.v8 is not None:
            s0.v8_sth = getattr(self.v8, "sth", None)
            s0.v16_ok = getattr(self.v8, "v16_ok", 0)
        if self.dec8 is not None:
            s0.dec8_plans = getattr(self.dec8, "_plans", {})
        if self.tree is not None:
            s0.tree_tplans = getattr(self.tree, "_tplans", {})
        if self.drafter is not None:
            s0.d_din = getattr(self.drafter, "din", None)
            s0.d_ring = getattr(self.drafter, "ring", None)
            s0.d_draft_plan = getattr(self.drafter, "draft_plan", None)
            s0.d_slot_pos = getattr(self.drafter, "slot_pos", None)
            s0.d_pending = list(getattr(self.drafter, "pending", []))
        s0.fed = list(getattr(self.engine, "fed", []))
        s0.snaps = dict(getattr(self.engine, "snaps", {}))
        s0.tm_memo = getattr(self.engine, "_tm_memo", None)
        s0.dec_last = getattr(self.engine, "_dec_last", 0)
        s0.dec_slot = getattr(self.engine, "_dec_slot", -1)
        tp2 = getattr(self.engine, "tp2", None)
        if tp2 is not None:
            s0.tp2_deferred_commit = getattr(tp2, "_deferred_commit", None)
            s0.tp2_gpu_draft_pos = int(getattr(tp2, "_gpu_draft_pos", -1))
            s0.tp2_d_ring_gen = int(getattr(tp2, "_d_ring_gen", 0))
            s0.tp2_gpu_ring_gen = int(getattr(tp2, "_gpu_ring_gen", -1))
        s0.initialized = True
        self.active_slot = s0

    def _wrap_v8_sth(self, stb_per_chunk) -> Any:
        v8 = self.v8
        if v8 is None or getattr(v8, "sth", None) is None:
            return None
        g = v8.g
        sth = []
        for par in (0, 1):
            hs = {"conv": [], "rec": [], "pend": []}
            for L in v8.gdn:
                ci, j = v8._where(L)
                for nm in ("conv", "rec", "pend"):
                    b_ = stb_per_chunk[ci][par][f"{nm}{j}"]
                    h_ = g.v8_wrap(b_.address, b_.nbytes)
                    assert h_ >= 0, f"v8_wrap failed for slot GDN {nm}{j}"
                    hs[nm].append(h_)
            sth.append({nm: (C_.c_int32 * len(v))(*v) for nm, v in hs.items()})
        return sth

    def _alloc_slot_buffers(self, slot: SlotState, initial_ctx: int | None = None) -> None:
        """Lazily allocate isolated GDN, KV8, and Drafter IOSurface buffers for slots 1..N-1."""
        if slot.initialized:
            return
        mb = self.mb
        target_ctx = initial_ctx or self.ladder[0]
        if hasattr(mb, "chunks") and mb.chunks and "stb" in mb.chunks[0]:
            slot.stb = []
            slot.stw = []
            for ch in mb.chunks:
                f = next(fn for e, fn in ch["fns"].items() if e.startswith("v8_"))
                names = [f"{n}{j}" for j in ch["gdn_j"] for n in ("conv", "rec", "pend")]
                sets_b = [{n: f.buffer("input", n) for n in names} for _ in range(2)]
                sets_w = [{n: b.np for n, b in s.items()} for s in sets_b]
                for s in sets_w:
                    for w in s.values():
                        w[:] = 0
                slot.stb.append(sets_b)
                slot.stw.append(sets_w)
            slot.v8_sth = self._wrap_v8_sth(slot.stb)
            slot.kv = [{} for _ in mb.chunks]
            slot.mask = None
            slot.ctx = target_ctx
            slot.allocated_ctx = 0
            self._alloc_slot_kv(slot, target_ctx)
        elif self._is_tp2_multi:
            slot.ctx = 0
            slot.allocated_ctx = 0
            self._alloc_slot_kv(slot, target_ctx)
        else:
            # Generic / mock model fallback (e.g. unit tests or non-bridge backends)
            slot.ctx = target_ctx
            slot.allocated_ctx = target_ctx
            if hasattr(mb, "make_slot_state"):
                slot.kv = mb.make_slot_state(slot.slot_id, target_ctx)

        if self.drafter is not None:
            self._alloc_slot_drafter(slot)

        slot.pos = 0
        slot.pending = 0
        slot.hi = 0
        slot.par = 0
        slot.last_entry = None
        slot.plans = {}
        slot.dec8_plans = {}
        slot.tree_tplans = {}
        slot.fed = []
        slot.snaps = {}
        slot.tm_memo = None
        slot.dec_last = 0
        slot.dec_slot = -1
        slot.initialized = True
        self.log(f"[batch] slot {slot.slot_id}: initialized (ctx {slot.ctx}, pool {self.allocated_tokens()}/{self.kv_pool_tokens})")

    def _alloc_slot_drafter(self, slot: SlotState) -> None:
        d = self.drafter
        if d is None:
            return
        if hasattr(d, "model") and hasattr(d, "din") and hasattr(d, "dout"):
            B = getattr(self.mb, "B", None)
            if B is None:
                import coreai_bridge as B  # noqa: PLC0415
            fd = d.model.function("draft")
            din = dict(d.din)
            ring = []
            for i in range(d.L):
                kb = fd.buffer("input", f"kc{i}")
                vb = fd.buffer("input", f"vc{i}")
                kb.np[:] = 0
                vb.np[:] = 0
                din[f"kc{i}"] = kb
                din[f"vc{i}"] = vb
                ring.append((kb.np, vb.np))
            slot.d_din = din
            slot.d_ring = ring
            slot.d_draft_plan = B.Plan([fd.bind(din, d.dout)])
            slot.d_slot_pos = np.full(d.W, -1, np.int64)
            slot.d_pending = []
        else:
            # Mock / test drafter
            W = getattr(d, "W", 2048)
            slot.d_slot_pos = np.full(W, -1, np.int64)
            slot.d_pending = []
            if hasattr(d, "make_slot_ring"):
                slot.d_ring = d.make_slot_ring(slot.slot_id)

    def _alloc_slot_kv(self, slot: SlotState, target_ctx: int, allow_shrink: bool = False) -> None:
        """Allocate, grow, or (when allow_shrink=True) shrink KV8 buffers for `slot` to `target_ctx`."""
        mb = self.mb
        if self._is_tp2_multi:
            prev_id = int(getattr(mb, "active_slot_id", 0))
            if allow_shrink:
                lmax = mb.tp2_set_slot(slot.slot_id, need_ctx=int(target_ctx), keep_rows=int(slot.pos), allow_shrink=True)
            else:
                lmax = mb.tp2_set_slot(slot.slot_id, need_ctx=int(target_ctx), keep_rows=int(slot.pos))
            if prev_id != slot.slot_id and self.active_slot is not slot:
                mb.tp2_set_slot(prev_id)
            slot.ctx = lmax
            slot.allocated_ctx = lmax
            return
        if not (hasattr(mb, "chunks") and mb.chunks and "fns" in mb.chunks[0]):
            slot.ctx = target_ctx
            slot.allocated_ctx = target_ctx
            return
        from qwen38_kv_cache import KV_INPUTS, keep_rows, seg_starts

        entry = f"v8_{target_ctx // 1024}k"
        mode = mb.kv_cache_dtype
        if getattr(mb, "kv_seg", 0):
            starts = seg_starts(mb.kv_seg, mb.cap(target_ctx))
            n = len(starts) - 1
            kv = slot.kv if slot.kv is not None else [{} for _ in mb.chunks]
            for i, ch in enumerate(mb.chunks):
                f = ch["fns"][entry]
                d = kv[i]
                for name in [k for k in d if int(k.rsplit("_", 1)[1]) >= n]:
                    del d[name]
                for j in ch["att_j"]:
                    for s in KV_INPUTS[mode]:
                        for g in range(n):
                            name = f"{s}{j}_{g}"
                            if name in d:
                                continue
                            b = f.buffer("input", name)
                            if s in ("ks", "vs"):
                                b.np[:] = float(os.environ.get("KV_UNUSED_SCALE", "1"))
                            d[name] = (b, b.np)
            slot.kv = kv
        else:
            old = slot.kv
            keep = slot.pos if old is not None else 0
            L = mb.cap(target_ctx)
            new_kv = []
            for i, ch in enumerate(mb.chunks):
                f = ch["fns"][entry]
                d = {}
                for j in ch["att_j"]:
                    for s in KV_INPUTS[mode]:
                        b = f.buffer("input", f"{s}{j}")
                        if s in ("ks", "vs"):
                            b.np[:] = float(os.environ.get("KV_UNUSED_SCALE", "1"))
                        if old is not None and keep and f"{s}{j}" in old[i]:
                            keep_rows(b.np, old[i][f"{s}{j}"][1], keep, s == "k" and mb.keys_t)
                        d[f"{s}{j}"] = (b, b.np)
                new_kv.append(d)
            slot.kv = new_kv

        mbuf = mb.chunks[0]["fns"][entry].buffer("input", "mask")
        slot.mask = (mbuf, mbuf.np)
        slot.ctx = target_ctx
        slot.allocated_ctx = target_ctx
        slot.plans.clear()

    def _free_slot_kv(self, slot: SlotState) -> int:
        """Reclaim KV8 memory of an idle slot (resets its cached prefix)."""
        assert slot.state == "idle", f"cannot evict active slot {slot.slot_id} ({slot.state})"
        freed = slot.allocated_ctx
        if freed == 0:
            return 0
        if self.active_slot is slot:
            self._save_active()
            self.active_slot = None
        if self._is_tp2_multi:
            try:
                self.mb.tp2_free_slot(slot.slot_id)
            except Exception:  # noqa: BLE001
                pass
            slot.tp2_deferred_commit = None
            slot.tp2_gpu_draft_pos = -1
            slot.tp2_gpu_ring_gen = -1
        elif hasattr(self.mb, "chunks") and self.mb.chunks and "fns" in self.mb.chunks[0]:
            slot.kv = [{} for _ in self.mb.chunks]
            slot.mask = None
        else:
            slot.kv = None
        slot.plans.clear()
        slot.dec8_plans.clear()
        slot.tree_tplans.clear()
        slot.ctx = 0
        slot.allocated_ctx = 0
        slot.pos = 0
        slot.pending = 0
        slot.hi = 0
        slot.fed = []
        slot.snaps = {}
        slot.tm_memo = None
        slot.v16_ok = 0
        if slot.d_slot_pos is not None:
            slot.d_slot_pos[:] = -1
        slot.d_pending = []
        gc.collect()
        self.log(f"[batch] evicted idle slot {slot.slot_id} (freed {freed} KV tokens, pool {self.allocated_tokens()}/{self.kv_pool_tokens})")
        return freed

    # ---- Dynamic KV8 Pool Budget ----
    def allocated_tokens(self) -> int:
        return sum(s.allocated_ctx for s in self.slots)

    def _rung_for(self, need: int) -> int | None:
        for c in self.ladder:
            if c > self.slot_max_ctx and self.mb.cap(c) > self.slot_max_ctx:
                break
            if self.mb.cap(c) >= need:
                return c
        return None

    def can_fit_with_reclaim(self, slot: SlotState, need: int) -> bool:
        """Check if `slot` can hold `need` tokens (possibly after evicting idle slots)."""
        rung = self._rung_for(need)
        if rung is None:
            return False
        if slot.allocated_ctx >= rung:
            return True
        delta = rung - slot.allocated_ctx
        avail = self.kv_pool_tokens - self.allocated_tokens()
        if delta <= avail:
            return True
        reclaimable = sum(s.allocated_ctx for s in self.slots if s is not slot and s.state == "idle")
        return delta <= avail + reclaimable

    def ensure_capacity(self, slot: SlotState, need: int) -> bool:
        """Ensure `slot` has KV8 capacity for `need` tokens, evicting LRU idle slots if needed."""
        rung = self._rung_for(need)
        if rung is None:
            return False
        if not slot.initialized:
            if not self.can_fit_with_reclaim(slot, need):
                return False
            # Make room before allocating initial buffers
            self._reclaim_for(slot, rung)
            self._alloc_slot_buffers(slot, initial_ctx=rung)
            return True
        if slot.allocated_ctx >= rung and slot.ctx >= rung:
            return True
        delta = max(0, rung - slot.allocated_ctx)
        if not self._reclaim_for(slot, delta):
            return False
        was_active = self.active_slot is slot
        if was_active:
            self._save_active()
        self._alloc_slot_kv(slot, rung)
        if was_active:
            self._load_slot_into_engine(slot)
        return True

    def _shrink_slot_kv(self, slot: SlotState, target_ctx: int, keep_rows: int) -> int:
        """Shrink an idle slot's KV buffers down to `target_ctx`, preserving `keep_rows` KV rows.
        Returns the number of KV tokens freed back to the pool."""
        assert slot.state == "idle", f"cannot shrink active slot {slot.slot_id} ({slot.state})"
        old_ctx = slot.allocated_ctx
        if old_ctx <= target_ctx or target_ctx <= 0:
            return 0
        was_active = self.active_slot is slot
        if was_active:
            self._save_active()
        cap_target = int(self.mb.cap(target_ctx))
        keep = max(0, min(int(keep_rows), int(slot.pos), cap_target))
        if keep == 0:
            slot.pos = 0
            slot.pending = 0
            slot.hi = 0
            slot.fed = []
            slot.snaps = {}
            slot.tm_memo = None
            slot.v16_ok = 0
            slot.tp2_deferred_commit = None
            slot.tp2_gpu_draft_pos = -1
            slot.tp2_gpu_ring_gen = -1
            if slot.d_slot_pos is not None:
                slot.d_slot_pos[:] = -1
            slot.d_pending = []
        elif keep < slot.pos:
            # Partial prefix preserved (e.g., sys_static on post-compaction shrink):
            # Clear `fed` so `_init_slot_prefill` MUST restore GDN from the matching snapshot (<= keep)
            # rather than assuming GDN is still at `keep`!
            slot.pos = keep
            slot.pending = 0
            slot.hi = keep
            slot.fed = []
            slot.snaps = {k: v for k, v in slot.snaps.items() if len(v.get("ids", ())) <= keep}
            slot.tm_memo = None
            slot.v16_ok = 0
            slot.tp2_deferred_commit = None
            slot.tp2_gpu_draft_pos = -1
        self._alloc_slot_kv(slot, target_ctx, allow_shrink=True)
        if was_active:
            self._load_slot_into_engine(slot)
        freed = max(0, old_ctx - slot.allocated_ctx)
        if freed > 0:
            self.log(
                f"[batch] slot {slot.slot_id}: shrunk KV {old_ctx} -> {slot.allocated_ctx} "
                f"(keep={keep}, freed {freed} tokens, pool {self.allocated_tokens()}/{self.kv_pool_tokens})"
            )
        return freed

    def _reclaim_for(self, target: SlotState, needed_delta: int) -> bool:
        if needed_delta <= 0:
            return True
        avail = self.kv_pool_tokens - self.allocated_tokens()
        if avail >= needed_delta:
            return True
        idle = sorted(
            (s for s in self.slots if s is not target and s.state == "idle" and s.allocated_ctx > 0),
            key=lambda s: s.last_used,
        )
        # Pass 1: Free empty idle slots first (0 cached tokens lost)
        for victim in list(idle):
            if victim.pos == 0 and not victim.fed and not victim.snaps:
                avail += self._free_slot_kv(victim)
                idle.remove(victim)
                if avail >= needed_delta:
                    return True
        # Pass 2: Shrink oversized warm idle slots to fit their live `pos` (0 cached tokens lost!)
        for victim in idle:
            fit_rung = self._rung_for(max(int(victim.pos), 1))
            if fit_rung is not None and fit_rung < victim.allocated_ctx:
                avail += self._shrink_slot_kv(victim, fit_rung, keep_rows=int(victim.pos))
                if avail >= needed_delta:
                    return True
        # Pass 3: Fall back to LRU eviction of warm idle slots
        for victim in idle:
            avail += self._free_slot_kv(victim)
            if avail >= needed_delta:
                return True
        return avail >= needed_delta

    def _install_pool_hooks(self) -> None:
        """Hook `mb.fit` and `mb.reset` so CoreAIQwenBridge respects the dynamic KV pool."""
        if self._installed_fit:
            return
        mb = self.mb
        orig_fit = mb.fit
        orig_reset = mb.reset
        pool = self

        def pooled_fit(need: int) -> bool:
            slot = pool.active_slot
            if slot is None:
                return orig_fit(need)
            return pool.ensure_capacity(slot, int(need))

        def pooled_reset(shrink: bool = True) -> None:
            # Never auto-release CoreAI entries across slots on reset; keep slot's allocated rung
            # (or shrink only when explicitly evicted by the pool).
            slot = pool.active_slot
            if slot is not None and hasattr(mb, "chunks") and mb.chunks and "curw" in mb.chunks[0]:
                for ch in mb.chunks:
                    for w in ch["curw"].values():
                        w[:] = 0
                mb.pos, mb.pending = 0, 0
                slot.pos, slot.pending = 0, 0
            else:
                orig_reset(shrink=False) if "shrink" in getattr(orig_reset, "__code__", type("", (), {"co_varnames": ()})()).co_varnames else orig_reset()

        mb.fit = pooled_fit
        mb.reset = pooled_reset
        self._installed_fit = True

    # ---- Slot activation (zero-copy pointer swap) ----
    def _save_active(self) -> None:
        s = self.active_slot
        if s is None:
            return
        mb = self.mb
        eng = self.engine
        s.ctx = getattr(mb, "ctx", s.ctx)
        s.pos = getattr(mb, "pos", 0)
        s.pending = getattr(mb, "pending", 0)
        s.hi = getattr(mb, "hi", 0)
        s.par = getattr(mb, "par", 0)
        s.last_entry = getattr(mb, "_last", None)
        s.last_n = getattr(mb, "_n", 0)
        s.last_prefill = getattr(mb, "_prefill", False)
        if hasattr(mb, "kv"):
            s.kv = mb.kv
        if hasattr(mb, "mask"):
            s.mask = mb.mask
        if hasattr(mb, "_plans"):
            s.plans = mb._plans
        if self.v8 is not None:
            s.v16_ok = getattr(self.v8, "v16_ok", 0)
        if self.dec8 is not None:
            s.dec8_plans = getattr(self.dec8, "_plans", s.dec8_plans)
        if self.tree is not None:
            s.tree_tplans = getattr(self.tree, "_tplans", s.tree_tplans)
        if self.drafter is not None:
            s.d_slot_pos = getattr(self.drafter, "slot_pos", s.d_slot_pos)
            s.d_pending = list(getattr(self.drafter, "pending", []))
        s.fed = list(getattr(eng, "fed", []))
        s.snaps = dict(getattr(eng, "snaps", {}))
        s.tm_memo = getattr(eng, "_tm_memo", None)
        s.dec_last = getattr(eng, "_dec_last", 0)
        s.dec_slot = getattr(eng, "_dec_slot", -1)
        tp2 = getattr(eng, "tp2", None)
        if tp2 is not None:
            s.tp2_deferred_commit = getattr(tp2, "_deferred_commit", None)
            s.tp2_gpu_draft_pos = int(getattr(tp2, "_gpu_draft_pos", -1))
            s.tp2_d_ring_gen = int(getattr(tp2, "_d_ring_gen", 0))
            s.tp2_gpu_ring_gen = int(getattr(tp2, "_gpu_ring_gen", -1))

    def _load_slot_into_engine(self, s: SlotState) -> None:
        mb = self.mb
        eng = self.engine
        if self._is_tp2_multi:
            need = int(s.allocated_ctx) if s.allocated_ctx > 0 else 0
            lmax = mb.tp2_set_slot(s.slot_id, need_ctx=need, keep_rows=int(s.pos))
            if lmax > 0:
                s.ctx = lmax
                s.allocated_ctx = lmax
        mb.ctx = s.ctx
        mb.pos = s.pos
        mb.pending = s.pending
        mb.hi = s.hi
        mb.par = s.par
        mb._last = s.last_entry
        mb._n = s.last_n
        mb._prefill = s.last_prefill
        if hasattr(mb, "kv") and s.kv is not None:
            mb.kv = s.kv
        if hasattr(mb, "mask") and s.mask is not None:
            mb.mask = s.mask
        if hasattr(mb, "chunks") and s.stb is not None:
            for ch, stb, stw in zip(mb.chunks, s.stb, s.stw):
                ch["stb"] = stb
                ch["stw"] = stw
                ch["curw"] = stw[s.par]
        if hasattr(mb, "_plans"):
            mb._plans = s.plans
        if hasattr(mb, "activate_slot"):
            mb.activate_slot(s.slot_id, s.kv, s.pos, s.pending)
        if self.v8 is not None:
            if s.v8_sth is not None:
                self.v8.sth = s.v8_sth
            # Shared K8V16 GPU V copy is per-engine; switching slots invalidates it so next V8 run refills from INT8 KV.
            if self._last_v8_slot_id is not None and self._last_v8_slot_id != s.slot_id:
                self.v8.v16_ok = 0
            else:
                self.v8.v16_ok = s.v16_ok
            self._last_v8_slot_id = s.slot_id
        if self.dec8 is not None:
            self.dec8._plans = s.dec8_plans
        if self.tree is not None:
            self.tree._tplans = s.tree_tplans
        if self.drafter is not None:
            if s.d_din is not None:
                self.drafter.din = s.d_din
            if s.d_ring is not None:
                self.drafter.ring = s.d_ring
            if s.d_draft_plan is not None:
                self.drafter.draft_plan = s.d_draft_plan
            if s.d_slot_pos is not None:
                self.drafter.slot_pos = s.d_slot_pos
            self.drafter.pending = list(s.d_pending)
            if hasattr(self.drafter, "activate_slot"):
                self.drafter.activate_slot(s.slot_id, s.d_ring, s.d_slot_pos, s.d_pending)
        eng.fed = list(s.fed)
        eng.snaps = dict(s.snaps)
        eng._tm_memo = s.tm_memo
        eng._dec_last = s.dec_last
        eng._dec_slot = s.dec_slot
        eng._batch_active_slot_id = s.slot_id
        tp2 = getattr(eng, "tp2", None)
        if tp2 is not None:
            tp2._deferred_commit = s.tp2_deferred_commit
            tp2._gpu_draft_pos = s.tp2_gpu_draft_pos
            tp2._d_ring_gen = s.tp2_d_ring_gen
            tp2._gpu_ring_gen = s.tp2_gpu_ring_gen
        self.active_slot = s

    def activate(self, slot: SlotState) -> None:
        """Make `slot` the active slot on the underlying engine/model/drafter (zero-copy)."""
        if self.active_slot is slot:
            return
        self._save_active()
        if not slot.initialized:
            self._alloc_slot_buffers(slot)
        self._load_slot_into_engine(slot)

    # ---- Slot acquisition & release ----
    def acquire(self, prompt_ids: list[int], need_tokens: int) -> SlotState | None:
        """Pick an idle slot for a new request: longest prefix match first, else LRU idle slot.
        Returns None if all slots are busy or KV pool cannot currently accommodate `need_tokens`."""
        idle = [s for s in self.slots if s.state == "idle"]
        if not idle:
            return None
        # Save live active slot so its `fed` / `snaps` are fresh before prefix comparison
        if self.active_slot is not None and self.active_slot.state == "idle":
            self._save_active()
        scored = []
        for s in idle:
            match = _best_slot_prefix(s, prompt_ids) if s.allocated_ctx > 0 else 0
            is_empty = (not s.fed) and (not s.snaps)
            # Prefer:
            # (1) longest prefix match (> 0),
            # (2) already-allocated empty slot (e.g. Slot 0 on first request — zero extra allocation),
            # (3) unallocated empty slot (preserves warm idle caches in other slots!),
            # (4) oldest LRU warm slot, (5) lowest slot_id
            scored.append((
                match,
                1 if (match == 0 and is_empty and s.allocated_ctx > 0) else 0,
                1 if (match == 0 and is_empty and s.allocated_ctx == 0) else 0,
                -s.last_used,
                -s.slot_id,
                s,
            ))
        scored.sort(key=lambda x: (x[0], x[1], x[2], x[3], x[4]), reverse=True)
        match = scored[0][0]
        chosen = scored[0][5]
        rung = self._rung_for(need_tokens)
        if rung is not None and chosen.initialized and chosen.allocated_ctx > rung:
            if match == 0:
                # Cold prompt on an oversized slot (e.g., compacted 34k prompt reusing a 65k slot):
                # immediately shrink KV down to `rung` (zero copy) so excess tokens return to the pool!
                self._shrink_slot_kv(chosen, rung, keep_rows=0)
            elif match <= self.mb.cap(rung) and need_tokens + 2048 <= self.mb.cap(rung):
                # Partial prefix reuse (e.g., 5.9k sys_static on a 34k compacted prompt in a 65k/80k slot)
                # with >=2k generation headroom: shrink KV while keeping matched prefix rows intact!
                self._shrink_slot_kv(chosen, rung, keep_rows=match)
        if not self.ensure_capacity(chosen, need_tokens):
            return None
        chosen.state = "prefilling"
        chosen.last_used = time.time()
        return chosen

    def release(self, slot: SlotState, keep_cache: bool = True) -> None:
        """Return `slot` to idle (retaining warm KV/GDN prefix cache by default)."""
        if self.active_slot is slot:
            self._save_active()
        slot.request = None
        slot.state = "idle"
        slot.last_used = time.time()
        if not keep_cache:
            self._free_slot_kv(slot)

    def active_slots(self) -> list[SlotState]:
        return [s for s in self.slots if s.state != "idle"]

    def status(self) -> dict:
        """Pure read-only snapshot for HTTP /health (MUST NOT mutate slot or engine state!)."""
        slots_out = []
        for s in self.slots:
            req = s.request
            entry = {
                "id": s.slot_id,
                "state": s.state,
                "pos": s.pos,
                "ctx": s.allocated_ctx,
                "fed": len(s.fed),
            }
            if s.state == "prefilling" and req is not None:
                entry["prompt_len"] = len(req.ids)
                entry["prefill_pos"] = req.prefill_cursor
            slots_out.append(entry)
        return {
            "max_batch": self.max_batch,
            "active_slots": sum(1 for s in slots_out if s["state"] != "idle"),
            "decoding_slots": sum(1 for s in slots_out if s["state"] == "decoding"),
            "prefilling_slots": sum(1 for s in slots_out if s["state"] == "prefilling"),
            "kv_pool_used": self.allocated_tokens(),
            "kv_pool_cap": self.kv_pool_tokens,
            "slot_max_ctx": self.slot_max_ctx,
            "slots": slots_out,
        }
