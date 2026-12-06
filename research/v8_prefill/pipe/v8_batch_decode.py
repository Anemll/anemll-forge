"""Step 1B: True batched V8 decode backend (GPU batched mixer + ANE stateless ffn_L0..63).

Packs B active slots (2 <= B <= 4, up to 8) x 8 verify rows (16..32 rows) into T = 64:
- Each layer L = 0..63:
    1. `libgpu_v8_batch.dylib` (`v8b_mix_layer`): runs RMSNorm + projections (qkv/z/ab/out or q/k/v/o)
       ONCE across all B slots (shared GPU weight read!), per-slot non-destructive GDN recurrence
       or per-slot INT8 KV8 flash-decode (`dec_attn_r4`), writes [5120][64] fp16 directly into ANE `xa`.
    2. ANE `ffn_L<L>` (`T = 64`): stateless MLP + residual ONCE across all B slots, writes `xb`.
    3. Captures tap features (layers 5, 19, 33, 47, 61) from `xb` for each slot's DFlash2 drafter.
- After layer 63: runs `mb.head` (`h8`, 8 rows) once per active slot -> logits [8, vocab] per slot.
- On `accept_batch(slots, accepted_counts)`: runs `v8b_commit_slot` per slot (exact k-step GDN commit
  in < 1 ms) and advances `slot.pos += k`.

Zero ANE recompile required — reuses `ffn_L0..63` and `h8` already compiled in `m6-96k-dec8ts-c1`.
"""
from __future__ import annotations

import ctypes as C_
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

NL = 64
TP = 64
ROWS_PER_SLOT = 8


class V8BatchDecode:
    """True batched GPU-mixer + ANE-FFN decode backend implementing `BatchScheduler`'s backend protocol."""

    def __init__(
        self,
        engine: Any,
        build_dir: Path,
        gpu_manifest: Path,
        engine_dir: Path,
        dylib: str = "libgpu_v8_batch.dylib",
        max_batch: int = 4,
        log=print,
    ):
        import coreai_bridge as B
        import qwen38_kv_cache as KC

        self.engine = engine
        self.mb = engine.model
        self.B = B
        self.KC = KC
        self.log = log
        self.max_batch = int(max_batch)

        man = json.loads((Path(build_dir) / "manifest.json").read_text())
        self.man = man
        self.taps = list(man["taps"])
        gl = json.loads(Path(gpu_manifest).read_text())["layers"]
        self.att = [L["i"] for L in gl if L["kind"] != "gdn"]
        self.gdn = [L["i"] for L in gl if L["kind"] == "gdn"]
        self.glay = (C_.c_int32 * len(self.gdn))(*self.gdn)
        self.alay = (C_.c_int32 * len(self.att))(*self.att)
        self.nconv = 11 * 10240
        self.npend = 48 * 25 * 128

        # Collect stateless T=64 ffn_L0..63 entries already loaded on CoreAIQwenBridge
        fns: dict[int, Any] = {}
        for ch in self.mb.chunks:
            for name, fn in ch["fns"].items():
                if name.startswith("ffn_L") and name[5:].isdigit():
                    fns[int(name[5:])] = fn
        if sorted(fns) != list(range(NL)):
            raise RuntimeError(f"V8BatchDecode requires stateless ffn_L0..63 entries (found {len(fns)})")

        # Ping-pong [1, 5120, 1, 64] fp16 IOSurface buffers shared zero-copy between GPU mixer and ANE FFN
        f0 = fns[0]
        self.xa = f0.buffer("input", "x")   # GPU mixer out -> ANE ffn_L in
        self.xb = f0.buffer("output", "y")  # ANE ffn_L out -> next layer GPU mixer in
        assert list(self.xa.strides) == [5120 * TP, TP, TP, 1], self.xa.strides
        assert list(self.xb.strides) == [5120 * TP, TP, TP, 1], self.xb.strides
        self.ffn_plans = [B.Plan([fns[i].bind({"x": self.xa}, {"y": self.xb})]) for i in range(NL)]

        # Reuse target head (h8, 8 rows per call)
        h = self.mb.head
        self.hx = h.buffer("input", "x")
        self.hout = {n_: h.buffer("output", n_) for n_ in h.output_names}
        self.hplan = B.Plan([h.bind({"x": self.hx}, self.hout)])

        # Load libgpu_v8_batch.dylib
        dylib_path = Path(engine_dir) / dylib
        if not dylib_path.is_file():
            raise FileNotFoundError(
                f"{dylib_path} not built yet (build with: zsh {engine_dir}/build_engines.sh batch)"
            )
        g = C_.CDLL(str(dylib_path))
        g.v8b_init.restype = C_.c_int32
        g.v8b_init.argtypes = [C_.c_char_p, C_.c_char_p, C_.c_int32, C_.c_int32]
        g.v8b_wrap.restype, g.v8b_wrap.argtypes = C_.c_int32, [C_.c_void_p, C_.c_size_t]
        g.v8b_unwrap.restype, g.v8b_unwrap.argtypes = C_.c_int32, [C_.c_int32]
        g.v8b_kv8_clear.restype, g.v8b_kv8_clear.argtypes = C_.c_int32, [C_.c_int32, C_.c_int32]
        g.v8b_kv8_seg.restype, g.v8b_kv8_seg.argtypes = C_.c_int32, [C_.c_int32] * 8
        g.v8b_state_in.restype = C_.c_double
        g.v8b_state_in.argtypes = [C_.c_int32, C_.c_int32, C_.POINTER(C_.c_int32), C_.POINTER(C_.c_int32), C_.POINTER(C_.c_int32)]
        g.v8b_state_out.restype = C_.c_double
        g.v8b_state_out.argtypes = [
            C_.c_int32, C_.c_int32, C_.POINTER(C_.c_int32),
            C_.POINTER(C_.c_int32), C_.POINTER(C_.c_int32), C_.POINTER(C_.c_int32),
            C_.c_int32, C_.c_int32,
        ]
        g.v8b_commit_slot.restype = C_.c_double
        g.v8b_commit_slot.argtypes = [C_.c_int32, C_.c_int32, C_.POINTER(C_.c_int32), C_.c_int32]
        if hasattr(g, "v8b_commit_batch_async"):
            g.v8b_commit_batch_async.restype = C_.c_int32
            g.v8b_commit_batch_async.argtypes = [
                C_.c_int32, C_.POINTER(C_.c_int32), C_.POINTER(C_.c_int32), C_.c_int32, C_.POINTER(C_.c_int32)
            ]
        if hasattr(g, "v8b_commit_batch_tree_async"):
            g.v8b_commit_batch_tree_async.restype = C_.c_int32
            g.v8b_commit_batch_tree_async.argtypes = [
                C_.c_int32,
                C_.POINTER(C_.c_int32),
                C_.POINTER(C_.c_int32),
                C_.POINTER(C_.c_int32),
                C_.POINTER(C_.c_int32),
                C_.c_int32,
                C_.POINTER(C_.c_int32),
                C_.c_int32,
                C_.POINTER(C_.c_int32),
            ]
        g.v8b_mix_layer.restype = C_.c_double
        g.v8b_mix_layer.argtypes = [
            C_.c_int32, C_.c_int32, C_.POINTER(C_.c_int32), C_.POINTER(C_.c_int32), C_.c_int32, C_.c_int32
        ]
        if hasattr(g, "v8b_mix_layer_tree"):
            g.v8b_mix_layer_tree.restype = C_.c_double
            g.v8b_mix_layer_tree.argtypes = [
                C_.c_int32,
                C_.c_int32,
                C_.POINTER(C_.c_int32),
                C_.POINTER(C_.c_int32),
                C_.POINTER(C_.c_int32),
                C_.POINTER(C_.c_int32),
                C_.POINTER(C_.c_uint32),
                C_.POINTER(C_.c_uint32),
                C_.c_int32,
                C_.c_int32,
            ]
        if hasattr(g, "v8b_lm_head_init"):
            g.v8b_lm_head_init.restype = C_.c_int32
            g.v8b_lm_head_init.argtypes = [C_.c_char_p, C_.c_char_p]
            g.v8b_lm_head_out_ptr.restype = C_.c_void_p
            g.v8b_lm_head_out_ptr.argtypes = []
            g.v8b_lm_head.restype = C_.c_double
            g.v8b_lm_head.argtypes = [C_.c_int32, C_.c_int32]
        self.g = g
        self.supports_tree = hasattr(g, "v8b_mix_layer_tree") and hasattr(g, "v8b_commit_batch_tree_async")

        lmax = max(self.mb.ladder)
        nl = g.v8b_init(str(gpu_manifest).encode(), str(engine_dir).encode(), self.max_batch, lmax)
        if nl != NL:
            raise RuntimeError(f"v8b_init failed (returned {nl}, expected {NL})")

        self.wa = g.v8b_wrap(self.xa.address, self.xa.nbytes)
        self.wb = g.v8b_wrap(self.xb.address, self.xb.nbytes)
        assert self.wa >= 0 and self.wb >= 0

        # Optional batched GPU LM head (A2: streams 606 MiB ONCE across all B slots instead of B x ANE h8)
        self.gpu_head_v = 0
        self.gpu_head_out: np.ndarray | None = None
        if hasattr(g, "v8b_lm_head_init") and os.environ.get("V8B_GPU_HEAD", "1") != "0":
            tdir = Path(gpu_manifest).parent
            bp, mp = tdir / "lm_head_4b.bin", tdir / "lm_head_meta.bin"
            if bp.is_file() and mp.is_file():
                hv = g.v8b_lm_head_init(str(bp).encode(), str(mp).encode())
                if hv > 0:
                    ptr = g.v8b_lm_head_out_ptr()
                    assert ptr, "v8b_lm_head_out_ptr returned NULL"
                    self.gpu_head_v = int(hv)
                    self.gpu_head_out = np.ctypeslib.as_array(
                        (C_.c_uint16 * (TP * self.gpu_head_v)).from_address(ptr)
                    ).view(np.float16).reshape(TP, self.gpu_head_v)

        # Per-slot tracking: wrapped KV segment handles, wrapped GDN bridge handles, and state authority
        self._slot_kv_sig: dict[int, tuple] = {}
        self._slot_kv_handles: dict[int, list[int]] = {}
        self._slot_sth: dict[int, list[dict[str, Any]]] = {}
        self._slot_sth_sig: dict[int, tuple] = {}
        self._gpu_gdn_live: set[int] = set()  # slots whose latest GDN state lives in libgpu_v8_batch

        head_str = f"GPU batched head (V={self.gpu_head_v})" if self.gpu_head_out is not None else "ANE h8"
        self.log(
            f"[batch] V8BatchDecode ready ({dylib}, {nl} layers, max_slots={self.max_batch}, "
            f"T=64 ANE ffn_L, tree8={self.supports_tree}, head={head_str})"
        )

    @classmethod
    def try_create(cls, engine, build_dir, gpu_manifest, engine_dir, max_batch=4, log=print):
        return cls(engine, build_dir, gpu_manifest, engine_dir, max_batch=max_batch, log=log)

    def _where(self, layer: int) -> tuple[int, int]:
        ci = layer // 4
        return ci, layer - self.man["chunks"][ci]["layers"][0]

    def _ensure_slot_kv(self, slot) -> None:
        """Register (or re-register after growth) `slot`'s INT8 KV8 segments with libgpu_v8_batch (leak-free)."""
        mb, g = self.mb, self.g
        starts = self.KC.seg_starts(mb.kv_seg, mb.cap(slot.ctx))
        sig = tuple(
            slot.kv[self._where(Lk)[0]][f"k{self._where(Lk)[1]}_{gi}"][0].address
            for Lk in self.att
            for gi in range(len(starts) - 1)
        )
        if self._slot_kv_sig.get(slot.slot_id) == sig:
            return
        old_h = self._slot_kv_handles.get(slot.slot_id, [])
        new_h: list[int] = []
        for Lk in self.att:
            ci, j = self._where(Lk)
            assert g.v8b_kv8_clear(slot.slot_id, Lk) == 0
            for gi in range(len(starts) - 1):
                bk = slot.kv[ci][f"k{j}_{gi}"][0]
                bks = slot.kv[ci][f"ks{j}_{gi}"][0]
                bv = slot.kv[ci][f"v{j}_{gi}"][0]
                bvs = slot.kv[ci][f"vs{j}_{gi}"][0]
                rows = starts[gi + 1] - starts[gi]
                h4 = [g.v8b_wrap(b_.address, b_.nbytes) for b_ in (bk, bks, bv, bvs)]
                assert min(h4) >= 0
                new_h.extend(h4)
                assert g.v8b_kv8_seg(slot.slot_id, Lk, starts[gi], rows, *h4) > 0
        for h_ in old_h:
            assert g.v8b_unwrap(h_) == 0
        self._slot_kv_handles[slot.slot_id] = new_h
        self._slot_kv_sig[slot.slot_id] = sig

    def _ensure_slot_sth(self, slot) -> list[dict[str, Any]]:
        """Wrap `slot`'s CoreAIQwenBridge ping-pong GDN buffers once for GPU <-> bridge sync."""
        sig = tuple(slot.stb[ci][par][f"rec{j}"].address for ci, j in (self._where(L) for L in self.gdn) for par in (0, 1))
        if self._slot_sth_sig.get(slot.slot_id) == sig:
            return self._slot_sth[slot.slot_id]
        g = self.g
        sth = []
        for par in (0, 1):
            hs = {"conv": [], "rec": [], "pend": []}
            for L in self.gdn:
                ci, j = self._where(L)
                for nm in ("conv", "rec", "pend"):
                    b_ = slot.stb[ci][par][f"{nm}{j}"]
                    h_ = g.v8b_wrap(b_.address, b_.nbytes)
                    assert h_ >= 0
                    hs[nm].append(h_)
            sth.append({nm: (C_.c_int32 * len(v))(*v) for nm, v in hs.items()})
        self._slot_sth[slot.slot_id] = sth
        self._slot_sth_sig[slot.slot_id] = sig
        return sth

    def sync_slot_from_bridge(self, slot) -> None:
        """Copy `slot`'s authoritative GDN state from CoreAIQwenBridge into libgpu_v8_batch."""
        if slot.slot_id in self._gpu_gdn_live:
            return
        if slot.pending != 0:
            raise RuntimeError(f"slot {slot.slot_id} has pending={slot.pending} uncommitted bridge rows")
        sth = self._ensure_slot_sth(slot)
        st = sth[slot.par]
        dt = self.g.v8b_state_in(slot.slot_id, len(self.gdn), self.glay, st["conv"], st["rec"])
        assert dt >= 0, f"v8b_state_in failed ({dt})"
        self._gpu_gdn_live.add(slot.slot_id)

    def sync_slot_to_bridge(self, slot) -> None:
        """Copy `slot`'s authoritative GDN state from libgpu_v8_batch back to CoreAIQwenBridge."""
        if slot.slot_id not in self._gpu_gdn_live:
            return
        sth = self._ensure_slot_sth(slot)
        st = sth[slot.par]
        dt = self.g.v8b_state_out(
            slot.slot_id, len(self.gdn), self.glay, st["conv"], st["rec"], st["pend"], self.nconv, self.npend
        )
        assert dt >= 0, f"v8b_state_out failed ({dt})"
        slot.pending = 0
        self._gpu_gdn_live.discard(slot.slot_id)

    def can_batch_slots(self, slots) -> bool:
        """All slots in a batched step must have either GPU-live GDN state or pending == 0 on bridge."""
        return len(slots) <= self.max_batch and all(
            (s.slot_id in self._gpu_gdn_live) or (s.pending == 0) for s in slots
        )

    # ---- BatchScheduler backend protocol ----
    def verify_batch(
        self,
        slots: list[Any],
        blocks: list[list[int]],
        trees: list[tuple[list[int], list[int], int, int]] | None = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Run ONE batched forward pass (64 layers GPU mixer + ANE ffn_L) across `slots` (8 rows/slot).
        When `trees` is provided (per-slot `(parent8, depth8, am0, am1)`), uses unified tree8+chain8 kernels."""
        B = len(slots)
        assert 1 <= B <= self.max_batch and B * ROWS_PER_SLOT <= TP
        for slot in slots:
            self._ensure_slot_kv(slot)
            self.sync_slot_from_bridge(slot)

        # Pack embeddings of all B slots into self.xb [1, 5120, 1, 64] (layer 0 reads self.wb)
        xb_np = self.xb.np
        xb_np[:] = 0
        for b, blk in enumerate(blocks):
            n_b = len(blk)
            assert 1 <= n_b <= ROWS_PER_SLOT
            xb_np[0, :, 0, b * ROWS_PER_SLOT : b * ROWS_PER_SLOT + n_b] = self.mb.emb[blk].T

        slot_ids_c = (C_.c_int32 * B)(*(s.slot_id for s in slots))
        p0s_c = (C_.c_int32 * B)(*(s.pos for s in slots))
        use_tree_fn = trees is not None and self.supports_tree
        if use_tree_fn:
            parents_flat = []
            depths_flat = []
            am0s = []
            am1s = []
            for par, dep, lo, hi in trees:
                p_pad = (list(par) + list(range(len(par) - 1, 7)))[:8]
                d_pad = (list(dep) + list(range(len(dep), 8)))[:8]
                parents_flat.extend(int(x) for x in p_pad)
                depths_flat.extend(int(x) for x in d_pad)
                am0s.append(int(lo) & 0xFFFFFFFF)
                am1s.append(int(hi) & 0xFFFFFFFF)
            par_c = (C_.c_int32 * (B * 8))(*parents_flat)
            dep_c = (C_.c_int32 * (B * 8))(*depths_flat)
            am0_c = (C_.c_uint32 * B)(*am0s)
            am1_c = (C_.c_uint32 * B)(*am1s)

        tap_set = set(self.taps)
        captured_taps: dict[int, np.ndarray] = {}

        # 64 layers: GPU batched mixer (xb -> xa) + ANE ffn_L (xa -> xb)
        for L in range(NL):
            if use_tree_fn:
                dt = self.g.v8b_mix_layer_tree(L, B, slot_ids_c, p0s_c, par_c, dep_c, am0_c, am1_c, self.wb, self.wa)
            else:
                dt = self.g.v8b_mix_layer(L, B, slot_ids_c, p0s_c, self.wb, self.wa)
            if dt < 0:
                raise RuntimeError(f"v8b_mix_layer(L={L}, B={B}, tree={use_tree_fn}) failed with {dt}")
            self.ffn_plans[L].run()
            if L in tap_set:
                captured_taps[L] = np.array(xb_np[0, :, 0, : B * ROWS_PER_SLOT], dtype=np.float16)

        # Batched GPU LM head (ONCE for all B slots) or fallback to ANE h8 per slot
        logits_list: list[np.ndarray] = []
        if self.gpu_head_out is not None:
            dt_h = self.g.v8b_lm_head(B, self.wb)
            if dt_h < 0:
                raise RuntimeError(f"v8b_lm_head(B={B}) failed with {dt_h}")
            for b, blk in enumerate(blocks):
                r0 = b * ROWS_PER_SLOT
                logits_list.append(np.array(self.gpu_head_out[r0 : r0 + len(blk)]))
        else:
            hx_np = self.hx.np
            hlog_np = self.hout["logits"].np
            for b, blk in enumerate(blocks):
                hx_np[:] = 0
                hx_np[0, :, 0, :ROWS_PER_SLOT] = xb_np[0, :, 0, b * ROWS_PER_SLOT : (b + 1) * ROWS_PER_SLOT]
                self.hplan.run()
                logits_list.append(np.array(hlog_np[: len(blk)]))

        # Assemble per-slot drafter tap features [8, len(taps) * 5120] fp16
        feats_list: list[np.ndarray] = []
        for b, blk in enumerate(blocks):
            r0 = b * ROWS_PER_SLOT
            r1 = r0 + len(blk)
            feats_list.append(np.concatenate([captured_taps[L][:, r0:r1].T for L in self.taps], axis=1))

        return logits_list, feats_list

    def accept_batch(
        self,
        slots: list[Any],
        accepted_counts: list[int],
        paths: list[list[int]] | None = None,
    ) -> None:
        """Exact per-slot tree/chain GDN commit + GPU KV8 compaction (single async concurrent Metal CB)."""
        B = len(slots)
        if paths is not None and self.supports_tree:
            s_arr = (C_.c_int32 * B)(*(s.slot_id for s in slots))
            k_arr = (C_.c_int32 * B)(*(int(k) for k in accepted_counts))
            p0_arr = (C_.c_int32 * B)(*(int(s.pos) for s in slots))
            pflat: list[int] = []
            for p_ in paths:
                pp = (list(p_) + [0] * 8)[:8]
                pflat.extend(int(x) for x in pp)
            pf_arr = (C_.c_int32 * (B * 8))(*pflat)
            rc = self.g.v8b_commit_batch_tree_async(
                B, s_arr, k_arr, pf_arr, p0_arr, len(self.gdn), self.glay, len(self.att), self.alay
            )
            if rc < 0:
                raise RuntimeError(f"v8b_commit_batch_tree_async failed with {rc}")
        elif hasattr(self.g, "v8b_commit_batch_async"):
            s_arr = (C_.c_int32 * B)(*(s.slot_id for s in slots))
            k_arr = (C_.c_int32 * B)(*(int(k) for k in accepted_counts))
            rc = self.g.v8b_commit_batch_async(B, s_arr, k_arr, len(self.gdn), self.glay)
            if rc < 0:
                raise RuntimeError(f"v8b_commit_batch_async failed with {rc}")
        else:
            for slot, k in zip(slots, accepted_counts):
                dt = self.g.v8b_commit_slot(slot.slot_id, len(self.gdn), self.glay, int(k))
                if dt < 0:
                    raise RuntimeError(f"v8b_commit_slot(slot={slot.slot_id}, k={k}) failed with {dt}")
        for slot, k in zip(slots, accepted_counts):
            slot.pos += int(k)
            slot.pending = 0
            slot.hi = max(slot.hi, slot.pos)
            if self.engine.model is not None and getattr(self.engine, "_batch_active_slot_id", None) == slot.slot_id:
                self.engine.model.pos = slot.pos
                self.engine.model.pending = 0
                self.engine.model.hi = max(self.engine.model.hi, slot.pos)
