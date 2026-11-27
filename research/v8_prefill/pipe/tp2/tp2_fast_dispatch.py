"""ctypes wrapper for libtp2_fast_dispatch.dylib (minimal C/NEON hot-loop dispatch for TP2 decode).

Eliminates per-cycle Python/NumPy/PyTorch overhead (~4-7 ms/cycle):
  - Drafter pre-run prep (RoPE, feat fill, attention mask, anchor)
  - Drafter ring K/V commit across all layers
  - Drafter shared-head prep (hidden / normw -> hx + fp16 RMS row factor)
  - Zero-copy NEON top-k on 7 x 248,320 fp16 + BF16/FP16 selector + exact build_tree()
  - Zero-copy NEON top-k + presence/DRY/temp/min_p/top_p sampling distribution on 248K fp16
  - Zero-allocation embedding gather+transpose straight into ctrl->emb SHM
"""
from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

import numpy as np

C_VOID_P = ctypes.c_void_p
C_I32 = ctypes.c_int32
C_I64 = ctypes.c_int64
C_F32 = ctypes.c_float
C_F64 = ctypes.c_double
C_I32_P = ctypes.POINTER(C_I32)
C_I64_P = ctypes.POINTER(C_I64)
C_F32_P = ctypes.POINTER(C_F32)
C_F64_P = ctypes.POINTER(C_F64)
C_VP_P = ctypes.POINTER(C_VOID_P)

_LIB_CACHE = None


def load_fast_dispatch_lib(log=print) -> ctypes.CDLL | None:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    here = Path(__file__).resolve().parent
    src = here / "tp2_fast_dispatch.c"
    dylib = here / "libtp2_fast_dispatch.dylib"
    if not dylib.exists() or (src.exists() and src.stat().st_mtime > dylib.stat().st_mtime):
        if not src.exists():
            return None
        try:
            subprocess.run(
                ["xcrun", "clang", "-O3", "-Wall", "-Wextra", "-shared", "-fPIC", "-o", str(dylib), str(src), "-lm"],
                check=True,
                capture_output=True,
                text=True,
            )
        except Exception as e:  # noqa: BLE001
            log(f"tp2_fast: build failed ({e}); using Python dispatch")
            return None
    try:
        lib = ctypes.CDLL(str(dylib))
    except OSError as e:
        log(f"tp2_fast: dlopen failed ({e}); using Python dispatch")
        return None

    lib.tp2_drafter_prep.restype = None
    lib.tp2_drafter_prep.argtypes = [
        C_VP_P, C_I64_P, C_I32,
        C_VOID_P, C_I64, C_I64, C_F32, C_I32,
        C_VOID_P, C_VOID_P, C_I32, C_I64,
        C_VOID_P, C_VOID_P, C_I32, C_I64,
        C_F64, C_I64, C_I32,
        C_VOID_P, C_I32, C_I64,
        C_I64_P, C_I32, C_I32,
        C_VOID_P, C_VOID_P, C_I64,
    ]

    lib.tp2_drafter_commit_ring.restype = None
    lib.tp2_drafter_commit_ring.argtypes = [
        C_I32, C_I32, C_I32, C_I32, C_I32,
        C_I64_P, C_I64_P,
        C_VP_P, C_VP_P,
        C_I64, C_I64, C_I64, C_I64,
        C_VP_P, C_VP_P,
        C_I64, C_I64, C_I64, C_I64,
    ]

    lib.tp2_drafter_head_prep.restype = None
    lib.tp2_drafter_head_prep.argtypes = [
        C_VOID_P, C_I64, C_I64,
        C_F32_P,
        C_VOID_P, C_I64, C_I64,
        C_I32, C_I32,
        C_F32_P,
    ]

    lib.tp2_drafter_topk_tree.restype = None
    lib.tp2_drafter_topk_tree.argtypes = [
        C_VOID_P, C_I64, C_I32,
        C_F32_P,
        C_VOID_P, C_I64, C_I64,
        C_VOID_P, C_VOID_P, C_I32,
        C_I32, C_I32, C_I32, C_I32, C_I32, C_F64,
        C_I32_P, C_I64_P, C_I32_P, C_I32_P,
    ]

    lib.tp2_drafter_tree_from_topk.restype = None
    lib.tp2_drafter_tree_from_topk.argtypes = [
        C_VOID_P, C_VOID_P,
        C_F32_P,
        C_VOID_P, C_I64, C_I64,
        C_VOID_P, C_VOID_P, C_I32,
        C_I32, C_I32, C_I32, C_I32, C_I32, C_F64,
        C_I32_P, C_I64_P, C_I32_P, C_I32_P,
    ]

    lib.tp2_sample_dist_f16.restype = C_I32
    lib.tp2_sample_dist_f16.argtypes = [
        C_VOID_P, C_I32,
        C_F64, C_F64, C_I32,
        C_F64_P, C_F64,
        C_I32_P, C_F64_P, C_I32,
        C_F64,
        C_I64_P, C_F64_P,
    ]

    lib.tp2_sample_dist_topk.restype = C_I32
    lib.tp2_sample_dist_topk.argtypes = [
        C_VOID_P, C_VOID_P, C_I32,
        C_F64, C_F64,
        C_F64_P, C_F64,
        C_I32_P, C_F64_P, C_I32,
        C_F64,
        C_I64_P, C_F64_P,
    ]

    lib.tp2_gather_emb_ht.restype = None
    lib.tp2_gather_emb_ht.argtypes = [C_VOID_P, C_I64_P, C_I32, C_I32, C_VOID_P]

    _LIB_CACHE = lib
    return lib


def _torch_sel_dtype(t) -> int:
    import torch
    if t.dtype == torch.bfloat16:
        return 2
    if t.dtype == torch.float16:
        return 1
    if t.dtype == torch.float32:
        return 0
    raise TypeError(f"Unsupported selector dtype: {t.dtype}")


class FastDispatch:
    """Zero-copy C/NEON decode-loop dispatcher attached to Tp2Verifier."""

    def __init__(self, drafter, emb: np.ndarray, cli=None, log=print):
        self.lib = load_fast_dispatch_lib(log=log)
        if self.lib is None:
            raise RuntimeError("libtp2_fast_dispatch.dylib unavailable")
        self.d = drafter
        self.emb = emb
        self.cli = cli
        self.log = log

        # Pre-allocated scratch buffers (zero per-cycle allocations)
        self._out_parent = np.zeros(32, dtype=np.int32)
        self._out_tok = np.zeros(32, dtype=np.int64)
        self._out_depth = np.zeros(32, dtype=np.int32)
        self._out_is_chain = np.zeros(1, dtype=np.int32)
        self._out_r = np.zeros(16, dtype=np.float32)
        self._samp_ids = np.zeros(1024, dtype=np.int64)
        self._samp_probs = np.zeros(1024, dtype=np.float64)
        self._dry_toks = np.zeros(64, dtype=np.int32)
        self._dry_pens = np.zeros(64, dtype=np.float64)
        self._row_pos = np.zeros(64, dtype=np.int64)
        self._row_ptrs = (C_VOID_P * 64)()

        # Check whether CoreAIDrafter C-fast path is compatible
        self.can_drafter = False
        self.can_prep = False
        if drafter is not None and hasattr(drafter, "din") and hasattr(drafter, "dout") and hasattr(drafter, "pc"):
            try:
                self._bind_drafter(drafter)
                self.can_drafter = True
            except Exception as e:  # noqa: BLE001
                log(f"tp2_fast: drafter C-bind skipped ({type(e).__name__}: {e}); using C sample+emb only")

    def _bind_drafter(self, d):
        # Selector tables (direct mmap pointer from safetensors torch tensor)
        assert d.pc.is_contiguous() and d.sc.is_contiguous()
        self._sel_dtype = _torch_sel_dtype(d.pc)
        assert _torch_sel_dtype(d.sc) == self._sel_dtype
        self._pc_ptr = int(d.pc.data_ptr())
        self._sc_ptr = int(d.sc.data_ptr())

        # Shared head vs built-in head
        self._shared = bool(getattr(d, "shared", False))
        if self._shared:
            self._normw = np.ascontiguousarray(d.normw, dtype=np.float32)
            hx = d.hx.np
            hid = d.dout["hidden"].np
            hlog = d.hlog.np
            assert hx.dtype == np.float16 and hid.dtype == np.float16 and hlog.dtype == np.float16
            self._hid_ptr = hid.ctypes.data
            self._hid_cs = hid.strides[1] // 2
            self._hid_ts = hid.strides[3] // 2
            self._hx_ptr = hx.ctypes.data
            self._hx_cs = hx.strides[1] // 2
            self._hx_ts = hx.strides[3] // 2
            self._hlog_ptr = hlog.ctypes.data
            self._hlog_rs = hlog.strides[0] // 2
            self._V = int(hlog.shape[1])
        else:
            assert getattr(d, "has_head", False), "drafter has neither shared nor built-in head"
            hlog = d.dout["logits"].np
            assert hlog.dtype == np.float16
            self._hlog_ptr = hlog.ctypes.data
            self._hlog_rs = hlog.strides[0] // 2
            self._V = int(hlog.shape[1])

        hp = d.dout["hp"].np
        assert hp.dtype == np.float16
        self._hp_ptr = hp.ctypes.data
        self._hp_cs = hp.strides[1] // 2
        self._hp_ts = hp.strides[3] // 2

        # Prep + ring-commit buffers (only when unrot is None and standard fp16 layouts)
        if getattr(d, "unrot", None) is None and self.emb.dtype == np.float16 and self.emb.flags.c_contiguous:
            feat = d.din["feat"].np
            cc, cs = d.din["ctx_cos"].np, d.din["ctx_sin"].np
            qc, qs = d.din["q_cos"].np, d.din["q_sin"].np
            mk = d.din["mask"].np
            anc = d.din["anchor"].np
            assert feat.dtype == np.float16 and anc.dtype == np.float16
            self._feat_ptr = feat.ctypes.data
            self._feat_cs = feat.strides[1] // 2
            self._feat_ts = feat.strides[3] // 2
            self._cc_ptr, self._cs_ptr = cc.ctypes.data, cs.ctypes.data
            self._ctx_rf16 = 1 if cc.dtype == np.float16 else 0
            self._ctx_rs = cc.strides[-2] // cc.itemsize
            self._qc_ptr, self._qs_ptr = qc.ctypes.data, qs.ctypes.data
            self._q_rf16 = 1 if qc.dtype == np.float16 else 0
            self._q_rs = qc.strides[-2] // qc.itemsize
            self._mk_ptr = mk.ctypes.data
            self._mk_f16 = 1 if mk.dtype == np.float16 else 0
            self._mk_rs = mk.strides[-2] // mk.itemsize
            self._anc_ptr = anc.ctypes.data
            self._anc_cs = anc.strides[1] // 2

            L = int(d.L)
            self._ring_k = (C_VOID_P * L)(*[d.ring[i][0].ctypes.data for i in range(L)])
            self._ring_v = (C_VOID_P * L)(*[d.ring[i][1].ctypes.data for i in range(L)])
            self._new_k = (C_VOID_P * L)(*[d.dout[f"k_new{i}"].np.ctypes.data for i in range(L)])
            self._new_v = (C_VOID_P * L)(*[d.dout[f"v_new{i}"].np.ctypes.data for i in range(L)])
            rk0, rv0 = d.ring[0]
            nk0, nv0 = d.dout["k_new0"].np, d.dout["v_new0"].np
            assert rk0.dtype == np.float16 and nk0.dtype == np.float16
            self._n_kv = int(rk0.shape[0])
            self._hd = int(rk0.shape[2])
            self._rk_hs, self._rk_ss = rk0.strides[0] // 2, rk0.strides[1] // 2
            self._rv_hs, self._rv_ss = rv0.strides[0] // 2, rv0.strides[1] // 2
            self._nk_hs, self._nk_ts = nk0.strides[0] // 2, nk0.strides[1] // 2
            self._nv_hs, self._nv_ts = nv0.strides[0] // 2, nv0.strides[1] // 2
            self.can_prep = True

    def propose_and_build_tree(
        self, anchor: int, p0: int, n_nodes: int, topc: int, tau: float, top_k: int = 16, use_tree: bool = True
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """Fast C/NEON replacement for d.propose(anchor, p0) + tree_verify.build_tree()."""
        d = self.d
        lib = self.lib
        T, W, R = int(d.T), int(d.W), int(d.R)

        # 1. Flush any pending rows > R, then run drafter ANE body
        d.flush()
        rows, d.pending = d.pending, []
        n_rows = len(rows)
        assert n_rows <= R, (n_rows, R)

        if self.can_prep:
            # Keep references to contiguous row arrays alive across the C call
            kept = []
            for j, (f, p) in enumerate(rows):
                fa = np.ascontiguousarray(f, dtype=np.float16)
                kept.append(fa)
                self._row_ptrs[j] = fa.ctypes.data
                self._row_pos[j] = int(p)
            anc_ptr = self.emb.ctypes.data + int(anchor) * 5120 * 2
            lib.tp2_drafter_prep(
                self._row_ptrs, self._row_pos.ctypes.data_as(C_I64_P), n_rows,
                self._feat_ptr, self._feat_cs, self._feat_ts, float(d.feat_scale), R,
                self._cc_ptr, self._cs_ptr, self._ctx_rf16, self._ctx_rs,
                self._qc_ptr, self._qs_ptr, self._q_rf16, self._q_rs,
                float(d.theta), int(p0), T,
                self._mk_ptr, self._mk_f16, self._mk_rs,
                d.slot_pos.ctypes.data_as(C_I64_P), W, int(d.window),
                anc_ptr, self._anc_ptr, self._anc_cs,
            )
            d.draft_plan.run()
            if n_rows > 0:
                lib.tp2_drafter_commit_ring(
                    int(d.L), n_rows, W, self._n_kv, self._hd,
                    self._row_pos.ctypes.data_as(C_I64_P), d.slot_pos.ctypes.data_as(C_I64_P),
                    self._ring_k, self._ring_v,
                    self._rk_hs, self._rk_ss, self._rv_hs, self._rv_ss,
                    self._new_k, self._new_v,
                    self._nk_hs, self._nk_ts, self._nv_hs, self._nv_ts,
                )
        else:
            # Fallback prep if unrot is active (still uses fast C head prep + topk + build_tree!)
            d._fill(d.din, rows, R)
            from dflash2_drafter_ref import rope_cos_sin
            qpos = np.arange(p0, p0 + T)
            cos, sin = rope_cos_sin(qpos, 128, d.theta)
            d.din["q_cos"].np[:] = cos.numpy()
            d.din["q_sin"].np[:] = sin.numpy()
            mask = np.full((T, W + R + T), -1e4, np.float32)
            ring_vis = (d.slot_pos[None] >= 0) & (np.abs(qpos[:, None] - d.slot_pos[None]) < d.window)
            mask[:, :W][ring_vis] = 0
            for j, (_, p) in enumerate(rows):
                mask[np.abs(qpos - p) < d.window, W + j] = 0
            mask[:, W + R:] = 0
            d.din["mask"].np[:] = mask
            e = np.asarray(d.emb[anchor], np.float32)
            e = d.unrot(e) if d.unrot is not None else e
            d.din["anchor"].np[:] = e.astype(np.float16).reshape(1, -1, 1, 1)
            d.draft_plan.run()
            d._commit(d.dout, rows)

        # 2. Shared target head + NEON top-k + selector + exact build_tree()
        # When TP2 workers expose distributed head_T8 (124K vocab on m6 || 124K on m6b), run head_T8
        # in parallel on both ANEs (~2.2 ms instead of ~6 ms on m6 alone) with 100% bit-exact drafts!
        eff_topc = int(topc) if use_tree else 1
        use_tp2_dh = bool(
            self._shared
            and self.cli is not None
            and getattr(self.cli, "has_draft_head", False)
            and getattr(self.cli, "emb", None) is not None
            and T == 8
            and os.environ.get("TP2_DRAFT_HEAD", "1") == "1"
        )
        if use_tp2_dh:
            lib.tp2_drafter_head_prep(
                self._hid_ptr, self._hid_cs, self._hid_ts,
                self._normw.ctypes.data_as(C_F32_P),
                self.cli.emb.ctypes.data, 8, 1,
                5120, T,
                self._out_r.ctypes.data_as(C_F32_P),
            )
            ids_tk, vals_tk = self.cli.draft_head(T - 1, int(top_k))
            lib.tp2_drafter_tree_from_topk(
                ids_tk.ctypes.data, vals_tk.ctypes.data,
                self._out_r.ctypes.data_as(C_F32_P),
                self._hp_ptr, self._hp_cs, self._hp_ts,
                self._pc_ptr, self._sc_ptr, self._sel_dtype,
                int(anchor), T - 1, int(top_k), int(n_nodes), eff_topc, float(tau),
                self._out_parent.ctypes.data_as(C_I32_P),
                self._out_tok.ctypes.data_as(C_I64_P),
                self._out_depth.ctypes.data_as(C_I32_P),
                self._out_is_chain.ctypes.data_as(C_I32_P),
            )
        else:
            r_ptr = None
            if self._shared:
                lib.tp2_drafter_head_prep(
                    self._hid_ptr, self._hid_cs, self._hid_ts,
                    self._normw.ctypes.data_as(C_F32_P),
                    self._hx_ptr, self._hx_cs, self._hx_ts,
                    5120, T,
                    self._out_r.ctypes.data_as(C_F32_P),
                )
                d.head_plan.run()
                r_ptr = self._out_r.ctypes.data_as(C_F32_P)

            lib.tp2_drafter_topk_tree(
                self._hlog_ptr, self._hlog_rs, self._V,
                r_ptr,
                self._hp_ptr, self._hp_cs, self._hp_ts,
                self._pc_ptr, self._sc_ptr, self._sel_dtype,
                int(anchor), T - 1, int(top_k), int(n_nodes), eff_topc, float(tau),
                self._out_parent.ctypes.data_as(C_I32_P),
                self._out_tok.ctypes.data_as(C_I64_P),
                self._out_depth.ctypes.data_as(C_I32_P),
                self._out_is_chain.ctypes.data_as(C_I32_P),
            )
        m = n_nodes + 1
        return (
            self._out_parent[:m].copy(),
            self._out_tok[:m].copy(),
            self._out_depth[:m].copy(),
            not bool(self._out_is_chain[0]),
        )

    def gather_emb_into(self, tok: np.ndarray, dst_emb_ht: np.ndarray, T: int) -> bool:
        if self.emb.dtype != np.float16 or not self.emb.flags.c_contiguous:
            return False
        t64 = np.ascontiguousarray(tok, dtype=np.int64)
        self.lib.tp2_gather_emb_ht(
            self.emb.ctypes.data,
            t64.ctypes.data_as(C_I64_P),
            int(T),
            5120,
            dst_emb_ht.ctypes.data,
        )
        return True

    def sample_dist(
        self,
        logits_row: np.ndarray,
        temp: float,
        top_p: float,
        top_k: int,
        seen: np.ndarray | None,
        presence: float,
        hist,
        dry,
        min_p: float,
        breakers,
        dry_matches_fn,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Zero-copy NEON top-k + sampling distribution directly on fp16 logits row (when 0 < top_k <= 1024)."""
        if temp <= 0:
            return None
        if logits_row.dtype != np.float16 or not logits_row.flags.c_contiguous:
            return None
        if top_k <= 0 or top_k > 1024:
            return None

        n_dry = 0
        if dry and dry[0] > 0 and hist is not None and len(hist) > dry[2]:
            mult, base, allowed = dry
            for t_id, mm in dry_matches_fn(hist, breakers).items():
                if mm >= allowed and n_dry < 64:
                    self._dry_toks[n_dry] = int(t_id)
                    self._dry_pens[n_dry] = float(mult * (base ** min(mm - allowed, 24)))
                    n_dry += 1

        seen_ptr = seen.ctypes.data_as(C_F64_P) if (presence != 0.0 and seen is not None and seen.dtype == np.float64) else None
        n_keep = self.lib.tp2_sample_dist_f16(
            logits_row.ctypes.data,
            int(logits_row.shape[0]),
            float(temp),
            float(top_p),
            int(top_k),
            seen_ptr,
            float(presence),
            self._dry_toks.ctypes.data_as(C_I32_P),
            self._dry_pens.ctypes.data_as(C_F64_P),
            n_dry,
            float(min_p),
            self._samp_ids.ctypes.data_as(C_I64_P),
            self._samp_probs.ctypes.data_as(C_F64_P),
        )
        return self._samp_ids[:n_keep].copy(), self._samp_probs[:n_keep].copy()

    def sample_dist_topk(
        self,
        ids_row: np.ndarray,
        vals_row: np.ndarray,
        temp: float,
        top_p: float,
        seen: np.ndarray | None,
        presence: float,
        hist,
        dry,
        min_p: float,
        breakers,
        dry_matches_fn,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Ultra-fast (< 1 us/row) sampling distribution from pre-merged RDMA top-K (uint32 ids, float32 vals)."""
        n_dry = 0
        if dry and dry[0] > 0 and hist is not None and len(hist) > dry[2]:
            mult, base, allowed = dry
            for t_id, mm in dry_matches_fn(hist, breakers).items():
                if mm >= allowed and n_dry < 64:
                    self._dry_toks[n_dry] = int(t_id)
                    self._dry_pens[n_dry] = float(mult * (base ** min(mm - allowed, 24)))
                    n_dry += 1

        seen_ptr = seen.ctypes.data_as(C_F64_P) if (presence != 0.0 and seen is not None and seen.dtype == np.float64) else None
        n_keep = self.lib.tp2_sample_dist_topk(
            ids_row.ctypes.data,
            vals_row.ctypes.data,
            int(ids_row.shape[0]),
            float(temp),
            float(top_p),
            seen_ptr,
            float(presence),
            self._dry_toks.ctypes.data_as(C_I32_P),
            self._dry_pens.ctypes.data_as(C_F64_P),
            n_dry,
            float(min_p),
            self._samp_ids.ctypes.data_as(C_I64_P),
            self._samp_probs.ctypes.data_as(C_F64_P),
        )
        return self._samp_ids[:n_keep].copy(), self._samp_probs[:n_keep].copy()
