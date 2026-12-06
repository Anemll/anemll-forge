"""Tier B2: Fused 8-layer batched ANE decode + batched GPU KV8 attention + batched GPU LM head.

Uses the shared-weight `m6-batch-c1` build (8 packages x 8 layers, each containing
`dva_B{S}`, `dvba_B{S}`, `dvb_B{S}`, `tdva_B{S}`, `tdvba_B{S}` for S in {1, 2, 4}):
  - For each package f = 0..7 (24 ANE calls + 16 GPU KV8 attention calls for all 64 layers):
      1. ANE `dva_B{S}` (or `tdva_B{S}`): 3 batched GDN layers + FFNs + attention Q/K/V/RoPE
      2. GPU `v8b_dec_attn_batch` (layer 8f+3): INT8 KV8 append + `dec_attn_r4` (chain8/tree8) + gate
      3. ANE `dvba_B{S}` (or `tdvba_B{S}`): layer 8f+3 O+FFN + 3 batched GDN layers + FFNs + Q/K/V/RoPE
      4. GPU `v8b_dec_attn_batch` (layer 8f+7): INT8 KV8 append + `dec_attn_r4` (chain8/tree8) + gate
      5. ANE `dvb_B{S}`: layer 8f+7 O+FFN -> residual `y` feeds directly into package f+1
  - After package 7: batched GPU LM head (`v8b_lm_head_strided`) runs ONCE across all B slots.
  - Zero-copy ping-pong GDN state on ANE IOSurfaces in steady state (0 bytes copied per step);
    lazy commit on `accept_batch` handles both chain8 and arbitrary tree8 paths in < 0.1 ms.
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
N_PKGS = 8
N_GROUPS = 16
ROWS_PER_SLOT = 8
NV = 48
DK = 128
DV = 128


def _make_lazy_mats(path: list[int] | None) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Build (conv_sel [3,11], commit [1,8,1], commit_last [1,8,1], has_pending) fp16 arrays."""
    csel = np.zeros((3, 11), np.float16)
    cm = np.zeros((1, 8, 1), np.float16)
    cl = np.zeros((1, 8, 1), np.float16)
    if not path:
        csel[0, 0] = 1.0
        csel[1, 1] = 1.0
        csel[2, 2] = 1.0
        return csel, cm, cl, False
    seq = [0, 1, 2] + [3 + int(r) for r in path]
    for r in range(3):
        csel[r, seq[-3 + r]] = 1.0
    for r in path:
        cm[0, int(r), 0] = 1.0
    cl[0, int(path[-1]), 0] = 1.0
    return csel, cm, cl, True


def _chain_masks() -> tuple[np.ndarray, np.ndarray]:
    anc = np.tril(np.ones((8, 8), np.float16))
    ctap = np.zeros((4, 8, 11), np.float16)
    for t in range(4):
        for r in range(8):
            ctap[t, r, r + t] = 1.0
    return anc, ctap


def _tree_masks(parent: list[int]) -> tuple[np.ndarray, np.ndarray]:
    T = 8
    anc = np.zeros((T, T), np.float16)
    paths: list[list[int]] = []
    for i in range(T):
        p: list[int] = []
        j = i
        while j >= 0:
            anc[i, j] = 1.0
            p.append(j)
            j = int(parent[j])
        paths.append(p[::-1])
    ctap = np.zeros((4, T, T + 3), np.float16)
    for i in range(T):
        seq = [0, 1, 2] + [3 + r for r in paths[i]]
        for t in range(4):
            ctap[t, i, seq[len(seq) - 4 + t]] = 1.0
    return anc, ctap


def _flush_lazy_numpy(
    conv: np.ndarray,
    rec: np.ndarray,
    pend: np.ndarray,
    csel: np.ndarray,
    cm: np.ndarray,
    cl: np.ndarray,
) -> None:
    """Apply pending lazy GDN commit in-place on a single slot's bridge buffers (conv/rec/pend)."""
    # conv: (11, 10240) fp16 -> new rows 0..2 = csel @ conv, rows 3..10 = 0
    c3 = (csel.astype(np.float32) @ conv.astype(np.float32)).astype(np.float16)
    conv[:3] = c3
    conv[3:] = 0

    # rec: (48, 128, 128) fp16, pend: (48, 25, 128) fp16
    rc = rec.astype(np.float32)
    pd = pend.astype(np.float32)
    kp = pd[:, 0:8, 0:DK]
    up = pd[:, 8:16, 0:DV]
    wkp = pd[:, 16:24, 0:DK]
    cum_p = pd[:, 24:25, 0:8].reshape(NV, 8, 1)
    cm_f = cm.astype(np.float32)  # (1, 8, 1)
    cl_f = cl.astype(np.float32)  # (1, 8, 1)
    total = (cum_p * cl_f).sum(axis=1, keepdims=True)  # (48, 1, 1)
    kd = kp * cm_f * np.exp(np.minimum(total - cum_p, 0.0))  # (48, 8, 128)
    s1 = rc * np.exp(total) + np.matmul(kd.transpose(0, 2, 1), up - np.matmul(wkp, rc))
    rec[:] = s1.astype(np.float16)
    pend[:] = 0


class _Bucket:
    """Pre-bound ANE + GPU state for a fixed batch bucket S in {1, 2, 4}."""

    def __init__(
        self,
        S: int,
        models: list[Any],
        pkg_infos: list[dict[str, Any]],
        include_tree: bool,
        g: C_.CDLL,
        B_mod: Any,
        taps: list[int],
    ):
        self.S = S
        self.T = S * ROWS_PER_SLOT
        self.include_tree = include_tree
        self.par = 0

        fa0 = models[0].function(f"dva_B{S}")
        self.inp: dict[str, tuple[Any, np.ndarray]] = {}
        for nm in ("x", "cos", "sin", "conv_sel", "commit", "commit_last"):
            b = fa0.buffer("input", nm)
            self.inp[nm] = (b, b.np)
        if include_tree:
            tfa0 = models[0].function(f"tdva_B{S}")
            for nm in ("anc", "ctap"):
                b = tfa0.buffer("input", nm)
                self.inp[nm] = (b, b.np)

        # Double-buffered ANE GDN state across 16 groups (each group has 3 GDN layers j=0,1,2)
        self.stb: list[list[dict[str, Any]]] = []
        self.stw: list[list[dict[str, np.ndarray]]] = []
        self.files: list[dict[str, Any]] = []
        self.tap_bufs: dict[int, np.ndarray] = {}

        for f in range(N_PKGS):
            m = models[f]
            info = pkg_infos[f]
            fa = m.function(f"dva_B{S}")
            fba = m.function(f"dvba_B{S}")
            fb = m.function(f"dvb_B{S}")
            tfa = m.function(f"tdva_B{S}") if include_tree else None
            tfba = m.function(f"tdvba_B{S}") if include_tree else None

            ao = {n: fa.buffer("output", n) for n in fa.output_names if not n.endswith("_out")}
            bao = {n: fba.buffer("output", n) for n in fba.output_names if not n.endswith("_out")}
            bo = {"y": fb.buffer("output", "y")}
            o_ba = fba.buffer("input", "o")
            o_b = fb.buffer("input", "o")

            # Verify identical strides across packages & tree variants
            if tfa is not None:
                for n in ao:
                    assert list(tfa.spec("output", n)["strides"]) == list(ao[n].strides), (f, "tdva", n)
                for n in bao:
                    assert list(tfba.spec("output", n)["strides"]) == list(bao[n].strides), (f, "tdvba", n)

            # Map DFlash2 tap outputs
            g0_taps = info["groups"][0]["gdn_taps"]
            g1_taps = info["groups"][1]["gdn_taps"]
            for lt in g0_taps:
                self.tap_bufs[lt] = ao[f"tap{lt}"].np
            if info.get("y_prev_tap") and info.get("y_prev_layer") is not None:
                self.tap_bufs[int(info["y_prev_layer"])] = bao["y_prev"].np
            for lt in g1_taps:
                self.tap_bufs[lt] = bao[f"tap{lt}"].np
            if info.get("y_last_tap") and info.get("y_last_layer") is not None:
                self.tap_bufs[int(info["y_last_layer"])] = bo["y"].np

            # Allocate par=0,1 GDN state buffers for group 0 (ci=2f) and group 1 (ci=2f+1)
            for fn_g in (fa, fba):
                g_names = [f"{nm}{j}" for j in (0, 1, 2) for nm in ("conv", "rec", "pend")]
                sb = [{n: fn_g.buffer("input", n) for n in g_names} for _ in range(2)]
                sw = [{n: b_.np for n, b_ in s_.items()} for s_ in sb]
                for s_ in sw:
                    for arr in s_.values():
                        arr[:] = 0
                self.stb.append(sb)
                self.stw.append(sw)

            w = lambda b_: g.v8b_wrap(b_.address, b_.nbytes)  # noqa: E731
            ha = (w(ao["q"]), w(ao["g"]), w(ao["kt"]), w(ao["vt"]), w(o_ba))
            hba = (w(bao["q"]), w(bao["g"]), w(bao["kt"]), w(bao["vt"]), w(o_b))
            assert min(ha) >= 0 and min(hba) >= 0

            self.files.append(
                {
                    "fa": fa,
                    "fba": fba,
                    "fb": fb,
                    "tfa": tfa,
                    "tfba": tfba,
                    "ao": ao,
                    "bao": bao,
                    "bo": bo,
                    "o_ba": o_ba,
                    "o_b": o_b,
                    "Ha": ha,
                    "Hba": hba,
                    "att0": 8 * f + 3,
                    "att1": 8 * f + 7,
                }
            )

        assert all(t in self.tap_bufs for t in taps), f"missing taps: {set(taps) - set(self.tap_bufs)}"

        # Strides in halves for GPU attention kernels
        a0 = self.files[0]["ao"]
        o0 = self.files[0]["o_ba"]
        for F_ in self.files:
            for n in ("q", "g", "kt", "vt"):
                assert list(F_["ao"][n].strides) == list(a0[n].strides), n
                assert list(F_["bao"][n].strides) == list(a0[n].strides), n
            assert list(F_["o_ba"].strides) == list(o0.strides)
            assert list(F_["o_b"].strides) == list(o0.strides)
        self.st9 = (C_.c_uint32 * 9)(
            a0["q"].strides[0],
            a0["q"].strides[1],
            a0["kt"].strides[0],
            a0["kt"].strides[1],
            a0["vt"].strides[0],
            a0["vt"].strides[1],
            a0["g"].strides[0],
            a0["g"].strides[1],
            o0.strides[1],
        )

        # Wrap final layer output y for batched GPU LM head
        y_last = self.files[-1]["bo"]["y"]
        self.hy_last = g.v8b_wrap(y_last.address, y_last.nbytes)
        assert self.hy_last >= 0
        self.y_stride = int(y_last.strides[1])

        # Pre-build ANE plans for chain/tree x par={0,1}
        self.plans: dict[tuple[bool, int], list[tuple[Any, Any, Any]]] = {}
        for use_tree in ([False, True] if include_tree else [False]):
            shared_names = ("cos", "sin", "conv_sel", "commit", "commit_last") + (
                ("anc", "ctap") if use_tree else ()
            )
            shared = {n: self.inp[n][0] for n in shared_names}
            for par in (0, 1):
                nxt = 1 - par
                plist = []
                x_cur = self.inp["x"][0]
                for f in range(N_PKGS):
                    F_ = self.files[f]
                    s0, n0 = self.stb[2 * f][par], self.stb[2 * f][nxt]
                    s1, n1 = self.stb[2 * f + 1][par], self.stb[2 * f + 1][nxt]
                    fa_use = F_["tfa"] if use_tree else F_["fa"]
                    fba_use = F_["tfba"] if use_tree else F_["fba"]
                    pa = B_mod.Plan(
                        [fa_use.bind({"x": x_cur, **shared, **s0}, {**F_["ao"], **{f"{k}_out": v for k, v in n0.items()}})]
                    )
                    pba = B_mod.Plan(
                        [
                            fba_use.bind(
                                {"o": F_["o_ba"], "xr_prev": F_["ao"]["xr"], **shared, **s1},
                                {**F_["bao"], **{f"{k}_out": v for k, v in n1.items()}},
                            )
                        ]
                    )
                    pb = B_mod.Plan([F_["fb"].bind({"o": F_["o_b"], "x": F_["bao"]["xr"]}, F_["bo"])])
                    plist.append((pa, pba, pb))
                    x_cur = F_["bo"]["y"]
                self.plans[(use_tree, par)] = plist


class V8DecBatch:
    """Tier B2 batched ANE fused-decode + GPU KV8 attention backend for BatchScheduler."""

    def __init__(
        self,
        engine: Any,
        batch_build_dir: Path,
        gpu_tables_dir: Path,
        engine_dir: Path,
        dylib: str = "libgpu_v8_batch.dylib",
        max_batch: int = 4,
        log=print,
    ):
        import ane_guard
        import coreai_bridge as CB
        import qwen38_kv_cache as KC

        ane_guard.ensure(2, log)
        self.engine = engine
        self.mb = engine.model
        self.CB = CB
        self.KC = KC
        self.log = log
        self.max_batch = int(max_batch)

        bdir = Path(batch_build_dir)
        man = json.loads((bdir / "manifest.json").read_text())
        self.man = man
        self.taps = list(man["taps"])
        self.batch_sizes = sorted(int(s) for s in man["batch_sizes"])
        self.include_tree = bool(man.get("include_tree", True))
        self.tree_mode = os.environ.get("V8B_DEC_TREE", "auto").lower()  # auto | always | off
        self.supports_tree = self.include_tree and self.tree_mode != "off"

        self.att = [4 * g_ + 3 for g_ in range(N_GROUPS)]
        self.alay = (C_.c_int32 * len(self.att))(*self.att)
        self._chain_anc, self._chain_ctap = _chain_masks()

        # Load the 8 shared-weight ANE packages (0.1-0.5s total from compiled cache)
        t0 = time.time()
        self.pkg_infos = man["packages"]
        assert len(self.pkg_infos) == N_PKGS, f"expected {N_PKGS} packages, got {len(self.pkg_infos)}"
        self.models = [CB.Model(bdir / info["file"], compute="ane") for info in self.pkg_infos]
        load_s = time.time() - t0

        # Load libgpu_v8_batch.dylib in lightweight dec-only mode (0 mixer weights, 0 GPU GDN buffers)
        dylib_path = Path(engine_dir) / dylib
        g = C_.CDLL(str(dylib_path))
        g.v8b_init_dec_only.restype = C_.c_int32
        g.v8b_init_dec_only.argtypes = [C_.c_int32, C_.c_int32, C_.c_char_p, C_.c_float]
        g.v8b_wrap.restype, g.v8b_wrap.argtypes = C_.c_int32, [C_.c_void_p, C_.c_size_t]
        g.v8b_unwrap.restype, g.v8b_unwrap.argtypes = C_.c_int32, [C_.c_int32]
        g.v8b_kv8_clear.restype, g.v8b_kv8_clear.argtypes = C_.c_int32, [C_.c_int32, C_.c_int32]
        g.v8b_kv8_seg.restype, g.v8b_kv8_seg.argtypes = C_.c_int32, [C_.c_int32] * 8
        g.v8b_dec_attn_batch.restype = C_.c_double
        g.v8b_dec_attn_batch.argtypes = [
            C_.c_int32,
            C_.c_int32,
            C_.POINTER(C_.c_int32),
            C_.POINTER(C_.c_int32),
            C_.POINTER(C_.c_uint32),
            C_.POINTER(C_.c_uint32),
            C_.c_int32,
            C_.c_int32,
            C_.c_int32,
            C_.c_int32,
            C_.c_int32,
            C_.POINTER(C_.c_uint32),
        ]
        g.v8b_kv8_compact_batch.restype = C_.c_int32
        g.v8b_kv8_compact_batch.argtypes = [
            C_.c_int32,
            C_.POINTER(C_.c_int32),
            C_.POINTER(C_.c_int32),
            C_.POINTER(C_.c_int32),
            C_.POINTER(C_.c_int32),
            C_.c_int32,
            C_.POINTER(C_.c_int32),
        ]
        g.v8b_lm_head_init.restype = C_.c_int32
        g.v8b_lm_head_init.argtypes = [C_.c_char_p, C_.c_char_p]
        g.v8b_lm_head_out_ptr.restype = C_.c_void_p
        g.v8b_lm_head_out_ptr.argtypes = []
        g.v8b_lm_head_strided.restype = C_.c_double
        g.v8b_lm_head_strided.argtypes = [C_.c_int32, C_.c_int32, C_.c_int32]
        self.g = g

        lmax = max(self.mb.ladder)
        n_att = g.v8b_init_dec_only(self.max_batch, lmax, str(engine_dir).encode(), 1e-6)
        assert n_att == N_GROUPS, f"v8b_init_dec_only failed ({n_att})"

        # Batched GPU LM head (prefer fast internal NVMe copy if V8B_GPU_FAST_DIR is set)
        self.gpu_head_v = 0
        self.gpu_head_out: np.ndarray | None = None
        fdir = os.environ.get("V8B_GPU_FAST_DIR", "")
        hdir = Path(fdir) if fdir and (Path(fdir) / "lm_head_4b.bin").is_file() else Path(gpu_tables_dir)
        bp, mp = hdir / "lm_head_4b.bin", hdir / "lm_head_meta.bin"
        if os.environ.get("V8B_GPU_HEAD", "1") != "0" and bp.is_file() and mp.is_file():
            hv = g.v8b_lm_head_init(str(bp).encode(), str(mp).encode())
            if hv > 0:
                ptr = g.v8b_lm_head_out_ptr()
                assert ptr, "v8b_lm_head_out_ptr returned NULL"
                self.gpu_head_v = int(hv)
                self.gpu_head_out = (
                    np.ctypeslib.as_array((C_.c_uint16 * (64 * self.gpu_head_v)).from_address(ptr))
                    .view(np.float16)
                    .reshape(64, self.gpu_head_v)
                )
        if self.gpu_head_out is None:
            h = self.mb.head
            self.hx = h.buffer("input", "x")
            self.hout = {n_: h.buffer("output", n_) for n_ in h.output_names}
            self.hplan = CB.Plan([h.bind({"x": self.hx}, self.hout)])
            self._single_hx = None
            self._single_h = -1
            self._single_stride = 0
        else:
            self._single_hx = CB.Buffer((1, 5120, 1, ROWS_PER_SLOT), dtype="float16")
            self._single_h = g.v8b_wrap(self._single_hx.address, self._single_hx.nbytes)
            assert self._single_h >= 0
            self._single_stride = int(self._single_hx.strides[1])

        # Lazy per-bucket ANE plans + buffers
        self._buckets: dict[int, _Bucket] = {}

        # Per-slot tracking
        self._slot_kv_sig: dict[int, tuple] = {}
        self._slot_kv_handles: dict[int, list[int]] = {}
        self._ane_live: dict[int, tuple[int, int]] = {}  # slot_id -> (bucket_S, lane_b)
        self._slot_refs: dict[int, Any] = {}  # slot_id -> SlotState
        self._slot_lazy: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, bool]] = {}
        self.handle_single = False

        head_str = f"GPU batched head (V={self.gpu_head_v})" if self.gpu_head_out is not None else "ANE h8"
        self.log(
            f"[batch] V8DecBatch ready ({bdir.name} loaded in {load_s:.2f}s, "
            f"buckets={self.batch_sizes}, max_slots={self.max_batch}, tree8={self.supports_tree}, head={head_str})"
        )

    def expose_prefill_entries(self, model: Any) -> int:
        """Bind shared-weight V8Prefill entries (ffn_L/ffn2_L/ffnq2_L/offn2_L) from our loaded ANE models."""
        n_bound = 0
        for f, (m, info) in enumerate(zip(self.models, self.pkg_infos)):
            entries = set(info.get("entries", []))
            for gi in (0, 1):
                ci = 2 * f + gi
                fns = model.chunks[ci]["fns"]
                l0 = 4 * ci
                for L in range(l0, l0 + 4):
                    for pre in ("ffn_L", "ffn2_L", "ffnq2_L", "offn2_L"):
                        nm = f"{pre}{L}"
                        if nm in entries:
                            fns[nm] = m.function(nm)
                            n_bound += 1
        return n_bound

    def lm_head_single(self, h_vec: np.ndarray) -> np.ndarray:
        """Run the GPU LM head on a single 5120-d fp16 hidden vector (used by V8Prefill end-of-span logits)."""
        if self.gpu_head_out is not None and self._single_hx is not None:
            self._single_hx.np[:] = 0
            self._single_hx.np[0, :, 0, 0] = h_vec
            dt = self.g.v8b_lm_head_strided(1, self._single_h, self._single_stride)
            if dt < 0:
                raise RuntimeError(f"v8b_lm_head_strided(single) failed with {dt}")
            return np.array(self.gpu_head_out[0], dtype=np.float32)
        self.hx.np[:] = 0
        self.hx.np[0, :, 0, 0] = h_vec
        self.hplan.run()
        return np.array(self.hout["logits"].np[0], dtype=np.float32)

    @classmethod
    def try_create(cls, engine, batch_build_dir, gpu_manifest, engine_dir, max_batch=4, log=print):
        bdir = Path(batch_build_dir)
        if not (bdir / "manifest.json").is_file():
            raise FileNotFoundError(f"m6-batch manifest not found: {bdir / 'manifest.json'}")
        return cls(engine, bdir, Path(gpu_manifest).parent, engine_dir, max_batch=max_batch, log=log)

    def _bucket_for(self, B: int) -> _Bucket:
        for s in self.batch_sizes:
            if s >= B:
                if s not in self._buckets:
                    self._buckets[s] = _Bucket(
                        s, self.models, self.pkg_infos, self.include_tree, self.g, self.CB, self.taps
                    )
                return self._buckets[s]
        raise RuntimeError(f"batch size B={B} exceeds available ANE buckets {self.batch_sizes}")

    def _ensure_slot_kv(self, slot) -> None:
        mb, g = self.mb, self.g
        starts = self.KC.seg_starts(mb.kv_seg, mb.cap(slot.ctx))
        sig = tuple(
            slot.kv[ci][f"k3_{gi}"][0].address
            for ci in range(N_GROUPS)
            for gi in range(len(starts) - 1)
        )
        if self._slot_kv_sig.get(slot.slot_id) == sig:
            return
        old_h = self._slot_kv_handles.get(slot.slot_id, [])
        new_h: list[int] = []
        for ci, Lk in enumerate(self.att):
            assert g.v8b_kv8_clear(slot.slot_id, Lk) == 0
            for gi in range(len(starts) - 1):
                bk = slot.kv[ci][f"k3_{gi}"][0]
                bks = slot.kv[ci][f"ks3_{gi}"][0]
                bv = slot.kv[ci][f"v3_{gi}"][0]
                bvs = slot.kv[ci][f"vs3_{gi}"][0]
                rows = starts[gi + 1] - starts[gi]
                h4 = [g.v8b_wrap(b_.address, b_.nbytes) for b_ in (bk, bks, bv, bvs)]
                assert min(h4) >= 0
                new_h.extend(h4)
                assert g.v8b_kv8_seg(slot.slot_id, Lk, starts[gi], rows, *h4) > 0
        for h_ in old_h:
            assert g.v8b_unwrap(h_) == 0
        self._slot_kv_handles[slot.slot_id] = new_h
        self._slot_kv_sig[slot.slot_id] = sig

    def _copy_lane_to_slot(self, bkt: _Bucket, lane: int, slot) -> None:
        """Copy one lane's (conv, rec, pend) from ANE bucket active par into slot.stb[ci][slot.par]."""
        h0, h1 = lane * NV, (lane + 1) * NV
        par_b = bkt.par
        par_s = slot.par
        for ci in range(N_GROUPS):
            src = bkt.stw[ci][par_b]
            dst = slot.stw[ci][par_s]
            for j in (0, 1, 2):
                dst[f"conv{j}"][:] = src[f"conv{j}"][lane]
                dst[f"rec{j}"][:] = src[f"rec{j}"][h0:h1]
                dst[f"pend{j}"][:] = src[f"pend{j}"][h0:h1]

    def _copy_slot_to_lane(self, slot, bkt: _Bucket, lane: int) -> None:
        """Copy slot.stb[ci][slot.par] into ANE bucket active par at lane."""
        h0, h1 = lane * NV, (lane + 1) * NV
        par_b = bkt.par
        par_s = slot.par
        for ci in range(N_GROUPS):
            src = slot.stw[ci][par_s]
            dst = bkt.stw[ci][par_b]
            for j in (0, 1, 2):
                dst[f"conv{j}"][lane] = src[f"conv{j}"]
                dst[f"rec{j}"][h0:h1] = src[f"rec{j}"]
                dst[f"pend{j}"][h0:h1] = src[f"pend{j}"]

    def _place_slots(self, bkt: _Bucket, slots: list[Any]) -> None:
        """Ensure every slot in `slots` is resident at `(bkt.S, b)` with zero copies in steady state."""
        S = bkt.S
        B = len(slots)
        # Fast path (99% of decode steps): exact match -> 0 bytes copied!
        if all(self._ane_live.get(s.slot_id) == (S, b) for b, s in enumerate(slots)):
            return

        desired = {s.slot_id: (S, b) for b, s in enumerate(slots)}
        target_lanes = {(S, b) for b in range(B)}

        # Step 1: Evacuate any currently-live slot that is moving OR occupying a target lane
        to_evac = [
            sid
            for sid, loc in list(self._ane_live.items())
            if (sid in desired and desired[sid] != loc) or (loc in target_lanes and desired.get(sid) != loc)
        ]
        for sid in to_evac:
            s_old, lane_old = self._ane_live.pop(sid)
            self._copy_lane_to_slot(self._buckets[s_old], lane_old, self._slot_refs[sid])

        # Step 2: Load any slot not already sitting in its target lane
        for b, slot in enumerate(slots):
            sid = slot.slot_id
            self._slot_refs[sid] = slot
            if self._ane_live.get(sid) == (S, b):
                continue
            self._copy_slot_to_lane(slot, bkt, b)
            if sid not in self._slot_lazy:
                # Entering from CoreAIQwenBridge / V8Prefill (chain pending=0..8)
                k_pend = int(slot.pending)
                self._slot_lazy[sid] = _make_lazy_mats(list(range(k_pend)) if k_pend > 0 else None)
                slot.pending = 0
            self._ane_live[sid] = (S, b)

    def sync_slot_to_bridge(self, slot) -> None:
        """Copy `slot`'s authoritative ANE state back to CoreAIQwenBridge and flush any pending lazy commit."""
        sid = slot.slot_id
        if sid in self._ane_live:
            s_old, lane_old = self._ane_live.pop(sid)
            self._copy_lane_to_slot(self._buckets[s_old], lane_old, slot)
        lazy = self._slot_lazy.pop(sid, None)
        if lazy is not None:
            csel, cm, cl, has_pend = lazy
            if has_pend:
                par_s = slot.par
                for ci in range(N_GROUPS):
                    st = slot.stw[ci][par_s]
                    for j in (0, 1, 2):
                        _flush_lazy_numpy(st[f"conv{j}"], st[f"rec{j}"], st[f"pend{j}"], csel, cm, cl)
            slot.pending = 0
        self._slot_refs.pop(sid, None)

    def can_batch_slots(self, slots) -> bool:
        return 1 <= len(slots) <= min(self.max_batch, self.batch_sizes[-1])

    # ---- BatchScheduler backend protocol ----
    def verify_batch(
        self,
        slots: list[Any],
        blocks: list[list[int]],
        trees: list[tuple[list[int], list[int], int, int]] | None = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        B = len(slots)
        bkt = self._bucket_for(B)
        S = bkt.S

        for slot in slots:
            self._ensure_slot_kv(slot)
        self._place_slots(bkt, slots)

        # 1. Pack embeddings, RoPE cos/sin, and per-slot lazy commit selectors
        x_np = bkt.inp["x"][1]
        cos_np = bkt.inp["cos"][1]
        sin_np = bkt.inp["sin"][1]
        csel_np = bkt.inp["conv_sel"][1]
        cm_np = bkt.inp["commit"][1]
        cl_np = bkt.inp["commit_last"][1]
        x_np[:] = 0
        cos_np[:] = 1.0
        sin_np[:] = 0.0

        # Decide chain vs tree8 entry
        is_branched = False
        if trees is not None and self.supports_tree:
            for par, _, _, _ in trees:
                if list(par) != [-1, 0, 1, 2, 3, 4, 5, 6]:
                    is_branched = True
                    break
        use_tree = self.supports_tree and (
            (self.tree_mode == "always" and trees is not None) or is_branched
        )

        am0s = [0] * B
        am1s = [0] * B
        if use_tree:
            anc_np = bkt.inp["anc"][1]
            ctap_np = bkt.inp["ctap"][1]

        inv = self.mb.inv
        for b, (slot, blk) in enumerate(zip(slots, blocks)):
            r0 = b * ROWS_PER_SLOT
            n_b = len(blk)
            x_np[0, :, 0, r0 : r0 + n_b] = self.mb.emb[blk].T
            if trees is not None:
                par, dep, lo, hi = trees[b]
                d8 = (list(dep) + list(range(len(dep), 8)))[:8]
                pos = np.array([slot.pos + int(d) for d in d8], dtype=np.float64)
                am0s[b] = int(lo) & 0xFFFFFFFF
                am1s[b] = int(hi) & 0xFFFFFFFF
                if use_tree:
                    p8 = (list(par) + list(range(len(par) - 1, 7)))[:8]
                    anc_s, ctap_s = _tree_masks(p8)
                    anc_np[b] = anc_s
                    ctap_np[b] = ctap_s
            else:
                pos = np.minimum(np.arange(slot.pos, slot.pos + 8, dtype=np.float64), slot.pos + n_b - 1)
            ang = np.concatenate([np.outer(pos, inv)] * 2, axis=1)
            cos_np[r0 : r0 + 8] = np.cos(ang)
            sin_np[r0 : r0 + 8] = np.sin(ang)

            csel_s, cm_s, cl_s, _ = self._slot_lazy[slot.slot_id]
            csel_np[b] = csel_s
            cm_np[b] = cm_s
            cl_np[b] = cl_s

        # Pad dummy lanes B..S-1 with clean identity/zeros
        for b in range(B, S):
            csel_np[b] = 0
            csel_np[b, 0, 0] = 1.0
            csel_np[b, 1, 1] = 1.0
            csel_np[b, 2, 2] = 1.0
            cm_np[b] = 0
            cl_np[b] = 0
            if use_tree:
                anc_np[b] = self._chain_anc
                ctap_np[b] = self._chain_ctap

        # 2. Run all 8 packages: ANE dva -> GPU attn -> ANE dvba -> GPU attn -> ANE dvb
        _prof = os.environ.get("V8B_PROF") == "1"
        _t_ane = _t_attn = _t_head = 0.0
        slot_ids_c = (C_.c_int32 * B)(*(s.slot_id for s in slots))
        p0s_c = (C_.c_int32 * B)(*(s.pos for s in slots))
        am0_c = (C_.c_uint32 * B)(*am0s) if trees is not None else None
        am1_c = (C_.c_uint32 * B)(*am1s) if trees is not None else None

        plans = bkt.plans[(use_tree, bkt.par)]
        g = self.g
        st9 = bkt.st9
        for f in range(N_PKGS):
            F_ = bkt.files[f]
            pa, pba, pb = plans[f]
            _t0 = time.perf_counter() if _prof else 0.0
            pa.run()
            _t1 = time.perf_counter() if _prof else 0.0
            dt0 = g.v8b_dec_attn_batch(F_["att0"], B, slot_ids_c, p0s_c, am0_c, am1_c, *F_["Ha"], st9)
            if dt0 < 0:
                raise RuntimeError(f"v8b_dec_attn_batch(L={F_['att0']}, B={B}) failed with {dt0}")
            _t2 = time.perf_counter() if _prof else 0.0
            pba.run()
            _t3 = time.perf_counter() if _prof else 0.0
            dt1 = g.v8b_dec_attn_batch(F_["att1"], B, slot_ids_c, p0s_c, am0_c, am1_c, *F_["Hba"], st9)
            if dt1 < 0:
                raise RuntimeError(f"v8b_dec_attn_batch(L={F_['att1']}, B={B}) failed with {dt1}")
            _t4 = time.perf_counter() if _prof else 0.0
            pb.run()
            if _prof:
                _t5 = time.perf_counter()
                _t_ane += (_t1 - _t0) + (_t3 - _t2) + (_t5 - _t4)
                _t_attn += (_t2 - _t1) + (_t4 - _t3)

        bkt.par ^= 1

        # 3. Batched GPU LM head (ONCE for all B slots)
        _th0 = time.perf_counter() if _prof else 0.0
        logits_list: list[np.ndarray] = []
        if self.gpu_head_out is not None:
            dt_h = g.v8b_lm_head_strided(B, bkt.hy_last, bkt.y_stride)
            if dt_h < 0:
                raise RuntimeError(f"v8b_lm_head_strided(B={B}) failed with {dt_h}")
            for b, blk in enumerate(blocks):
                r0 = b * ROWS_PER_SLOT
                logits_list.append(np.array(self.gpu_head_out[r0 : r0 + len(blk)]))
        else:
            y_last = bkt.files[-1]["bo"]["y"].np
            hx_np = self.hx.np
            hlog_np = self.hout["logits"].np
            for b, blk in enumerate(blocks):
                r0 = b * ROWS_PER_SLOT
                hx_np[:] = 0
                hx_np[0, :, 0, :ROWS_PER_SLOT] = y_last[0, :, 0, r0 : r0 + ROWS_PER_SLOT]
                self.hplan.run()
                logits_list.append(np.array(hlog_np[: len(blk)]))
        if _prof:
            _t_head = time.perf_counter() - _th0
            self.log(
                f"[V8DecBatch] B={B} S={S} tree={use_tree} | ane={_t_ane*1e3:.1f}ms "
                f"attn={_t_attn*1e3:.1f}ms head={_t_head*1e3:.1f}ms"
            )

        # 4. Extract DFlash2 tap features [n_b, len(taps) * 5120] fp16 per slot
        feats_list: list[np.ndarray] = []
        for b, blk in enumerate(blocks):
            r0 = b * ROWS_PER_SLOT
            r1 = r0 + len(blk)
            feats_list.append(
                np.concatenate([bkt.tap_bufs[L][0, :, 0, r0:r1].T for L in self.taps], axis=1)
            )

        return logits_list, feats_list

    def accept_batch(
        self,
        slots: list[Any],
        accepted_counts: list[int],
        paths: list[list[int]] | None = None,
    ) -> None:
        B = len(slots)
        # 1. Record per-slot lazy GDN commit (0.01 ms CPU; applied on ANE in next verify_batch)
        need_kv_compact = False
        pflat: list[int] = []
        for b, (slot, k) in enumerate(zip(slots, accepted_counts)):
            k_i = int(k)
            p_b = list(paths[b][:k_i]) if paths is not None else list(range(k_i))
            self._slot_lazy[slot.slot_id] = _make_lazy_mats(p_b)
            if p_b != list(range(k_i)) and k_i > 1:
                need_kv_compact = True
            pflat.extend((p_b + [0] * 8)[:8])

        # 2. Compact non-contiguous tree8 KV8 rows in-place on GPU (~0.05 ms)
        if need_kv_compact:
            s_arr = (C_.c_int32 * B)(*(s.slot_id for s in slots))
            p0_arr = (C_.c_int32 * B)(*(int(s.pos) for s in slots))
            k_arr = (C_.c_int32 * B)(*(int(k) for k in accepted_counts))
            pf_arr = (C_.c_int32 * (B * 8))(*pflat)
            rc = self.g.v8b_kv8_compact_batch(B, s_arr, p0_arr, k_arr, pf_arr, len(self.att), self.alay)
            if rc < 0:
                raise RuntimeError(f"v8b_kv8_compact_batch failed with {rc}")

        # 3. Advance slot positions
        for slot, k in zip(slots, accepted_counts):
            slot.pos += int(k)
            slot.pending = 0
            slot.hi = max(slot.hi, slot.pos)
            if self.engine.model is not None and getattr(self.engine, "_batch_active_slot_id", None) == slot.slot_id:
                self.engine.model.pos = slot.pos
                self.engine.model.pending = 0
                self.engine.model.hi = max(self.engine.model.hi, slot.pos)


class LightDrafterShim:
    """Lightweight drafter facade for --batch-only mode (0 ANE drafter memory; V8BatchDrafter runs on GPU)."""

    def __init__(self, pc, sc, unrot=None):
        self.pc = pc
        self.sc = sc
        self.unrot = unrot
        self.W = 1024
        self.max_ctx = 1024
        self.pending: list[Any] = []
        self.filled = 0
        self.slot_pos = np.full(self.W, -1, np.int64)
        self.ring: list[Any] = []
        self.is_batch_only_shim = True

    def reset(self) -> None:
        self.pending = []
        self.filled = 0
        self.slot_pos[:] = -1

    def rewind(self, n: int) -> None:
        self.pending = []
        self.slot_pos[self.slot_pos >= n] = -1

    def add_context(self, feats, pos, flush: bool = False) -> None:
        return None

    def flush(self) -> None:
        return None

    def snapshot(self) -> dict[str, Any]:
        return {"filled": self.filled, "slot_pos": self.slot_pos.copy()}

    def restore(self, snap: dict[str, Any]) -> None:
        if snap and "slot_pos" in snap:
            self.filled = int(snap.get("filled", 0))
            self.slot_pos[:] = snap["slot_pos"]


class _BufFactory:
    """CoreAI Function-compatible buffer allocator for SlotPool in --batch-only mode."""

    def __init__(self, CB, kv_seg: list[int]):
        self.CB = CB
        self.kv_seg = kv_seg

    def buffer(self, kind: str, name: str):
        if name.startswith("conv"):
            return self.CB.Buffer((11, 10240), dtype="float16")
        if name.startswith("rec"):
            return self.CB.Buffer((NV, DK, DV), dtype="float16")
        if name.startswith("pend"):
            return self.CB.Buffer((NV, 25, DV), dtype="float16")
        if name == "mask":
            return self.CB.Buffer((1, 8), dtype="float16")
        # KV8 segment: k3_<g>, ks3_<g>, v3_<g>, vs3_<g>
        prefix, g_s = name.rsplit("_", 1)
        rows = self.kv_seg[int(g_s)]
        if prefix.startswith("ks") or prefix.startswith("vs"):
            return self.CB.Buffer((4, rows), dtype="float16")
        if prefix.startswith("k"):
            return self.CB.Buffer((4, 256, rows), dtype="int8")
        if prefix.startswith("v"):
            return self.CB.Buffer((4, rows, 256), dtype="int8")
        raise KeyError(f"unsupported buffer name: {name}")


class BatchOnlyModel:
    """Single-build CoreAIQwenBridge drop-in for --batch-only mode (loads 0 m6-96k-dec8ts-c1 packages).

    Delegates prefill (`call` / `accept` / `features`) directly to `V8DecBatch` so the entire server
    keeps only ONE 10 GB ANE build (`m6-batch-c1`) wired in memory, eliminating the 21.3 GB IOGPU cliff.
    """

    def __init__(self, hf_dir: Path, batch_build_dir: Path, ctx: int = 98304, log=print):
        import coreai_bridge as CB
        import qwen38_kv_cache as KC

        self.B = CB
        self.CB = CB
        self.KC = KC
        self.root = Path(batch_build_dir)
        self.man = json.loads((self.root / "manifest.json").read_text())
        self.taps = list(self.man["taps"])
        self.T = 8
        self.TP = 8
        self.P = 8
        self.kv_cache_dtype = "kv8"
        self.keys_t = True
        self.kv_seg = [8192, 8192, 16384, 32768, 32768]
        self.ladder = [8192, 16384, 32768, 65536, 98304]
        self.ctx = min(int(ctx), self.ladder[-1])
        self.emb = np.load(Path(hf_dir) / "embed_tokens_fp16.npy", mmap_mode="r")
        self.inv = 1.0 / (10000000.0 ** (np.arange(0, 64, 2, dtype=np.float64) / 64.0))

        bf = _BufFactory(CB, self.kv_seg)
        fns_map = {f"v8_{c // 1024}k": bf for c in self.ladder}
        self.chunks: list[dict[str, Any]] = []
        for ci in range(N_GROUPS):
            sets_b, sets_w = [], []
            for _ in range(2):
                sb = {
                    f"{nm}{j}": CB.Buffer(sh, dtype="float16")
                    for j in (0, 1, 2)
                    for nm, sh in (("conv", (11, 10240)), ("rec", (48, 128, 128)), ("pend", (48, 25, 128)))
                }
                sw = {k_: b_.np for k_, b_ in sb.items()}
                for arr in sw.values():
                    arr[:] = 0
                sets_b.append(sb)
                sets_w.append(sw)
            self.chunks.append(
                {
                    "layers": [4 * ci, 4 * ci + 3],
                    "gdn_j": [0, 1, 2],
                    "att_j": [3],
                    "stb": sets_b,
                    "stw": sets_w,
                    "curw": sets_w[0],
                    "fns": fns_map,
                }
            )
        self.par = 0
        self.pos = 0
        self.pending = 0
        self.hi = 0
        mbuf = bf.buffer("input", "mask")
        self.mask = (mbuf, mbuf.np)
        self.kv: list[dict[str, Any]] = [{} for _ in range(N_GROUPS)]
        self._alloc_kv(8192, keep=0)
        self.head = None
        self._dec: V8DecBatch | None = None
        self._active_slot_fn = None
        self._last_feats: np.ndarray | None = None
        self.stats = {"calls": 0, "resize": []}

    def has_prefill(self) -> bool:
        return False

    def tp(self) -> int:
        return self.TP

    def lm_head_single(self, h_vec: np.ndarray) -> np.ndarray:
        assert self._dec is not None, "BatchOnlyModel.bind_dec() must be called before lm_head_single()"
        return self._dec.lm_head_single(h_vec)

    def cap(self, c: int) -> int:
        return int(c)

    def resize(self, ctx: int) -> None:
        self._alloc_kv(int(ctx), keep=self.pos)

    def fit(self, need: int) -> bool:
        if need <= self.cap(self.ctx):
            return True
        nxt = next((s for s in self.ladder if self.cap(s) >= need), None)
        if nxt is None:
            return False
        self.resize(nxt)
        return True

    def bind_dec(self, dec: V8DecBatch, active_slot_fn) -> None:
        self._dec = dec
        self._active_slot_fn = active_slot_fn

    def _alloc_kv(self, ctx: int, keep: int = 0) -> None:
        starts = self.KC.seg_starts(self.kv_seg, self.cap(ctx))
        for ci in range(N_GROUPS):
            kv = self.kv[ci]
            for gi in range(len(starts) - 1):
                if f"k3_{gi}" in kv:
                    continue
                rows = starts[gi + 1] - starts[gi]
                bk = self.CB.Buffer((4, 256, rows), dtype="int8")
                bks = self.CB.Buffer((4, rows), dtype="float16")
                bv = self.CB.Buffer((4, rows, 256), dtype="int8")
                bvs = self.CB.Buffer((4, rows), dtype="float16")
                bk.np[:] = 0
                bks.np[:] = 1.0
                bv.np[:] = 0
                bvs.np[:] = 1.0
                kv[f"k3_{gi}"] = (bk, bk.np)
                kv[f"ks3_{gi}"] = (bks, bks.np)
                kv[f"v3_{gi}"] = (bv, bv.np)
                kv[f"vs3_{gi}"] = (bvs, bvs.np)
        self.ctx = int(ctx)

    def reset(self, shrink: bool = False) -> None:
        self.pos = 0
        self.pending = 0
        self.hi = 0
        self.par = 0
        for ch in self.chunks:
            for s_ in ch["stw"]:
                for arr in s_.values():
                    arr[:] = 0
            ch["curw"] = ch["stw"][0]

    def rewind(self, pos: int) -> None:
        self.pos = int(pos)
        self.pending = 0

    def snapshot(self, upto: int | None = None) -> dict[str, Any]:
        slot = self._active_slot_fn() if self._active_slot_fn else None
        if slot is not None and self._dec is not None:
            self._dec.sync_slot_to_bridge(slot)
        states = []
        for ch in self.chunks:
            st = ch["stw"][self.par]
            states.append({k: v.copy() for k, v in st.items()})
        return {"pos": int(self.pos if upto is None else upto), "pending": 0, "ctx": self.ctx, "states": states}

    def restore(self, snap: dict[str, Any]) -> None:
        slot = self._active_slot_fn() if self._active_slot_fn else None
        if slot is not None and self._dec is not None:
            self._dec.sync_slot_to_bridge(slot)
        if "par" in snap:
            self.par = int(snap["par"])
        self.pos = int(snap["pos"])
        self.pending = 0
        saved = snap.get("states") or snap["gdn"]
        for ch, g in zip(self.chunks, saved):
            st = ch["stw"][self.par]
            for k, v in g.items():
                st[k][:] = v
            ch["curw"] = st

    def call(self, tokens: list[int], logits: bool = True) -> np.ndarray | None:
        assert self._dec is not None and self._active_slot_fn is not None
        slot = self._active_slot_fn()
        slot.pos = self.pos
        slot.pending = self.pending
        slot.hi = self.hi
        self.fit(self.pos + len(tokens))
        lgs, fts = self._dec.verify_batch([slot], [list(tokens)])
        self._last_feats = fts[0]
        self.stats["calls"] += 1
        return lgs[0] if logits else None

    def features(self, n: int) -> np.ndarray:
        assert self._last_feats is not None
        return self._last_feats[:n]

    def accept(self, k: int) -> None:
        assert self._dec is not None and self._active_slot_fn is not None
        slot = self._active_slot_fn()
        slot.pos = self.pos
        self._dec.accept_batch([slot], [int(k)])
        self.pos = slot.pos
        self.pending = 0
        self.hi = max(self.hi, self.pos)

    def feed(self, ids, on_features=None, logits: bool = True):
        out, i = None, 0
        ids = [int(x) for x in ids]
        while i < len(ids):
            blk = ids[i : i + self.T]
            is_last = i + len(blk) == len(ids)
            lg = self.call(blk, logits=logits and is_last)
            out = None if lg is None else lg[len(blk) - 1]
            if on_features and getattr(on_features, "wants", lambda a, n: True)(self.pos, len(blk)):
                on_features(self.features(len(blk)), np.arange(self.pos, self.pos + len(blk)))
            self.accept(len(blk))
            i += len(blk)
        return out

