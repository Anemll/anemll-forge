#!/usr/bin/env python3
"""Export & benchmark true 5-layer TP2 Rank-1 (9216 ch, bottleneck rank) ANE DFlash2 drafter.

Exports two real-weight 5-layer .aimodel bundles (to avoid SLC caching illusions):
  1. tp1_5l_ffn.aimodel  : L0..L4 TP2 FFN (f0..f4 full FFN incl. post_ln+mkp+gconv0, c0..c4 core gate+up+down)
  2. tp1_5l_attn.aimodel : L0..L4 TP2 Attn (a0..a4 full Attn incl. W=2048 ring, p0..p4 proj-only without ring)

Benchmarks 5-layer sequential execution via libcoreai_bridge.dylib with:
  - Individual cai_run() calls per layer (matching TP2 where RDMA AllReduce sits after every Attn and FFN!)
  - Also measures 5x pack/unpack host copy cost + simulated 10x RDMA (0.35 ms)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from safetensors import safe_open

FORGE_DIR = Path("/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge")
sys.path.insert(0, str(FORGE_DIR / "coreai"))
sys.path.insert(0, str(FORGE_DIR / "coreai/swift_bridge"))

import qwen38_coreai_build as B  # noqa: E402
import coreai_bridge as CB  # noqa: E402

DRAFT_EXPORT = Path(os.environ.get("DRAFT_EXPORT", "/Users/anemll/Models/dflash2/export/drafter_lut4_gptq_q7_cal"))
DRAFTER_CKPT = Path(os.environ.get("DRAFTER_CKPT", "/Users/anemll/Models/dflash2/checkpoint"))
OUT_DIR = Path("/tmp/tp2_draft_ane_bench")
W, T, R = 2048, 8, 8
RESID_SCALE = 256.0
LUT_F = {"down": 1 / 64, "default": 1 / 16}
MASK_SCALE = 0.7
f16 = torch.float16
torch.set_grad_enabled(False)


def rms_robust(x, w, dim, eps=1e-6):
    m = x.abs().amax(dim, keepdim=True).clamp_min(1e-3)
    xs = x / m
    return xs * torch.rsqrt((xs * xs).mean(dim, keepdim=True) + eps / (m * m)) * w


def rope(t, cos, sin):
    h = t.shape[-1] // 2
    return t * cos + torch.cat([-t[..., h:], t[..., :h]], -1) * sin


def heads(x, n, rows, hd=128):
    return x.reshape(n, hd, rows).permute(0, 2, 1)


def gconv(u, coef, base, rows):
    u3 = u.reshape(320, 16, rows)
    b = base.reshape(2, 320, 16, 1)
    shifted = torch.cat([torch.zeros(320, 16, 1, dtype=u.dtype), u3[..., :rows - 1]], 2)
    out = (coef[0] + b[0]) * u3 + (coef[1] + b[1]) * shifted
    return out.reshape(1, 5120, 1, rows)


def qconv(w, name):
    sub = {k.replace(name + "/", "x/"): v for k, v in w.items() if k.startswith(name + "/")}
    return B.QConv(sub, "x")


def load_tp_weights(rank: int):
    """Load exact TP2-sharded drafter weights for rank 0 (F=8192) or rank 1 (F=9216)."""
    f0, f1 = (0, 8192) if rank == 0 else (8192, 17408)
    q0, q1 = (0, 2048) if rank == 0 else (2048, 4096)
    kv0, kv1 = (0, 512) if rank == 0 else (512, 1024)
    w = {}
    with safe_open(DRAFT_EXPORT / "drafter_quant.safetensors", "np") as f:
        t = {k: f.get_tensor(k) for k in f.keys()}
    for base in sorted({k.rsplit(".", 1)[0] for k in t}):
        name = base[:-len(".weight")] if base.endswith(".weight") else base
        if not name.startswith("layers."):
            continue
        if f"{base}.int8" in t:
            w[f"{name}/int8"] = t[f"{base}.int8"]
            w[f"{name}/scale"] = t[f"{base}.scale"].astype(np.float16)
            continue
        lut = t[f"{base}.lut"].astype(np.float32)
        idx = t[f"{base}.idx"]
        sc = t[f"{base}.scale"].astype(np.float32)
        # Apply exact TP2 slicing
        if name.endswith("self_attn.q_proj"):
            idx, sc = idx[q0:q1, :], sc[q0:q1]
        elif name.endswith(("self_attn.k_proj", "self_attn.v_proj")):
            idx, sc = idx[kv0:kv1, :], sc[kv0:kv1]
        elif name.endswith("self_attn.o_proj"):
            idx = idx[:, q0:q1]
            sc = sc / RESID_SCALE
        elif name.endswith(("mlp.gate_proj", "mlp.up_proj")):
            idx, sc = idx[f0:f1, :], sc[f0:f1]
        elif name.endswith("mlp.down_proj"):
            idx = idx[:, f0:f1]
            sc = sc / RESID_SCALE
        fold = LUT_F["down" if name.endswith("down_proj") else "default"]
        w[f"{name}/lut"] = (lut * fold).astype(np.float16)
        w[f"{name}/idx"] = np.ascontiguousarray(idx)
        w[f"{name}/scale"] = (sc / fold).astype(np.float16)

    small = DRAFT_EXPORT / "small.safetensors"
    if not small.exists():
        small = DRAFTER_CKPT / "model.safetensors"
    with safe_open(small, "pt") as f:
        for k in f.keys():
            if k.endswith(("norm.weight", "base_kernel")):
                w[k] = f.get_tensor(k).float().numpy()
    return w


class Tp2FfnLayer(nn.Module):
    def __init__(self, w, i):
        super().__init__()
        p = f"layers.{i}."
        self.mkp = qconv(w, p + "mlp_conv.kernel_projection")
        self.gate = qconv(w, p + "mlp.gate_proj")
        self.up = qconv(w, p + "mlp.up_proj")
        self.down = qconv(w, p + "mlp.down_proj")
        t = lambda k, *s: torch.from_numpy(w[p + k].astype(np.float16)).reshape(*s)
        self.register_buffer("post_ln", t("post_attention_layernorm.weight", 1, -1, 1, 1))
        self.register_buffer("mbase", t("mlp_conv.base_kernel", 2, 2, 5120))

    def forward_full(self, x):
        n = rms_robust(x, self.post_ln, 1)
        dyn = self.mkp(n).reshape(2, 2, 320, 1, T)
        m = gconv(n, dyn[0], self.mbase[0], T)
        y = self.down(B.silu(self.gate(m), "tanh") * self.up(m))
        return y, dyn[1].reshape(1, 640, 1, T)

    def forward_core(self, m):
        return self.down(B.silu(self.gate(m), "tanh") * self.up(m))


class Tp2FfnEntry(nn.Module):
    def __init__(self, core, i, mode):
        super().__init__()
        self.core, self.i, self.mode = core, i, mode

    def example(self):
        return (torch.zeros(1, 5120, 1, T, dtype=f16),)

    def forward(self, x):
        L = self.core.layers[self.i]
        return L.forward_full(x) if self.mode == "full" else L.forward_core(x)


class Tp2FfnCore(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.layers = nn.ModuleList(Tp2FfnLayer(w, i) for i in range(5))


class Tp2AttnLayer(nn.Module):
    def __init__(self, w, i):
        super().__init__()
        p = f"layers.{i}."
        self.i = i
        self.nh, self.nkv, self.hd = 16, 4, 128
        self.akp = qconv(w, p + "attention_conv.kernel_projection")
        for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(self, n, qconv(w, p + "self_attn." + n))
        t = lambda k, *s: torch.from_numpy(w[p + k].astype(np.float16)).reshape(*s)
        self.register_buffer("in_ln", t("input_layernorm.weight", 1, -1, 1, 1))
        self.register_buffer("q_norm", t("self_attn.q_norm.weight", -1))
        self.register_buffer("k_norm", t("self_attn.k_norm.weight", -1))
        self.register_buffer("abase", t("attention_conv.base_kernel", 2, 2, 5120))
        rs = torch.full((1, 1, 1, T), MASK_SCALE, dtype=f16)
        rs[..., 0] = 1.0
        self.register_buffer("rowscale", rs)

    def forward_full(self, x, kc, vc, kx, vx, q_cos, q_sin, mask):
        nh, nkv, hd = self.nh, self.nkv, self.hd
        grp = nh // nkv
        n = rms_robust(x, self.in_ln, 1)
        if self.i == 0:
            n = n * self.rowscale
        dyn = self.akp(n).reshape(2, 2, 320, 1, T)
        a = gconv(n, dyn[0], self.abase[0], T)
        q = rope(rms_robust(heads(self.q_proj(a), nh, T), self.q_norm, -1), q_cos, q_sin)
        kb = rope(rms_robust(heads(self.k_proj(a), nkv, T), self.k_norm, -1), q_cos, q_sin)
        vb = heads(self.v_proj(a), nkv, T)
        qg = q.reshape(nkv, grp * T, hd)
        s = torch.cat([qg @ kc.transpose(1, 2), qg @ kx.transpose(1, 2), qg @ kb.transpose(1, 2)], 2) * (hd ** -0.5)
        nr = kx.shape[1]
        s = s.reshape(nkv, grp, T, W + nr + T) + mask
        pr = torch.softmax(s, -1).reshape(nkv, grp * T, W + nr + T)
        o = pr[..., :W] @ vc + pr[..., W:W + nr] @ vx + pr[..., W + nr:] @ vb
        o = o.reshape(nh, T, hd).permute(0, 2, 1).reshape(1, nh * hd, 1, T)
        o = self.o_proj(o)
        return o, dyn[1].reshape(1, 640, 1, T)

    def forward_proj(self, x, a_out):
        # Timing-only projections without ring attention: in_ln + akp + gconv0 + q + k + v + o
        n = rms_robust(x, self.in_ln, 1)
        if self.i == 0:
            n = n * self.rowscale
        dyn = self.akp(n).reshape(2, 2, 320, 1, T)
        a = gconv(n, dyn[0], self.abase[0], T)
        q = self.q_proj(a)
        k = self.k_proj(a)
        v = self.v_proj(a)
        o = self.o_proj(a_out)
        return o, q, k, v, dyn[1].reshape(1, 640, 1, T)


class Tp2AttnCore(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.layers = nn.ModuleList(Tp2AttnLayer(w, i) for i in range(5))


class Tp2AttnEntry(nn.Module):
    def __init__(self, core, i, mode):
        super().__init__()
        self.core, self.i, self.mode = core, i, mode

    def example(self):
        z = lambda *s: torch.zeros(*s, dtype=f16)
        if self.mode == "full":
            return (z(1, 5120, 1, T), z(4, W, 128), z(4, W, 128), z(4, R, 128), z(4, R, 128),
                    z(T, 128), z(T, 128), z(T, W + R + T))
        return (z(1, 5120, 1, T), z(1, 2048, 1, T))

    def forward(self, *args):
        L = self.core.layers[self.i]
        return L.forward_full(*args) if self.mode == "full" else L.forward_proj(*args)


def export_models(rank: int):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ffn_path = OUT_DIR / f"tp{rank}_5l_ffn.aimodel"
    attn_path = OUT_DIR / f"tp{rank}_5l_attn.aimodel"
    t0 = time.time()
    w = load_tp_weights(rank)
    print(f"Loaded TP2 rank {rank} weights in {time.time() - t0:.1f}s", flush=True)

    if not ffn_path.exists():
        B.KNOWN_LUTS.clear()
        core_f = Tp2FfnCore(w).eval().to(f16)
        entries = []
        for i in range(5):
            entries.append((f"f{i}", Tp2FfnEntry(core_f, i, "full"), ["x"], ["y", "dyn1"]))
            entries.append((f"c{i}", Tp2FfnEntry(core_f, i, "core"), ["m"], ["y"]))
        mb = B.save_program(entries, ffn_path)
        print(f"Exported {ffn_path} ({mb:.1f} MB, {time.time() - t0:.1f}s)", flush=True)

    if not attn_path.exists():
        t1 = time.time()
        B.KNOWN_LUTS.clear()
        core_a = Tp2AttnCore(w).eval().to(f16)
        entries = []
        for i in range(5):
            entries.append((f"a{i}", Tp2AttnEntry(core_a, i, "full"),
                            ["x", "kc", "vc", "kx", "vx", "q_cos", "q_sin", "mask"], ["o", "dyn1"]))
            entries.append((f"p{i}", Tp2AttnEntry(core_a, i, "proj"),
                            ["x", "a_out"], ["o", "q", "k", "v", "dyn1"]))
        mb = B.save_program(entries, attn_path)
        print(f"Exported {attn_path} ({mb:.1f} MB, {time.time() - t1:.1f}s)", flush=True)

    return ffn_path, attn_path


def bench_plan(model, fn_names, warmup=5, iters=20, label=""):
    fns = [model.function(n) for n in fn_names]
    binds = []
    for f in fns:
        ins = {n: f.buffer("input", n) for n in f.input_names}
        outs = {n: f.buffer("output", n) for n in f.output_names}
        binds.append(f.bind(ins, outs))

    # Mode 1: Single-call per layer (required in TP2 because RDMA AllReduce sits between every call!)
    plans = [CB.Plan([b]) for b in binds]
    for _ in range(warmup):
        for p in plans:
            p.run()
    ts_sep = []
    per_layer = np.zeros((iters, len(plans)))
    for it in range(iters):
        t0 = time.perf_counter()
        for li, p in enumerate(plans):
            tp0 = time.perf_counter()
            p.run()
            per_layer[it, li] = (time.perf_counter() - tp0) * 1e3
        ts_sep.append((time.perf_counter() - t0) * 1e3)

    # Mode 2: Chained Plan (upper-bound check for Swift/ANE dispatch overhead)
    chained = CB.Plan(binds)
    for _ in range(warmup):
        chained.run()
    ts_ch = []
    for _ in range(iters):
        t0 = time.perf_counter()
        chained.run()
        ts_ch.append((time.perf_counter() - t0) * 1e3)

    med_sep = float(np.median(ts_sep))
    min_sep = float(np.min(ts_sep))
    med_ch = float(np.median(ts_ch))
    med_layers = [round(float(np.median(per_layer[:, i])), 3) for i in range(len(plans))]
    print(f"  {label:28s}: sep_5x={med_sep:6.3f} ms (min {min_sep:6.3f}) | chained={med_ch:6.3f} ms | per-L={med_layers}", flush=True)
    return med_sep, med_ch, med_layers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=1, help="TP2 rank (0=8192 ch, 1=9216 ch bottleneck)")
    ap.add_argument("--cleanup", action="store_true", help="Delete CoreAI cache entries and remove temp dir")
    ap.add_argument("--export-only", action="store_true")
    args = ap.parse_args()

    if args.cleanup:
        pkgs = sorted(OUT_DIR.glob("*.aimodel"))
        if pkgs:
            cmd = [sys.executable, str(FORGE_DIR / "scripts/coreai_cache_delete.py"), "--delete",
                   *[str(p) for p in pkgs]]
            print("Running:", " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)
        subprocess.run(["rm", "-rf", str(OUT_DIR)], check=True)
        print("Cleaned up", OUT_DIR, flush=True)
        return

    os.environ.setdefault("MPSGRAPH_ANE_BONDED_COMPILE_MODE", "2")
    ffn_path, attn_path = export_models(args.rank)
    if args.export_only:
        return

    print(f"\n=== Compiling & Benchmarking TP2 Rank-{args.rank} ANE Drafter (5 distinct layers) ===", flush=True)
    t0 = time.time()
    m_ffn = CB.Model(ffn_path, compute="ane")
    print(f"Loaded m_ffn in {time.time() - t0:.1f}s", flush=True)
    f_sep, _, _ = bench_plan(m_ffn, [f"f{i}" for i in range(5)], label="5L FFN full (ln+mkp+gc0+mlp)")
    c_sep, _, _ = bench_plan(m_ffn, [f"c{i}" for i in range(5)], label="5L FFN core (gate+up+down)")

    t1 = time.time()
    m_attn = CB.Model(attn_path, compute="ane")
    print(f"Loaded m_attn in {time.time() - t1:.1f}s", flush=True)
    a_sep, _, _ = bench_plan(m_attn, [f"a{i}" for i in range(5)], label="5L Attn full (incl W=2048 ring)")
    p_sep, _, _ = bench_plan(m_attn, [f"p{i}" for i in range(5)], label="5L Attn proj-only (no ring)")

    # Reference: existing 1x full 5L ANE drafter (935 MB)
    ref_path = Path("/Users/anemll/Models/anemll-forge-qwen3.8-27B-192K/drafter/c1_jobB_gptq/dflash2_lut4_gptq_nohead.aimodel")
    if ref_path.exists():
        m_ref = CB.Model(ref_path, compute="ane")
        fn = m_ref.function("draft")
        ins = {n: fn.buffer("input", n) for n in fn.input_names}
        outs = {n: fn.buffer("output", n) for n in fn.output_names}
        pl = CB.Plan([fn.bind(ins, outs)])
        for _ in range(3):
            pl.run()
        ts = []
        for _ in range(15):
            t2 = time.perf_counter()
            pl.run()
            ts.append((time.perf_counter() - t2) * 1e3)
        print(f"  {'1x ANE full 5L ref (935MB)':28s}: {np.median(ts):6.3f} ms (min {np.min(ts):6.3f})", flush=True)

    # Summary with 10x RDMA AllReduce (~0.35 ms)
    rdma10 = 0.35
    print(f"\n=== SUMMARY (Rank {args.rank}, F_mlp={8192 if args.rank == 0 else 9216}) ===", flush=True)
    print(f"  5L ANE FFN full   = {f_sep:.3f} ms  (386 MB -> {386.0 / f_sep:.1f} GB/s single-Mac)", flush=True)
    print(f"  5L ANE FFN core   = {c_sep:.3f} ms  (353 MB -> {353.0 / c_sep:.1f} GB/s single-Mac)", flush=True)
    print(f"  5L ANE Attn full  = {a_sep:.3f} ms  (136 MB -> {136.0 / a_sep:.1f} GB/s single-Mac)", flush=True)
    print(f"  5L ANE Attn proj  = {p_sep:.3f} ms  (136 MB -> {136.0 / p_sep:.1f} GB/s single-Mac)", flush=True)
    print(f"  Full 2x ANE est (5L Attn + 5L FFN + 10x RDMA 0.35ms, excl fc/ctx_kv/gconv1): {a_sep + f_sep + rdma10:.3f} ms", flush=True)


if __name__ == "__main__":
    main()
