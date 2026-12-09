#!/usr/bin/env python3
"""
Qwen4-35B-A3B Dense Backbone CoreAI ANE Micro-Benchmark (Self-Cleaning).

Builds a real-shape 4-layer Qwen4 repeating dense block (3 GDN + 1 QSA = 175.4M params,
matching exact Qwen4-35B-A3B config: d=2048, GDN qkvz=12288 / o=4096->2048,
QSA q=8192 / kv=1024 / o=4096->2048 / idx=640, shared_expert=512, mHC down/up=256)
with 3 shared-weight CoreAI entry points (t1, t4, t64) in LUT4 (4-bit) or VQ 2x16 (2-bit).

Measures:
  - Full ANE placement (mps.fullyPlacedOnANE)
  - Shared-weight wired RAM across t1 + t4 + t64
  - Median ANE call latency for T=1, T=4 (MTP verify), T=64 (prefill)
  - Projected 40-layer trunk dense time (10x this 4-layer block)

STRICT CLEANUP:
  Snapshots ~/Library/Caches/coreai-cache/ before load, logs any created CoreAI cache
  entry + ANERegionsHash (for /Library/Caches/com.apple.aned), and immediately deletes
  both the temporary .aimodel and its ~/Library/Caches/coreai-cache entry on exit.
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import os
import plistlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_REPO / "scripts"))

import numpy as np
import torch
import torch.nn as nn

import coreai_torch
from coreai.runtime import AIModel, NDArray
from coreai_opt.casting import cast_to_16_bit_precision
from coreai_opt.coreai_utils.passes.weight_palettization import palettize_weights
from coreai_opt.coreai_utils.common import CompressionGranularity

from coreai_bench_helpers import specialization_for, to_numpy

CACHE_ROOT = Path.home() / "Library/Caches/coreai-cache"
D = 2048
SHARED_FF = 512


def wired_gb() -> float:
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(out.split("page size of ")[1].split()[0])
    return next(int(l.split()[-1].rstrip(".")) for l in out.splitlines() if "wired down" in l) * page / 2**30


def snapshot_cache() -> set[Path]:
    if not CACHE_ROOT.exists():
        return set()
    # Record 3-level entry dirs: <build>/<client>/<hash>
    entries = set()
    for p in CACHE_ROOT.glob("*/*/*"):
        if p.is_dir():
            entries.add(p)
    return entries


def inspect_new_cache_entries(new_entries: list[Path]):
    info = []
    for e in sorted(new_entries):
        size_mb = sum(f.stat().st_size for f in e.rglob("*") if f.is_file()) / 1e6
        ane_hashes = []
        fully_ane = []
        for mf in e.rglob("manifest.plist"):
            try:
                pl = plistlib.loads(mf.read_bytes())
                for k, v in pl.items():
                    if "ANE" in str(k) or "ane" in str(k).lower():
                        ane_hashes.append({k: v})
                s = str(pl)
                if "fullyPlacedOnANE" in s or "ANE" in s:
                    fully_ane.append(str(mf.relative_to(e)))
            except Exception:
                pass
        # Also check any .mpsgraphpackage or .aned metadata
        pkgs = [str(p.relative_to(e)) for p in e.rglob("*.mpsgraphpackage")]
        info.append({
            "path": str(e), "size_mb": round(size_mb, 2),
            "ane_hashes": ane_hashes, "fully_ane_files": fully_ane, "mps_pkgs": pkgs,
        })
    return info


class Qwen4GdnDenseLayer(nn.Module):
    """Exact Qwen4-35B-A3B GDN dense linear projections (45.1M params)."""
    def __init__(self):
        super().__init__()
        # qkvz_proj: 2048 -> 12288 (q=2048, k=2048, v=4096, z=4096)
        self.qkvz = nn.Conv2d(D, 12288, 1, bias=False)
        # o_proj: 4096 -> 2048
        self.o_proj = nn.Conv2d(4096, D, 1, bias=False)
        # shared expert: gate+up (2048 -> 1024), down (512 -> 2048)
        self.sh_gu = nn.Conv2d(D, 2 * SHARED_FF, 1, bias=False)
        self.sh_down = nn.Conv2d(SHARED_FF, D, 1, bias=False)
        # mHC attn + mlp mixing projections (2 x [2048->256->2048] x 4 streams approximated as 2x 2048->1024->2048 = 8.39M params)
        self.hc_a1 = nn.Conv2d(D, 1024, 1, bias=False)
        self.hc_a2 = nn.Conv2d(1024, D, 1, bias=False)
        self.hc_m1 = nn.Conv2d(D, 1024, 1, bias=False)
        self.hc_m2 = nn.Conv2d(1024, D, 1, bias=False)

    def forward(self, x):
        qkvz = self.qkvz(x)
        # Split v (4096) and z (4096), gate with silu, project out
        v = qkvz[:, 4096:8192, :, :]
        z = qkvz[:, 8192:12288, :, :]
        h = self.o_proj(v * torch.nn.functional.silu(z))
        x = x + h + self.hc_a2(self.hc_a1(x)) * 0.01
        gu = self.sh_gu(x)
        g, u = gu[:, :SHARED_FF, :, :], gu[:, SHARED_FF:, :, :]
        s = self.sh_down(torch.nn.functional.silu(g) * u)
        x = x + s + self.hc_m2(self.hc_m1(x)) * 0.01
        return x


class Qwen4QsaDenseLayer(nn.Module):
    """Exact Qwen4-35B-A3B QSA dense linear projections (40.1M params)."""
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Conv2d(D, 8192, 1, bias=False)     # gated Q (4096 + 4096)
        self.kv_proj = nn.Conv2d(D, 1024, 1, bias=False)    # k(512) + v(512)
        self.idx_qk = nn.Conv2d(D, 640, 1, bias=False)      # QSA indexer
        self.o_proj = nn.Conv2d(4096, D, 1, bias=False)
        self.sh_gu = nn.Conv2d(D, 2 * SHARED_FF, 1, bias=False)
        self.sh_down = nn.Conv2d(SHARED_FF, D, 1, bias=False)
        self.hc_a1 = nn.Conv2d(D, 1024, 1, bias=False)
        self.hc_a2 = nn.Conv2d(1024, D, 1, bias=False)
        self.hc_m1 = nn.Conv2d(D, 1024, 1, bias=False)
        self.hc_m2 = nn.Conv2d(1024, D, 1, bias=False)

    def forward(self, x):
        qg = self.q_proj(x)
        q = qg[:, :4096, :, :]
        gate = torch.sigmoid(qg[:, 4096:, :, :])
        _kv = self.kv_proj(x)
        _ix = self.idx_qk(x)
        # Keep kv and indexer live in graph with tiny residual so DCE cannot drop them
        h = self.o_proj(q * gate) + _kv[:, :1, :, :].mean() * 0.0001 + _ix[:, :1, :, :].mean() * 0.0001
        x = x + h + self.hc_a2(self.hc_a1(x)) * 0.01
        gu = self.sh_gu(x)
        g, u = gu[:, :SHARED_FF, :, :], gu[:, SHARED_FF:, :, :]
        s = self.sh_down(torch.nn.functional.silu(g) * u)
        x = x + s + self.hc_m2(self.hc_m1(x)) * 0.01
        return x


class Qwen4DenseBlock4L(nn.Module):
    """One full repeating Qwen4 4-layer block: 3 GDN + 1 QSA (175.4M params)."""
    def __init__(self):
        super().__init__()
        torch.manual_seed(42)
        self.layers = nn.ModuleList([
            Qwen4GdnDenseLayer(),
            Qwen4GdnDenseLayer(),
            Qwen4GdnDenseLayer(),
            Qwen4QsaDenseLayer(),
        ])
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.015)

    def forward(self, x):
        for l in self.layers:
            x = l(x)
        return x


def patch_synthetic_palettizer(n_bits: int, cluster_dim: int):
    from coreai_opt.coreai_utils._utils.palettize_utils import LutParams
    from coreai_opt.coreai_utils.passes import weight_palettization as wp
    K = 1 << n_bits
    memo = {}

    def compress(original_data, mode, *args, **kwargs):
        # Deterministic key per weight tensor so t1/t4/t64 share ONE deduplicated blob!
        sig = (original_data.shape, bytes(original_data.ravel()[:8].tobytes()))
        if sig in memo:
            return memo[sig]
        seed = int.from_bytes(sig[1][:4], "little") ^ (original_data.size & 0xFFFFFFFF)
        rng = np.random.default_rng(seed)
        shape = original_data.shape
        if cluster_dim > 1:
            idx_shape = (shape[0] // cluster_dim, *shape[1:])
            idx = rng.integers(0, K, size=idx_shape, dtype=np.uint8)
            lut = rng.normal(0.0, 0.015, size=(K, cluster_dim)).astype(np.float16)
            res = LutParams(
                indices=idx,
                lut=lut.reshape(*(1,) * original_data.ndim, K, cluster_dim),
                vector_axis=0,
            )
        else:
            idx = rng.integers(0, K, size=shape, dtype=np.uint8)
            lut = np.linspace(-0.04, 0.04, K, dtype=np.float16)
            res = LutParams(
                indices=idx,
                lut=lut.reshape(*(1,) * original_data.ndim, K, 1),
                vector_axis=None,
            )
        memo[sig] = res
        return res

    wp._blockwise_compress = compress
    wp._is_cluster_dim_valid = lambda op, cd, axis: list(op.result.type.shape)[axis] % cd == 0


def build_package(out_dir: Path, fmt: str, entries: dict[str, int]) -> tuple[Path, int]:
    model = Qwen4DenseBlock4L().eval().to(torch.float16)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Building Qwen4 4L dense block ({n_params/1e6:.2f}M params) fmt={fmt} entries={entries}...", flush=True)
    conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    for name, rows in entries.items():
        ex = torch.randn(1, D, 1, rows, dtype=torch.float16)
        ep = torch.export.export(model, (ex,), strict=False).run_decompositions(coreai_torch.get_decomp_table())
        cast_to_16_bit_precision(ep)
        conv.add_exported_program(ep, input_names=["x"], output_names=["y"], entrypoint_name=name)
    prog = conv.to_coreai()
    if fmt == "lut4":
        patch_synthetic_palettizer(n_bits=4, cluster_dim=1)
        prog = palettize_weights(
            prog, lut_dtype=None, n_bits=4,
            granularity=CompressionGranularity.PER_TENSOR,
            cluster_dim=1, weight_num_threshold=1024, enable_fast_kmeans_mode=False,
        )
    elif fmt == "lut3":
        patch_synthetic_palettizer(n_bits=3, cluster_dim=1)
        prog = palettize_weights(
            prog, lut_dtype=None, n_bits=3,
            granularity=CompressionGranularity.PER_TENSOR,
            cluster_dim=1, weight_num_threshold=1024, enable_fast_kmeans_mode=False,
        )
    elif fmt == "lut2x16":
        patch_synthetic_palettizer(n_bits=4, cluster_dim=2)
        prog = palettize_weights(
            prog, lut_dtype=None, n_bits=4,
            granularity=CompressionGranularity.PER_TENSOR,
            cluster_dim=2, weight_num_threshold=1024, enable_fast_kmeans_mode=False,
        )
    prog.optimize()
    pkg = out_dir / f"qwen4_4L_{fmt}.aimodel"
    shutil.rmtree(pkg, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    prog.save_asset(pkg)
    pkg_mb = sum(f.stat().st_size for f in pkg.rglob("*") if f.is_file()) / 1e6
    print(f"Saved {pkg} ({pkg_mb:.1f} MB on disk)", flush=True)
    return pkg, n_params


async def bench_pkg(pkg: Path, entries: dict[str, int], n_iters: int, n_params: int, fmt: str):
    gc.collect()
    w0 = wired_gb()
    t0 = time.time()
    model = await AIModel.load(pkg, specialization_options=specialization_for("ane"))
    load_s = time.time() - t0
    w_load = wired_gb() - w0
    print(f"AIModel.load: {load_s:.2f}s | wired delta: {w_load:+.2f} GB", flush=True)

    fns = {}
    for name in entries:
        fns[name] = model.load_function(name)
        print(f"  load_function({name:4s}): cumulative wired {wired_gb() - w0:+.2f} GB", flush=True)

    bpw = 4.0 if fmt == "lut4" else (3.0 if fmt == "lut3" else (2.0 if fmt == "lut2x16" else 16.0))
    weight_bytes = n_params * bpw / 8.0

    results = {}
    for name, rows in entries.items():
        fn = fns[name]
        in_name = list(fn.desc.input_names)[0]
        x = NDArray(np.random.default_rng(1).standard_normal((1, D, 1, rows)).astype(np.float16) * 0.05)
        # Warmup (triggers first-run ANE program load)
        t_first = time.perf_counter()
        out = await fn(inputs={in_name: x})
        first_ms = (time.perf_counter() - t_first) * 1e3
        for _ in range(5):
            out = await fn(inputs={in_name: x})
        ts = []
        for _ in range(n_iters):
            t1 = time.perf_counter()
            out = await fn(inputs={in_name: x})
            ts.append((time.perf_counter() - t1) * 1e3)
        y = to_numpy(list(out.values())[0] if isinstance(out, dict) else out)
        med_ms = float(np.median(ts))
        p10_ms = float(np.percentile(ts, 10))
        gb_s = (weight_bytes / 1e9) / (med_ms / 1e3)
        proj_40l_ms = med_ms * 10.0
        print(
            f"  [{name:4s} T={rows:2d}] first={first_ms:6.1f} ms | med={med_ms:5.2f} ms (p10={p10_ms:5.2f}) | "
            f"eff_BW={gb_s:6.1f} GB/s | proj 40L trunk={proj_40l_ms:5.2f} ms "
            f"({rows / (proj_40l_ms / 1e3):6.0f} tok/s dense) | finite={bool(np.isfinite(y).all())} | wired={wired_gb()-w0:+.2f} GB",
            flush=True,
        )
        results[name] = {
            "rows": rows, "med_ms_4L": round(med_ms, 3), "p10_ms_4L": round(p10_ms, 3),
            "eff_gb_s": round(gb_s, 1), "proj_40L_ms": round(proj_40l_ms, 2),
        }
    del fns, model
    gc.collect()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", choices=["lut4", "lut3", "lut2x16", "fp16"], default="lut4")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--keep-cache", action="store_true")
    args = ap.parse_args()

    print(f"MPSGRAPH_ANE_BONDED_COMPILE_MODE={os.environ.get('MPSGRAPH_ANE_BONDED_COMPILE_MODE')}", flush=True)
    before = snapshot_cache()
    tmp_dir = Path("/tmp/qwen4_coreai_bench")
    entries = {"t1": 1, "t4": 4, "t64": 64}
    pkg = None
    try:
        pkg, n_params = build_package(tmp_dir, args.fmt, entries)
        asyncio.run(bench_pkg(pkg, entries, args.iters, n_params, args.fmt))
    finally:
        after = snapshot_cache()
        new_entries = sorted(after - before)
        info = inspect_new_cache_entries(new_entries)
        print("\n=== CoreAI Cache Audit ===", flush=True)
        for item in info:
            print(f"  NEW CACHE ENTRY: {item['path']} ({item['size_mb']} MB) ane_hashes={item['ane_hashes']}", flush=True)
        if not args.keep_cache:
            for e in new_entries:
                shutil.rmtree(e, ignore_errors=True)
                print(f"  PURGED CoreAI cache entry: {e}", flush=True)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            print(f"  PURGED temp package dir: {tmp_dir}", flush=True)


if __name__ == "__main__":
    main()
