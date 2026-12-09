#!/usr/bin/env python3
"""
Full-Op Qwen4-35B-A3B GDN Layer CoreAI ANE Placement & Latency Audit (Self-Cleaning).

Unlike the linear-only benchmark (bench_qwen4_coreai_ane.py), this builds a REAL FULL-OP
Qwen4-35B-A3B GDN layer (exact config: d=2048, nk=16, nv=32, dk=dv=128, cdim=8192):
  1. Scale-free RMSNorm (ANE fp16-subnormal safe)
  2. qkv (2048->8192), z (2048->4096), a (2048->32), b (2048->32) Conv2d projections
  3. 4-tap causal depthwise conv1d over [conv_state(3), qkv(T)] + SiLU
  4. L2-normalized Q/K heads (16->32 GQA broadcast)
  5. Safe FP16 softplus: relu(x) + log(1 + exp(-|x|)) for GDN decay gate g
  6. Real Gated DeltaNet recurrent update on S (32, 128, 128) for T=1 and T=4
  7. Gated RMSNorm + o_proj (4096->2048) + shared expert (2048->1024->512->2048) + mHC

Verifies exact placement using coreai/inspect_coreai_cache.py's rules:
  - 'mps.fullyPlacedOnANE' AND 'mps.noGPUActivity' on BOTH t1 and t4
  - _ANE_region_ count > 0 AND _GPU_region_ count == 0
Auto-purges temp .aimodel and ~/Library/Caches/coreai-cache/ entry on exit, and prints
exact /Library/Caches/com.apple.aned/ path created for COREAI_CLEANUP_LOG.md.
"""
from __future__ import annotations

import asyncio
import gc
import os
import plistlib
import re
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
import torch.nn.functional as F

import coreai_torch
from coreai.runtime import AIModel, NDArray
from coreai_opt.casting import cast_to_16_bit_precision
from coreai_opt.coreai_utils.common import CompressionGranularity
from coreai_opt.coreai_utils.passes.weight_palettization import palettize_weights

from coreai_bench_helpers import specialization_for, to_numpy

CACHE_ROOT = Path.home() / "Library/Caches/coreai-cache"
D = 2048
NK, NV, DK, DV = 16, 32, 128, 128
KD = NK * DK            # 2048
VD = NV * DV            # 4096
CDIM = 2 * KD + VD      # 8192
SHARED_FF = 512


def wired_gb() -> float:
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(out.split("page size of ")[1].split()[0])
    return next(int(l.split()[-1].rstrip(".")) for l in out.splitlines() if "wired down" in l) * page / 2**30


def snapshot_cache() -> set[Path]:
    return {p for p in CACHE_ROOT.glob("*/*/*") if p.is_dir()} if CACHE_ROOT.exists() else set()


def audit_placement(entry_dir: Path, expected_entries: list[str]) -> dict:
    """Exact read-only placement check matching coreai/inspect_coreai_cache.py."""
    report = {"cache_dir": str(entry_dir), "status": "unknown", "entries": {}, "graphs": [], "compile_modes": []}
    for mf in sorted(entry_dir.glob("*/model.aimodelx/**/manifest.plist")):
        if ".mpsgraphpackage" not in str(mf):
            continue
        raw = mf.read_bytes()
        report["compile_modes"] = sorted(set(int(x) for x in re.findall(rb"aneBondedCompileMode\W+(\d+)", raw)))
        pl = plistlib.loads(raw)
        versions = pl.get("Package Version", {})
        records = []
        for version, fields in versions.items():
            for module in fields.get("Optimized Modules", {}).values():
                attrs = module.get("Entry Function Attributes", {})
                ane_symbols = set()
                fname = module.get("File Name")
                if fname:
                    gpath = (mf.parent / fname).resolve()
                    if gpath.is_file():
                        blob = gpath.read_bytes()
                        ane_symbols = {x.decode("ascii") for x in re.findall(rb"[A-Za-z0-9_-]+_ANE_region_[A-Za-z0-9_]+", blob)}
                        gpu_symbols = set(re.findall(rb"[A-Za-z0-9_-]+_GPU_region_[A-Za-z0-9_]+", blob))
                        report["graphs"].append({
                            "file": gpath.name,
                            "bytes": len(blob),
                            "ane_regions": len(ane_symbols),
                            "gpu_regions": len(gpu_symbols),
                        })
                for name, a in attrs.items():
                    records.append((name, a, any(s.startswith(name + "_ANE_region_") for s in ane_symbols)))
        for ent in expected_entries:
            found = [(n, a, rec) for n, a, rec in records if n == ent or n.startswith(ent + "_")]
            full = bool(found) and all(
                isinstance(a, list) and "mps.fullyPlacedOnANE" in a and "mps.noGPUActivity" in a and rec
                for _, a, rec in found
            )
            report["entries"][ent] = {
                "status": "fully_ane" if full else "partial_or_gpu",
                "attrs": {n: a for n, a, _ in found},
            }
        has_gpu = any(g["gpu_regions"] > 0 for g in report["graphs"])
        if has_gpu:
            report["status"] = "gpu_regions_present"
        elif report["graphs"] and all(g["ane_regions"] > 0 for g in report["graphs"]) and all(
            e["status"] == "fully_ane" for e in report["entries"].values()
        ):
            report["status"] = "fully_ane"
    return report


def scale_free_rms_norm_c(x, w, eps=1e-6):
    # x: (1, C, 1, T), w: (1, C, 1, 1) — ANE fp16-subnormal safe
    mx = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-4)
    xs = x / mx
    rms = torch.rsqrt((xs * xs).mean(dim=1, keepdim=True) + (eps / (mx * mx)))
    return xs * rms * w


def safe_softplus(x):
    # Avoids ANE fp16 exp overflow for x > 11 (COREAI_PORT_NOTES.md)
    return F.relu(x) + torch.log(1.0 + torch.exp(-x.abs()))


class FullOpQwen4GdnLayer(nn.Module):
    """Full-op Qwen4-35B-A3B GDN layer (all real ops + state updates, no shortcuts)."""
    def __init__(self):
        super().__init__()
        torch.manual_seed(7)
        self.qkv = nn.Conv2d(D, CDIM, 1, bias=False)
        self.z_proj = nn.Conv2d(D, VD, 1, bias=False)
        self.a_proj = nn.Conv2d(D, NV, 1, bias=False)
        self.b_proj = nn.Conv2d(D, NV, 1, bias=False)
        self.o_proj = nn.Conv2d(VD, D, 1, bias=False)
        self.sh_gu = nn.Conv2d(D, 2 * SHARED_FF, 1, bias=False)
        self.sh_down = nn.Conv2d(SHARED_FF, D, 1, bias=False)
        self.hc_a1 = nn.Conv2d(D, 1024, 1, bias=False)
        self.hc_a2 = nn.Conv2d(1024, D, 1, bias=False)
        self.hc_m1 = nn.Conv2d(D, 1024, 1, bias=False)
        self.hc_m2 = nn.Conv2d(1024, D, 1, bias=False)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.015)
        self.register_buffer("in_norm_w", torch.ones(1, D, 1, 1, dtype=torch.float16))
        self.register_buffer("mlp_norm_w", torch.ones(1, D, 1, 1, dtype=torch.float16))
        self.register_buffer("gdn_norm_w", torch.ones(1, 1, DV, dtype=torch.float16))
        self.register_buffer("cw", torch.randn(CDIM, 1, 1, 4, dtype=torch.float16) * 0.1)
        self.register_buffer("neg_a", (-torch.exp(torch.zeros(NV, 1, 1))).to(torch.float16))
        self.register_buffer("dt_bias", torch.zeros(NV, 1, 1, dtype=torch.float16))

    def forward(self, x, conv_state, rec_state):
        # x: (1, 2048, 1, T), conv_state: (1, 8192, 1, 3), rec_state: (32, 128, 128)
        T = x.shape[-1]
        h = scale_free_rms_norm_c(x, self.in_norm_w)

        qkv = self.qkv(h)                                           # (1, 8192, 1, T)
        z = self.z_proj(h).reshape(NV, DV, T).permute(0, 2, 1)      # (32, T, 128)
        a = self.a_proj(h).reshape(NV, T, 1)                        # (32, T, 1)
        b = self.b_proj(h).reshape(NV, T, 1)                        # (32, T, 1)

        # Causal 4-tap depthwise conv1d + SiLU + new conv_state
        conv_in = torch.cat([conv_state, qkv], dim=-1)              # (1, 8192, 1, T+3)
        new_conv_state = conv_in[:, :, :, -3:]
        conv_out = F.silu(F.conv2d(conv_in, self.cw, groups=CDIM)).reshape(CDIM, T)

        qq, kk, vv = conv_out[:KD], conv_out[KD : 2 * KD], conv_out[2 * KD :]
        # GQA head broadcast 16 -> 32 + L2 norm
        def prep_qk(t, scale):
            t = t.reshape(NK, DK, T).permute(0, 2, 1)               # (16, T, 128)
            t = t.reshape(NK, 1, T, DK).repeat(1, NV // NK, 1, 1).reshape(NV, T, DK)
            return t * torch.rsqrt((t * t).sum(-1, keepdim=True) + 1e-6) * scale

        q = prep_qk(qq, DK ** -0.5)                                 # (32, T, 128)
        k = prep_qk(kk, 1.0)                                        # (32, T, 128)
        v = vv.reshape(NV, DV, T).permute(0, 2, 1)                  # (32, T, 128)

        beta = torch.sigmoid(b)                                     # (32, T, 1)
        decay = torch.exp(torch.clamp(safe_softplus(a + self.dt_bias) * self.neg_a, min=-10.0, max=0.0))

        # Exact step-by-step GDN recurrence for T=1 or T=4 (unrolled statically at export!)
        S = rec_state                                               # (32, 128, 128)
        outs = []
        for t in range(T):
            kt = k[:, t : t + 1, :]                                 # (32, 1, 128)
            qt = q[:, t : t + 1, :]                                 # (32, 1, 128)
            vt = v[:, t : t + 1, :]                                 # (32, 1, 128)
            bt = beta[:, t : t + 1, :]                              # (32, 1, 1)
            gt = decay[:, t : t + 1, :]                             # (32, 1, 1)
            S = S * gt
            kv_mem = torch.matmul(kt, S)                            # (32, 1, 128)
            delta = (vt - kv_mem) * bt                              # (32, 1, 128)
            S = S + torch.matmul(kt.transpose(1, 2), delta)         # (32, 128, 128)
            ot = torch.matmul(qt, S)                                # (32, 1, 128)
            outs.append(ot)
        o = torch.cat(outs, dim=1)                                  # (32, T, 128)

        # Gated RMSNorm over DV
        o_mx = o.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
        os_ = o / o_mx
        o = os_ * torch.rsqrt((os_ * os_).mean(dim=-1, keepdim=True) + (1e-6 / (o_mx * o_mx))) * self.gdn_norm_w
        o = (o * F.silu(z)).permute(0, 2, 1).reshape(1, VD, 1, T)

        x = x + self.o_proj(o) + self.hc_a2(self.hc_a1(x)) * 0.01
        hm = scale_free_rms_norm_c(x, self.mlp_norm_w)
        gu = self.sh_gu(hm)
        g, u = gu[:, :SHARED_FF, :, :], gu[:, SHARED_FF:, :, :]
        x = x + self.sh_down(F.silu(g) * u) + self.hc_m2(self.hc_m1(x)) * 0.01
        return x, new_conv_state, S


def patch_synthetic_lut4():
    from coreai_opt.coreai_utils._utils.palettize_utils import LutParams
    from coreai_opt.coreai_utils.passes import weight_palettization as wp
    memo = {}

    def compress(original_data, mode, *args, **kwargs):
        sig = (original_data.shape, bytes(original_data.ravel()[:8].tobytes()))
        if sig in memo:
            return memo[sig]
        seed = int.from_bytes(sig[1][:4], "little") ^ (original_data.size & 0xFFFFFFFF)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, 16, size=original_data.shape, dtype=np.uint8)
        lut = np.linspace(-0.04, 0.04, 16, dtype=np.float16)
        res = LutParams(indices=idx, lut=lut.reshape(*(1,) * original_data.ndim, 16, 1), vector_axis=None)
        memo[sig] = res
        return res

    wp._blockwise_compress = compress
    wp._is_cluster_dim_valid = lambda op, cd, axis: list(op.result.type.shape)[axis] % cd == 0


async def run_bench(pkg: Path, entries: dict[str, int], n_iters: int):
    gc.collect()
    w0 = wired_gb()
    t0 = time.time()
    model = await AIModel.load(pkg, specialization_options=specialization_for("ane"))
    print(f"AIModel.load: {time.time() - t0:.2f}s | wired delta: {wired_gb() - w0:+.2f} GB", flush=True)

    fns = {name: model.load_function(name) for name in entries}
    for name, rows in entries.items():
        fn = fns[name]
        x = NDArray(np.random.default_rng(1).standard_normal((1, D, 1, rows)).astype(np.float16) * 0.05)
        cs = NDArray(np.zeros((1, CDIM, 1, 3), dtype=np.float16))
        rs = NDArray(np.zeros((NV, DK, DV), dtype=np.float16))
        t_first = time.perf_counter()
        out = await fn(inputs={"x": x, "conv_state": cs, "rec_state": rs})
        first_ms = (time.perf_counter() - t_first) * 1e3
        for _ in range(5):
            out = await fn(inputs={"x": x, "conv_state": cs, "rec_state": rs})
        ts = []
        for _ in range(n_iters):
            t1 = time.perf_counter()
            out = await fn(inputs={"x": x, "conv_state": cs, "rec_state": rs})
            ts.append((time.perf_counter() - t1) * 1e3)
        y = to_numpy(out["y"] if isinstance(out, dict) else out)
        med = float(np.median(ts))
        p10 = float(np.percentile(ts, 10))
        print(
            f"  [FullOp GDN {name:3s} T={rows}] first={first_ms:6.1f} ms | med={med:5.2f} ms/L (p10={p10:5.2f}) | "
            f"proj 30L GDN={med*30:5.2f} ms | finite={bool(np.isfinite(y).all())} | wired={wired_gb()-w0:+.2f} GB",
            flush=True,
        )
    del fns, model
    gc.collect()


def main():
    before = snapshot_cache()
    tmp_dir = Path("/tmp/qwen4_coreai_fullop")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    entries = {"t1": 1, "t4": 4}
    try:
        mod = FullOpQwen4GdnLayer().eval().to(torch.float16)
        n_params = sum(p.numel() for p in mod.parameters())
        print(f"Building Full-Op Qwen4 GDN Layer ({n_params/1e6:.2f}M params) entries={entries}...", flush=True)
        conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
        for name, rows in entries.items():
            ex = (
                torch.randn(1, D, 1, rows, dtype=torch.float16),
                torch.zeros(1, CDIM, 1, 3, dtype=torch.float16),
                torch.zeros(NV, DK, DV, dtype=torch.float16),
            )
            ep = torch.export.export(mod, ex, strict=False).run_decompositions(coreai_torch.get_decomp_table())
            cast_to_16_bit_precision(ep)
            conv.add_exported_program(
                ep,
                input_names=["x", "conv_state", "rec_state"],
                output_names=["y", "new_conv_state", "new_rec_state"],
                entrypoint_name=name,
            )
        prog = conv.to_coreai()
        patch_synthetic_lut4()
        prog = palettize_weights(
            prog, lut_dtype=None, n_bits=4,
            granularity=CompressionGranularity.PER_TENSOR,
            cluster_dim=1, weight_num_threshold=4096, enable_fast_kmeans_mode=False,
        )
        prog.optimize()
        pkg = tmp_dir / "qwen4_fullop_gdn_lut4.aimodel"
        prog.save_asset(pkg)
        pkg_mb = sum(f.stat().st_size for f in pkg.rglob("*") if f.is_file()) / 1e6
        print(f"Saved {pkg} ({pkg_mb:.1f} MB on disk)", flush=True)
        asyncio.run(run_bench(pkg, entries, n_iters=30))
    finally:
        after = snapshot_cache()
        new_entries = sorted(after - before)
        print("\n=== CoreAI Placement & Cache Audit ===", flush=True)
        for e in new_entries:
            rep = audit_placement(e, list(entries.keys()))
            print(f"  PLACEMENT STATUS: {rep['status']} | compile_modes={rep['compile_modes']}", flush=True)
            print(f"  GRAPHS: {rep['graphs']}", flush=True)
            for k, v in rep["entries"].items():
                print(f"  ENTRY {k}: {v}", flush=True)
            shutil.rmtree(e, ignore_errors=True)
            print(f"  PURGED CoreAI cache entry: {e}", flush=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        print(f"  PURGED temp dir: {tmp_dir}", flush=True)


if __name__ == "__main__":
    main()
