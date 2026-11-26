"""Lightweight (<1 GB RAM) exporter for ONLY tp1_ffn6k_<tag>_L00-03.aimodel with BOTH T=8 and T=16 entries.
Does NOT load embed_tokens_fp16.npy or run FP32 ref_layers prefill (safe beside forge or inside a window).
"""
from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path

import torch

V02 = "/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v02"
PIPE = str(Path(__file__).resolve().parents[1])
V8DIR = str(Path(__file__).resolve().parents[2] / "v8")
sys.path[:0] = [V02 + "/coreai", V02 + "/scripts", PIPE, V8DIR, str(Path(__file__).resolve().parent)]

os.environ.setdefault("EXPORT_DIR", "/Volumes/SSD4TB/anemll-forge-research/exports/release_vq3pA_sa_p64")
os.environ.setdefault("MODEL", "/Volumes/SSD4TB/Qwen3.8-27B")
os.environ.setdefault("MLP_SILU", "tanh")

import qwen38_coreai_build as B  # noqa: E402
import qwen38_ane_model as M  # noqa: E402
from export_arch3a_v2 import HalfFFN, WrapT  # noqa: E402


def main():
    out_pkg = Path(sys.argv[1])
    b0 = int(sys.argv[2]) if len(sys.argv) > 2 else 8192
    b1 = int(sys.argv[3]) if len(sys.argv) > 3 else 13312
    out_pkg.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    ck = M.Checkpoint()
    B.KNOWN_LUTS.clear()
    entries = []
    for i in range(4):
        W = B.layer_arrays(ck, i)
        m8 = HalfFFN(W, i, b0, b1, 8).eval().to(torch.float16)
        m16 = WrapT(m8, 16).eval()
        entries.append((f"ffn_L{i}_T8", m8, ["x"], ["y"]))
        entries.append((f"ffn_L{i}_T16", m16, ["x"], ["y"]))
        del W
        gc.collect()
    mb = B.save_program(entries, out_pkg)
    print(f"Saved {out_pkg} ({mb:.1f} MB, T=8+T=16 shared, [{b0}:{b1}]) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
