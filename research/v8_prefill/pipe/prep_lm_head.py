#!/usr/bin/env python3
"""Pack 4-bit LUT lm_head.safetensors + final RMSNorm weight into tile-major GPU binary for batched LM head (A2).

Output in `--out-dir` (typically the GPU tables directory, e.g. w_dec8ts_c1_local/):
  - lm_head_4b.bin   : [V/32, K/64, 64, 16] uint8 packed 4-bit nibbles (606 MiB, mmap'd zero-copy by libgpu_v8_batch)
  - lm_head_meta.bin : header + normw[K] f32 + lut[16] f32 + scale[V] f32 (~1.0 MiB)

Usage:
  python research/v8_prefill/pipe/prep_lm_head.py \
      --lm-head /Volumes/SSD4TB/anemll-forge-research/exports/release_vq3pA_c1/lm_head.safetensors \
      --normw   /Volumes/SSD4TB/anemll-forge-research/hf_stage_96k_c1/drafter/c1_jobB_gptq/head_normw_fp16.npy \
      --out-dir /Volumes/SSD4TB/anemll-forge-research/hf_stage_96k_c1/gpu/w_dec8ts_c1_local
"""
from __future__ import annotations

import argparse
import struct
import time
from pathlib import Path

import numpy as np
from safetensors import safe_open


def pack_lm_head(lm_head_path: Path, normw_path: Path, out_dir: Path) -> None:
    t0 = time.perf_counter()
    with safe_open(str(lm_head_path), framework="numpy") as f:
        idx = f.get_tensor("lm_head.idx")    # [V, K] uint8 (values 0..15)
        lut = f.get_tensor("lm_head.lut")    # [16, 1] or [16] fp16
        scale = f.get_tensor("lm_head.scale")  # [V] fp16
    V, K = idx.shape
    assert V % 32 == 0 and K % 64 == 0, f"expected V%32==0 and K%64==0, got {(V, K)}"
    assert lut.size == 16 and scale.shape == (V,), (lut.shape, scale.shape)

    normw = np.load(str(normw_path)).reshape(-1).astype(np.float32)
    assert normw.shape == (K,), f"normw shape {normw.shape} != ({K},)"
    lut_f32 = lut.reshape(16).astype(np.float32)
    scale_f32 = scale.reshape(V).astype(np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / "lm_head_4b.bin"
    meta_path = out_dir / "lm_head_meta.bin"

    # Pack into [V/32, K/64, 64, 16] uint8:
    # For each tile (vt = 0..V/32-1, kt = 0..K/64-1), for each k_in = 0..63, for each pair p = 0..15:
    #   byte = idx[vt*32 + 2*p, kt*64 + k_in] | (idx[vt*32 + 2*p + 1, kt*64 + k_in] << 4)
    # This makes each 32x64 tile a contiguous 1024-byte block where 128 threads load 8 bytes (uint2) each
    # and decode 16 int8 weights into channel-major W[k_in][ch] with zero bank conflicts!
    vt_n = V // 32
    kt_n = K // 64
    chunk_vt = 256  # process 8192 vocab rows at a time (~40 MiB peak temp RAM)
    with open(bin_path, "wb") as bf:
        for vt0 in range(0, vt_n, chunk_vt):
            vt1 = min(vt0 + chunk_vt, vt_n)
            sub = idx[vt0 * 32 : vt1 * 32]  # [c*32, K] uint8
            # Reshape -> [c, 16, 2, kt_n, 64] -> transpose to [c, kt_n, 64, 16, 2]
            sub = sub.reshape(vt1 - vt0, 16, 2, kt_n, 64).transpose(0, 3, 4, 1, 2)
            packed = (sub[..., 0] | (sub[..., 1] << 4)).astype(np.uint8, copy=False)
            bf.write(np.ascontiguousarray(packed).tobytes())

    with open(meta_path, "wb") as mf:
        # Magic "LMH4", version 1, V, K (4 x uint32)
        mf.write(struct.pack("<4sIII", b"LMH4", 1, V, K))
        mf.write(normw.tobytes())
        mf.write(lut_f32.tobytes())
        mf.write(scale_f32.tobytes())

    dt = time.perf_counter() - t0
    print(
        f"packed lm_head ({V}x{K}) in {dt:.2f}s -> "
        f"{bin_path} ({bin_path.stat().st_size / (1024**2):.1f} MiB), "
        f"{meta_path} ({meta_path.stat().st_size / 1024:.1f} KiB)"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm-head", required=True, type=Path)
    ap.add_argument("--normw", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()
    pack_lm_head(args.lm_head, args.normw, args.out_dir)


if __name__ == "__main__":
    main()
