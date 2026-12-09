#!/usr/bin/env python3
"""Direct BF16 -> VQ 4x256 (5.44 GB, 34 B/row byte-indexed) PLE/Engram Sidecar Converter (M6 MPS GPU).

Reads per_layer_token_embd.weight [128, 160_003_584] BF16 directly from
Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf (NO IQ4_NL double quantization!) and writes:
  /Volumes/SSD4TB/Qwen4-35B-A3B/engram/qwen4_ple_vq4x256_bf16.bin

Binary layout ("QVQ4", 8192-byte aligned header):
  [0..31]     : <IIQIIII (magic=0x34515651, ver=1, n_rows=160003584, dim=128, K=256, d=4, row_bytes=34)
  [32..4127]  : float32 codebook [256, 4] (4096 bytes, L1-cache friendly for NEON)
  [4128..6175]: float16 codebook [256, 4] (2048 bytes)
  [6176..8191]: zero padding
  [8192..]    : n_rows * 34 bytes; row r = [fp16 scale (2B)] + [uint8 idx[32] (32B)]
"""
from __future__ import annotations

import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_ple_vq2x16 as bp

SRC_GGUF = "/Volumes/SSD4TB/Qwen4-35B-A3B/ds4/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf"
OUT_BIN = "/Volumes/SSD4TB/Qwen4-35B-A3B/engram/qwen4_ple_vq4x256_bf16.bin"
HEADER_BYTES = 8192
ROW_DIM = 128
K = 256
D = 4
ROW_BYTES = 2 + (ROW_DIM // D)  # 34 bytes
CHUNK_ROWS = 262_144            # 67.1 MB BF16 in -> 8.91 MB VQ4 out


def train_codebook_mps(src_path: str, abs_off: int, n_rows: int, device: torch.device) -> torch.Tensor:
    print(f"Sampling 24,000 real BF16 PLE rows for 4x256 codebook training...", flush=True)
    t0 = time.time()
    train_np = bp.sample_rows(src_path, abs_off, n_rows, n_sample=24_000, seed=1337)
    x = torch.from_numpy(train_np).to(device)  # (24000, 128) f32
    rms = torch.sqrt(torch.mean(x * x, dim=1, keepdim=True)).to(torch.float16).to(torch.float32).clamp(min=1e-7)
    xn = (x / rms).reshape(-1, D)  # (768000, 4)

    # k-means++ init on 65536 subset
    rng = np.random.default_rng(7)
    sub_idx = torch.from_numpy(rng.choice(xn.shape[0], size=65536, replace=False)).to(device)
    sub = xn[sub_idx]
    C = torch.empty((K, D), dtype=torch.float32, device=device)
    C[0] = sub[int(rng.integers(sub.shape[0]))]
    d2 = ((sub - C[0]) ** 2).sum(dim=1)
    for k in range(1, K):
        probs = (d2 / (d2.sum() + 1e-12)).cpu().numpy()
        probs = probs / probs.sum()
        C[k] = sub[int(rng.choice(sub.shape[0], p=probs))]
        d2 = torch.minimum(d2, ((sub - C[k]) ** 2).sum(dim=1))

    # 35 Lloyd iterations on MPS GPU
    for it in range(35):
        c_norm2 = (C * C).sum(dim=1)  # (K,)
        # Process in two halves to stay fast
        scores = c_norm2.unsqueeze(0) - 2.0 * (xn @ C.T)  # (768000, 256)
        idx = torch.argmin(scores, dim=1)
        sums = torch.zeros_like(C)
        cnts = torch.zeros(K, dtype=torch.float32, device=device)
        sums.index_add_(0, idx, xn)
        cnts.index_add_(0, idx, torch.ones_like(idx, dtype=torch.float32))
        mask = cnts > 0
        C[mask] = sums[mask] / cnts[mask].unsqueeze(1)
    # Round centroids to FP16 precision (matches runtime)
    C = C.to(torch.float16).to(torch.float32)
    print(f"Trained 4x256 codebook in {time.time() - t0:.2f}s (min/max={C.min().item():.3f}/{C.max().item():.3f})", flush=True)
    return C


def convert_all(src_path: str, out_path: str):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Converter device: {device}", flush=True)
    name, dims, ttype, abs_off = bp.find_ple_tensor(src_path)
    assert dims[0] == ROW_DIM and ttype == 30, f"Unexpected tensor {name} {dims} type={ttype}"
    n_rows = int(dims[1])
    print(f"Source: {name} dims={dims} BF16 @ offset {abs_off}", flush=True)

    C = train_codebook_mps(src_path, abs_off, n_rows, device)  # (256, 4) f32
    C_T_f32 = C.T.contiguous()                                 # (4, 256) f32 (avoid FP16 assignment jitter)
    c_norm2_f32 = (C * C).sum(dim=1).unsqueeze(0)              # (1, 256) f32
    C_f32_np = C.cpu().numpy().astype(np.float32)
    C_f16_np = C_f32_np.astype(np.float16)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    header = bytearray(HEADER_BYTES)
    struct.pack_into("<IIQIIII", header, 0, 0x34515651, 1, n_rows, ROW_DIM, K, D, ROW_BYTES)
    header[32 : 32 + 4096] = C_f32_np.tobytes()
    header[4128 : 4128 + 2048] = C_f16_np.tobytes()

    t_start = time.time()
    out_row_buf = np.empty((CHUNK_ROWS, ROW_BYTES), dtype=np.uint8)

    with open(src_path, "rb") as fin, open(out_path, "wb") as fout:
        fout.write(header)
        fin.seek(abs_off)
        done = 0
        chunk_idx = 0
        while done < n_rows:
            m = min(CHUNK_ROWS, n_rows - done)
            raw = fin.read(m * ROW_DIM * 2)
            assert len(raw) == m * ROW_DIM * 2
            # Zero-copy BF16 view -> MPS GPU
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(m, ROW_DIM)
            # BF16 -> f32 on MPS via uint16 -> bfloat16 reinterpret
            t_bf16 = torch.from_numpy(u16.copy()).view(torch.bfloat16).to(device)
            t_f32 = t_bf16.to(torch.float32)
            rms = torch.sqrt(torch.mean(t_f32 * t_f32, dim=1, keepdim=True))
            inv_rms = 1.0 / rms.clamp(min=1e-7)
            xn = (t_f32 * inv_rms).reshape(-1, D)  # (m*32, 4) f32

            # Process in sub-batches of 1M vectors in FP32 to avoid FP16 assignment jitter
            idx_out = torch.empty(xn.shape[0], dtype=torch.uint8, device=device)
            sub_v = 1_048_576
            for s in range(0, xn.shape[0], sub_v):
                e = min(s + sub_v, xn.shape[0])
                scores = c_norm2_f32 - 2.0 * (xn[s:e] @ C_T_f32)
                idx_out[s:e] = torch.argmin(scores, dim=1).to(torch.uint8)

            # Optimal least-squares per-row scale: s_ls = (x . c) / (c . c)
            # Fixes Lloyd k-means centroid shrinkage (~5-10% systematic under-scaling of raw RMS)!
            c_rec = C[idx_out.long()].reshape(m, ROW_DIM)
            denom = (c_rec * c_rec).sum(dim=1).clamp(min=1e-12)
            s_ls = (t_f32 * c_rec).sum(dim=1) / denom
            rms_f16 = s_ls.to(torch.float16)

            scales_u8 = rms_f16.cpu().numpy().view(np.uint8).reshape(m, 2)
            codes_u8 = idx_out.cpu().numpy().reshape(m, ROW_DIM // D)
            buf = out_row_buf[:m]
            buf[:, :2] = scales_u8
            buf[:, 2:] = codes_u8
            fout.write(buf.tobytes())

            done += m
            chunk_idx += 1
            if chunk_idx % 50 == 0 or done == n_rows:
                el = time.time() - t_start
                pct = 100.0 * done / n_rows
                gb_s = (done * ROW_DIM * 2 / 1e9) / max(el, 1e-6)
                eta = (n_rows - done) / (done / max(el, 1e-6))
                print(f"  [{pct:5.1f}%] {done:>11,d} / {n_rows:,d} rows | {el:5.1f}s | {gb_s:.2f} GB/s BF16 | ETA {eta:4.1f}s", flush=True)

    sz = os.path.getsize(out_path)
    expected = HEADER_BYTES + n_rows * ROW_BYTES
    assert sz == expected, f"Size mismatch: {sz} != {expected}"
    print(f"DONE! Wrote {out_path}: {sz:,d} bytes ({sz/1e9:.3f} GB / {sz/(1024**3):.3f} GiB) in {time.time()-t_start:.1f}s", flush=True)

    # Verify accuracy by reading back 2,000 random rows directly from the written file!
    rng = np.random.default_rng(999)
    idxs = np.sort(rng.choice(n_rows, size=2000, replace=False))
    orig = np.empty((2000, ROW_DIM), dtype=np.uint16)
    recon = np.empty((2000, ROW_DIM), dtype=np.float32)
    with open(src_path, "rb") as fs, open(out_path, "rb") as fq:
        for i, r in enumerate(idxs):
            fs.seek(abs_off + int(r) * ROW_DIM * 2)
            orig[i] = np.frombuffer(fs.read(ROW_DIM * 2), dtype=np.uint16)
            fq.seek(HEADER_BYTES + int(r) * ROW_BYTES)
            rec = fq.read(ROW_BYTES)
            sc = float(np.frombuffer(rec[:2], dtype=np.float16)[0])
            codes = np.frombuffer(rec[2:], dtype=np.uint8)
            recon[i] = (C_f32_np[codes].reshape(-1)) * sc
    orig_f32 = bp.bf16_to_f32(orig)
    med, mean, p95, cos = bp.rel_rmse_stats(orig_f32, recon)
    print(f"DIRECT BF16 -> VQ 4x256 READBACK VERIFY (2,000 held-out rows): med_rel_RMSE={med:.4f} mean={mean:.4f} p95={p95:.4f} med_cos={cos:.5f}", flush=True)


if __name__ == "__main__":
    convert_all(SRC_GGUF, OUT_BIN)
