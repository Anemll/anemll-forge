#!/usr/bin/env python3
"""
Empirical PLE/Engram (per_layer_token_embd.weight, [128, 160_003_584] BF16)
compression benchmark on REAL Qwen4-35B-A3B rows from Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf.

Measures median relative RMSE vs BF16 (exact same metric as Unsloth's engram table:
  Q8_0   21.76 GB -> 0.0053
  Q5_1   15.36 GB -> 0.0377
  IQ4_NL 11.52 GB -> 0.0758
) across:
  - 2D-VQ 2x16 (global 16 pairs + per-row FP16 scale)       ->  5.44 GB (2.125 bpw)
  - 2D-VQ 2x16 (global 16 pairs + 4x32-elem FP16 scales)    ->  6.40 GB (2.500 bpw)
  - 2D-VQ 2x16 (per-row 4x32 + residual / 2x64 codebook)    ->  6.72–8.00 GB
  - 2D-VQ 2x256 (byte-indexed 2D pair, 4.0 bpw + row scale) -> 10.56 GB (4.125 bpw)
  - 4D-VQ 4x256 (byte-indexed 4D tuple, 2.0 bpw + row scale)->  5.44 GB (2.125 bpw)
  - 4D-VQ 4x256 + 4x32 scales                               ->  6.40 GB (2.500 bpw)
  - Scalar Q2_0 / Q3_0 / Q4_0 (32-elem blocks)
"""

import struct
import sys
import time
import numpy as np

GGUF_PATH = "/Volumes/SSD4TB/Qwen4-35B-A3B/ds4/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf"
TOTAL_ROWS = 160_003_584
ROW_DIM = 128

FIX = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def find_ple_tensor(path: str):
    with open(path, "rb") as f:
        b = f.read(32 * 1024 * 1024)
    magic, ver, nt, nkv = struct.unpack_from("<4sIQQ", b, 0)
    assert magic == b"GGUF", f"Bad GGUF magic {magic}"
    p, align = 24, 32

    def skip(pos, t):
        if t in FIX:
            return pos + FIX[t]
        if t == 8:
            return pos + 8 + struct.unpack_from("<Q", b, pos)[0]
        et, n = struct.unpack_from("<IQ", b, pos)
        pos += 12
        if et in FIX:
            return pos + n * FIX[et]
        for _ in range(n):
            pos = skip(pos, et)
        return pos

    for _ in range(nkv):
        kl = struct.unpack_from("<Q", b, p)[0]
        key = b[p + 8 : p + 8 + kl]
        t = struct.unpack_from("<I", b, p + 8 + kl)[0]
        p += 12 + kl
        if key == b"general.alignment":
            align = struct.unpack_from("<I", b, p)[0]
        p = skip(p, t)

    ple_info = None
    for _ in range(nt):
        nl = struct.unpack_from("<Q", b, p)[0]
        name = b[p + 8 : p + 8 + nl].decode("utf-8")
        p += 8 + nl
        nd = struct.unpack_from("<I", b, p)[0]
        p += 4
        dims = struct.unpack_from(f"<{nd}Q", b, p)
        p += 8 * nd
        ttype, off = struct.unpack_from("<IQ", b, p)
        p += 12
        if "per_layer_token_embd" in name or "ngram" in name or "ple" in name:
            print(f"Found tensor: {name} dims={dims} type={ttype} rel_off={off}")
            if dims[0] == 128 and len(dims) >= 2 and dims[1] > 1_000_000:
                ple_info = (name, dims, ttype, off)

    data_off = p + (-p) % align
    assert ple_info is not None, "Could not locate per_layer_token_embd tensor!"
    name, dims, ttype, rel_off = ple_info
    return name, dims, ttype, data_off + rel_off


def bf16_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    u32 = raw_u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def sample_rows(path: str, abs_off: int, n_rows_total: int, n_sample: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    idxs = np.sort(rng.choice(n_rows_total, size=n_sample, replace=False))
    out = np.empty((n_sample, ROW_DIM), dtype=np.uint16)
    row_bytes = ROW_DIM * 2
    with open(path, "rb") as f:
        for i, ridx in enumerate(idxs):
            f.seek(abs_off + int(ridx) * row_bytes)
            out[i] = np.frombuffer(f.read(row_bytes), dtype=np.uint16)
    return bf16_to_f32(out)


def rel_rmse_stats(orig: np.ndarray, recon: np.ndarray):
    # Unsloth metric: RMSE of dequantized row divided by RMS of BF16 row, median over rows
    err_rms = np.sqrt(np.mean((orig - recon) ** 2, axis=1))
    sig_rms = np.sqrt(np.mean(orig ** 2, axis=1)) + 1e-12
    rel = err_rms / sig_rms
    cos = np.sum(orig * recon, axis=1) / (
        np.linalg.norm(orig, axis=1) * np.linalg.norm(recon, axis=1) + 1e-12
    )
    return float(np.median(rel)), float(np.mean(rel)), float(np.percentile(rel, 95)), float(np.median(cos))


def kmeans_nd(X: np.ndarray, K: int, n_iter: int = 25, seed: int = 0):
    """Fast mini-batch/full Lloyd k-means for d-dim vectors (N, d)."""
    rng = np.random.default_rng(seed)
    N, d = X.shape
    # k-means++ style init on a subsample
    sub = X[rng.choice(N, size=min(N, 65536), replace=False)]
    C = np.empty((K, d), dtype=np.float32)
    C[0] = sub[rng.integers(len(sub))]
    dist2 = np.sum((sub - C[0]) ** 2, axis=1)
    for k in range(1, K):
        probs = dist2 / (dist2.sum() + 1e-12)
        C[k] = sub[rng.choice(len(sub), p=probs)]
        dist2 = np.minimum(dist2, np.sum((sub - C[k]) ** 2, axis=1))

    for it in range(n_iter):
        # Chunked assignment for low memory
        c_norm2 = np.sum(C ** 2, axis=1)  # (K,)
        sums = np.zeros_like(C)
        cnts = np.zeros(K, dtype=np.int64)
        bs = 65536
        for i in range(0, N, bs):
            xb = X[i : i + bs]
            # argmin ||x - c||^2 = argmin (-2 x.c + ||c||^2)
            scores = c_norm2[None, :] - 2.0 * (xb @ C.T)
            idx = np.argmin(scores, axis=1)
            for k in range(K):
                mask = idx == k
                if np.any(mask):
                    sums[k] += xb[mask].sum(axis=0)
                    cnts[k] += int(mask.sum())
        nonempty = cnts > 0
        C[nonempty] = sums[nonempty] / cnts[nonempty, None]
    return C


def eval_nd_vq(train: np.ndarray, test: np.ndarray, d: int, K: int, block_len: int, label: str):
    """
    Normalize each `block_len`-element sub-block by its RMS (FP16 scale),
    reshape into d-dim tuples, fit K centroids on train, reconstruct test.
    """
    n_blocks = ROW_DIM // block_len
    def norm_blocks(A):
        B = A.reshape(len(A), n_blocks, block_len)
        scales = np.sqrt(np.mean(B ** 2, axis=2, keepdims=True)).astype(np.float16).astype(np.float32)
        scales = np.maximum(scales, 1e-7)
        Bn = B / scales
        return Bn.reshape(-1, d), scales

    X_tr, _ = norm_blocks(train)
    C = kmeans_nd(X_tr, K=K, n_iter=20)
    # Quantize centroids to FP16
    C16 = C.astype(np.float16).astype(np.float32)

    X_te, s_te = norm_blocks(test)
    c_norm2 = np.sum(C16 ** 2, axis=1)
    idx = np.empty(len(X_te), dtype=np.int32)
    bs = 65536
    for i in range(0, len(X_te), bs):
        xb = X_te[i : i + bs]
        idx[i : i + bs] = np.argmin(c_norm2[None, :] - 2.0 * (xb @ C16.T), axis=1)
    recon = (C16[idx].reshape(len(test), n_blocks, block_len) * s_te).reshape(len(test), ROW_DIM)

    bits_per_tuple = math.log2(K)
    payload_bytes_row = (ROW_DIM // d) * bits_per_tuple / 8.0
    scale_bytes_row = n_blocks * 2.0  # FP16 per block
    total_bytes_row = payload_bytes_row + scale_bytes_row
    total_gb = TOTAL_ROWS * total_bytes_row / 1e9
    bpw = total_bytes_row * 8.0 / ROW_DIM
    med, mean, p95, cos = rel_rmse_stats(test, recon)
    print(f"  {label:42s} | {total_gb:5.2f} GB | {bpw:4.2f}b | med={med:.4f} | mean={mean:.4f} | p95={p95:.4f} | cos={cos:.5f}")


def eval_scalar_asym(test: np.ndarray, bits: int, block_len: int, label: str):
    n_blocks = ROW_DIM // block_len
    B = test.reshape(len(test), n_blocks, block_len)
    mn = B.min(axis=2, keepdims=True).astype(np.float16).astype(np.float32)
    mx = B.max(axis=2, keepdims=True).astype(np.float16).astype(np.float32)
    qmax = (1 << bits) - 1
    scale = ((mx - mn) / qmax).astype(np.float16).astype(np.float32)
    scale = np.maximum(scale, 1e-8)
    q = np.clip(np.round((B - mn) / scale), 0, qmax)
    recon = (q * scale + mn).reshape(len(test), ROW_DIM)
    bytes_row = ROW_DIM * bits / 8.0 + n_blocks * 4.0  # min+scale FP16
    total_gb = TOTAL_ROWS * bytes_row / 1e9
    bpw = bytes_row * 8.0 / ROW_DIM
    med, mean, p95, cos = rel_rmse_stats(test, recon)
    print(f"  {label:42s} | {total_gb:5.2f} GB | {bpw:4.2f}b | med={med:.4f} | mean={mean:.4f} | p95={p95:.4f} | cos={cos:.5f}")


import math

def main():
    t0 = time.time()
    name, dims, ttype, abs_off = find_ple_tensor(GGUF_PATH)
    print(f"Located {name} dims={dims} type={ttype} abs_off={abs_off:,} ({abs_off/1e9:.2f} GB)")
    n_rows = int(dims[1])
    print("Sampling 8,000 train rows + 3,000 held-out test rows from real BF16 table...")
    train = sample_rows(GGUF_PATH, abs_off, n_rows, 8000, seed=101)
    test = sample_rows(GGUF_PATH, abs_off, n_rows, 3000, seed=202)
    print(
        f"Sampled in {time.time()-t0:.1f}s | row RMS median={np.median(np.sqrt(np.mean(test**2, axis=1))):.5f}, "
        f"maxabs={np.max(np.abs(test)):.4f}, mean={np.mean(test):.5f}"
    )
    print("\nUnsloth Reference Table (published, 3,000 random rows):")
    print("  Q8_0   (21.76 GB, 8.50b)  -> med rel RMSE = 0.0053")
    print("  Q5_1   (15.36 GB, 6.00b)  -> med rel RMSE = 0.0377")
    print("  IQ4_NL (11.52 GB, 4.50b)  -> med rel RMSE = 0.0758\n")
    print(f"  {'Format':42s} | {'Size':>8s} | {'bpw':>5s} | {'medRMSE':>10s} | {'meanRMSE':>11s} | {'p95RMSE':>10s} | {'medCos':>11s}")
    print("  " + "-" * 114)

    eval_nd_vq(train, test, d=2, K=16,  block_len=128, label="VQ 2x16 + row FP16 scale")
    eval_nd_vq(train, test, d=2, K=16,  block_len=32,  label="VQ 2x16 + 4x32 FP16 scales")
    eval_nd_vq(train, test, d=4, K=256, block_len=128, label="VQ 4x256 (byte idx) + row FP16 scale")
    eval_nd_vq(train, test, d=4, K=256, block_len=32,  label="VQ 4x256 (byte idx) + 4x32 FP16 scales")
    eval_nd_vq(train, test, d=2, K=64,  block_len=128, label="VQ 2x64 (3b/w) + row FP16 scale")
    eval_nd_vq(train, test, d=2, K=256, block_len=128, label="VQ 2x256 (byte idx, 4b/w) + row scale")
    eval_scalar_asym(test, bits=2, block_len=32, label="Scalar Asym 2-bit (32-elem blk)")
    eval_scalar_asym(test, bits=3, block_len=32, label="Scalar Asym 3-bit (32-elem blk)")
    eval_scalar_asym(test, bits=4, block_len=32, label="Scalar Asym 4-bit (32-elem blk)")


if __name__ == "__main__":
    main()
