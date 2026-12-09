#!/usr/bin/env python3
"""Train and export real Qwen4-35B-A3B PLE/Engram VQ 2x64 and VQ 4x256 FP16 codebooks."""
import struct
import sys
import numpy as np

sys.path.insert(0, "/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4")
import bench_ple_vq2x16 as bp

OUT = "/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/results/ista_m6/ple_codebooks.bin"


def fit_cb(train: np.ndarray, d: int, K: int):
    rms = np.sqrt(np.mean(train ** 2, axis=1, keepdims=True)).astype(np.float16).astype(np.float32)
    rms = np.maximum(rms, 1e-7)
    X = (train / rms).reshape(-1, d)
    C = bp.kmeans_nd(X, K=K, n_iter=25, seed=7)
    return C.astype(np.float16).astype(np.float32)


def main():
    _, dims, _, abs_off = bp.find_ple_tensor(bp.GGUF_PATH)
    train = bp.sample_rows(bp.GGUF_PATH, abs_off, int(dims[1]), 6000, seed=101)
    c_2x64 = fit_cb(train, d=2, K=64)     # (64, 2) float32 (quantized to fp16 values)
    c_4x256 = fit_cb(train, d=4, K=256)   # (256, 4) float32 (quantized to fp16 values)
    with open(OUT, "wb") as f:
        f.write(struct.pack("<4I", 0x504C4543, 64, 256, 0))
        f.write(c_2x64.astype(np.float32).tobytes())
        f.write(c_4x256.astype(np.float32).tobytes())
    print(f"Exported real PLE codebooks to {OUT}: 2x64 {c_2x64.shape}, 4x256 {c_4x256.shape}")


if __name__ == "__main__":
    main()
