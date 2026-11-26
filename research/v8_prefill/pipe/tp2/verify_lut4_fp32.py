"""FP32 reference verification for L24..L63 scalar LUT4 mixers (lut4_mmT_lr, Claude 03:40 finding #4).

Dequantizes exact release_vq3pA_sa_p64 weights for L24 (GDN LUT4), L27 (Attn LUT4), L40 (GDN LUT4),
and L63 (Attn LUT4) in FP32 NumPy/PyTorch, computes exact tree-masked mixer output mix_delta, and
invokes tp2_engine_64l --verify-layer to prove lut4_mmT_lr matches FP32 to cos ~ 0.999999!
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

HID = 5120
TREE_PARENT = [-1, 0, 1, 2, 0, 4, 1, 6]
TREE_DEPTH = [0, 1, 2, 3, 1, 2, 2, 3]


def fwht1024(x: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Block-1024 FWHT matching tp2_mix_v2.metal fwht1024_T. x: [C, T] f32, signs: [C] f32."""
    C, T = x.shape
    v = (x * signs[:, None]).reshape(C // 1024, 1024, T).astype(np.float64)
    h = 1
    while h < 1024:
        v = v.reshape(C // 1024, 1024 // (2 * h), 2, h, T)
        a, b = v[:, :, 0], v[:, :, 1]
        v = np.stack([a + b, a - b], axis=2).reshape(C // 1024, 1024, T)
        h <<= 1
    return (v.reshape(C, T) / math.sqrt(1024.0)).astype(np.float32)


def rot_signs(seed, n: int) -> np.ndarray:
    if seed is None or int(seed) < 0:
        return np.ones(n, np.float32)
    return np.random.default_rng(int(seed)).choice([-1.0, 1.0], n).astype(np.float32)


def dequant_proj(W: dict, prefix: str) -> np.ndarray:
    """Dequantize LUT4 / VQ2x16 / INT8 + low-rank adapter to exact FP32 dense matrix [O, K]."""
    if f"{prefix}/lut" in W:
        idx = W[f"{prefix}/idx"].astype(np.int64)
        lut = W[f"{prefix}/lut"].astype(np.float32)
        sc = W[f"{prefix}/scale"].reshape(-1).astype(np.float32)
        if lut.shape[1] == 1:
            base = lut[idx, 0]
        else:
            # VQ2x16: idx [O/2, K], lut [16, 2] -> [O, K]
            vals = lut[idx]  # [O/2, K, 2]
            base = vals.transpose(0, 2, 1).reshape(idx.shape[0] * 2, idx.shape[1])
        w = base * sc[:, None]
    else:
        w8 = W[f"{prefix}/int8"].astype(np.float32)
        sc = W[f"{prefix}/scale"].reshape(-1).astype(np.float32)
        w = w8 * sc[:, None]
    if f"{prefix}/lr_a" in W:
        lra = W[f"{prefix}/lr_a"].astype(np.float32)
        lrb = W[f"{prefix}/lr_b"].astype(np.float32)
        w = w + lra @ lrb
    return w


_CK_CACHE = {}


def load_layer_weights(src_sa: Path, src_model: Path, L: int) -> dict:
    import os
    v02 = "/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v02"
    for p in (v02 + "/coreai", v02 + "/scripts"):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ["EXPORT_DIR"] = str(src_sa)
    os.environ["MODEL"] = str(src_model)
    import qwen38_ane_model as M
    import qwen38_coreai_build as B
    if "ck" not in _CK_CACHE:
        _CK_CACHE["ck"] = M.Checkpoint()
    return B.layer_arrays(_CK_CACHE["ck"], L)


def silu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(0.5 * x))


def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=0, keepdims=True) + eps)
    return (x / rms) * w[:, None]


def run_gdn_ref(W: dict, L: int, x: np.ndarray, CS_full: np.ndarray, S_full: np.ndarray) -> np.ndarray:
    T = x.shape[1]
    ln1 = 1.0 + W[f"{L}/input_layernorm.weight"].astype(np.float32)
    h = rmsnorm(x, ln1)
    m_in, m_out = W.get(f"{L}/mix.rotation", [-1, -1])
    hrot = fwht1024(h, rot_signs(m_in, HID))

    p = f"{L}/linear_attn."
    qkv = dequant_proj(W, p + "in_proj_qkv.weight") @ hrot   # [10240, T]
    z = dequant_proj(W, p + "in_proj_z.weight") @ hrot       # [6144, T]
    b = W[p + "in_proj_b.weight"].astype(np.float32) @ h     # [48, T]
    a = W[p + "in_proj_a.weight"].astype(np.float32) @ h     # [48, T]
    dt = W[p + "dt_bias"].astype(np.float32)
    nega = -np.exp(W[p + "A_log"].astype(np.float32))
    beta = 1.0 / (1.0 + np.exp(-b))
    a_dt = a + dt[:, None]
    sp = np.where(a_dt > 20.0, a_dt, np.log1p(np.exp(np.minimum(a_dt, 20.0))))
    dec = np.exp(sp * nega[:, None])

    # Tree conv1d
    cw = W[p + "conv1d.weight"][:, 0].T.astype(np.float32)  # [4, 10240]
    conv = np.zeros((10240, T), np.float32)
    for t in range(T):
        path = []
        cur = t
        while cur >= 0:
            path.append(cur)
            cur = TREE_PARENT[cur]
        path.reverse()
        rows = [CS_full[0], CS_full[1], CS_full[2]] + [qkv[:, r] for r in path]
        win = np.stack(rows[-4:], axis=0)  # [4, 10240]
        conv[:, t] = silu(np.sum(win * cw, axis=0))

    # Split Q/K/V heads and L2 norm
    qh = conv[0:2048].reshape(16, 128, T)
    kh = conv[2048:4096].reshape(16, 128, T)
    vh = conv[4096:10240].reshape(48, 128, T)
    qh = qh / np.sqrt(np.sum(qh * qh, axis=1, keepdims=True) + 1e-6) / math.sqrt(128.0)
    kh = kh / np.sqrt(np.sum(kh * kh, axis=1, keepdims=True) + 1e-6)

    # Exact sequential tree recurrence along each node's path
    o = np.zeros((48, 128, T), np.float32)
    for t in range(T):
        path = []
        cur = t
        while cur >= 0:
            path.append(cur)
            cur = TREE_PARENT[cur]
        path.reverse()
        S_cur = S_full.copy()  # [48, 128_v, 128_k]
        for r in path:
            for h_ in range(48):
                k_ = kh[h_ // 3, :, r]
                v_ = vh[h_, :, r]
                S_cur[h_] = dec[h_, r] * S_cur[h_]
                pred = S_cur[h_] @ k_
                u_ = beta[h_, r] * (v_ - pred)
                S_cur[h_] = S_cur[h_] + np.outer(u_, k_)
        for h_ in range(48):
            o[h_, :, t] = S_cur[h_] @ qh[h_ // 3, :, t]

    nw = W[p + "norm.weight"].astype(np.float32)
    on = np.zeros((6144, T), np.float32)
    for h_ in range(48):
        oh = o[h_]  # [128, T]
        rn = 1.0 / np.sqrt(np.mean(oh * oh, axis=0, keepdims=True) + 1e-6)
        zh = z[h_ * 128 : (h_ + 1) * 128]
        on[h_ * 128 : (h_ + 1) * 128] = oh * rn * nw[:, None] * silu(zh)

    orot = fwht1024(on, rot_signs(m_out, 6144))
    return (dequant_proj(W, p + "out_proj.weight") @ orot).astype(np.float32)


def run_attn_ref(W: dict, L: int, x: np.ndarray, K8: np.ndarray, KS: np.ndarray, V8: np.ndarray, VS: np.ndarray) -> np.ndarray:
    T = x.shape[1]
    p0 = 256
    ln1 = 1.0 + W[f"{L}/input_layernorm.weight"].astype(np.float32)
    h = rmsnorm(x, ln1)
    m_in, m_out = W.get(f"{L}/mix.rotation", [-1, -1])
    hrot = fwht1024(h, rot_signs(m_in, HID))

    p = f"{L}/self_attn."
    qg = dequant_proj(W, p + "q_proj.weight") @ hrot   # [12288, T]
    kp = dequant_proj(W, p + "k_proj.weight") @ hrot   # [1024, T]
    vp = dequant_proj(W, p + "v_proj.weight") @ hrot   # [1024, T]
    qn = 1.0 + W[p + "q_norm.weight"].astype(np.float32)
    kn = 1.0 + W[p + "k_norm.weight"].astype(np.float32)

    Q = np.zeros((24, 256, T), np.float32)
    G = np.zeros((24, 256, T), np.float32)
    K_new = np.zeros((4, 256, T), np.float32)
    V_new = np.zeros((4, T, 256), np.float32)

    for h_ in range(24):
        qv = qg[h_ * 512 : h_ * 512 + 256]
        G[h_] = qg[h_ * 512 + 256 : (h_ + 1) * 512]
        Q[h_] = rmsnorm(qv, qn)
    for kh_ in range(4):
        K_new[kh_] = rmsnorm(kp[kh_ * 256 : (kh_ + 1) * 256], kn)
        V_new[kh_] = vp[kh_ * 256 : (kh_ + 1) * 256].T

    # RoPE on first 64 dims
    for t in range(T):
        pos = p0 + TREE_DEPTH[t]
        ang = pos / (10000000.0 ** (np.arange(0, 64, 2, dtype=np.float64) / 64.0))
        c, s = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        for arr in (Q, K_new):
            x0, x1 = arr[:, 0:32, t].copy(), arr[:, 32:64, t].copy()
            arr[:, 0:32, t] = x0 * c - x1 * s
            arr[:, 32:64, t] = x1 * c + x0 * s

    # Dequantize prefilled INT8 KV + append new K/V
    K_all = np.concatenate([K8.astype(np.float32) * KS[:, None, :].astype(np.float32), K_new], axis=2)  # [4, 256, p0+T]
    V_all = np.concatenate([V8.astype(np.float32) * VS[:, :, None].astype(np.float32), V_new], axis=1)  # [4, p0+T, 256]

    anc = np.zeros((T, T), bool)
    for t in range(T):
        cur = t
        while cur >= 0:
            anc[t, cur] = True
            cur = TREE_PARENT[cur]

    on = np.zeros((6144, T), np.float32)
    for h_ in range(24):
        kh_ = h_ // 6
        scores = (Q[h_].T @ K_all[kh_]) / math.sqrt(256.0)  # [T, p0+T]
        for t in range(T):
            for j in range(T):
                if not anc[t, j]:
                    scores[t, p0 + j] = -1e9
        scores -= scores.max(axis=1, keepdims=True)
        probs = np.exp(scores)
        probs /= probs.sum(axis=1, keepdims=True)
        att_o = (probs @ V_all[kh_]).T  # [256, T]
        gate = 1.0 / (1.0 + np.exp(-G[h_]))
        on[h_ * 256 : (h_ + 1) * 256] = att_o * gate

    orot = fwht1024(on, rot_signs(m_out, 6144))
    return (dequant_proj(W, p + "o_proj.weight") @ orot).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-sa", default=str(Path("~/tp2/src_sa").expanduser()))
    ap.add_argument("--src-model", default=str(Path("~/tp2/src_model").expanduser()))
    ap.add_argument("--model64", default=str(Path("~/tp2/model64_sa_4k").expanduser()))
    ap.add_argument("--engine", default=str(Path("~/tp2/engine64/tp2_engine_64l").expanduser()))
    ap.add_argument("--metal", default=str(Path("~/tp2/engine64/tp2_mix_v2.metal").expanduser()))
    ap.add_argument("--out-ref", default=str(Path("~/tp2/worker_test/lut4_ref").expanduser()))
    ap.add_argument("--layers", default="24,27,40,63")
    args = ap.parse_args()

    out = Path(args.out_ref)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1234)
    x_f16 = (rng.standard_normal((HID, 8)) * 0.35).astype(np.float16)
    x_f16.tofile(out / "x0_tree.f16")
    x = x_f16.astype(np.float32)

    all_ok = True
    for L in [int(s) for s in args.layers.split(",")]:
        W = load_layer_weights(Path(args.src_sa), Path(args.src_model), L)
        if L % 4 != 3:
            CS = (rng.standard_normal((3, 10240)) * 0.1).astype(np.float32)
            S = (rng.standard_normal((48, 128, 128)) * 0.02).astype(np.float32)
            for r in (0, 1):
                cs_r = np.concatenate([
                    CS[:, r * 1024 : (r + 1) * 1024],
                    CS[:, 2048 + r * 1024 : 2048 + (r + 1) * 1024],
                    CS[:, 4096 + r * 3072 : 4096 + (r + 1) * 3072],
                ], axis=1)
                np.ascontiguousarray(cs_r, np.float32).tofile(out / f"init_CS_L{L}_tp{r}.f32")
                np.ascontiguousarray(S[r * 24 : (r + 1) * 24], np.float32).tofile(out / f"init_S_L{L}_tp{r}.f32")
            ref = run_gdn_ref(W, L, x, CS, S)
        else:
            K8 = rng.integers(-120, 121, size=(4, 256, 256), dtype=np.int8)
            KS = (rng.uniform(0.005, 0.02, size=(4, 256))).astype(np.float16)
            V8 = rng.integers(-120, 121, size=(4, 256, 256), dtype=np.int8)
            VS = (rng.uniform(0.005, 0.02, size=(4, 256))).astype(np.float16)
            for r in (0, 1):
                np.ascontiguousarray(K8[r * 2 : (r + 1) * 2], np.int8).tofile(out / f"init_K8_L{L}_tp{r}.i8")
                np.ascontiguousarray(KS[r * 2 : (r + 1) * 2], np.float16).tofile(out / f"init_KS_L{L}_tp{r}.f16")
                np.ascontiguousarray(V8[r * 2 : (r + 1) * 2], np.int8).tofile(out / f"init_V8_L{L}_tp{r}.i8")
                np.ascontiguousarray(VS[r * 2 : (r + 1) * 2], np.float16).tofile(out / f"init_VS_L{L}_tp{r}.f16")
            ref = run_attn_ref(W, L, x, K8, KS, V8, VS)
        np.ascontiguousarray(ref, np.float32).tofile(out / f"mix_delta_L{L}.f32")
        rc = subprocess.run([args.engine, "--verify-layer", args.metal, args.model64, str(out), str(L)]).returncode
        if rc != 0:
            all_ok = False
    if not all_ok:
        sys.exit(1)
    print("ALL_LUT4_FP32_LAYER_CHECKS_PASSED")


if __name__ == "__main__":
    main()
