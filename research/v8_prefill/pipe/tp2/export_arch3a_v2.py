"""Export Arch 3A v2 artifacts closing Claude's Blocking #1-#4 + Real GPU VQ3 2x64 FFN Co-Exec:
  1. Real-prompt embeddings (from embed_tokens_fp16.npy) -> 256-token FP32 prefill through L0..L3
     giving REAL residual-stream outlier channels, REAL non-zero GDN state (S, CS), and REAL KV cache.
  2. Branched tree8 verify (parent = [-1, 0, 1, 2, 0, 4, 1, 6], depth = [0, 1, 2, 3, 1, 2, 2, 3])
     on top of the p0=256 state through all 4 layers (L0..L3), plus post-commit GDN state for accepted path [0, 1, 6, 7].
  3. Full p0=8192 multi-chunk (nc=8) branched tree8 INT8 KV attention parity on L3 using real prompt embeddings.
  4. Real GPU-native VQ3 2x64+pcs 6-bit packed FFN slices:
       - Rank 0 GPU slice: [6144:8192] (2048 ch) paired with Core AI ANE_6K [0:6144]
       - Rank 1 GPU slice: [14336:17408] (3072 ch) paired with Core AI ANE_6K [8192:14336]
  5. Optional super-adapter export (EXPORT_DIR=.../release_vq3pA_sa_p64) supporting rank-192 Attn + rank-96 FFN.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

V02 = "/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v02"
PIPE = str(Path(__file__).resolve().parents[1])
V8DIR = str(Path(__file__).resolve().parents[2] / "v8")
sys.path[:0] = [V02 + "/coreai", V02 + "/scripts", str(Path(__file__).resolve().parent), PIPE, V8DIR]

os.environ.setdefault("EXPORT_DIR", os.path.expanduser("~/Models/vq27b/export/release_vq3pA_mixh_s600_k1_mat"))
os.environ.setdefault("MODEL", "/Volumes/SSD4TB/Qwen3.8-27B")
os.environ.setdefault("MLP_SILU", "tanh")

import qwen38_coreai_build as B  # noqa: E402
import qwen38_ane_model as M  # noqa: E402
import ref_layers as REF  # noqa: E402

HID = 5120
INTER = 17408
EMBED_NPY = os.path.expanduser(os.environ.get("EMBED_NPY", "/Users/anemll/Models/anemll-forge-qwen3.8-27B-192K/model/embed_tokens_fp16.npy"))

# Non-trivial branched tree8 (root 0, 3 branches, max depth 3)
TREE_PARENT = [-1, 0, 1, 2, 0, 4, 1, 6]
TREE_DEPTH = [0, 1, 2, 3, 1, 2, 2, 3]
COMMIT_PATH = [0, 1, 6, 7]  # non-prefix accepted branch!


def sub_qconv(W: dict, key: str, rows=None, cols=None) -> nn.Module:
    lut, idx = W[f"{key}/lut"], W[f"{key}/idx"]
    cd = lut.shape[1]
    d = {f"{key}/lut": lut}
    if rows is not None:
        d[f"{key}/idx"] = np.ascontiguousarray(idx[rows[0] // cd : rows[1] // cd])
        if f"{key}/scale" in W:
            d[f"{key}/scale"] = np.ascontiguousarray(W[f"{key}/scale"].reshape(-1)[rows[0] : rows[1]])
    else:
        d[f"{key}/idx"] = np.ascontiguousarray(idx[:, cols[0] : cols[1]])
        if f"{key}/scale" in W:
            d[f"{key}/scale"] = W[f"{key}/scale"]
    return B.QConv(d, key)


def _conv_f16(w: np.ndarray) -> nn.Conv2d:
    w = np.ascontiguousarray(np.asarray(w, np.float16))
    c = nn.Conv2d(w.shape[1], w.shape[0], 1, bias=False)
    c.weight = nn.Parameter(torch.from_numpy(w).view(w.shape[0], w.shape[1], 1, 1), requires_grad=False)
    return c


class HalfFFN(nn.Module):
    """Core AI bonded half-FFN (supports both base and super-adapter rank-96 side paths)."""

    def __init__(self, W: dict, layer_idx: int, b0: int, b1: int, T_val: int):
        super().__init__()
        self.i = layer_idx
        self.T = T_val
        self.register_buffer(
            "ln2",
            torch.from_numpy((1.0 + W[f"{layer_idx}/post_attention_layernorm.weight"]).astype(np.float16)).view(1, HID, 1, 1),
        )
        r_in, r_mid = B.mlp_rotation(W, layer_idx)
        self.rin = B.Hadamard(HID, r_in) if r_in is not None else nn.Identity()
        if r_mid is not None:
            full_mid = B.Hadamard(INTER, r_mid)
            w_sub = full_mid.conv.weight[b0:b1].clone()
            conv = nn.Conv2d(b1 - b0, b1 - b0, 1, groups=(b1 - b0) // 1024, bias=False)
            conv.weight = nn.Parameter(w_sub, requires_grad=False)
            self.rmid = conv
        else:
            self.rmid = nn.Identity()
        k = lambda m: f"{layer_idx}/mlp.{m}_proj.weight"
        self.g = sub_qconv(W, k("gate"), rows=(b0, b1))
        self.u = sub_qconv(W, k("up"), rows=(b0, b1))
        self.d = sub_qconv(W, k("down"), cols=(b0, b1))
        self.lr = all(f"{k(m)}/lr_a" in W for m in ("gate", "up", "down"))
        if self.lr:
            self.lgb = _conv_f16(W[f"{k('gate')}/lr_b"])
            self.lub = _conv_f16(W[f"{k('up')}/lr_b"])
            self.lga = _conv_f16(W[f"{k('gate')}/lr_a"][b0:b1])
            self.lua = _conv_f16(W[f"{k('up')}/lr_a"][b0:b1])
            self.ldb = _conv_f16(W[f"{k('down')}/lr_b"][:, b0:b1])
            self.lda = _conv_f16(W[f"{k('down')}/lr_a"])

    def example(self):
        return (torch.randn(1, HID, 1, self.T, dtype=torch.float16) * 0.3,)

    def forward(self, x):
        h = B.rms_hidden(x, self.ln2)
        h = self.rin(h)
        if not self.lr:
            a = self.rmid(B.silu(self.g(h), B.MLP_SILU) * self.u(h))
            return self.d(a)
        g_out = self.g(h) + self.lga(self.lgb(h))
        u_out = self.u(h) + self.lua(self.lub(h))
        a = self.rmid(B.silu(g_out, B.MLP_SILU) * u_out)
        return self.d(a) + self.lda(self.ldb(a))


class WrapT(nn.Module):
    def __init__(self, mod: HalfFFN, T_val: int):
        super().__init__()
        self.mod = mod
        self.T = T_val

    def example(self):
        return (torch.randn(1, HID, 1, self.T, dtype=torch.float16) * 0.3,)

    def forward(self, x):
        return self.mod(x)


def pack_vq2x16(idx, lut, scale, lr_a, lr_b, out_dir: Path, prefix: str) -> dict:
    rp, K = idx.shape
    idx_u8 = np.ascontiguousarray(idx, np.uint8)
    packed = (idx_u8[:, 0::2] & 0x0F) | ((idx_u8[:, 1::2] & 0x0F) << 4)
    np.ascontiguousarray(packed, np.uint8).tofile(out_dir / f"{prefix}.idx4")
    np.ascontiguousarray(lut, np.float16).tofile(out_dir / f"{prefix}.lut")
    np.ascontiguousarray(scale.reshape(-1), np.float16).tofile(out_dir / f"{prefix}.scale")
    np.ascontiguousarray(lr_a, np.float16).tofile(out_dir / f"{prefix}.lra")
    np.ascontiguousarray(lr_b, np.float16).tofile(out_dir / f"{prefix}.lrb")
    return {"cout": int(rp * 2), "cin": int(K), "rank": int(lr_a.shape[1])}


def pack_vq2x64_tiled(idx: np.ndarray, lut: np.ndarray, scale: np.ndarray, lr_a, lr_b, out_dir: Path, prefix: str) -> dict:
    """Tile [O/2, K] uint8 (0..63) directly into Metal 4.1 Pack16x6 layout:
    [O/64, K/64, 128 threads, 3 uint32] (12 bytes/thread = exact 3 bits/weight!)."""
    rp, K = idx.shape
    O = rp * 2
    assert O % 64 == 0 and K % 64 == 0, (O, K)
    assert lut.shape == (64, 2), lut.shape
    nTG = O // 64
    nK = K // 64
    # Reshape to [nTG, 32 (lr), nK, 4 (lq), 16 (k)] -> transpose to [nTG, nK, 4 (lq), 32 (lr), 16]
    c = np.ascontiguousarray(idx, np.uint32).reshape(nTG, 32, nK, 4, 16).transpose(0, 2, 3, 1, 4).reshape(nTG * nK * 128, 16)
    a = (
        c[:, 0]
        | (c[:, 1] << 6)
        | (c[:, 2] << 12)
        | (c[:, 3] << 18)
        | (c[:, 4] << 24)
        | ((c[:, 5] & 3) << 30)
    )
    b = (
        (c[:, 5] >> 2)
        | (c[:, 6] << 4)
        | (c[:, 7] << 10)
        | (c[:, 8] << 16)
        | (c[:, 9] << 22)
        | ((c[:, 10] & 15) << 28)
    )
    cw = (
        (c[:, 10] >> 4)
        | (c[:, 11] << 2)
        | (c[:, 12] << 8)
        | (c[:, 13] << 14)
        | (c[:, 14] << 20)
        | (c[:, 15] << 26)
    )
    out = np.stack([a, b, cw], axis=-1).astype(np.uint32)
    np.ascontiguousarray(out).tofile(out_dir / f"{prefix}.idx6t")
    np.ascontiguousarray(lut, np.float16).tofile(out_dir / f"{prefix}.lut")
    np.ascontiguousarray(scale.reshape(-1), np.float16).tofile(out_dir / f"{prefix}.scale")
    rank = 0
    if lr_a is not None and lr_b is not None:
        rank = int(lr_a.shape[1])
        np.ascontiguousarray(lr_a, np.float16).tofile(out_dir / f"{prefix}.lra")
        np.ascontiguousarray(lr_b, np.float16).tofile(out_dir / f"{prefix}.lrb")
    return {"cout": int(O), "cin": int(K), "rank": rank}


def save_i8(w8, sc, lr_a, lr_b, out_dir: Path, prefix: str) -> dict:
    np.ascontiguousarray(w8, np.int8).tofile(out_dir / f"{prefix}.i8")
    np.ascontiguousarray(sc.reshape(-1), np.float16).tofile(out_dir / f"{prefix}.scale")
    np.ascontiguousarray(lr_a, np.float16).tofile(out_dir / f"{prefix}.lra")
    np.ascontiguousarray(lr_b, np.float16).tofile(out_dir / f"{prefix}.lrb")
    return {"cout": int(w8.shape[0]), "cin": int(w8.shape[1]), "rank": int(lr_a.shape[1])}


def rot_signs(seed: int, n: int) -> np.ndarray:
    if seed is None or int(seed) < 0:
        return np.ones(n, np.float32)
    return np.random.default_rng(int(seed)).choice([-1.0, 1.0], n).astype(np.float32)


def gdn_step_ref(W, i, h, s_in, s_out, CS_in, S_in, parent=None, commit_path=None):
    """FP32 reference GDN supporting non-zero (CS_in, S_in) AND arbitrary tree parent[]!"""
    p = f"{i}/linear_attn."
    N = h.shape[0]
    hq = REF.rot(h, s_in)
    qkv, z = REF.proj(W, p + "in_proj_qkv.weight", hq), REF.proj(W, p + "in_proj_z.weight", hq)
    b, a = h @ REF.t(W[p + "in_proj_b.weight"]).T, h @ REF.t(W[p + "in_proj_a.weight"]).T
    cw = REF.t(W[p + "conv1d.weight"][:, 0].T)  # (4, 10240)
    rows = torch.cat([CS_in, qkv], dim=0)  # (3 + N, 10240)
    if parent is None:
        conv = REF.silu(sum(rows[j : j + N] * cw[j] for j in range(4)))
        CS_out = rows[N : N + 3].clone()
    else:
        conv_list = []
        for t_idx in range(N):
            path = []
            cur = t_idx
            while cur >= 0:
                path.append(cur)
                cur = parent[cur]
            path = path[::-1]
            seq = [0, 1, 2] + [3 + r for r in path]
            taps = seq[-4:]
            conv_list.append(REF.silu(sum(rows[taps[j]] * cw[j] for j in range(4))))
        conv = torch.stack(conv_list, dim=0)
        if commit_path is not None:
            c_rows = torch.cat([CS_in, qkv[commit_path]], dim=0)
            CS_out = c_rows[len(commit_path) : len(commit_path) + 3].clone()
        else:
            CS_out = CS_in.clone()

    kd = REF.NK * REF.DK
    q, k, v = conv[:, :kd], conv[:, kd : 2 * kd], conv[:, 2 * kd :]
    l2 = lambda u, s: u * torch.rsqrt((u * u).sum(-1, keepdim=True) + 1e-6) * s
    q = l2(q.reshape(N, REF.NK, REF.DK), REF.DK**-0.5).repeat_interleave(REF.NV // REF.NK, 1)
    k = l2(k.reshape(N, REF.NK, REF.DK), 1.0).repeat_interleave(REF.NV // REF.NK, 1)
    v = v.reshape(N, REF.NV, REF.DV)
    beta = torch.sigmoid(b)
    g = torch.nn.functional.softplus(a + REF.t(W[p + "dt_bias"])) * -torch.exp(REF.t(W[p + "A_log"]))
    dec = torch.exp(g)

    o = torch.empty(N, REF.NV, REF.DV)
    if parent is None:
        S = S_in.clone()
        for n in range(N):
            S = S * dec[n].reshape(REF.NV, 1, 1)
            u = beta[n].reshape(REF.NV, 1) * (v[n] - torch.einsum("hk,hkv->hv", k[n], S))
            S = S + k[n].unsqueeze(2) * u.unsqueeze(1)
            o[n] = torch.einsum("hk,hkv->hv", q[n], S)
        S_out = S
    else:
        S_nodes = [None] * N
        for n in range(N):
            S_prev = S_in if parent[n] < 0 else S_nodes[parent[n]]
            S = S_prev * dec[n].reshape(REF.NV, 1, 1)
            u = beta[n].reshape(REF.NV, 1) * (v[n] - torch.einsum("hk,hkv->hv", k[n], S))
            S = S + k[n].unsqueeze(2) * u.unsqueeze(1)
            S_nodes[n] = S
            o[n] = torch.einsum("hk,hkv->hv", q[n], S)
        S_out = S_nodes[commit_path[-1]].clone() if commit_path is not None else S_in.clone()

    o = REF.rms(o, REF.t(W[p + "norm.weight"])) * REF.silu(z.reshape(N, REF.NV, REF.DV))
    y = REF.proj(W, p + "out_proj.weight", REF.rot(o.reshape(N, REF.NV * REF.DV), s_out))
    return y, CS_out, S_out


def attn_step_ref(W, i, h, s_in, s_out, K_hist, V_hist, p0, depths=None, parent=None):
    """FP32 reference Attention supporting carried (K_hist, V_hist) at arbitrary p0 AND tree masks!"""
    p = f"{i}/self_attn."
    N = h.shape[0]
    hq = REF.rot(h, s_in)
    qg = REF.proj(W, p + "q_proj.weight", hq).reshape(N, REF.NH, 2 * REF.HD)
    q, gate = REF.rms(qg[..., : REF.HD], 1 + REF.t(W[p + "q_norm.weight"])), qg[..., REF.HD :].reshape(N, REF.NH * REF.HD)
    k = REF.rms(REF.proj(W, p + "k_proj.weight", hq).reshape(N, REF.NKV, REF.HD), 1 + REF.t(W[p + "k_norm.weight"]))
    v = REF.proj(W, p + "v_proj.weight", hq).reshape(N, REF.NKV, REF.HD)

    pos = np.arange(p0, p0 + N) if depths is None else (p0 + np.asarray(depths, np.int64))
    inv = 1.0 / REF.THETA ** (np.arange(0, REF.ROT, 2) / REF.ROT)
    ang = np.concatenate([np.outer(pos, inv)] * 2, 1)
    c, s = REF.t(np.cos(ang)).reshape(N, 1, REF.ROT), REF.t(np.sin(ang)).reshape(N, 1, REF.ROT)

    def rope(x):
        r = x[..., : REF.ROT]
        return torch.cat([r * c + torch.cat([-r[..., REF.ROT // 2 :], r[..., : REF.ROT // 2]], -1) * s, x[..., REF.ROT :]], -1)

    q, k = rope(q), rope(k)
    K_all = k if K_hist is None else torch.cat([K_hist, k], dim=0)
    V_all = v if V_hist is None else torch.cat([V_hist, v], dim=0)
    M_tot = K_all.shape[0]

    kk = K_all.repeat_interleave(REF.NH // REF.NKV, 1)
    vv = V_all.repeat_interleave(REF.NH // REF.NKV, 1)
    sc = torch.einsum("nhd,mhd->hnm", q, kk) * REF.HD**-0.5

    mask = torch.full((N, M_tot), -1e30)
    mask[:, :p0] = 0.0
    if parent is None:
        for r in range(N):
            mask[r, p0 : p0 + r + 1] = 0.0
    else:
        for r in range(N):
            cur = r
            while cur >= 0:
                mask[r, p0 + cur] = 0.0
                cur = parent[cur]
    sc = sc + mask.unsqueeze(0)
    o = torch.einsum("hnm,mhd->nhd", torch.softmax(sc, -1), vv).reshape(N, REF.NH * REF.HD) * torch.sigmoid(gate)
    y = REF.proj(W, p + "o_proj.weight", REF.rot(o, s_out))
    return y, K_all, V_all


def quantize_kv_i8(K_all: np.ndarray, V_all: np.ndarray):
    """Exact qwen38 INT8 KV quantization matching dec_prep / attn_prepT_i8:
    K_all, V_all: [L, NKV, 256] float32 -> K8 [NKV, 256, L] int8, KS [NKV, L] f16, V8 [NKV, L, 256] int8, VS [NKV, L] f16."""
    L, nkv, hd = K_all.shape
    k_am = np.max(np.abs(K_all), axis=2)  # [L, nkv]
    ks = np.maximum(k_am / 127.0, 1e-6).astype(np.float16)
    k8 = np.clip(np.rint(K_all / ks[:, :, None].astype(np.float32)), -127, 127).astype(np.int8)
    # K8 layout: [nkv, 256, L]
    k8_t = np.ascontiguousarray(k8.transpose(1, 2, 0))
    ks_t = np.ascontiguousarray(ks.T)

    v_am = np.max(np.abs(V_all), axis=2)
    vs = np.maximum(v_am / 127.0, 1e-6).astype(np.float16)
    v8 = np.clip(np.rint(V_all / vs[:, :, None].astype(np.float32)), -127, 127).astype(np.int8)
    # V8 layout: [nkv, L, 256]
    v8_t = np.ascontiguousarray(v8.transpose(1, 0, 2))
    vs_t = np.ascontiguousarray(vs.T)
    return k8_t, ks_t, v8_t, vs_t


def export_gpu_mixer_and_ffn(W: dict, i: int, kind: str, out_dir: Path, rank: int, ffn_gpu_bounds: tuple[int, int]) -> dict:
    d = out_dir / f"gpu_tp{rank}" / f"L{i}"
    d.mkdir(parents=True, exist_ok=True)
    m_in, m_out = W.get(f"{i}/mix.rotation", [-1, -1])
    r_in, r_mid = W.get(f"{i}/mlp.rotation", [-1, -1])
    np.ascontiguousarray(1.0 + W[f"{i}/input_layernorm.weight"], np.float32).tofile(d / "ln1.f32")
    np.ascontiguousarray(1.0 + W[f"{i}/post_attention_layernorm.weight"], np.float32).tofile(d / "ln2.f32")
    rot_signs(m_in, HID).tofile(d / "rot_mix_in.f32")
    rot_signs(r_in, HID).tofile(d / "rot_mlp_in.f32")
    b0, b1 = ffn_gpu_bounds
    rot_signs(r_mid, INTER)[b0:b1].copy().tofile(d / "rot_mlp_mid_gpu.f32")

    meta = {"layer": i, "kind": kind, "rank": rank, "ffn_gpu_bounds": [b0, b1]}
    if kind == "gdn":
        p = f"{i}/linear_attn."
        q_idx = np.concatenate([
            W[p + "in_proj_qkv.weight/idx"][rank * 512 : (rank + 1) * 512],
            W[p + "in_proj_qkv.weight/idx"][1024 + rank * 512 : 1024 + (rank + 1) * 512],
            W[p + "in_proj_qkv.weight/idx"][2048 + rank * 1536 : 2048 + (rank + 1) * 1536],
        ], axis=0)
        q_sc = np.concatenate([
            W[p + "in_proj_qkv.weight/scale"].reshape(-1)[rank * 1024 : (rank + 1) * 1024],
            W[p + "in_proj_qkv.weight/scale"].reshape(-1)[2048 + rank * 1024 : 2048 + (rank + 1) * 1024],
            W[p + "in_proj_qkv.weight/scale"].reshape(-1)[4096 + rank * 3072 : 4096 + (rank + 1) * 3072],
        ], axis=0)
        q_lra = np.concatenate([
            W[p + "in_proj_qkv.weight/lr_a"][rank * 1024 : (rank + 1) * 1024],
            W[p + "in_proj_qkv.weight/lr_a"][2048 + rank * 1024 : 2048 + (rank + 1) * 1024],
            W[p + "in_proj_qkv.weight/lr_a"][4096 + rank * 3072 : 4096 + (rank + 1) * 3072],
        ], axis=0)
        meta["qkv"] = pack_vq2x16(q_idx, W[p + "in_proj_qkv.weight/lut"], q_sc, q_lra, W[p + "in_proj_qkv.weight/lr_b"], d, "qkv")
        z_r0, z_r1 = rank * 3072, (rank + 1) * 3072
        meta["z"] = pack_vq2x16(
            W[p + "in_proj_z.weight/idx"][z_r0 // 2 : z_r1 // 2],
            W[p + "in_proj_z.weight/lut"],
            W[p + "in_proj_z.weight/scale"].reshape(-1)[z_r0:z_r1],
            W[p + "in_proj_z.weight/lr_a"][z_r0:z_r1],
            W[p + "in_proj_z.weight/lr_b"],
            d, "z",
        )
        o_c0, o_c1 = rank * 3072, (rank + 1) * 3072
        meta["out"] = pack_vq2x16(
            W[p + "out_proj.weight/idx"][:, o_c0:o_c1],
            W[p + "out_proj.weight/lut"],
            W[p + "out_proj.weight/scale"],
            W[p + "out_proj.weight/lr_a"],
            W[p + "out_proj.weight/lr_b"][:, o_c0:o_c1],
            d, "out",
        )
        rot_signs(m_out, 6144)[o_c0:o_c1].copy().tofile(d / "rot_mix_out.f32")
        ab = np.zeros((64, HID), np.float16)
        ab[0:24] = W[p + "in_proj_b.weight"][rank * 24 : (rank + 1) * 24].astype(np.float16)
        ab[32:56] = W[p + "in_proj_a.weight"][rank * 24 : (rank + 1) * 24].astype(np.float16)
        ab.tofile(d / "ab.f16")
        cw_full = W[p + "conv1d.weight"][:, 0].T
        cw_sub = np.concatenate([
            cw_full[:, rank * 1024 : (rank + 1) * 1024],
            cw_full[:, 2048 + rank * 1024 : 2048 + (rank + 1) * 1024],
            cw_full[:, 4096 + rank * 3072 : 4096 + (rank + 1) * 3072],
        ], axis=1)
        np.ascontiguousarray(cw_sub, np.float32).tofile(d / "convw.f32")
        np.ascontiguousarray(W[p + "dt_bias"][rank * 24 : (rank + 1) * 24], np.float32).tofile(d / "dt.f32")
        np.ascontiguousarray(-np.exp(W[p + "A_log"][rank * 24 : (rank + 1) * 24].astype(np.float32)), np.float32).tofile(d / "nega.f32")
        np.ascontiguousarray(W[p + "norm.weight"], np.float32).tofile(d / "normw.f32")
    else:
        p = f"{i}/self_attn."
        q_r0, q_r1 = rank * 6144, (rank + 1) * 6144
        meta["q"] = pack_vq2x16(
            W[p + "q_proj.weight/idx"][q_r0 // 2 : q_r1 // 2],
            W[p + "q_proj.weight/lut"],
            W[p + "q_proj.weight/scale"].reshape(-1)[q_r0:q_r1],
            W[p + "q_proj.weight/lr_a"][q_r0:q_r1],
            W[p + "q_proj.weight/lr_b"],
            d, "q",
        )
        kv_r0, kv_r1 = rank * 512, (rank + 1) * 512
        meta["k"] = save_i8(
            W[p + "k_proj.weight/int8"][kv_r0:kv_r1],
            W[p + "k_proj.weight/scale"].reshape(-1)[kv_r0:kv_r1],
            W[p + "k_proj.weight/lr_a"][kv_r0:kv_r1],
            W[p + "k_proj.weight/lr_b"],
            d, "k",
        )
        meta["v"] = save_i8(
            W[p + "v_proj.weight/int8"][kv_r0:kv_r1],
            W[p + "v_proj.weight/scale"].reshape(-1)[kv_r0:kv_r1],
            W[p + "v_proj.weight/lr_a"][kv_r0:kv_r1],
            W[p + "v_proj.weight/lr_b"],
            d, "v",
        )
        o_c0, o_c1 = rank * 3072, (rank + 1) * 3072
        meta["o"] = pack_vq2x16(
            W[p + "o_proj.weight/idx"][:, o_c0:o_c1],
            W[p + "o_proj.weight/lut"],
            W[p + "o_proj.weight/scale"],
            W[p + "o_proj.weight/lr_a"],
            W[p + "o_proj.weight/lr_b"][:, o_c0:o_c1],
            d, "o",
        )
        rot_signs(m_out, 6144)[o_c0:o_c1].copy().tofile(d / "rot_mix_out.f32")
        np.ascontiguousarray(1.0 + W[p + "q_norm.weight"], np.float32).tofile(d / "qn.f32")
        np.ascontiguousarray(1.0 + W[p + "k_norm.weight"], np.float32).tofile(d / "kn.f32")

    # Export real GPU VQ3 2x64+pcs FFN slice [b0:b1] (2048 ch for Rank 0, 3072 ch for Rank 1)
    km = lambda m: f"{i}/mlp.{m}_proj.weight"
    has_lr = f"{km('gate')}/lr_a" in W
    meta["ffn_gate"] = pack_vq2x64_tiled(
        W[km("gate") + "/idx"][b0 // 2 : b1 // 2],
        W[km("gate") + "/lut"],
        W[km("gate") + "/scale"].reshape(-1)[b0:b1],
        W[km("gate") + "/lr_a"][b0:b1] if has_lr else None,
        W[km("gate") + "/lr_b"] if has_lr else None,
        d, "ffn_gate",
    )
    meta["ffn_up"] = pack_vq2x64_tiled(
        W[km("up") + "/idx"][b0 // 2 : b1 // 2],
        W[km("up") + "/lut"],
        W[km("up") + "/scale"].reshape(-1)[b0:b1],
        W[km("up") + "/lr_a"][b0:b1] if has_lr else None,
        W[km("up") + "/lr_b"] if has_lr else None,
        d, "ffn_up",
    )
    meta["ffn_down"] = pack_vq2x64_tiled(
        W[km("down") + "/idx"][:, b0:b1],
        W[km("down") + "/lut"],
        W[km("down") + "/scale"],
        W[km("down") + "/lr_a"] if has_lr else None,
        W[km("down") + "/lr_b"][:, b0:b1] if has_lr else None,
        d, "ffn_down",
    )
    return meta


def main():
    out = Path(sys.argv[1])
    tag = sys.argv[2] if len(sys.argv) > 2 else "base"
    ane0_ch = int(sys.argv[3]) if len(sys.argv) > 3 else 6144
    ane1_ch = int(sys.argv[4]) if len(sys.argv) > 4 else 6144
    out.mkdir(parents=True, exist_ok=True)
    ref_dir = out / "ref_real"
    ref_dir.mkdir(exist_ok=True)

    t0 = time.time()
    torch.set_num_threads(8)
    ck = M.Checkpoint()
    lt = M.cfg()["layer_types"]

    # 1. Load REAL Qwen3.8-27B token embeddings (with real residual-stream outlier channels!)
    emb = np.load(EMBED_NPY, mmap_mode="r")
    vocab = emb.shape[0]
    # Deterministic realistic token IDs spanning common English / code tokens (100..50000)
    rng = np.random.default_rng(20261125)
    p0_real = 256
    ids_hist = rng.integers(100, min(50000, vocab), size=p0_real)
    ids_tree = rng.integers(100, min(50000, vocab), size=8)
    x_hist_nt = np.array(emb[ids_hist], dtype=np.float16)
    x_tree_nt = np.array(emb[ids_tree], dtype=np.float16)
    np.ascontiguousarray(x_tree_nt.T, np.float16).tofile(ref_dir / "x0_tree.f16")

    x_hist = torch.from_numpy(x_hist_nt.astype(np.float32))
    x_tree = torch.from_numpy(x_tree_nt.astype(np.float32))
    print(f"[{tag}] Loaded real embeddings: hist={x_hist.shape} rms={float(x_hist.pow(2).mean().sqrt()):.4f} max={float(x_hist.abs().max()):.3f}", flush=True)

    # Also prepare 8192 real prompt embeddings for full p0=8192 multi-chunk L3 KV test
    p0_8k = 8192
    ids_8k = rng.integers(100, min(50000, vocab), size=p0_8k)
    x_8k_emb = torch.from_numpy(np.array(emb[ids_8k], dtype=np.float16).astype(np.float32))

    # Core AI FFN packages:
    #   tp0_ffn6k: [0:6144] (paired with GPU [6144:8192])
    #   tp1_ffn6k: [8192:14336] (paired with GPU [14336:17408])
    #   tp0_ffn8k: [0:8192] (for direct pure-ANE vs hybrid ANE_6K||GPU_2K comparison)
    e_tp0_6k, e_tp1_6k, e_tp0_8k = [], [], []
    gpu_meta = {"tag": tag, "export_dir": os.environ["EXPORT_DIR"], "p0_real": p0_real, "p0_8k": p0_8k,
                "tree_parent": TREE_PARENT, "tree_depth": TREE_DEPTH, "commit_path": COMMIT_PATH,
                "tp0": [], "tp1": []}
    B.KNOWN_LUTS.clear()

    for i in range(4):
        kind = "gdn" if lt[i] == "linear_attention" else "attn"
        print(f"=== [{tag}] Layer {i} ({kind}) ===", flush=True)
        W = B.layer_arrays(ck, i)
        m_in, m_out = W.get(f"{i}/mix.rotation", [-1, -1])
        r_in, r_mid = W.get(f"{i}/mlp.rotation", [-1, -1])

        gpu_meta["tp0"].append(export_gpu_mixer_and_ffn(W, i, kind, out, 0, (ane0_ch, 8192)))
        gpu_meta["tp1"].append(export_gpu_mixer_and_ffn(W, i, kind, out, 1, (8192 + ane1_ch, 17408)))

        with torch.no_grad():
            # Step A: Prefill p0=256 real tokens to build REAL non-zero GDN state (S, CS) and KV cache!
            h_hist = REF.rms(x_hist, 1.0 + REF.t(W[f"{i}/input_layernorm.weight"]))
            if kind == "gdn":
                CS0 = torch.zeros(3, 10240)
                S0 = torch.zeros(48, 128, 128)
                y_hist, CS_p0, S_p0 = gdn_step_ref(W, i, h_hist, m_in, m_out, CS0, S0)
                # Save TP0 / TP1 split initial states at p0=256!
                cs_np = CS_p0.numpy()  # [3, 10240]
                for rk in (0, 1):
                    cs_sub = np.concatenate([
                        cs_np[:, rk * 1024 : (rk + 1) * 1024],
                        cs_np[:, 2048 + rk * 1024 : 2048 + (rk + 1) * 1024],
                        cs_np[:, 4096 + rk * 3072 : 4096 + (rk + 1) * 3072],
                    ], axis=1)
                    np.ascontiguousarray(cs_sub, np.float32).tofile(ref_dir / f"init_CS_L{i}_tp{rk}.f32")
                    # S layout in Metal: [24, 128(v), 128(k)] whereas ref is [48, 128(k), 128(v)]!
                    s_sub = S_p0[rk * 24 : (rk + 1) * 24].numpy().transpose(0, 2, 1)
                    np.ascontiguousarray(s_sub, np.float32).tofile(ref_dir / f"init_S_L{i}_tp{rk}.f32")
            else:
                y_hist, K_p0, V_p0 = attn_step_ref(W, i, h_hist, m_in, m_out, None, None, 0)
                k8_t, ks_t, v8_t, vs_t = quantize_kv_i8(K_p0.numpy(), V_p0.numpy())
                for rk in (0, 1):
                    np.ascontiguousarray(k8_t[rk * 2 : (rk + 1) * 2]).tofile(ref_dir / f"init_K8_L{i}_tp{rk}.i8")
                    np.ascontiguousarray(ks_t[rk * 2 : (rk + 1) * 2]).tofile(ref_dir / f"init_KS_L{i}_tp{rk}.f16")
                    np.ascontiguousarray(v8_t[rk * 2 : (rk + 1) * 2]).tofile(ref_dir / f"init_V8_L{i}_tp{rk}.i8")
                    np.ascontiguousarray(vs_t[rk * 2 : (rk + 1) * 2]).tofile(ref_dir / f"init_VS_L{i}_tp{rk}.f16")

            x_hist = REF.mlp(W, i, x_hist + y_hist, r_in, r_mid)

            # Step B: Branched tree8 verify on top of the real p0=256 state!
            h_tree = REF.rms(x_tree, 1.0 + REF.t(W[f"{i}/input_layernorm.weight"]))
            if kind == "gdn":
                mix_d, CS_com, S_com = gdn_step_ref(W, i, h_tree, m_in, m_out, CS_p0, S_p0,
                                                    parent=TREE_PARENT, commit_path=COMMIT_PATH)
                for rk in (0, 1):
                    s_com_sub = S_com[rk * 24 : (rk + 1) * 24].numpy().transpose(0, 2, 1)
                    np.ascontiguousarray(s_com_sub, np.float32).tofile(ref_dir / f"commit_S_L{i}_tp{rk}.f32")
            else:
                mix_d, _, _ = attn_step_ref(W, i, h_tree, m_in, m_out, K_p0, V_p0, p0_real,
                                            depths=TREE_DEPTH, parent=TREE_PARENT)

            x_mid = x_tree + mix_d
            h2 = REF.rot(REF.rms(x_mid, 1.0 + REF.t(W[f"{i}/post_attention_layernorm.weight"])), r_in)
            a2 = REF.rot(REF.silu(REF.proj(W, f"{i}/mlp.gate_proj.weight", h2)) * REF.proj(W, f"{i}/mlp.up_proj.weight", h2), r_mid)
            ffn_d = REF.proj(W, f"{i}/mlp.down_proj.weight", a2)
            # Also save individual GPU-slice FFN delta for exact unit verification!
            ffn_gpu0 = REF.proj(W, f"{i}/mlp.down_proj.weight", torch.cat([torch.zeros_like(a2[:, :ane0_ch]), a2[:, ane0_ch:8192], torch.zeros_like(a2[:, 8192:])], dim=1))
            # Note: down_proj has lr_a*(lr_b*a), and sub-slice zeroing a outside [6144:8192] gives exact slice contribution!
            x_tree = x_mid + ffn_d

            np.ascontiguousarray(mix_d.numpy().T, np.float32).tofile(ref_dir / f"mix_delta_L{i}.f32")
            np.ascontiguousarray(x_mid.numpy().T, np.float32).tofile(ref_dir / f"after_mix_L{i}.f32")
            np.ascontiguousarray(ffn_d.numpy().T, np.float32).tofile(ref_dir / f"ffn_delta_L{i}.f32")
            np.ascontiguousarray(ffn_gpu0.numpy().T, np.float32).tofile(ref_dir / f"ffn_gpu0_L{i}.f32")
            np.ascontiguousarray(x_tree.numpy().T, np.float32).tofile(ref_dir / f"after_layer_L{i}.f32")

            # Step C: Full p0=8192 multi-chunk (nc=8) real-prompt branched tree8 attention check on L3!
            if i == 3:
                print(f"  computing L3 full p0={p0_8k} multi-chunk tree8 FP32 reference...", flush=True)
                # Compute K, V for 8192 real embeddings (scale matched to L2 output rms for realistic outlier range)
                scale_match = float(x_hist.pow(2).mean().sqrt() / x_8k_emb.pow(2).mean().sqrt())
                h_8k = REF.rms(x_8k_emb * scale_match, 1.0 + REF.t(W[f"{i}/input_layernorm.weight"]))
                hq_8k = REF.rot(h_8k, m_in)
                p_att = f"{i}/self_attn."
                k_8k = REF.rms(REF.proj(W, p_att + "k_proj.weight", hq_8k).reshape(p0_8k, REF.NKV, REF.HD), 1 + REF.t(W[p_att + "k_norm.weight"]))
                v_8k = REF.proj(W, p_att + "v_proj.weight", hq_8k).reshape(p0_8k, REF.NKV, REF.HD)
                inv = 1.0 / REF.THETA ** (np.arange(0, REF.ROT, 2) / REF.ROT)
                ang = np.concatenate([np.outer(np.arange(p0_8k), inv)] * 2, 1)
                c8, s8 = REF.t(np.cos(ang)).reshape(p0_8k, 1, REF.ROT), REF.t(np.sin(ang)).reshape(p0_8k, 1, REF.ROT)
                rk_part = k_8k[..., : REF.ROT]
                k_8k = torch.cat([rk_part * c8 + torch.cat([-rk_part[..., REF.ROT // 2 :], rk_part[..., : REF.ROT // 2]], -1) * s8, k_8k[..., REF.ROT :]], -1)
                mix_8k, _, _ = attn_step_ref(W, i, h_tree, m_in, m_out, k_8k, v_8k, p0_8k,
                                             depths=TREE_DEPTH, parent=TREE_PARENT)
                np.ascontiguousarray(mix_8k.numpy().T, np.float32).tofile(ref_dir / "mix_delta_L3_p8192.f32")
                # Save quantized 8192 KV cache for TP0 and TP1
                k8_8k, ks_8k, v8_8k, vs_8k = quantize_kv_i8(k_8k.numpy(), v_8k.numpy())
                for rk in (0, 1):
                    np.ascontiguousarray(k8_8k[rk * 2 : (rk + 1) * 2]).tofile(ref_dir / f"kv8k_K8_tp{rk}.i8")
                    np.ascontiguousarray(ks_8k[rk * 2 : (rk + 1) * 2]).tofile(ref_dir / f"kv8k_KS_tp{rk}.f16")
                    np.ascontiguousarray(v8_8k[rk * 2 : (rk + 1) * 2]).tofile(ref_dir / f"kv8k_V8_tp{rk}.i8")
                    np.ascontiguousarray(vs_8k[rk * 2 : (rk + 1) * 2]).tofile(ref_dir / f"kv8k_VS_tp{rk}.f16")
                del h_8k, hq_8k, k_8k, v_8k, k8_8k, ks_8k, v8_8k, vs_8k

        # Core AI packages
        m0_6k = HalfFFN(W, i, 0, ane0_ch, 8).eval().to(torch.float16)
        m0_6k_16 = WrapT(m0_6k, 16).eval()
        e_tp0_6k.append((f"ffn_L{i}_T8", m0_6k, ["x"], ["y"]))
        e_tp0_6k.append((f"ffn_L{i}_T16", m0_6k_16, ["x"], ["y"]))

        m1_6k = HalfFFN(W, i, 8192, 8192 + ane1_ch, 8).eval().to(torch.float16)
        m1_6k_16 = WrapT(m1_6k, 16).eval()
        e_tp1_6k.append((f"ffn_L{i}_T8", m1_6k, ["x"], ["y"]))
        e_tp1_6k.append((f"ffn_L{i}_T16", m1_6k_16, ["x"], ["y"]))

        m0_8k = HalfFFN(W, i, 0, 8192, 8).eval().to(torch.float16)
        e_tp0_8k.append((f"ffn_L{i}_T8", m0_8k, ["x"], ["y"]))

        del W
        gc.collect()

    mb0_6k = B.save_program(e_tp0_6k, out / f"tp0_ffn6k_{tag}_L00-03.aimodel")
    mb1_6k = B.save_program(e_tp1_6k, out / f"tp1_ffn6k_{tag}_L00-03.aimodel")
    mb0_8k = B.save_program(e_tp0_8k, out / f"tp0_ffn8k_{tag}_L00-03.aimodel")
    (out / "meta.json").write_text(json.dumps(gpu_meta, indent=2))
    print(f"[{tag}] DONE in {time.time()-t0:.1f}s: tp0_6k={mb0_6k:.1f}MB tp1_6k={mb1_6k:.1f}MB tp0_8k={mb0_8k:.1f}MB", flush=True)


if __name__ == "__main__":
    main()
