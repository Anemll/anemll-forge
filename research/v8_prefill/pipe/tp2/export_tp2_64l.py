"""Full 64-Layer Arch 3A TP2 (sa_4k) Exporter — runs 100% on m6b (zero m6 RAM!).

Layout (empirically confirmed global optimum from Option 1):
  - Rank 0 (m6):  4K ANE [0:4096] + 4K GPU [4096:8192]  + half-mixers (TP0) + head_tp0_half [0:124160]
  - Rank 1 (m6b): 5K ANE [8192:13312] + 4K GPU [13312:17408] + half-mixers (TP1) + head_tp1_half [124160:248320]
  - Core AI ANE FFNs: 8 chunks x 8 layers per rank, each package shares T=8 + T=16 weights (1.0x wired mode 2).
  - Core AI ANE LM Head: 1 half-vocab package per rank, shares T=8 + T=16 weights (318 MB/Mac, 2.22 ms).
  - Metal 4.1 GPU weights: pre-tiled .idx4t (VQ2x16 mixers) and .idx6t (VQ2x64 FFN slices) for instant zero-repack load.

Usage (invoked per-chunk in fresh subprocesses by run_export_64l_m6b.sh for <5 GB peak RAM):
  python export_tp2_64l.py --out ~/tp2/model64_sa_4k --chunk 0   # exports layers 0..7 (both ranks)
  python export_tp2_64l.py --out ~/tp2/model64_sa_4k --head      # exports head_tp0_half + head_tp1_half
  python export_tp2_64l.py --out ~/tp2/model64_sa_4k --finalize  # merges chunk meta -> manifest.json
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file

V02 = "/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v02"
sys.path[:0] = [V02 + "/coreai", V02 + "/scripts", str(Path(__file__).resolve().parent)]

os.environ.setdefault("EXPORT_DIR", os.path.expanduser("~/tp2/src_sa"))
os.environ.setdefault("MODEL", os.path.expanduser("~/tp2/src_model"))
os.environ.setdefault("MLP_SILU", "tanh")

import qwen38_coreai_build as B  # noqa: E402
import qwen38_ane_model as M  # noqa: E402

HID = 5120
INTER = 17408
VOCAB = 248320
V_HALF = VOCAB // 2  # 124160
ANE0_CH = 4096       # Rank 0: ANE [0:4096], GPU [4096:8192]
ANE1_CH = 5120       # Rank 1: ANE [8192:13312], GPU [13312:17408]
TAPS = [5, 19, 33, 47, 61]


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
    def __init__(self, W: dict, layer_idx: int, b0: int, b1: int, T_val: int):
        super().__init__()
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

    def forward_from_h(self, h):
        if not self.lr:
            a = self.rmid(B.silu(self.g(h), B.MLP_SILU) * self.u(h))
            return self.d(a)
        g_out = self.g(h) + self.lga(self.lgb(h))
        u_out = self.u(h) + self.lua(self.lub(h))
        a = self.rmid(B.silu(g_out, B.MLP_SILU) * u_out)
        return self.d(a) + self.lda(self.ldb(a))

    def forward(self, x):
        h = B.rms_hidden(x, self.ln2)
        h = self.rin(h)
        return self.forward_from_h(h)


class FullHalfFFN(nn.Module):
    """Full rank half-FFN (8K on R0, 9K on R1) for prefill T=128/T=64 with 0K GPU FFN.

    Shares 100% of m_lo's (4K/5K) weights with decode ffn_L*_T8/T16 inside the same .aimodel!
    """

    def __init__(self, m_lo: HalfFFN, m_hi: HalfFFN, T_val: int):
        super().__init__()
        self.m_lo = m_lo
        self.m_hi = m_hi
        self.T = T_val

    def example(self):
        return (torch.randn(1, HID, 1, self.T, dtype=torch.float16) * 0.3,)

    def forward(self, x):
        h = B.rms_hidden(x, self.m_lo.ln2)
        h = self.m_lo.rin(h)
        return self.m_lo.forward_from_h(h) + self.m_hi.forward_from_h(h)


class WrapFullT(nn.Module):
    def __init__(self, mod: FullHalfFFN, T_val: int):
        super().__init__()
        self.mod = mod
        self.T = T_val

    def example(self):
        return (torch.randn(1, HID, 1, self.T, dtype=torch.float16) * 0.3,)

    def forward(self, x):
        return self.mod(x)


class WrapT(nn.Module):
    def __init__(self, mod: HalfFFN, T_val: int):
        super().__init__()
        self.mod = mod
        self.T = T_val

    def example(self):
        return (torch.randn(1, HID, 1, self.T, dtype=torch.float16) * 0.3,)

    def forward(self, x):
        return self.mod(x)


class SliceHead(nn.Module):
    def __init__(self, normw_f16: torch.Tensor, lut: np.ndarray, idx: np.ndarray, scale: np.ndarray,
                 v0: int, v1: int, T: int, parts: int = 4):
        super().__init__()
        self.T = T
        self.register_buffer("normw", normw_f16.view(1, HID, 1, 1).clone())
        step = -(-(v1 - v0) // parts)
        mods = []
        for a in range(v0, v1, step):
            b = min(a + step, v1)
            W = {"h/lut": lut, "h/idx": np.ascontiguousarray(idx[a:b]), "h/scale": np.ascontiguousarray(scale[a:b])}
            mods.append(B.QConv(W, "h"))
        self.parts = nn.ModuleList(mods)

    def example(self):
        return (torch.randn(1, HID, 1, self.T, dtype=torch.float16) * 0.5,)

    def forward(self, x):
        h = B.rms_hidden(x, self.normw)
        return torch.cat([p(h).reshape(-1, self.T).transpose(0, 1) for p in self.parts], 1)


class WrapHeadT(nn.Module):
    def __init__(self, mod: SliceHead, T: int):
        super().__init__()
        self.mod = mod
        self.T = T

    def example(self):
        return (torch.randn(1, HID, 1, self.T, dtype=torch.float16) * 0.5,)

    def forward(self, x):
        h = B.rms_hidden(x, self.mod.normw)
        return torch.cat([p(h).reshape(-1, self.T).transpose(0, 1) for p in self.mod.parts], 1)


def pack_vq_or_lut4_tiled(idx, lut, scale, lr_a, lr_b, out_dir: Path, prefix: str) -> dict:
    """Pre-tile either VQ2x16 (lut shape [16,2] -> .idx4t) or Scalar LUT4 (lut shape [16,1] -> .lut4t)."""
    cd = int(lut.shape[1])
    if cd == 2:
        rp, K = idx.shape
        O = rp * 2
        assert O % 64 == 0 and K % 64 == 0, (O, K)
        idx_u8 = np.ascontiguousarray(idx, np.uint8)
        packed = (idx_u8[:, 0::2] & 0x0F) | ((idx_u8[:, 1::2] & 0x0F) << 4)
        nTG, nK = O // 64, K // 64
        tiled = np.ascontiguousarray(packed.reshape(nTG, 32, nK, 4, 8).transpose(0, 2, 3, 1, 4))
        tiled.tofile(out_dir / f"{prefix}.idx4t")
        stale = out_dir / f"{prefix}.lut4t"
        if stale.exists():
            stale.unlink()
        np.ascontiguousarray(lut, np.float16).tofile(out_dir / f"{prefix}.lut")
    elif cd == 1:
        O, K = idx.shape
        assert O % 64 == 0 and K % 64 == 0, (O, K)
        nTG, nK = O // 64, K // 64
        c = np.ascontiguousarray(idx, np.uint8).reshape(nTG, 32, 2, nK, 4, 16)
        packed = (c[:, :, 0] & 0x0F) | ((c[:, :, 1] & 0x0F) << 4)
        tiled = np.ascontiguousarray(packed.transpose(0, 2, 3, 1, 4))
        tiled.tofile(out_dir / f"{prefix}.lut4t")
        stale = out_dir / f"{prefix}.idx4t"
        if stale.exists():
            stale.unlink()
        np.ascontiguousarray(lut.reshape(-1), np.float16).tofile(out_dir / f"{prefix}.lut")
    else:
        raise ValueError(f"Unsupported lut shape {lut.shape}")
    np.ascontiguousarray(scale.reshape(-1), np.float16).tofile(out_dir / f"{prefix}.scale")
    np.ascontiguousarray(lr_a, np.float16).tofile(out_dir / f"{prefix}.lra")
    np.ascontiguousarray(lr_b, np.float16).tofile(out_dir / f"{prefix}.lrb")
    return {"cout": int(O), "cin": int(K), "rank": int(lr_a.shape[1]), "cd": cd}


def pack_vq2x64_tiled(idx: np.ndarray, lut: np.ndarray, scale: np.ndarray, lr_a, lr_b, out_dir: Path, prefix: str) -> dict:
    rp, K = idx.shape
    O = rp * 2
    assert O % 64 == 0 and K % 64 == 0, (O, K)
    assert lut.shape == (64, 2), lut.shape
    nTG, nK = O // 64, K // 64
    c = np.ascontiguousarray(idx, np.uint32).reshape(nTG, 32, nK, 4, 16).transpose(0, 2, 3, 1, 4).reshape(nTG * nK * 128, 16)
    a = c[:, 0] | (c[:, 1] << 6) | (c[:, 2] << 12) | (c[:, 3] << 18) | (c[:, 4] << 24) | ((c[:, 5] & 3) << 30)
    b = (c[:, 5] >> 2) | (c[:, 6] << 4) | (c[:, 7] << 10) | (c[:, 8] << 16) | (c[:, 9] << 22) | ((c[:, 10] & 15) << 28)
    cw = (c[:, 10] >> 4) | (c[:, 11] << 2) | (c[:, 12] << 8) | (c[:, 13] << 14) | (c[:, 14] << 20) | (c[:, 15] << 26)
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


def rot_signs(seed, n: int) -> np.ndarray:
    if seed is None or int(seed) < 0:
        return np.ones(n, np.float32)
    return np.random.default_rng(int(seed)).choice([-1.0, 1.0], n).astype(np.float32)


def export_gpu_layer(W: dict, i: int, kind: str, rank_dir: Path, rank: int, ffn_gpu_bounds: tuple[int, int]) -> dict:
    d = rank_dir / "gpu" / f"L{i}"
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
        q_lut = W[p + "in_proj_qkv.weight/lut"]
        q_cd = int(q_lut.shape[1])
        q_idx = np.concatenate([
            W[p + "in_proj_qkv.weight/idx"][(rank * 1024) // q_cd : ((rank + 1) * 1024) // q_cd],
            W[p + "in_proj_qkv.weight/idx"][(2048 + rank * 1024) // q_cd : (2048 + (rank + 1) * 1024) // q_cd],
            W[p + "in_proj_qkv.weight/idx"][(4096 + rank * 3072) // q_cd : (4096 + (rank + 1) * 3072) // q_cd],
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
        meta["qkv"] = pack_vq_or_lut4_tiled(q_idx, q_lut, q_sc, q_lra, W[p + "in_proj_qkv.weight/lr_b"], d, "qkv")
        z_r0, z_r1 = rank * 3072, (rank + 1) * 3072
        z_lut = W[p + "in_proj_z.weight/lut"]
        z_cd = int(z_lut.shape[1])
        meta["z"] = pack_vq_or_lut4_tiled(
            W[p + "in_proj_z.weight/idx"][z_r0 // z_cd : z_r1 // z_cd],
            z_lut,
            W[p + "in_proj_z.weight/scale"].reshape(-1)[z_r0:z_r1],
            W[p + "in_proj_z.weight/lr_a"][z_r0:z_r1],
            W[p + "in_proj_z.weight/lr_b"],
            d, "z",
        )
        o_c0, o_c1 = rank * 3072, (rank + 1) * 3072
        meta["out"] = pack_vq_or_lut4_tiled(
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
        q_lut = W[p + "q_proj.weight/lut"]
        q_cd = int(q_lut.shape[1])
        meta["q"] = pack_vq_or_lut4_tiled(
            W[p + "q_proj.weight/idx"][q_r0 // q_cd : q_r1 // q_cd],
            q_lut,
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
        meta["o"] = pack_vq_or_lut4_tiled(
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

    km = lambda m: f"{i}/mlp.{m}_proj.weight"
    has_lr = f"{km('gate')}/lr_a" in W
    meta["ffn_gate"] = pack_vq2x64_tiled(
        W[km("gate") + "/idx"][b0 // 2 : b1 // 2], W[km("gate") + "/lut"],
        W[km("gate") + "/scale"].reshape(-1)[b0:b1],
        W[km("gate") + "/lr_a"][b0:b1] if has_lr else None,
        W[km("gate") + "/lr_b"] if has_lr else None, d, "ffn_gate",
    )
    meta["ffn_up"] = pack_vq2x64_tiled(
        W[km("up") + "/idx"][b0 // 2 : b1 // 2], W[km("up") + "/lut"],
        W[km("up") + "/scale"].reshape(-1)[b0:b1],
        W[km("up") + "/lr_a"][b0:b1] if has_lr else None,
        W[km("up") + "/lr_b"] if has_lr else None, d, "ffn_up",
    )
    meta["ffn_down"] = pack_vq2x64_tiled(
        W[km("down") + "/idx"][:, b0:b1], W[km("down") + "/lut"],
        W[km("down") + "/scale"],
        W[km("down") + "/lr_a"] if has_lr else None,
        W[km("down") + "/lr_b"][:, b0:b1] if has_lr else None, d, "ffn_down",
    )
    return meta


def export_chunk(out: Path, chunk_idx: int, with_t64: bool = False, with_pf128_full: bool = False, ane_only: bool = False):
    t0 = time.time()
    torch.set_num_threads(8)
    ck = M.Checkpoint()
    lt = M.cfg()["layer_types"]
    l0, l1 = chunk_idx * 8, chunk_idx * 8 + 8
    d0, d1 = out / "tp0", out / "tp1"
    (d0 / "ane").mkdir(parents=True, exist_ok=True)
    (d1 / "ane").mkdir(parents=True, exist_ok=True)

    p0_path = d0 / "ane" / f"tp0_ffn4k_L{l0:02d}-{l1-1:02d}.aimodel"
    p1_path = d1 / "ane" / f"tp1_ffn5k_L{l0:02d}-{l1-1:02d}.aimodel"
    meta0_path = d0 / f"chunk_{chunk_idx}.json"
    meta1_path = d1 / f"chunk_{chunk_idx}.json"
    if p0_path.exists() and p1_path.exists() and meta0_path.exists() and meta1_path.exists():
        print(f"[chunk {chunk_idx} L{l0:02d}-{l1-1:02d}] already exists -> skipping", flush=True)
        return

    # Pass 1: GPU weights for both ranks (unless --ane-only) + Core AI Rank 0 (4K decode + optional 8K full-ANE prefill)
    B.KNOWN_LUTS.clear()
    e_tp0 = []
    m0_layers, m1_layers = [], []
    for i in range(l0, l1):
        kind = "gdn" if lt[i] == "linear_attention" else "attn"
        W = B.layer_arrays(ck, i)
        if not ane_only:
            m0_layers.append(export_gpu_layer(W, i, kind, d0, 0, (ANE0_CH, 8192)))
            m1_layers.append(export_gpu_layer(W, i, kind, d1, 1, (8192 + ANE1_CH, 17408)))
        else:
            m0_layers.append({"layer": i, "kind": kind, "rank": 0, "ffn_gpu_bounds": [ANE0_CH, 8192]})
            m1_layers.append({"layer": i, "kind": kind, "rank": 1, "ffn_gpu_bounds": [8192 + ANE1_CH, 17408]})
        m0 = HalfFFN(W, i, 0, ANE0_CH, 8).eval().to(torch.float16)
        m0_16 = WrapT(m0, 16).eval()
        e_tp0.append((f"ffn_L{i}_T8", m0, ["x"], ["y"]))
        e_tp0.append((f"ffn_L{i}_T16", m0_16, ["x"], ["y"]))
        if with_t64 or with_pf128_full:
            m0_64 = WrapT(m0, 64).eval()
            e_tp0.append((f"ffn_L{i}_T64", m0_64, ["x"], ["y"]))
        if with_pf128_full:
            m0_hi = HalfFFN(W, i, ANE0_CH, 8192, 128).eval().to(torch.float16)
            m0_pf128 = FullHalfFFN(m0, m0_hi, 128).eval()
            m0_pf64 = WrapFullT(m0_pf128, 64).eval()
            e_tp0.append((f"ffn_pf_L{i}_T128", m0_pf128, ["x"], ["y"]))
            e_tp0.append((f"ffn_pf_L{i}_T64", m0_pf64, ["x"], ["y"]))
        del W
        gc.collect()
    mb0 = B.save_program(e_tp0, p0_path)
    del e_tp0
    B.KNOWN_LUTS.clear()
    gc.collect()

    # Pass 2: Core AI Rank 1 (5K decode + optional 9K full-ANE prefill) -- separate pass keeps peak RAM < 5 GB!
    e_tp1 = []
    for i in range(l0, l1):
        W = B.layer_arrays(ck, i)
        m1 = HalfFFN(W, i, 8192, 8192 + ANE1_CH, 8).eval().to(torch.float16)
        m1_16 = WrapT(m1, 16).eval()
        e_tp1.append((f"ffn_L{i}_T8", m1, ["x"], ["y"]))
        e_tp1.append((f"ffn_L{i}_T16", m1_16, ["x"], ["y"]))
        if with_t64 or with_pf128_full:
            m1_64 = WrapT(m1, 64).eval()
            e_tp1.append((f"ffn_L{i}_T64", m1_64, ["x"], ["y"]))
        if with_pf128_full:
            m1_hi = HalfFFN(W, i, 8192 + ANE1_CH, INTER, 128).eval().to(torch.float16)
            m1_pf128 = FullHalfFFN(m1, m1_hi, 128).eval()
            m1_pf64 = WrapFullT(m1_pf128, 64).eval()
            e_tp1.append((f"ffn_pf_L{i}_T128", m1_pf128, ["x"], ["y"]))
            e_tp1.append((f"ffn_pf_L{i}_T64", m1_pf64, ["x"], ["y"]))
        del W
        gc.collect()
    mb1 = B.save_program(e_tp1, p1_path)
    del e_tp1
    B.KNOWN_LUTS.clear()
    gc.collect()

    t_list = [8, 16, 64, "pf64", "pf128"] if with_pf128_full else ([8, 16, 64] if with_t64 else [8, 16])
    meta0_path.write_text(json.dumps({"chunk": chunk_idx, "l0": l0, "l1": l1, "ane_pkg": p0_path.name, "ane_mb": round(mb0, 1), "t_entries": t_list, "layers": m0_layers}, indent=2))
    meta1_path.write_text(json.dumps({"chunk": chunk_idx, "l0": l0, "l1": l1, "ane_pkg": p1_path.name, "ane_mb": round(mb1, 1), "t_entries": t_list, "layers": m1_layers}, indent=2))
    print(f"[chunk {chunk_idx} L{l0:02d}-{l1-1:02d}] DONE in {time.time()-t0:.1f}s (T={t_list}): tp0={mb0:.1f}MB tp1={mb1:.1f}MB", flush=True)


def export_heads(out: Path):
    t0 = time.time()
    torch.set_num_threads(8)
    ck = M.Checkpoint()
    normw = (1.0 + ck.get("model.language_model.norm.weight").float()).to(torch.float16)
    t = load_file(M.EXPORT_DIR / "lm_head.safetensors")
    lut = np.ascontiguousarray(t["lm_head.lut"].numpy(), np.float16)
    idx = np.ascontiguousarray(t["lm_head.idx"].numpy(), np.uint8)
    scale = np.ascontiguousarray(t["lm_head.scale"].numpy().reshape(-1), np.float16)
    del t
    gc.collect()

    for rk, (v0, v1) in enumerate([(0, V_HALF), (V_HALF, VOCAB)]):
        p = out / f"tp{rk}" / "ane" / f"head_tp{rk}_half.aimodel"
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            print(f"[head tp{rk}] already exists -> skipping", flush=True)
            continue
        B.KNOWN_LUTS.clear()
        m = SliceHead(normw, lut, idx, scale, v0, v1, 8, parts=4).eval().to(torch.float16)
        m16 = WrapHeadT(m, 16).eval()
        mb = B.save_program([("head_T8", m, ["x"], ["logits"]), ("head_T16", m16, ["x"], ["logits"])], p)
        del m, m16
        B.KNOWN_LUTS.clear()
        gc.collect()
        print(f"[head tp{rk} [{v0}:{v1}]] DONE: {mb:.1f}MB", flush=True)
    print(f"[heads] DONE in {time.time()-t0:.1f}s", flush=True)


def finalize(out: Path):
    for rk in (0, 1):
        rd = out / f"tp{rk}"
        chunks = [json.loads((rd / f"chunk_{c}.json").read_text()) for c in range(8)]
        man = {
            "format": "arch3a_tp2_sa_4k_64l",
            "rank": rk,
            "n_layers": 64,
            "hid": HID,
            "inter": INTER,
            "vocab": VOCAB,
            "vocab_range": [0, V_HALF] if rk == 0 else [V_HALF, VOCAB],
            "ane_ch": ANE0_CH if rk == 0 else ANE1_CH,
            "gpu_ch": 4096,
            "taps": TAPS,
            "head_pkg": f"ane/head_tp{rk}_half.aimodel",
            "chunks": chunks,
        }
        (rd / "manifest.json").write_text(json.dumps(man, indent=2))
        print(f"[finalize tp{rk}] wrote {rd / 'manifest.json'} ({len(chunks)} chunks)", flush=True)


def fix_gpu_l24_63(out: Path):
    """Fast GPU-only re-export for layers 24..63 (scalar LUT4 mixers) without touching ANE .aimodel packages."""
    t0 = time.time()
    ck = M.Checkpoint()
    lt = M.cfg()["layer_types"]
    d0, d1 = out / "tp0", out / "tp1"
    for c in range(3, 8):
        l0, l1 = c * 8, c * 8 + 8
        m0_layers, m1_layers = [], []
        for i in range(l0, l1):
            kind = "gdn" if lt[i] == "linear_attention" else "attn"
            W = B.layer_arrays(ck, i)
            m0_layers.append(export_gpu_layer(W, i, kind, d0, 0, (ANE0_CH, 8192)))
            m1_layers.append(export_gpu_layer(W, i, kind, d1, 1, (8192 + ANE1_CH, 17408)))
            del W
        c0 = json.loads((d0 / f"chunk_{c}.json").read_text())
        c1 = json.loads((d1 / f"chunk_{c}.json").read_text())
        c0["layers"] = m0_layers
        c1["layers"] = m1_layers
        (d0 / f"chunk_{c}.json").write_text(json.dumps(c0, indent=2))
        (d1 / f"chunk_{c}.json").write_text(json.dumps(c1, indent=2))
        gc.collect()
        print(f"[fix_gpu chunk {c} L{l0:02d}-{l1-1:02d}] done ({time.time()-t0:.1f}s)", flush=True)
    finalize(out)


def link_existing_assets(out: Path, src: Path):
    """Reuse unchanged gpu/ weights and head_tp{0,1}_half.aimodel via symlinks (zero duplicate disk space)."""
    for rk in (0, 1):
        dst_rk = out / f"tp{rk}"
        src_rk = src / f"tp{rk}"
        (dst_rk / "ane").mkdir(parents=True, exist_ok=True)
        dst_gpu = dst_rk / "gpu"
        if not dst_gpu.exists() and not dst_gpu.is_symlink():
            dst_gpu.symlink_to((src_rk / "gpu").resolve())
        dst_head = dst_rk / "ane" / f"head_tp{rk}_half.aimodel"
        src_head = src_rk / "ane" / f"head_tp{rk}_half.aimodel"
        if not dst_head.exists() and not dst_head.is_symlink() and src_head.exists():
            dst_head.symlink_to(src_head.resolve())
        print(f"[link tp{rk}] gpu -> {(src_rk / 'gpu').resolve()}, head -> {src_head.resolve()}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=None)
    ap.add_argument("--head", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--fix-gpu-l24", action="store_true")
    ap.add_argument("--with-t64", action="store_true", help="Also export shared-weight ffn_L{i}_T64 entries for Option B prefill")
    ap.add_argument("--with-pf128-full", action="store_true", help="Also export full-half-FFN (8K/9K) ffn_pf_L{i}_T128 + T64 entries (0K GPU FFN in prefill!)")
    ap.add_argument("--ane-only", action="store_true", help="Export only ANE FFN .aimodel packages (reuse existing gpu/ weights)")
    ap.add_argument("--link-from", default=None, help="Symlink unchanged gpu/ and head_tp{0,1}_half.aimodel from an existing model64 dir")
    a = ap.parse_args()
    out = Path(os.path.expanduser(a.out))
    if a.link_from:
        link_existing_assets(out, Path(os.path.expanduser(a.link_from)))
    if a.fix_gpu_l24:
        fix_gpu_l24_63(out)
    if a.chunk is not None:
        export_chunk(out, a.chunk, with_t64=a.with_t64, with_pf128_full=a.with_pf128_full, ane_only=a.ane_only)
    if a.head:
        export_heads(out)
    if a.finalize:
        finalize(out)


if __name__ == "__main__":
    main()
