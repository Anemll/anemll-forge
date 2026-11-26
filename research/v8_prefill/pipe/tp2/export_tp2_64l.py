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


class HalfFFN2(nn.Module):
    """Two T=64 blocks in ONE Core AI prediction (exact V8 Ffn2 pattern: xa, xb -> ya, yb).
    Feeds both M6 ANE clusters evenly, removes 9K single-cluster cliff, halves ANE dispatch overhead, shares 100% weights!
    """

    def __init__(self, mod: nn.Module):
        super().__init__()
        self.mod = mod
        self.T = mod.T

    def example(self):
        return (
            torch.randn(1, HID, 1, self.T, dtype=torch.float16) * 0.3,
            torch.randn(1, HID, 1, self.T, dtype=torch.float16) * 0.3,
        )

    def forward(self, xa, xb):
        return self.mod(xa), self.mod(xb)


class _LutW8(nn.Module):
    """WL3A8 INT8-palette weight wrapper (V8 w8a8/lut3.py pattern): 3-bit indices expanded online to INT8 codes."""

    def __init__(self, W: dict, key: str, rows=None, cols=None):
        super().__init__()
        lut = W[f"{key}/lut"].astype(np.float16)
        idx = W[f"{key}/idx"].astype(np.uint8)
        sc = W[f"{key}/scale"].astype(np.float16).reshape(-1)
        cd = lut.shape[1]
        if rows is not None:
            idx = idx[rows[0] // cd : rows[1] // cd]
            sc = sc[rows[0] : rows[1]]
        if cols is not None:
            idx = idx[:, cols[0] : cols[1]]
        s = float(np.abs(lut.astype(np.float32)).max()) / 127.0
        l8 = np.clip(np.rint(lut.astype(np.float32) / s), -127, 127).astype(np.int8)
        self.register_buffer("indices", torch.from_numpy(np.ascontiguousarray(idx)).view(idx.shape[0], idx.shape[1], 1, 1))
        self.register_buffer("lut8", torch.from_numpy(l8).view(1, 1, 1, 1, l8.shape[0], cd))
        self.register_buffer("s", torch.tensor(s, dtype=torch.float16).view(1, 1, 1, 1))
        self.register_buffer("rowscale", torch.from_numpy(sc).view(1, -1, 1, 1))

    def w8(self):
        return torch.ops.coreai.constexpr_blockwise_shift_scale(
            torch.ops.coreai.lut_to_dense(self.indices, self.lut8, 0),
            self.s, None, None, torch.int8,
        )


class _AQd(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("unit", torch.tensor(1.0 / 128.0, dtype=torch.float16))
        self.register_buffer("one", torch.tensor(1.0, dtype=torch.float16))
        self.register_buffer("z", torch.tensor(0, dtype=torch.int8))

    def forward(self, x):
        peak = torch.clamp(x.abs().amax(1, keepdim=True), min=2 ** -9)
        q = torch.ops.coreai.quantize(x * (127.0 / peak), self.one, torch.int8, zero_point=self.z)
        return torch.ops.coreai.dequantize(q, self.unit, zero_point=self.z, output_dtype=torch.float16), peak * (128.0 / 127.0)


class HalfFFNWL3A8(nn.Module):
    """WL3A8 INT8 x INT8 HalfFFN with super-adapter LR (V8 w8a8/lut3.py i8gud: ~15% faster ANE FFN!)."""

    def __init__(self, W: dict, layer_idx: int, b0: int, b1: int, T_val: int):
        super().__init__()
        import coreai_torch._compression.custom_layers  # noqa: F401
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
        self.g = _LutW8(W, k("gate"), rows=(b0, b1))
        self.u = _LutW8(W, k("up"), rows=(b0, b1))
        self.d = _LutW8(W, k("down"), cols=(b0, b1))
        self.ah = _AQd()
        self.ad = _AQd()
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
        hq, fh = self.ah(h)
        g_out = F.conv2d(hq, self.g.w8()) * fh * self.g.rowscale
        u_out = F.conv2d(hq, self.u.w8()) * fh * self.u.rowscale
        if self.lr:
            g_out = g_out + self.lga(self.lgb(h))
            u_out = u_out + self.lua(self.lub(h))
        a = self.rmid(B.silu(g_out, B.MLP_SILU) * u_out)
        aq, fa = self.ad(a)
        y = F.conv2d(aq, self.d.w8()) * fa * self.d.rowscale
        if self.lr:
            y = y + self.lda(self.ldb(a))
        return y


class ChunkedHalfFFN(nn.Module):
    """Multi-chunk half-FFN sharing ONE rms_hidden + rin + lgb + lub + lda (exact V8 chunkmlp.py pattern!).
    Breaks M6 ANE's >8192 single-conv cliff (e.g. [8192, 1024] for Rank 1's 9216 rows).
    """

    def __init__(self, W: dict, layer_idx: int, base_b0: int, sizes: list[int], T_val: int):
        super().__init__()
        self.T = T_val
        self.register_buffer(
            "ln2",
            torch.from_numpy((1.0 + W[f"{layer_idx}/post_attention_layernorm.weight"]).astype(np.float16)).view(1, HID, 1, 1),
        )
        r_in, r_mid = B.mlp_rotation(W, layer_idx)
        self.rin = B.Hadamard(HID, r_in) if r_in is not None else nn.Identity()
        full_mid = B.Hadamard(INTER, r_mid) if r_mid is not None else None
        bounds, c = [], base_b0
        for s in sizes:
            assert s % 1024 == 0 and s > 0, sizes
            bounds.append((c, c + s))
            c += s
        k = lambda m: f"{layer_idx}/mlp.{m}_proj.weight"
        self.g = nn.ModuleList(sub_qconv(W, k("gate"), rows=b) for b in bounds)
        self.u = nn.ModuleList(sub_qconv(W, k("up"), rows=b) for b in bounds)
        self.d = nn.ModuleList(sub_qconv(W, k("down"), cols=b) for b in bounds)
        self.h = nn.ModuleList()
        for b0, b1 in bounds:
            if full_mid is None:
                self.h.append(nn.Identity())
            else:
                conv = nn.Conv2d(b1 - b0, b1 - b0, 1, groups=(b1 - b0) // 1024, bias=False)
                conv.weight = nn.Parameter(full_mid.conv.weight[b0:b1].clone(), requires_grad=False)
                self.h.append(conv)
        self.lr = all(f"{k(m)}/lr_a" in W for m in ("gate", "up", "down"))
        if self.lr:
            self.lgb = _conv_f16(W[f"{k('gate')}/lr_b"])
            self.lub = _conv_f16(W[f"{k('up')}/lr_b"])
            self.lga = nn.ModuleList(_conv_f16(W[f"{k('gate')}/lr_a"][b0:b1]) for b0, b1 in bounds)
            self.lua = nn.ModuleList(_conv_f16(W[f"{k('up')}/lr_a"][b0:b1]) for b0, b1 in bounds)
            self.ldb = nn.ModuleList(_conv_f16(W[f"{k('down')}/lr_b"][:, b0:b1]) for b0, b1 in bounds)
            self.lda = _conv_f16(W[f"{k('down')}/lr_a"])

    def example(self):
        return (torch.randn(1, HID, 1, self.T, dtype=torch.float16) * 0.3,)

    def forward(self, x):
        h = B.rms_hidden(x, self.ln2)
        h = self.rin(h)
        y = None
        if not self.lr:
            for g, u, hd, d in zip(self.g, self.u, self.h, self.d):
                a = hd(B.silu(g(h), B.MLP_SILU) * u(h))
                p = d(a)
                y = p if y is None else y + p
            return y
        tg, tu, td = self.lgb(h), self.lub(h), None
        for g, u, hd, d, ga, ua, db in zip(self.g, self.u, self.h, self.d, self.lga, self.lua, self.ldb):
            a = hd(B.silu(g(h) + ga(tg), B.MLP_SILU) * (u(h) + ua(tu)))
            p, t = d(a), db(a)
            y = p if y is None else y + p
            td = t if td is None else td + t
        return y + self.lda(td)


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


def export_chunk(out: Path, chunk_idx: int, with_t64: bool = False, with_pf128_full: bool = False, ane_only: bool = False,
                 rank_only: int | None = None, entries_csv: str | None = None,
                 pf_ane0: int = 8192, pf_ane1: int = 9216, pf_split: bool = False,
                 pf_chunks0: list[int] | None = None, pf_chunks1: list[int] | None = None,
                 pf_ane0_attn: int | None = None, pf_ane1_attn: int | None = None,
                 wl3a8: bool = False):
    t0 = time.time()
    torch.set_num_threads(8)
    ck = M.Checkpoint()
    lt = M.cfg()["layer_types"]
    l0, l1 = chunk_idx * 8, chunk_idx * 8 + 8
    d0, d1 = out / "tp0", out / "tp1"
    ranks = [rank_only] if rank_only in (0, 1) else [0, 1]

    if entries_csv is not None:
        ents = [e.strip().lower() for e in entries_csv.split(",") if e.strip()]
    else:
        ents = ["t8", "t16"]
        if with_t64 or with_pf128_full:
            ents.append("t64")
        if with_pf128_full:
            ents.extend(["pf64", "pf128"])
    valid_ents = {"t8", "t16", "t64", "pf64", "pf64_2", "pf128"}
    bad = [e for e in ents if e not in valid_ents]
    if bad:
        raise ValueError(f"Unknown --entries items {bad}; valid: {sorted(valid_ents)}")
    pf0_attn = pf_ane0 if pf_ane0_attn is None else pf_ane0_attn
    pf1_attn = pf_ane1 if pf_ane1_attn is None else pf_ane1_attn
    assert 4096 <= pf_ane0 <= 8192 and pf_ane0 % 1024 == 0, pf_ane0
    assert 5120 <= pf_ane1 <= 9216 and pf_ane1 % 1024 == 0, pf_ane1
    assert 4096 <= pf0_attn <= 8192 and pf0_attn % 1024 == 0, pf0_attn
    assert 5120 <= pf1_attn <= 9216 and pf1_attn % 1024 == 0, pf1_attn

    for rk in ranks:
        dr = d0 if rk == 0 else d1
        (dr / "ane").mkdir(parents=True, exist_ok=True)
        pkg_name = f"tp0_ffn4k_L{l0:02d}-{l1-1:02d}.aimodel" if rk == 0 else f"tp1_ffn5k_L{l0:02d}-{l1-1:02d}.aimodel"
        pkg_path = dr / "ane" / pkg_name
        meta_path = dr / f"chunk_{chunk_idx}.json"
        if pkg_path.exists() and meta_path.exists():
            print(f"[chunk {chunk_idx} tp{rk} L{l0:02d}-{l1-1:02d}] already exists -> skipping", flush=True)
            continue

        base_b0 = 0 if rk == 0 else 8192
        dec_ch = ANE0_CH if rk == 0 else ANE1_CH
        rank_half = 8192 if rk == 0 else 9216
        pf_ch_gdn = pf_ane0 if rk == 0 else pf_ane1
        pf_ch_attn = pf0_attn if rk == 0 else pf1_attn
        need_dec = any(e in ents for e in ("t8", "t16", "t64"))
        need_pf = any(e in ents for e in ("pf64", "pf64_2", "pf128"))

        B.KNOWN_LUTS.clear()
        e_list = []
        m_layers = []
        for i in range(l0, l1):
            kind = "gdn" if lt[i] == "linear_attention" else "attn"
            pf_ch = pf_ch_attn if kind == "attn" else pf_ch_gdn
            W = B.layer_arrays(ck, i)
            if not ane_only:
                m_layers.append(export_gpu_layer(W, i, kind, dr, rk, (base_b0 + dec_ch, base_b0 + rank_half)))
            else:
                m_layers.append({"layer": i, "kind": kind, "rank": rk, "ffn_gpu_bounds": [base_b0 + dec_ch, base_b0 + rank_half],
                                 "pf_ane_ch": pf_ch if need_pf else dec_ch, "pf_gpu_ch": (rank_half - pf_ch) if need_pf else (rank_half - dec_ch)})

            m_dec = None
            if need_dec:
                m_dec = HalfFFN(W, i, base_b0, base_b0 + dec_ch, 8).eval().to(torch.float16)
                if "t8" in ents:
                    e_list.append((f"ffn_L{i}_T8", m_dec, ["x"], ["y"]))
                if "t16" in ents:
                    e_list.append((f"ffn_L{i}_T16", WrapT(m_dec, 16).eval(), ["x"], ["y"]))
                if "t64" in ents:
                    e_list.append((f"ffn_L{i}_T64", WrapT(m_dec, 64).eval(), ["x"], ["y"]))

            if need_pf:
                if pf_split and m_dec is not None and pf_ch > dec_ch:
                    # Optional shared-weight 2-block form (m_lo + m_hi)
                    m_hi = HalfFFN(W, i, base_b0 + dec_ch, base_b0 + pf_ch, 64).eval().to(torch.float16)
                    m_pf64 = FullHalfFFN(m_dec, m_hi, 64).eval()
                    if "pf64" in ents:
                        e_list.append((f"ffn_pf_L{i}_T64", m_pf64, ["x"], ["y"]))
                    if "pf128" in ents:
                        e_list.append((f"ffn_pf_L{i}_T128", WrapFullT(m_pf64, 128).eval(), ["x"], ["y"]))
                else:
                    pf_chunks = pf_chunks0 if rk == 0 else pf_chunks1
                    if wl3a8:
                        m_pf = HalfFFNWL3A8(W, i, base_b0, base_b0 + pf_ch, 64).eval().to(torch.float16)
                    elif pf_chunks and len(pf_chunks) > 1 and sum(pf_chunks) == pf_ch:
                        m_pf = ChunkedHalfFFN(W, i, base_b0, pf_chunks, 64).eval().to(torch.float16)
                    else:
                        # Default: SINGLE fused HalfFFN(base_b0, base_b0 + pf_ch, T=64) -- ONE g/u/d + ONE lgb/lub/lda!
                        m_pf = HalfFFN(W, i, base_b0, base_b0 + pf_ch, 64).eval().to(torch.float16)
                    if "pf64" in ents:
                        e_list.append((f"ffn_pf_L{i}_T64", m_pf, ["x"], ["y"]))
                    if "pf64_2" in ents:
                        e_list.append((f"ffn2_pf_L{i}_T64", HalfFFN2(m_pf).eval(), ["xa", "xb"], ["ya", "yb"]))
                    if "pf128" in ents:
                        e_list.append((f"ffn_pf_L{i}_T128", WrapT(m_pf, 128).eval(), ["x"], ["y"]))
            del W
            gc.collect()

        mb = B.save_program(e_list, pkg_path)
        del e_list
        B.KNOWN_LUTS.clear()
        gc.collect()

        meta = {
            "chunk": chunk_idx, "l0": l0, "l1": l1, "ane_pkg": pkg_path.name,
            "ane_mb": round(mb, 1), "t_entries": ents,
            "pf_ane_ch": pf_ch_gdn if need_pf else dec_ch,
            "pf_gpu_ch": (rank_half - pf_ch_gdn) if need_pf else (rank_half - dec_ch),
            "pf_ane_ch_attn": pf_ch_attn if need_pf else dec_ch,
            "pf_gpu_ch_attn": (rank_half - pf_ch_attn) if need_pf else (rank_half - dec_ch),
            "pf_fused": (not pf_split),
            "layers": m_layers,
        }
        meta_path.write_text(json.dumps(meta, indent=2))
        print(f"[chunk {chunk_idx} tp{rk} L{l0:02d}-{l1-1:02d}] DONE in {time.time()-t0:.1f}s "
              f"(entries={ents} gdn={meta['pf_ane_ch']//1024}K+{meta['pf_gpu_ch']//1024}K attn={meta['pf_ane_ch_attn']//1024}K+{meta['pf_gpu_ch_attn']//1024}K): {mb:.1f}MB", flush=True)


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


def finalize(out: Path, rank_only: int | None = None):
    ranks = [rank_only] if rank_only in (0, 1) else [0, 1]
    for rk in ranks:
        rd = out / f"tp{rk}"
        chunks = [json.loads((rd / f"chunk_{c}.json").read_text()) for c in range(8) if (rd / f"chunk_{c}.json").exists()]
        if not chunks:
            continue
        c0 = chunks[0]
        man = {
            "format": "arch3a_tp2_sa_4k_64l",
            "rank": rk,
            "n_layers": len(chunks) * 8,
            "hid": HID,
            "inter": INTER,
            "vocab": VOCAB,
            "vocab_range": [0, V_HALF] if rk == 0 else [V_HALF, VOCAB],
            "ane_ch": ANE0_CH if rk == 0 else ANE1_CH,
            "gpu_ch": 4096,
            "pf_ane_ch": c0.get("pf_ane_ch", ANE0_CH if rk == 0 else ANE1_CH),
            "pf_gpu_ch": c0.get("pf_gpu_ch", 4096),
            "pf_ane_ch_attn": c0.get("pf_ane_ch_attn", c0.get("pf_ane_ch", ANE0_CH if rk == 0 else ANE1_CH)),
            "pf_gpu_ch_attn": c0.get("pf_gpu_ch_attn", c0.get("pf_gpu_ch", 4096)),
            "taps": TAPS,
            "head_pkg": f"ane/head_tp{rk}_half.aimodel",
            "chunks": chunks,
        }
        (rd / "manifest.json").write_text(json.dumps(man, indent=2))
        print(f"[finalize tp{rk}] wrote {rd / 'manifest.json'} ({len(chunks)} chunks, pf={man['pf_ane_ch']//1024}K+{man['pf_gpu_ch']//1024}K)", flush=True)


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


def link_existing_assets(out: Path, src: Path, rank_only: int | None = None):
    """Reuse unchanged gpu/ weights and head_tp{0,1}_half.aimodel via symlinks (zero duplicate disk space)."""
    ranks = [rank_only] if rank_only in (0, 1) else [0, 1]
    for rk in ranks:
        dst_rk = out / f"tp{rk}"
        # Support both src/tp{rk} (parent dir) AND src directly (e.g. /Users/anemll/tp2deploy/tp0 on m6!)
        src_rk = (src / f"tp{rk}") if (src / f"tp{rk}").exists() else src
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
    ap.add_argument("--rank", type=int, choices=[0, 1], default=None, help="Export only rank 0 or rank 1 (for parallel per-Mac export)")
    ap.add_argument("--entries", default=None, help="Comma-separated ANE entries to export: subset of t8,t16,t64,pf64,pf128 (e.g. pf64 or t8,pf64)")
    ap.add_argument("--pf-ane0", type=int, default=8192, help="Rank 0 prefill ANE FFN channels for GDN layers (4096..8192, step 1024)")
    ap.add_argument("--pf-ane1", type=int, default=9216, help="Rank 1 prefill ANE FFN channels for GDN layers (5120..9216, step 1024)")
    ap.add_argument("--pf-ane0-attn", type=int, default=None, help="Rank 0 prefill ANE FFN channels for Attention layers (defaults to --pf-ane0)")
    ap.add_argument("--pf-ane1-attn", type=int, default=None, help="Rank 1 prefill ANE FFN channels for Attention layers (defaults to --pf-ane1)")
    ap.add_argument("--pf-chunks0", default=None, help="Optional comma-separated chunk sizes for Rank 0 pf64 (e.g. 4096,4096)")
    ap.add_argument("--pf-chunks1", default=None, help="Optional comma-separated chunk sizes for Rank 1 pf64 (e.g. 8192,1024 or 5120,4096)")
    ap.add_argument("--pf-split", action="store_true", help="Use shared m_lo+m_hi 2-block graph for pf64 instead of single fused HalfFFN")
    ap.add_argument("--wl3a8", action="store_true", help="Use WL3A8 INT8xINT8 ANE FFN for prefill entries (~15%% faster ANE)")
    ap.add_argument("--head", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--fix-gpu-l24", action="store_true")
    ap.add_argument("--with-t64", action="store_true", help="Also export shared-weight ffn_L{i}_T64 entries for Option B prefill")
    ap.add_argument("--with-pf128-full", action="store_true", help="Also export full-half-FFN (8K/9K) ffn_pf_L{i}_T128 + T64 entries")
    ap.add_argument("--ane-only", action="store_true", help="Export only ANE FFN .aimodel packages (reuse existing gpu/ weights)")
    ap.add_argument("--link-from", default=None, help="Symlink unchanged gpu/ and head_tp{0,1}_half.aimodel from an existing model64 or tp0/tp1 dir")
    a = ap.parse_args()
    out = Path(os.path.expanduser(a.out))
    if a.link_from:
        link_existing_assets(out, Path(os.path.expanduser(a.link_from)), rank_only=a.rank)
    if a.fix_gpu_l24:
        fix_gpu_l24_63(out)
    if a.chunk is not None:
        pc0 = [int(x) for x in a.pf_chunks0.split(",") if x.strip()] if a.pf_chunks0 else None
        pc1 = [int(x) for x in a.pf_chunks1.split(",") if x.strip()] if a.pf_chunks1 else None
        export_chunk(out, a.chunk, with_t64=a.with_t64, with_pf128_full=a.with_pf128_full, ane_only=a.ane_only,
                     rank_only=a.rank, entries_csv=a.entries, pf_ane0=a.pf_ane0, pf_ane1=a.pf_ane1, pf_split=a.pf_split,
                     pf_chunks0=pc0, pf_chunks1=pc1, pf_ane0_attn=a.pf_ane0_attn, pf_ane1_attn=a.pf_ane1_attn,
                     wl3a8=a.wl3a8)
    if a.head:
        export_heads(out)
    if a.finalize:
        finalize(out, rank_only=a.rank)


if __name__ == "__main__":
    main()
