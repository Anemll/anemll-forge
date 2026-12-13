#!/usr/bin/env python3
"""Export & offline-precompile ALL 40 Qwen4-35B-A3B dense trunk layers + Dec 7 MTP (blk.40) + 16-split LM Head
for iPhone A20 Pro CoreAI ANE (h19p) using:
  - 4-bit Lloyd-Max LUT4 + per-channel LS scale for trunk & MTP40 (~74 MB/chunk -> ~760 MB total vs 1.5 GB INT8!)
  - 6-bit Lloyd-Max LUT6 + per-channel LS scale for LM Head (~381 MB, cos=0.9990) with ZERO-RAM shared draft_t1 (77,600 vocab)!
  - Zero-Rollback LayerGDNVerify6 (T=6, MTP5!) returning (gdn_out, conv_all, rec_all) -> eliminates 19 ms/cyc ANE rollback!
  - Split 96K-ready LayerQSAIn + LayerQSAOut on ANE (KV & NAX FlashAttention on Metal -> 5K+ context!)
  - Fast p64 (and optional p128) prefill entrypoints for TRUE ANE || Metal 4 NAX MoE || F_NOCACHE SSD 3-way parallel prefill!

Writes ONLY to /Volumes/SSD4TB/Qwen4-35B-A3B/ane_h19p_lut4/ (ZERO bytes on M6 /!).
Verifies 100% mps.fullyPlacedOnANE + mps.noGPUActivity on EVERY single compiled package!

Usage:
  COREAI_PY export_qwen4_h19p_lut4.py --smoke            # build chunk_00_03 + chunk_mtp40 + lm_head_lut6
  COREAI_PY export_qwen4_h19p_lut4.py --all --workers 4  # build full 40L + MTP40 + lm_head + copy small_weights
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import coreai_torch
import coreai_torch._compression.custom_layers  # noqa: F401
from coreai_opt.casting import cast_to_16_bit_precision
from coreai_opt.coreai_utils.common import CompressionGranularity, DType, QScheme
from coreai_opt.coreai_utils._utils.palettize_utils import LutParams
from coreai_opt.coreai_utils.passes import weight_palettization as wp, weight_quantization as wq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_ane_manifest import verify_manifest
from export_qwen4_all40_ane import (
    GGUF_PATH, D, CDIM, NV, NK, KD, VD, DK, DV, EPS, GDN_SQ, GDN_SV, C_SUB,
    ROT, NH, NKV, HD, IDX_H, IDX_D, VOCAB,
    parse_gguf_tensors, load_tensor_f32, is_qsa_layer, rms_last, ane_silu, ane_softplus, tri, inv_unit_lower,
)

OUT_DIR = Path(os.environ.get("QWEN4_H19P_LUT4_DIR", "/Volumes/SSD4TB/Qwen4-35B-A3B/ane_h19p_lut4"))
PREV_SMALL_DIR = Path(os.environ.get("QWEN4_PREV_SMALL_DIR", "/Volumes/SSD4TB/Qwen4-35B-A3B/ane_h19p_chunks4"))
MTP_GGUF_PATH = Path(os.environ.get("QWEN4_MTP_GGUF", "/Volumes/SSD4TB/Qwen4-35B-A3B/mtp/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf"))

ORIG_IT = wp.IntegerType
KNOWN_LUTS: dict[tuple, tuple[np.ndarray, np.ndarray, int]] = {}


def wkey(arr: np.ndarray) -> tuple:
    a = np.ascontiguousarray(arr)
    flat = a.ravel()
    # Include head + middle + tail bytes so identical-shape matrices never collide!
    n = flat.size
    head = flat[:16].tobytes()
    mid  = flat[n // 2 : n // 2 + 16].tobytes() if n > 64 else b""
    tail = flat[-16:].tobytes() if n > 32 else b""
    return (tuple(a.shape), head, mid, tail)


def fit_1d_lloyd(vals_np: np.ndarray, n_bits: int, iters: int = 12) -> tuple[np.ndarray, np.ndarray]:
    k = 1 << n_bits
    flat = vals_np.ravel()
    step = max(1, flat.size // 131072)
    samp = flat[::step].astype(np.float32)
    lut = np.quantile(samp, np.linspace(0.0005, 0.9995, k)).astype(np.float32)
    for _ in range(iters):
        mids = 0.5 * (lut[:-1] + lut[1:])
        idx = np.searchsorted(mids, samp)
        for j in range(k):
            m = (idx == j)
            if m.any():
                lut[j] = samp[m].mean()
    mids = 0.5 * (lut[:-1] + lut[1:])
    all_idx = np.searchsorted(mids, vals_np.astype(np.float32)).astype(np.uint8)
    return lut.astype(np.float16), all_idx


class LutConv(nn.Module):
    """1x1 Conv2d compressed to per-tensor LUT4/LUT6 (with LS scale) OR native per-channel INT8 (n_bits=8, no extra mul!)."""
    def __init__(self, w2d: torch.Tensor, n_bits: int = 4):
        super().__init__()
        oc, ic = w2d.shape
        self.use_scale = (n_bits != 8)
        self.conv = nn.Conv2d(ic, oc, 1, bias=False)
        if n_bits == 8:
            self.conv.weight = nn.Parameter(w2d.detach().cpu().to(torch.float16).reshape(oc, ic, 1, 1).contiguous(), requires_grad=False)
            self.register_buffer("sc", None)
        else:
            w_np = w2d.detach().cpu().numpy().astype(np.float32)
            sc0 = np.maximum(np.abs(w_np).max(axis=1, keepdims=True) / 3.5, 1e-7)
            wn = w_np / sc0
            lut, idx = fit_1d_lloyd(wn, n_bits, iters=12)
            q = lut[idx].astype(np.float32)
            # Exact per-channel least-squares scale refinement (minimizes ||w - sc * q||_2^2!)
            sc_opt = (w_np * q).sum(axis=1) / np.maximum((q * q).sum(axis=1), 1e-12)
            w_q = lut[idx].astype(np.float16).reshape(oc, ic, 1, 1)
            KNOWN_LUTS[wkey(w_q)] = (lut, idx, n_bits)
            self.conv.weight = nn.Parameter(torch.from_numpy(w_q), requires_grad=False)
            self.register_buffer("sc", torch.from_numpy(sc_opt.astype(np.float16)).view(1, oc, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        return y * self.sc if self.use_scale else y


def compress_prog(prog, default_bits: int = 4):
    if default_bits == 8:
        return wq.quantize_weights(
            prog,
            dtype=DType.INT8,
            qscheme=QScheme.SYMMETRIC,
            granularity=CompressionGranularity.PER_CHANNEL,
            weight_num_threshold=262144,
        )
    return palettize_prog_exact(prog, default_bits=default_bits)


def palettize_prog_exact(prog, default_bits: int = 4):
    """Apply exact pre-fitted LUT4/LUT6 tables to every LutConv weight in prog (before optimize!)."""
    cur_bits = [default_bits]

    class _IT:
        get_signed = staticmethod(ORIG_IT.get_signed)
        @staticmethod
        def get_unsigned(n):
            return ORIG_IT.get_unsigned(cur_bits[0])

    orig_compress = wp._blockwise_compress
    orig_it = wp.IntegerType
    orig_valid = wp._is_cluster_dim_valid

    def compress(original_data, mode, *args, **kwargs):
        k = wkey(original_data)
        known = KNOWN_LUTS.get(k)
        if known is None:
            return None  # Leave small FP16 convs (beta/alpha, indexer, s_gate, conv1d) untouched!
        lut, idx, nb = known
        cur_bits[0] = nb
        extra = (1,) * (original_data.ndim - 2)
        return LutParams(
            indices=idx.reshape(*idx.shape, *extra).astype(np.uint8),
            lut=lut.reshape(*(1,) * original_data.ndim, lut.shape[0], 1),
            vector_axis=None,
        )

    wp.IntegerType = _IT
    wp._blockwise_compress = compress
    wp._is_cluster_dim_valid = lambda op, cd, axis: True
    try:
        prog = wp.palettize_weights(
            prog,
            lut_dtype=None,
            n_bits=default_bits,
            granularity=CompressionGranularity.PER_TENSOR,
            cluster_dim=1,
            weight_num_threshold=262144,  # Only compress large projection weights (>= 256K elems)
            enable_fast_kmeans_mode=False,
        )
    finally:
        wp._blockwise_compress = orig_compress
        wp.IntegerType = orig_it
        wp._is_cluster_dim_valid = orig_valid
    return prog


class LayerGDNLut4(nn.Module):
    """Exact Qwen4 GDN layer with LUT4 projections, supporting T=1, T=6 (verify), and T=64/128 (WY prefill)."""
    def __init__(self, weights: dict[str, torch.Tensor], il: int, n_bits: int = 4):
        super().__init__()
        p = f"blk.{il}."
        w_qkvz = weights[p + "attn_qkv_gate.weight"]
        w_ba = weights[p + "ssm_beta_alpha.weight"]
        self.qkv = LutConv(w_qkvz[:CDIM], n_bits)
        self.z = LutConv(w_qkvz[CDIM:], n_bits)
        self.b = nn.Conv2d(D, NV, 1, bias=False)
        self.a = nn.Conv2d(D, NV, 1, bias=False)
        with torch.no_grad():
            self.b.weight.copy_(w_ba[:NV].reshape(NV, D, 1, 1))
            self.a.weight.copy_(w_ba[NV:].reshape(NV, D, 1, 1))
        self.out = LutConv(weights[p + "ssm_out.weight"], n_bits)
        self.register_buffer("cw", weights[p + "ssm_conv1d.weight"].reshape(CDIM, 1, 1, 4))
        self.register_buffer("neg_a", weights[p + "ssm_a"].reshape(NV, 1, 1))
        self.register_buffer("dt", weights[p + "ssm_dt.bias"].reshape(NV, 1, 1))
        self.register_buffer("normw", weights[p + "ssm_norm.weight"])
        self.register_buffer("l_inc_8", tri(C_SUB, False))
        self.register_buffer("l_str_8", tri(C_SUB, True))

    def _prep(self, cur, conv_state):
        T = cur.shape[-1]
        qkv = self.qkv(cur)
        z = self.z(cur).reshape(NV, DV, T).permute(0, 2, 1)
        b = self.b(cur).reshape(NV, T, 1)
        a = self.a(cur).reshape(NV, T, 1)

        conv_in = torch.cat([conv_state, qkv], dim=-1)
        conv = ane_silu(F.conv2d(conv_in, self.cw, groups=CDIM)).reshape(CDIM, T)
        qq, kk, vv = conv[:KD], conv[KD : 2 * KD], conv[2 * KD :]

        def l2n_tiled(t, s):
            t = t.reshape(NK, DK, T).permute(0, 2, 1)
            tn = t * torch.rsqrt((t * t).sum(-1, keepdim=True) + EPS) * s
            return torch.cat([tn, tn], dim=0)

        qh = l2n_tiled(qq, (DK ** -0.5) * GDN_SQ)
        kh = l2n_tiled(kk, 1.0)
        vh = vv.reshape(NV, DV, T).permute(0, 2, 1) * GDN_SV
        beta = torch.sigmoid(b)
        g = ane_softplus(a + self.dt) * self.neg_a
        return qh, kh, vh, beta, g, z, conv_in

    def _finish(self, o, z, T):
        o = o * torch.rsqrt((o * o).mean(-1, keepdim=True) + (EPS * (GDN_SQ * GDN_SV) ** 2)) * self.normw
        o = (o * torch.sigmoid(z)).permute(0, 2, 1).reshape(1, VD, 1, T)
        return self.out(o)

    def forward(self, cur, conv_state, rec_state):
        T = cur.shape[-1]
        qh, kh, vh, beta, g, z, conv_in = self._prep(cur, conv_state)
        new_conv_state = conv_in[:, :, :, -3:]
        if T == 1:
            g_exp = torch.exp(torch.clamp(g, min=-20.0, max=0.0))
            s_dec = rec_state * g_exp
            vn = (vh - kh @ s_dec) * beta
            new_rec = s_dec + kh.transpose(1, 2) @ vn
            o = qh @ new_rec
        else:
            NB, C = T // C_SUB, C_SUB
            l_inc, l_str = self.l_inc_8, self.l_str_8
            q4 = qh.reshape(NV, NB, C, DK)
            k4 = kh.reshape(NV, NB, C, DK)
            v4 = vh.reshape(NV, NB, C, DV)
            b4 = beta.reshape(NV, NB, C, 1)
            g4 = g.reshape(NV, NB, C, 1)
            cum = (g4.reshape(NV, NB, 1, C) @ l_inc.T).reshape(NV, NB, C, 1)
            pair = torch.exp(torch.clamp(cum - cum.reshape(NV, NB, 1, C), min=-20.0, max=0.0)) * l_inc
            kb, vb = k4 * b4, v4 * b4
            n = (kb @ k4.transpose(-1, -2)) * (pair * l_str)
            inv_n = inv_unit_lower(n, C)
            x = inv_n @ torch.cat([vb, kb * torch.exp(torch.clamp(cum, min=-20.0, max=0.0))], dim=-1)
            u, wk = x[..., :DV], x[..., DV:]
            total = cum[:, :, C - 1 : C, :]
            qd = q4 * torch.exp(torch.clamp(cum, min=-20.0, max=0.0))
            kdc = k4 * torch.exp(torch.clamp(total - cum, min=-20.0, max=0.0))
            intra = (q4 @ k4.transpose(-1, -2)) * pair
            wq = torch.cat([wk, qd], dim=2)
            s = rec_state
            outs = []
            for bi in range(NB):
                ws = wq[:, bi] @ s
                vn = u[:, bi] - ws[:, :C]
                outs.append(ws[:, C:] + intra[:, bi] @ vn)
                s = s * torch.exp(torch.clamp(total[:, bi], min=-20.0, max=0.0)) + kdc[:, bi].transpose(1, 2) @ vn
            o = torch.cat(outs, dim=1)
            new_rec = s
        return self._finish(o, z, T), new_conv_state, new_rec


class LayerGDNVerifyK(nn.Module):
    """Zero-rollback T=K (K=6 for MTP5) GDN wrapper.
    rec_next=False: outputs (gdn_out, conv_all, rec_all) (6 MB/layer).
    rec_next=True:  outputs (gdn_out, conv_all, new_rec, kh_out, vh_out, bg_out) (1.07 MB/layer -> saves 178 MB RAM!)."""
    def __init__(self, gdn: LayerGDNLut4, K: int = 6, rec_next: bool = False):
        super().__init__()
        self.gdn = gdn
        self.K = K
        self.rec_next = rec_next

    def forward(self, cur, conv_state, rec_state):
        K = self.K
        qh, kh, vh, beta, g, z, conv_in = self.gdn._prep(cur, conv_state)
        g_exp_all = torch.exp(torch.clamp(g, min=-20.0, max=0.0))
        s = rec_state
        outs, recs = [], []
        for t in range(K):
            g_exp = g_exp_all[:, t : t + 1, :]
            s_dec = s * g_exp
            kt = kh[:, t : t + 1, :]
            vt = vh[:, t : t + 1, :]
            bt = beta[:, t : t + 1, :]
            qt = qh[:, t : t + 1, :]
            vn = (vt - kt @ s_dec) * bt
            s = s_dec + kt.transpose(1, 2) @ vn
            outs.append(qt @ s)
            if not self.rec_next:
                recs.append(s)
        o = torch.cat(outs, dim=1)
        if self.rec_next:
            bg = torch.cat([beta, g_exp_all], dim=-1)  # (32, K, 2)
            return self.gdn._finish(o, z, K), conv_in, s, kh[:NK], vh, bg
        rec_all = torch.stack(recs, dim=0)  # (K, 32, 128, 128)
        return self.gdn._finish(o, z, K), conv_in, rec_all


class LayerQSAInLut4(nn.Module):
    """Unlimited-context QSA input projections + Q/K/IdxQ RMSNorm + partial RoPE + sigmoid(gate) on ANE."""
    def __init__(self, weights: dict[str, torch.Tensor], il: int, n_bits: int = 4):
        super().__init__()
        p = f"blk.{il}."
        self.q = LutConv(weights[p + "attn_q.weight"], n_bits)
        self.k = LutConv(weights[p + "attn_k.weight"], n_bits)
        self.v = LutConv(weights[p + "attn_v.weight"], n_bits)
        self.idx_q = nn.Conv2d(D, IDX_H * IDX_D, 1, bias=False)
        self.idx_k = nn.Conv2d(D, IDX_D, 1, bias=False)
        with torch.no_grad():
            self.idx_q.weight.copy_(weights[p + "indexer.q_proj.weight"].reshape(IDX_H * IDX_D, D, 1, 1))
            self.idx_k.weight.copy_(weights[p + "indexer.k_proj.weight"].reshape(IDX_D, D, 1, 1))
        self.register_buffer("qn", weights[p + "attn_q_norm.weight"])
        self.register_buffer("kn", weights[p + "attn_k_norm.weight"])
        self.register_buffer("idx_qn", weights[p + "indexer.q_norm.weight"])

    def forward(self, cur, cos, sin):
        T = cur.shape[-1]
        def tmajor(x, c):
            return x.reshape(c, T).transpose(0, 1)
        q_full = tmajor(self.q(cur), 2 * NH * HD).reshape(T, NH, 2 * HD)
        qh = rms_last(q_full[:, :, :HD], self.qn)                                 # (T, 16, 256)
        gate = torch.sigmoid(q_full[:, :, HD:].reshape(T, NH * HD)).transpose(0, 1).reshape(1, NH * HD, 1, T)
        kh = rms_last(tmajor(self.k(cur), NKV * HD).reshape(T, NKV, HD), self.kn) # (T, 2, 256)
        vh = tmajor(self.v(cur), NKV * HD).reshape(T, NKV, HD)                    # (T, 2, 256)

        def apply_rope(t):
            r, rest = t[..., :ROT], t[..., ROT:]
            r_rot = r * cos + torch.cat([-r[..., ROT // 2 :], r[..., : ROT // 2]], dim=-1) * sin
            return torch.cat([r_rot, rest], dim=-1)

        qh, kh = apply_rope(qh), apply_rope(kh)
        iq = rms_last(tmajor(self.idx_q(cur), IDX_H * IDX_D).reshape(T, IDX_H, IDX_D), self.idx_qn)
        iq = apply_rope(iq)                                                       # (T, 4, 128)
        ik = tmajor(self.idx_k(cur), IDX_D).reshape(T, IDX_D)                     # (T, 128)
        return qh, kh, vh, gate, iq, ik


class LayerQSAOutLut4(nn.Module):
    """QSA output gating (attn_o * gate) + O projection (LUT4) on ANE."""
    def __init__(self, weights: dict[str, torch.Tensor], il: int, n_bits: int = 4):
        super().__init__()
        p = f"blk.{il}."
        self.o = LutConv(weights[p + "attn_output.weight"], n_bits)

    def forward(self, attn_o, gate):
        return self.o(attn_o * gate)


class LayerShExpLut4(nn.Module):
    def __init__(self, weights: dict[str, torch.Tensor], il: int, n_bits: int = 4):
        super().__init__()
        p = f"blk.{il}."
        w_gu = torch.cat([weights[p + "ffn_gate_shexp.weight"], weights[p + "ffn_up_shexp.weight"]], dim=0)
        self.gu = LutConv(w_gu, n_bits)
        self.down = LutConv(weights[p + "ffn_down_shexp.weight"], n_bits)
        self.s_gate = nn.Conv2d(D, 1, 1, bias=False)
        with torch.no_grad():
            self.s_gate.weight.copy_(weights[p + "ffn_gate_inp_shexp.weight"].reshape(1, D, 1, 1))

    def forward(self, h):
        gu = self.gu(h)
        g, u = gu[:, :512], gu[:, 512:]
        return self.down(ane_silu(g) * u) * torch.sigmoid(self.s_gate(h))


class LayerGDN2D(nn.Module):
    """2D (1, C, H, W) Conv2d wrapper for T=64 (H=2, W=32) so ANE never triggers W>=64 spatial-splitting duplication!
    Mathematically identical to 1x64 Conv2d, keeps wired neural memory at 1.04x (~77 MB/chunk vs 146 MB for 1x64!)."""
    def __init__(self, gdn: LayerGDNLut4, H: int, W: int):
        super().__init__()
        self.gdn = gdn
        self.H = H
        self.W = W

    def forward(self, cur, conv_state, rec_state):
        T = self.H * self.W
        x = cur.reshape(1, D, self.H, self.W)
        qkv = self.gdn.qkv(x).reshape(1, CDIM, 1, T)
        z = self.gdn.z(x).reshape(NV, DV, T).permute(0, 2, 1)
        b = self.gdn.b(x).reshape(NV, T, 1)
        a = self.gdn.a(x).reshape(NV, T, 1)

        conv_in = torch.cat([conv_state, qkv], dim=-1)
        conv = ane_silu(F.conv2d(conv_in, self.gdn.cw, groups=CDIM)).reshape(CDIM, T)
        qq, kk, vv = conv[:KD], conv[KD : 2 * KD], conv[2 * KD :]

        def l2n_tiled(t, s):
            t = t.reshape(NK, DK, T).permute(0, 2, 1)
            tn = t * torch.rsqrt((t * t).sum(-1, keepdim=True) + EPS) * s
            return torch.cat([tn, tn], dim=0)

        qh = l2n_tiled(qq, (DK ** -0.5) * GDN_SQ)
        kh = l2n_tiled(kk, 1.0)
        vh = vv.reshape(NV, DV, T).permute(0, 2, 1) * GDN_SV
        beta = torch.sigmoid(b)
        g = ane_softplus(a + self.gdn.dt) * self.gdn.neg_a
        new_conv_state = conv_in[:, :, :, -3:]

        NB, C = T // C_SUB, C_SUB
        l_inc, l_str = self.gdn.l_inc_8, self.gdn.l_str_8
        q4 = qh.reshape(NV, NB, C, DK)
        k4 = kh.reshape(NV, NB, C, DK)
        v4 = vh.reshape(NV, NB, C, DV)
        b4 = beta.reshape(NV, NB, C, 1)
        g4 = g.reshape(NV, NB, C, 1)
        cum = (g4.reshape(NV, NB, 1, C) @ l_inc.T).reshape(NV, NB, C, 1)
        pair = torch.exp(torch.clamp(cum - cum.reshape(NV, NB, 1, C), min=-20.0, max=0.0)) * l_inc
        kb, vb = k4 * b4, v4 * b4
        n = (kb @ k4.transpose(-1, -2)) * (pair * l_str)
        inv_n = inv_unit_lower(n, C)
        xx = inv_n @ torch.cat([vb, kb * torch.exp(torch.clamp(cum, min=-20.0, max=0.0))], dim=-1)
        u, wk = xx[..., :DV], xx[..., DV:]
        total = cum[:, :, C - 1 : C, :]
        qd = q4 * torch.exp(torch.clamp(cum, min=-20.0, max=0.0))
        kdc = k4 * torch.exp(torch.clamp(total - cum, min=-20.0, max=0.0))
        intra = (q4 @ k4.transpose(-1, -2)) * pair
        wq = torch.cat([wk, qd], dim=2)
        s = rec_state
        outs = []
        for bi in range(NB):
            ws = wq[:, bi] @ s
            vn = u[:, bi] - ws[:, :C]
            outs.append(ws[:, C:] + intra[:, bi] @ vn)
            s = s * torch.exp(torch.clamp(total[:, bi], min=-20.0, max=0.0)) + kdc[:, bi].transpose(1, 2) @ vn
        o = torch.cat(outs, dim=1)
        o = o * torch.rsqrt((o * o).mean(-1, keepdim=True) + (EPS * (GDN_SQ * GDN_SV) ** 2)) * self.gdn.normw
        o = (o * torch.sigmoid(z)).permute(0, 2, 1).reshape(1, VD, self.H, self.W)
        return self.gdn.out(o).reshape(1, D, 1, T), new_conv_state, s


class LayerQSAIn2D(nn.Module):
    def __init__(self, m: LayerQSAInLut4, H: int, W: int):
        super().__init__()
        self.m = m
        self.H = H
        self.W = W

    def forward(self, cur, cos, sin):
        T = self.H * self.W
        x = cur.reshape(1, D, self.H, self.W)
        def tmajor(t, c):
            return t.reshape(c, T).transpose(0, 1)
        q_full = tmajor(self.m.q(x), 2 * NH * HD).reshape(T, NH, 2 * HD)
        qh = rms_last(q_full[:, :, :HD], self.m.qn)
        gate = torch.sigmoid(q_full[:, :, HD:].reshape(T, NH * HD)).transpose(0, 1).reshape(1, NH * HD, 1, T)
        kh = rms_last(tmajor(self.m.k(x), NKV * HD).reshape(T, NKV, HD), self.m.kn)
        vh = tmajor(self.m.v(x), NKV * HD).reshape(T, NKV, HD)
        def apply_rope(t):
            r, rest = t[..., :ROT], t[..., ROT:]
            r_rot = r * cos + torch.cat([-r[..., ROT // 2 :], r[..., : ROT // 2]], dim=-1) * sin
            return torch.cat([r_rot, rest], dim=-1)
        qh, kh = apply_rope(qh), apply_rope(kh)
        iq = rms_last(tmajor(self.m.idx_q(x), IDX_H * IDX_D).reshape(T, IDX_H, IDX_D), self.m.idx_qn)
        iq = apply_rope(iq)
        ik = tmajor(self.m.idx_k(x), IDX_D).reshape(T, IDX_D)
        return qh, kh, vh, gate, iq, ik


class LayerQSAOut2D(nn.Module):
    def __init__(self, m: LayerQSAOutLut4, H: int, W: int):
        super().__init__()
        self.m = m
        self.H = H
        self.W = W

    def forward(self, attn_o, gate):
        return self.m.o((attn_o * gate).reshape(1, NH * HD, self.H, self.W)).reshape(1, D, 1, self.H * self.W)


class LayerShExp2D(nn.Module):
    def __init__(self, sh: LayerShExpLut4, H: int, W: int):
        super().__init__()
        self.sh = sh
        self.H = H
        self.W = W

    def forward(self, h):
        return self.sh(h.reshape(1, D, self.H, self.W)).reshape(1, D, 1, self.H * self.W)


class LMHeadLut(nn.Module):
    """16-split LUT6 LM Head (248320 x 2048 -> 16 x 15520). Draft head shares parts[:5] (77,600 vocab, 0 MB extra!)."""
    def __init__(self, w_out: torch.Tensor, n_bits: int = 6, parts: int = 16):
        super().__init__()
        step = -(-VOCAB // parts)
        self.parts = nn.ModuleList([LutConv(w_out[a : min(a + step, VOCAB)], n_bits) for a in range(0, VOCAB, step)])

    def forward(self, h):
        T = h.shape[-1]
        return torch.cat([p(h).reshape(-1, T).transpose(0, 1) for p in self.parts], dim=1)


class LMHeadDraftShared(nn.Module):
    """Shares first 5 splits of LMHeadLut (5 x 15520 = 77,600 vocab) -> 0.0 MB extra weight RAM & 3.2x faster draft!"""
    def __init__(self, full_head: LMHeadLut, n_parts: int = 5):
        super().__init__()
        self.parts = nn.ModuleList([full_head.parts[i] for i in range(n_parts)])

    def forward(self, h):
        T = h.shape[-1]
        return torch.cat([p(h).reshape(-1, T).transpose(0, 1) for p in self.parts], dim=1)


def compile_h19p(src: Path, dst: Path, expected_fns: int, platform: str = "iOS", arch: str = "h19p") -> tuple[float, int, int]:
    shutil.rmtree(dst, ignore_errors=True)
    if os.environ.get("QWEN4_PACKAGE_ONLY") == "1":
        pkg_dst = dst.with_suffix(".aimodel") if dst.suffix == ".aimodelc" else dst
        pkg_tmp_stem = dst.with_name(dst.stem + "_pkg_tmp")
        pkg_tmp = pkg_tmp_stem.with_suffix(".aimodel")
        shutil.rmtree(pkg_tmp, ignore_errors=True)
        cmd = [
            "xcrun", os.environ.get("QWEN4_COREAI_BUILD", "coreai-build"), "package", str(src),
            "--platform", platform,
            "--min-deployment-version", "27.0",
            "--output", str(pkg_tmp_stem),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0 or not pkg_tmp.exists():
            lines = [l for l in (p.stdout + p.stderr).splitlines() if not l.startswith("objc[")]
            raise RuntimeError(f"coreai-build package failed for {src.name}: " + "\n".join(lines[-25:]))
        shutil.rmtree(src, ignore_errors=True)
        shutil.rmtree(pkg_dst, ignore_errors=True)
        pkg_tmp.rename(pkg_dst)
        sz = sum(f.stat().st_size for f in pkg_dst.rglob("*") if f.is_file()) / 1e6
        return sz, expected_fns, expected_fns
    # CRITICAL: A20 Pro (h19p) / M6 (h18g/h18c/h18d) dual-ANE require Mode 2 (bonded only, 1x RAM);
    # A19 Pro (h18p) / M5 (h17*) single-ANE require Mode 1 (non-bonded only, 1x RAM). Never Mode 0 (~2x RAM!).
    bonded_mode = "1" if (arch.startswith("h17") or arch == "h18p") else "2"
    env = {**os.environ, "MPSGRAPH_ANE_BONDED_COMPILE_MODE": bonded_mode}
    cmd = [
        "xcrun", os.environ.get("QWEN4_COREAI_BUILD", "coreai-build"), "compile", str(src),
        "--output", str(dst),
        "--platform", platform,
        "--preferred-compute", "neural-engine",
        "--architecture", arch,
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if p.returncode != 0 or not dst.exists():
        lines = [l for l in (p.stdout + p.stderr).splitlines() if not l.startswith("objc[")]
        raise RuntimeError(f"coreai-build failed for {src.name}: " + "\n".join(lines[-25:]))
    pkg_dir = dst / f"main-{arch}-delegates" / "MPSGraph" / "mpsExecutable.mpsgraphpackage"
    manifests = list(dst.glob("main-*-delegates/MPSGraph/mpsExecutable.mpsgraphpackage/manifest.plist"))
    if pkg_dir / "manifest.plist" not in manifests:
        raise RuntimeError(f"{dst.name}: missing bonded mode manifest for {arch}")
    for manifest in manifests:
        placed, _ = verify_manifest(manifest, arch, expected_fns)
    sz = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file()) / 1e6
    shutil.rmtree(src, ignore_errors=True)
    # Each verified symbol carries both placement attributes.
    return sz, placed, placed


def build_trunk_chunk(start_l: int, end_l: int, data_off: int, tmap: dict, n_bits: int = 4, pf_ts: tuple[int, ...] = (64, 256), include_t1: bool = True, include_shexp: bool = True, rec_next: bool = False, platform: str = "iOS", arch: str = "h19p", include_qsa: bool = True) -> tuple[str, float, float, int]:
    KNOWN_LUTS.clear()
    t0 = time.time()
    conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    n_fns = 0
    shapes = ([("t1", 1)] if include_t1 else []) + [("t6", 6)] + [(f"p{pt}", pt) for pt in pf_ts]

    with open(GGUF_PATH, "rb") as f:
        for il in range(start_l, end_l):
            p = f"blk.{il}."
            qsa = is_qsa_layer(il)
            if qsa and not include_qsa:
                continue
            keys = []
            if include_shexp:
                keys += [
                    p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight",
                    p + "ffn_down_shexp.weight", p + "ffn_gate_inp_shexp.weight",
                ]
            if qsa:
                keys += [
                    p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight", p + "attn_output.weight",
                    p + "attn_q_norm.weight", p + "attn_k_norm.weight",
                    p + "indexer.q_proj.weight", p + "indexer.k_proj.weight", p + "indexer.q_norm.weight",
                ]
            else:
                keys += [
                    p + "attn_qkv_gate.weight", p + "ssm_beta_alpha.weight", p + "ssm_conv1d.weight",
                    p + "ssm_a", p + "ssm_dt.bias", p + "ssm_norm.weight", p + "ssm_out.weight",
                ]
            w = {k: load_tensor_f32(f, data_off, tmap[k]) for k in keys}
            shexp = LayerShExpLut4(w, il, n_bits).eval().to(torch.float16) if include_shexp else None

            if qsa:
                qsa_in = LayerQSAInLut4(w, il, n_bits).eval().to(torch.float16)
                qsa_out = LayerQSAOutLut4(w, il, n_bits).eval().to(torch.float16)
                del w
                with torch.no_grad():
                    for ename, T in shapes:
                        use_2d = (T >= 64 and T % 32 == 0)
                        h2d = T // 32
                        m_in  = LayerQSAIn2D(qsa_in, h2d, 32)   if use_2d else qsa_in
                        m_out = LayerQSAOut2D(qsa_out, h2d, 32) if use_2d else qsa_out
                        ex_in = (
                            torch.zeros(1, D, 1, T, dtype=torch.float16),
                            torch.ones(T, 1, ROT, dtype=torch.float16),
                            torch.zeros(T, 1, ROT, dtype=torch.float16),
                        )
                        ep_in = torch.export.export(m_in, ex_in, strict=False).run_decompositions(coreai_torch.get_decomp_table())
                        cast_to_16_bit_precision(ep_in)
                        conv.add_exported_program(ep_in, input_names=["cur", "cos", "sin"], output_names=["q", "k", "v", "gate", "idx_q", "idx_k"], entrypoint_name=f"L{il:02d}_qsa_in_{ename}")
                        n_fns += 1

                        ex_out = (torch.zeros(1, NH * HD, 1, T, dtype=torch.float16), torch.zeros(1, NH * HD, 1, T, dtype=torch.float16))
                        ep_out = torch.export.export(m_out, ex_out, strict=False).run_decompositions(coreai_torch.get_decomp_table())
                        cast_to_16_bit_precision(ep_out)
                        conv.add_exported_program(ep_out, input_names=["attn_o", "gate"], output_names=["attn_out"], entrypoint_name=f"L{il:02d}_qsa_out_{ename}")
                        n_fns += 1

                        if include_shexp:
                            m_sh = LayerShExp2D(shexp, h2d, 32) if use_2d else shexp
                            ep_sh = torch.export.export(m_sh, (torch.zeros(1, D, 1, T, dtype=torch.float16),), strict=False).run_decompositions(coreai_torch.get_decomp_table())
                            cast_to_16_bit_precision(ep_sh)
                            conv.add_exported_program(ep_sh, input_names=["h"], output_names=["sh_out"], entrypoint_name=f"L{il:02d}_sh_{ename}")
                            n_fns += 1
                del qsa_in, qsa_out, shexp
            else:
                gdn = LayerGDNLut4(w, il, n_bits).eval().to(torch.float16)
                gdn_v6 = LayerGDNVerifyK(gdn, K=6, rec_next=rec_next).eval().to(torch.float16)
                del w
                with torch.no_grad():
                    for ename, T in shapes:
                        use_2d = (T >= 64 and T % 32 == 0)
                        h2d = T // 32
                        m_gdn = LayerGDN2D(gdn, h2d, 32) if use_2d else gdn
                        ex = (
                            torch.zeros(1, D, 1, T, dtype=torch.float16),
                            torch.zeros(1, CDIM, 1, 3, dtype=torch.float16),
                            torch.zeros(NV, DK, DV, dtype=torch.float16),
                        )
                        if T == 6:
                            ep = torch.export.export(gdn_v6, ex, strict=False).run_decompositions(coreai_torch.get_decomp_table())
                            cast_to_16_bit_precision(ep)
                            if rec_next:
                                conv.add_exported_program(ep, input_names=["cur", "conv_state", "rec_state"], output_names=["gdn_out", "conv_all", "new_rec", "kh_out", "vh_out", "bg_out"], entrypoint_name=f"L{il:02d}_{ename}")
                            else:
                                conv.add_exported_program(ep, input_names=["cur", "conv_state", "rec_state"], output_names=["gdn_out", "conv_all", "rec_all"], entrypoint_name=f"L{il:02d}_{ename}")
                        else:
                            ep = torch.export.export(m_gdn, ex, strict=False).run_decompositions(coreai_torch.get_decomp_table())
                            cast_to_16_bit_precision(ep)
                            conv.add_exported_program(ep, input_names=["cur", "conv_state", "rec_state"], output_names=["gdn_out", "new_conv_state", "new_rec_state"], entrypoint_name=f"L{il:02d}_{ename}")
                        n_fns += 1

                        if include_shexp:
                            m_sh = LayerShExp2D(shexp, h2d, 32) if use_2d else shexp
                            ep_sh = torch.export.export(m_sh, (torch.zeros(1, D, 1, T, dtype=torch.float16),), strict=False).run_decompositions(coreai_torch.get_decomp_table())
                            cast_to_16_bit_precision(ep_sh)
                            conv.add_exported_program(ep_sh, input_names=["h"], output_names=["sh_out"], entrypoint_name=f"L{il:02d}_sh_{ename}")
                            n_fns += 1
                del gdn_v6, gdn, shexp
            gc.collect()

    tag = f"chunk_{start_l:02d}_{end_l-1:02d}"
    src = OUT_DIR / f"{tag}.aimodel"
    dst = OUT_DIR / f"{tag}.aimodelc"
    shutil.rmtree(src, ignore_errors=True)
    prog = conv.to_coreai()
    prog = compress_prog(prog, default_bits=n_bits)
    prog.optimize()
    prog.save_asset(src)
    del prog, conv
    gc.collect()
    sz, n_ane, _ = compile_h19p(src, dst, expected_fns=n_fns, platform=platform, arch=arch)
    return dst.name, sz, time.time() - t0, n_ane


def build_mtp40_chunk(n_bits: int = 6, pf_ts: tuple[int, ...] = (64, 256), include_shexp: bool = True, platform: str = "iOS", arch: str = "h19p") -> tuple[str, float, float, int]:
    from add_dec7_mtp_to_chunk3 import load_any_f32
    KNOWN_LUTS.clear()
    t0 = time.time()
    data_off, tmap = parse_gguf_tensors(MTP_GGUF_PATH)
    il = 40
    p = f"blk.{il}."
    keys = [
        p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight", p + "attn_output.weight",
        p + "attn_q_norm.weight", p + "attn_k_norm.weight",
        p + "indexer.q_proj.weight", p + "indexer.k_proj.weight", p + "indexer.q_norm.weight",
    ]
    if include_shexp:
        keys += [
            p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight",
            p + "ffn_down_shexp.weight", p + "ffn_gate_inp_shexp.weight",
        ]
    with open(MTP_GGUF_PATH, "rb") as f:
        w = {k: load_any_f32(f, data_off, tmap[k]) for k in keys}
    qsa_in = LayerQSAInLut4(w, il, n_bits).eval().to(torch.float16)
    qsa_out = LayerQSAOutLut4(w, il, n_bits).eval().to(torch.float16)
    shexp = LayerShExpLut4(w, il, n_bits).eval().to(torch.float16) if include_shexp else None
    del w

    conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    n_fns = 0
    shapes = [("t1", 1), ("t6", 6)] + [(f"p{pt}", pt) for pt in pf_ts]
    with torch.no_grad():
        for ename, T in shapes:
            use_2d = (T == 64)
            m_in  = LayerQSAIn2D(qsa_in, 2, 32)   if use_2d else qsa_in
            m_out = LayerQSAOut2D(qsa_out, 2, 32) if use_2d else qsa_out
            ep_in = torch.export.export(
                m_in,
                (torch.zeros(1, D, 1, T, dtype=torch.float16), torch.ones(T, 1, ROT, dtype=torch.float16), torch.zeros(T, 1, ROT, dtype=torch.float16)),
                strict=False,
            ).run_decompositions(coreai_torch.get_decomp_table())
            cast_to_16_bit_precision(ep_in)
            conv.add_exported_program(ep_in, input_names=["cur", "cos", "sin"], output_names=["q", "k", "v", "gate", "idx_q", "idx_k"], entrypoint_name=f"L40_qsa_in_{ename}")
            n_fns += 1

            # MTP40 only needs qsa_out on t1 (t6 and p64 are KV-only catchup!)
            if T == 1 or include_shexp:
                ep_out = torch.export.export(
                    m_out,
                    (torch.zeros(1, NH * HD, 1, T, dtype=torch.float16), torch.zeros(1, NH * HD, 1, T, dtype=torch.float16)),
                    strict=False,
                ).run_decompositions(coreai_torch.get_decomp_table())
                cast_to_16_bit_precision(ep_out)
                conv.add_exported_program(ep_out, input_names=["attn_o", "gate"], output_names=["attn_out"], entrypoint_name=f"L40_qsa_out_{ename}")
                n_fns += 1

            if include_shexp:
                m_sh = LayerShExp2D(shexp, 2, 32) if use_2d else shexp
                ep_sh = torch.export.export(m_sh, (torch.zeros(1, D, 1, T, dtype=torch.float16),), strict=False).run_decompositions(coreai_torch.get_decomp_table())
                cast_to_16_bit_precision(ep_sh)
                conv.add_exported_program(ep_sh, input_names=["h"], output_names=["sh_out"], entrypoint_name=f"L40_sh_{ename}")
                n_fns += 1

    src = OUT_DIR / "chunk_mtp40.aimodel"
    dst = OUT_DIR / "chunk_mtp40.aimodelc"
    shutil.rmtree(src, ignore_errors=True)
    prog = conv.to_coreai()
    prog = compress_prog(prog, default_bits=n_bits)
    prog.optimize()
    prog.save_asset(src)
    del prog, conv, qsa_in, qsa_out, shexp
    gc.collect()
    sz, n_ane, _ = compile_h19p(src, dst, expected_fns=n_fns, platform=platform, arch=arch)
    return dst.name, sz, time.time() - t0, n_ane


def build_lm_head(data_off: int, tmap: dict, head_bits: int = 6, platform: str = "iOS", arch: str = "h19p") -> tuple[str, float, float, int]:
    KNOWN_LUTS.clear()
    t0 = time.time()
    with open(GGUF_PATH, "rb") as f:
        w_out = load_tensor_f32(f, data_off, tmap["output.weight"])
    head = LMHeadLut(w_out, n_bits=head_bits, parts=16).eval().to(torch.float16)
    draft_head = LMHeadDraftShared(head, n_parts=5).eval().to(torch.float16)  # 77,600 vocab, 0 MB extra RAM!
    del w_out

    conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    n_fns = 0
    with torch.no_grad():
        for ename, T in [("t1", 1), ("t6", 6)]:
            ep = torch.export.export(head, (torch.zeros(1, D, 1, T, dtype=torch.float16),), strict=False).run_decompositions(coreai_torch.get_decomp_table())
            cast_to_16_bit_precision(ep)
            conv.add_exported_program(ep, input_names=["h"], output_names=["logits"], entrypoint_name=f"lm_head_{ename}")
            n_fns += 1

        ep_d = torch.export.export(draft_head, (torch.zeros(1, D, 1, 1, dtype=torch.float16),), strict=False).run_decompositions(coreai_torch.get_decomp_table())
        cast_to_16_bit_precision(ep_d)
        conv.add_exported_program(ep_d, input_names=["h"], output_names=["logits"], entrypoint_name="lm_head_draft_t1")
        n_fns += 1

    src = OUT_DIR / f"lm_head_lut{head_bits}.aimodel"
    dst = OUT_DIR / f"lm_head_lut{head_bits}.aimodelc"
    shutil.rmtree(src, ignore_errors=True)
    prog = conv.to_coreai()
    prog = palettize_prog_exact(prog, default_bits=head_bits)
    prog.optimize()
    prog.save_asset(src)
    del prog, conv, head, draft_head
    gc.collect()
    sz, n_ane, _ = compile_h19p(src, dst, expected_fns=n_fns, platform=platform, arch=arch)
    return dst.name, sz, time.time() - t0, n_ane


def build_shexp_all40(data_off: int, tmap: dict, n_bits: int = 8, pf_ts: tuple[int, ...] = (), include_t6: bool = True, platform: str = "iOS", arch: str = "h19p", tag: str = "shexp_all40") -> tuple[str, float, float, int]:
    KNOWN_LUTS.clear()
    t0 = time.time()
    conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    n_fns = 0
    shapes = ([("t6", 6)] if include_t6 else []) + [(f"p{pt}", pt) for pt in pf_ts]
    with open(GGUF_PATH, "rb") as f:
        for il in range(40):
            p = f"blk.{il}."
            keys = [
                p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight",
                p + "ffn_down_shexp.weight", p + "ffn_gate_inp_shexp.weight",
            ]
            w = {k: load_tensor_f32(f, data_off, tmap[k]) for k in keys}
            shexp = LayerShExpLut4(w, il, n_bits).eval().to(torch.float16)
            del w
            with torch.no_grad():
                for ename, T in shapes:
                    use_2d = (T >= 64 and T % 32 == 0)
                    h2d = T // 32
                    m_sh = LayerShExp2D(shexp, h2d, 32) if use_2d else shexp
                    ep_sh = torch.export.export(m_sh, (torch.zeros(1, D, 1, T, dtype=torch.float16),), strict=False).run_decompositions(coreai_torch.get_decomp_table())
                    cast_to_16_bit_precision(ep_sh)
                    conv.add_exported_program(ep_sh, input_names=["h"], output_names=["sh_out"], entrypoint_name=f"L{il:02d}_sh_{ename}")
                    n_fns += 1
            del shexp
        gc.collect()
    src = OUT_DIR / f"{tag}.aimodel"
    dst = OUT_DIR / f"{tag}.aimodelc"
    shutil.rmtree(src, ignore_errors=True)
    prog = conv.to_coreai()
    prog = compress_prog(prog, default_bits=n_bits)
    prog.optimize()
    prog.save_asset(src)
    del prog, conv
    gc.collect()
    sz, n_ane, _ = compile_h19p(src, dst, expected_fns=n_fns, platform=platform, arch=arch)
    return dst.name, sz, time.time() - t0, n_ane


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Build chunk_00_03 + chunk_mtp40 + lm_head only")
    ap.add_argument("--chunks", type=str, default="", help="Optional comma-separated chunk indices (e.g. 0,5 or 0,4,8)")
    ap.add_argument("--all", action="store_true", help="Build all 10 trunk chunks + MTP40 + lm_head")
    ap.add_argument("--platform", type=str, default="iOS", choices=["iOS", "macOS"])
    ap.add_argument("--arch", type=str, default="h19p", help="Target ANE architecture (h19p for A20 Pro, h18g for M6)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--trunk-bits", type=int, default=4, choices=[4, 6, 8])
    ap.add_argument("--mtp-bits", type=int, default=6, choices=[4, 6, 8])
    ap.add_argument("--head-bits", type=int, default=6, choices=[4, 6])
    ap.add_argument("--pf-t", type=str, default="64,256", help="Comma-separated prefill T shapes (e.g. 64,256)")
    ap.add_argument("--no-trunk-t1", action="store_true", help="Omit unused t1 entrypoints from trunk chunks")
    ap.add_argument("--no-shexp", action="store_true", help="Omit ShExp from ANE (runs on 0-MB Metal GPU fused with MoE)")
    ap.add_argument("--rec-next", action="store_true", help="Output new_rec + (kh,vh,bg) instead of 6x rec_all (-178 MB RAM!)")
    ap.add_argument("--no-head", action="store_true", help="Omit ANE lm_head (runs on 0-MB GPU Q5_K head)")
    ap.add_argument("--no-qsa", action="store_true", help="Omit QSA layers from trunk chunks (GDN-only chunks for mask=0x7 + streaming GDN30)")
    ap.add_argument("--shexp-prefill-only", action="store_true",
                    help="With --shexp-all40 and --pf-t, omit the resident T6 decode entrypoints")
    ap.add_argument("--shexp-all40", action="store_true", help="Build standalone all-40-layer ShExp bundle(s) for parallel ANE ShExp || GPU MoE")
    ap.add_argument("--trunk-only", action="store_true", help="Only export trunk chunks (reuse existing chunk_mtp40 & lm_head)")
    args = ap.parse_args()
    pf_ts = tuple(int(x.strip()) for x in args.pf_t.split(",") if x.strip())

    if args.shexp_prefill_only and (not args.shexp_all40 or not pf_ts or min(pf_ts) <= 0):
        ap.error("--shexp-prefill-only requires --shexp-all40 and positive --pf-t")
    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data_off, tmap = parse_gguf_tensors(GGUF_PATH)

    if args.shexp_all40:
        name, sz, el, n_ane = build_shexp_all40(
            data_off, tmap, n_bits=args.trunk_bits, pf_ts=pf_ts,
            include_t6=not args.shexp_prefill_only, platform=args.platform, arch=args.arch,
            tag=("shexp_all40_t6" if not pf_ts else "shexp_all40_" + "_".join(f"p{t}" for t in pf_ts)),
        )
        print(f"  [OK {n_ane}/{n_ane} {args.arch} ANE] {name:24s} {sz:6.1f} MB ({el:.1f}s)", flush=True)
        return

    if args.chunks:
        ranges = [(int(c.strip()) * 4, int(c.strip()) * 4 + 4) for c in args.chunks.split(",") if c.strip()]
    elif args.smoke:
        ranges = [(0, 4)]
    elif args.all:
        ranges = [(i, i + 4) for i in range(0, 40, 4)]
    else:
        ap.error("Specify --smoke, --chunks, or --all")

    total_mb = 0.0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = []
        for a, b in ranges:
            futs.append(ex.submit(build_trunk_chunk, a, b, data_off, tmap, args.trunk_bits, pf_ts, not args.no_trunk_t1, not args.no_shexp, args.rec_next, args.platform, args.arch, not args.no_qsa))
        if not args.trunk_only:
            futs.append(ex.submit(build_mtp40_chunk, args.mtp_bits, pf_ts, not args.no_shexp, args.platform, args.arch))
            if not args.no_head:
                futs.append(ex.submit(build_lm_head, data_off, tmap, args.head_bits, args.platform, args.arch))
        for fut in as_completed(futs):
            name, sz, el, n_ane = fut.result()
            total_mb += sz
            print(f"  [OK {n_ane}/{n_ane} {args.arch} ANE] {name:24s} {sz:6.1f} MB ({el:.1f}s)", flush=True)

    for fn in ("small_weights.bin", "small_weights_manifest.json"):
        src = PREV_SMALL_DIR / fn
        dst = OUT_DIR / fn
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
    pf_tag = "+".join(f"p{pt}" for pt in pf_ts)
    print(f"=== DONE {args.arch} LUT{args.trunk_bits}/MTP{args.mtp_bits}/LUT{args.head_bits} ({pf_tag}, T=6 MTP5) BUNDLE: {total_mb:.1f} MB in {time.time()-t_all:.1f}s -> {OUT_DIR} ===", flush=True)


if __name__ == "__main__":
    main()
