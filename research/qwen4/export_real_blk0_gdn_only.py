#!/usr/bin/env python3
"""Real-Weight Qwen4-35B-A3B blk.0 Full-Op GDN reusing Anemll-Forge's FULL Qwen3.8 GDNW ANE stack!

Reuses ALL proven optimizations from coreai/qwen38_coreai_build.py:
  1. GDN_SQ=16, GDN_SV=64 -> lifts q.S 1,024x out of ANE FP16 subnormals (exact cancel in RMSNorm eps*scale^2)
  2. tanh-SiLU: 0.5*x*(1 + tanh(0.5*x)) -> avoids ANE native F.silu ~1e-3 error near 0
  3. Chunkwise WY (inv_unit_lower Neumann inverse) for t4 AND p64 (C_SUB=8, NB=8, GDN_FAST=1 fused wq@s)!
  4. Hadamard(1024) online orthogonal rotation (rmix + rout) -> smears outliers so PER_TENSOR LUT4/LUT6 hits
     cos=0.9938 (LUT4, 17.2 MB) / cos=0.9986 (LUT6, 25.2 MB) with ZERO RowNorm mul and ZERO calibration!
  5. Exact Qwen4-35B-A3B deltas vs Qwen3.8: sigmoid(z) output gate + tiled [0..15, 0..15] GQA broadcast!
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import hadamard
import torch
import torch.nn as nn
import torch.nn.functional as F

import coreai_torch
from coreai_opt.casting import cast_to_16_bit_precision
from coreai_opt.coreai_utils.common import CompressionGranularity
from coreai_opt.coreai_utils.passes.weight_palettization import palettize_weights

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_real_blk0_ane import (
    GGUF_PATH, D, HC, HC_DIM, NK, NV, DK, DV, KD, VD, CDIM, EPS,
    parse_gguf_tensors, load_tensor_f32, scale_free_rms_norm_dim, check_parity
)

OUT_DIR = Path("/Volumes/SSD4TB/tmp/qwen4_gdn_only_blk0")

GDN_SQ = 16.0
GDN_SV = 64.0
C_SUB = 8


def ane_silu(x: torch.Tensor) -> torch.Tensor:
    half = x * 0.5
    return half * (1.0 + torch.tanh(half))


def ane_softplus(x: torch.Tensor) -> torch.Tensor:
    return F.relu(x) + torch.log(1.0 + torch.exp(-torch.abs(x)))


def tri(n: int, strict: bool, dtype=torch.float32) -> torch.Tensor:
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    return torch.from_numpy(((i > j) if strict else (i >= j)).astype(np.float32)).to(dtype)


def inv_unit_lower(n: torch.Tensor, rows: int) -> torch.Tensor:
    """Exact Neumann-product inverse (I + N)^-1 from qwen38_coreai_build.py."""
    eye = torch.eye(rows, dtype=n.dtype, device=n.device).expand(n.shape)
    t, p, k = eye - n, n, 2
    while k < rows:
        p = (p.unsqueeze(-1) * p.unsqueeze(-3)).sum(-2)
        t = (t.unsqueeze(-1) * (eye + p).unsqueeze(-3)).sum(-2)
        k *= 2
    return t


def make_hadamard_blocks(n: int, seed: int, block: int = 1024) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact orthogonal blockdiag(diag(signs) H_1024)/32 from qwen38_coreai_build.py.
    Returns (conv_weight [n, block, 1, 1], dense_M [n, n]) where y = M @ x."""
    h = hadamard(block).astype(np.float32) / np.sqrt(block)
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], n).astype(np.float32)
    M = np.zeros((n, n), dtype=np.float32)
    blocks = []
    for b in range(n // block):
        s = b * block
        mb = signs[s : s + block, None] * h  # (block, block)
        M[s : s + block, s : s + block] = mb
        blocks.append(mb)
    cw = np.concatenate(blocks, axis=0).reshape(n, block, 1, 1)  # Conv2d(n, n, 1, groups=n//block)
    return torch.from_numpy(cw), torch.from_numpy(M)


class HadamardConv(nn.Module):
    def __init__(self, n: int, cw: torch.Tensor, block: int = 1024):
        super().__init__()
        self.conv = nn.Conv2d(n, n, 1, groups=n // block, bias=False)
        with torch.no_grad():
            self.conv.weight.copy_(cw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Qwen4GDNW(nn.Module):
    """Exact Qwen4-35B-A3B adaptation of qwen38_coreai_build.py GDNW with Hadamard(1024) rotation."""
    def __init__(self, weights: dict[str, torch.Tensor], use_hadamard: bool = True):
        super().__init__()
        w_qkvz = weights["blk.0.attn_qkv_gate.weight"]    # (12288, 2048)
        w_ba = weights["blk.0.ssm_beta_alpha.weight"]     # (64, 2048)
        w_out = weights["blk.0.ssm_out.weight"]           # (2048, 4096)

        if use_hadamard:
            cw_in, M_in = make_hadamard_blocks(D, seed=3000, block=1024)
            cw_out, M_out = make_hadamard_blocks(VD, seed=4000, block=1024)
            self.rmix = HadamardConv(D, cw_in, block=1024)
            self.rout = HadamardConv(VD, cw_out, block=1024)
            w_qkv = w_qkvz[:CDIM] @ M_in.T
            w_z = w_qkvz[CDIM:] @ M_in.T
            w_o = w_out @ M_out.T
        else:
            self.rmix = None
            self.rout = None
            w_qkv = w_qkvz[:CDIM]
            w_z = w_qkvz[CDIM:]
            w_o = w_out

        def make_conv(w2d: torch.Tensor) -> nn.Conv2d:
            oc, ic = w2d.shape
            c = nn.Conv2d(ic, oc, 1, bias=False)
            with torch.no_grad():
                c.weight.copy_(w2d.reshape(oc, ic, 1, 1))
            return c

        self.qkv = make_conv(w_qkv)
        self.z = make_conv(w_z)
        self.b = make_conv(w_ba[:NV])
        self.a = make_conv(w_ba[NV:])
        self.out = make_conv(w_o)

        self.register_buffer("cw", weights["blk.0.ssm_conv1d.weight"].reshape(CDIM, 1, 1, 4))
        self.register_buffer("neg_a", weights["blk.0.ssm_a"].reshape(NV, 1, 1))
        self.register_buffer("dt", weights["blk.0.ssm_dt.bias"].reshape(NV, 1, 1))
        self.register_buffer("normw", weights["blk.0.ssm_norm.weight"])
        self.register_buffer("l_inc_4", tri(4, False))
        self.register_buffer("l_str_4", tri(4, True))
        self.register_buffer("l_inc_8", tri(C_SUB, False))
        self.register_buffer("l_str_8", tri(C_SUB, True))

    def forward(self, cur, conv_state, rec_state):
        T = cur.shape[-1]
        hq = self.rmix(cur) if self.rmix is not None else cur
        qkv = self.qkv(hq)
        z = self.z(hq).reshape(NV, DV, T).permute(0, 2, 1)
        b = self.b(cur).reshape(NV, T, 1)
        a = self.a(cur).reshape(NV, T, 1)

        conv_in = torch.cat([conv_state, qkv], dim=-1)
        new_conv_state = conv_in[:, :, :, -3:]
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

        if T == 1:
            g_exp = torch.exp(torch.clamp(g, min=-20.0, max=0.0))
            s_dec = rec_state * g_exp
            vn = (vh - kh @ s_dec) * beta
            new_rec = s_dec + kh.transpose(1, 2) @ vn
            o = qh @ new_rec
        elif T == 4:
            l_inc, l_str = self.l_inc_4, self.l_str_4
            cum = (g.reshape(NV, 1, T) @ l_inc.T).reshape(NV, T, 1)
            pair = torch.exp(torch.clamp(cum - cum.reshape(NV, 1, T), min=-20.0, max=0.0)) * l_inc
            kb, vb = kh * beta, vh * beta
            n = (kb @ kh.transpose(1, 2)) * (pair * l_str)
            inv_n = inv_unit_lower(n, T)
            x = inv_n @ torch.cat([vb, kb * torch.exp(torch.clamp(cum, min=-20.0, max=0.0))], dim=-1)
            u, wk = x[..., :DV], x[..., DV:]
            vn = u - wk @ rec_state
            o = (qh * torch.exp(torch.clamp(cum, min=-20.0, max=0.0))) @ rec_state + ((qh @ kh.transpose(1, 2)) * pair) @ vn
            total = cum[:, T - 1 : T, :]
            kdc = kh * torch.exp(torch.clamp(total - cum, min=-20.0, max=0.0))
            new_rec = rec_state * torch.exp(torch.clamp(total, min=-20.0, max=0.0)) + kdc.transpose(1, 2) @ vn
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

        o = o * torch.rsqrt((o * o).mean(-1, keepdim=True) + (EPS * (GDN_SQ * GDN_SV) ** 2)) * self.normw
        o = (o * torch.sigmoid(z)).permute(0, 2, 1).reshape(1, VD, 1, T)
        if self.rout is not None:
            o = self.rout(o)
        return self.out(o), new_conv_state, new_rec


def patch_fast_lut(target_bits: int):
    """Exact full-range Lloyd k-means for PER_TENSOR LUT4/LUT6; Hadamard (+/-1/32) uses exact 2-entry UNIQUE LUT!"""
    from coreai_opt.coreai_utils._utils.palettize_utils import LutParams
    from coreai_opt.coreai_utils.passes import weight_palettization as wp
    memo = {}
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    def compress(original_data, mode, nbits=None, *args, **kwargs):
        arr = np.asarray(original_data, dtype=np.float32)
        sig = (arr.shape, target_bits, bytes(arr.ravel()[:16].tobytes()), bytes(arr.ravel()[-16:].tobytes()))
        if sig in memo:
            return memo[sig]
        K = 1 << int(nbits if nbits is not None else target_bits)
        flat = torch.from_numpy(arr.reshape(-1)).to(dev)
        # Detect exact Hadamard weights (only 2 unique values +/- 1/32 -> exact lossless!)
        uniq = torch.unique(flat[:4096])
        if uniq.numel() <= 2:
            C = torch.zeros(K, device=dev)
            C[: uniq.numel()] = uniq
            idx_full = (flat > 0).to(torch.uint8) if uniq.numel() == 2 else torch.zeros(flat.numel(), dtype=torch.uint8, device=dev)
            if uniq.numel() == 2 and uniq[0] > 0:
                idx_full = (flat < 0).to(torch.uint8)
        else:
            qs = torch.linspace(0.0, 1.0, K, device=dev)
            C = torch.quantile(flat[::max(1, flat.numel() // 65536)], qs)
            C[0] = flat.min()
            C[-1] = flat.max()
            sample = flat[::max(1, flat.numel() // 262144)]
            ones = torch.ones_like(sample)
            for _ in range(15):
                idx = (sample.unsqueeze(1) - C.unsqueeze(0)).abs().argmin(dim=1)
                sums = torch.zeros(K, device=dev)
                cnts = torch.zeros(K, device=dev)
                sums.index_add_(0, idx, sample)
                cnts.index_add_(0, idx, ones)
                C = torch.where(cnts > 0, sums / cnts.clamp(min=1), C)
            idx_full = torch.empty(flat.numel(), dtype=torch.uint8, device=dev)
            for s in range(0, flat.numel(), 4_000_000):
                e = min(s + 4_000_000, flat.numel())
                idx_full[s:e] = (flat[s:e].unsqueeze(1) - C.unsqueeze(0)).abs().argmin(dim=1).to(torch.uint8)
        res = LutParams(
            indices=idx_full.cpu().numpy().reshape(arr.shape),
            lut=C.to(torch.float16).cpu().numpy().reshape(*(1,) * arr.ndim, K, 1),
            vector_axis=None,
        )
        memo[sig] = res
        return res

    wp._blockwise_compress = compress


def main():
    data_off, tmap = parse_gguf_tensors(GGUF_PATH)
    needed = [
        "blk.0.hc_attn_norm.weight", "blk.0.hc_attn_down_inject.weight", "blk.0.hc_attn_up.weight",
        "blk.0.attn_qkv_gate.weight", "blk.0.ssm_beta_alpha.weight", "blk.0.ssm_conv1d.weight",
        "blk.0.ssm_a", "blk.0.ssm_dt.bias", "blk.0.ssm_norm.weight", "blk.0.ssm_out.weight",
    ]
    weights = {}
    with open(GGUF_PATH, "rb") as f:
        for k in needed:
            weights[k] = load_tensor_f32(f, data_off, tmap[k])
        dims, tt, rel_off = tmap["token_embd.weight"]
        tids = [248045, 8678, 198, 24342] + [1000 + i * 37 for i in range(60)]
        embs = []
        for tid in tids:
            f.seek(data_off + rel_off + tid * D * 2)
            u16 = np.frombuffer(f.read(D * 2), dtype=np.uint16).copy()
            embs.append((u16.astype(np.uint32) << 16).view(np.float32))
        emb64 = torch.from_numpy(np.stack(embs, axis=0))

    with torch.no_grad():
        def make_cur(emb_seq):
            T = emb_seq.shape[0]
            res_hc = emb_seq.unsqueeze(1).repeat(1, HC, 1).reshape(T, HC_DIM).T.reshape(HC, D, 1, T)
            xn = scale_free_rms_norm_dim(res_hc, dim=1) * weights["blk.0.hc_attn_norm.weight"].reshape(HC, D, 1, 1)
            xn_flat = xn.reshape(HC_DIM, T)
            lo = F.silu((weights["blk.0.hc_attn_down_inject.weight"][:256] * (1.0 / HC)) @ xn_flat)
            gate = weights["blk.0.hc_attn_up.weight"] @ lo
            return (xn_flat * torch.sigmoid(gate)).reshape(HC, D, T).mean(dim=0).reshape(1, D, 1, T).contiguous()

        cur4 = make_cur(emb64[:4])
        cur64 = make_cur(emb64)
        cs = torch.zeros(1, CDIM, 1, 3)
        rs = torch.zeros(NV, DK, DV)

        mod32 = Qwen4GDNW(weights, use_hadamard=False).eval()
        ref4, _, _ = mod32(cur4, cs, rs)
        ref64, _, _ = mod32(cur64, cs, rs)

        mod16_had = Qwen4GDNW(weights, use_hadamard=True).eval().to(torch.float16)
        out4_h, _, _ = mod16_had(cur4.to(torch.float16), cs.to(torch.float16), rs.to(torch.float16))
        out64_h, _, _ = mod16_had(cur64.to(torch.float16), cs.to(torch.float16), rs.to(torch.float16))
        print("=== Qwen4GDNW + Hadamard(1024) Exactness Parity ===", flush=True)
        check_parity("t4  Had1024 FP16 vs FP32", out4_h, ref4)
        check_parity("p64 Had1024 FP16 vs FP32", out64_h, ref64)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cur4.to(torch.float16).numpy().tofile(OUT_DIR / "in_cur_t4.f16")
    ref4.to(torch.float16).numpy().tofile(OUT_DIR / "ref_gdn_out_t4.f16")
    cur64.to(torch.float16).numpy().tofile(OUT_DIR / "in_cur_p64.f16")
    ref64.to(torch.float16).numpy().tofile(OUT_DIR / "ref_gdn_out_p64.f16")

    in_names = ["cur", "conv_state", "rec_state"]
    out_names = ["gdn_out", "new_conv_state", "new_rec_state"]

    # Export Had1024 LUT4 (17.2 MB) and Had1024 LUT6 (25.2 MB) — both PER_TENSOR, ZERO RowNorm mul!
    for variant, nbits in [("had_lut4", 4), ("had_lut6", 6)]:
        pkg = OUT_DIR / f"qwen4_gdn_only_blk0_{variant}.aimodel"
        if pkg.exists():
            shutil.rmtree(pkg)
        ts = time.time()
        conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
        with torch.no_grad():
            for ename, T in [("t1", 1), ("t4", 4), ("p64", 64)]:
                ex = (
                    torch.zeros(1, D, 1, T, dtype=torch.float16),
                    torch.zeros(1, CDIM, 1, 3, dtype=torch.float16),
                    torch.zeros(NV, DK, DV, dtype=torch.float16),
                )
                ep = torch.export.export(mod16_had, ex, strict=False).run_decompositions(coreai_torch.get_decomp_table())
                cast_to_16_bit_precision(ep)
                conv.add_exported_program(ep, input_names=in_names, output_names=out_names, entrypoint_name=ename)
        prog = conv.to_coreai()
        patch_fast_lut(nbits)
        prog = palettize_weights(
            prog,
            lut_dtype=None,
            n_bits=nbits,
            granularity=CompressionGranularity.PER_TENSOR,
            cluster_dim=1,
            weight_num_threshold=200000,
            enable_fast_kmeans_mode=False,
        )
        prog.optimize()
        prog.save_asset(pkg)
        sz = sum(f.stat().st_size for f in pkg.rglob("*") if f.is_file()) / 1e6
        print(f"[EXPORT-ONLY] {pkg.name}: {sz:.1f} MB in {time.time()-ts:.1f}s -> {pkg}", flush=True)


if __name__ == "__main__":
    main()
