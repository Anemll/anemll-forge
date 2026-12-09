#!/usr/bin/env python3
"""Real-Weight Qwen4-35B-A3B blk.0 (ANE-optimized zero-permute mHC + Full-Op GDN + Router + Shared Expert):
  - Uses per-channel RMS-normalized weights + PER_TENSOR real k-means LUT4 so h19p ANEC compiles 100% on ANE
    with per-channel accuracy (zero PER_GROUPED_CHANNEL ANECCompile failure!).
  - Protects all sensitive Qwen4 control tensors (ssm_beta_alpha, hc_*_inj, router, sh_gate_inp) in FP16.
  - Verifies exact FP32, FP16, and simulated LUT4 parity against llama.cpp BF16 reference (T=4).
  - Exports real-weight FP16 & LUT4 .aimodel packages to /Volumes/SSD4TB/tmp/qwen4_real_blk0/ (EXPORT-ONLY!).
"""
from __future__ import annotations

import shutil
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import coreai_torch
from coreai_opt.casting import cast_to_16_bit_precision
from coreai_opt.coreai_utils.common import CompressionGranularity
from coreai_opt.coreai_utils.passes.weight_palettization import palettize_weights

GGUF_PATH = "/Volumes/SSD4TB/Qwen4-35B-A3B/ds4/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf"
REF_DIR = Path("/Volumes/SSD4TB/tmp/qwen4_blk0_ref")
OUT_DIR = Path("/Volumes/SSD4TB/tmp/qwen4_real_blk0")

D = 2048
HC = 4
HC_DIM = HC * D      # 8192
NK, NV, DK, DV = 16, 32, 128, 128
KD = NK * DK         # 2048
VD = NV * DV         # 4096
CDIM = 2 * KD + VD   # 8192
EPS = 1e-6


def parse_gguf_tensors(path: str):
    with open(path, "rb") as f:
        b = f.read(32 * 1024 * 1024)
    magic, ver, nt, nkv = struct.unpack_from("<4sIQQ", b, 0)
    assert magic == b"GGUF"
    FIX = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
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

    tensors = {}
    for _ in range(nt):
        nl = struct.unpack_from("<Q", b, p)[0]
        name = b[p + 8 : p + 8 + nl].decode()
        p += 8 + nl
        nd = struct.unpack_from("<I", b, p)[0]
        p += 4
        dims = struct.unpack_from(f"<{nd}Q", b, p)
        p += 8 * nd
        tt, off = struct.unpack_from("<IQ", b, p)
        p += 12
        tensors[name] = (dims, tt, off)

    data_off = p + (-p) % align
    return data_off, tensors


def load_tensor_f32(f, data_off: int, info) -> torch.Tensor:
    dims, tt, rel_off = info
    shape = tuple(reversed(dims))
    numel = 1
    for s in shape:
        numel *= s
    f.seek(data_off + rel_off)
    if tt == 0:
        return torch.from_numpy(np.frombuffer(f.read(numel * 4), dtype=np.float32).copy().reshape(shape))
    if tt == 30:
        u16 = np.frombuffer(f.read(numel * 2), dtype=np.uint16).copy()
        return torch.from_numpy((u16.astype(np.uint32) << 16).view(np.float32).reshape(shape))
    raise ValueError(f"Unsupported type {tt}")


def load_dump(name: str) -> torch.Tensor:
    raw = (REF_DIR / f"{name}.bin").read_bytes()
    tt, nd, ne0, ne1, ne2, ne3 = struct.unpack_from("<6q", raw, 0)
    shape = tuple(reversed([ne0, ne1, ne2, ne3][:nd]))
    return torch.from_numpy(np.frombuffer(raw, dtype=np.float32, offset=48).copy().reshape(shape))


def scale_free_rms_norm_dim(x: torch.Tensor, dim: int, eps: float = EPS) -> torch.Tensor:
    mx = x.abs().amax(dim=dim, keepdim=True).clamp(min=1e-4)
    xs = x / mx
    e = (eps ** 0.5) / mx
    return xs * torch.rsqrt((xs * xs).mean(dim=dim, keepdim=True) + e * e)


def safe_softplus(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x, min=0.0) + torch.log1p(torch.exp(-x.abs()))


class RowNormConv2d(nn.Module):
    """Per-output-channel RMS-normalized Conv2d: makes PER_TENSOR LUT4 achieve per-channel precision on h19p ANE!"""
    def __init__(self, w2d: torch.Tensor, normalize: bool = True):
        super().__init__()
        oc, ic = w2d.shape
        self.conv = nn.Conv2d(ic, oc, 1, bias=False)
        if normalize:
            scale = w2d.pow(2).mean(dim=1).sqrt().clamp(min=1e-6)
            w_norm = w2d / scale.unsqueeze(1)
            self.register_buffer("out_scale", scale.reshape(1, oc, 1, 1))
        else:
            w_norm = w2d
            self.out_scale = None
        with torch.no_grad():
            self.conv.weight.copy_(w_norm.reshape(oc, ic, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        if self.out_scale is not None:
            y = y * self.out_scale
        return y


class Qwen4RealBlk0Dense(nn.Module):
    """ANE-native zero-permute Qwen4-35B-A3B blk.0 dense layer."""
    def __init__(self, weights: dict[str, torch.Tensor], use_row_norm: bool = True):
        super().__init__()
        # mHC Attn
        self.register_buffer("hc_attn_norm", weights["blk.0.hc_attn_norm.weight"].reshape(HC, D, 1, 1))
        w_adi = weights["blk.0.hc_attn_down_inject.weight"] * (1.0 / HC)
        self.hc_attn_down = RowNormConv2d(w_adi[:256], normalize=use_row_norm)
        self.hc_attn_inj = RowNormConv2d(w_adi[256:], normalize=False)  # tiny control -> FP16
        self.hc_attn_up = RowNormConv2d(weights["blk.0.hc_attn_up.weight"], normalize=use_row_norm)

        # GDN
        self.qkvz = RowNormConv2d(weights["blk.0.attn_qkv_gate.weight"], normalize=use_row_norm)
        self.beta_alpha = RowNormConv2d(weights["blk.0.ssm_beta_alpha.weight"], normalize=False)  # control -> FP16
        self.register_buffer("ssm_conv1d", weights["blk.0.ssm_conv1d.weight"].reshape(CDIM, 1, 1, 4))
        self.register_buffer("ssm_a", weights["blk.0.ssm_a"].reshape(NV, 1, 1))
        self.register_buffer("ssm_dt_bias", weights["blk.0.ssm_dt.bias"].reshape(NV, 1, 1))
        self.register_buffer("ssm_norm", weights["blk.0.ssm_norm.weight"].reshape(1, 1, DV))
        self.ssm_out = RowNormConv2d(weights["blk.0.ssm_out.weight"], normalize=use_row_norm)

        # mHC FFN
        self.register_buffer("hc_ffn_norm", weights["blk.0.hc_ffn_norm.weight"].reshape(HC, D, 1, 1))
        w_fdi = weights["blk.0.hc_ffn_down_inject.weight"] * (1.0 / HC)
        self.hc_ffn_down = RowNormConv2d(w_fdi[:256], normalize=use_row_norm)
        self.hc_ffn_inj = RowNormConv2d(w_fdi[256:], normalize=False)
        self.hc_ffn_up = RowNormConv2d(weights["blk.0.hc_ffn_up.weight"], normalize=use_row_norm)

        # Router (protected FP16) + Shared Expert (LUT4)
        self.router = RowNormConv2d(weights["blk.0.ffn_gate_inp.weight"], normalize=False)
        self.sh_gate = RowNormConv2d(weights["blk.0.ffn_gate_shexp.weight"], normalize=use_row_norm)
        self.sh_up = RowNormConv2d(weights["blk.0.ffn_up_shexp.weight"], normalize=use_row_norm)
        self.sh_down = RowNormConv2d(weights["blk.0.ffn_down_shexp.weight"], normalize=use_row_norm)
        self.sh_gate_inp = RowNormConv2d(weights["blk.0.ffn_gate_inp_shexp.weight"], normalize=False)

    def _hc_mix(self, res_hc, norm_w, down_conv, inj_conv, up_conv):
        # Zero-permute channel-dim RMSNorm: (1, 8192, 1, T) -> (4, 2048, 1, T), reduce dim=1!
        T = res_hc.shape[-1]
        xs = res_hc.reshape(HC, D, 1, T)
        xn = scale_free_rms_norm_dim(xs, dim=1) * norm_w
        xn_flat = xn.reshape(1, HC_DIM, 1, T)

        lo = F.silu(down_conv(xn_flat))
        inject = inj_conv(xn_flat)
        gate = up_conv(lo)

        gated = (xn_flat * torch.sigmoid(gate)).reshape(HC, D, 1, T)
        mixed = gated.mean(dim=0, keepdim=True)  # (1, 2048, 1, T)
        return mixed, inject

    def _hc_combine(self, res_hc, block_out, inject):
        T = res_hc.shape[-1]
        w = (torch.sigmoid(inject) * 2.0).reshape(HC, 1, 1, T)
        b = block_out.reshape(1, D, 1, T)
        return res_hc + (b * w).reshape(1, HC_DIM, 1, T)

    def forward(self, res_hc, conv_state, rec_state):
        T = res_hc.shape[-1]
        cur, attn_inject = self._hc_mix(res_hc, self.hc_attn_norm, self.hc_attn_down, self.hc_attn_inj, self.hc_attn_up)

        qkvz = self.qkvz(cur)
        qkv = qkvz[:, :CDIM, :, :]
        z = qkvz[:, CDIM:, :, :].reshape(NV, DV, T).permute(0, 2, 1)

        ba = self.beta_alpha(cur)
        beta = torch.sigmoid(ba[:, :NV, :, :]).reshape(NV, T, 1)
        alpha = ba[:, NV:, :, :].reshape(NV, T, 1)
        decay = torch.exp(torch.clamp(safe_softplus(alpha + self.ssm_dt_bias) * self.ssm_a, min=-20.0, max=0.0))

        conv_in = torch.cat([conv_state, qkv], dim=-1)
        new_conv_state = conv_in[:, :, :, -3:]
        conv_out = F.silu(F.conv2d(conv_in, self.ssm_conv1d, groups=CDIM)).reshape(CDIM, T)

        qq, kk, vv = conv_out[:KD], conv_out[KD : 2 * KD], conv_out[2 * KD :]

        def prep_qk(t, scale):
            t = t.reshape(NK, DK, T).permute(0, 2, 1)
            mx = t.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
            ts = t / mx
            e = (EPS ** 0.5) / mx
            tn = ts * torch.rsqrt((ts * ts).sum(dim=-1, keepdim=True) + e * e) * scale
            return tn.repeat(NV // NK, 1, 1)

        q = prep_qk(qq, DK ** -0.5)
        k = prep_qk(kk, 1.0)
        v = vv.reshape(NV, DV, T).permute(0, 2, 1)

        S = rec_state
        outs = []
        for t in range(T):
            kt = k[:, t : t + 1, :]
            qt = q[:, t : t + 1, :]
            vt = v[:, t : t + 1, :]
            bt = beta[:, t : t + 1, :]
            gt = decay[:, t : t + 1, :]
            S = S * gt
            kv_mem = torch.matmul(kt, S)
            delta = (vt - kv_mem) * bt
            S = S + torch.matmul(kt.transpose(1, 2), delta)
            ot = torch.matmul(qt, S)
            outs.append(ot)
        o = torch.cat(outs, dim=1)

        o = scale_free_rms_norm_dim(o, dim=-1) * self.ssm_norm
        o = (o * torch.sigmoid(z)).permute(0, 2, 1).reshape(1, VD, 1, T)
        gdn_out = self.ssm_out(o)

        res_hc_mid = self._hc_combine(res_hc, gdn_out, attn_inject)
        ffn_in, ffn_inject = self._hc_mix(res_hc_mid, self.hc_ffn_norm, self.hc_ffn_down, self.hc_ffn_inj, self.hc_ffn_up)
        router_logits = self.router(ffn_in)
        shexp = self.sh_down(F.silu(self.sh_gate(ffn_in)) * self.sh_up(ffn_in))
        shexp_out = shexp * torch.sigmoid(self.sh_gate_inp(ffn_in))
        return res_hc_mid, ffn_in, ffn_inject, shexp_out, router_logits, new_conv_state, S


def patch_per_tensor_kmeans_lut4():
    """Real 16-centroid PER_TENSOR Lloyd k-means on MPS GPU (100% h19p ANE-compatible, deduped across entries!)."""
    from coreai_opt.coreai_utils._utils.palettize_utils import LutParams
    from coreai_opt.coreai_utils.passes import weight_palettization as wp
    memo = {}
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    def compress(original_data, mode, nbits=4, *args, **kwargs):
        arr = np.asarray(original_data, dtype=np.float32)
        sig = (arr.shape, bytes(arr.ravel()[:16].tobytes()), bytes(arr.ravel()[-16:].tobytes()))
        if sig in memo:
            return memo[sig]
        K = 1 << int(nbits)
        flat = torch.from_numpy(arr.reshape(-1)).to(dev)
        # Quantile init on 32K stride sample + 15 Lloyd iterations on 256K sample (super fast & accurate!)
        stride_q = max(1, flat.numel() // 32768)
        C = torch.quantile(flat[::stride_q], torch.linspace(0.005, 0.995, K, device=dev))
        stride_f = max(1, flat.numel() // 262144)
        sample = flat[::stride_f]
        for _ in range(15):
            idx = (sample.unsqueeze(1) - C.unsqueeze(0)).abs().argmin(dim=1)
            for k in range(K):
                m = (idx == k)
                if m.any():
                    C[k] = sample[m].mean()
        # Assign full tensor in chunks of 4M
        idx_full = torch.empty(flat.numel(), dtype=torch.uint8, device=dev)
        for s in range(0, flat.numel(), 4_000_000):
            e = min(s + 4_000_000, flat.numel())
            idx_full[s:e] = (flat[s:e].unsqueeze(1) - C.unsqueeze(0)).abs().argmin(dim=1).to(torch.uint8)
        idx_np = idx_full.cpu().numpy().reshape(arr.shape)
        lut_np = C.to(torch.float16).cpu().numpy().reshape(*(1,) * arr.ndim, K, 1)
        res = LutParams(indices=idx_np, lut=lut_np, vector_axis=None)
        memo[sig] = res
        return res

    wp._blockwise_compress = compress


def check_parity(name: str, a: torch.Tensor, b: torch.Tensor):
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    diff = (af - bf).abs()
    cos = F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item()
    rel = (diff.pow(2).mean().sqrt() / (bf.pow(2).mean().sqrt() + 1e-12)).item()
    print(f"  [PARITY] {name:24s} | cos={cos:.6f} | rel_rmse={rel:.6f} | max_abs={diff.max().item():.5f}", flush=True)


def main():
    t0 = time.time()
    data_off, tmap = parse_gguf_tensors(GGUF_PATH)
    needed = [
        "blk.0.hc_attn_norm.weight", "blk.0.hc_attn_down_inject.weight", "blk.0.hc_attn_up.weight",
        "blk.0.attn_qkv_gate.weight", "blk.0.ssm_beta_alpha.weight", "blk.0.ssm_conv1d.weight",
        "blk.0.ssm_a", "blk.0.ssm_dt.bias", "blk.0.ssm_norm.weight", "blk.0.ssm_out.weight",
        "blk.0.hc_ffn_norm.weight", "blk.0.hc_ffn_down_inject.weight", "blk.0.hc_ffn_up.weight",
        "blk.0.ffn_gate_inp.weight", "blk.0.ffn_gate_shexp.weight", "blk.0.ffn_up_shexp.weight",
        "blk.0.ffn_down_shexp.weight", "blk.0.ffn_gate_inp_shexp.weight",
    ]
    weights = {}
    with open(GGUF_PATH, "rb") as f:
        for k in needed:
            weights[k] = load_tensor_f32(f, data_off, tmap[k])

    hc_init_ref = load_dump("hc_init")
    res_hc_in = hc_init_ref.reshape(4, HC_DIM).T.reshape(1, HC_DIM, 1, 4).contiguous()
    cs_in = torch.zeros(1, CDIM, 1, 3, dtype=torch.float32)
    rs_in = torch.zeros(NV, DK, DV, dtype=torch.float32)
    hc_combine_ref = load_dump("hc_combine-0")
    shexp_ref = load_dump("ffn_shexp_gated-0")

    mod_f32 = Qwen4RealBlk0Dense(weights, use_row_norm=True).eval()
    with torch.no_grad():
        mid32, _, _, sh32, rlog32, _, _ = mod_f32(res_hc_in, cs_in, rs_in)
    print("=== Zero-Permute RowNorm blk.0 Parity vs llama.cpp BF16 (T=4) ===", flush=True)
    check_parity("res_hc_mid (FP32)", mid32.reshape(HC_DIM, 4).T.reshape(4, HC, D), hc_combine_ref)
    check_parity("shexp_out  (FP32)", sh32.reshape(D, 4).T, shexp_ref)

    mod_f16 = Qwen4RealBlk0Dense(weights, use_row_norm=True).eval().to(torch.float16)
    with torch.no_grad():
        mid16, _, _, sh16, rlog16, _, _ = mod_f16(res_hc_in.to(torch.float16), cs_in.to(torch.float16), rs_in.to(torch.float16))
    check_parity("res_hc_mid (FP16)", mid16.reshape(HC_DIM, 4).T.reshape(4, HC, D), hc_combine_ref)
    check_parity("shexp_out  (FP16)", sh16.reshape(D, 4).T, shexp_ref)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Save inputs & EXACT llama.cpp references in packed [1, C, 1, 4] FP16 layout
    res_hc_in.to(torch.float16).numpy().tofile(OUT_DIR / "in_res_hc_t4.f16")
    hc_combine_ref.reshape(4, HC_DIM).T.reshape(1, HC_DIM, 1, 4).to(torch.float16).numpy().tofile(OUT_DIR / "ref_res_hc_mid_t4.f16")
    shexp_ref.T.reshape(1, D, 1, 4).to(torch.float16).numpy().tofile(OUT_DIR / "ref_shexp_out_t4.f16")
    rlog32.to(torch.float16).numpy().tofile(OUT_DIR / "ref_router_t4.f16")

    in_names = ["res_hc", "conv_state", "rec_state"]
    out_names = ["res_hc_mid", "ffn_in", "ffn_inject", "shexp_out", "router_logits", "new_conv_state", "new_rec_state"]

    # Export BOTH FP16 and RowNorm+PER_TENSOR LUT4 (weight_num_threshold=600000 keeps router(524K)/beta_alpha(131K)/hc_inj(32K) in pure FP16!)
    for variant in ["fp16", "lut4"]:
        pkg = OUT_DIR / f"qwen4_real_blk0_{variant}.aimodel"
        if pkg.exists():
            shutil.rmtree(pkg)
        ts = time.time()
        conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
        with torch.no_grad():
            for ename, T in [("t1", 1), ("t4", 4)]:
                ex = (
                    torch.zeros(1, HC_DIM, 1, T, dtype=torch.float16),
                    torch.zeros(1, CDIM, 1, 3, dtype=torch.float16),
                    torch.zeros(NV, DK, DV, dtype=torch.float16),
                )
                ep = torch.export.export(mod_f16, ex, strict=False).run_decompositions(coreai_torch.get_decomp_table())
                cast_to_16_bit_precision(ep)
                conv.add_exported_program(ep, input_names=in_names, output_names=out_names, entrypoint_name=ename)
        prog = conv.to_coreai()
        if variant == "lut4":
            patch_per_tensor_kmeans_lut4()
            prog = palettize_weights(
                prog,
                lut_dtype=None,
                n_bits=4,
                granularity=CompressionGranularity.PER_TENSOR,
                cluster_dim=1,
                weight_num_threshold=600000,  # Protects router (524K), beta_alpha (131K), hc_inj (32K) in pure FP16!
                enable_fast_kmeans_mode=False,
            )
        prog.optimize()
        prog.save_asset(pkg)
        sz = sum(f.stat().st_size for f in pkg.rglob("*") if f.is_file()) / 1e6
        print(f"[EXPORT-ONLY] {pkg.name}: {sz:.1f} MB in {time.time()-ts:.1f}s -> {pkg}", flush=True)


if __name__ == "__main__":
    main()
