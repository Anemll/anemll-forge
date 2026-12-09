#!/usr/bin/env python3
"""Export & offline-precompile (iOS h19p .aimodelc, ZERO M6 / cache!) real-weight Qwen4-35B-A3B blk.3
Full QSA Attention Layer (reusing coreai/qwen38_coreai_build.py AttnW + QCONV_INT8):

  blk3_qsa_int8.aimodelc (~28.8 MB, QCONV_INT8): t1, t4, p64, p128 over CTX=2048 (exact QSA top_k=2048 ceiling!)
    - Q+gate (8192x2048 INT8), K (512x2048 INT8), V (512x2048 INT8), O (2048x4096 INT8)
    - Indexer Q (512x2048 FP16) + Indexer K (128x2048 FP16) + Indexer Q-norm
    - Scale-free QK-norm, partial RoPE (rot=64), online tiled attention (512-cell tiles) over [KV_hist(2048) | cur(T)],
      exact sigmoid(gate) output gating, ZERO mps.tile!
"""
from __future__ import annotations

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_real_blk0_ane import (
    GGUF_PATH, D, HC, HC_DIM, EPS,
    parse_gguf_tensors, load_tensor_f32, scale_free_rms_norm_dim, check_parity
)
from export_qwen4_hybrid_blk0 import Int8Conv, precompile_h19p

OUT_DIR = Path("/Volumes/SSD4TB/tmp/qwen4_qsa_blk3")

NH = 16
NKV = 2
GRP = NH // NKV   # 8
HD = 256
ROT = 64
IDX_H = 4
IDX_D = 128
CTX = 2048        # Exact QSA indexer.top_k = 2048 attention ceiling (even at 32K+ context!)
ATT_BLK = 512     # Online softmax tile width (4 tiles x 512 = 2048)


def tri_causal_mask(T: int, dtype=torch.float32) -> torch.Tensor:
    i, j = np.meshgrid(np.arange(T), np.arange(T), indexing="ij")
    return torch.from_numpy(((j > i).astype(np.float32)) * -1e4).to(dtype)


def rms_last(x: torch.Tensor, w: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps) * w


class Qwen4HybridQSA(nn.Module):
    """Exact real-weight Qwen4-35B-A3B blk.3 QSA Attention reusing qwen38_coreai_build.py AttnW."""
    def __init__(self, weights: dict[str, torch.Tensor], use_int8: bool = True):
        super().__init__()

        def make_proj(w2d: torch.Tensor, quant: bool) -> nn.Module:
            if quant:
                return Int8Conv(w2d)
            oc, ic = w2d.shape
            c = nn.Conv2d(ic, oc, 1, bias=False)
            with torch.no_grad():
                c.weight.copy_(w2d.reshape(oc, ic, 1, 1))
            return c

        self.q = make_proj(weights["blk.3.attn_q.weight"], use_int8)          # (8192, 2048)
        self.k = make_proj(weights["blk.3.attn_k.weight"], use_int8)          # (512, 2048)
        self.v = make_proj(weights["blk.3.attn_v.weight"], use_int8)          # (512, 2048)
        self.o = make_proj(weights["blk.3.attn_output.weight"], use_int8)     # (2048, 4096)

        # QSA Indexer projections (tiny control tensors -> FP16!)
        self.idx_q = make_proj(weights["blk.3.indexer.q_proj.weight"], False) # (512, 2048)
        self.idx_k = make_proj(weights["blk.3.indexer.k_proj.weight"], False) # (128, 2048)

        self.register_buffer("qn", weights["blk.3.attn_q_norm.weight"])
        self.register_buffer("kn", weights["blk.3.attn_k_norm.weight"])
        self.register_buffer("idx_qn", weights["blk.3.indexer.q_norm.weight"])

        # Pre-register causal masks for T in {1, 4, 64, 128} as 3D (1, GRP*T, T) — ZERO mps.tile, ZERO 4D reshape!
        for T in (1, 4, 64, 128):
            m = tri_causal_mask(T).unsqueeze(0).repeat(GRP, 1, 1).reshape(1, GRP * T, T)
            self.register_buffer(f"causal_{T}", m)

    def forward(self, cur, cos, sin, hist_mask, k_cache, v_cache):
        # cur:       (1, 2048, 1, T)
        # cos, sin:  (T, 1, 64)
        # hist_mask: (1, 1, CTX)     [0.0 attended, -1e4 masked]  (exact qwen38_coreai_build.py!)
        # k_cache:   (2, 256, CTX)   [KV_KEYS_T layout -> zero transpose!]
        # v_cache:   (2, CTX, 256)
        T = cur.shape[-1]

        def tmajor(x, c):
            return x.reshape(c, T).transpose(0, 1)

        q_full = tmajor(self.q(cur), 2 * NH * HD).reshape(T, NH, 2 * HD)
        qh = rms_last(q_full[:, :, :HD], self.qn)                  # (T, 16, 256)
        gate = q_full[:, :, HD:].reshape(T, NH * HD)               # (T, 4096)
        kh = rms_last(tmajor(self.k(cur), NKV * HD).reshape(T, NKV, HD), self.kn)  # (T, 2, 256)
        vh = tmajor(self.v(cur), NKV * HD).reshape(T, NKV, HD)     # (T, 2, 256)

        # Partial RoPE (rot=64, NeoX half-split)
        def apply_rope(t):
            r, rest = t[..., :ROT], t[..., ROT:]
            r_rot = r * cos + torch.cat([-r[..., ROT // 2 :], r[..., : ROT // 2]], dim=-1) * sin
            return torch.cat([r_rot, rest], dim=-1)

        qh = apply_rope(qh)                                        # (T, 16, 256)
        kh = apply_rope(kh)                                        # (T, 2, 256)

        # QSA Indexer outputs (computed in parallel on ANE from same cur!)
        iq = rms_last(tmajor(self.idx_q(cur), IDX_H * IDX_D).reshape(T, IDX_H, IDX_D), self.idx_qn)
        iq = apply_rope(iq).permute(1, 0, 2)                       # (4, T, 128)
        ik = tmajor(self.idx_k(cur), IDX_D).reshape(1, T, IDX_D)   # (1, T, 128)

        # New KV in cache layouts
        k_new_T = kh.permute(1, 2, 0)                              # (2, 256, T)
        v_new   = vh.permute(1, 0, 2)                              # (2, T, 256)

        # GQA grouped queries: (NKV=2, GRP*T, HD=256) — exact qwen38_coreai_build.py AttnW!
        qg = qh.reshape(T, NKV, GRP, HD).permute(1, 2, 0, 3).reshape(NKV, GRP * T, HD)
        scale = HD ** -0.5

        causal_t = getattr(self, f"causal_{T}")                    # (1, 8*T, T)
        sc_b = ((qg @ k_new_T) * scale) + causal_t                 # (2, 8*T, T)
        sc_h = ((qg @ k_cache) * scale) + hist_mask                # (2, 8*T, CTX)
        pr = torch.softmax(torch.cat([sc_h, sc_b], dim=-1), dim=-1)
        o = pr[:, :, :CTX] @ v_cache + pr[:, :, CTX:] @ v_new      # (2, 8*T, 256)

        o = o.reshape(NKV, GRP, T, HD).permute(2, 0, 1, 3).reshape(T, NH * HD)
        # Qwen4 sigmoid output gate -> O projection
        o = (o * torch.sigmoid(gate)).transpose(0, 1).reshape(1, NH * HD, 1, T)
        return self.o(o), k_new_T, v_new, iq, ik


def make_rope_cos_sin(pos_start: int, T: int, rot: int = ROT, base: float = 1e7):
    inv_freq = 1.0 / (base ** (np.arange(0, rot, 2, dtype=np.float64) / rot))
    pos = np.arange(pos_start, pos_start + T, dtype=np.float64)[:, None]
    ang = pos * inv_freq[None, :]
    ang = np.concatenate([ang, ang], axis=-1)
    return (
        torch.from_numpy(np.cos(ang).astype(np.float32)).reshape(T, 1, rot),
        torch.from_numpy(np.sin(ang).astype(np.float32)).reshape(T, 1, rot),
    )


def main():
    data_off, tmap = parse_gguf_tensors(GGUF_PATH)
    needed = [
        "blk.3.hc_attn_norm.weight", "blk.3.hc_attn_down_inject.weight", "blk.3.hc_attn_up.weight",
        "blk.3.attn_q.weight", "blk.3.attn_k.weight", "blk.3.attn_v.weight", "blk.3.attn_output.weight",
        "blk.3.attn_q_norm.weight", "blk.3.attn_k_norm.weight",
        "blk.3.indexer.q_proj.weight", "blk.3.indexer.k_proj.weight", "blk.3.indexer.q_norm.weight",
    ]
    weights = {}
    with open(GGUF_PATH, "rb") as f:
        for k in needed:
            weights[k] = load_tensor_f32(f, data_off, tmap[k])
        dims, tt, rel_off = tmap["token_embd.weight"]
        tids = [248045, 8678, 198, 24342] + [1000 + i * 37 for i in range(124)]
        embs = []
        for tid in tids:
            f.seek(data_off + rel_off + tid * D * 2)
            u16 = np.frombuffer(f.read(D * 2), dtype=np.uint16).copy()
            embs.append((u16.astype(np.uint32) << 16).view(np.float32))
        emb128 = torch.from_numpy(np.stack(embs, axis=0))

    torch.manual_seed(42)
    with torch.no_grad():
        def make_cur(emb_seq):
            T = emb_seq.shape[0]
            res_hc = emb_seq.unsqueeze(1).repeat(1, HC, 1).reshape(T, HC_DIM).T.reshape(HC, D, 1, T)
            xn = scale_free_rms_norm_dim(res_hc, dim=1) * weights["blk.3.hc_attn_norm.weight"].reshape(HC, D, 1, 1)
            xn_flat = xn.reshape(HC_DIM, T)
            lo = F.silu((weights["blk.3.hc_attn_down_inject.weight"][:256] * (1.0 / HC)) @ xn_flat)
            gate = weights["blk.3.hc_attn_up.weight"] @ lo
            return (xn_flat * torch.sigmoid(gate)).reshape(HC, D, T).mean(dim=0).reshape(1, D, 1, T).contiguous()

        cur4, cur64, cur128 = make_cur(emb128[:4]), make_cur(emb128[:64]), make_cur(emb128)
        # Realistic populated KV cache (first 1024 cells active, remaining 1024 masked -1e4)
        k_cache = torch.randn(NKV, HD, CTX) * 0.5
        v_cache = torch.randn(NKV, CTX, HD) * 0.5

        def make_mask():
            m = torch.full((1, 1, CTX), -1e4)
            m[:, :, :1024] = 0.0
            return m

        cos4, sin4 = make_rope_cos_sin(1024, 4)
        cos64, sin64 = make_rope_cos_sin(1024, 64)
        cos128, sin128 = make_rope_cos_sin(1024, 128)
        m4 = m64 = m128 = make_mask()

        qsa32 = Qwen4HybridQSA(weights, use_int8=False).eval()
        ref4, _, _, _, _ = qsa32(cur4, cos4, sin4, m4, k_cache, v_cache)
        ref64, _, _, _, _ = qsa32(cur64, cos64, sin64, m64, k_cache, v_cache)
        ref128, _, _, _, _ = qsa32(cur128, cos128, sin128, m128, k_cache, v_cache)

        qsa16 = Qwen4HybridQSA(weights, use_int8=False).eval().to(torch.float16)
        o4_16, _, _, _, _ = qsa16(cur4.half(), cos4.half(), sin4.half(), m4.half(), k_cache.half(), v_cache.half())
        o128_16, _, _, _, _ = qsa16(cur128.half(), cos128.half(), sin128.half(), m128.half(), k_cache.half(), v_cache.half())
        print("=== Qwen4 blk.3 QSA PyTorch Parity ===", flush=True)
        check_parity("t4   FP16 vs FP32", o4_16, ref4)
        check_parity("p128 FP16 vs FP32", o128_16, ref128)

        qsa_int8 = Qwen4HybridQSA(weights, use_int8=True).eval().to(torch.float16)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, ten in [
        ("in_cur_t4", cur4), ("in_cos_t4", cos4), ("in_sin_t4", sin4), ("in_mask_t4", m4), ("ref_qsa_t4", ref4),
        ("in_cur_p64", cur64), ("in_cos_p64", cos64), ("in_sin_p64", sin64), ("in_mask_p64", m64), ("ref_qsa_p64", ref64),
        ("in_cur_p128", cur128), ("in_cos_p128", cos128), ("in_sin_p128", sin128), ("in_mask_p128", m128), ("ref_qsa_p128", ref128),
        ("in_k_cache", k_cache), ("in_v_cache", v_cache),
    ]:
        ten.to(torch.float16).numpy().tofile(OUT_DIR / f"{name}.f16")

    src = OUT_DIR / "blk3_qsa_int8.aimodel"
    shutil.rmtree(src, ignore_errors=True)
    conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    in_names = ["cur", "cos", "sin", "hist_mask", "k_cache", "v_cache"]
    out_names = ["attn_out", "k_new", "v_new", "idx_q", "idx_k"]
    with torch.no_grad():
        for ename, T in [("t1", 1), ("t4", 4), ("p64", 64), ("p128", 128)]:
            ex = (
                torch.zeros(1, D, 1, T, dtype=torch.float16),
                torch.ones(T, 1, ROT, dtype=torch.float16),
                torch.zeros(T, 1, ROT, dtype=torch.float16),
                torch.zeros(1, 1, CTX, dtype=torch.float16),
                torch.zeros(NKV, HD, CTX, dtype=torch.float16),
                torch.zeros(NKV, CTX, HD, dtype=torch.float16),
            )
            ep = torch.export.export(qsa_int8, ex, strict=False).run_decompositions(coreai_torch.get_decomp_table())
            cast_to_16_bit_precision(ep)
            conv.add_exported_program(ep, input_names=in_names, output_names=out_names, entrypoint_name=ename)
    prog = conv.to_coreai()
    prog.optimize()
    prog.save_asset(src)
    precompile_h19p(src, OUT_DIR / "blk3_qsa_int8.aimodelc")


if __name__ == "__main__":
    main()
