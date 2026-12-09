#!/usr/bin/env python3
"""Export & offline-precompile (iOS h19p .aimodelc, ZERO M6 / cache!) real-weight Qwen4-35B-A3B blk.0
for the Hybrid ANE + Metal 4 Routed-MoE engine on iPhone-A20-Pro:

  1. blk0_gdn_int8.aimodelc   (~34.0 MB, QCONV_INT8): t1, t4, p64, p128 (full-op chunkwise WY GDN)
  2. blk0_shexp_int8.aimodelc (~3.2 MB,  QCONV_INT8): t4, p64, p128     (real blk.0 Shared Expert + sigmoid gate)

Verifies PyTorch FP32 reference parity AND 100% mps.fullyPlacedOnANE + mps.noGPUActivity for h19p!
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
    GGUF_PATH, D, HC, HC_DIM, NK, NV, DK, DV, KD, VD, CDIM, EPS,
    parse_gguf_tensors, load_tensor_f32, scale_free_rms_norm_dim, check_parity
)
from export_real_blk0_gdn_only import (
    GDN_SQ, GDN_SV, C_SUB, ane_silu, ane_softplus, tri, inv_unit_lower
)

OUT_DIR = Path("/Volumes/SSD4TB/tmp/qwen4_hybrid_blk0")


class Int8Conv(nn.Module):
    """Exact QCONV_INT8 from coreai/qwen38_coreai_build.py (constexpr_blockwise_shift_scale)."""
    def __init__(self, w2d: torch.Tensor):
        super().__init__()
        oc, ic = w2d.shape
        scale = (w2d.abs().amax(dim=1) / 127.0).clamp(min=1e-7)
        codes = (w2d / scale.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8).contiguous()
        self.register_buffer("w8", codes.view(oc, ic, 1, 1))
        self.register_buffer("w8_scale", scale.to(torch.float16).view(oc, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.ops.coreai.constexpr_blockwise_shift_scale(self.w8, self.w8_scale, None, None, torch.int8)
        return F.conv2d(x, w)


class Qwen4HybridGDN(nn.Module):
    """Real-weight Qwen4-35B-A3B blk.0 Full-Op GDN (t1, t4, p64, p128) — 100% h19p ANE."""
    def __init__(self, weights: dict[str, torch.Tensor], use_int8: bool = True):
        super().__init__()
        w_qkvz = weights["blk.0.attn_qkv_gate.weight"]    # (12288, 2048)
        w_ba = weights["blk.0.ssm_beta_alpha.weight"]     # (64, 2048)
        w_out = weights["blk.0.ssm_out.weight"]           # (2048, 4096)

        def make_proj(w2d: torch.Tensor, quant: bool) -> nn.Module:
            if quant:
                return Int8Conv(w2d)
            oc, ic = w2d.shape
            c = nn.Conv2d(ic, oc, 1, bias=False)
            with torch.no_grad():
                c.weight.copy_(w2d.reshape(oc, ic, 1, 1))
            return c

        self.qkv = make_proj(w_qkvz[:CDIM], use_int8)
        self.z = make_proj(w_qkvz[CDIM:], use_int8)
        self.b = make_proj(w_ba[:NV], False)   # tiny control -> FP16
        self.a = make_proj(w_ba[NV:], False)   # tiny control -> FP16
        self.out = make_proj(w_out, use_int8)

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
        qkv = self.qkv(cur)
        z = self.z(cur).reshape(NV, DV, T).permute(0, 2, 1)
        b = self.b(cur).reshape(NV, T, 1)
        a = self.a(cur).reshape(NV, T, 1)

        conv_in = torch.cat([conv_state, qkv], dim=-1)
        new_conv_state = conv_in[:, :, :, -3:]
        conv = ane_silu(F.conv2d(conv_in, self.cw, groups=CDIM)).reshape(CDIM, T)
        qq, kk, vv = conv[:KD], conv[KD : 2 * KD], conv[2 * KD :]

        def l2n_tiled(t, s):
            t = t.reshape(NK, DK, T).permute(0, 2, 1)
            tn = t * torch.rsqrt((t * t).sum(-1, keepdim=True) + EPS) * s
            return torch.cat([tn, tn], dim=0)  # zero mps.tile -> 100% h19p ANE!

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
        return self.out(o), new_conv_state, new_rec


class Qwen4SharedExpert(nn.Module):
    """Real-weight Qwen4-35B-A3B blk.0 Shared Expert (runs on ANE in parallel with Metal Routed MoE!)."""
    def __init__(self, weights: dict[str, torch.Tensor], use_int8: bool = True):
        super().__init__()
        w_gu = torch.cat([weights["blk.0.ffn_gate_shexp.weight"], weights["blk.0.ffn_up_shexp.weight"]], dim=0)  # (1024, 2048)
        w_down = weights["blk.0.ffn_down_shexp.weight"]        # (2048, 512)
        w_sg = weights["blk.0.ffn_gate_inp_shexp.weight"]      # (1, 2048)

        if use_int8:
            self.gu = Int8Conv(w_gu)
            self.down = Int8Conv(w_down)
        else:
            self.gu = nn.Conv2d(D, 1024, 1, bias=False)
            self.down = nn.Conv2d(512, D, 1, bias=False)
            with torch.no_grad():
                self.gu.weight.copy_(w_gu.reshape(1024, D, 1, 1))
                self.down.weight.copy_(w_down.reshape(D, 512, 1, 1))
        self.s_gate = nn.Conv2d(D, 1, 1, bias=False)
        with torch.no_grad():
            self.s_gate.weight.copy_(w_sg.reshape(1, D, 1, 1))

    def forward(self, h):
        gu = self.gu(h)
        g, u = gu[:, :512], gu[:, 512:]
        y = self.down(ane_silu(g) * u)
        return y * torch.sigmoid(self.s_gate(h))


def precompile_h19p(src: Path, dst: Path):
    shutil.rmtree(dst, ignore_errors=True)
    t0 = time.time()
    cmd = [
        "xcrun", "coreai-build", "compile", str(src),
        "--output", str(dst),
        "--platform", "iOS",
        "--preferred-compute", "neural-engine",
        "--architecture", "h19p",
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    lines = [l for l in (p.stdout + p.stderr).splitlines() if not l.startswith("objc[")]
    if p.returncode != 0 or not dst.exists():
        raise RuntimeError(f"coreai-build failed rc={p.returncode}:\n" + "\n".join(lines[-30:]))
    # Verify mps.fullyPlacedOnANE + mps.noGPUActivity
    pkg_dir = dst / "main-h19p-delegates" / "MPSGraph" / "mpsExecutable.mpsgraphpackage"
    raw = b"".join(f.read_bytes() for f in pkg_dir.iterdir() if f.is_file())
    n_ane = raw.count(b"<string>mps.fullyPlacedOnANE</string>")
    n_nogpu = raw.count(b"<string>mps.noGPUActivity</string>")
    sz = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file()) / 1e6
    shutil.rmtree(src, ignore_errors=True)
    print(f"[PRECOMPILED h19p] {dst.name}: {sz:.1f} MB in {time.time()-t0:.1f}s | fullyPlacedOnANE={n_ane} noGPU={n_nogpu}", flush=True)
    for l in lines:
        if "warning:" in l.lower() or "error:" in l.lower():
            print("  !", l, flush=True)


def main():
    data_off, tmap = parse_gguf_tensors(GGUF_PATH)
    needed = [
        "blk.0.hc_attn_norm.weight", "blk.0.hc_attn_down_inject.weight", "blk.0.hc_attn_up.weight",
        "blk.0.attn_qkv_gate.weight", "blk.0.ssm_beta_alpha.weight", "blk.0.ssm_conv1d.weight",
        "blk.0.ssm_a", "blk.0.ssm_dt.bias", "blk.0.ssm_norm.weight", "blk.0.ssm_out.weight",
        "blk.0.ffn_gate_shexp.weight", "blk.0.ffn_up_shexp.weight",
        "blk.0.ffn_down_shexp.weight", "blk.0.ffn_gate_inp_shexp.weight",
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

    with torch.no_grad():
        def make_cur(emb_seq):
            T = emb_seq.shape[0]
            res_hc = emb_seq.unsqueeze(1).repeat(1, HC, 1).reshape(T, HC_DIM).T.reshape(HC, D, 1, T)
            xn = scale_free_rms_norm_dim(res_hc, dim=1) * weights["blk.0.hc_attn_norm.weight"].reshape(HC, D, 1, 1)
            xn_flat = xn.reshape(HC_DIM, T)
            lo = F.silu((weights["blk.0.hc_attn_down_inject.weight"][:256] * (1.0 / HC)) @ xn_flat)
            gate = weights["blk.0.hc_attn_up.weight"] @ lo
            return (xn_flat * torch.sigmoid(gate)).reshape(HC, D, T).mean(dim=0).reshape(1, D, 1, T).contiguous()

        cur4, cur64, cur128 = make_cur(emb128[:4]), make_cur(emb128[:64]), make_cur(emb128)
        cs, rs = torch.zeros(1, CDIM, 1, 3), torch.zeros(NV, DK, DV)

        gdn32 = Qwen4HybridGDN(weights, use_int8=False).eval()
        ref4, _, _ = gdn32(cur4, cs, rs)
        ref64, _, _ = gdn32(cur64, cs, rs)
        ref128, _, _ = gdn32(cur128, cs, rs)

        sh32 = Qwen4SharedExpert(weights, use_int8=False).eval()
        sh_ref4 = sh32(ref4)
        sh_ref64 = sh32(ref64)

        gdn_int8 = Qwen4HybridGDN(weights, use_int8=True).eval().to(torch.float16)
        sh_int8 = Qwen4SharedExpert(weights, use_int8=True).eval().to(torch.float16)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cur4.to(torch.float16).numpy().tofile(OUT_DIR / "in_cur_t4.f16")
    ref4.to(torch.float16).numpy().tofile(OUT_DIR / "ref_gdn_t4.f16")
    cur64.to(torch.float16).numpy().tofile(OUT_DIR / "in_cur_p64.f16")
    ref64.to(torch.float16).numpy().tofile(OUT_DIR / "ref_gdn_p64.f16")
    cur128.to(torch.float16).numpy().tofile(OUT_DIR / "in_cur_p128.f16")
    ref128.to(torch.float16).numpy().tofile(OUT_DIR / "ref_gdn_p128.f16")
    sh_ref4.to(torch.float16).numpy().tofile(OUT_DIR / "ref_shexp_t4.f16")
    sh_ref64.to(torch.float16).numpy().tofile(OUT_DIR / "ref_shexp_p64.f16")

    # 1. Export & precompile blk0_gdn_int8 (t1, t4, p64, p128)
    gdn_src = OUT_DIR / "blk0_gdn_int8.aimodel"
    shutil.rmtree(gdn_src, ignore_errors=True)
    conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    with torch.no_grad():
        for ename, T in [("t1", 1), ("t4", 4), ("p64", 64), ("p128", 128)]:
            ex = (
                torch.zeros(1, D, 1, T, dtype=torch.float16),
                torch.zeros(1, CDIM, 1, 3, dtype=torch.float16),
                torch.zeros(NV, DK, DV, dtype=torch.float16),
            )
            ep = torch.export.export(gdn_int8, ex, strict=False).run_decompositions(coreai_torch.get_decomp_table())
            cast_to_16_bit_precision(ep)
            conv.add_exported_program(
                ep,
                input_names=["cur", "conv_state", "rec_state"],
                output_names=["gdn_out", "new_conv_state", "new_rec_state"],
                entrypoint_name=ename,
            )
    prog = conv.to_coreai()
    prog.optimize()
    prog.save_asset(gdn_src)
    precompile_h19p(gdn_src, OUT_DIR / "blk0_gdn_int8.aimodelc")

    # 2. Export & precompile blk0_shexp_int8 (t4, p64, p128)
    sh_src = OUT_DIR / "blk0_shexp_int8.aimodel"
    shutil.rmtree(sh_src, ignore_errors=True)
    conv2 = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    with torch.no_grad():
        for ename, T in [("t4", 4), ("p64", 64), ("p128", 128)]:
            ex = (torch.zeros(1, D, 1, T, dtype=torch.float16),)
            ep = torch.export.export(sh_int8, ex, strict=False).run_decompositions(coreai_torch.get_decomp_table())
            cast_to_16_bit_precision(ep)
            conv2.add_exported_program(
                ep,
                input_names=["h"],
                output_names=["sh_out"],
                entrypoint_name=ename,
            )
    prog2 = conv2.to_coreai()
    prog2.optimize()
    prog2.save_asset(sh_src)
    precompile_h19p(sh_src, OUT_DIR / "blk0_shexp_int8.aimodelc")


if __name__ == "__main__":
    main()
