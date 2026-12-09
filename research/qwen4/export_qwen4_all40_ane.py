#!/usr/bin/env python3
"""Export & offline-precompile ALL 41 real-weight dense layers (30 GDN + 10 QSA + 1 MTP QSA, each with fused ShExp)
+ 16-split LM Head from original BF16 (Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf) into QCONV_INT8 iOS h19p .aimodelc!
Also packs all small Metal-side control tensors (mHC, Router gates, PLE blk.1, output_hc, MTP nextn) into
small_weights.bin + manifest.json for our Standalone Hybrid ANE + Metal 4 Qwen4-35B-A3B Engine.

Writes ONLY to /Volumes/SSD4TB/Qwen4-35B-A3B/ane_h19p_int8/ (ZERO bytes on M6 /!).
Verifies 100% mps.fullyPlacedOnANE + mps.noGPUActivity on EVERY single compiled package!

Usage:
  python export_qwen4_all40_ane.py --layers 0,3 --lm-head     # quick smoke check
  python export_qwen4_all40_ane.py --all --workers 4          # full 41L + LM head + small_weights.bin
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
import shutil
import struct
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
    parse_gguf_tensors, load_tensor_f32,
)
from export_real_blk0_gdn_only import (
    GDN_SQ, GDN_SV, C_SUB, ane_silu, ane_softplus, tri, inv_unit_lower,
)
from export_qwen4_hybrid_blk0 import Int8Conv
from export_qwen4_qsa_blk3 import (
    NH, NKV, GRP, HD, ROT, IDX_H, IDX_D, CTX, tri_causal_mask, rms_last,
)

OUT_ROOT = Path("/Volumes/SSD4TB/Qwen4-35B-A3B/ane_h19p_int8")
VOCAB = 248320


def is_qsa_layer(il: int) -> bool:
    return (il % 4 == 3) or (il == 40)


class LayerGDN(nn.Module):
    def __init__(self, weights: dict[str, torch.Tensor], il: int):
        super().__init__()
        p = f"blk.{il}."
        w_qkvz = weights[p + "attn_qkv_gate.weight"]
        w_ba = weights[p + "ssm_beta_alpha.weight"]
        self.qkv = Int8Conv(w_qkvz[:CDIM])
        self.z = Int8Conv(w_qkvz[CDIM:])
        self.b = nn.Conv2d(D, NV, 1, bias=False)
        self.a = nn.Conv2d(D, NV, 1, bias=False)
        with torch.no_grad():
            self.b.weight.copy_(w_ba[:NV].reshape(NV, D, 1, 1))
            self.a.weight.copy_(w_ba[NV:].reshape(NV, D, 1, 1))
        self.out = Int8Conv(weights[p + "ssm_out.weight"])
        self.register_buffer("cw", weights[p + "ssm_conv1d.weight"].reshape(CDIM, 1, 1, 4))
        self.register_buffer("neg_a", weights[p + "ssm_a"].reshape(NV, 1, 1))
        self.register_buffer("dt", weights[p + "ssm_dt.bias"].reshape(NV, 1, 1))
        self.register_buffer("normw", weights[p + "ssm_norm.weight"])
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
        return self.out(o), new_conv_state, new_rec


class LayerQSA(nn.Module):
    def __init__(self, weights: dict[str, torch.Tensor], il: int):
        super().__init__()
        p = f"blk.{il}."
        self.q = Int8Conv(weights[p + "attn_q.weight"])
        self.k = Int8Conv(weights[p + "attn_k.weight"])
        self.v = Int8Conv(weights[p + "attn_v.weight"])
        self.o = Int8Conv(weights[p + "attn_output.weight"])
        self.idx_q = nn.Conv2d(D, IDX_H * IDX_D, 1, bias=False)
        self.idx_k = nn.Conv2d(D, IDX_D, 1, bias=False)
        with torch.no_grad():
            self.idx_q.weight.copy_(weights[p + "indexer.q_proj.weight"].reshape(IDX_H * IDX_D, D, 1, 1))
            self.idx_k.weight.copy_(weights[p + "indexer.k_proj.weight"].reshape(IDX_D, D, 1, 1))
        self.register_buffer("qn", weights[p + "attn_q_norm.weight"])
        self.register_buffer("kn", weights[p + "attn_k_norm.weight"])
        self.register_buffer("idx_qn", weights[p + "indexer.q_norm.weight"])
        for T in (1, 4, 64, 128):
            m = tri_causal_mask(T).unsqueeze(0).repeat(GRP, 1, 1).reshape(1, GRP * T, T)
            self.register_buffer(f"causal_{T}", m)

    def forward(self, cur, cos, sin, hist_mask, k_cache, v_cache):
        T = cur.shape[-1]
        def tmajor(x, c):
            return x.reshape(c, T).transpose(0, 1)
        q_full = tmajor(self.q(cur), 2 * NH * HD).reshape(T, NH, 2 * HD)
        qh = rms_last(q_full[:, :, :HD], self.qn)
        gate = q_full[:, :, HD:].reshape(T, NH * HD)
        kh = rms_last(tmajor(self.k(cur), NKV * HD).reshape(T, NKV, HD), self.kn)
        vh = tmajor(self.v(cur), NKV * HD).reshape(T, NKV, HD)

        def apply_rope(t):
            r, rest = t[..., :ROT], t[..., ROT:]
            r_rot = r * cos + torch.cat([-r[..., ROT // 2 :], r[..., : ROT // 2]], dim=-1) * sin
            return torch.cat([r_rot, rest], dim=-1)

        qh, kh = apply_rope(qh), apply_rope(kh)
        iq = rms_last(tmajor(self.idx_q(cur), IDX_H * IDX_D).reshape(T, IDX_H, IDX_D), self.idx_qn)
        iq = apply_rope(iq).permute(1, 0, 2)
        ik = tmajor(self.idx_k(cur), IDX_D).reshape(1, T, IDX_D)

        k_new_T = kh.permute(1, 2, 0)
        v_new = vh.permute(1, 0, 2)
        qg = qh.reshape(T, NKV, GRP, HD).permute(1, 2, 0, 3).reshape(NKV, GRP * T, HD)
        scale = HD ** -0.5

        sc_b = ((qg @ k_new_T) * scale) + getattr(self, f"causal_{T}")
        sc_h = ((qg @ k_cache) * scale) + hist_mask
        pr = torch.softmax(torch.cat([sc_h, sc_b], dim=-1), dim=-1)
        o = pr[:, :, :CTX] @ v_cache + pr[:, :, CTX:] @ v_new
        o = o.reshape(NKV, GRP, T, HD).permute(2, 0, 1, 3).reshape(T, NH * HD)
        o = (o * torch.sigmoid(gate)).transpose(0, 1).reshape(1, NH * HD, 1, T)
        return self.o(o), k_new_T, v_new, iq, ik


class LayerShExp(nn.Module):
    def __init__(self, weights: dict[str, torch.Tensor], il: int):
        super().__init__()
        p = f"blk.{il}."
        w_gu = torch.cat([weights[p + "ffn_gate_shexp.weight"], weights[p + "ffn_up_shexp.weight"]], dim=0)
        self.gu = Int8Conv(w_gu)
        self.down = Int8Conv(weights[p + "ffn_down_shexp.weight"])
        self.s_gate = nn.Conv2d(D, 1, 1, bias=False)
        with torch.no_grad():
            self.s_gate.weight.copy_(weights[p + "ffn_gate_inp_shexp.weight"].reshape(1, D, 1, 1))

    def forward(self, h):
        gu = self.gu(h)
        g, u = gu[:, :512], gu[:, 512:]
        return self.down(ane_silu(g) * u) * torch.sigmoid(self.s_gate(h))


class LMHeadInt8(nn.Module):
    """16-split QCONV_INT8 LM Head (248320 x 2048 -> 16 x 15520 convs <= 16384 max ANE channels)."""
    def __init__(self, w_out: torch.Tensor, parts: int = 16):
        super().__init__()
        step = -(-VOCAB // parts)
        self.parts = nn.ModuleList([Int8Conv(w_out[a : min(a + step, VOCAB)]) for a in range(0, VOCAB, step)])

    def forward(self, h):
        # h: (1, 2048, 1, T) -> logits: (T, 248320)
        T = h.shape[-1]
        return torch.cat([p(h).reshape(-1, T).transpose(0, 1) for p in self.parts], dim=1)


def compile_h19p(src: Path, dst: Path, expected_fns: int) -> tuple[float, int, int]:
    shutil.rmtree(dst, ignore_errors=True)
    cmd = [
        "xcrun", "coreai-build", "compile", str(src),
        "--output", str(dst),
        "--platform", "iOS",
        "--preferred-compute", "neural-engine",
        "--architecture", "h19p",
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0 or not dst.exists():
        lines = [l for l in (p.stdout + p.stderr).splitlines() if not l.startswith("objc[")]
        raise RuntimeError(f"coreai-build failed for {src.name}: " + "\n".join(lines[-25:]))
    pkg_dir = dst / "main-h19p-delegates" / "MPSGraph" / "mpsExecutable.mpsgraphpackage"
    raw = b"".join(f.read_bytes() for f in pkg_dir.iterdir() if f.is_file())
    n_ane = raw.count(b"<string>mps.fullyPlacedOnANE</string>")
    n_nogpu = raw.count(b"<string>mps.noGPUActivity</string>")
    sz = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file()) / 1e6
    shutil.rmtree(src, ignore_errors=True)
    if n_ane != expected_fns or n_nogpu != expected_fns:
        raise RuntimeError(f"{dst.name}: expected {expected_fns} fullyPlacedOnANE, got ane={n_ane} nogpu={n_nogpu}!")
    return sz, n_ane, n_nogpu


def export_one_layer(il: int, data_off: int, tmap: dict) -> tuple[int, str, float, float]:
    t0 = time.time()
    p = f"blk.{il}."
    qsa = is_qsa_layer(il)
    keys = [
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
    weights = {}
    with open(GGUF_PATH, "rb") as f:
        for k in keys:
            weights[k] = load_tensor_f32(f, data_off, tmap[k])

    mixer = (LayerQSA(weights, il) if qsa else LayerGDN(weights, il)).eval().to(torch.float16)
    shexp = LayerShExp(weights, il).eval().to(torch.float16)

    tag = f"L{il:02d}_{'qsa' if qsa else 'gdn'}"
    src = OUT_ROOT / f"{tag}.aimodel"
    dst = OUT_ROOT / f"{tag}.aimodelc"
    shutil.rmtree(src, ignore_errors=True)

    conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    # MTP (blk.40) only needs t1 & t4; trunk layers need t1, t4, p64, p128 + fused sh_t1, sh_t4, sh_p64, sh_p128!
    shapes = [("t1", 1), ("t4", 4)] if il == 40 else [("t1", 1), ("t4", 4), ("p64", 64), ("p128", 128)]
    with torch.no_grad():
        for ename, T in shapes:
            if qsa:
                ex = (
                    torch.zeros(1, D, 1, T, dtype=torch.float16),
                    torch.ones(T, 1, ROT, dtype=torch.float16),
                    torch.zeros(T, 1, ROT, dtype=torch.float16),
                    torch.zeros(1, 1, CTX, dtype=torch.float16),
                    torch.zeros(NKV, HD, CTX, dtype=torch.float16),
                    torch.zeros(NKV, CTX, HD, dtype=torch.float16),
                )
                in_names = ["cur", "cos", "sin", "hist_mask", "k_cache", "v_cache"]
                out_names = ["attn_out", "k_new", "v_new", "idx_q", "idx_k"]
            else:
                ex = (
                    torch.zeros(1, D, 1, T, dtype=torch.float16),
                    torch.zeros(1, CDIM, 1, 3, dtype=torch.float16),
                    torch.zeros(NV, DK, DV, dtype=torch.float16),
                )
                in_names = ["cur", "conv_state", "rec_state"]
                out_names = ["gdn_out", "new_conv_state", "new_rec_state"]
            ep = torch.export.export(mixer, ex, strict=False).run_decompositions(coreai_torch.get_decomp_table())
            cast_to_16_bit_precision(ep)
            conv.add_exported_program(ep, input_names=in_names, output_names=out_names, entrypoint_name=ename)

        for ename, T in shapes:
            ex = (torch.zeros(1, D, 1, T, dtype=torch.float16),)
            ep = torch.export.export(shexp, ex, strict=False).run_decompositions(coreai_torch.get_decomp_table())
            cast_to_16_bit_precision(ep)
            conv.add_exported_program(ep, input_names=["h"], output_names=["sh_out"], entrypoint_name=f"sh_{ename}")

    prog = conv.to_coreai()
    prog.optimize()
    prog.save_asset(src)
    sz, _, _ = compile_h19p(src, dst, expected_fns=len(shapes) * 2)
    return il, dst.name, sz, time.time() - t0


def export_lm_head(data_off: int, tmap: dict) -> tuple[str, float, float]:
    t0 = time.time()
    with open(GGUF_PATH, "rb") as f:
        w_out = load_tensor_f32(f, data_off, tmap["output.weight"])
    head = LMHeadInt8(w_out, parts=16).eval().to(torch.float16)
    src = OUT_ROOT / "lm_head_int8.aimodel"
    dst = OUT_ROOT / "lm_head_int8.aimodelc"
    shutil.rmtree(src, ignore_errors=True)
    conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    with torch.no_grad():
        for ename, T in [("t1", 1), ("t4", 4)]:
            ep = torch.export.export(head, (torch.zeros(1, D, 1, T, dtype=torch.float16),), strict=False).run_decompositions(coreai_torch.get_decomp_table())
            cast_to_16_bit_precision(ep)
            conv.add_exported_program(ep, input_names=["h"], output_names=["logits"], entrypoint_name=ename)
    prog = conv.to_coreai()
    prog.optimize()
    prog.save_asset(src)
    sz, _, _ = compile_h19p(src, dst, expected_fns=2)
    return dst.name, sz, time.time() - t0


def export_small_weights(data_off: int, tmap: dict):
    """Pack all small Metal-side control tensors (mHC, Router gates, PLE blk.1, output_hc, MTP nextn) in FP16/F32."""
    t0 = time.time()
    small_keys = [
        "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight",
        "blk.1.ple_conv1d.weight", "blk.1.ple_key.weight", "blk.1.ple_value.weight",
        "blk.1.ple_norm_conv.weight", "blk.1.ple_norm_key.weight", "blk.1.ple_norm_query.weight",
        "blk.40.nextn.eh_proj.weight", "blk.40.nextn.enorm.weight", "blk.40.nextn.hnorm.weight",
        "blk.40.nextn.hc_head_norm.weight", "blk.40.nextn.hc_head_down.weight", "blk.40.nextn.hc_head_up.weight",
    ]
    for il in range(41):
        p = f"blk.{il}."
        small_keys += [
            p + "hc_attn_norm.weight", p + "hc_attn_down_inject.weight", p + "hc_attn_up.weight",
            p + "hc_ffn_norm.weight", p + "hc_ffn_down_inject.weight", p + "hc_ffn_up.weight",
            p + "ffn_gate_inp.weight",
        ]
        if is_qsa_layer(il):
            small_keys.append(p + "indexer.k_norm.weight")

    bin_path = OUT_ROOT / "small_weights.bin"
    manifest = {}
    off = 0
    with open(GGUF_PATH, "rb") as fin, open(bin_path, "wb") as fout:
        for k in small_keys:
            ten = load_tensor_f32(fin, data_off, tmap[k])
            is_f32 = (ten.ndim == 1) or ("ffn_gate_inp" in k) or ("norm" in k)
            is_q8 = (not is_f32) and ("hc_attn_" in k or "hc_ffn_" in k)
            pad = (-off) % 64
            if pad:
                fout.write(b"\x00" * pad)
                off += pad
            if is_q8:
                # Per-row symmetric INT8 + F32 scale (matches ISTA Q8_0 for hc_* -> halves RAM from 858 -> ~435 MB!)
                s = (ten.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
                q = (ten / s.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8).numpy()
                raw_q = np.ascontiguousarray(q).tobytes()
                raw_s = np.ascontiguousarray(s.numpy().astype(np.float32)).tobytes()
                fout.write(raw_q)
                q_off = off
                off += len(raw_q)
                pad2 = (-off) % 64
                if pad2:
                    fout.write(b"\x00" * pad2)
                    off += pad2
                fout.write(raw_s)
                s_off = off
                off += len(raw_s)
                manifest[k] = {
                    "offset": q_off,
                    "scale_offset": s_off,
                    "nbytes": len(raw_q),
                    "shape": list(q.shape),
                    "dtype": "q8",
                }
            else:
                arr = ten.numpy().astype(np.float32 if is_f32 else np.float16)
                raw = np.ascontiguousarray(arr).tobytes()
                fout.write(raw)
                manifest[k] = {
                    "offset": off,
                    "nbytes": len(raw),
                    "shape": list(arr.shape),
                    "dtype": "f32" if is_f32 else "f16",
                }
                off += len(raw)

    (OUT_ROOT / "small_weights_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[SMALL WEIGHTS] {len(manifest)} tensors -> {bin_path.name}: {off/1e6:.1f} MB in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=str, default="", help="Comma-separated layer indices (e.g. 0,3)")
    ap.add_argument("--all", action="store_true", help="Export all 41 layers + LM head + small_weights.bin")
    ap.add_argument("--lm-head", action="store_true")
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    data_off, tmap = parse_gguf_tensors(GGUF_PATH)
    layers = list(range(41)) if args.all else ([int(x) for x in args.layers.split(",") if x.strip()] if args.layers else [])

    t_all = time.time()
    total_mb = 0.0
    if layers:
        if args.workers <= 1 or len(layers) == 1:
            for il in layers:
                _, name, sz, el = export_one_layer(il, data_off, tmap)
                total_mb += sz
                print(f"  [OK h19p 100% ANE] {name:18s} {sz:5.1f} MB ({el:.1f}s)", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(export_one_layer, il, data_off, tmap): il for il in layers}
                for fut in as_completed(futs):
                    il, name, sz, el = fut.result()
                    total_mb += sz
                    print(f"  [OK h19p 100% ANE] {name:18s} {sz:5.1f} MB ({el:.1f}s)", flush=True)

    if args.all or args.lm_head:
        name, sz, el = export_lm_head(data_off, tmap)
        total_mb += sz
        print(f"  [OK h19p 100% ANE] {name:18s} {sz:5.1f} MB ({el:.1f}s)", flush=True)

    if args.all or args.small:
        export_small_weights(data_off, tmap)

    print(f"=== DONE: {total_mb:.1f} MB precompiled h19p .aimodelc in {time.time()-t_all:.1f}s -> {OUT_ROOT} ===", flush=True)


if __name__ == "__main__":
    main()
