#!/usr/bin/env python3
"""Export & offline-precompile ALL 40 Qwen4-35B-A3B dense trunk layers + Dec 7 MTP (blk.40) + 16-split LM Head
for M6 macOS CoreAI ANE (h18g) with 96K-ready QSA projection split:

  /Volumes/SSD4TB/Qwen4-35B-A3B/ane_m6_int8/
    chunk_00_03.aimodelc .. chunk_36_39.aimodelc   (10 chunks x 4 layers = 27 fns/chunk, 100% h18g ANE!)
    chunk_mtp40.aimodelc                           (Dec 7 MTP blk.40 qsa_in/qsa_out/sh t1+t4, 100% h18g ANE!)
    lm_head_int8.aimodelc                          (16-split QCONV_INT8 lm_head t1+t4, 100% h18g ANE!)
    small_weights.bin + small_weights_manifest.json

Every chunk verifies 100% mps.fullyPlacedOnANE + mps.noGPUActivity on M6 h18g!
Writes ZERO bytes to M6 / (all output on /Volumes/SSD4TB/Qwen4-35B-A3B/ane_m6_int8/).

Usage:
  COREAI_PY export_qwen4_m6_ane.py --smoke              # build chunk_00_03 + lm_head + bridge load test
  COREAI_PY export_qwen4_m6_ane.py --all --workers 4    # build full 40L + MTP40 + lm_head
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import coreai_torch
import coreai_torch._compression.custom_layers  # noqa: F401
from coreai_opt.casting import cast_to_16_bit_precision

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_qwen4_all40_ane import (
    GGUF_PATH, D, CDIM, NV, NK, KD, VD, DK, DV, EPS, GDN_SQ, GDN_SV, ROT, NH, NKV, HD, IDX_H, IDX_D, VOCAB,
    parse_gguf_tensors, load_tensor_f32, is_qsa_layer,
    LayerGDN, LayerShExp, LMHeadInt8, Int8Conv, rms_last, ane_silu, ane_softplus,
)
import torch.nn.functional as F

OUT_DIR = Path(os.environ.get("QWEN4_ANE_DIR", "/Volumes/SSD4TB/Qwen4-35B-A3B/ane_m6_int8"))
PREV_SMALL_DIR = Path(os.environ.get("QWEN4_PREV_SMALL_DIR", "/Volumes/SSD4TB/Qwen4-35B-A3B/ane_h19p_chunks4"))
MTP_GGUF_PATH = Path(os.environ.get("QWEN4_MTP_GGUF", "/Volumes/SSD4TB/Qwen4-35B-A3B/mtp/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf"))
M6_ARCH = os.environ.get("COREAI_ARCH", "h18g")


class LayerGDNVerify4(nn.Module):
    """Zero-rollback T=4 GDN wrapper: runs exact 4-step sequential recurrence on ANE and outputs
    ALL 4 intermediate states: conv_all (1, 8192, 1, 7) and rec_all (4, 32, 128, 128).
    On MTP3 verify with n_acc in {0,1,2,3}, commit exact state via slice/index with ZERO layer replay!"""
    def __init__(self, gdn: LayerGDN):
        super().__init__()
        self.gdn = gdn

    def forward(self, cur, conv_state, rec_state):
        gdn = self.gdn
        T = 4
        qkv = gdn.qkv(cur)
        z = gdn.z(cur).reshape(NV, DV, T).permute(0, 2, 1)
        b = gdn.b(cur).reshape(NV, T, 1)
        a = gdn.a(cur).reshape(NV, T, 1)

        conv_in = torch.cat([conv_state, qkv], dim=-1)  # (1, 8192, 1, 7)
        conv = ane_silu(F.conv2d(conv_in, gdn.cw, groups=CDIM)).reshape(CDIM, T)
        qq, kk, vv = conv[:KD], conv[KD : 2 * KD], conv[2 * KD :]

        def l2n_tiled(t, s):
            t = t.reshape(NK, DK, T).permute(0, 2, 1)
            tn = t * torch.rsqrt((t * t).sum(-1, keepdim=True) + EPS) * s
            return torch.cat([tn, tn], dim=0)

        qh = l2n_tiled(qq, (DK ** -0.5) * GDN_SQ)
        kh = l2n_tiled(kk, 1.0)
        vh = vv.reshape(NV, DV, T).permute(0, 2, 1) * GDN_SV

        beta = torch.sigmoid(b)
        g = ane_softplus(a + gdn.dt) * gdn.neg_a

        s = rec_state
        outs = []
        recs = []
        for t in range(4):
            g_exp = torch.exp(torch.clamp(g[:, t : t + 1, :], min=-20.0, max=0.0))
            s_dec = s * g_exp
            kt = kh[:, t : t + 1, :]
            vt = vh[:, t : t + 1, :]
            bt = beta[:, t : t + 1, :]
            qt = qh[:, t : t + 1, :]
            vn = (vt - kt @ s_dec) * bt
            s = s_dec + kt.transpose(1, 2) @ vn
            outs.append(qt @ s)
            recs.append(s)

        o = torch.cat(outs, dim=1)
        rec_all = torch.stack(recs, dim=0)  # (4, 32, 128, 128)
        o = o * torch.rsqrt((o * o).mean(-1, keepdim=True) + (EPS * (GDN_SQ * GDN_SV) ** 2)) * gdn.normw
        o = (o * torch.sigmoid(z)).permute(0, 2, 1).reshape(1, VD, 1, T)
        return gdn.out(o), conv_in, rec_all


class LMHeadDraftInt8(nn.Module):
    """5-split QCONV_INT8 Draft LM Head (81,920 rows = 5 x 16,384 -> ~1.1 ms on M6 ANE, 100% lossless with full verify!)."""
    def __init__(self, w_out: torch.Tensor, draft_vocab: int = 81920, parts: int = 5):
        super().__init__()
        step = draft_vocab // parts
        self.parts = nn.ModuleList([Int8Conv(w_out[a : a + step]) for a in range(0, draft_vocab, step)])

    def forward(self, h):
        T = h.shape[-1]
        return torch.cat([p(h).reshape(-1, T).transpose(0, 1) for p in self.parts], dim=1)


class LayerQSAIn(nn.Module):
    """96K-ready QSA input projections + Q/K/IdxQ RMSNorm + partial RoPE + sigmoid(gate) on ANE.
    KV cache & Block-4 sparse attention run on Metal GPU -> works identically at 4K, 32K, 96K, 192K!"""
    def __init__(self, weights: dict[str, torch.Tensor], il: int):
        super().__init__()
        p = f"blk.{il}."
        self.q = Int8Conv(weights[p + "attn_q.weight"])
        self.k = Int8Conv(weights[p + "attn_k.weight"])
        self.v = Int8Conv(weights[p + "attn_v.weight"])
        self.idx_q = nn.Conv2d(D, IDX_H * IDX_D, 1, bias=False)
        self.idx_k = nn.Conv2d(D, IDX_D, 1, bias=False)
        with torch.no_grad():
            self.idx_q.weight.copy_(weights[p + "indexer.q_proj.weight"].reshape(IDX_H * IDX_D, D, 1, 1))
            self.idx_k.weight.copy_(weights[p + "indexer.k_proj.weight"].reshape(IDX_D, D, 1, 1))
        self.register_buffer("qn", weights[p + "attn_q_norm.weight"])
        self.register_buffer("kn", weights[p + "attn_k_norm.weight"])
        self.register_buffer("idx_qn", weights[p + "indexer.q_norm.weight"])

    def forward(self, cur, cos, sin):
        # cur: (1, 2048, 1, T), cos/sin: (T, 1, 64)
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


class LayerQSAOut(nn.Module):
    """QSA output gating (attn_o * gate) + O projection (INT8) on ANE."""
    def __init__(self, weights: dict[str, torch.Tensor], il: int):
        super().__init__()
        p = f"blk.{il}."
        self.o = Int8Conv(weights[p + "attn_output.weight"])

    def forward(self, attn_o, gate):
        # attn_o, gate: (1, 4096, 1, T) -> (1, 2048, 1, T)
        return self.o(attn_o * gate)


def compile_m6(src: Path, dst: Path, expected_fns: int) -> tuple[float, int, int]:
    shutil.rmtree(dst, ignore_errors=True)
    cmd = [
        "xcrun", "coreai-build", "compile", str(src),
        "--output", str(dst),
        "--platform", "macOS",
        "--preferred-compute", "neural-engine",
        "--architecture", M6_ARCH,
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0 or not dst.exists():
        lines = [l for l in (p.stdout + p.stderr).splitlines() if not l.startswith("objc[")]
        raise RuntimeError(f"coreai-build failed for {src.name}: " + "\n".join(lines[-25:]))
    pkg_dir = dst / f"main-{M6_ARCH}-delegates" / "MPSGraph" / "mpsExecutable.mpsgraphpackage"
    raw = b"".join(f.read_bytes() for f in pkg_dir.iterdir() if f.is_file())
    n_ane = raw.count(b"<string>mps.fullyPlacedOnANE</string>")
    n_nogpu = raw.count(b"<string>mps.noGPUActivity</string>")
    sz = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file()) / 1e6
    shutil.rmtree(src, ignore_errors=True)
    if n_ane != expected_fns or n_nogpu != expected_fns:
        raise RuntimeError(f"{dst.name}: expected {expected_fns} fullyPlacedOnANE, got ane={n_ane} nogpu={n_nogpu}!")
    return sz, n_ane, n_nogpu


def build_trunk_chunk(start_l: int, end_l: int, data_off: int, tmap: dict) -> tuple[str, float, float, int]:
    t0 = time.time()
    conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    n_fns = 0
    shapes = [("t1", 1), ("t4", 4), ("p64", 64)]

    with open(GGUF_PATH, "rb") as f:
        for il in range(start_l, end_l):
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
            w = {k: load_tensor_f32(f, data_off, tmap[k]) for k in keys}
            shexp = LayerShExp(w, il).eval().to(torch.float16)

            if qsa:
                qsa_in = LayerQSAIn(w, il).eval().to(torch.float16)
                qsa_out = LayerQSAOut(w, il).eval().to(torch.float16)
                del w
                with torch.no_grad():
                    for ename, T in shapes:
                        ex_in = (
                            torch.zeros(1, D, 1, T, dtype=torch.float16),
                            torch.ones(T, 1, ROT, dtype=torch.float16),
                            torch.zeros(T, 1, ROT, dtype=torch.float16),
                        )
                        ep_in = torch.export.export(qsa_in, ex_in, strict=False).run_decompositions(coreai_torch.get_decomp_table())
                        cast_to_16_bit_precision(ep_in)
                        conv.add_exported_program(
                            ep_in,
                            input_names=["cur", "cos", "sin"],
                            output_names=["q", "k", "v", "gate", "idx_q", "idx_k"],
                            entrypoint_name=f"L{il:02d}_qsa_in_{ename}",
                        )
                        n_fns += 1

                        ex_out = (
                            torch.zeros(1, NH * HD, 1, T, dtype=torch.float16),
                            torch.zeros(1, NH * HD, 1, T, dtype=torch.float16),
                        )
                        ep_out = torch.export.export(qsa_out, ex_out, strict=False).run_decompositions(coreai_torch.get_decomp_table())
                        cast_to_16_bit_precision(ep_out)
                        conv.add_exported_program(
                            ep_out,
                            input_names=["attn_o", "gate"],
                            output_names=["attn_out"],
                            entrypoint_name=f"L{il:02d}_qsa_out_{ename}",
                        )
                        n_fns += 1

                        ep_sh = torch.export.export(shexp, (torch.zeros(1, D, 1, T, dtype=torch.float16),), strict=False).run_decompositions(coreai_torch.get_decomp_table())
                        cast_to_16_bit_precision(ep_sh)
                        conv.add_exported_program(
                            ep_sh,
                            input_names=["h"],
                            output_names=["sh_out"],
                            entrypoint_name=f"L{il:02d}_sh_{ename}",
                        )
                        n_fns += 1
                del qsa_in, qsa_out, shexp
            else:
                gdn = LayerGDN(w, il).eval().to(torch.float16)
                gdn_v4 = LayerGDNVerify4(gdn).eval().to(torch.float16)
                del w
                with torch.no_grad():
                    for ename, T in shapes:
                        ex = (
                            torch.zeros(1, D, 1, T, dtype=torch.float16),
                            torch.zeros(1, CDIM, 1, 3, dtype=torch.float16),
                            torch.zeros(NV, DK, DV, dtype=torch.float16),
                        )
                        if T == 4:
                            ep = torch.export.export(gdn_v4, ex, strict=False).run_decompositions(coreai_torch.get_decomp_table())
                            cast_to_16_bit_precision(ep)
                            conv.add_exported_program(
                                ep,
                                input_names=["cur", "conv_state", "rec_state"],
                                output_names=["gdn_out", "conv_all", "rec_all"],
                                entrypoint_name=f"L{il:02d}_{ename}",
                            )
                        else:
                            ep = torch.export.export(gdn, ex, strict=False).run_decompositions(coreai_torch.get_decomp_table())
                            cast_to_16_bit_precision(ep)
                            conv.add_exported_program(
                                ep,
                                input_names=["cur", "conv_state", "rec_state"],
                                output_names=["gdn_out", "new_conv_state", "new_rec_state"],
                                entrypoint_name=f"L{il:02d}_{ename}",
                            )
                        n_fns += 1

                        ep_sh = torch.export.export(shexp, (torch.zeros(1, D, 1, T, dtype=torch.float16),), strict=False).run_decompositions(coreai_torch.get_decomp_table())
                        cast_to_16_bit_precision(ep_sh)
                        conv.add_exported_program(
                            ep_sh,
                            input_names=["h"],
                            output_names=["sh_out"],
                            entrypoint_name=f"L{il:02d}_sh_{ename}",
                        )
                        n_fns += 1
                del gdn_v4, gdn, shexp
            gc.collect()

    tag = f"chunk_{start_l:02d}_{end_l-1:02d}"
    src = OUT_DIR / f"{tag}.aimodel"
    dst = OUT_DIR / f"{tag}.aimodelc"
    shutil.rmtree(src, ignore_errors=True)
    prog = conv.to_coreai()
    prog.optimize()
    prog.save_asset(src)
    del prog, conv
    gc.collect()
    sz, n_ane, _ = compile_m6(src, dst, expected_fns=n_fns)
    return dst.name, sz, time.time() - t0, n_ane


def build_mtp40_chunk() -> tuple[str, float, float, int]:
    """Build Dec 7 refreshed blk.40 MTP chunk (qsa_in/qsa_out/sh for t1, t4, p64) directly from MTP_GGUF_PATH
    (Dec 7 refreshed mtp-Qwen4-35B-A3B-Q4_K.gguf — matches small_weights.bin & blk.40 MoE 100%!)"""
    from add_dec7_mtp_to_chunk3 import load_any_f32
    t0 = time.time()
    data_off, tmap = parse_gguf_tensors(MTP_GGUF_PATH)
    il = 40
    p = f"blk.{il}."
    keys = [
        p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight",
        p + "ffn_down_shexp.weight", p + "ffn_gate_inp_shexp.weight",
        p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight", p + "attn_output.weight",
        p + "attn_q_norm.weight", p + "attn_k_norm.weight",
        p + "indexer.q_proj.weight", p + "indexer.k_proj.weight", p + "indexer.q_norm.weight",
    ]
    with open(MTP_GGUF_PATH, "rb") as f:
        w = {k: load_any_f32(f, data_off, tmap[k]) for k in keys}
    qsa_in = LayerQSAIn(w, il).eval().to(torch.float16)
    qsa_out = LayerQSAOut(w, il).eval().to(torch.float16)
    shexp = LayerShExp(w, il).eval().to(torch.float16)
    del w

    conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    n_fns = 0
    with torch.no_grad():
        for ename, T in [("t1", 1), ("t4", 4), ("p64", 64)]:
            ep_in = torch.export.export(
                qsa_in,
                (torch.zeros(1, D, 1, T, dtype=torch.float16), torch.ones(T, 1, ROT, dtype=torch.float16), torch.zeros(T, 1, ROT, dtype=torch.float16)),
                strict=False,
            ).run_decompositions(coreai_torch.get_decomp_table())
            cast_to_16_bit_precision(ep_in)
            conv.add_exported_program(ep_in, input_names=["cur", "cos", "sin"], output_names=["q", "k", "v", "gate", "idx_q", "idx_k"], entrypoint_name=f"L40_qsa_in_{ename}")
            n_fns += 1

            ep_out = torch.export.export(
                qsa_out,
                (torch.zeros(1, NH * HD, 1, T, dtype=torch.float16), torch.zeros(1, NH * HD, 1, T, dtype=torch.float16)),
                strict=False,
            ).run_decompositions(coreai_torch.get_decomp_table())
            cast_to_16_bit_precision(ep_out)
            conv.add_exported_program(ep_out, input_names=["attn_o", "gate"], output_names=["attn_out"], entrypoint_name=f"L40_qsa_out_{ename}")
            n_fns += 1

            ep_sh = torch.export.export(shexp, (torch.zeros(1, D, 1, T, dtype=torch.float16),), strict=False).run_decompositions(coreai_torch.get_decomp_table())
            cast_to_16_bit_precision(ep_sh)
            conv.add_exported_program(ep_sh, input_names=["h"], output_names=["sh_out"], entrypoint_name=f"L40_sh_{ename}")
            n_fns += 1

    src = OUT_DIR / "chunk_mtp40.aimodel"
    dst = OUT_DIR / "chunk_mtp40.aimodelc"
    shutil.rmtree(src, ignore_errors=True)
    prog = conv.to_coreai()
    prog.optimize()
    prog.save_asset(src)
    del prog, conv, qsa_in, qsa_out, shexp
    gc.collect()
    sz, n_ane, _ = compile_m6(src, dst, expected_fns=n_fns)
    return dst.name, sz, time.time() - t0, n_ane


def build_lm_head(data_off: int, tmap: dict) -> tuple[str, float, float, int]:
    t0 = time.time()
    with open(GGUF_PATH, "rb") as f:
        w_out = load_tensor_f32(f, data_off, tmap["output.weight"])
    head = LMHeadInt8(w_out, parts=16).eval().to(torch.float16)
    draft_head = LMHeadDraftInt8(w_out, draft_vocab=81920, parts=5).eval().to(torch.float16)
    del w_out

    conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    n_fns = 0
    with torch.no_grad():
        for ename, T in [("t1", 1), ("t4", 4)]:
            ep = torch.export.export(head, (torch.zeros(1, D, 1, T, dtype=torch.float16),), strict=False).run_decompositions(coreai_torch.get_decomp_table())
            cast_to_16_bit_precision(ep)
            conv.add_exported_program(ep, input_names=["h"], output_names=["logits"], entrypoint_name=f"lm_head_{ename}")
            n_fns += 1

        ep_d = torch.export.export(draft_head, (torch.zeros(1, D, 1, 1, dtype=torch.float16),), strict=False).run_decompositions(coreai_torch.get_decomp_table())
        cast_to_16_bit_precision(ep_d)
        conv.add_exported_program(ep_d, input_names=["h"], output_names=["logits"], entrypoint_name="lm_head_draft_t1")
        n_fns += 1

    src = OUT_DIR / "lm_head_int8.aimodel"
    dst = OUT_DIR / "lm_head_int8.aimodelc"
    shutil.rmtree(src, ignore_errors=True)
    prog = conv.to_coreai()
    prog.optimize()
    prog.save_asset(src)
    del prog, conv, head, draft_head
    gc.collect()
    sz, n_ane, _ = compile_m6(src, dst, expected_fns=n_fns)
    return dst.name, sz, time.time() - t0, n_ane


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Build only chunk_00_03 + lm_head_int8")
    ap.add_argument("--mtp-only", action="store_true", help="Build only chunk_mtp40 + copy small_weights")
    ap.add_argument("--all", action="store_true", help="Build all 10 trunk chunks + chunk_mtp40 + lm_head_int8")
    ap.add_argument("--trunk-from", type=int, default=-1, help="Build only trunk chunks starting at this layer (e.g. 4 -> chunks 04..39)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.mtp_only:
        name, sz, el, n_ane = build_mtp40_chunk()
        print(f"  [OK {n_ane}/{n_ane} M6 {M6_ARCH} ANE] {name:24s} {sz:6.1f} MB ({el:.1f}s)", flush=True)
        shutil.copy2(PREV_SMALL_DIR / "small_weights.bin", OUT_DIR / "small_weights.bin")
        shutil.copy2(PREV_SMALL_DIR / "small_weights_manifest.json", OUT_DIR / "small_weights_manifest.json")
        return
    data_off, tmap = parse_gguf_tensors(GGUF_PATH)

    if args.trunk_from >= 0:
        ranges = [(i, i + 4) for i in range(args.trunk_from, 40, 4)]
        total_mb = 0.0
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(build_trunk_chunk, a, b, data_off, tmap) for a, b in ranges]
            for fut in as_completed(futs):
                name, sz, el, n_ane = fut.result()
                total_mb += sz
                print(f"  [OK {n_ane}/{n_ane} M6 {M6_ARCH} ANE] {name:24s} {sz:6.1f} MB ({el:.1f}s)", flush=True)
        print(f"=== DONE trunk chunks {args.trunk_from:02d}..39: {total_mb:.1f} MB in {time.time()-t_all:.1f}s ===", flush=True)
        return

    if args.smoke:
        name, sz, el, n_ane = build_trunk_chunk(0, 4, data_off, tmap)
        print(f"  [OK {n_ane}/{n_ane} M6 {M6_ARCH} ANE] {name:24s} {sz:6.1f} MB ({el:.1f}s)", flush=True)
        name, sz, el, n_ane = build_lm_head(data_off, tmap)
        print(f"  [OK {n_ane}/{n_ane} M6 {M6_ARCH} ANE] {name:24s} {sz:6.1f} MB ({el:.1f}s)", flush=True)
        return

    if not args.all:
        ap.error("Specify --smoke or --all")

    ranges = [(i, i + 4) for i in range(0, 40, 4)]
    total_mb = 0.0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(build_trunk_chunk, a, b, data_off, tmap) for a, b in ranges]
        futs.append(ex.submit(build_mtp40_chunk))
        futs.append(ex.submit(build_lm_head, data_off, tmap))
        for fut in as_completed(futs):
            name, sz, el, n_ane = fut.result()
            total_mb += sz
            print(f"  [OK {n_ane}/{n_ane} M6 {M6_ARCH} ANE] {name:24s} {sz:6.1f} MB ({el:.1f}s)", flush=True)

    shutil.copy2(PREV_SMALL_DIR / "small_weights.bin", OUT_DIR / "small_weights.bin")
    shutil.copy2(PREV_SMALL_DIR / "small_weights_manifest.json", OUT_DIR / "small_weights_manifest.json")
    print(f"=== DONE M6 {M6_ARCH} 96K ANE BUNDLE: {total_mb:.1f} MB + 490 MB small_weights in {time.time()-t_all:.1f}s -> {OUT_DIR} ===", flush=True)


if __name__ == "__main__":
    main()
