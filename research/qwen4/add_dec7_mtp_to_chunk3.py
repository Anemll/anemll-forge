#!/usr/bin/env python3
"""Rebuild ONLY chunk_30_39.aimodelc to include Dec 7 refreshed blk.40 MTP QSA (L40_t1 + L40_sh_t1 -> 42/42 ANE!)
and refresh blk.40.* entries in small_weights.bin directly from ista_iq2s (Dec 7 refreshed MTP weights!).
"""
from __future__ import annotations

import gc
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import coreai_torch
import coreai_torch._compression.custom_layers  # noqa: F401
from coreai_opt.casting import cast_to_16_bit_precision

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_qwen4_all40_ane import (
    GGUF_PATH, D, CDIM, NV, DK, DV, ROT, CTX, NKV, HD,
    parse_gguf_tensors, load_tensor_f32, is_qsa_layer,
    LayerGDN, LayerQSA, LayerShExp, compile_h19p,
)

ISTA_GGUF = "/Volumes/SSD4TB/Qwen4-35B-A3B/ista_iq2s/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
OUT_DIR = Path("/Volumes/SSD4TB/Qwen4-35B-A3B/ane_h19p_chunks4")


def dequant_q4_k(raw: bytes, shape: tuple[int, ...]) -> torch.Tensor:
    """Exact vectorized GGML Q4_K superblock dequantization (256 weights = 144 bytes)."""
    numel = int(np.prod(shape))
    assert numel % 256 == 0
    nb = numel // 256
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 144)
    d    = arr[:, 0:2].copy().view(np.float16).astype(np.float32)    # (nb, 1)
    dmin = arr[:, 2:4].copy().view(np.float16).astype(np.float32)    # (nb, 1)
    sc   = arr[:, 4:16]                                               # (nb, 12)
    qs   = arr[:, 16:144]                                             # (nb, 128)

    # Exact get_scale_min_k4 for j in 0..7
    scales = np.empty((nb, 8), dtype=np.float32)
    mins   = np.empty((nb, 8), dtype=np.float32)
    for j in range(4):
        scales[:, j] = sc[:, j] & 63
        mins[:, j]   = sc[:, j + 4] & 63
    for j in range(4, 8):
        scales[:, j] = (sc[:, j + 4] & 0xF) | ((sc[:, j - 4] >> 6) << 4)
        mins[:, j]   = (sc[:, j + 4] >> 4)  | ((sc[:, j]     >> 6) << 4)

    out = np.empty((nb, 256), dtype=np.float32)
    for g in range(4):  # 4 groups of 64 weights (= 32 bytes of qs: low nibble -> first 32, high nibble -> next 32)
        q_chunk = qs[:, g * 32 : (g + 1) * 32]
        d1 = d * scales[:, 2 * g : 2 * g + 1]
        m1 = dmin * mins[:, 2 * g : 2 * g + 1]
        d2 = d * scales[:, 2 * g + 1 : 2 * g + 2]
        m2 = dmin * mins[:, 2 * g + 1 : 2 * g + 2]
        out[:, g * 64 : g * 64 + 32]      = d1 * (q_chunk & 0xF).astype(np.float32) - m1
        out[:, g * 64 + 32 : g * 64 + 64] = d2 * (q_chunk >> 4).astype(np.float32)  - m2
    return torch.from_numpy(out.reshape(shape))


def load_any_f32(f, data_off: int, info) -> torch.Tensor:
    dims, tt, rel_off = info
    shape = tuple(reversed(dims))
    if tt in (0, 30):
        return load_tensor_f32(f, data_off, info)
    if tt == 12:  # Q4_K
        numel = int(np.prod(shape))
        f.seek(data_off + rel_off)
        return dequant_q4_k(f.read((numel // 256) * 144), shape)
    raise ValueError(f"Unsupported type {tt} for shape {shape}")


def main():
    t0 = time.time()
    d_ds4, m_ds4 = parse_gguf_tensors(GGUF_PATH)
    d_ist, m_ist = parse_gguf_tensors(ISTA_GGUF)

    # 1. Rebuild chunk_30_39.aimodelc with L30..L39 (from BF16 DS4) + Dec 7 refreshed L40_t1 & L40_sh_t1 (from ISTA)!
    conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    n_fns = 0
    with open(GGUF_PATH, "rb") as f_ds4, open(ISTA_GGUF, "rb") as f_ist:
        for il in range(30, 41):
            is_mtp = (il == 40)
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
            if is_mtp:
                w = {k: load_any_f32(f_ist, d_ist, m_ist[k]) for k in keys}
                # Ensure ffn_gate_inp_shexp is (1, 2048)
                if w[p + "ffn_gate_inp_shexp.weight"].ndim == 1:
                    w[p + "ffn_gate_inp_shexp.weight"] = w[p + "ffn_gate_inp_shexp.weight"].reshape(1, D)
            else:
                w = {k: load_tensor_f32(f_ds4, d_ds4, m_ds4[k]) for k in keys}

            mixer = (LayerQSA(w, il) if qsa else LayerGDN(w, il)).eval().to(torch.float16)
            shexp = LayerShExp(w, il).eval().to(torch.float16)
            del w

            shapes = [("t1", 1)] if is_mtp else [("t1", 1), ("t4", 4)]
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
                        ins = ["cur", "cos", "sin", "hist_mask", "k_cache", "v_cache"]
                        outs = ["attn_out", "k_new", "v_new", "idx_q", "idx_k"]
                    else:
                        ex = (
                            torch.zeros(1, D, 1, T, dtype=torch.float16),
                            torch.zeros(1, CDIM, 1, 3, dtype=torch.float16),
                            torch.zeros(NV, DK, DV, dtype=torch.float16),
                        )
                        ins = ["cur", "conv_state", "rec_state"]
                        outs = ["gdn_out", "new_conv_state", "new_rec_state"]
                    ep = torch.export.export(mixer, ex, strict=False).run_decompositions(coreai_torch.get_decomp_table())
                    cast_to_16_bit_precision(ep)
                    conv.add_exported_program(ep, input_names=ins, output_names=outs, entrypoint_name=f"L{il:02d}_{ename}")
                    n_fns += 1

                    ep2 = torch.export.export(shexp, (torch.zeros(1, D, 1, T, dtype=torch.float16),), strict=False).run_decompositions(coreai_torch.get_decomp_table())
                    cast_to_16_bit_precision(ep2)
                    conv.add_exported_program(ep2, input_names=["h"], output_names=["sh_out"], entrypoint_name=f"L{il:02d}_sh_{ename}")
                    n_fns += 1
            del mixer, shexp
            gc.collect()

    src = OUT_DIR / "chunk_30_39.aimodel"
    dst = OUT_DIR / "chunk_30_39.aimodelc"
    shutil.rmtree(src, ignore_errors=True)
    prog = conv.to_coreai()
    prog.optimize()
    prog.save_asset(src)
    del prog, conv
    gc.collect()
    sz, n_ane, _ = compile_h19p(src, dst, expected_fns=n_fns)
    print(f"[OK {n_ane}/{n_fns} h19p ANE] {dst.name}: {sz:.1f} MB (includes Dec 7 refreshed blk.40 MTP!) in {time.time()-t0:.1f}s", flush=True)

    # 2. Rebuild small_weights.bin using BF16 DS4 for blk.0..39 and Dec 7 refreshed ISTA for blk.40!*
    t1 = time.time()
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

    bin_path = OUT_DIR / "small_weights.bin"
    manifest = {}
    off = 0
    with open(GGUF_PATH, "rb") as f_ds4, open(ISTA_GGUF, "rb") as f_ist, open(bin_path, "wb") as fout:
        for k in small_keys:
            if k.startswith("blk.40."):
                ten = load_any_f32(f_ist, d_ist, m_ist[k])
            else:
                ten = load_tensor_f32(f_ds4, d_ds4, m_ds4[k])
            is_f32 = (ten.ndim == 1) or ("ffn_gate_inp" in k) or ("norm" in k)
            is_q8 = (not is_f32) and ("hc_attn_" in k or "hc_ffn_" in k)
            pad = (-off) % 64
            if pad:
                fout.write(b"\x00" * pad)
                off += pad
            if is_q8:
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
                manifest[k] = {"offset": q_off, "scale_offset": s_off, "nbytes": len(raw_q), "shape": list(q.shape), "dtype": "q8"}
            else:
                arr = ten.numpy().astype(np.float32 if is_f32 else np.float16)
                raw = np.ascontiguousarray(arr).tobytes()
                fout.write(raw)
                manifest[k] = {"offset": off, "nbytes": len(raw), "shape": list(arr.shape), "dtype": "f32" if is_f32 else "f16"}
                off += len(raw)
    (OUT_DIR / "small_weights_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[SMALL WEIGHTS + Dec7 MTP] {len(manifest)} tensors -> {bin_path.name}: {off/1e6:.1f} MB in {time.time()-t1:.1f}s", flush=True)


if __name__ == "__main__":
    main()
