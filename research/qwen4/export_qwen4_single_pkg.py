#!/usr/bin/env python3
"""Pack ALL 40 Qwen4-35B-A3B dense layers (30 GDN + 10 QSA, each with t1, t4, sh_t1, sh_t4)
+ 16-split LM Head (lm_head_t1) into ONE SINGLE precompiled iOS h19p .aimodelc package!

Eliminates iOS 27.3 beta CoreAI's 10.0s inter-AIModel() stall (400s -> ~1-2s cold app boot!).
Writes ONLY to /Volumes/SSD4TB/Qwen4-35B-A3B/ane_h19p_single/ (ZERO bytes on M6 /!).
"""
from __future__ import annotations

import gc
import shutil
import sys
import time
from pathlib import Path

import torch
import coreai_torch
import coreai_torch._compression.custom_layers  # noqa: F401
from coreai_opt.casting import cast_to_16_bit_precision

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_qwen4_all40_ane import (
    GGUF_PATH, D, CDIM, NV, DK, DV, ROT, CTX, NKV, HD,
    parse_gguf_tensors, load_tensor_f32, is_qsa_layer,
    LayerGDN, LayerQSA, LayerShExp, LMHeadInt8, compile_h19p,
)

OUT_DIR = Path("/Volumes/SSD4TB/Qwen4-35B-A3B/ane_h19p_single")
SMALL_SRC = Path("/Volumes/SSD4TB/Qwen4-35B-A3B/ane_h19p_int8")


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data_off, tmap = parse_gguf_tensors(GGUF_PATH)

    conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    n_fns = 0

    with open(GGUF_PATH, "rb") as f:
        for il in range(40):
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
            mixer = (LayerQSA(w, il) if qsa else LayerGDN(w, il)).eval().to(torch.float16)
            shexp = LayerShExp(w, il).eval().to(torch.float16)
            del w

            with torch.no_grad():
                for ename, T in [("t1", 1), ("t4", 4)]:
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
            if (il + 1) % 10 == 0:
                gc.collect()
                print(f"  Added {il + 1}/40 layers ({n_fns} fns, {time.time() - t0:.1f}s)", flush=True)

        # Add 16-split LM Head (t1) into the SAME single AIModel!
        w_out = load_tensor_f32(f, data_off, tmap["output.weight"])
        head = LMHeadInt8(w_out, parts=16).eval().to(torch.float16)
        del w_out
        with torch.no_grad():
            ep_h = torch.export.export(head, (torch.zeros(1, D, 1, 1, dtype=torch.float16),), strict=False).run_decompositions(coreai_torch.get_decomp_table())
            cast_to_16_bit_precision(ep_h)
            conv.add_exported_program(ep_h, input_names=["h"], output_names=["logits"], entrypoint_name="lm_head_t1")
            n_fns += 1
        del head
        gc.collect()

    print(f"Converting {n_fns} entrypoints to CoreAI IR ({time.time() - t0:.1f}s)...", flush=True)
    src = OUT_DIR / "qwen4_40L_head.aimodel"
    dst = OUT_DIR / "qwen4_40L_head.aimodelc"
    shutil.rmtree(src, ignore_errors=True)
    prog = conv.to_coreai()
    prog.optimize()
    prog.save_asset(src)
    del prog, conv
    gc.collect()

    print(f"Compiling single unified h19p .aimodelc ({time.time() - t0:.1f}s)...", flush=True)
    sz, n_ane, n_ng = compile_h19p(src, dst, expected_fns=n_fns)
    # Link/copy small_weights.bin + manifest so OUT_DIR is self-contained
    shutil.copy2(SMALL_SRC / "small_weights.bin", OUT_DIR / "small_weights.bin")
    shutil.copy2(SMALL_SRC / "small_weights_manifest.json", OUT_DIR / "small_weights_manifest.json")
    print(f"=== SUCCESS SINGLE-PKG h19p: {dst.name} = {sz:.1f} MB | fullyPlacedOnANE={n_ane}/{n_fns} | total {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
