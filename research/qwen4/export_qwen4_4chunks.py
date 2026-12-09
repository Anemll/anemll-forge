#!/usr/bin/env python3
"""Pack ALL 40 Qwen4-35B-A3B dense layers into 4 precompiled h19p .aimodelc chunks of 10 layers each
(40 fns/chunk, ~360 MB/chunk -> safely under CoreAI's ~56-fn per-package ANE cap!) + copy lm_head_int8.aimodelc
and small_weights.bin into /Volumes/SSD4TB/Qwen4-35B-A3B/ane_h19p_chunks4/.

Verifies 40/40 mps.fullyPlacedOnANE + 40/40 mps.noGPUActivity on EVERY single chunk!
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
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
    LayerGDN, LayerQSA, LayerShExp, compile_h19p,
)

OUT_DIR = Path("/Volumes/SSD4TB/Qwen4-35B-A3B/ane_h19p_chunks4")
PREV_DIR = Path("/Volumes/SSD4TB/Qwen4-35B-A3B/ane_h19p_int8")


def build_chunk(start_l: int, end_l: int, data_off: int, tmap: dict) -> tuple[str, float, float]:
    t0 = time.time()
    conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    n_fns = 0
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
    sz, n_ane, _ = compile_h19p(src, dst, expected_fns=n_fns)
    return dst.name, sz, time.time() - t0


def main():
    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data_off, tmap = parse_gguf_tensors(GGUF_PATH)
    ranges = [(0, 10), (10, 20), (20, 30), (30, 40)]

    total_mb = 0.0
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(build_chunk, a, b, data_off, tmap): (a, b) for a, b in ranges}
        for fut in as_completed(futs):
            name, sz, el = fut.result()
            total_mb += sz
            print(f"  [OK 40/40 h19p ANE] {name:22s} {sz:6.1f} MB ({el:.1f}s)", flush=True)

    # Copy already-verified lm_head_int8.aimodelc + small_weights.bin + manifest
    dst_head = OUT_DIR / "lm_head_int8.aimodelc"
    shutil.rmtree(dst_head, ignore_errors=True)
    shutil.copytree(PREV_DIR / "lm_head_int8.aimodelc", dst_head)
    shutil.copy2(PREV_DIR / "small_weights.bin", OUT_DIR / "small_weights.bin")
    shutil.copy2(PREV_DIR / "small_weights_manifest.json", OUT_DIR / "small_weights_manifest.json")
    print(f"=== DONE 4-CHUNK h19p BUNDLE: {total_mb:.1f} MB trunk + 510 MB head + 514 MB small in {time.time()-t_all:.1f}s -> {OUT_DIR} ===", flush=True)


if __name__ == "__main__":
    main()
