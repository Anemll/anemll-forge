#!/usr/bin/env python3
"""Pack 4-bit GPTQ DFlash2 drafter export into tile-major GPU binaries for batched GPU drafting (A3).

Reads:
  - <export-dir>/config.json
  - <export-dir>/drafter_quant.safetensors
  - <export-dir>/small.safetensors

Writes into <out-dir> (e.g. w_dec8ts_c1_local/drafter_gpu/):
  - drafter_w4.bin    : concatenated tile-major [M/32, K/64, 64, 16] uint8 4-bit LUT matrices (~895 MiB, mmap'd)
  - drafter_i8.bin    : concatenated [M, K] int8 conv kernel_projection matrices (~62.5 MiB, mmap'd)
  - drafter_meta.bin  : FP32/FP16 norms, base kernels, scales, LUTs, hp_proj (~4 MiB)
  - manifest.json     : offsets, shapes, config metadata

Usage:
  python research/v8_prefill/pipe/prep_drafter_gpu.py \
      --export-dir /Volumes/SSD4TB/anemll-forge-research/adapters/c1_bundle/drafter_jobb_lut4_gptq \
      --out-dir    /Volumes/SSD4TB/anemll-forge-research/hf_stage_96k_c1/gpu/w_dec8ts_c1_local/drafter_gpu
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


def _pack_tile4(idx: np.ndarray) -> bytes:
    """Pack [M, K] uint8 (0..15) into [M/32, K/64, 64, 16] uint8 tile-major 4-bit nibbles."""
    M, K = idx.shape
    assert M % 32 == 0 and K % 64 == 0, f"shape {(M, K)} not divisible by (32, 64)"
    mt, kt = M // 32, K // 64
    sub = idx.reshape(mt, 16, 2, kt, 64).transpose(0, 3, 4, 1, 2)
    packed = (sub[..., 0] | (sub[..., 1] << 4)).astype(np.uint8, copy=False)
    return np.ascontiguousarray(packed).tobytes()


def pack_drafter(export_dir: Path, out_dir: Path) -> None:
    t0 = time.perf_counter()
    cfg = json.loads((export_dir / "config.json").read_text())
    n_layers = int(cfg["num_hidden_layers"])
    hid = int(cfg["hidden_size"])
    inter = int(cfg["intermediate_size"])
    nh = int(cfg["num_attention_heads"])
    nkv = int(cfg["num_key_value_heads"])
    hd = int(cfg["head_dim"])

    out_dir.mkdir(parents=True, exist_ok=True)
    w4_path = out_dir / "drafter_w4.bin"
    i8_path = out_dir / "drafter_i8.bin"
    meta_path = out_dir / "drafter_meta.bin"

    w4_entries: dict[str, dict] = {}
    i8_entries: dict[str, dict] = {}
    meta_entries: dict[str, dict] = {}

    w4_off = 0
    i8_off = 0
    meta_off = 0

    def write_meta(mf, name: str, arr: np.ndarray) -> None:
        nonlocal meta_off
        raw = np.ascontiguousarray(arr).tobytes()
        # 16-byte align every entry inside drafter_meta.bin
        pad = (-len(raw)) % 16
        mf.write(raw)
        if pad:
            mf.write(b"\x00" * pad)
        meta_entries[name] = {
            "off": meta_off,
            "nbytes": len(raw),
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
        }
        meta_off += len(raw) + pad

    with (
        safe_open(str(export_dir / "drafter_quant.safetensors"), framework="numpy") as fq,
        safe_open(str(export_dir / "small.safetensors"), framework="pt") as fs,
        open(w4_path, "wb") as fw4,
        open(i8_path, "wb") as fi8,
        open(meta_path, "wb") as fm,
    ):
        def add_w4(key_base: str, short_name: str) -> None:
            nonlocal w4_off
            idx = fq.get_tensor(f"{key_base}.idx")
            lut = fq.get_tensor(f"{key_base}.lut").reshape(16).astype(np.float32)
            sc = fq.get_tensor(f"{key_base}.scale").reshape(-1).astype(np.float32)
            M, K = idx.shape
            raw = _pack_tile4(idx)
            fw4.write(raw)
            w4_entries[short_name] = {"off": w4_off, "nbytes": len(raw), "M": M, "K": K}
            w4_off += len(raw)
            write_meta(fm, f"{short_name}.lut", lut)
            write_meta(fm, f"{short_name}.scale", sc)

        def add_i8(key_base: str, short_name: str) -> None:
            nonlocal i8_off
            w = fq.get_tensor(f"{key_base}.int8").astype(np.int8, copy=False)
            sc = fq.get_tensor(f"{key_base}.scale").reshape(-1).astype(np.float32)
            M, K = w.shape
            assert M % 32 == 0 and K % 64 == 0, (short_name, w.shape)
            raw = np.ascontiguousarray(w).tobytes()
            fi8.write(raw)
            i8_entries[short_name] = {"off": i8_off, "nbytes": len(raw), "M": M, "K": K}
            i8_off += len(raw)
            write_meta(fm, f"{short_name}.scale", sc)

        def add_small_f32(key: str, short_name: str) -> None:
            t = fs.get_tensor(key).float().numpy()
            write_meta(fm, short_name, t)

        def add_small_f16(key: str, short_name: str) -> None:
            t = fs.get_tensor(key).to(torch.float16).numpy()
            write_meta(fm, short_name, t)

        # Global tensors
        add_w4("fc.weight", "fc")
        add_small_f32("hidden_norm.weight", "hidden_norm")
        add_small_f32("norm.weight", "norm")
        add_small_f16("candidate_selector.hidden_projection.weight", "hp_proj")

        # 5 layers
        for i in range(n_layers):
            p = f"layers.{i}"
            add_small_f32(f"{p}.input_layernorm.weight", f"L{i}.ln1")
            add_small_f32(f"{p}.post_attention_layernorm.weight", f"L{i}.ln2")
            add_small_f32(f"{p}.self_attn.q_norm.weight", f"L{i}.q_norm")
            add_small_f32(f"{p}.self_attn.k_norm.weight", f"L{i}.k_norm")
            add_small_f32(f"{p}.attention_conv.base_kernel", f"L{i}.attn_base")
            add_small_f32(f"{p}.mlp_conv.base_kernel", f"L{i}.mlp_base")

            add_i8(f"{p}.attention_conv.kernel_projection.weight", f"L{i}.attn_kp")
            add_i8(f"{p}.mlp_conv.kernel_projection.weight", f"L{i}.mlp_kp")

            add_w4(f"{p}.self_attn.q_proj.weight", f"L{i}.q")
            add_w4(f"{p}.self_attn.k_proj.weight", f"L{i}.k")
            add_w4(f"{p}.self_attn.v_proj.weight", f"L{i}.v")
            add_w4(f"{p}.self_attn.o_proj.weight", f"L{i}.o")
            add_w4(f"{p}.mlp.gate_proj.weight", f"L{i}.gate")
            add_w4(f"{p}.mlp.up_proj.weight", f"L{i}.up")
            add_w4(f"{p}.mlp.down_proj.weight", f"L{i}.down")

    manifest = {
        "version": 1,
        "num_hidden_layers": n_layers,
        "hidden_size": hid,
        "intermediate_size": inter,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "rms_norm_eps": float(cfg["rms_norm_eps"]),
        "rope_theta": float(cfg["rope_parameters"]["rope_theta"]),
        "sliding_window": int(cfg["sliding_window"]),
        "block_size": int(cfg["dflash_config"]["block_size"]),
        "mask_token_id": int(cfg["dflash_config"]["mask_token_id"]),
        "conv_group_size": int(cfg["dflash_config"]["conv_group_size"]),
        "conv_kernel_size": int(cfg["dflash_config"]["conv_kernel_size"]),
        "selector_rank": int(cfg["dflash_config"]["selector_rank"]),
        "selector_top_k": int(cfg["dflash_config"]["selector_top_k"]),
        "w4_file": "drafter_w4.bin",
        "i8_file": "drafter_i8.bin",
        "meta_file": "drafter_meta.bin",
        "w4": w4_entries,
        "i8": i8_entries,
        "meta": meta_entries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    dt = time.perf_counter() - t0
    print(
        f"packed DFlash2 GPU drafter ({n_layers} layers) in {dt:.2f}s -> "
        f"w4={w4_off / (1024**2):.1f} MiB, i8={i8_off / (1024**2):.1f} MiB, meta={meta_off / (1024**2):.2f} MiB"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()
    pack_drafter(args.export_dir, args.out_dir)


if __name__ == "__main__":
    main()
