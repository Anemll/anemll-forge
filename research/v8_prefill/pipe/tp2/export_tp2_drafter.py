#!/usr/bin/env python3
"""Export a DFlash2 quantized drafter (VQ2x64, VQ2x16, or scalar LUT4) for Two-Mac TP2 Metal GPU execution.

Outputs balanced 8704/8704 FFN sharding (tp0/ and tp1/) directly compatible with tp2_worker --drafter:
  - VQ2x64 (lut [64, 2]) -> .idx6t32 (32x32 contiguous Pack16x6 tiles for vq2x64_mmT_lr_{sg1_tl1,2sg_tl,4sg_32})
  - VQ2x16 (lut [16, 2]) -> .idx4t   (64x64 uint2 tiles for vq2x16_mmT_lr_{sg1_tl1,2sg_32,4sg_32})
  - Scalar LUT4 (lut [16, 1]) -> .lut4t32 (32x32 uint4 tiles for lut4_mmT_lr_{sg1,2sg,4sg}_c)
  - Dynamic conv kernel_projection (int8 [1280, 5120]) -> akp.i8 / mkp.i8 + .scale
  - Sidecars: hidden_norm.f32, final_norm.f32, head_normw.f32, mask_emb.f16, selector_hp.f16, mask_scale.f32
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from safetensors.torch import load_file


def pack_vq2x64_32(idx: np.ndarray, lut: np.ndarray, scale: np.ndarray, out_dir: Path, prefix: str) -> None:
    """Pack [O/2, K] uint8 (0..63) into contiguous 32x32 Pack16x6 tiles [O/32, K/32, 32, 3] uint32 (.idx6t32)."""
    rp, K = idx.shape
    O = rp * 2
    assert O % 32 == 0 and K % 32 == 0, (O, K)
    assert lut.shape == (64, 2), lut.shape
    nTG, nK32 = O // 32, K // 32
    # [nTG, 16(lr16), nK32, 2(hk), 16(k)] -> [nTG, nK32, 2(hk), 16(lr16), 16(k)] -> [nTG*nK32*32, 16]
    c = (
        np.ascontiguousarray(idx, np.uint32)
        .reshape(nTG, 16, nK32, 2, 16)
        .transpose(0, 2, 3, 1, 4)
        .reshape(nTG * nK32 * 32, 16)
    )
    a = c[:, 0] | (c[:, 1] << 6) | (c[:, 2] << 12) | (c[:, 3] << 18) | (c[:, 4] << 24) | ((c[:, 5] & 3) << 30)
    b = (c[:, 5] >> 2) | (c[:, 6] << 4) | (c[:, 7] << 10) | (c[:, 8] << 16) | (c[:, 9] << 22) | ((c[:, 10] & 15) << 28)
    cw = (c[:, 10] >> 4) | (c[:, 11] << 2) | (c[:, 12] << 8) | (c[:, 13] << 14) | (c[:, 14] << 20) | (c[:, 15] << 26)
    out = np.stack([a, b, cw], axis=-1).astype(np.uint32)
    np.ascontiguousarray(out).tofile(out_dir / f"{prefix}.idx6t32")
    np.ascontiguousarray(lut, np.float16).tofile(out_dir / f"{prefix}.lut")
    np.ascontiguousarray(scale.reshape(-1), np.float16).tofile(out_dir / f"{prefix}.scale")


def pack_vq2x16(idx: np.ndarray, lut: np.ndarray, scale: np.ndarray, out_dir: Path, prefix: str) -> None:
    """Pack [O/2, K] uint8 (0..15) into 64x64 uint2 tiles [O/64, K/64, 4, 32, 8] uint8 (.idx4t)."""
    rp, K = idx.shape
    O = rp * 2
    assert O % 64 == 0 and K % 64 == 0, (O, K)
    assert lut.shape == (16, 2), lut.shape
    idx_u8 = np.ascontiguousarray(idx, np.uint8)
    packed = (idx_u8[:, 0::2] & 0x0F) | ((idx_u8[:, 1::2] & 0x0F) << 4)
    nTG, nK = O // 64, K // 64
    tiled = np.ascontiguousarray(packed.reshape(nTG, 32, nK, 4, 8).transpose(0, 2, 3, 1, 4))
    tiled.tofile(out_dir / f"{prefix}.idx4t")
    np.ascontiguousarray(lut, np.float16).tofile(out_dir / f"{prefix}.lut")
    np.ascontiguousarray(scale.reshape(-1), np.float16).tofile(out_dir / f"{prefix}.scale")


def pack_lut4_32(idx: np.ndarray, lut: np.ndarray, scale: np.ndarray, out_dir: Path, prefix: str) -> None:
    """Pack [O, K] uint8 (0..15) into 32x32 uint4 tiles [O/32, K/32, 32, 16] uint8 (.lut4t32)."""
    O, K = idx.shape
    assert O % 32 == 0 and K % 32 == 0, (O, K)
    assert lut.shape in ((16, 1), (16,)), lut.shape
    nTG, nK32 = O // 32, K // 32
    c = np.ascontiguousarray(idx, np.uint8).reshape(nTG, 16, 2, nK32, 2, 16)
    packed = (c[:, :, 0] & 0x0F) | ((c[:, :, 1] & 0x0F) << 4)  # [nTG, 16(lr16), nK32, 2(hk), 16]
    tiled = np.ascontiguousarray(packed.transpose(0, 2, 3, 1, 4))  # [nTG, nK32, 2(hk), 16(lr16), 16]
    tiled.tofile(out_dir / f"{prefix}.lut4t32")
    np.ascontiguousarray(lut.reshape(-1), np.float16).tofile(out_dir / f"{prefix}.lut")
    np.ascontiguousarray(scale.reshape(-1), np.float16).tofile(out_dir / f"{prefix}.scale")


def pack_any(idx: np.ndarray, lut: np.ndarray, scale: np.ndarray, out_dir: Path, prefix: str) -> None:
    for ext in (".idx6t32", ".idx4t", ".lut4t32"):
        p = out_dir / f"{prefix}{ext}"
        if p.exists():
            p.unlink()
    if lut.shape == (64, 2):
        pack_vq2x64_32(idx, lut, scale, out_dir, prefix)
    elif lut.shape == (16, 2):
        pack_vq2x16(idx, lut, scale, out_dir, prefix)
    else:
        pack_lut4_32(idx, lut, scale, out_dir, prefix)


def slice_and_pack(qt: dict, key: str, out_dir: Path, prefix: str, rows=None, cols=None) -> None:
    lut = qt[f"{key}.lut"].numpy().astype(np.float16)
    idx = qt[f"{key}.idx"].numpy().astype(np.uint8)
    sc = qt[f"{key}.scale"].numpy().astype(np.float16).reshape(-1)
    cd = int(lut.shape[1]) if lut.ndim == 2 else 1
    if rows is not None:
        r0, r1 = rows
        idx = idx[r0 // cd : r1 // cd]
        sc = sc[r0:r1]
    if cols is not None:
        c0, c1 = cols
        idx = idx[:, c0:c1]
    pack_any(idx, lut, sc, out_dir, prefix)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drafter", required=True, help="Quantized drafter dir (drafter_quant.safetensors + small.safetensors + config.json)")
    ap.add_argument("--embed", required=True, help="Target embed_tokens_fp16.npy")
    ap.add_argument("--head-normw", required=True, help="Target head_normw_fp16.npy")
    ap.add_argument("--out", required=True, help="Output dir (creates tp0/ and tp1/)")
    ap.add_argument("--mask-scale", type=float, default=1.0, help="Drafter mask_scale (1.0 for Bonsai 2.5 G4-9, 0.7 for legacy Qwen3.8)")
    ap.add_argument("--f-mlp", type=int, default=8704, help="Balanced FFN channels per rank (default 8704 = 17408/2)")
    a = ap.parse_args()

    t0 = time.time()
    src = Path(a.drafter)
    out = Path(a.out)
    cfg = json.loads((src / "config.json").read_text())
    mask_id = int(cfg["dflash_config"]["mask_token_id"])
    f0 = a.f_mlp
    f1 = 17408 - f0

    sm = load_file(src / "small.safetensors")
    qt = load_file(src / "drafter_quant.safetensors")
    emb = np.load(a.embed, mmap_mode="r")
    mask_emb = np.ascontiguousarray(emb[mask_id], dtype=np.float16)
    head_nw = np.ascontiguousarray(np.load(a.head_normw).astype(np.float32))
    hid_nw = np.ascontiguousarray(sm["hidden_norm.weight"].float().numpy(), dtype=np.float32)
    fin_nw = np.ascontiguousarray(sm["norm.weight"].float().numpy(), dtype=np.float32)
    sel_hp = np.ascontiguousarray(sm["candidate_selector.hidden_projection.weight"].float().numpy(), dtype=np.float16)
    ms_arr = np.array([a.mask_scale], dtype=np.float32)

    for rk in (0, 1):
        rd = out / f"tp{rk}"
        rd.mkdir(parents=True, exist_ok=True)
        hid_nw.tofile(rd / "hidden_norm.f32")
        fin_nw.tofile(rd / "final_norm.f32")
        head_nw.tofile(rd / "head_normw.f32")
        mask_emb.tofile(rd / "mask_emb.f16")
        sel_hp.tofile(rd / "selector_hp.f16")
        ms_arr.tofile(rd / "mask_scale.f32")

        # fc: [5120, 25600] -> R0 [:, 0:12800], R1 [:, 12800:25600]
        slice_and_pack(qt, "fc.weight", rd, "fc", cols=(rk * 12800, (rk + 1) * 12800))

        b0, b1 = (0, f0) if rk == 0 else (f0, 17408)
        for l in range(5):
            ld = rd / f"L{l}"
            ld.mkdir(parents=True, exist_ok=True)
            np.ascontiguousarray(sm[f"layers.{l}.input_layernorm.weight"].float().numpy(), np.float32).tofile(ld / "in_ln.f32")
            np.ascontiguousarray(sm[f"layers.{l}.post_attention_layernorm.weight"].float().numpy(), np.float32).tofile(ld / "post_ln.f32")
            np.ascontiguousarray(sm[f"layers.{l}.self_attn.q_norm.weight"].float().numpy(), np.float32).tofile(ld / "q_norm.f32")
            np.ascontiguousarray(sm[f"layers.{l}.self_attn.k_norm.weight"].float().numpy(), np.float32).tofile(ld / "k_norm.f32")
            np.ascontiguousarray(sm[f"layers.{l}.attention_conv.base_kernel"].float().numpy(), np.float32).tofile(ld / "abase.f32")
            np.ascontiguousarray(sm[f"layers.{l}.mlp_conv.base_kernel"].float().numpy(), np.float32).tofile(ld / "mbase.f32")

            for pfx, kname in [("akp", "attention_conv.kernel_projection.weight"), ("mkp", "mlp_conv.kernel_projection.weight")]:
                w8 = qt[f"layers.{l}.{kname}.int8"].numpy().astype(np.int8)
                sc = qt[f"layers.{l}.{kname}.scale"].numpy().astype(np.float16).reshape(-1)
                np.ascontiguousarray(w8).tofile(ld / f"{pfx}.i8")
                np.ascontiguousarray(sc).tofile(ld / f"{pfx}.scale")

            slice_and_pack(qt, f"layers.{l}.self_attn.q_proj.weight", ld, "q", rows=(rk * 2048, (rk + 1) * 2048))
            slice_and_pack(qt, f"layers.{l}.self_attn.k_proj.weight", ld, "k", rows=(rk * 512, (rk + 1) * 512))
            slice_and_pack(qt, f"layers.{l}.self_attn.v_proj.weight", ld, "v", rows=(rk * 512, (rk + 1) * 512))
            slice_and_pack(qt, f"layers.{l}.self_attn.o_proj.weight", ld, "o", cols=(rk * 2048, (rk + 1) * 2048))
            slice_and_pack(qt, f"layers.{l}.mlp.gate_proj.weight", ld, "gate", rows=(b0, b1))
            slice_and_pack(qt, f"layers.{l}.mlp.up_proj.weight", ld, "up", rows=(b0, b1))
            slice_and_pack(qt, f"layers.{l}.mlp.down_proj.weight", ld, "down", cols=(b0, b1))

    sz0 = sum(p.stat().st_size for p in (out / "tp0").rglob("*") if p.is_file()) / (1024 * 1024)
    sz1 = sum(p.stat().st_size for p in (out / "tp1").rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"DONE in {time.time() - t0:.1f}s: tp0={sz0:.1f} MiB, tp1={sz1:.1f} MiB (F_mlp={f0}/{f1}, mask_scale={a.mask_scale})")


if __name__ == "__main__":
    main()
