#!/usr/bin/env python3
"""Fuse SkyCUA-27B policy LoRA weights onto an ANEMLL Forge 3-bit VQ export (C1-style).

Reads a Release 0.2 VQ3 export (e.g. release_vq3pA_mixh_s600_k1_mat) and SkyCUA-27B's
policy directory (config.json + model.safetensors) and writes a new export directory on
external SSD where:
  - 3-bit VQ codes, LUTs, scales, INT8 K/V weights, and online Hadamard rotations stay
    byte-identical.
  - Every SkyCUA LoRA target across MLP (layers 12..63), Full Attention (all 16 layers),
    and GDN (layers 12..63: in_proj_qkv, out_proj) gets fp16 low-rank factors
    `{key}.lr_a = (alpha / r) * lora_B` and `{key}.lr_b = lora_A` in the original weight
    basis (appended along rank where Release 0.2 already carries rank-64 corrections).
  - Unmodified layer files are symlinked to save SSD space.
  - The 63 non-LoRA policy tensors (latent_slots, action_slots, UnifiedHeads) are copied
    into `<dst>/skycua_heads.safetensors` alongside `<dst>/skycua_policy_config.json`.

Usage:
    python scripts/skycua_adapter_export.py \
      --src /Users/anemll/Models/vq27b/export/release_vq3pA_mixh_s600_k1_mat \
      --policy /Volumes/SSD4TB/SkyCUA-27B/policy \
      --dst /Volumes/SSD4TB/skycua-forge/export/release_vq3pA_skycua
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

torch.set_grad_enabled(False)

_LORA_RE = re.compile(r".*layers\.(\d+)\.(.+)\.lora_A(?:\.default)?\.weight$")
_LAYER_RE = re.compile(r"^layer_(\d+)(_mixer)?\.safetensors$")


def _svd_factors(A: torch.Tensor, B: torch.Tensor, scale: float, rank: int):
    """Return (lr_a, lr_b, energy_kept) for delta = scale * B @ A."""
    if not rank or rank >= A.shape[0]:
        return scale * B, A, 1.0
    qb, rb = torch.linalg.qr(B.double())
    qa, ra = torch.linalg.qr(A.T.double())
    u, sv, vh = torch.linalg.svd(scale * rb @ ra.T)
    kept = float((sv[:rank] ** 2).sum() / (sv ** 2).sum())
    r = sv[:rank].sqrt()
    return (qb @ (u[:, :rank] * r)).float(), ((r[:, None] * vh[:rank]) @ qa.T).float(), kept


def _balanced_fp16(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Balance per-rank norms between a and b so fp16 stays well inside [1e-4, 6e4]."""
    na = a.norm(dim=0).clamp_min(1e-8)
    nb = b.norm(dim=1).clamp_min(1e-8)
    g = (nb / na).sqrt()
    a_bal = a * g[None, :]
    b_bal = b / g[:, None]
    assert float(a_bal.abs().max()) < 6e4 and float(b_bal.abs().max()) < 6e4
    return a_bal.half().contiguous(), b_bal.half().contiguous()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, required=True, help="Base Release 0.2 VQ3 export directory")
    p.add_argument("--policy", type=Path, required=True, help="SkyCUA-27B policy directory")
    p.add_argument("--dst", type=Path, required=True, help="Destination export directory (on external SSD)")
    p.add_argument("--parts", default="mlp,attn,gdn", help="Comma-separated subsets: mlp,attn,gdn")
    p.add_argument("--rank", type=int, default=0, help="Optional SVD rank cap per adapter matrix (0 = exact)")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    parts = set(args.parts.split(","))
    cfg = json.loads((args.policy / "config.json").read_text())
    ad_cfg = cfg["adapter"]
    scale = float(ad_cfg["alpha"]) / int(ad_cfg["r"])
    weights_path = args.policy / ("model.safetensors" if (args.policy / "model.safetensors").is_file() else "delta.safetensors")

    ad: dict[tuple[int, str], tuple[str, str]] = {}
    head_keys: list[str] = []
    with safe_open(weights_path, framework="pt", device="cpu") as fa:
        for k in fa.keys():
            if "lora_" in k:
                m = _LORA_RE.match(k)
                if m:
                    ad[(int(m.group(1)), m.group(2))] = (k, k.replace("lora_A", "lora_B"))
            else:
                head_keys.append(k)

    args.dst.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_matrices = 0
    extra_bytes = 0
    rows = []

    with safe_open(weights_path, framework="pt", device="cpu") as fa:
        # Save non-LoRA SkyCUA policy heads + latent/action slots in FP32 (~25 MB)
        head_tensors = {k: fa.get_tensor(k).float().contiguous() for k in sorted(head_keys)}
        save_file(head_tensors, str(args.dst / "skycua_heads.safetensors"))
        (args.dst / "skycua_policy_config.json").write_text(json.dumps(cfg, indent=2))

        for f in sorted(args.src.iterdir()):
            if f.name.startswith("."):
                continue
            out = args.dst / f.name
            mm = _LAYER_RE.match(f.name)
            todo: list[tuple[str, str]] = []
            if mm:
                layer_idx, is_mixer = int(mm.group(1)), bool(mm.group(2))
                if not is_mixer and "mlp" in parts:
                    todo = [(m, f"mlp.{m}_proj") for m in ("gate", "up", "down") if (layer_idx, f"mlp.{m}_proj") in ad]
                if is_mixer:
                    if "attn" in parts:
                        todo.extend(
                            (f"self_attn.{proj}", f"self_attn.{proj}")
                            for proj in ("q_proj", "k_proj", "v_proj", "o_proj")
                            if (layer_idx, f"self_attn.{proj}") in ad
                        )
                    if "gdn" in parts:
                        todo.extend(
                            (f"linear_attn.{proj}", f"linear_attn.{proj}")
                            for proj in ("in_proj_qkv", "in_proj_z", "out_proj")
                            if (layer_idx, f"linear_attn.{proj}") in ad
                        )

            if not todo:
                if out.exists() or out.is_symlink():
                    if not args.overwrite:
                        continue
                    out.unlink()
                out.symlink_to(f.resolve())
                continue

            if out.exists() and not args.overwrite:
                raise FileExistsError(f"Destination file already exists (use --overwrite): {out}")

            t = load_file(str(f))
            with safe_open(str(f), framework="pt") as fh:
                meta = dict(fh.metadata() or {})

            for key, mod in todo:
                ka, kb = ad[(layer_idx, mod)]
                A = fa.get_tensor(ka).float()
                B = fa.get_tensor(kb).float()
                a_new, b_new, kept = _svd_factors(A, B, scale, args.rank)
                a_h, b_h = _balanced_fp16(a_new, b_new)
                extra_bytes += (a_h.numel() + b_h.numel()) * 2
                old = f"{key}.lr_a" in t
                if old:
                    a_h = torch.cat([t[f"{key}.lr_a"].half(), a_h], dim=1).contiguous()
                    b_h = torch.cat([t[f"{key}.lr_b"].half(), b_h], dim=0).contiguous()
                t[f"{key}.lr_a"] = a_h
                t[f"{key}.lr_b"] = b_h
                rows.append({
                    "layer": layer_idx,
                    "key": key,
                    "rank": int(a_h.shape[1]),
                    "appended": old,
                    "energy_kept": kept,
                })
                n_matrices += 1

            meta["skycua_adapter"] = json.dumps({
                "source": str(args.policy),
                "scale": scale,
                "r": int(ad_cfg["r"]),
                "parts": sorted(parts),
                "rank_cap": args.rank,
            })
            save_file(t, str(out), metadata=meta)

    summary = {
        "src": str(args.src),
        "policy": str(args.policy),
        "scale": scale,
        "parts": sorted(parts),
        "rank_cap": args.rank,
        "matrices_adapted": n_matrices,
        "head_tensors": len(head_keys),
        "adapter_fp16_bytes": extra_bytes,
        "adapter_fp16_gib": round(extra_bytes / (1 << 30), 4),
        "elapsed_s": round(time.time() - t0, 2),
        "rows": rows,
    }
    (args.dst / "skycua_adapter_export.json").write_text(json.dumps(summary, indent=2))
    print(
        f"Exported {n_matrices} SkyCUA LoRA matrices (+{extra_bytes / (1 << 30):.2f} GiB fp16) "
        f"and {len(head_keys)} head tensors in {time.time() - t0:.1f}s -> {args.dst}",
        flush=True,
    )


if __name__ == "__main__":
    main()
