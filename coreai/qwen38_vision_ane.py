#!/usr/bin/env python3
"""Live CoreAI ANE runtime for Qwen3.8-27B Vision Encoder (ViT-27L + 2x2 Merger + Pre-Merger Tap).

Uses Forge's native Swift bridge (`libcoreai_bridge.dylib`) with zero-copy IOSurface buffers
to run `vis_blk_00_08.aimodelc`, `vis_blk_09_17.aimodelc`, and `vis_blk_18_26_merger.aimodelc`
entirely on Apple Neural Engine (MPSGRAPH_ANE_BONDED_COMPILE_MODE=2).

Returns BOTH:
  - `pooler_output`: [N_valid/4, 5120] float32 (or float16) merged visual embeddings
  - `pre_merger`:    [N_valid/4, 4, 1152] float32 pre-merger subpatch states for SkyCUA OffsetHeadV2
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("MPSGRAPH_ANE_BONDED_COMPILE_MODE", "2")

import numpy as np

COREAI_DIR = Path(__file__).resolve().parent
SWIFT_BRIDGE_DIR = COREAI_DIR / "swift_bridge"
if str(SWIFT_BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(SWIFT_BRIDGE_DIR))
if str(COREAI_DIR) not in sys.path:
    sys.path.insert(0, str(COREAI_DIR))

from export_qwen38_vision_coreai import (
    V_EMBD,
    V_HALF_HD,
    V_OUT,
    V_PATCH_DIM,
    V_POS_SIDE,
    build_pos_embed_np,
    build_rope_2d_np,
)


def _ensure_bridge_lib() -> None:
    if os.environ.get("COREAI_BRIDGE_LIB"):
        return
    local = SWIFT_BRIDGE_DIR / "libcoreai_bridge.dylib"
    if local.exists():
        return
    sibling = COREAI_DIR.parents[1] / "anemll-forge" / "coreai" / "swift_bridge" / "libcoreai_bridge.dylib"
    if sibling.exists():
        os.environ["COREAI_BRIDGE_LIB"] = str(sibling)


class Qwen38VisionANE:
    """Zero-copy IOSurface CoreAI ANE runner for Qwen3.8-27B Vision."""

    def __init__(self, vision_dir: str | Path, compute: str = "ane"):
        _ensure_bridge_lib()
        import coreai_bridge as B

        self.B = B
        self.root = Path(vision_dir)
        self.manifest = json.loads((self.root / "vision_manifest.json").read_text())
        self.buckets: list[int] = sorted(int(b) for b in self.manifest["buckets"])
        pos_path = self.root / self.manifest["pos_embed_file"]
        self.pos_table = np.fromfile(pos_path, dtype=np.float16).astype(np.float32).reshape(V_POS_SIDE * V_POS_SIDE, V_EMBD)

        chunk_files = [self.root / c["name"] for c in self.manifest["chunks"]]
        assert len(chunk_files) == 3, f"Expected 3 vision chunks, got {chunk_files}"
        self.chunk_files = chunk_files
        self.compute = compute
        self.models = [self._load_with_retry(p) for p in chunk_files]
        self._plans: dict[int, dict] = {}

    def _purge_cache(self, path: Path) -> None:
        import shutil
        h = path / "main.hash"
        if not h.exists():
            return
        digest = h.read_bytes().hex()
        cache = Path.home() / "Library/Caches/coreai-cache"
        for d in cache.glob(f"*/*/{digest}"):
            shutil.rmtree(d, ignore_errors=True)

    def _load_with_retry(self, path: Path):
        for attempt in range(2):
            try:
                m = self.B.Model(path, compute=self.compute)
                # Eagerly verify one function handle is loadable right away
                m.function(f"n{self.buckets[0]}")
                return m
            except self.B.BridgeError:
                if attempt:
                    raise
                self._purge_cache(path)

    def _get_plan(self, bucket: int) -> dict:
        if bucket in self._plans:
            return self._plans[bucket]
        B = self.B
        fn_name = f"n{bucket}"
        f0 = self.models[0].function(fn_name)
        f1 = self.models[1].function(fn_name)
        f2 = self.models[2].function(fn_name)

        # Shared read-only inputs across chunks
        patches = f0.buffer("input", "patches")
        pos_emb = f0.buffer("input", "pos_emb")
        cos_2d = f0.buffer("input", "cos_2d")
        sin_2d = f0.buffer("input", "sin_2d")
        attn_mask = f0.buffer("input", "attn_mask")

        # Intermediate activations passed directly between chunks (zero copy!)
        h0 = f0.buffer("output", "x_out")
        h1 = f1.buffer("output", "x_out")
        emb_out = f2.buffer("output", "emb_out")
        pre_merger = f2.buffer("output", "pre_merger")

        b0 = f0.bind(
            {"patches": patches, "pos_emb": pos_emb, "cos_2d": cos_2d, "sin_2d": sin_2d, "attn_mask": attn_mask},
            {"x_out": h0},
        )
        b1 = f1.bind(
            {"x": h0, "cos_2d": cos_2d, "sin_2d": sin_2d, "attn_mask": attn_mask},
            {"x_out": h1},
        )
        b2 = f2.bind(
            {"x": h1, "cos_2d": cos_2d, "sin_2d": sin_2d, "attn_mask": attn_mask},
            {"emb_out": emb_out, "pre_merger": pre_merger},
        )
        plan = {
            "funcs": (f0, f1, f2),
            "bufs": {
                "patches": patches,
                "pos_emb": pos_emb,
                "cos_2d": cos_2d,
                "sin_2d": sin_2d,
                "attn_mask": attn_mask,
                "h0": h0,
                "h1": h1,
                "emb_out": emb_out,
                "pre_merger": pre_merger,
            },
            "plan": B.Plan([b0, b1, b2]),
        }
        self._plans[bucket] = plan
        return plan

    def select_bucket(self, n_patches: int) -> int:
        for b in self.buckets:
            if n_patches <= b:
                return b
        raise ValueError(f"n_patches={n_patches} exceeds max vision bucket {self.buckets[-1]}")

    def encode_pixel_values(
        self,
        pixel_values: np.ndarray,
        grid_thw: tuple[int, int, int],
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Encode HF Qwen3.5/3.8 processor `pixel_values` [N_valid, 1536] (2 temporal taps x 768)
        and `grid_thw=(1, grid_h, grid_w)`.

        Returns:
          - `emb_out`:    [N_valid/4, 5120] float32
          - `pre_merger`: [N_valid/4, 4, 1152] float32
          - `ane_ms`:     ANE execution time in ms
        """
        t_dim, gh, gw = int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2])
        assert t_dim == 1, f"Still images only (t=1), got grid_thw={grid_thw}"
        n_valid = gh * gw
        bucket = self.select_bucket(n_valid)
        p = self._get_plan(bucket)
        bufs = p["bufs"]

        # HF Qwen3_5ImageProcessor packs each 2x16x16x3 patch as (3, 2, 16, 16) flattened -> 1536.
        # For still images both temporal frames are identical, so reshape (N, 3, 2, 16, 16)[:, :, 0] -> (N, 768)!
        pv = np.asarray(pixel_values, dtype=np.float32)
        if pv.shape == (n_valid, 2 * V_PATCH_DIM):
            pv = pv.reshape(n_valid, 3, 2, 16, 16)[:, :, 0, :, :].reshape(n_valid, V_PATCH_DIM)
        elif pv.shape != (n_valid, V_PATCH_DIM):
            raise ValueError(f"Unexpected pixel_values shape {pv.shape} for n_valid={n_valid}")

        bufs["patches"].np[...] = 0
        bufs["patches"].np[0, :, 0, :n_valid] = pv.T.astype(np.float16)

        pos_np = build_pos_embed_np(self.pos_table, gh, gw, bucket)
        cos_np, sin_np = build_rope_2d_np(gh, gw, bucket)
        bufs["pos_emb"].np[...] = pos_np.astype(np.float16)
        bufs["cos_2d"].np[...] = cos_np.astype(np.float16)
        bufs["sin_2d"].np[...] = sin_np.astype(np.float16)
        bufs["attn_mask"].np[...] = 0
        if n_valid < bucket:
            bufs["attn_mask"].np[0, 0, 0, n_valid:] = np.float16(-1e4)

        t0 = time.perf_counter()
        p["plan"].run()
        ane_ms = (time.perf_counter() - t0) * 1000.0

        m = n_valid // 4
        emb_out = np.array(bufs["emb_out"].np[0, :, 0, :m].T, dtype=np.float32, copy=True)
        pre_flat = np.array(bufs["pre_merger"].np[0, :, 0, :n_valid].T, dtype=np.float32, copy=True)
        pre_merger = pre_flat.reshape(m, 4, V_EMBD)
        return emb_out, pre_merger, ane_ms


def _verify(vision_dir: Path, mmproj_path: Path, backbone_dir: Path, policy_dir: Path):
    import torch
    from PIL import Image
    from dataclasses import replace

    SKYCUA_ROOT = Path("/Users/anemll/SourceRelease/GITHUB/ML_playground/SkyCUA")
    sys.path.insert(0, str(SKYCUA_ROOT))
    sys.path.insert(0, str(SKYCUA_ROOT / "src"))

    from accelerate import init_empty_weights
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
    from transformers.vision_utils import (
        get_vision_cu_seqlens,
        get_vision_interpolation_indices_and_weights,
        get_vision_position_ids,
    )
    from examples.decide import request as make_request
    from skycua.model import pre_merger_rows
    from skycua.prompt_compiler import load_processor
    from skycua.serving.gguf_overlay.loader import _load_visual_from_mmproj
    from skycua.serving.policy import compile_prompt
    from skycua.unified_agent import UnifiedConfig

    cfg = UnifiedConfig(**json.loads((policy_dir / "config.json").read_text())["model"])
    proc = load_processor(str(backbone_dir))
    hf_cfg = Qwen3_5Config.from_pretrained(backbone_dir, local_files_only=True)
    with init_empty_weights(include_buffers=False):
        base = Qwen3_5ForConditionalGeneration(hf_cfg).requires_grad_(False)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    _load_visual_from_mmproj(base, mmproj_path, dev, torch.bfloat16)
    base.model.visual.rotary_emb.to(dev)
    vis_bf16 = base.model.visual.eval()

    ane = Qwen38VisionANE(vision_dir)
    scratch = Path("/Users/anemll/.gemini/antigravity-cli/brain/304a3b2d-f129-46fd-b177-18f8d73b91eb/scratch")

    def cos_stats(a, b):
        a64, b64 = a.reshape(-1, a.shape[-1]).astype(np.float64), b.reshape(-1, b.shape[-1]).astype(np.float64)
        c = np.sum(a64 * b64, axis=1) / (np.linalg.norm(a64, axis=1) * np.linalg.norm(b64, axis=1) + 1e-12)
        return float(c.min()), float(c.mean()), float(np.abs(a64 - b64).max())

    for png_name, dom, goal in [
        ("writer_clean.png", "desktop", "Open the Format menu"),
        ("mob_wikipedia.png", "mobile", "Tap Random Article"),
    ]:
        png_path = scratch / png_name
        im = Image.open(png_path).convert("RGB")
        req = replace(make_request(goal, png_path.read_bytes(), dom), mode="skycua_fast")
        cp = compile_prompt(proc, cfg, req, im, "fast")
        grid = tuple(int(x) for x in cp.image_grid_thw[0].tolist())
        pv_np = cp.pixel_values.numpy()

        # Warmup + timed ANE run
        emb_ane, pre_ane, ms0 = ane.encode_pixel_values(pv_np, grid)
        emb_ane, pre_ane, ms1 = ane.encode_pixel_values(pv_np, grid)

        # Reference BF16 MPS ViT
        with torch.inference_mode():
            grid_t = cp.image_grid_thw
            dev_grid = grid_t.to(dev)
            indices, weights = get_vision_interpolation_indices_and_weights(
                dev_grid, vis_bf16.num_grid_per_side, vis_bf16.interpolation_mode,
                vis_bf16.interpolation_align_corners, vis_bf16.spatial_merge_size,
            )
            t0 = time.perf_counter()
            out = vis_bf16(
                cp.pixel_values.to(device=dev, dtype=torch.bfloat16),
                grid_thw=dev_grid,
                interp_indices=indices,
                interp_weights=weights,
                position_ids=get_vision_position_ids(dev_grid, vis_bf16.spatial_merge_size),
                cu_seqlens=get_vision_cu_seqlens(grid_t),
                return_dict=True,
            )
            if dev.type == "mps":
                torch.mps.synchronize()
            mps_ms = (time.perf_counter() - t0) * 1000
            emb_ref = out.pooler_output.float().cpu().numpy()
            pre_ref = pre_merger_rows(out.last_hidden_state, len(emb_ref), V_EMBD).float().cpu().numpy()

        ec_min, ec_mean, e_max = cos_stats(emb_ane, emb_ref)
        pc_min, pc_mean, p_max = cos_stats(pre_ane, pre_ref)
        finite = bool(np.isfinite(emb_ane).all() and np.isfinite(pre_ane).all())
        print(
            f"[{png_name}] grid={grid} bucket=n{ane.select_bucket(grid[1]*grid[2])} finite={finite} "
            f"ANE={ms1:.1f}ms (1st={ms0:.1f}ms) vs BF16-MPS={mps_ms:.1f}ms\n"
            f"  emb_out   : min_cos={ec_min:.6f} mean_cos={ec_mean:.6f} max_abs={e_max:.4f} shape={emb_ane.shape}\n"
            f"  pre_merger: min_cos={pc_min:.6f} mean_cos={pc_mean:.6f} max_abs={p_max:.4f} shape={pre_ane.shape}",
            flush=True,
        )
        assert finite and ec_mean > 0.995 and pc_mean > 0.995, "ANE Vision parity failed!"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vision-dir", type=Path, default=Path("/Volumes/SSD4TB/skycua-forge/vision/qwen38_vision_int8"))
    ap.add_argument("--mmproj", type=Path, default=Path("/Volumes/SSD4TB/Qwen3.8-27B-GGUF/mmproj-BF16.gguf"))
    ap.add_argument("--backbone", type=Path, default=Path("/Volumes/SSD4TB/SkyCUA-27B/backbone"))
    ap.add_argument("--policy", type=Path, default=Path("/Volumes/SSD4TB/SkyCUA-27B/policy"))
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.verify:
        _verify(args.vision_dir, args.mmproj, args.backbone, args.policy)


if __name__ == "__main__":
    main()
