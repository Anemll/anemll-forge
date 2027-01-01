#!/usr/bin/env python3
"""Evaluate SkyCUA-27B fused onto ANEMLL Forge's 3-bit VQ Qwen3.8-27B export.

Tests the exact ANE mathematical graph (VQ3 2x64/2x16 LUT + per-channel scale +
online 1024-block Hadamard rotation + FP16 low-rank lr_a/lr_b with SkyCUA LoRA
baked in) on MPS with low peak VRAM (~12 GB CPU packed + <1 GB MPS working set).

Crucially compares:
  1. `bidir`  (`is_causal=False` on full-attention layers, matching SkyCUA training)
  2. `causal` (`is_causal=True` on full-attention layers, matching stock Forge `p64`)

Usage:
  /path/to/SkyCUA/.venv/bin/python scripts/skycua_vq3_eval.py \
      --export /Volumes/SSD4TB/skycua-forge/export/release_vq3pA_skycua \
      --backbone /Volumes/SSD4TB/SkyCUA-27B/backbone \
      --policy /Volumes/SSD4TB/SkyCUA-27B/policy \
      --mmproj /Volumes/SSD4TB/Qwen3.8-27B-GGUF/mmproj-BF16.gguf
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
import torch
import torch.nn.functional as F
from torch import Tensor, nn

SKYCUA_ROOT = Path("/Users/anemll/SourceRelease/GITHUB/ML_playground/SkyCUA")
if str(SKYCUA_ROOT) not in sys.path:
    sys.path.insert(0, str(SKYCUA_ROOT))
if str(SKYCUA_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(SKYCUA_ROOT / "src"))

from examples.decide import request as make_request
from skycua.model import PreparedInputs, pre_merger_rows, promote_gdn
from skycua.native_protocol import action_support
from skycua.prompt_compiler import NON_PRECISION, load_processor
from skycua.serving.gguf_overlay.loader import _load_visual_from_mmproj, _set_module, _set_param
from skycua.serving.policy import compile_prompt, gate_scores
from skycua.serving.vllm_unified.vllm_overlay.accel import FastVision
from skycua.serving.vllm_unified.vllm_overlay.heads import decode_unified, unified_forward
from skycua.serving.vllm_unified.vllm_overlay.qwen35_fast import DynamicTap
from skycua.serving.vllm_unified.vllm_overlay.qwen35_gdn import FastWriterCache, bind_gdn
from skycua.unified_agent import UnifiedAgent, UnifiedConfig

SCRATCH = Path("/Users/anemll/.gemini/antigravity-cli/brain/304a3b2d-f129-46fd-b177-18f8d73b91eb/scratch")


def _sylvester_hadamard(n: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


_H1024_CACHE: dict[tuple[str, torch.dtype], Tensor] = {}
_H1024_NP = (_sylvester_hadamard(1024) / np.sqrt(1024)).astype(np.float32)


def _get_h1024(device: torch.device, dtype: torch.dtype) -> Tensor:
    key = (str(device), dtype)
    t = _H1024_CACHE.get(key)
    if t is None:
        t = torch.from_numpy(_H1024_NP).to(device=device, dtype=dtype).contiguous()
        _H1024_CACHE[key] = t
    return t


def _rotate_lr_b(b_np: np.ndarray, seed: int) -> np.ndarray:
    """Exact match to qwen38_ane_model.as_quant: b @ M where M = diag(sgn) H_1024."""
    n, blk = b_np.shape[1], 1024
    sgn = np.random.default_rng(seed).choice([-1.0, 1.0], n).astype(np.float32)
    b32 = b_np.astype(np.float32)
    return ((b32 * sgn).reshape(b32.shape[0], n // blk, blk) @ _H1024_NP).reshape(b32.shape).astype(np.float16)


class VQ3Linear(nn.Module):
    """Exact PyTorch mirror of qwen38_coreai_build.py QConv + Hadamard (online block-1024).

    Keeps compressed weights on CPU (~180 MB/layer) and streams one matrix at a time
    to the execution device (MPS/CPU) in FP16 to match ANE precision with <1 GB VRAM.
    """

    def __init__(
        self,
        *,
        kind: str,
        lut: Tensor | None = None,
        idx: Tensor | None = None,
        w_int8: Tensor | None = None,
        scale: Tensor | None = None,
        dense: Tensor | None = None,
        lr_a: Tensor | None = None,
        lr_b: Tensor | None = None,
        rot_seed: int | None = None,
        compute_dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        self.kind = kind
        self.compute_dtype = compute_dtype
        self.rot_seed = rot_seed
        self.lut = lut
        self.idx = idx
        self.w_int8 = w_int8
        self.scale = scale
        self.dense = dense
        self.lr_a = lr_a
        self.lr_b = lr_b
        if rot_seed is not None:
            in_dim = (
                idx.shape[1]
                if idx is not None
                else (w_int8.shape[1] if w_int8 is not None else dense.shape[1])
            )
            sgn = np.random.default_rng(rot_seed).choice([-1.0, 1.0], in_dim).astype(np.float16)
            self.sgn_cpu = torch.from_numpy(sgn)
        else:
            self.sgn_cpu = None

    def _apply_hadamard(self, x: Tensor) -> Tensor:
        """Apply M^T to last dim of x: (x * sgn) @ H_1024 in blocks of 1024."""
        if self.sgn_cpu is None:
            return x
        sgn = self.sgn_cpu.to(device=x.device, dtype=x.dtype)
        h = _get_h1024(x.device, x.dtype)
        orig_shape = x.shape
        n = orig_shape[-1]
        y = (x * sgn).reshape(-1, n // 1024, 1024) @ h
        return y.reshape(orig_shape)

    def forward(self, x: Tensor) -> Tensor:
        dev = x.device
        out_dtype = x.dtype
        dt = self.compute_dtype
        xh = self._apply_hadamard(x.to(dt))

        if self.kind == "lut":
            lut = self.lut.to(device=dev, dtype=dt)
            idx = self.idx.to(device=dev, dtype=torch.long)
            # lut: (K, cd), idx: (out//cd, in) -> (out//cd, cd, in) -> (out, in)
            cd = lut.shape[1]
            w = lut[idx].permute(0, 2, 1).reshape(idx.shape[0] * cd, idx.shape[1])
            y = F.linear(xh, w)
            del w, idx, lut
            if self.scale is not None:
                y = y * self.scale.to(device=dev, dtype=dt)
        elif self.kind == "int8":
            w = self.w_int8.to(device=dev, dtype=dt) * self.scale.to(device=dev, dtype=dt)[:, None]
            y = F.linear(xh, w)
            del w
        elif self.kind == "dense":
            w = self.dense.to(device=dev, dtype=dt)
            y = F.linear(xh, w)
            del w
        else:
            raise ValueError(f"Unknown VQ3Linear kind: {self.kind}")

        if self.lr_a is not None and self.lr_b is not None:
            lb = self.lr_b.to(device=dev, dtype=dt)
            la = self.lr_a.to(device=dev, dtype=dt)
            y = y + F.linear(F.linear(xh, lb), la)
            del la, lb

        return y.to(out_dtype)


class MmapEmbedding(nn.Module):
    """Low-RAM embedding lookup backed by fp16 safetensors or .npy mmap."""

    def __init__(self, weight_cpu_fp16: Tensor):
        super().__init__()
        self.weight_cpu = weight_cpu_fp16  # kept on CPU

    def forward(self, input_ids: Tensor) -> Tensor:
        ids_cpu = input_ids.detach().to("cpu")
        out = F.embedding(ids_cpu, self.weight_cpu)
        return out.to(device=input_ids.device, dtype=torch.float16)


def _make_vq3_linear(tensors: dict[str, Tensor], key: str, rot_seed: int | None, compute_dtype: torch.dtype) -> VQ3Linear:
    lr_a = lr_b = None
    if f"{key}.lr_a" in tensors:
        a = tensors[f"{key}.lr_a"].to(torch.float16).contiguous()
        b_np = tensors[f"{key}.lr_b"].float().numpy()
        if rot_seed is not None:
            b_np = _rotate_lr_b(b_np, rot_seed)
        else:
            b_np = b_np.astype(np.float16)
        lr_a = a
        lr_b = torch.from_numpy(b_np).contiguous()

    if f"{key}.int8" in tensors:
        return VQ3Linear(
            kind="int8",
            w_int8=tensors[f"{key}.int8"].contiguous(),
            scale=tensors[f"{key}.scale"].to(torch.float16).reshape(-1).contiguous(),
            lr_a=lr_a,
            lr_b=lr_b,
            rot_seed=rot_seed,
            compute_dtype=compute_dtype,
        )
    if f"{key}.lut" in tensors:
        scale = tensors[f"{key}.scale"].to(torch.float16).reshape(-1).contiguous() if f"{key}.scale" in tensors else None
        return VQ3Linear(
            kind="lut",
            lut=tensors[f"{key}.lut"].to(torch.float16).contiguous(),
            idx=tensors[f"{key}.idx"].to(torch.uint8).contiguous(),
            scale=scale,
            lr_a=lr_a,
            lr_b=lr_b,
            rot_seed=rot_seed,
            compute_dtype=compute_dtype,
        )
    if f"{key}.weight" in tensors:
        return VQ3Linear(
            kind="dense",
            dense=tensors[f"{key}.weight"].to(torch.float16).contiguous(),
            lr_a=lr_a,
            lr_b=lr_b,
            rot_seed=rot_seed,
            compute_dtype=compute_dtype,
        )
    raise KeyError(f"Missing quantized matrix {key} in export safetensors")


class CheckpointReader:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.wmap = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        self._handles: dict[str, object] = {}

    def get(self, name: str) -> Tensor:
        shard = self.wmap[name]
        h = self._handles.get(shard)
        if h is None:
            h = safe_open(self.model_dir / shard, framework="pt", device="cpu")
            self._handles[shard] = h
        return h.get_tensor(name)

    def close(self):
        self._handles.clear()


def load_vq3_skycua_agent(
    export_dir: Path,
    backbone_dir: Path,
    policy_dir: Path,
    mmproj_path: Path,
    device: torch.device,
    compute_dtype: torch.dtype = torch.float16,
):
    from accelerate import init_empty_weights
    from transformers import GenerationConfig, Qwen3_5Config, Qwen3_5ForConditionalGeneration

    t0 = time.perf_counter()
    meta = json.loads((policy_dir / "config.json").read_text())
    cfg = UnifiedConfig(**meta["model"])

    hf_cfg = Qwen3_5Config.from_pretrained(backbone_dir, local_files_only=True)
    hf_cfg._attn_implementation = "sdpa"
    n_layers = hf_cfg.text_config.num_hidden_layers

    with init_empty_weights(include_buffers=False):
        base = Qwen3_5ForConditionalGeneration(hf_cfg).requires_grad_(False)
    base.generation_config = GenerationConfig.from_pretrained(backbone_dir, local_files_only=True)

    # 1. Load small unquantized LM tensors from BF16 backbone safetensors
    ck = CheckpointReader(backbone_dir)
    small_suffixes = (
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "linear_attn.conv1d.weight",
        "linear_attn.A_log",
        "linear_attn.dt_bias",
        "linear_attn.in_proj_a.weight",
        "linear_attn.in_proj_b.weight",
        "linear_attn.norm.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
    )
    _set_param(base, "model.language_model.norm.weight", ck.get("model.language_model.norm.weight").to(device=device, dtype=compute_dtype))
    for i in range(n_layers):
        prefix = f"model.language_model.layers.{i}."
        for suf in small_suffixes:
            full = prefix + suf
            if full not in ck.wmap:
                continue
            val = ck.get(full)
            dt = torch.float32 if suf in ("linear_attn.A_log", "linear_attn.norm.weight") else compute_dtype
            _set_param(base, full, val.to(device=device, dtype=dt))

    # Embedding table (CPU fp16)
    embed_npy = Path.home() / "Models/vq27b/embed_tokens_fp16.npy"
    if embed_npy.exists():
        emb_w = torch.from_numpy(np.load(embed_npy, mmap_mode="r"))
    else:
        emb_w = ck.get("model.language_model.embed_tokens.weight").to(torch.float16).contiguous()
    base.model.language_model.embed_tokens = MmapEmbedding(emb_w)
    ck.close()

    # 2. Vision encoder from mmproj-BF16.gguf
    _load_visual_from_mmproj(base, mmproj_path, device, compute_dtype)
    base.model.language_model.rotary_emb.to(device)
    base.model.visual.rotary_emb.to(device)

    # 3. Replace all quantized projections (MLP + Mixer + lm_head) with VQ3Linear
    #    (SkyCUA LoRA is ALREADY baked into lr_a/lr_b in export_dir!)
    mix_readers = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")
    mix_writers = ("linear_attn.out_proj", "self_attn.o_proj")
    for i in range(n_layers):
        # MLP
        mlp_path = export_dir / f"layer_{i:02d}.safetensors"
        with safe_open(mlp_path, framework="pt") as f:
            mlp_meta = f.metadata() or {}
        t_mlp = load_file(mlp_path)
        online = mlp_meta.get("basis") == "online"
        s_in = int(mlp_meta["seed_in"]) if online and "seed_in" in mlp_meta else None
        s_mid = int(mlp_meta["seed_mid"]) if online and "seed_mid" in mlp_meta else None
        for m in ("gate", "up", "down"):
            rot = s_mid if m == "down" else s_in
            _set_module(base, f"model.language_model.layers.{i}.mlp.{m}_proj", _make_vq3_linear(t_mlp, m, rot, compute_dtype))
        del t_mlp

        # Mixer
        mix_path = export_dir / f"layer_{i:02d}_mixer.safetensors"
        with safe_open(mix_path, framework="pt") as f:
            mix_meta = f.metadata() or {}
        t_mix = load_file(mix_path)
        mon = mix_meta.get("basis") == "online"
        m_in = int(mix_meta["seed_in"]) if mon and "seed_in" in mix_meta else None
        m_out = int(mix_meta["seed_out"]) if mon and "seed_out" in mix_meta else None
        for name in mix_readers + mix_writers:
            if f"{name}.lut" in t_mix or f"{name}.int8" in t_mix or f"{name}.weight" in t_mix:
                rot = m_in if name in mix_readers else m_out
                _set_module(base, f"model.language_model.layers.{i}.{name}", _make_vq3_linear(t_mix, name, rot, compute_dtype))
        del t_mix

    # lm_head (for causal text writer _write())
    lm_t = load_file(export_dir / "lm_head.safetensors")
    _set_module(base, "lm_head", _make_vq3_linear(lm_t, "lm_head", None, compute_dtype))
    del lm_t

    # 4. Instantiate SkyCUA slots & UnifiedHeads directly (without attaching PEFT LoRA,
    #    because LoRA is already baked into VQ3Linear's lr_a/lr_b!)
    from skycua.unified_agent import UnifiedHeads
    from skycua.prompt_compiler import LATENT_COUNTS

    class VQ3SkyCUAAgent(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base
            self.config = cfg
            self.latent_slots = nn.Embedding(max(LATENT_COUNTS), cfg.hidden_size, dtype=torch.float32)
            self.action_slots = nn.Embedding(1, cfg.hidden_size, dtype=torch.float32)
            self.heads = UnifiedHeads(
                cfg,
                hf_cfg.text_config.num_attention_heads,
                hf_cfg.vision_config.hidden_size,
            )

    agent = VQ3SkyCUAAgent()
    heads_path = export_dir / "skycua_heads.safetensors"
    head_tensors = load_file(heads_path)
    with torch.no_grad():
        for name, value in head_tensors.items():
            _set_param(agent, name, value.to(device=device, dtype=torch.float32))
    agent.heads.to(device)
    agent.latent_slots.to(device)
    agent.action_slots.to(device)

    # Sanity check: zero meta tensors left
    meta_left = [n for n, p in agent.named_parameters() if p.is_meta] + [
        n for n, b in agent.named_buffers() if b.is_meta
    ]
    if meta_left:
        raise RuntimeError(f"Unpopulated meta tensors remain: {meta_left[:10]}")

    promote_gdn(agent.base)
    if device.type == "mps":
        for idx, layer in enumerate(agent.base.model.language_model.layers):
            if idx % 4 == 3:
                layer.register_forward_hook(lambda *_: torch.mps.empty_cache())

    print(f"Loaded VQ3+SkyCUA agent in {time.perf_counter() - t0:.1f}s (device={device}, dtype={compute_dtype})", flush=True)
    return agent.eval()


@torch.inference_mode()
def run_fast_step(agent, vit, req, image, *, is_causal: bool, device: torch.device):
    t0 = time.perf_counter()
    cfg = agent.config
    model = agent.base.model
    support = action_support(req.domain, cfg.action_version, req.context, req.capabilities)
    allowed = torch.tensor([op in support for op in agent.heads.op_names], device=device)

    vit.capture = False
    cpu = compile_prompt(vit.processor, cfg, req, image, "fast")
    pos, _ = model.get_rope_index(
        input_ids=cpu.input_ids,
        mm_token_type_ids=cpu.mm_token_type_ids,
        image_grid_thw=cpu.image_grid_thw,
        attention_mask=cpu.attention_mask,
    )
    all_images = cpu.mm_token_type_ids[0].nonzero().flatten().to(device)
    count = cpu.input_ids.size(1)
    valid = torch.ones(count, dtype=torch.bool, device=device)
    prompt = replace(cpu, attention_mask=valid[None]).to(device)
    pos_dev = pos.to(device).contiguous()
    patches, pre = vit.features

    emb = model.get_input_embeddings()(prompt.input_ids)
    emb.index_copy_(1, all_images, patches.to(emb)[None])
    slots = torch.cat((agent.latent_slots.weight[: cfg.num_latent_slots], agent.action_slots.weight))
    emb.index_copy_(1, prompt.slot_positions, slots.to(emb)[None])

    tap = DynamicTap(model.language_model.layers, prompt)
    with tap.capture():
        cache = FastWriterCache(model.language_model.config, valid)
        cache.valid = None
        if is_causal:
            result = model.language_model(
                inputs_embeds=emb,
                position_ids=pos_dev,
                attention_mask=None,
                is_causal=True,
                cache=cache,
                use_cache=True,
                return_dict=True,
            )
        else:
            result = model.language_model(
                inputs_embeds=emb,
                position_ids=pos_dev,
                attention_mask={"full_attention": None, "linear_attention": None},
                is_causal=False,
                cache=cache,
                use_cache=True,
                return_dict=True,
            )
    states = result.last_hidden_state[0]
    out = unified_forward(
        agent.heads,
        states.index_select(0, prompt.slot_positions[-1:])[0],
        states.index_select(0, prompt.image_positions),
        prompt.grid_hw,
        tap.logits(),
        pre,
        allowed,
    )
    action = decode_unified(agent.heads, out, cpu.grid_hw, req.domain)
    spatial_logits = [] if action.kind in NON_PRECISION else [out[k] for k in ("coordinate", "drag_end")[: len(action.points)]]
    entropy, score = gate_scores(out["op_logits"], spatial_logits)

    # Optional causal text writer if action is type/open_app
    typed_text = None
    if action.kind in ("type", "open_app"):
        tok = vit.processor.tokenizer
        from skycua.unified_agent import UnifiedAgent as _UA
        action, tokens, finish = _UA._write(
            agent,
            action,
            tok,
            result.cache,
            pos_dev.max(),
            lambda scores, _: int(scores.argmax()),
            native=True,
            max_new_tokens=32,
        )
        typed_text = action.text

    if device.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()
    dt = time.perf_counter() - t0
    del result, cache
    gc.collect()
    return action, entropy, score, dt, typed_text, cpu.grid_hw, count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", type=Path, default=Path("/Volumes/SSD4TB/skycua-forge/export/release_vq3pA_skycua"))
    ap.add_argument("--backbone", type=Path, default=Path("/Volumes/SSD4TB/SkyCUA-27B/backbone"))
    ap.add_argument("--policy", type=Path, default=Path("/Volumes/SSD4TB/SkyCUA-27B/policy"))
    ap.add_argument("--mmproj", type=Path, default=Path("/Volumes/SSD4TB/Qwen3.8-27B-GGUF/mmproj-BF16.gguf"))
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--modes", default="bidir,causal", help="Comma-separated: bidir,causal")
    args = ap.parse_args()

    device = torch.device(args.device)
    agent = load_vq3_skycua_agent(args.export, args.backbone, args.policy, args.mmproj, device, compute_dtype=torch.float16)
    bind_gdn(agent.base.model.language_model.layers, device)
    processor = load_processor(str(args.backbone))

    from transformers.vision_utils import (
        get_vision_cu_seqlens,
        get_vision_interpolation_indices_and_weights,
        get_vision_position_ids,
    )

    def _metadata(grid):
        grid_t = torch.tensor([grid])
        vision = agent.base.model.visual
        merge = vision.spatial_merge_size
        dev_grid = grid_t.to(device)
        indices, weights = get_vision_interpolation_indices_and_weights(
            dev_grid, vision.num_grid_per_side, vision.interpolation_mode,
            vision.interpolation_align_corners, merge,
        )
        return {
            "grid_thw": dev_grid,
            "interp_indices": indices,
            "interp_weights": weights,
            "position_ids": get_vision_position_ids(dev_grid, merge),
            "cu_seqlens": get_vision_cu_seqlens(grid_t),
        }

    def _encode(pixels, grid, meta):
        vis = agent.base.model.visual
        vis_dtype = next(vis.parameters()).dtype
        out = vis(pixels.to(device=device, dtype=vis_dtype), return_dict=True, **meta)
        patches = out.pooler_output
        return patches, pre_merger_rows(out.last_hidden_state, len(patches), agent.heads.vision_width)

    vit = FastVision(processor, device, next(agent.base.model.visual.parameters()).dtype, _encode, _metadata, processor_resize=True)

    tests = [
        ("desktop_format", "desktop", "writer_clean.png", "Open the Format menu", (118, 38)),
        ("browser_search", "browser", "web_gmail.png", "Click the search box", (459, 29)),
        ("browser_type", "browser", "web_gmail.png", "The Search mail input box is already focused. Type 'invoice' and press Enter.", None),
        ("mobile_random", "mobile", "mob_wikipedia.png", "Tap Random Article", (256, 163)),
    ]

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    summary = {}
    for mode in modes:
        is_causal = mode == "causal"
        print(f"\n================ MODE: {mode.upper()} (is_causal={is_causal}) ================", flush=True)
        summary[mode] = {}
        for name, domain, png_name, goal, gt_px in tests:
            png_path = SCRATCH / png_name
            im = Image.open(png_path).convert("RGB")
            req = replace(make_request(goal, png_path.read_bytes(), domain), mode="skycua_fast")
            action, ent, unc, dt, typed, grid_hw, seq_len = run_fast_step(
                agent, vit, req, im, is_causal=is_causal, device=device
            )
            px = None
            err = None
            if action.points:
                pt = action.points[0]
                px = (round(pt[0] * im.width), round(pt[1] * im.height))
                if gt_px is not None:
                    err = float(np.hypot(px[0] - gt_px[0], px[1] - gt_px[1]))
            print(
                f"  [{mode:6s}] {name:15s}: kind={action.kind:8s} px={str(px):12s} "
                f"gt={str(gt_px):12s} dist={f'{err:.1f}px' if err is not None else '-':8s} "
                f"text={typed!r} ent={ent:.3f} unc={unc:.3f} grid={grid_hw} seq={seq_len} ({dt:.1f}s)",
                flush=True,
            )
            summary[mode][name] = {
                "kind": action.kind,
                "pixel": px,
                "gt_pixel": gt_px,
                "dist_px": round(err, 1) if err is not None else None,
                "text": typed,
                "entropy": round(float(ent), 4),
                "uncertainty": round(float(unc), 4),
                "grid_hw": list(grid_hw),
                "seq_len": seq_len,
                "elapsed_s": round(dt, 2),
            }

    out_path = args.export / "vq3_eval_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved evaluation summary -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
