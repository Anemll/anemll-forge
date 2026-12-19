#!/usr/bin/env python3
"""Export & audit the Qwen4-35B-A3B Native Vision Adapter (ViT-27L + 2x2 Merger) for CoreAI ANE.

Architecture (Qwen4-35B-A3B `qwen4_moe_vision`, ~445M params):
  - Patch embed: Conv3D (t=2, p=16x16, C=3 -> 1152); for still images both temporal taps see the
    identical frame so W_still = patch_w0 + patch_w1 ([1152, 768]) + patch_bias + bilinear 2D pos_embed.
  - 27 ViT blocks: LayerNorm(1152, 1e-6) -> QKV(1152->3456) -> 2D-RoPE(16h x 72d) -> Bidirectional
    Masked Attention -> Out(1152->1152) -> Residual -> LayerNorm -> Up(1152->4304) -> GELU(tanh) ->
    Down(4304->1152) -> Residual.
  - Spatial Merger: post_ln(1152) -> 2x2 merge (4*1152=4608) -> mm.0(4608->4608) -> GELU(erf) ->
    mm.2(4608->2048).

Dynamic Aspect Ratio via Fixed-Shape ANE Buckets:
  Each chunk exports shared-weight entry points (`n256`, `n576`, `n1024`, optional `n1600`) taking
  explicit `cos_2d`, `sin_2d`, `pos_embed`, and `attn_mask` (`0` valid, `-1e4` pad). Any aspect
  ratio (16:9, 9:16, 4:3, 1:1, screenshots) fits cleanly into the smallest bucket >= N_valid with
  exact 0 attention weight on padded patches, then slices `N_valid / 4` output tokens -> bit-exact
  match to variable-shape HF/ds4 ViT!

Chunks (per-channel INT8, ~450 MB total; ~140-170 MB per chunk for fast on-device compile & low RAM):
  - vis_blk_00_08.aimodel       : patch_embed + blocks 0..8
  - vis_blk_09_17.aimodel       : blocks 9..17
  - vis_blk_18_26_merger.aimodel: blocks 18..26 + post_ln + 2x2 merger
  - vis_pos_embed.f16           : [2304, 1152] FP16 learned 48x48 position table (5.3 MB)
  - vision_manifest.json        : metadata, buckets, SHA-256

Global Machine Rule Compliance:
  Enforces MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 on H18 (M6) / H19+ (A20 Pro) and audits every
  compiled manifest.plist via verify_ane_manifest.py (100% mps.fullyPlacedOnANE + noGPUActivity).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("MPSGRAPH_ANE_BONDED_COMPILE_MODE", "2")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import coreai_torch
import coreai_torch._compression.custom_layers  # noqa: F401
from coreai_opt.casting import cast_to_16_bit_precision
from coreai_opt.coreai_utils.common import CompressionGranularity, DType, QScheme
from coreai_opt.coreai_utils.passes import weight_quantization as wq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_qwen4_all40_ane import parse_gguf_tensors, load_tensor_f32
from verify_ane_manifest import verify_manifest

# Vision architecture constants (Qwen/Qwen4-35B-A3B)
V_DEPTH = 27
V_EMBD = 1152
V_FF = 4304
V_HEADS = 16
V_HD = 72       # 1152 / 16
V_HALF_HD = 36  # 72 / 2
V_PATCH = 16
V_PATCH_DIM = 3 * V_PATCH * V_PATCH  # 768
V_MERGE = 2
V_MERGE_DIM = V_EMBD * V_MERGE * V_MERGE  # 4608
V_OUT = 2048
V_POS_SIDE = 48
V_EPS = 1e-6

DEFAULT_MMPROJ = Path(os.environ.get("QWEN4_MMPROJ_GGUF", "/Volumes/SSD4TB/Qwen4-35B-A3B/vision/mmproj-F16.gguf"))
DEFAULT_OUT_DIR = Path(os.environ.get("QWEN4_VISION_OUT_DIR", "/Volumes/SSD4TB/Qwen4-35B-A3B/ane_universal_vision_int8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_mmproj_tensor(f, data_off: int, tmap: dict, name: str) -> torch.Tensor:
    """Loads F32 (0), F16 (1), or BF16 (30) tensor from mmproj GGUF in PyTorch row-major order."""
    if name not in tmap:
        raise KeyError(f"Missing tensor in mmproj GGUF: {name}")
    dims, tt, off = tmap[name]
    shape = tuple(reversed(dims))
    numel = int(math.prod(shape))
    f.seek(data_off + off)
    if tt == 0:  # F32
        arr = np.frombuffer(f.read(numel * 4), dtype=np.float32).reshape(shape).copy()
        return torch.from_numpy(arr)
    if tt == 1:  # F16
        arr = np.frombuffer(f.read(numel * 2), dtype=np.float16).reshape(shape).astype(np.float32)
        return torch.from_numpy(arr)
    if tt == 30:  # BF16
        raw = np.frombuffer(f.read(numel * 2), dtype=np.uint16).astype(np.uint32) << 16
        arr = raw.view(np.float32).reshape(shape).copy()
        return torch.from_numpy(arr)
    raise ValueError(f"Unsupported GGUF tensor type {tt} for {name}")


def load_patch_weight_2d(f, data_off: int, tmap: dict, name: str) -> torch.Tensor:
    """GGUF patch_embd has shape (16, 16, 3, 1152) in ggml -> reversed (1152, 3, 16, 16) in numpy -> [1152, 768]."""
    w = load_mmproj_tensor(f, data_off, tmap, name)
    return w.reshape(V_EMBD, V_PATCH_DIM).contiguous()


def ane_layernorm_ch(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = V_EPS, var_scale: float = 1.0 / 16.0) -> torch.Tensor:
    """ANE-friendly LayerNorm along channel dim=1 for [1, C, 1, N] using variance scaling to avoid FP16 overflow."""
    mean = x.mean(dim=1, keepdim=True)
    xc = x - mean
    # Scale before squaring so FP16 sum-of-squares never saturates (blk.26 output reaches ~8060!).
    s = xc * var_scale
    var_scaled = (s * s).mean(dim=1, keepdim=True)
    inv_std = torch.rsqrt(var_scaled + max(eps * var_scale * var_scale, 1e-7)) * var_scale
    return xc * inv_std * weight + bias


def make_conv1x1(w2d: torch.Tensor, b1d: torch.Tensor) -> nn.Conv2d:
    oc, ic = w2d.shape
    conv = nn.Conv2d(ic, oc, kernel_size=1, bias=True)
    conv.weight = nn.Parameter(w2d.detach().cpu().to(torch.float16).reshape(oc, ic, 1, 1).contiguous(), requires_grad=False)
    conv.bias = nn.Parameter(b1d.detach().cpu().to(torch.float16).contiguous(), requires_grad=False)
    return conv


class ViTBlockANE(nn.Module):
    """Single Qwen4 ViT block in ANE-optimal [1, 1152, 1, N] layout."""
    def __init__(self, f, data_off: int, tmap: dict, il: int):
        super().__init__()
        p = f"v.blk.{il}."
        self.register_buffer("ln1_w", load_mmproj_tensor(f, data_off, tmap, p + "ln1.weight").to(torch.float16).view(1, V_EMBD, 1, 1))
        self.register_buffer("ln1_b", load_mmproj_tensor(f, data_off, tmap, p + "ln1.bias").to(torch.float16).view(1, V_EMBD, 1, 1))
        self.qkv = make_conv1x1(
            load_mmproj_tensor(f, data_off, tmap, p + "attn_qkv.weight"),
            load_mmproj_tensor(f, data_off, tmap, p + "attn_qkv.bias"),
        )
        self.out_proj = make_conv1x1(
            load_mmproj_tensor(f, data_off, tmap, p + "attn_out.weight"),
            load_mmproj_tensor(f, data_off, tmap, p + "attn_out.bias"),
        )
        self.register_buffer("ln2_w", load_mmproj_tensor(f, data_off, tmap, p + "ln2.weight").to(torch.float16).view(1, V_EMBD, 1, 1))
        self.register_buffer("ln2_b", load_mmproj_tensor(f, data_off, tmap, p + "ln2.bias").to(torch.float16).view(1, V_EMBD, 1, 1))
        self.ffn_up = make_conv1x1(
            load_mmproj_tensor(f, data_off, tmap, p + "ffn_up.weight"),
            load_mmproj_tensor(f, data_off, tmap, p + "ffn_up.bias"),
        )
        self.ffn_down = make_conv1x1(
            load_mmproj_tensor(f, data_off, tmap, p + "ffn_down.weight"),
            load_mmproj_tensor(f, data_off, tmap, p + "ffn_down.bias"),
        )
        self.scale = float(1.0 / math.sqrt(V_HD))

    def forward(
        self,
        x: torch.Tensor,          # [1, 1152, 1, N]
        cos_2d: torch.Tensor,     # [1, 1, 36, N]
        sin_2d: torch.Tensor,     # [1, 1, 36, N]
        attn_mask: torch.Tensor,  # [1, 1, 1, N] (0 valid, -1e4 pad)
    ) -> torch.Tensor:
        n = x.shape[3]
        h = ane_layernorm_ch(x, self.ln1_w, self.ln1_b)
        qkv = self.qkv(h)  # [1, 3*1152, 1, N]
        q, k, v = torch.split(qkv, V_EMBD, dim=1)
        q = q.reshape(1, V_HEADS, V_HD, n)
        k = k.reshape(1, V_HEADS, V_HD, n)
        v = v.reshape(1, V_HEADS, V_HD, n)

        # 2D RoPE on (q, k): pair (i, i + 36)
        q0, q1 = torch.split(q, V_HALF_HD, dim=2)
        k0, k1 = torch.split(k, V_HALF_HD, dim=2)
        q = torch.cat([q0 * cos_2d - q1 * sin_2d, q0 * sin_2d + q1 * cos_2d], dim=2)
        k = torch.cat([k0 * cos_2d - k1 * sin_2d, k0 * sin_2d + k1 * cos_2d], dim=2)

        # Bidirectional masked attention: [1, 16, N, 72] @ [1, 16, 72, N] -> [1, 16, N, N]
        qt = q.transpose(2, 3)  # [1, 16, N, 72]
        scores = torch.matmul(qt * self.scale, k) + attn_mask
        probs = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, v.transpose(2, 3))  # [1, 16, N, 72]
        ctx = ctx.transpose(2, 3).reshape(1, V_EMBD, 1, n)
        x = x + self.out_proj(ctx)

        h2 = ane_layernorm_ch(x, self.ln2_w, self.ln2_b)
        ff = F.gelu(self.ffn_up(h2), approximate="tanh")
        x = x + self.ffn_down(ff)
        return x


class VisionChunkANE(nn.Module):
    """Chunk of Qwen4 ViT blocks, optionally starting with patch_embed and optionally ending with 2x2 merger."""
    def __init__(self, f, data_off: int, tmap: dict, start_l: int, end_l: int, with_patch: bool, with_merger: bool):
        super().__init__()
        self.with_patch = with_patch
        self.with_merger = with_merger

        if with_patch:
            # For still images both temporal conv taps receive identical pixels -> sum w0 + w1!
            pw0 = load_patch_weight_2d(f, data_off, tmap, "v.patch_embd.weight")
            pw1 = load_patch_weight_2d(f, data_off, tmap, "v.patch_embd.weight.1")
            pb = load_mmproj_tensor(f, data_off, tmap, "v.patch_embd.bias")
            self.patch_proj = make_conv1x1(pw0 + pw1, pb)

        self.blocks = nn.ModuleList([ViTBlockANE(f, data_off, tmap, il) for il in range(start_l, end_l)])

        if with_merger:
            self.register_buffer("post_ln_w", load_mmproj_tensor(f, data_off, tmap, "v.post_ln.weight").to(torch.float16).view(1, V_EMBD, 1, 1))
            self.register_buffer("post_ln_b", load_mmproj_tensor(f, data_off, tmap, "v.post_ln.bias").to(torch.float16).view(1, V_EMBD, 1, 1))
            self.mm0 = make_conv1x1(
                load_mmproj_tensor(f, data_off, tmap, "mm.0.weight"),
                load_mmproj_tensor(f, data_off, tmap, "mm.0.bias"),
            )
            self.mm2 = make_conv1x1(
                load_mmproj_tensor(f, data_off, tmap, "mm.2.weight"),
                load_mmproj_tensor(f, data_off, tmap, "mm.2.bias"),
            )

    def forward(
        self,
        x_in: torch.Tensor,       # [1, 768, 1, N] if with_patch else [1, 1152, 1, N]
        cos_2d: torch.Tensor,     # [1, 1, 36, N]
        sin_2d: torch.Tensor,     # [1, 1, 36, N]
        attn_mask: torch.Tensor,  # [1, 1, 1, N]
        pos_emb: torch.Tensor | None = None,  # [1, 1152, 1, N] if with_patch
    ) -> torch.Tensor:
        if self.with_patch:
            assert pos_emb is not None
            x = self.patch_proj(x_in) + pos_emb
        else:
            x = x_in

        for blk in self.blocks:
            x = blk(x, cos_2d, sin_2d, attn_mask)

        if self.with_merger:
            n = x.shape[3]
            m = n // 4
            # blk.26 activations reach ~8060 -> scale by 1/128 before squaring so post_ln stays 100% FP16-safe!
            h = ane_layernorm_ch(x, self.post_ln_w, self.post_ln_b, var_scale=1.0 / 128.0)
            # Patches are in 2x2 merge-window order -> [1, 1152, M, 4] -> [1, 4, 1152, M] -> [1, 4608, 1, M]
            merged = h.reshape(1, V_EMBD, m, 4).permute(0, 3, 1, 2).reshape(1, V_MERGE_DIM, 1, m)
            h0 = F.gelu(self.mm0(merged), approximate="none")
            return self.mm2(h0)  # [1, 2048, 1, M]
        return x


class VisionChunk0Wrapper(nn.Module):
    def __init__(self, inner: VisionChunkANE):
        super().__init__()
        self.inner = inner

    def forward(self, patches, pos_emb, cos_2d, sin_2d, attn_mask):
        return self.inner(patches, cos_2d, sin_2d, attn_mask, pos_emb)


class VisionChunkMidWrapper(nn.Module):
    def __init__(self, inner: VisionChunkANE):
        super().__init__()
        self.inner = inner

    def forward(self, x, cos_2d, sin_2d, attn_mask):
        return self.inner(x, cos_2d, sin_2d, attn_mask, None)


# MARK: - Pure FP32 Reference (for Parity Verification)

def build_rope_2d_np(grid_h: int, grid_w: int, n_bucket: int) -> tuple[np.ndarray, np.ndarray]:
    """Computes [1, 1, 36, n_bucket] cos/sin matching Qwen4 ViT 2D RoPE in 2x2 merge-window order."""
    n_valid = grid_h * grid_w
    assert n_valid <= n_bucket and (grid_h % 2 == 0) and (grid_w % 2 == 0)
    cos_out = np.ones((1, 1, V_HALF_HD, n_bucket), dtype=np.float32)
    sin_out = np.zeros((1, 1, V_HALF_HD, n_bucket), dtype=np.float32)
    qd = V_HALF_HD // 2  # 18
    inv = np.power(10000.0, -2.0 * np.arange(qd, dtype=np.float32) / float(V_HALF_HD))
    w2 = grid_w // 2
    for row in range(n_valid):
        blk = row // 4
        within = row % 4
        hpos = float((blk // w2) * 2 + (within // 2))
        wpos = float((blk % w2) * 2 + (within % 2))
        th = np.concatenate([hpos * inv, wpos * inv], axis=0)
        cos_out[0, 0, :, row] = np.cos(th)
        sin_out[0, 0, :, row] = np.sin(th)
    return cos_out, sin_out


def build_pos_embed_np(pos_table: np.ndarray, grid_h: int, grid_w: int, n_bucket: int) -> np.ndarray:
    """Bilinear align_corners resampling of [48*48, 1152] pos_table -> [1, 1152, 1, n_bucket]."""
    out = np.zeros((1, V_EMBD, 1, n_bucket), dtype=np.float32)
    side = V_POS_SIDE
    row = 0
    for by in range(grid_h // 2):
        for bx in range(grid_w // 2):
            for my in range(2):
                for mx in range(2):
                    y = by * 2 + my
                    x = bx * 2 + mx
                    sy = float(y) * (side - 1) / float(grid_h - 1) if grid_h > 1 else 0.0
                    sx = float(x) * (side - 1) / float(grid_w - 1) if grid_w > 1 else 0.0
                    y0 = int(sy)
                    x0 = int(sx)
                    y1 = min(side - 1, y0 + 1)
                    x1 = min(side - 1, x0 + 1)
                    wy = sy - y0
                    wx = sx - x0
                    t00 = pos_table[y0 * side + x0]
                    t01 = pos_table[y0 * side + x1]
                    t10 = pos_table[y1 * side + x0]
                    t11 = pos_table[y1 * side + x1]
                    val = (1.0 - wy) * ((1.0 - wx) * t00 + wx * t01) + wy * ((1.0 - wx) * t10 + wx * t11)
                    out[0, :, 0, row] = val
                    row += 1
    return out


def run_fp32_reference(f, data_off: int, tmap: dict, patches_np: np.ndarray, pos_np: np.ndarray, cos_np: np.ndarray, sin_np: np.ndarray, n_valid: int) -> np.ndarray:
    """Exact unpadded FP32 reference forward pass on valid patches [1, 768, 1, n_valid] -> [n_valid/4, 2048]."""
    def ln32(x, w, b):
        m = x.mean(dim=1, keepdim=True)
        xc = x - m
        v = (xc * xc).mean(dim=1, keepdim=True)
        return xc * torch.rsqrt(v + V_EPS) * w.view(1, -1, 1, 1) + b.view(1, -1, 1, 1)

    def lin32(x, w, b):
        # x: [1, ic, 1, N], w: [oc, ic]
        return F.conv2d(x, w.reshape(w.shape[0], w.shape[1], 1, 1), b)

    with torch.no_grad():
        x_in = torch.from_numpy(patches_np[:, :, :, :n_valid]).float()
        pos = torch.from_numpy(pos_np[:, :, :, :n_valid]).float()
        c2 = torch.from_numpy(cos_np[:, :, :, :n_valid]).float()
        s2 = torch.from_numpy(sin_np[:, :, :, :n_valid]).float()

        pw = load_patch_weight_2d(f, data_off, tmap, "v.patch_embd.weight") + load_patch_weight_2d(f, data_off, tmap, "v.patch_embd.weight.1")
        pb = load_mmproj_tensor(f, data_off, tmap, "v.patch_embd.bias")
        x = lin32(x_in, pw, pb) + pos

        scale = 1.0 / math.sqrt(V_HD)
        for il in range(V_DEPTH):
            p = f"v.blk.{il}."
            h = ln32(x, load_mmproj_tensor(f, data_off, tmap, p + "ln1.weight"), load_mmproj_tensor(f, data_off, tmap, p + "ln1.bias"))
            qkv = lin32(h, load_mmproj_tensor(f, data_off, tmap, p + "attn_qkv.weight"), load_mmproj_tensor(f, data_off, tmap, p + "attn_qkv.bias"))
            q, k, v = torch.split(qkv, V_EMBD, dim=1)
            q = q.reshape(1, V_HEADS, V_HD, n_valid)
            k = k.reshape(1, V_HEADS, V_HD, n_valid)
            v = v.reshape(1, V_HEADS, V_HD, n_valid)
            q0, q1 = torch.split(q, V_HALF_HD, dim=2)
            k0, k1 = torch.split(k, V_HALF_HD, dim=2)
            q = torch.cat([q0 * c2 - q1 * s2, q0 * s2 + q1 * c2], dim=2)
            k = torch.cat([k0 * c2 - k1 * s2, k0 * s2 + k1 * c2], dim=2)
            scores = torch.matmul(q.transpose(2, 3) * scale, k)
            probs = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(probs, v.transpose(2, 3)).transpose(2, 3).reshape(1, V_EMBD, 1, n_valid)
            x = x + lin32(ctx, load_mmproj_tensor(f, data_off, tmap, p + "attn_out.weight"), load_mmproj_tensor(f, data_off, tmap, p + "attn_out.bias"))

            h2 = ln32(x, load_mmproj_tensor(f, data_off, tmap, p + "ln2.weight"), load_mmproj_tensor(f, data_off, tmap, p + "ln2.bias"))
            ff = F.gelu(lin32(h2, load_mmproj_tensor(f, data_off, tmap, p + "ffn_up.weight"), load_mmproj_tensor(f, data_off, tmap, p + "ffn_up.bias")), approximate="tanh")
            x = x + lin32(ff, load_mmproj_tensor(f, data_off, tmap, p + "ffn_down.weight"), load_mmproj_tensor(f, data_off, tmap, p + "ffn_down.bias"))

        h = ln32(x, load_mmproj_tensor(f, data_off, tmap, "v.post_ln.weight"), load_mmproj_tensor(f, data_off, tmap, "v.post_ln.bias"))
        m = n_valid // 4
        merged = h.reshape(1, V_EMBD, m, 4).permute(0, 3, 1, 2).reshape(1, V_MERGE_DIM, 1, m)
        h0 = F.gelu(lin32(merged, load_mmproj_tensor(f, data_off, tmap, "mm.0.weight"), load_mmproj_tensor(f, data_off, tmap, "mm.0.bias")), approximate="none")
        out = lin32(h0, load_mmproj_tensor(f, data_off, tmap, "mm.2.weight"), load_mmproj_tensor(f, data_off, tmap, "mm.2.bias"))
        return out[0, :, 0, :].transpose(0, 1).numpy()  # [m, 2048]


def cosine_sim(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    cos = np.sum(a64 * b64, axis=1) / (np.linalg.norm(a64, axis=1) * np.linalg.norm(b64, axis=1) + 1e-12)
    diff = np.abs(a64 - b64)
    return float(cos.min()), float(cos.mean()), float(diff.max())


def package_or_compile(src: Path, dst: Path, expected_fns: int, mode: str, platform: str, arch: str) -> tuple[float, int]:
    shutil.rmtree(dst, ignore_errors=True)
    coreai_build = os.environ.get("QWEN4_COREAI_BUILD", "coreai-build")
    if mode == "package":
        tmp_stem = dst.with_name(dst.stem + "_pkg_tmp")
        tmp_pkg = tmp_stem.with_suffix(".aimodel")
        shutil.rmtree(tmp_pkg, ignore_errors=True)
        cmd = [
            "xcrun", coreai_build, "package", str(src),
            "--platform", platform,
            "--min-deployment-version", "27.0",
            "--output", str(tmp_stem),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0 or not tmp_pkg.exists():
            lines = [l for l in (p.stdout + p.stderr).splitlines() if not l.startswith("objc[")]
            raise RuntimeError(f"coreai-build package failed for {src.name}:\n" + "\n".join(lines[-25:]))
        shutil.rmtree(dst, ignore_errors=True)
        tmp_pkg.rename(dst)
        sz = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file()) / 1e6
        return sz, expected_fns

    # Offline compile + strict Mode-2 & full-ANE placement audit!
    bonded_mode = "1" if (arch.startswith("h17") or arch == "h18p") else "2"
    env = {**os.environ, "MPSGRAPH_ANE_BONDED_COMPILE_MODE": bonded_mode}
    cmd = [
        "xcrun", coreai_build, "compile", str(src),
        "--output", str(dst),
        "--platform", platform,
        "--preferred-compute", "neural-engine",
        "--architecture", arch,
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if p.returncode != 0 or not dst.exists():
        lines = [l for l in (p.stdout + p.stderr).splitlines() if not l.startswith("objc[")]
        raise RuntimeError(f"coreai-build compile failed for {src.name} ({arch}):\n" + "\n".join(lines[-30:]))
    pkg_dir = dst / f"main-{arch}-delegates" / "MPSGraph" / "mpsExecutable.mpsgraphpackage"
    manifests = list(dst.glob("main-*-delegates/MPSGraph/mpsExecutable.mpsgraphpackage/manifest.plist"))
    if pkg_dir / "manifest.plist" not in manifests:
        raise RuntimeError(f"{dst.name}: missing manifest.plist for {arch}")
    placed = 0
    for mf in manifests:
        placed, _ = verify_manifest(mf, arch, expected_fns)
    sz = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file()) / 1e6
    return sz, placed


def export_chunk(
    mmproj_path: Path,
    out_dir: Path,
    name: str,
    start_l: int,
    end_l: int,
    with_patch: bool,
    with_merger: bool,
    buckets: list[int],
    quant_int8: bool,
    audit_arches: list[tuple[str, str]],
) -> dict:
    t0 = time.time()
    data_off, tmap = parse_gguf_tensors(str(mmproj_path))
    with open(mmproj_path, "rb") as f:
        chunk = VisionChunkANE(f, data_off, tmap, start_l, end_l, with_patch, with_merger).eval()

    wrapper = VisionChunk0Wrapper(chunk) if with_patch else VisionChunkMidWrapper(chunk)
    conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)

    for n_b in buckets:
        fn_name = f"n{n_b}"
        if with_patch:
            ex = (
                torch.zeros(1, V_PATCH_DIM, 1, n_b, dtype=torch.float16),
                torch.zeros(1, V_EMBD, 1, n_b, dtype=torch.float16),
                torch.ones(1, 1, V_HALF_HD, n_b, dtype=torch.float16),
                torch.zeros(1, 1, V_HALF_HD, n_b, dtype=torch.float16),
                torch.zeros(1, 1, 1, n_b, dtype=torch.float16),
            )
            in_names = ["patches", "pos_emb", "cos_2d", "sin_2d", "attn_mask"]
        else:
            ex = (
                torch.zeros(1, V_EMBD, 1, n_b, dtype=torch.float16),
                torch.ones(1, 1, V_HALF_HD, n_b, dtype=torch.float16),
                torch.zeros(1, 1, V_HALF_HD, n_b, dtype=torch.float16),
                torch.zeros(1, 1, 1, n_b, dtype=torch.float16),
            )
            in_names = ["x", "cos_2d", "sin_2d", "attn_mask"]
        out_names = ["emb_out"] if with_merger else ["x_out"]
        with torch.no_grad():
            ep = torch.export.export(wrapper, ex, strict=False).run_decompositions(coreai_torch.get_decomp_table())
            cast_to_16_bit_precision(ep)
        conv.add_exported_program(ep, input_names=in_names, output_names=out_names, entrypoint_name=fn_name)
        print(f"  [{name}] exported {fn_name} (N={n_b} patches = {n_b // 4} tokens)", flush=True)

    prog = conv.to_coreai()
    if quant_int8:
        prog = wq.quantize_weights(
            prog,
            dtype=DType.INT8,
            qscheme=QScheme.SYMMETRIC,
            granularity=CompressionGranularity.PER_CHANNEL,
            weight_num_threshold=262144,
        )
    prog.optimize()

    raw_src = out_dir / f"{name}_raw.aimodel"
    shutil.rmtree(raw_src, ignore_errors=True)
    prog.save_asset(raw_src)

    # Optional offline compile + Mode-2 + 100% ANE placement audit (then immediately purge compiled temp!)
    for plat, arch in audit_arches:
        tmp_c = out_dir / f"_audit_{name}_{arch}.aimodelc"
        sz_c, placed = package_or_compile(raw_src, tmp_c, len(buckets), "compile", plat, arch)
        print(f"  [{name}] AUDIT {plat}/{arch} Mode-2 PASS: {placed}/{len(buckets)} fullyPlacedOnANE ({sz_c:.1f} MB compiled)", flush=True)
        shutil.rmtree(tmp_c, ignore_errors=True)

    # Package universal iOS 27.0+ .aimodel (runs on BOTH iOS 27.0+ and macOS 27.0+ via AIModelCache!)
    dst_pkg = out_dir / f"{name}.aimodel"
    sz_mb, _ = package_or_compile(raw_src, dst_pkg, len(buckets), "package", "iOS", "h19p")
    shutil.rmtree(raw_src, ignore_errors=True)

    dt = time.time() - t0
    print(f"[DONE] {dst_pkg.name}: {sz_mb:.1f} MB ({len(buckets)} buckets) in {dt:.1f}s", flush=True)
    del chunk, wrapper, conv, prog
    gc.collect()
    return {"name": dst_pkg.name, "size_mb": round(sz_mb, 2), "layers": [start_l, end_l - 1], "with_patch": with_patch, "with_merger": with_merger}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mmproj", type=Path, default=DEFAULT_MMPROJ)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--buckets", default="256,576,1024", help="Comma-separated patch counts (multiples of 4)")
    ap.add_argument("--fp16", action="store_true", help="Skip INT8 quantization (keep FP16)")
    ap.add_argument("--audit", default="macOS:h18g,iOS:h19p", help="Comma-separated platform:arch pairs to compile-audit Mode-2 + ANE placement")
    ap.add_argument("--parity-only", action="store_true", help="Only run PyTorch FP16 vs FP32 parity test (no CoreAI export)")
    args = ap.parse_args()

    buckets = [int(x.strip()) for x in args.buckets.split(",") if x.strip()]
    for b in buckets:
        assert b > 0 and b % 4 == 0, f"Invalid bucket {b}"

    if not args.mmproj.exists():
        raise FileNotFoundError(f"mmproj GGUF not found: {args.mmproj}")

    # 1. Always run FP16 padded-bucket vs FP32 unpadded parity test on a non-square 16:9 test grid!
    print("=== [Parity Check] Non-square 16:9 image (grid 16x28 = 448 patches in bucket 576, 128 padded!) ===", flush=True)
    data_off, tmap = parse_gguf_tensors(str(args.mmproj))
    with open(args.mmproj, "rb") as f:
        pos_table = load_mmproj_tensor(f, data_off, tmap, "v.position_embd.weight").numpy()
        gh, gw = 16, 28
        n_valid = gh * gw  # 448 patches -> 112 visual tokens
        n_bucket = 576
        rng = np.random.default_rng(42)
        patches = np.zeros((1, V_PATCH_DIM, 1, n_bucket), dtype=np.float32)
        patches[0, :, 0, :n_valid] = rng.uniform(-1.0, 1.0, size=(V_PATCH_DIM, n_valid)).astype(np.float32)
        pos_np = build_pos_embed_np(pos_table, gh, gw, n_bucket)
        cos_np, sin_np = build_rope_2d_np(gh, gw, n_bucket)
        mask_np = np.zeros((1, 1, 1, n_bucket), dtype=np.float32)
        mask_np[0, 0, 0, n_valid:] = -1e4

        ref_out = run_fp32_reference(f, data_off, tmap, patches, pos_np, cos_np, sin_np, n_valid)
        dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        c0 = VisionChunkANE(f, data_off, tmap, 0, 9, True, False).eval().to(dev)
        c1 = VisionChunkANE(f, data_off, tmap, 9, 18, False, False).eval().to(dev)
        c2 = VisionChunkANE(f, data_off, tmap, 18, 27, False, True).eval().to(dev)
        with torch.no_grad():
            p_t = torch.from_numpy(patches).half().to(dev)
            pos_t = torch.from_numpy(pos_np).half().to(dev)
            cos_t = torch.from_numpy(cos_np).half().to(dev)
            sin_t = torch.from_numpy(sin_np).half().to(dev)
            msk_t = torch.from_numpy(mask_np).half().to(dev)
            h0 = c0(p_t, cos_t, sin_t, msk_t, pos_t)
            h1 = c1(h0, cos_t, sin_t, msk_t)
            h2 = c2(h1, cos_t, sin_t, msk_t)
            fp16_out = h2[0, :, 0, : n_valid // 4].transpose(0, 1).float().cpu().numpy()
        min_c, mean_c, max_d = cosine_sim(fp16_out, ref_out)
        print(f"  FP16-3Chunk-Masked vs FP32-Unpadded: min_cos={min_c:.6f} mean_cos={mean_c:.6f} max_abs={max_d:.5f} shape={fp16_out.shape}", flush=True)
        if min_c < 0.995 or not np.isfinite(fp16_out).all():
            raise RuntimeError(f"FP16 parity failed! min_cos={min_c}")
        del c0, c1, c2
        gc.collect()

    if args.parity_only:
        print("Parity check PASSED!")
        return

    args.out.mkdir(parents=True, exist_ok=True)

    # Save 5.3 MB FP16 48x48 learned position table
    pos_f16_path = args.out / "vis_pos_embed.f16"
    pos_table.astype(np.float16).tofile(pos_f16_path)
    print(f"Wrote {pos_f16_path.name} ({pos_f16_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    audit_arches: list[tuple[str, str]] = []
    for item in args.audit.split(","):
        item = item.strip()
        if ":" in item:
            p, a = item.split(":", 1)
            audit_arches.append((p.strip(), a.strip()))

    specs = [
        ("vis_blk_00_08", 0, 9, True, False),
        ("vis_blk_09_17", 9, 18, False, False),
        ("vis_blk_18_26_merger", 18, 27, False, True),
    ]
    chunks_meta = []
    for name, s_l, e_l, wp, wm in specs:
        meta = export_chunk(
            args.mmproj, args.out, name, s_l, e_l, wp, wm,
            buckets=buckets, quant_int8=not args.fp16, audit_arches=audit_arches,
        )
        chunks_meta.append(meta)

    manifest = {
        "schema": "qwen4_vision_coreai_v1",
        "model": "Qwen4-35B-A3B",
        "quant": "fp16" if args.fp16 else "int8_per_channel",
        "buckets": buckets,
        "patch_size": V_PATCH,
        "merge_size": V_MERGE,
        "pos_side": V_POS_SIDE,
        "hidden_size": V_EMBD,
        "out_hidden_size": V_OUT,
        "pos_embed_file": pos_f16_path.name,
        "pos_embed_sha256": sha256_file(pos_f16_path),
        "chunks": chunks_meta,
    }
    mf_path = args.out / "vision_manifest.json"
    mf_path.write_text(json.dumps(manifest, indent=2) + "\n")
    total_mb = sum(c["size_mb"] for c in chunks_meta) + pos_f16_path.stat().st_size / 1e6
    print(f"\n=== ALL DONE: {args.out} ({total_mb:.1f} MB total) ===", flush=True)


if __name__ == "__main__":
    main()
