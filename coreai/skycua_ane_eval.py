#!/usr/bin/env python3
"""End-to-end CoreAI ANE SkyCUA-27B evaluator (3-bit VQ + SkyCUA LoRA + ANE Vision Encoder).

Pipeline (100% Apple Neural Engine for Vision + 64-layer 3-bit VQ LLM + LM Head, Mode 2):
  1. ANE Vision Encoder (`Qwen38VisionANE`): screenshot -> `emb_out` [M, 5120] + `pre_merger` [M, 4, 1152]
  2. Host prompt compiler + 3D M-RoPE (`get_rope_index` + `Qwen3_5TextRotaryEmbedding`) + slot splicing
  3. ANE 64-layer 3-bit VQ SkyCUA (`CoreAIQwenBridge` with `p64_8k`, `v8_8k`, `SKYCUA_QTAP=1`):
     - Collects pre-norm hidden states `y` -> final RMSNorm -> `h_action` + `image_states`
     - Collects post-RoPE `q_action` from `q<j>_new` + `k_img` from host KV cache -> `ActionAttention` logits
  4. Host FP32 `UnifiedHeads` + `decode_unified` -> action + subpatch pixel coordinates
  5. ANE Causal Text Writer (`v8_8k` + `head_T8`) continuing directly from populated KV + GDN state for `type`/`open_app`

Usage:
  MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 /path/to/SkyCUA/.venv/bin/python coreai/skycua_ane_eval.py
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("MPSGRAPH_ANE_BONDED_COMPILE_MODE", "2")

import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
import torch
from torch import nn

COREAI_DIR = Path(__file__).resolve().parent
FORGE_ROOT = COREAI_DIR.parent
SCRIPTS_DIR = FORGE_ROOT / "scripts"
BRIDGE_DIR = COREAI_DIR / "swift_bridge"
SKYCUA_ROOT = Path("/Users/anemll/SourceRelease/GITHUB/ML_playground/SkyCUA")

for p in (str(COREAI_DIR), str(SCRIPTS_DIR), str(BRIDGE_DIR), str(SKYCUA_ROOT), str(SKYCUA_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from examples.decide import request as make_request
from qwen38_vision_ane import Qwen38VisionANE, _ensure_bridge_lib
from skycua.native_protocol import action_support, decode_writer_result, writer_prefix_ids
from skycua.prompt_compiler import LATENT_COUNTS, NON_PRECISION, load_processor
from skycua.serving.gguf_overlay.loader import _set_param
from skycua.serving.policy import compile_prompt, gate_scores
from skycua.serving.vllm_unified.vllm_overlay.heads import decode_unified, unified_forward
from skycua.unified_agent import UnifiedConfig, UnifiedHeads

SCRATCH = Path("/Users/anemll/.gemini/antigravity-cli/brain/304a3b2d-f129-46fd-b177-18f8d73b91eb/scratch")


def _load_final_norm(backbone_dir: Path) -> np.ndarray:
    wmap = json.loads((backbone_dir / "model.safetensors.index.json").read_text())["weight_map"]
    key = "model.language_model.norm.weight"
    with safe_open(backbone_dir / wmap[key], framework="pt", device="cpu") as f:
        return (1.0 + f.get_tensor(key).float().numpy()).astype(np.float32)


def _rms_norm_f32(x: np.ndarray, w_plus: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x32 = x.astype(np.float32)
    rms = np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + eps)
    return (x32 / rms) * w_plus[None, :]


class SkyCUAANEEngine:
    def __init__(
        self,
        coreai_dir: Path,
        vision_dir: Path,
        export_dir: Path,
        backbone_dir: Path,
        policy_dir: Path,
    ):
        _ensure_bridge_lib()
        os.environ.setdefault("MODEL", str(backbone_dir))
        os.environ.setdefault("EXPORT_DIR", str(export_dir))

        from transformers import Qwen3_5Config
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model, Qwen3_5TextRotaryEmbedding
        if "coremltools" not in sys.modules:
            import types as _types
            for _m in ("coremltools", "coremltools.converters", "coremltools.converters.mil",
                       "coremltools.converters.mil.mil", "qwen38_ane_chunk"):
                _mod = _types.ModuleType(_m)
                _mod.Builder = _mod.types = _mod.Function = _mod.Program = None
                sys.modules[_m] = _mod
        import qwen38_coreai_model as CM

        t0 = time.perf_counter()
        self.cfg = UnifiedConfig(**json.loads((policy_dir / "config.json").read_text())["model"])
        self.hf_cfg = Qwen3_5Config.from_pretrained(backbone_dir, local_files_only=True)
        self.processor = load_processor(str(backbone_dir))
        self.rotary_emb = Qwen3_5TextRotaryEmbedding(self.hf_cfg.text_config)
        self.eps = float(self.hf_cfg.text_config.rms_norm_eps)
        self.norm_w_plus = _load_final_norm(backbone_dir)

        # Lightweight helper for get_rope_index without allocating weights
        self._rope_helper = Qwen3_5Model.__new__(Qwen3_5Model)
        self._rope_helper.config = self.hf_cfg

        # 1. Load ANE 64-layer 3-bit VQ SkyCUA + head_T8 via Swift bridge
        self.bridge = CM.CoreAIQwenBridge(root=coreai_dir, kv_cache_dtype="v8")
        assert self.bridge.man.get("skycua_qtap"), f"Expected skycua_qtap=True in {coreai_dir}/manifest.json"
        self.att_chunks = [(i, ch["att_j"][0]) for i, ch in enumerate(self.bridge.chunks) if ch["att_j"]]
        assert len(self.att_chunks) == 16, f"Expected 16 full-attention chunks, got {len(self.att_chunks)}"

        # 2. Load ANE Vision Encoder (after bridge so AIModelCache stays hot for vision functions)
        self.vision = Qwen38VisionANE(vision_dir)

        # 3. Load SkyCUA FP32 UnifiedHeads + learned slots on CPU
        class _HeadHolder(nn.Module):
            def __init__(holder):
                super().__init__()
                holder.latent_slots = nn.Embedding(max(LATENT_COUNTS), self.cfg.hidden_size, dtype=torch.float32)
                holder.action_slots = nn.Embedding(1, self.cfg.hidden_size, dtype=torch.float32)
                holder.heads = UnifiedHeads(
                    self.cfg,
                    self.hf_cfg.text_config.num_attention_heads,
                    self.hf_cfg.vision_config.hidden_size,
                )

        self.holder = _HeadHolder().eval()
        head_tensors = load_file(export_dir / "skycua_heads.safetensors")
        with torch.no_grad():
            for name, val in head_tensors.items():
                _set_param(self.holder, name, val.to(dtype=torch.float32))
        self.slots_np = torch.cat(
            (self.holder.latent_slots.weight[: self.cfg.num_latent_slots], self.holder.action_slots.weight), dim=0
        ).detach().numpy().astype(np.float16)
        self._prefix_cache: dict[bytes, dict] = {}

        print(f"Loaded SkyCUAANEEngine in {time.perf_counter() - t0:.1f}s", flush=True)

    def _set_common_mrope(self, d, p0: int, n: int, rows: int, cos_blk: np.ndarray, sin_blk: np.ndarray):
        b = self.bridge
        c = d["cos"][1]
        s = d["sin"][1]
        c[:n] = cos_blk
        s[:n] = sin_blk
        if n < rows:
            c[n:] = cos_blk[-1:]
            s[n:] = sin_blk[-1:]
        k = b.pending
        sel = d["conv_sel"][1]
        sel[:] = 0
        sel[np.arange(3), k + np.arange(3)] = 1
        d["commit"][1][:] = 0
        d["commit"][1][0, :k] = 1
        d["commit_last"][1][:] = 0
        if k:
            d["commit_last"][1][0, k - 1] = 1
        m = b.mask[1]
        m[:] = -1e4
        m[0, :p0] = 0

    def _save_prefix_kv(self, prefix_len: int) -> list[dict]:
        saved = []
        for ci, aj in self.att_chunks:
            d = {}
            for s in ("k", "v", "vs"):
                key = f"{s}{aj}"
                if key in self.bridge.kv[ci]:
                    arr = self.bridge.kv[ci][key][1]
                    d[key] = np.array(arr[:, :prefix_len], copy=True)
            saved.append(d)
        return saved

    def _restore_prefix_kv(self, saved: list[dict], prefix_len: int) -> None:
        for (ci, _), d in zip(self.att_chunks, saved):
            for key, arr in d.items():
                self.bridge.kv[ci][key][1][:, :prefix_len] = arr

    def _prefill_range(
        self,
        embeds_f16: np.ndarray,
        cos_f16: np.ndarray,
        sin_f16: np.ndarray,
        start: int,
        end: int,
        action_pos: int | None,
        states_raw: np.ndarray | None,
    ) -> np.ndarray | None:
        b = self.bridge
        q_action = None
        i = start
        while i < end:
            rem = end - i
            if rem > b.T and b.has_prefill():
                TP = b.tp()
                n = min(rem, TP)
                p0 = b.pos
                entry = f"p{TP}_{b.ctx // 1024}k"
                d = b.pins[TP]
                xw = d["x"][1]
                xw[:] = 0
                xw[0, :, 0, :n] = embeds_f16[i : i + n].T
                self._set_common_mrope(d, p0, n, TP, cos_f16[i : i + n], sin_f16[i : i + n])
                so = d["conv_sel_out"][1]
                so[:] = 0
                so[np.arange(3), n + np.arange(3)] = 1
                d["valid"][1][:] = 0
                d["valid"][1][0, :n, 0] = 1

                b._plan(entry)[0].run()
                b._flip()
                b._last = entry
                for ci, ch in enumerate(b.chunks):
                    b._append(ci, ch["ow"][entry], ch, p0, n)
                b.pending, b.pos, b._nP = 0, p0 + n, n
                b.hi = max(b.hi, b.pos)
                b.stats["calls"] += 1
            else:
                n = min(rem, b.T)
                p0 = b.pos
                entry = f"v8_{b.ctx // 1024}k"
                d = b.inp
                xw = d["x"][1]
                xw[:] = 0
                xw[0, :, 0, :n] = embeds_f16[i : i + n].T
                self._set_common_mrope(d, p0, n, b.T, cos_f16[i : i + n], sin_f16[i : i + n])

                b._plan(entry)[0].run()
                b._flip()
                b._last = entry
                b._n = n
                b.accept(n)

            if states_raw is not None:
                y_last = b.chunks[-1]["ow"][entry]["y"]
                states_raw[i : i + n] = y_last[0, :, 0, :n].T

            if action_pos is not None and i <= action_pos < i + n:
                local_idx = action_pos - i
                q_list = []
                for ci, aj in self.att_chunks:
                    q_new = b.chunks[ci]["ow"][entry][f"q{aj}_new"]
                    q_list.append(np.array(q_new[:, local_idx, :], dtype=np.float32, copy=True))
                q_action = np.stack(q_list, axis=0)
            i += n
        return q_action

    def _prefill_embeds(
        self,
        embeds_f16: np.ndarray,  # [seq_len, 5120]
        cos_f16: np.ndarray,     # [seq_len, 64]
        sin_f16: np.ndarray,     # [seq_len, 64]
        action_pos: int,
        prefix_key: bytes | None = None,
        prefix_len: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Run prompt embeddings through ANE chunks with optional static system-prompt prefix caching."""
        b = self.bridge
        seq_len = embeds_f16.shape[0]
        assert b.fit(seq_len), f"Prompt length {seq_len} exceeds ANE ctx {b.ctx}"

        states_raw = np.zeros((seq_len, embeds_f16.shape[1]), dtype=np.float16)
        prefix_hit = False
        if prefix_key is not None and prefix_len > 0 and prefix_len < action_pos:
            cached = self._prefix_cache.get(prefix_key)
            if cached is not None:
                b.restore(cached["snap"])
                self._restore_prefix_kv(cached["kv"], prefix_len)
                b.hi = max(b.hi, prefix_len)
                prefix_hit = True
            else:
                b.reset(shrink=False)
                self._prefill_range(embeds_f16, cos_f16, sin_f16, 0, prefix_len, None, None)
                self._prefix_cache[prefix_key] = {
                    "snap": b.snapshot(),
                    "kv": self._save_prefix_kv(prefix_len),
                }
            q_action = self._prefill_range(embeds_f16, cos_f16, sin_f16, prefix_len, seq_len, action_pos, states_raw)
        else:
            b.reset(shrink=False)
            q_action = self._prefill_range(embeds_f16, cos_f16, sin_f16, 0, seq_len, action_pos, states_raw)

        assert q_action is not None, f"action_pos={action_pos} not captured"
        states_norm = _rms_norm_f32(states_raw, self.norm_w_plus, self.eps)
        return states_norm, q_action, prefix_hit

    def _decode_writer_ane(self, action, pos_max: int, max_new_tokens: int = 32) -> tuple[object, list[int], float]:
        """Causal text writer on ANE (`v8_8k` + `head_T8`) continuing right from the populated KV + GDN state."""
        t0 = time.perf_counter()
        tok = self.processor.tokenizer
        prefix = writer_prefix_ids(tok, action.kind, self.cfg.format_version)
        b = self.bridge
        cur_rope_pos = pos_max + 1

        def run_tokens(tok_ids: list[int], need_logits: bool) -> np.ndarray | None:
            nonlocal cur_rope_pos
            n = len(tok_ids)
            p0 = b.pos
            assert n <= b.T and b.fit(p0 + n)
            d = b.inp
            xw = d["x"][1]
            xw[:] = 0
            xw[0, :, 0, :n] = b.emb[tok_ids].T
            # 1D continuation M-RoPE positions starting at cur_rope_pos
            pos_1d = np.arange(cur_rope_pos, cur_rope_pos + n)
            ang = np.concatenate([np.outer(pos_1d, b.inv)] * 2, axis=1)
            self._set_common_mrope(d, p0, n, b.T, np.cos(ang).astype(np.float16), np.sin(ang).astype(np.float16))
            entry = f"v8_{b.ctx // 1024}k"
            b._plan(entry)[2 if need_logits else 0].run()
            b._flip()
            b._last = entry
            b._n = n
            b.accept(n)
            cur_rope_pos += n
            return np.array(b.logits[n - 1], dtype=np.float32) if need_logits else None

        # Feed writer prefix in chunks of <= 8 tokens
        logits = None
        for s in range(0, len(prefix), b.T):
            blk = prefix[s : s + b.T]
            logits = run_tokens(blk, need_logits=(s + len(blk) == len(prefix)))

        tokens: list[int] = []
        for _ in range(max_new_tokens):
            nxt = int(np.argmax(logits))
            tokens.append(nxt)
            res = decode_writer_result(tok, tokens, format_version=self.cfg.format_version)
            if res.finish_reason == "closed":
                action = replace(action, **{"text" if action.kind == "type" else "name": res.text})
                break
            logits = run_tokens([nxt], need_logits=True)

        return action, tokens, (time.perf_counter() - t0) * 1000.0

    @torch.inference_mode()
    def step(self, req, image: Image.Image, *, prefix_cache: bool = True) -> dict:
        t_all = time.perf_counter()
        support = action_support(req.domain, self.cfg.action_version, req.context, req.capabilities)
        allowed = torch.tensor([op in support for op in self.holder.heads.op_names], dtype=torch.bool)

        # 1. Compile prompt + 3D M-RoPE
        cpu = compile_prompt(self.processor, self.cfg, req, image, "fast")
        pos, _ = self._rope_helper.get_rope_index(
            input_ids=cpu.input_ids,
            mm_token_type_ids=cpu.mm_token_type_ids,
            image_grid_thw=cpu.image_grid_thw,
            attention_mask=cpu.attention_mask,
        )
        # position_ids for rotary_emb: (3, 1, seq_len)
        pos_3d = pos[1:] if pos.shape[0] == 4 else pos
        dummy = torch.empty((1, cpu.input_ids.shape[1], 1), dtype=torch.float32)
        cos_t, sin_t = self.rotary_emb(dummy, pos_3d)
        cos_f16 = cos_t[0].numpy().astype(np.float16)  # (seq_len, 64)
        sin_f16 = sin_t[0].numpy().astype(np.float16)  # (seq_len, 64)

        # 2. Run ANE Vision Encoder
        grid = tuple(int(x) for x in cpu.image_grid_thw[0].tolist())
        emb_vis, pre_vis, vis_ms = self.vision.encode_pixel_values(cpu.pixel_values.numpy(), grid)

        # 3. Assemble host inputs_embeds (token_embd + ANE vision embeddings + learned SkyCUA slots)
        ids_np = cpu.input_ids[0].numpy()
        embeds = np.array(self.bridge.emb[ids_np], dtype=np.float16, copy=True)
        all_images = cpu.mm_token_type_ids[0].nonzero().flatten().numpy()
        embeds[all_images] = emb_vis.astype(np.float16)
        slot_pos = cpu.slot_positions.numpy()
        embeds[slot_pos] = self.slots_np

        # 4. Run ANE 64-layer 3-bit VQ SkyCUA prefill (with optional static system-prompt prefix cache)
        t_pf = time.perf_counter()
        action_pos = int(slot_pos[-1])
        prefix_len = int(all_images[0]) if (prefix_cache and len(all_images) > 0) else 0
        prefix_key = ids_np[:prefix_len].tobytes() if prefix_len > 0 else None
        states_f32, q_action, prefix_hit = self._prefill_embeds(
            embeds, cos_f16, sin_f16, action_pos, prefix_key=prefix_key, prefix_len=prefix_len
        )
        prefill_ms = (time.perf_counter() - t_pf) * 1000.0

        # 5. Compute ActionAttention logits from q_action (16, 24, 256) and host KV cache k_img (16, 4, N_img, 256)
        t_hd = time.perf_counter()
        img_pos = cpu.image_positions.numpy()
        k_list = []
        for ci, aj in self.att_chunks:
            k_buf = self.bridge.kv[ci][f"k{aj}"][1]  # (4, L, 256) fp16
            k_list.append(np.array(k_buf[:, img_pos, :], dtype=np.float32, copy=True))
        k_img = np.stack(k_list, axis=0)  # (16, 4, N_img, 256)
        q_grp = q_action.reshape(16, 4, 6, 256)
        # (16, 4, 6, 256) @ (16, 4, 256, N_img) -> (16, 4, 6, N_img) -> (384, N_img)
        scores = np.matmul(q_grp, np.swapaxes(k_img, -1, -2)).reshape(384, len(img_pos)) * (256.0 ** -0.5)

        out = unified_forward(
            self.holder.heads,
            torch.from_numpy(states_f32[action_pos]),
            torch.from_numpy(states_f32[img_pos]),
            cpu.grid_hw,
            torch.from_numpy(scores),
            torch.from_numpy(pre_vis),
            allowed,
        )
        action = decode_unified(self.holder.heads, out, cpu.grid_hw, req.domain)
        spatial_logits = [] if action.kind in NON_PRECISION else [out[k] for k in ("coordinate", "drag_end")[: len(action.points)]]
        ent, unc = gate_scores(out["op_logits"], spatial_logits)
        # Normalized spatial probability heatmap [grid_h, grid_w] in [0, 1] for visual demos
        coord_probs = torch.softmax(out["coordinate"].float(), dim=0)
        pmax = float(coord_probs.max().item()) or 1.0
        heatmap = (coord_probs / pmax).reshape(cpu.grid_hw[0], cpu.grid_hw[1]).numpy().round(3).tolist()
        heads_ms = (time.perf_counter() - t_hd) * 1000.0

        # 6. Optional ANE causal text writer
        writer_ms = 0.0
        typed_text = None
        decode_tokens = 0
        if action.kind in ("type", "open_app"):
            action, toks, writer_ms = self._decode_writer_ane(action, int(pos.max()), max_new_tokens=32)
            typed_text = action.text if action.kind == "type" else action.name
            decode_tokens = len(toks)

        total_ms = (time.perf_counter() - t_all) * 1000.0
        return {
            "action": action,
            "typed_text": typed_text,
            "decode_tokens": decode_tokens,
            "entropy": float(ent),
            "uncertainty": float(unc),
            "grid_hw": list(cpu.grid_hw),
            "heatmap": heatmap,
            "seq_len": int(cpu.input_ids.shape[1]),
            "prefix_len": prefix_len,
            "prefix_hit": prefix_hit,
            "vis_ms": vis_ms,
            "prefill_ms": prefill_ms,
            "heads_ms": heads_ms,
            "writer_ms": writer_ms,
            "total_ms": total_ms,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coreai-dir", type=Path, default=Path("/Volumes/SSD4TB/skycua-forge/coreai/release_vq3pA_skycua_kvv8"))
    ap.add_argument("--vision-dir", type=Path, default=Path("/Volumes/SSD4TB/skycua-forge/vision/qwen38_vision_int8"))
    ap.add_argument("--export-dir", type=Path, default=Path("/Volumes/SSD4TB/skycua-forge/export/release_vq3pA_skycua"))
    ap.add_argument("--backbone", type=Path, default=Path("/Volumes/SSD4TB/SkyCUA-27B/backbone"))
    ap.add_argument("--policy", type=Path, default=Path("/Volumes/SSD4TB/SkyCUA-27B/policy"))
    args = ap.parse_args()

    eng = SkyCUAANEEngine(args.coreai_dir, args.vision_dir, args.export_dir, args.backbone, args.policy)
    tests = [
        ("desktop_format", "desktop", "writer_clean.png", "Open the Format menu", (118, 38)),
        ("browser_search", "browser", "web_gmail.png", "Click the search box", (459, 29)),
        ("browser_type", "browser", "web_gmail.png", "The Search mail input box is already focused. Type 'invoice' and press Enter.", None),
        ("mobile_random", "mobile", "mob_wikipedia.png", "Tap Random Article", (256, 163)),
    ]

    print("\n================ LIVE M6 ANE: 3-bit VQ SkyCUA + ANE Vision ================", flush=True)
    results = {}
    for name, domain, png_name, goal, gt_px in tests:
        png_path = SCRATCH / png_name
        im = Image.open(png_path).convert("RGB")
        req = replace(make_request(goal, png_path.read_bytes(), domain), mode="skycua_fast")
        res = eng.step(req, im)
        action = res["action"]
        px = None
        err = None
        if action.points:
            pt = action.points[0]
            px = (round(pt[0] * im.width), round(pt[1] * im.height))
            if gt_px is not None:
                err = float(np.hypot(px[0] - gt_px[0], px[1] - gt_px[1]))
        print(
            f"  [ANE] {name:15s}: kind={action.kind:8s} px={str(px):12s} "
            f"gt={str(gt_px):12s} dist={f'{err:.1f}px' if err is not None else '-':8s} "
            f"text={res['typed_text']!r} ent={res['entropy']:.3f} unc={res['uncertainty']:.3f} | "
            f"vis={res['vis_ms']:.0f}ms pf={res['prefill_ms']:.0f}ms wr={res['writer_ms']:.0f}ms tot={res['total_ms']:.0f}ms",
            flush=True,
        )
        results[name] = {
            "kind": action.kind,
            "pixel": px,
            "gt_pixel": gt_px,
            "dist_px": round(err, 1) if err is not None else None,
            "text": res["typed_text"],
            "decode_tokens": res["decode_tokens"],
            "entropy": round(res["entropy"], 4),
            "uncertainty": round(res["uncertainty"], 4),
            "vis_ms": round(res["vis_ms"], 1),
            "prefill_ms": round(res["prefill_ms"], 1),
            "heads_ms": round(res["heads_ms"], 1),
            "writer_ms": round(res["writer_ms"], 1),
            "total_ms": round(res["total_ms"], 1),
        }

    out_path = args.coreai_dir / "ane_eval_summary.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved live ANE evaluation summary -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
