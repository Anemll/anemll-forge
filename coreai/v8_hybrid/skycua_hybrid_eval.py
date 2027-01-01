#!/usr/bin/env python3
"""Shared-Weights ANE + GPU (V8 Hybrid) SkyCUA-27B evaluator & engine.

Zero-copy shared weights on Apple M6 (32 GB):
  - ONE copy of the 3-bit VQ + SkyCUA LoRA weights loaded via `release_vq3pA_skycua_v8`
    (`chunk_L00-03.aimodel` .. `chunk_L60-63.aimodel`, each sharing `v8_8k`, `ffn_L*`, `ffn2_L*`).
  - Metal GPU (`libgpu_v8_skycua.dylib`) maps all 64 mixer LUT weights ZERO-COPY directly from
    `/Library/Caches/com.apple.aned/26C5047e/.../model.hwx` (`__KERN_*`).
  - Pipelined Hybrid Prefill: ANE runs `ffn2_L*` (64 layers, 128-row paired FFN) simultaneously
    while Metal GPU runs all 64 Mixers (48 GDN + 16 Full-Attn) with 3D M-RoPE (`v8_set_rope`)
    and `ActionAttention` query tap (`v8_set_qtap` / `v8_get_qtap`).
  - Static System-Prompt Prefix Caching (`512` aligned tokens = 4 x 128 pairs cached on GPU!).
  - ANE Vision (`Qwen38VisionANE`, 464 MB INT8) + Host FP32 `UnifiedHeads` + ANE Causal Text
    Writer (`v8_8k` + `head_T8`, sharing the same weights via GPU -> ANE state/KV handover).
"""
from __future__ import annotations

import argparse
import ctypes as C_
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import threading
import time

os.environ.setdefault("MPSGRAPH_ANE_BONDED_COMPILE_MODE", "2")

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch
from torch import nn

V8_DIR = Path(__file__).resolve().parent
COREAI_DIR = V8_DIR.parent
FORGE_ROOT = COREAI_DIR.parent
SCRIPTS_DIR = FORGE_ROOT / "scripts"
BRIDGE_DIR = COREAI_DIR / "swift_bridge"
SKYCUA_ROOT = Path("/Users/anemll/SourceRelease/GITHUB/ML_playground/SkyCUA")

for p in (str(V8_DIR), str(COREAI_DIR), str(SCRIPTS_DIR), str(BRIDGE_DIR), str(SKYCUA_ROOT), str(SKYCUA_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from examples.decide import request as make_request
from qwen38_vision_ane import Qwen38VisionANE, _ensure_bridge_lib
from skycua_ane_eval import SCRATCH, _load_final_norm, _rms_norm_f32
from skycua.native_protocol import action_support, decode_writer_result, writer_prefix_ids
from skycua.prompt_compiler import LATENT_COUNTS, NON_PRECISION, load_processor
from skycua.serving.gguf_overlay.loader import _set_param
from skycua.serving.policy import compile_prompt, gate_scores
from skycua.serving.vllm_unified.vllm_overlay.heads import decode_unified, unified_forward
from skycua.unified_agent import UnifiedConfig, UnifiedHeads

NL, TP = 64, 64


class SkyCUAHybridEngine:
    """Shared-weights ANE FFN + Metal GPU Mixers engine for SkyCUA-27B."""

    def __init__(
        self,
        v8_dir: Path,
        gpu_dir: Path,
        vision_dir: Path,
        export_dir: Path,
        backbone_dir: Path,
        policy_dir: Path,
        *,
        streams: int = 4,
        gpu_inflight: int = 2,
        lmax: int = 8192,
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
        import coreai_bridge as B
        import qwen38_kv_cache as KC

        t0 = time.perf_counter()
        self.B = B
        self.KC = KC
        self.cfg = UnifiedConfig(**json.loads((policy_dir / "config.json").read_text())["model"])
        self.hf_cfg = Qwen3_5Config.from_pretrained(backbone_dir, local_files_only=True)
        self.processor = load_processor(str(backbone_dir))
        self.rotary_emb = Qwen3_5TextRotaryEmbedding(self.hf_cfg.text_config)
        self.eps = float(self.hf_cfg.text_config.rms_norm_eps)
        self.norm_w_plus = _load_final_norm(backbone_dir)
        self._rope_helper = Qwen3_5Model.__new__(Qwen3_5Model)
        self._rope_helper.config = self.hf_cfg

        # 1. Load shared-weight ANE packages (ONE weight copy for v8_8k + ffn_L* + ffn2_L* + GPU HWX mmap!)
        self.bridge = CM.CoreAIQwenBridge(root=v8_dir, kv_cache_dtype="v8")
        self.att_chunks = [(i, ch["att_j"][0]) for i, ch in enumerate(self.bridge.chunks) if ch["att_j"]]
        self.att_layers = [ch["layers"][0] + ch["att_j"][0] for ch in self.bridge.chunks if ch["att_j"]]
        self.gdn_layers = [i for i in range(NL) if i not in set(self.att_layers)]

        fns, fns2 = {}, {}
        for ch in self.bridge.chunks:
            for name, f in ch["fns"].items():
                if name.startswith("ffn2_L") and name[6:].isdigit():
                    fns2[int(name[6:])] = f
                elif name.startswith("ffn_L") and name[5:].isdigit():
                    fns[int(name[5:])] = f
        assert sorted(fns2) == list(range(NL)), f"Missing ffn2_L entries: {len(fns2)}"
        self.fns, self.fns2 = fns, fns2

        assert streams % 2 == 0 and streams >= 2
        self.NS = streams
        self.inflight = gpu_inflight
        f0 = fns[0]
        self.xa = [f0.buffer("input", "x") for _ in range(streams)]   # GPU out -> ANE in
        self.xb = [f0.buffer("output", "y") for _ in range(streams)]  # ANE out -> GPU in
        self.UNITS = [(2 * p, 2 * p + 1) for p in range(streams // 2)]
        self.uplans = [
            [
                B.Plan([fns2[i].bind({"xa": self.xa[u[0]], "xb": self.xa[u[1]]}, {"ya": self.xb[u[0]], "yb": self.xb[u[1]]})])
                for i in range(NL)
            ]
            for u in self.UNITS
        ]

        # 2. Load Metal GPU mixer engine (zero-copy mmap of model.hwx from the SAME packages!)
        os.environ["V8_MANIFEST"] = str(gpu_dir / "manifest.json")
        os.environ["V8_KERNELS"] = str(V8_DIR / "kernels.metal")
        os.environ["NT"] = str(2 * TP)  # 128-row pair mode
        os.environ["LMAX"] = str(lmax)
        os.environ["KV8"] = "0"         # FP16 K/V on GPU for 8K (highest precision + zero K-quant error)
        os.environ["K8V16"] = "0"
        os.environ.setdefault("FUSE", "all")
        os.environ.setdefault("I8", "1")
        os.environ.setdefault("I8T", "1")
        os.environ.setdefault("I8TV", "_k256")
        os.environ.setdefault("LUTC", "1")
        os.environ.setdefault("I8A", "1")

        g = C_.CDLL(str(V8_DIR / "libgpu_v8_skycua.dylib"))
        g.v8_init.restype = C_.c_int32
        g.v8_wrap.restype, g.v8_wrap.argtypes = C_.c_int32, [C_.c_void_p, C_.c_size_t]
        g.v8_wait2.restype, g.v8_wait2.argtypes = C_.c_double, [C_.c_int32, C_.POINTER(C_.c_double)]
        g.v8_submit_pair.restype, g.v8_submit_pair.argtypes = C_.c_int32, [C_.c_int32] * 6
        g.v8_submit_pair_nv.restype, g.v8_submit_pair_nv.argtypes = C_.c_int32, [C_.c_int32] * 7
        g.v8_kv.restype, g.v8_kv.argtypes = C_.c_int32, [C_.c_int32, C_.c_int32, C_.c_int32, C_.c_void_p, C_.c_void_p]
        g.v8_set_kv.restype, g.v8_set_kv.argtypes = C_.c_int32, [C_.c_int32, C_.c_int32, C_.c_int32, C_.c_void_p, C_.c_void_p]
        g.v8_state.restype, g.v8_state.argtypes = C_.c_int32, [C_.c_int32, C_.c_void_p, C_.c_void_p]
        g.v8_set_state.restype, g.v8_set_state.argtypes = C_.c_int32, [C_.c_int32, C_.c_void_p, C_.c_void_p]
        g.v8_reset.restype = None
        g.v8_set_rope.restype, g.v8_set_rope.argtypes = C_.c_int32, [C_.c_int32, C_.c_int32, C_.c_void_p]
        g.v8_set_qtap.restype, g.v8_set_qtap.argtypes = C_.c_int32, [C_.c_int32]
        g.v8_get_qtap.restype, g.v8_get_qtap.argtypes = C_.c_int32, [C_.c_int32, C_.c_void_p]
        n_gpu = g.v8_init()
        assert n_gpu == NL, f"GPU engine init returned {n_gpu} != {NL}"
        self.g = g
        self.wa = [g.v8_wrap(x.address, x.nbytes) for x in self.xa]
        self.wb = [g.v8_wrap(x.address, x.nbytes) for x in self.xb]
        assert min(self.wa + self.wb) >= 0, "Failed to zero-copy wrap ANE IOSurfaces for Metal GPU"

        # 3. Load ANE Vision Encoder
        self.vision = Qwen38VisionANE(vision_dir)

        # 4. Load SkyCUA FP32 UnifiedHeads + learned slots on CPU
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
        self._cbuf = np.empty((3, 10240), dtype=np.float16)
        self._rbuf = np.empty((48, 128, 128), dtype=np.float16)
        print(f"Loaded SkyCUAHybridEngine (shared weights ANE+GPU, {streams} streams) in {time.perf_counter() - t0:.1f}s", flush=True)

    def _run_span(
        self,
        embeds_f16: np.ndarray,  # [n, 5120]
        cos_f32: np.ndarray,     # [n, 64]
        sin_f32: np.ndarray,     # [n, 64]
        p0: int,
        action_pos: int | None,
        collect_states: bool,
    ) -> np.ndarray | None:
        """Run pipelined ANE (ffn2) + Metal GPU (mixers) over positions [p0, p0 + n). p0 must be a multiple of 128."""
        g = self.g
        n = embeds_f16.shape[0]
        assert p0 % (2 * TP) == 0
        n_pad = -(-n // (2 * TP)) * (2 * TP)
        nv_last = n - (n_pad - 2 * TP)

        if n_pad > n:
            pad_e = np.repeat(embeds_f16[-1:], n_pad - n, axis=0)
            embeds_pad = np.concatenate([embeds_f16, pad_e], axis=0)
            pad_c = np.repeat(cos_f32[-1:], n_pad - n, axis=0)
            pad_s = np.repeat(sin_f32[-1:], n_pad - n, axis=0)
            cos_pad = np.concatenate([cos_f32, pad_c], axis=0)
            sin_pad = np.concatenate([sin_f32, pad_s], axis=0)
        else:
            embeds_pad, cos_pad, sin_pad = embeds_f16, cos_f32, sin_f32

        # Upload exact 3D M-RoPE [n_pad, 64, 2] float32 into GPU csAll[p0 : p0 + n_pad]
        cs = np.empty((n_pad, 64, 2), dtype=np.float32)
        cs[:, :, 0] = cos_pad
        cs[:, :, 1] = sin_pad
        assert g.v8_set_rope(p0, n_pad, cs.ctypes.data) == 0
        assert g.v8_set_qtap(action_pos if action_pos is not None else -1) == 0

        nb = n_pad // TP
        NS = min(self.NS, nb)
        UNITS = self.UNITS[: NS // 2]
        states_raw = np.empty((n, embeds_f16.shape[1]), dtype=np.float16) if collect_states else None

        cv = threading.Condition()
        gcount = [0] * NL
        cur, nxt = list(range(NS)), [None] * NS
        aq = [[] for _ in UNITS]
        err, left = [], [nb]
        gq, ninfl = [], [0]

        def start(s, k):
            cur[s] = k
            self.xb[s].np[0, :, 0, :] = embeds_pad[k * TP : (k + 1) * TP].T
            nxt[s] = 0

        for s in range(NS):
            start(s, s)

        def stop(e):
            err.append(e)
            with cv:
                left[0] = 0
                cv.notify_all()

        def submitter():
            try:
                while True:
                    with cv:
                        while True:
                            if left[0] == 0:
                                gq.append(None)
                                cv.notify_all()
                                return
                            ready = [
                                u for u in UNITS
                                if all(cur[s] is not None and nxt[s] is not None for s in u)
                                and len({nxt[s] for s in u}) == 1
                                and gcount[nxt[u[0]]] == cur[u[0]]
                            ]
                            if ready and ninfl[0] < self.inflight:
                                u = min(ready, key=lambda u_: (cur[u_[0]], nxt[u_[0]]))
                                L, k = nxt[u[0]], cur[u[0]]
                                for s in u:
                                    nxt[s] = None
                                gcount[L] = k + len(u)
                                ninfl[0] += 1
                                break
                            cv.wait()
                    pos = p0 + k * TP
                    if k == nb - 2 and nv_last < 2 * TP:
                        t = g.v8_submit_pair_nv(L, self.wb[u[0]], self.wb[u[1]], self.wa[u[0]], self.wa[u[1]], pos, nv_last)
                    else:
                        t = g.v8_submit_pair(L, self.wb[u[0]], self.wb[u[1]], self.wa[u[0]], self.wa[u[1]], pos)
                    if t < 0:
                        raise RuntimeError(f"v8_submit layer {L} failed ({t})")
                    with cv:
                        gq.append((t, u, L, k))
                        cv.notify_all()
            except Exception as e:
                stop(e)

        def waiter():
            ts = (C_.c_double * 2)()
            try:
                while True:
                    with cv:
                        while not gq:
                            cv.wait()
                        j = gq.pop(0)
                    if j is None:
                        return
                    t, u, L, _ = j
                    if g.v8_wait2(t, ts) < 0:
                        raise RuntimeError(f"v8_wait layer {L} failed")
                    with cv:
                        ninfl[0] -= 1
                        aq[UNITS.index(u)].append(L)
                        cv.notify_all()
            except Exception as e:
                stop(e)

        def ane_worker(ui):
            u = UNITS[ui]
            try:
                while True:
                    with cv:
                        while not aq[ui] and left[0] > 0:
                            cv.wait()
                        if left[0] == 0 and not aq[ui]:
                            return
                        L = aq[ui].pop(0)
                    self.uplans[ui][L].run()
                    if L == NL - 1 and states_raw is not None:
                        for s in u:
                            b_start = cur[s] * TP
                            if b_start < n:
                                take = min(TP, n - b_start)
                                states_raw[b_start : b_start + take] = self.xb[s].np[0, :, 0, :take].T
                    if L + 1 < NL:
                        with cv:
                            for s in u:
                                nxt[s] = L + 1
                            cv.notify_all()
                        continue
                    with cv:
                        for s in u:
                            left[0] -= 1
                            if cur[s] + NS < nb:
                                start(s, cur[s] + NS)
                            else:
                                cur[s] = None
                        cv.notify_all()
            except Exception as e:
                stop(e)

        threads = [
            threading.Thread(target=submitter, daemon=True),
            threading.Thread(target=waiter, daemon=True),
        ] + [threading.Thread(target=ane_worker, args=(ui,), daemon=True) for ui in range(len(UNITS))]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        if err:
            raise err[0]
        return states_raw

    def _save_gpu_prefix(self, prefix_len: int) -> dict:
        g = self.g
        gdn_states = {}
        for L in self.gdn_layers:
            cb = np.empty((3, 10240), dtype=np.float16)
            rb = np.empty((48, 128, 128), dtype=np.float16)
            assert g.v8_state(L, cb.ctypes.data, rb.ctypes.data) == 0
            gdn_states[L] = (cb, rb)
        kv_states = {}
        for L in self.att_layers:
            kb = np.empty((4, prefix_len, 256), dtype=np.float16)
            vb = np.empty((4, prefix_len, 256), dtype=np.float16)
            assert g.v8_kv(L, 0, prefix_len, kb.ctypes.data, vb.ctypes.data) == 0
            kv_states[L] = (kb, vb)
        return {"gdn": gdn_states, "kv": kv_states, "len": prefix_len}

    def _restore_gpu_prefix(self, snap: dict) -> None:
        g = self.g
        n = snap["len"]
        for L, (cb, rb) in snap["gdn"].items():
            assert g.v8_set_state(L, cb.ctypes.data, rb.ctypes.data) == 0
        for L, (kb, vb) in snap["kv"].items():
            assert g.v8_set_kv(L, 0, n, kb.ctypes.data, vb.ctypes.data) == 0

    def _handover_to_ane_bridge(self, seq_len: int) -> None:
        """Hand over GPU KV + GPU DeltaNet state to bridge (`v8_8k` + `head_T8`) for causal text writer."""
        b = self.bridge
        g = self.g
        b.reset(shrink=False)
        assert b.fit(seq_len + 64)
        for ci, ch in enumerate(b.chunks):
            for j in ch["gdn_j"]:
                L = ch["layers"][0] + j
                assert g.v8_state(L, self._cbuf.ctypes.data, self._rbuf.ctypes.data) == 0
                cur = ch["stw"][b.par]
                cur[f"conv{j}"][:] = 0
                cur[f"conv{j}"][:3] = self._cbuf
                cur[f"rec{j}"][:] = self._rbuf
                cur[f"pend{j}"][:] = 0
            for j in ch["att_j"]:
                L = ch["layers"][0] + j
                kb = np.empty((4, seq_len, 256), dtype=np.float16)
                vb = np.empty((4, seq_len, 256), dtype=np.float16)
                assert g.v8_kv(L, 0, seq_len, kb.ctypes.data, vb.ctypes.data) == 0
                self.KC.append_rows(b.kv[ci], {f"k{j}_new": kb, f"v{j}_new": vb}, [j], 0, seq_len, b.kv_cache_dtype, b.keys_t)
        b.pos, b.pending, b.hi = seq_len, 0, seq_len

    def _decode_writer_ane(self, action, seq_len: int, pos_max: int, max_new_tokens: int = 32) -> tuple[object, list[int], float]:
        t0 = time.perf_counter()
        self._handover_to_ane_bridge(seq_len)
        tok = self.processor.tokenizer
        prefix = writer_prefix_ids(tok, action.kind, self.cfg.format_version)
        b = self.bridge
        cur_rope_pos = pos_max + 1

        def run_tokens(tok_ids: list[int], need_logits: bool) -> np.ndarray | None:
            nonlocal cur_rope_pos
            n = len(tok_ids)
            p0 = b.pos
            d = b.inp
            xw = d["x"][1]
            xw[:] = 0
            xw[0, :, 0, :n] = b.emb[tok_ids].T
            pos_1d = np.arange(cur_rope_pos, cur_rope_pos + n)
            ang = np.concatenate([np.outer(pos_1d, b.inv)] * 2, axis=1)
            c, s = d["cos"][1], d["sin"][1]
            c[:n] = np.cos(ang).astype(np.float16)
            s[:n] = np.sin(ang).astype(np.float16)
            if n < b.T:
                c[n:], s[n:] = c[n - 1 : n], s[n - 1 : n]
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
            entry = f"v8_{b.ctx // 1024}k"
            b._plan(entry)[2 if need_logits else 0].run()
            b._flip()
            b._last = entry
            b._n = n
            b.accept(n)
            cur_rope_pos += n
            return np.array(b.logits[n - 1], dtype=np.float32) if need_logits else None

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
        pos_3d = pos[1:] if pos.shape[0] == 4 else pos
        dummy = torch.empty((1, cpu.input_ids.shape[1], 1), dtype=torch.float32)
        cos_t, sin_t = self.rotary_emb(dummy, pos_3d)
        cos_f32 = cos_t[0].numpy().astype(np.float32)
        sin_f32 = sin_t[0].numpy().astype(np.float32)

        # 2. ANE Vision Encoder
        grid = tuple(int(x) for x in cpu.image_grid_thw[0].tolist())
        emb_vis, pre_vis, vis_ms = self.vision.encode_pixel_values(cpu.pixel_values.numpy(), grid)

        # 3. Assemble host inputs_embeds
        ids_np = cpu.input_ids[0].numpy()
        seq_len = len(ids_np)
        embeds = np.array(self.bridge.emb[ids_np], dtype=np.float16, copy=True)
        all_images = cpu.mm_token_type_ids[0].nonzero().flatten().numpy()
        embeds[all_images] = emb_vis.astype(np.float16)
        slot_pos = cpu.slot_positions.numpy()
        embeds[slot_pos] = self.slots_np

        # 4. Pipelined Shared-Weights ANE + GPU Prefill (with 128-aligned static prefix cache!)
        t_pf = time.perf_counter()
        action_pos = int(slot_pos[-1])
        # Align static prefix length down to a multiple of 128 (e.g. 519..529 -> 512 = 4 pairs!)
        raw_pfx = int(all_images[0]) if (prefix_cache and len(all_images) > 0) else 0
        pfx_aligned = (raw_pfx // (2 * TP)) * (2 * TP)
        prefix_hit = False

        if pfx_aligned > 0 and pfx_aligned < action_pos:
            pkey = ids_np[:pfx_aligned].tobytes()
            cached = self._prefix_cache.get(pkey)
            if cached is not None:
                self._restore_gpu_prefix(cached)
                prefix_hit = True
            else:
                self.g.v8_reset()
                self._run_span(embeds[:pfx_aligned], cos_f32[:pfx_aligned], sin_f32[:pfx_aligned], 0, None, False)
                self._prefix_cache[pkey] = self._save_gpu_prefix(pfx_aligned)
            tail_raw = self._run_span(
                embeds[pfx_aligned:], cos_f32[pfx_aligned:], sin_f32[pfx_aligned:], pfx_aligned, action_pos, True
            )
            states_tail = _rms_norm_f32(tail_raw, self.norm_w_plus, self.eps)
            h_action = states_tail[action_pos - pfx_aligned]
            img_pos = cpu.image_positions.numpy()
            img_states = states_tail[img_pos - pfx_aligned]
        else:
            self.g.v8_reset()
            all_raw = self._run_span(embeds, cos_f32, sin_f32, 0, action_pos, True)
            states_all = _rms_norm_f32(all_raw, self.norm_w_plus, self.eps)
            h_action = states_all[action_pos]
            img_pos = cpu.image_positions.numpy()
            img_states = states_all[img_pos]
        prefill_ms = (time.perf_counter() - t_pf) * 1000.0

        # 5. ActionAttention logits from GPU q_tap (16, 24, 256) + GPU KV cache k_img (16, 4, N_img, 256)
        t_hd = time.perf_counter()
        q_list, k_list = [], []
        img_start, img_end = int(img_pos[0]), int(img_pos[-1]) + 1
        span_len = img_end - img_start
        rel_img = img_pos - img_start
        kb_tmp = np.empty((4, span_len, 256), dtype=np.float16)
        vb_tmp = np.empty((4, span_len, 256), dtype=np.float16)
        q_tmp = np.empty((24, 256), dtype=np.float16)
        for L in self.att_layers:
            assert self.g.v8_get_qtap(L, q_tmp.ctypes.data) == 0
            q_list.append(q_tmp.astype(np.float32, copy=True))
            assert self.g.v8_kv(L, img_start, span_len, kb_tmp.ctypes.data, vb_tmp.ctypes.data) == 0
            k_list.append(kb_tmp[:, rel_img, :].astype(np.float32, copy=True))
        q_grp = np.stack(q_list, axis=0).reshape(16, 4, 6, 256)
        k_img = np.stack(k_list, axis=0)
        scores = np.matmul(q_grp, np.swapaxes(k_img, -1, -2)).reshape(384, len(img_pos)) * (256.0 ** -0.5)

        out = unified_forward(
            self.holder.heads,
            torch.from_numpy(h_action),
            torch.from_numpy(img_states),
            cpu.grid_hw,
            torch.from_numpy(scores),
            torch.from_numpy(pre_vis),
            allowed,
        )
        action = decode_unified(self.holder.heads, out, cpu.grid_hw, req.domain)
        spatial_logits = [] if action.kind in NON_PRECISION else [out[k] for k in ("coordinate", "drag_end")[: len(action.points)]]
        ent, unc = gate_scores(out["op_logits"], spatial_logits)
        coord_probs = torch.softmax(out["coordinate"].float(), dim=0)
        pmax = float(coord_probs.max().item()) or 1.0
        heatmap = (coord_probs / pmax).reshape(cpu.grid_hw[0], cpu.grid_hw[1]).numpy().round(3).tolist()
        heads_ms = (time.perf_counter() - t_hd) * 1000.0

        # 6. Optional ANE causal text writer (shares the exact same weights via GPU -> ANE handover!)
        writer_ms = 0.0
        typed_text = None
        decode_tokens = 0
        if action.kind in ("type", "open_app"):
            action, toks, writer_ms = self._decode_writer_ane(action, seq_len, int(pos.max()), max_new_tokens=32)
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
            "seq_len": seq_len,
            "prefix_len": pfx_aligned,
            "prefix_hit": prefix_hit,
            "vis_ms": vis_ms,
            "prefill_ms": prefill_ms,
            "heads_ms": heads_ms,
            "writer_ms": writer_ms,
            "total_ms": total_ms,
        }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v8-dir", type=Path, default=Path("/Volumes/SSD4TB/skycua-forge/coreai/release_vq3pA_skycua_v8"))
    ap.add_argument("--gpu-dir", type=Path, default=Path("/Volumes/SSD4TB/skycua-forge/coreai/release_vq3pA_skycua_v8_gpu"))
    ap.add_argument("--vision-dir", type=Path, default=Path("/Volumes/SSD4TB/skycua-forge/vision/qwen38_vision_int8"))
    ap.add_argument("--export-dir", type=Path, default=Path("/Volumes/SSD4TB/skycua-forge/export/release_vq3pA_skycua"))
    ap.add_argument("--backbone", type=Path, default=Path("/Volumes/SSD4TB/SkyCUA-27B/backbone"))
    ap.add_argument("--policy", type=Path, default=Path("/Volumes/SSD4TB/SkyCUA-27B/policy"))
    ap.add_argument("--streams", type=int, default=4)
    args = ap.parse_args()

    eng = SkyCUAHybridEngine(
        args.v8_dir, args.gpu_dir, args.vision_dir, args.export_dir, args.backbone, args.policy, streams=args.streams
    )
    tests = [
        ("desktop_format", "desktop", "writer_clean.png", "Open the Format menu", (118, 38)),
        ("browser_search", "browser", "web_gmail.png", "Click the search box", (459, 29)),
        ("browser_type", "browser", "web_gmail.png", "The Search mail input box is already focused. Type 'invoice' and press Enter.", None),
        ("mobile_random", "mobile", "mob_wikipedia.png", "Tap Random Article", (256, 163)),
    ]

    for pass_name, use_cache in [("COLD (no prefix cache)", False), ("WARM (512-tok prefix cache)", True)]:
        print(f"\n================ SHARED-WEIGHTS ANE+GPU HYBRID: {pass_name} ================", flush=True)
        for name, domain, png_name, goal, gt_px in tests:
            png_path = SCRATCH / png_name
            im = Image.open(png_path).convert("RGB")
            req = replace(make_request(goal, png_path.read_bytes(), domain), mode="skycua_fast")
            if use_cache:
                eng.step(req, im, prefix_cache=True)  # ensure prefix warm
            res = eng.step(req, im, prefix_cache=use_cache)
            act = res["action"]
            px = (round(act.points[0][0] * im.width), round(act.points[0][1] * im.height)) if act.points else None
            err = float(np.hypot(px[0] - gt_px[0], px[1] - gt_px[1])) if (px and gt_px) else None
            print(
                f"  [HYB] {name:15s}: kind={act.kind:6s} px={str(px):12s} dist={f'{err:.1f}px' if err is not None else '-':7s} "
                f"text={res['typed_text']!r} hit={res['prefix_hit']} | "
                f"vis={res['vis_ms']:.0f}ms pf={res['prefill_ms']:.0f}ms wr={res['writer_ms']:.0f}ms tot={res['total_ms']:.0f}ms",
                flush=True,
            )


if __name__ == "__main__":
    main()
