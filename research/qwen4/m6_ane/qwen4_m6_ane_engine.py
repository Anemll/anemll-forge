#!/usr/bin/env python3
"""M6 CoreAI ANE + Metal 4 Hybrid Engine for Qwen4-35B-A3B (96K context, Dec 7 MTP3).

Follows the anemll-forge CoreAI workflow:
  - ANE (M6 h18g, libcoreai_bridge.dylib, zero-copy IOSurface):
      30L GDN (t1/t4/p64) + 10L QSA proj (qsa_in/qsa_out t1/t4/p64) + 40L ShExp (t1/t4/p64)
      + Dec 7 MTP blk.40 (qsa_in/qsa_out/sh t1/t4/p64) + 16-split INT8 LM Head (t1/t4)
  - Metal 4 GPU (libqwen4_m6_hybrid.dylib, mlp-in-ram):
      41x256 IQ2_S Routed MoE (overlapped concurrently with ANE ShExp!) + mHC + Router
      + 96K QSA Block-4 Sparse FlashAttention + KV cache
  - CPU/SSD lazy mmap:
      20.5B IQ4_NL Engram PLE table (F_NOCACHE lookup at blk.1)
"""
from __future__ import annotations

import argparse
import atexit
import ctypes
import os
import queue
import sys
import threading
import time
from pathlib import Path

# MANDATORY Global Rule for M6 (h18g) / A20 Pro (h19p) dual-ANE:
# Enforce Mode 2 BEFORE importing CoreAI / libcoreai_bridge (avoids ~2x wired ANE RAM from mode 0).
os.environ.setdefault("MPSGRAPH_ANE_BONDED_COMPILE_MODE", "2")

import numpy as np

BRIDGE_DIR = Path(__file__).resolve().parents[3] / "coreai" / "swift_bridge"
sys.path.insert(0, str(BRIDGE_DIR))
import coreai_bridge as B  # noqa: E402

ANE_DIR = Path(os.environ.get("QWEN4_ANE_DIR", "/Volumes/SSD4TB/Qwen4-35B-A3B/ane_m6_int8"))
HYBRID_ANE_DIR = Path(os.environ.get("QWEN4_HYBRID_ANE_DIR", "/Volumes/SSD4TB/Qwen4-35B-A3B/ane_m6_m2_p64_int8"))
GGUF_PATH = os.environ.get("QWEN4_GGUF", "/Volumes/SSD4TB/Qwen4-35B-A3B/ista_iq2s/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf")
PLE_PATH = os.environ.get("QWEN4_PLE", "/Volumes/SSD4TB/Qwen4-35B-A3B/engram/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file")
MTP_GGUF_PATH = os.environ.get("Q4H_MTP_GGUF", os.environ.get("QWEN4_MTP_GGUF", "/Volumes/SSD4TB/Qwen4-35B-A3B/mtp/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf"))
HYBRID_LIB = Path(__file__).resolve().parent / "libqwen4_m6_hybrid.dylib"

QSA_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 40]
QSA_SLOT = {il: idx for idx, il in enumerate(QSA_LAYERS)}


def _load_hybrid_lib():
    L = ctypes.CDLL(str(HYBRID_LIB))
    P, S, I, B_ = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_bool
    I32P = ctypes.POINTER(ctypes.c_int32)
    F32P = ctypes.POINTER(ctypes.c_float)

    sigs = {
        "q4h_init": ([S, S, S, S, I], P),
        "q4h_free": ([P], None),
        "q4h_reset": ([P], None),
        "q4h_reset_stats": ([P], None),
        "q4h_tokenize": ([P, S, I32P, I], I),
        "q4h_detokenize_token": ([P, ctypes.c_int32, ctypes.c_char_p, I], I),
        "q4h_is_eog": ([P, ctypes.c_int32], B_),
        "q4h_vocab_size": ([P], I),
        "q4h_embed_and_ple_gather": ([P, I32P, I], None),
        "q4h_apply_ple_blk1": ([P, I], None),
        "q4h_hc_mix_to_ane": ([P, I, B_, I, I, P], None),
        "q4h_post_attn_and_route": ([P, I, I, I, P, I, P], None),
        "q4h_moe_fetch_and_run_metal": ([P, I, I], None),
        "q4h_moe_finish_and_combine": ([P, I, I, I, P], None),
        "q4h_moe_combine_and_next_hc": ([P, I, I, I, P, I, I, P], None),
        "q4h_head_mix_to_ane": ([P, I, B_, I, P], None),
        "q4h_snapshot_seq": ([P], None),
        "q4h_commit_prefix_seq": ([P, I], None),
        "q4h_save_trunk_h": ([P, I], None),
        "q4h_set_pending_h_from_trunk": ([P, I], None),
        "q4h_mtp_prep_input": ([P, ctypes.c_int32, I, I], None),
        "q4h_mtp_prep_input_batch": ([P, I32P, I, B_], None),
        "q4h_commit_gdn_t4_states": ([I, I, ctypes.POINTER(P), ctypes.POINTER(P), I, I, ctypes.POINTER(P), ctypes.POINTER(P), ctypes.c_size_t, ctypes.c_size_t], None),
        "q4h_mtp_save_h": ([P], None),
        "q4h_mtp_head_mix_to_ane": ([P, I, P], None),
        "q4h_fill_rope_fp16": ([I, I, P, P], None),
        "q4h_qsa_init": ([P, I], None),
        "q4h_qsa_init_mask": ([P, I, ctypes.c_uint64], None),
        "q4h_qsa_reset": ([P], None),
        "q4h_qsa_attend": ([P, I, I, I, P, I, I, P, I, I, P, I, I, P, I, I, P, I, P, I], None),
        "q4h_qsa_attend_async": ([P, I, I, I, P, I, I, P, I, I, P, I, I, P, I, I, P, I, P, I], None),
        "q4h_qsa_attend_wait": ([P], None),
        "q4h_argmax_fp16": ([P, I, I, I, I32P], None),
        "q4h_copy_logits_row_f32": ([P, I, I, I, F32P], None),
        "q4h_commit_gdn_rec_gpu": (
            [P, I, I, B_, ctypes.POINTER(P), ctypes.POINTER(P), I, I,
             ctypes.POINTER(P), ctypes.POINTER(P), I, I,
             ctypes.POINTER(P), I, I, ctypes.POINTER(P), I, I, ctypes.POINTER(P), I, I],
            None,
        ),
        "q4h_m4_init_hybrid": ([P, I, ctypes.c_uint64], B_),
        "q4h_m4_free": ([P], None),
        "q4h_m4_reset": ([P], None),
        "q4h_m4_reset_stats": ([P], None),
        "q4h_m4_hybrid_prefill_begin": ([P, I, ctypes.POINTER(B_)], I),
        "q4h_m4_hybrid_prefill_end": ([P, I], None),
        "q4h_m4_hybrid_trunk_begin": ([P, I32P, I, B_], None),
        "q4h_m4_hybrid_run_gpu_layers": ([P, I, I, I, I, B_, B_, B_], None),
        "q4h_m4_hybrid_ane_pre": ([P, I, I, B_, I, P], None),
        "q4h_m4_hybrid_pack_cur": ([P, I, I, I, P], None),
        "q4h_m4_hybrid_unpack_out": ([P, I, I, I, P], None),
        "q4h_m4_hybrid_ane_post": ([P, I, I, I, P, B_, B_], None),
        "q4h_m4_hybrid_ane_post_half": ([P, I, I, I, I, B_, B_], None),
        "q4h_m4_hybrid_trunk_finish": ([P, I, B_, B_, B_, I32P, I32P, F32P], None),
        "q4h_m4_hybrid_commit_gpu_gdn": ([P, I, B_], None),
        "q4h_m4_hybrid_mtp_draft_t1": ([P, ctypes.c_int32, I, I, I, F32P], ctypes.c_int32),
        "q4h_m4_hybrid_mtp_catchup": ([P, I32P, I, I, B_, B_], None),
        "q4h_m4_hybrid_set_pending_h_prefill": ([P, I], None),
        "q4h_m4_hybrid_copy_logits_f32": ([P, I, F32P], None),
        "q4h_m4_wf_begin": ([P, I], B_),
        "q4h_m4_wf_end": ([P, I], None),
        "q4h_m4_wf_tile_embed": ([P, I, I32P, I], None),
        "q4h_m4_wf_gpu_ane_pre_blocks": ([P, I, I, I, I, I32P, I32P, ctypes.POINTER(P)], None),
        "q4h_m4_wf_gpu_ane_post_blocks": (
            [P, I, I, I, I, I32P, I32P, ctypes.POINTER(P), I, I, I, I, I32P, I32P, ctypes.POINTER(P)],
            None,
        ),
        "q4h_m4_wf_gpu_run_layers": (
            [P, I, I, I, I, I, I, I, I32P, I32P, ctypes.POINTER(P)],
            None,
        ),
        "q4h_m4_wf_qsa_attend_blocks": (
            [P, I, I, I, I32P,
             ctypes.POINTER(P), I, I,
             ctypes.POINTER(P), I, I,
             ctypes.POINTER(P), I, I,
             ctypes.POINTER(P), I, I,
             ctypes.POINTER(P), I,
             ctypes.POINTER(P), I],
            None,
        ),
        "q4h_m4_wf_tile_finish": ([P, I, I, B_, B_, I32P], None),
    }
    for name, (argtypes, restype) in sigs.items():
        fn = getattr(L, name)
        fn.argtypes, fn.restype = argtypes, restype
    return L


def _stride_elems(buf: B.Buffer, dim: int) -> int:
    return buf.np.strides[dim] // buf.np.itemsize


class Qwen4M6ANEEngine:
    def __init__(
        self,
        ane_dir: Path = ANE_DIR,
        gguf_path: str = GGUF_PATH,
        ple_path: str = PLE_PATH,
        mtp_gguf_path: str | None = MTP_GGUF_PATH,
        max_ctx: int = 98304,
        moe_cache_mib: int = 0,  # 0 = full mlp-in-ram on M6
        use_mtp: bool = True,
    ):
        t0 = time.perf_counter()
        self.ane_dir = Path(ane_dir)
        self.max_ctx = max_ctx
        self.use_mtp = use_mtp
        if mtp_gguf_path and Path(mtp_gguf_path).exists():
            os.environ["Q4H_MTP_GGUF"] = str(mtp_gguf_path)
        self.L = _load_hybrid_lib()

        small_bin = str(self.ane_dir / "small_weights.bin")
        small_json = str(self.ane_dir / "small_weights_manifest.json")
        self.eng = self.L.q4h_init(
            gguf_path.encode(), ple_path.encode(), small_bin.encode(), small_json.encode(), int(moe_cache_mib)
        )
        if not self.eng:
            raise RuntimeError("q4h_init failed")
        self.L.q4h_qsa_init(self.eng, int(max_ctx))
        self.vocab_size = self.L.q4h_vocab_size(self.eng)

        # Load all 10 trunk ANE chunks + MTP40 + LM Head on M6 h18g ANE
        print(f"[ANE] Loading 10 trunk chunks + MTP40 + LM Head from {self.ane_dir}...", flush=True)
        self.chunks = [B.Model(self.ane_dir / f"chunk_{i:02d}_{i+3:02d}.aimodelc", compute="ane") for i in range(0, 40, 4)]
        self.mtp_model = B.Model(self.ane_dir / "chunk_mtp40.aimodelc", compute="ane") if use_mtp else None
        self.head_model = B.Model(self.ane_dir / "lm_head_int8.aimodelc", compute="ane")

        # Load functions per shape (t1, t4, p64)
        self.shapes = {1: "t1", 4: "t4", 64: "p64"}
        self.layer_fns = {}
        for il in range(40):
            m = self.chunks[il // 4]
            is_qsa = (il % 4 == 3)
            for T, tag in self.shapes.items():
                if is_qsa:
                    self.layer_fns[(il, T, "qsa_in")] = m.function(f"L{il:02d}_qsa_in_{tag}")
                    self.layer_fns[(il, T, "qsa_out")] = m.function(f"L{il:02d}_qsa_out_{tag}")
                else:
                    self.layer_fns[(il, T, "gdn")] = m.function(f"L{il:02d}_{tag}")
                self.layer_fns[(il, T, "sh")] = m.function(f"L{il:02d}_sh_{tag}")

        if use_mtp:
            for T, tag in self.shapes.items():
                self.layer_fns[(40, T, "qsa_in")] = self.mtp_model.function(f"L40_qsa_in_{tag}")
                self.layer_fns[(40, T, "qsa_out")] = self.mtp_model.function(f"L40_qsa_out_{tag}")
                self.layer_fns[(40, T, "sh")] = self.mtp_model.function(f"L40_sh_{tag}")

        self.fn_head = {
            1: self.head_model.function("lm_head_t1"),
            4: self.head_model.function("lm_head_t4"),
            "draft1": self.head_model.function("lm_head_draft_t1"),
        }
        self.draft_vocab_size = 81920

        # Shared zero-copy IOSurface IO buffers per shape T in {1, 4, 64}
        self.buf = {}
        for T in (1, 4, 64):
            f_gdn = self.layer_fns[(0, T, "gdn")]
            f_sh = self.layer_fns[(0, T, "sh")]
            f_qin = self.layer_fns[(3, T, "qsa_in")]
            f_qout = self.layer_fns[(3, T, "qsa_out")]
            self.buf[T] = {
                "cur": f_gdn.buffer("input", "cur"),
                "out": f_gdn.buffer("output", "gdn_out"),
                "sh_in": f_sh.buffer("input", "h"),
                "sh_out": f_sh.buffer("output", "sh_out"),
                "cos": f_qin.buffer("input", "cos"),
                "sin": f_qin.buffer("input", "sin"),
                "q": f_qin.buffer("output", "q"),
                "k": f_qin.buffer("output", "k"),
                "v": f_qin.buffer("output", "v"),
                "gate": f_qin.buffer("output", "gate"),
                "idx_q": f_qin.buffer("output", "idx_q"),
                "idx_k": f_qin.buffer("output", "idx_k"),
                "attn_o": f_qout.buffer("input", "attn_o"),
            }
        self.head_buf = {}
        for key in (1, 4, "draft1"):
            fh = self.fn_head[key]
            self.head_buf[key] = {
                "h": fh.buffer("input", "h"),
                "logits": fh.buffer("output", "logits"),
            }
            self.head_buf[key]["bind"] = fh.bind({"h": self.head_buf[key]["h"]}, {"logits": self.head_buf[key]["logits"]})

        # Per-GDN-layer ping-pong conv_state / rec_state + zero-rollback T=4 conv_all / rec_all IOSurfaces!
        self.gdn_layers = [il for il in range(40) if il % 4 != 3]
        self.gdn_conv = {}
        self.gdn_rec = {}
        self.gdn_conv_all = {}
        self.gdn_rec_all = {}
        self.gdn_cur = {}
        f0 = self.layer_fns[(0, 1, "gdn")]
        f4 = self.layer_fns[(0, 4, "gdn")]
        for il in self.gdn_layers:
            self.gdn_conv[il] = [f0.buffer("input", "conv_state"), f0.buffer("input", "conv_state")]
            self.gdn_rec[il] = [f0.buffer("input", "rec_state"), f0.buffer("input", "rec_state")]
            self.gdn_conv_all[il] = f4.buffer("output", "conv_all")
            self.gdn_rec_all[il] = f4.buffer("output", "rec_all")
            self.gdn_cur[il] = 0

        # Precompute C pointer arrays for 0.06ms parallel zero-rollback GDN T=4 commit!
        n_gdn = len(self.gdn_layers)
        PtrArr = ctypes.c_void_p * n_gdn
        self._conv_all_ptrs = PtrArr(*[self.gdn_conv_all[il].address for il in self.gdn_layers])
        self._rec_all_ptrs = PtrArr(*[self.gdn_rec_all[il].address for il in self.gdn_layers])
        self._conv_dst_ptrs = [
            PtrArr(*[self.gdn_conv[il][s].address for il in self.gdn_layers]) for s in (0, 1)
        ]
        self._rec_dst_ptrs = [
            PtrArr(*[self.gdn_rec[il][s].address for il in self.gdn_layers]) for s in (0, 1)
        ]
        self._conv_dst_s1 = _stride_elems(self.gdn_conv[0][0], 1)
        self._conv_src_s1 = _stride_elems(self.gdn_conv_all[0], 1)
        self._rec_copy_bytes = int(self.gdn_rec[0][0].np.nbytes)
        self._rec_src_stride0 = int(self.gdn_rec_all[0].np.strides[0])

        # Pre-validate all bindings (zero per-step binding allocation!)
        self.binds = {}
        for il in range(40):
            is_qsa = (il % 4 == 3)
            for T in (1, 4, 64):
                bT = self.buf[T]
                if is_qsa:
                    self.binds[(il, T, "qsa_in")] = self.layer_fns[(il, T, "qsa_in")].bind(
                        {"cur": bT["cur"], "cos": bT["cos"], "sin": bT["sin"]},
                        {"q": bT["q"], "k": bT["k"], "v": bT["v"], "gate": bT["gate"], "idx_q": bT["idx_q"], "idx_k": bT["idx_k"]},
                    )
                    self.binds[(il, T, "qsa_out")] = self.layer_fns[(il, T, "qsa_out")].bind(
                        {"attn_o": bT["attn_o"], "gate": bT["gate"]},
                        {"attn_out": bT["out"]},
                    )
                else:
                    for s in (0, 1):
                        if T == 4:
                            self.binds[(il, T, "gdn", s)] = self.layer_fns[(il, T, "gdn")].bind(
                                {"cur": bT["cur"], "conv_state": self.gdn_conv[il][s], "rec_state": self.gdn_rec[il][s]},
                                {"gdn_out": bT["out"], "conv_all": self.gdn_conv_all[il], "rec_all": self.gdn_rec_all[il]},
                            )
                        else:
                            self.binds[(il, T, "gdn", s)] = self.layer_fns[(il, T, "gdn")].bind(
                                {"cur": bT["cur"], "conv_state": self.gdn_conv[il][s], "rec_state": self.gdn_rec[il][s]},
                                {"gdn_out": bT["out"], "new_conv_state": self.gdn_conv[il][1 - s], "new_rec_state": self.gdn_rec[il][1 - s]},
                            )
                self.binds[(il, T, "sh")] = self.layer_fns[(il, T, "sh")].bind(
                    {"h": bT["sh_in"]}, {"sh_out": bT["sh_out"]}
                )

        if use_mtp:
            for T in (1, 4, 64):
                bT = self.buf[T]
                self.binds[(40, T, "qsa_in")] = self.layer_fns[(40, T, "qsa_in")].bind(
                    {"cur": bT["cur"], "cos": bT["cos"], "sin": bT["sin"]},
                    {"q": bT["q"], "k": bT["k"], "v": bT["v"], "gate": bT["gate"], "idx_q": bT["idx_q"], "idx_k": bT["idx_k"]},
                )
                self.binds[(40, T, "qsa_out")] = self.layer_fns[(40, T, "qsa_out")].bind(
                    {"attn_o": bT["attn_o"], "gate": bT["gate"]},
                    {"attn_out": bT["out"]},
                )
                self.binds[(40, T, "sh")] = self.layer_fns[(40, T, "sh")].bind(
                    {"h": bT["sh_in"]}, {"sh_out": bT["sh_out"]}
                )

        self.pos = 0
        self.mtp_pos = 0
        self.reset()
        atexit.register(self.close)
        print(f"[ANE] Ready in {time.perf_counter()-t0:.2f}s (M6 h18g ANE 281/281 + Metal 4 IQ2_S mlp-in-ram + 96K QSA)", flush=True)

    def close(self):
        if getattr(self, "eng", None):
            eng, self.eng = self.eng, None
            self.L.q4h_free(eng)

    def reset(self):
        self.L.q4h_reset(self.eng)
        self.L.q4h_qsa_reset(self.eng)
        for il in self.gdn_cur:
            self.gdn_cur[il] = 0
            self.gdn_conv[il][0].np[...] = 0
            self.gdn_conv[il][1].np[...] = 0
            self.gdn_rec[il][0].np[...] = 0
            self.gdn_rec[il][1].np[...] = 0
        self.pos = 0
        self.mtp_pos = 0

    def tokenize(self, text: str) -> list[int]:
        raw = text.encode("utf-8")
        cap = max(4096, len(raw) + 64)
        out = (ctypes.c_int32 * cap)()
        n = self.L.q4h_tokenize(self.eng, raw, out, cap)
        if n < 0:
            raise RuntimeError(f"tokenize failed rc={n}")
        return [int(out[i]) for i in range(n)]

    def detokenize_token(self, tok: int) -> bytes:
        buf = ctypes.create_string_buffer(256)
        n = self.L.q4h_detokenize_token(self.eng, int(tok), buf, 256)
        return buf.raw[: max(0, n)]

    def is_eog(self, tok: int) -> bool:
        return bool(self.L.q4h_is_eog(self.eng, int(tok)))

    def commit_gdn_t4(self, n_acc: int):
        """Commit exact post-token-(n_acc) GDN conv_state & rec_state for all 30 GDN layers in ~0.06ms (ZERO replay!)."""
        # All 30 GDN layers share identical ping-pong parity s_next = 1 - gdn_cur[0]
        s_next = 1 - self.gdn_cur[0]
        self.L.q4h_commit_gdn_t4_states(
            len(self.gdn_layers), int(n_acc),
            self._conv_dst_ptrs[s_next], self._conv_all_ptrs, self._conv_dst_s1, self._conv_src_s1,
            self._rec_dst_ptrs[s_next], self._rec_all_ptrs, self._rec_copy_bytes, self._rec_src_stride0,
        )
        for il in self.gdn_layers:
            self.gdn_cur[il] = s_next

    def _run_qsa_layer(self, il: int, T: int, pos0: int):
        bT = self.buf[T]
        # 1. ANE: Q/K/V/gate/idx_q/idx_k projections + RMSNorm + RoPE
        B.run([self.binds[(il, T, "qsa_in")]])
        # 2. Metal GPU: 96K QSA Block-4 Sparse FlashAttention
        self.L.q4h_qsa_attend(
            self.eng, QSA_SLOT[il], pos0, T,
            bT["q"].address, _stride_elems(bT["q"], 0), _stride_elems(bT["q"], 1),
            bT["k"].address, _stride_elems(bT["k"], 0), _stride_elems(bT["k"], 1),
            bT["v"].address, _stride_elems(bT["v"], 0), _stride_elems(bT["v"], 1),
            bT["idx_q"].address, _stride_elems(bT["idx_q"], 0), _stride_elems(bT["idx_q"], 1),
            bT["idx_k"].address, _stride_elems(bT["idx_k"], 0),
            bT["attn_o"].address, _stride_elems(bT["attn_o"], 1),
        )
        # 3. ANE: gating + O projection
        B.run([self.binds[(il, T, "qsa_out")]])

    def forward_trunk_block(
        self,
        tokens: list[int],
        pos0: int,
        need_logits: bool = True,
        last_only: bool = True,
        defer_gdn_commit: bool = False,
    ):
        """Run exact T in {1, 4, 64} tokens through all 40 trunk layers (+ optional ANE lm_head)."""
        T = len(tokens)
        assert T in (1, 4, 64), f"Unsupported block size T={T}"
        bT = self.buf[T]
        tok_arr = (ctypes.c_int32 * T)(*tokens)
        self.L.q4h_embed_and_ple_gather(self.eng, tok_arr, T)
        self.L.q4h_fill_rope_fp16(pos0, T, bT["cos"].address, bT["sin"].address)

        cur_stride = _stride_elems(bT["cur"], 1)
        out_stride = _stride_elems(bT["out"], 1)
        sh_in_stride = _stride_elems(bT["sh_in"], 1)
        sh_out_stride = _stride_elems(bT["sh_out"], 1)

        for il in range(40):
            if il == 0:
                self.L.q4h_hc_mix_to_ane(self.eng, 0, False, T, cur_stride, bT["cur"].address)
            elif il == 1:
                self.L.q4h_apply_ple_blk1(self.eng, T)
                self.L.q4h_hc_mix_to_ane(self.eng, 1, False, T, cur_stride, bT["cur"].address)

            if il % 4 == 3:
                self._run_qsa_layer(il, T, pos0)
            else:
                s = self.gdn_cur[il]
                B.run([self.binds[(il, T, "gdn", s)]])
                if T != 4:
                    self.gdn_cur[il] = 1 - s

            # Fused post-attn mHC + FFN mHC -> ANE sh_in + Router top-8
            self.L.q4h_post_attn_and_route(
                self.eng, il, T,
                out_stride, bT["out"].address,
                sh_in_stride, bT["sh_in"].address,
            )

            # CONCURRENT: Async Metal 4 Routed MoE || M6 ANE Shared Expert (single-queue, ZERO thread-pool!)
            self.L.q4h_moe_fetch_and_run_metal(self.eng, il, T)
            B.run([self.binds[(il, T, "sh")]])

            # Combine routed MoE + ANE ShExp into res_hc (fused with next layer attn hc_mix for il=1..38!)
            if 1 <= il <= 38:
                self.L.q4h_moe_combine_and_next_hc(
                    self.eng, il, T,
                    sh_out_stride, bT["sh_out"].address,
                    il + 1, cur_stride, bT["cur"].address,
                )
            else:
                self.L.q4h_moe_finish_and_combine(self.eng, il, T, sh_out_stride, bT["sh_out"].address)

        if T == 4 and not defer_gdn_commit:
            self.commit_gdn_t4(3)

        if not need_logits:
            return None

        head_T = 1 if last_only else T
        hb = self.head_buf[head_T]
        self.L.q4h_head_mix_to_ane(self.eng, T, last_only, _stride_elems(hb["h"], 1), hb["h"].address)
        B.run([hb["bind"]])
        return hb["logits"]

    def _run_mtp_block(self, toks: list[int], pos0: int, use_pending_t0: bool = True):
        """Catch up blk.40 MTP QSA KV cache on exact T in {1, 4, 64} tokens at pos0..pos0+T-1 (exact HybridEngine.swift pairing!)."""
        T = len(toks)
        tok_arr = (ctypes.c_int32 * T)(*toks)
        self.L.q4h_mtp_prep_input_batch(self.eng, tok_arr, T, bool(use_pending_t0))
        bT = self.buf[T]
        self.L.q4h_fill_rope_fp16(pos0, T, bT["cos"].address, bT["sin"].address)
        self.L.q4h_hc_mix_to_ane(self.eng, 40, False, T, _stride_elems(bT["cur"], 1), bT["cur"].address)
        self._run_qsa_layer(40, T, pos0)
        self.L.q4h_post_attn_and_route(
            self.eng, 40, T,
            _stride_elems(bT["out"], 1), bT["out"].address,
            _stride_elems(bT["sh_in"], 1), bT["sh_in"].address,
        )
        self.L.q4h_moe_fetch_and_run_metal(self.eng, 40, T)
        B.run([self.binds[(40, T, "sh")]])
        self.L.q4h_moe_finish_and_combine(self.eng, 40, T, _stride_elems(bT["sh_out"], 1), bT["sh_out"].address)

    def _run_mtp_t1(self, tok: int, pos: int, h_src: int, trunk_idx: int, need_logits: bool, use_draft_head: bool = True):
        self.L.q4h_mtp_prep_input(self.eng, int(tok), int(h_src), int(trunk_idx))
        b1 = self.buf[1]
        self.L.q4h_fill_rope_fp16(pos, 1, b1["cos"].address, b1["sin"].address)
        self.L.q4h_hc_mix_to_ane(self.eng, 40, False, 1, _stride_elems(b1["cur"], 1), b1["cur"].address)
        self._run_qsa_layer(40, 1, pos)
        self.L.q4h_post_attn_and_route(
            self.eng, 40, 1,
            _stride_elems(b1["out"], 1), b1["out"].address,
            _stride_elems(b1["sh_in"], 1), b1["sh_in"].address,
        )
        self.L.q4h_moe_fetch_and_run_metal(self.eng, 40, 1)
        B.run([self.binds[(40, 1, "sh")]])
        self.L.q4h_moe_finish_and_combine(self.eng, 40, 1, _stride_elems(b1["sh_out"], 1), b1["sh_out"].address)
        self.L.q4h_mtp_save_h(self.eng)
        if not need_logits:
            return None
        hb = self.head_buf["draft1" if use_draft_head else 1]
        self.L.q4h_mtp_head_mix_to_ane(self.eng, _stride_elems(hb["h"], 1), hb["h"].address)
        B.run([hb["bind"]])
        return hb["logits"]

    def argmax(self, logits_buf: B.Buffer, T: int, vocab: int | None = None) -> list[int]:
        out = (ctypes.c_int32 * T)()
        v = self.vocab_size if vocab is None else int(vocab)
        self.L.q4h_argmax_fp16(logits_buf.address, T, _stride_elems(logits_buf, 0), v, out)
        return [int(out[i]) for i in range(T)]

    def logits_f32(self, logits_buf: B.Buffer, row: int = 0) -> np.ndarray:
        out = np.empty(self.vocab_size, dtype=np.float32)
        self.L.q4h_copy_logits_row_f32(
            logits_buf.address, row, _stride_elems(logits_buf, 0), self.vocab_size,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out

    def prefill(self, tokens: list[int]) -> tuple[B.Buffer, float]:
        """Prefill prompt using fast T=64 ANE chunks + T=4 + T=1 tail (+ exact HybridEngine.swift blk.40 MTP KV catch-up!)."""
        t0 = time.perf_counter()
        n = len(tokens)
        i = 0
        last_logits = None
        while i < n:
            rem = n - i
            if rem >= 64:
                step = 64
            elif rem >= 4:
                step = 4
            else:
                step = 1
            is_last = (i + step == n)
            chunk = tokens[i : i + step]
            last_logits = self.forward_trunk_block(chunk, self.pos, need_logits=is_last, last_only=True)
            if self.use_mtp:
                self.L.q4h_save_trunk_h(self.eng, step)
                self._run_mtp_block(chunk, self.pos, use_pending_t0=True)
                self.L.q4h_set_pending_h_from_trunk(self.eng, step - 1)
            self.pos += step
            i += step
        return last_logits, (time.perf_counter() - t0) * 1000.0

    def mtp3_step(self, cur: int) -> tuple[list[int], int, int]:
        """Run 1 zero-rollback Dec 7 MTP3 cycle: 3 drafts (81K ANE draft head) + 1 T=4 verify + exact blk.40 KV catch-up."""
        pos0 = self.pos
        drafts = []
        d_tok = cur
        for k in range(3):
            l_d = self._run_mtp_t1(d_tok, pos0 + k, h_src=0 if k == 0 else 2, trunk_idx=0, need_logits=True, use_draft_head=True)
            d_tok = self.argmax(l_d, 1, vocab=self.draft_vocab_size)[0]
            drafts.append(d_tok)

        self.L.q4h_snapshot_seq(self.eng)
        vtoks = [cur, drafts[0], drafts[1], drafts[2]]
        l_v = self.forward_trunk_block(vtoks, pos0, need_logits=True, last_only=False, defer_gdn_commit=True)
        self.L.q4h_save_trunk_h(self.eng, 4)
        preds = self.argmax(l_v, 4)

        n_acc = 0
        for k in range(3):
            if preds[k] == drafts[k]:
                n_acc += 1
            else:
                break
        bonus = preds[n_acc]

        # ZERO-ROLLBACK exact GDN state commit (~0.06ms across 30 layers, ZERO trunk replay!)
        self.commit_gdn_t4(n_acc)
        if n_acc < 3:
            self.L.q4h_commit_prefix_seq(self.eng, 1 + n_acc)

        # Exact blk.40 MTP KV catch-up: slot pos0 was ALREADY computed exact in Draft 0 (cur, pending_h);
        # refresh slots pos0 + 1 .. pos0 + n_acc using true (drafts[j-1], saved_trunk_h[j-1])!
        for j in range(1, n_acc + 1):
            self._run_mtp_t1(drafts[j - 1], pos0 + j, h_src=1, trunk_idx=j - 1, need_logits=False)

        self.L.q4h_set_pending_h_from_trunk(self.eng, n_acc)
        self.pos = pos0 + 1 + n_acc
        return drafts[:n_acc] + [bonus], n_acc, bonus

    def generate_greedy(self, prompt_tokens: list[int], max_new: int = 128, use_mtp3: bool = True):
        self.reset()
        logits_buf, pre_ms = self.prefill(prompt_tokens)
        cur = self.argmax(logits_buf, 1)[0]
        out_tokens = [cur]
        t_dec0 = time.perf_counter()
        n_cycles = 0
        n_drafted = 0
        n_accepted = 0

        if not (use_mtp3 and self.use_mtp):
            while len(out_tokens) < max_new and not self.is_eog(cur):
                logits_buf = self.forward_trunk_block([cur], self.pos, need_logits=True, last_only=True)
                self.pos += 1
                cur = self.argmax(logits_buf, 1)[0]
                out_tokens.append(cur)
                n_cycles += 1
        else:
            while len(out_tokens) < max_new and not self.is_eog(cur):
                if max_new - len(out_tokens) < 4:
                    logits_buf = self.forward_trunk_block([cur], self.pos, need_logits=True, last_only=True)
                    self.pos += 1
                    cur = self.argmax(logits_buf, 1)[0]
                    out_tokens.append(cur)
                    n_cycles += 1
                    continue

                batch_new, n_acc, bonus = self.mtp3_step(cur)
                n_cycles += 1
                n_drafted += 3
                n_accepted += n_acc

                for tk in batch_new:
                    out_tokens.append(tk)
                    if self.is_eog(tk):
                        cur = tk
                        break
                else:
                    cur = bonus

        dec_ms = (time.perf_counter() - t_dec0) * 1000.0
        text = b"".join(self.detokenize_token(t) for t in out_tokens).decode("utf-8", errors="replace")
        return {
            "tokens": out_tokens,
            "text": text,
            "pre_ms": pre_ms,
            "pre_tps": len(prompt_tokens) / (pre_ms / 1000.0),
            "dec_ms": dec_ms,
            "dec_tps": max(1, len(out_tokens) - 1) / (dec_ms / 1000.0),
            "cycles": n_cycles,
            "drafted": n_drafted,
            "accepted": n_accepted,
        }


def interleaved_chunk_indices(ane_layers: int) -> list[int]:
    if ane_layers <= 0:
        return []
    clamped = max(4, min(40, (ane_layers // 4) * 4))
    table = {
        1: [0],
        2: [0, 5],
        3: [0, 4, 8],
        4: [0, 2, 6, 8],
        5: [0, 2, 4, 6, 8],
        6: [0, 2, 4, 5, 7, 9],
        7: [0, 1, 3, 4, 6, 7, 9],
        8: [0, 1, 2, 4, 5, 6, 8, 9],
        9: [0, 1, 2, 3, 4, 5, 6, 7, 9],
    }
    return table.get(clamped // 4, list(range(10)))


class Qwen4M6HybridEngine:
    """Interleaved K/40L CoreAI ANE (INT8 Mode-2, t6 + p64, rec_next) + (40 - K)/40L Metal 4 NAX Engine.

    Mirrors the verified iOS HybridEngine.swift architecture 1-to-1 on Apple M6 (h18g, 32 GB UMA):
      - CoreAI ANE (Mode-2, zero-copy IOSurface): K/40L dense GDN/QSA mixers (default 4/40L: chunk_00_03)
      - Metal 4.0 Hardware NAX GPU (mlp-in-ram, MAP_SHARED dense/draft/PLE):
          (40-K)/40L dense GDN/QSA + 8-token/TG NAX FlashAttention-2 + 40L ShExp + 40L Routed MoE
          + blk.40 MTP5 Draft (73K Q4_0 SoA Draft Head, confidence-gated min_margin=0.6)
          + 248K Final LM Head + zero-rollback GPU GDN commit
      - Prefill (2K / 4K / up to 96K): True 2-Half ANE || GPU NAX MoE overlap on ANE GDN layers,
        double-buffered ANE || GPU NAX FlashAttention-2 on ANE QSA layers, single-pass up to 4,224 tok!
    """

    def __init__(
        self,
        ane_dir: Path = HYBRID_ANE_DIR,
        gguf_path: str = GGUF_PATH,
        ple_path: str = PLE_PATH,
        mtp_gguf_path: str | None = MTP_GGUF_PATH,
        max_ctx: int = 98304,
        moe_cache_mib: int = 0,  # 0 = full mlp-in-ram on 32 GB M6 (ZERO SSD misses!)
        ane_layers: int = 4,
        ane_layer_mask: int | None = None,
        use_mtp: bool = True,
        mtp_max_drafts: int = 5,
        mtp_min_margin: float = 0.6,
        use_wavefront: bool = True,
        wf_tile_max: int = 2048,
    ):
        t0 = time.perf_counter()
        os.environ["MPSGRAPH_ANE_BONDED_COMPILE_MODE"] = "2"
        self.ane_dir = Path(ane_dir)
        self.max_ctx = int(max_ctx)
        self.use_mtp = bool(use_mtp)
        self.mtp_max_drafts = max(1, min(5, int(mtp_max_drafts)))
        self.mtp_min_margin = float(mtp_min_margin)
        self.use_wavefront = bool(use_wavefront)
        self.wf_tile_max = max(256, int(wf_tile_max))
        self.wf_pool = None
        self.wf_last_stats: dict = {}

        if ane_layer_mask is not None:
            ane_mask = int(ane_layer_mask) & ((1 << 40) - 1)
            self.chunk_indices = sorted({il // 4 for il in range(40) if (ane_mask & (1 << il))})
            self.ane_layers = bin(ane_mask).count("1")
        else:
            self.chunk_indices = interleaved_chunk_indices(int(ane_layers))
            ane_mask = 0
            for c in self.chunk_indices:
                for off in range(4):
                    ane_mask |= (1 << (c * 4 + off))
            self.ane_layers = len(self.chunk_indices) * 4
        self.ane_mask = ane_mask

        if mtp_gguf_path and Path(mtp_gguf_path).exists():
            os.environ["Q4H_MTP_GGUF"] = str(mtp_gguf_path)
        self.L = _load_hybrid_lib()

        small_bin = str(self.ane_dir / "small_weights.bin")
        small_json = str(self.ane_dir / "small_weights_manifest.json")
        if not Path(small_bin).exists():
            small_bin = str(ANE_DIR / "small_weights.bin")
            small_json = str(ANE_DIR / "small_weights_manifest.json")

        self.eng = self.L.q4h_init(
            gguf_path.encode(), ple_path.encode(), small_bin.encode(), small_json.encode(), int(moe_cache_mib)
        )
        if not self.eng:
            raise RuntimeError("q4h_init failed")
        self.L.q4h_qsa_init_mask(self.eng, int(max_ctx), ctypes.c_uint64(ane_mask))
        if not self.L.q4h_m4_init_hybrid(self.eng, int(max_ctx), ctypes.c_uint64(ane_mask)):
            self.L.q4h_free(self.eng)
            self.eng = None
            raise RuntimeError("q4h_m4_init_hybrid failed")
        self.vocab_size = self.L.q4h_vocab_size(self.eng)

        # Load ONLY selected interleaved INT8 Mode-2 ANE chunks (t6 + p64, rec_next)
        self.chunks = []
        self.ane_layer_set: set[int] = set()
        self.gdn_layers: list[int] = []
        self.layer_fns = {}
        self.has_rec_next: dict[int, bool] = {}

        if self.chunk_indices:
            print(
                f"[M6-HYBRID] Loading {len(self.chunk_indices)} INT8 Mode-2 ANE chunk(s) "
                f"({self.ane_layers}/40L) from {self.ane_dir}...",
                flush=True,
            )
        for ci in self.chunk_indices:
            p_chunk = self.ane_dir / f"chunk_{ci*4:02d}_{ci*4+3:02d}.aimodelc"
            m = B.Model(p_chunk, compute="ane")
            self.chunks.append(m)
            for off in range(4):
                il = ci * 4 + off
                if not (ane_mask & (1 << il)):
                    continue
                self.ane_layer_set.add(il)
                if il % 4 == 3:
                    for T, tag in ((6, "t6"), (64, "p64")):
                        self.layer_fns[(il, T, "qsa_in")] = m.function(f"L{il:02d}_qsa_in_{tag}")
                        self.layer_fns[(il, T, "qsa_out")] = m.function(f"L{il:02d}_qsa_out_{tag}")
                else:
                    self.gdn_layers.append(il)
                    f6 = m.function(f"L{il:02d}_t6")
                    f64 = m.function(f"L{il:02d}_p64")
                    self.layer_fns[(il, 6, "gdn")] = f6
                    self.layer_fns[(il, 64, "gdn")] = f64
                    self.has_rec_next[il] = ("new_rec" in f6.output_names)

        # Shared zero-copy IOSurfaces: s6 (decode T<=6) + double-buffered s64[0..1] (prefill p64)
        self.s6 = None
        self.s64 = None
        self.gdn_conv = {}
        self.gdn_rec = {}
        self.gdn_conv_all = {}
        self.gdn_rec_all = {}
        self.gdn_kh6 = {}
        self.gdn_vh6 = {}
        self.gdn_bg6 = {}
        self.gdn_cur = {}
        self.binds = {}

        self.qsa_layers: list[int] = sorted(il for il in self.ane_layer_set if il % 4 == 3)
        if self.ane_layer_set:
            il0_gdn = self.gdn_layers[0] if self.gdn_layers else None
            il0_qsa = self.qsa_layers[0] if self.qsa_layers else None

            def _alloc_batch_bufs(T: int) -> dict:
                d = {}
                if il0_gdn is not None:
                    fg = self.layer_fns[(il0_gdn, T, "gdn")]
                    d["cur"] = fg.buffer("input", "cur")
                    d["out"] = fg.buffer("output", "gdn_out")
                if il0_qsa is not None:
                    fq_in = self.layer_fns[(il0_qsa, T, "qsa_in")]
                    fq_out = self.layer_fns[(il0_qsa, T, "qsa_out")]
                    if "cur" not in d:
                        d["cur"] = fq_in.buffer("input", "cur")
                    if "out" not in d:
                        d["out"] = fq_out.buffer("output", "attn_out")
                    d.update({
                        "cos": fq_in.buffer("input", "cos"),
                        "sin": fq_in.buffer("input", "sin"),
                        "q": fq_in.buffer("output", "q"),
                        "k": fq_in.buffer("output", "k"),
                        "v": fq_in.buffer("output", "v"),
                        "gate": fq_in.buffer("output", "gate"),
                        "idx_q": fq_in.buffer("output", "idx_q"),
                        "idx_k": fq_in.buffer("output", "idx_k"),
                        "attn_o": fq_out.buffer("input", "attn_o"),
                    })
                return d

            self.s6 = _alloc_batch_bufs(6)
            self.s64 = [_alloc_batch_bufs(64), _alloc_batch_bufs(64)]

            for il in self.gdn_layers:
                f6 = self.layer_fns[(il, 6, "gdn")]
                self.gdn_conv[il] = [f6.buffer("input", "conv_state"), f6.buffer("input", "conv_state")]
                self.gdn_rec[il] = [f6.buffer("input", "rec_state"), f6.buffer("input", "rec_state")]
                self.gdn_conv_all[il] = f6.buffer("output", "conv_all")
                if self.has_rec_next[il]:
                    self.gdn_kh6[il] = f6.buffer("output", "kh_out")
                    self.gdn_vh6[il] = f6.buffer("output", "vh_out")
                    self.gdn_bg6[il] = f6.buffer("output", "bg_out")
                else:
                    self.gdn_rec_all[il] = f6.buffer("output", "rec_all")
                self.gdn_cur[il] = 0

            # Precompute C pointer arrays for zero-rollback GDN T=6 commit
            n_gdn = len(self.gdn_layers)
            if n_gdn > 0:
                PtrArr = ctypes.c_void_p * n_gdn
                self._conv_all_ptrs = PtrArr(*[self.gdn_conv_all[il].address for il in self.gdn_layers])
                self._conv_dst_ptrs = [PtrArr(*[self.gdn_conv[il][s].address for il in self.gdn_layers]) for s in (0, 1)]
                self._rec_dst_ptrs = [PtrArr(*[self.gdn_rec[il][s].address for il in self.gdn_layers]) for s in (0, 1)]
                self._conv_dst_s1 = _stride_elems(self.gdn_conv[il0_gdn][0], 1)
                self._conv_src_s1 = _stride_elems(self.gdn_conv_all[il0_gdn], 1)
                self._use_rec_next = all(self.has_rec_next[il] for il in self.gdn_layers)
                if self._use_rec_next:
                    self._kh_ptrs = PtrArr(*[self.gdn_kh6[il].address for il in self.gdn_layers])
                    self._vh_ptrs = PtrArr(*[self.gdn_vh6[il].address for il in self.gdn_layers])
                    self._bg_ptrs = PtrArr(*[self.gdn_bg6[il].address for il in self.gdn_layers])
                    self._rec_s0 = _stride_elems(self.gdn_rec[il0_gdn][0], 0)
                    self._rec_s1 = _stride_elems(self.gdn_rec[il0_gdn][0], 1)
                    self._kh_s0 = _stride_elems(self.gdn_kh6[il0_gdn], 0)
                    self._kh_s1 = _stride_elems(self.gdn_kh6[il0_gdn], 1)
                    self._vh_s0 = _stride_elems(self.gdn_vh6[il0_gdn], 0)
                    self._vh_s1 = _stride_elems(self.gdn_vh6[il0_gdn], 1)
                    self._bg_s0 = _stride_elems(self.gdn_bg6[il0_gdn], 0)
                    self._bg_s1 = _stride_elems(self.gdn_bg6[il0_gdn], 1)
                else:
                    self._rec_all_ptrs = PtrArr(*[self.gdn_rec_all[il].address for il in self.gdn_layers])
                    self._rec_copy_bytes = int(self.gdn_rec[il0_gdn][0].np.nbytes)
                    self._rec_src_stride0 = int(self.gdn_rec_all[il0_gdn].np.strides[0])

            # Pre-validate all ANE bindings once (zero per-step allocation!)
            for il in sorted(self.ane_layer_set):
                if il % 4 == 3:
                    # T=6
                    b6 = self.s6
                    self.binds[(il, 6, "qsa_in", 0)] = self.layer_fns[(il, 6, "qsa_in")].bind(
                        {"cur": b6["cur"], "cos": b6["cos"], "sin": b6["sin"]},
                        {"q": b6["q"], "k": b6["k"], "v": b6["v"], "gate": b6["gate"], "idx_q": b6["idx_q"], "idx_k": b6["idx_k"]},
                    )
                    self.binds[(il, 6, "qsa_out", 0)] = self.layer_fns[(il, 6, "qsa_out")].bind(
                        {"attn_o": b6["attn_o"], "gate": b6["gate"]},
                        {"attn_out": b6["out"]},
                    )
                    # T=64 double-buffered slots 0 & 1
                    for slot in (0, 1):
                        b64 = self.s64[slot]
                        self.binds[(il, 64, "qsa_in", slot)] = self.layer_fns[(il, 64, "qsa_in")].bind(
                            {"cur": b64["cur"], "cos": b64["cos"], "sin": b64["sin"]},
                            {"q": b64["q"], "k": b64["k"], "v": b64["v"], "gate": b64["gate"], "idx_q": b64["idx_q"], "idx_k": b64["idx_k"]},
                        )
                        self.binds[(il, 64, "qsa_out", slot)] = self.layer_fns[(il, 64, "qsa_out")].bind(
                            {"attn_o": b64["attn_o"], "gate": b64["gate"]},
                            {"attn_out": b64["out"]},
                        )
                else:
                    for s in (0, 1):
                        outs_t6 = (
                            {
                                "gdn_out": self.s6["out"],
                                "conv_all": self.gdn_conv_all[il],
                                "new_rec": self.gdn_rec[il][1 - s],
                                "kh_out": self.gdn_kh6[il],
                                "vh_out": self.gdn_vh6[il],
                                "bg_out": self.gdn_bg6[il],
                            }
                            if self.has_rec_next[il]
                            else {
                                "gdn_out": self.s6["out"],
                                "conv_all": self.gdn_conv_all[il],
                                "rec_all": self.gdn_rec_all[il],
                            }
                        )
                        self.binds[(il, 6, "gdn", s, 0)] = self.layer_fns[(il, 6, "gdn")].bind(
                            {"cur": self.s6["cur"], "conv_state": self.gdn_conv[il][s], "rec_state": self.gdn_rec[il][s]},
                            outs_t6,
                        )
                        for slot in (0, 1):
                            b64 = self.s64[slot]
                            self.binds[(il, 64, "gdn", s, slot)] = self.layer_fns[(il, 64, "gdn")].bind(
                                {"cur": b64["cur"], "conv_state": self.gdn_conv[il][s], "rec_state": self.gdn_rec[il][s]},
                                {"gdn_out": b64["out"], "new_conv_state": self.gdn_conv[il][1 - s], "new_rec_state": self.gdn_rec[il][1 - s]},
                            )

        self.pos = 0
        self.last_argmax_tok = -1
        self.reset()
        atexit.register(self.close)
        moe_desc = "mlp-in-ram" if moe_cache_mib <= 0 else f"moe-cache={moe_cache_mib}MiB"
        print(
            f"[M6-HYBRID] Ready in {time.perf_counter()-t0:.2f}s "
            f"({self.ane_layers}/40L INT8 Mode-2 ANE + {40 - self.ane_layers}/40L Metal 4 NAX + "
            f"GPU MTP{self.mtp_max_drafts} + 96K QSA, {moe_desc})",
            flush=True,
        )

    def close(self):
        if getattr(self, "eng", None):
            eng, self.eng = self.eng, None
            self.L.q4h_m4_free(eng)
            self.L.q4h_free(eng)

    def reset(self):
        self.L.q4h_reset(self.eng)
        self.L.q4h_qsa_reset(self.eng)
        self.L.q4h_m4_reset(self.eng)
        for il in self.gdn_layers:
            self.gdn_cur[il] = 0
            self.gdn_conv[il][0].np[...] = 0
            self.gdn_conv[il][1].np[...] = 0
            self.gdn_rec[il][0].np[...] = 0
            self.gdn_rec[il][1].np[...] = 0
        self.pos = 0
        self.last_argmax_tok = -1

    def tokenize(self, text: str) -> list[int]:
        raw = text.encode("utf-8")
        cap = max(4096, len(raw) + 64)
        out = (ctypes.c_int32 * cap)()
        n = self.L.q4h_tokenize(self.eng, raw, out, cap)
        if n < 0:
            raise RuntimeError(f"tokenize failed rc={n}")
        return [int(out[i]) for i in range(n)]

    def detokenize_token(self, tok: int) -> bytes:
        buf = ctypes.create_string_buffer(256)
        n = self.L.q4h_detokenize_token(self.eng, int(tok), buf, 256)
        return buf.raw[: max(0, n)]

    def is_eog(self, tok: int) -> bool:
        return bool(self.L.q4h_is_eog(self.eng, int(tok)))

    def logits_f32(self, logits_handle=None, row: int = 0) -> np.ndarray:
        out = np.empty(self.vocab_size, dtype=np.float32)
        self.L.q4h_m4_hybrid_copy_logits_f32(
            self.eng, int(row), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        )
        return out

    def argmax(self, logits_handle, T: int = 1, vocab: int | None = None) -> list[int]:
        if isinstance(logits_handle, list):
            return logits_handle[:T]
        return [int(self.last_argmax_tok)]

    def _commit_ane_gdn_t6(self, n_acc: int, single_il: int | None = None):
        if not self.gdn_layers:
            return
        if single_il is not None:
            il = single_il
            s_in = self.gdn_cur[il]
            s_next = 1 - s_in
            Ptr1 = ctypes.c_void_p * 1
            cd = Ptr1(self.gdn_conv[il][s_next].address)
            cs = Ptr1(self.gdn_conv_all[il].address)
            if self.has_rec_next[il]:
                ri = Ptr1(self.gdn_rec[il][s_in].address)
                ro = Ptr1(self.gdn_rec[il][s_next].address)
                kh = Ptr1(self.gdn_kh6[il].address)
                vh = Ptr1(self.gdn_vh6[il].address)
                bg = Ptr1(self.gdn_bg6[il].address)
                self.L.q4h_commit_gdn_rec_gpu(
                    self.eng, 1, int(n_acc), bool(n_acc < 5),
                    cd, cs, self._conv_dst_s1, self._conv_src_s1,
                    ri, ro, self._rec_s0, self._rec_s1,
                    kh, self._kh_s0, self._kh_s1,
                    vh, self._vh_s0, self._vh_s1,
                    bg, self._bg_s0, self._bg_s1,
                )
            else:
                rd = Ptr1(self.gdn_rec[il][s_next].address)
                rs = Ptr1(self.gdn_rec_all[il].address)
                self.L.q4h_commit_gdn_t4_states(
                    1, int(n_acc), cd, cs, self._conv_dst_s1, self._conv_src_s1,
                    rd, rs, self._rec_copy_bytes, self._rec_src_stride0,
                )
            self.gdn_cur[il] = s_next
            return

        s_in = self.gdn_cur[self.gdn_layers[0]]
        s_next = 1 - s_in
        n_gdn = len(self.gdn_layers)
        if self._use_rec_next:
            self.L.q4h_commit_gdn_rec_gpu(
                self.eng, n_gdn, int(n_acc), bool(n_acc < 5),
                self._conv_dst_ptrs[s_next], self._conv_all_ptrs, self._conv_dst_s1, self._conv_src_s1,
                self._rec_dst_ptrs[s_in], self._rec_dst_ptrs[s_next], self._rec_s0, self._rec_s1,
                self._kh_ptrs, self._kh_s0, self._kh_s1,
                self._vh_ptrs, self._vh_s0, self._vh_s1,
                self._bg_ptrs, self._bg_s0, self._bg_s1,
            )
        else:
            self.L.q4h_commit_gdn_t4_states(
                n_gdn, int(n_acc),
                self._conv_dst_ptrs[s_next], self._conv_all_ptrs, self._conv_dst_s1, self._conv_src_s1,
                self._rec_dst_ptrs[s_next], self._rec_all_ptrs, self._rec_copy_bytes, self._rec_src_stride0,
            )
        for il in self.gdn_layers:
            self.gdn_cur[il] = s_next

    def _submit_qsa_attend(self, il: int, pos0: int, T: int, b: dict, async_mode: bool = False):
        fn = self.L.q4h_qsa_attend_async if async_mode else self.L.q4h_qsa_attend
        fn(
            self.eng, QSA_SLOT[il], int(pos0), int(T),
            b["q"].address, _stride_elems(b["q"], 0), _stride_elems(b["q"], 1),
            b["k"].address, _stride_elems(b["k"], 0), _stride_elems(b["k"], 1),
            b["v"].address, _stride_elems(b["v"], 0), _stride_elems(b["v"], 1),
            b["idx_q"].address, _stride_elems(b["idx_q"], 0), _stride_elems(b["idx_q"], 1),
            b["idx_k"].address, _stride_elems(b["idx_k"], 0),
            b["attn_o"].address, _stride_elems(b["attn_o"], 1),
        )

    def _run_ane_layer_prefill(self, il: int, T: int, pos0: int, t_off: int = 0):
        blocks = []
        off = 0
        while off + 64 <= T:
            blocks.append((off, 64))
            off += 64
        while off + 6 <= T:
            blocks.append((off, 6))
            off += 6
        if off < T:
            blocks.append((off, T - off))

        if il % 4 == 3:
            # QSA: double-buffered ANE qsa_in(bi) || GPU QSA FlashAttention-2(bi-1)
            pf_count = 0
            while pf_count < len(blocks) and blocks[pf_count][1] == 64:
                pf_count += 1
            if pf_count >= 2:
                b0 = self.s64[0]
                self.L.q4h_fill_rope_fp16(pos0 + blocks[0][0], 64, b0["cos"].address, b0["sin"].address)
                self.L.q4h_m4_hybrid_pack_cur(self.eng, t_off + blocks[0][0], 64, _stride_elems(b0["cur"], 1), b0["cur"].address)
                B.run([self.binds[(il, 64, "qsa_in", 0)]])
                self._submit_qsa_attend(il, pos0 + blocks[0][0], 64, b0, async_mode=True)

                for bi in range(1, pf_count):
                    cur_slot = bi & 1
                    prev_slot = (bi - 1) & 1
                    cur_b = self.s64[cur_slot]
                    prev_b = self.s64[prev_slot]
                    cur_off = blocks[bi][0]
                    prev_off = blocks[bi - 1][0]

                    self.L.q4h_fill_rope_fp16(pos0 + cur_off, 64, cur_b["cos"].address, cur_b["sin"].address)
                    self.L.q4h_m4_hybrid_pack_cur(self.eng, t_off + cur_off, 64, _stride_elems(cur_b["cur"], 1), cur_b["cur"].address)
                    B.run([self.binds[(il, 64, "qsa_in", cur_slot)]])
                    self.L.q4h_qsa_attend_wait(self.eng)
                    self._submit_qsa_attend(il, pos0 + cur_off, 64, cur_b, async_mode=True)
                    B.run([self.binds[(il, 64, "qsa_out", prev_slot)]])
                    self.L.q4h_m4_hybrid_unpack_out(self.eng, t_off + prev_off, 64, _stride_elems(prev_b["out"], 1), prev_b["out"].address)

                last_slot = (pf_count - 1) & 1
                last_b = self.s64[last_slot]
                self.L.q4h_qsa_attend_wait(self.eng)
                B.run([self.binds[(il, 64, "qsa_out", last_slot)]])
                self.L.q4h_m4_hybrid_unpack_out(self.eng, t_off + blocks[pf_count - 1][0], 64, _stride_elems(last_b["out"], 1), last_b["out"].address)

                for blk_off, blk_len in blocks[pf_count:]:
                    b = self.s6
                    self.L.q4h_fill_rope_fp16(pos0 + blk_off, blk_len, b["cos"].address, b["sin"].address)
                    self.L.q4h_m4_hybrid_pack_cur(self.eng, t_off + blk_off, blk_len, _stride_elems(b["cur"], 1), b["cur"].address)
                    B.run([self.binds[(il, 6, "qsa_in", 0)]])
                    self._submit_qsa_attend(il, pos0 + blk_off, blk_len, b, async_mode=False)
                    B.run([self.binds[(il, 6, "qsa_out", 0)]])
                    self.L.q4h_m4_hybrid_unpack_out(self.eng, t_off + blk_off, blk_len, _stride_elems(b["out"], 1), b["out"].address)
            else:
                for blk_off, blk_len in blocks:
                    T_fn = 64 if blk_len == 64 else 6
                    b = self.s64[0] if T_fn == 64 else self.s6
                    self.L.q4h_fill_rope_fp16(pos0 + blk_off, blk_len, b["cos"].address, b["sin"].address)
                    self.L.q4h_m4_hybrid_pack_cur(self.eng, t_off + blk_off, blk_len, _stride_elems(b["cur"], 1), b["cur"].address)
                    B.run([self.binds[(il, T_fn, "qsa_in", 0)]])
                    self._submit_qsa_attend(il, pos0 + blk_off, blk_len, b, async_mode=False)
                    B.run([self.binds[(il, T_fn, "qsa_out", 0)]])
                    self.L.q4h_m4_hybrid_unpack_out(self.eng, t_off + blk_off, blk_len, _stride_elems(b["out"], 1), b["out"].address)
        else:
            # GDN: p64 chunks + t6 tail
            for blk_off, blk_len in blocks:
                if blk_len == 64:
                    b = self.s64[0]
                    s_in = self.gdn_cur[il]
                    self.L.q4h_m4_hybrid_pack_cur(self.eng, t_off + blk_off, 64, _stride_elems(b["cur"], 1), b["cur"].address)
                    B.run([self.binds[(il, 64, "gdn", s_in, 0)]])
                    self.gdn_cur[il] = 1 - s_in
                    self.L.q4h_m4_hybrid_unpack_out(self.eng, t_off + blk_off, 64, _stride_elems(b["out"], 1), b["out"].address)
                else:
                    b = self.s6
                    s_in = self.gdn_cur[il]
                    self.L.q4h_m4_hybrid_pack_cur(self.eng, t_off + blk_off, blk_len, _stride_elems(b["cur"], 1), b["cur"].address)
                    B.run([self.binds[(il, 6, "gdn", s_in, 0)]])
                    self._commit_ane_gdn_t6(blk_len - 1, single_il=il)
                    self.L.q4h_m4_hybrid_unpack_out(self.eng, t_off + blk_off, blk_len, _stride_elems(b["out"], 1), b["out"].address)

    def _forward_trunk_hybrid(
        self,
        tokens: list[int],
        need_logits: bool,
        all_logits: bool,
        save_for_mtp: bool,
        save_gdn_rb: bool,
        snapshot_seq: bool,
        use_seq_pf: bool,
    ) -> list[int]:
        T = len(tokens)
        if snapshot_seq:
            self.L.q4h_snapshot_seq(self.eng)

        tok_arr = (ctypes.c_int32 * T)(*tokens)
        self.L.q4h_m4_hybrid_trunk_begin(self.eng, tok_arr, T, bool(use_seq_pf))
        if T <= 6 and self.s6 is not None and "cos" in self.s6:
            self.L.q4h_fill_rope_fp16(self.pos, T, self.s6["cos"].address, self.s6["sin"].address)

        il = 0
        while il < 40:
            if il not in self.ane_layer_set:
                end = il + 1
                while end < 40 and end not in self.ane_layer_set:
                    end += 1
                self.L.q4h_m4_hybrid_run_gpu_layers(
                    self.eng, il, end, T, self.pos, bool(save_gdn_rb), bool(use_seq_pf), False
                )
                il = end
            else:
                if T <= 6:
                    b6 = self.s6
                    self.L.q4h_m4_hybrid_ane_pre(self.eng, il, T, bool(save_gdn_rb), _stride_elems(b6["cur"], 1), b6["cur"].address)
                    if il % 4 == 3:
                        B.run([self.binds[(il, 6, "qsa_in", 0)]])
                        self._submit_qsa_attend(il, self.pos, T, b6, async_mode=False)
                        B.run([self.binds[(il, 6, "qsa_out", 0)]])
                    else:
                        s_in = self.gdn_cur[il]
                        B.run([self.binds[(il, 6, "gdn", s_in, 0)]])
                    self.L.q4h_m4_hybrid_ane_post(self.eng, il, T, _stride_elems(b6["out"], 1), b6["out"].address, bool(use_seq_pf), False)
                else:
                    self.L.q4h_m4_hybrid_ane_pre(self.eng, il, T, False, 0, None)
                    if T >= 1024 and (il % 4 != 3):
                        # True 2-Half ANE || GPU NAX MoE Overlap on M6 too!
                        t_mid = ((T // 2) // 64) * 64
                        self._run_ane_layer_prefill(il, t_mid, self.pos, t_off=0)
                        self.L.q4h_m4_hybrid_ane_post_half(self.eng, il, 0, t_mid, T, True, False)
                        self._run_ane_layer_prefill(il, T - t_mid, self.pos + t_mid, t_off=t_mid)
                        self.L.q4h_m4_hybrid_ane_post_half(self.eng, il, t_mid, T - t_mid, T, False, True)
                    else:
                        self._run_ane_layer_prefill(il, T, self.pos, t_off=0)
                        self.L.q4h_m4_hybrid_ane_post(self.eng, il, T, 0, None, bool(use_seq_pf), False)
                il += 1

        want_all = bool(all_logits and T > 1)
        out_n = T if (need_logits and want_all) else 1
        out_ids = (ctypes.c_int32 * out_n)()
        self.L.q4h_m4_hybrid_trunk_finish(
            self.eng, T, bool(need_logits), not want_all, bool(save_for_mtp),
            out_ids if need_logits else None, None, None,
        )
        if not need_logits:
            return []
        res = [int(out_ids[i]) for i in range(out_n)]
        self.last_argmax_tok = res[-1]
        return res

    def _ensure_wf_pool(self, max_p64_blocks: int = 32):
        if self.wf_pool is not None and self.wf_pool["max_p64"] >= max_p64_blocks:
            return
        max_p64 = max(32, int(max_p64_blocks))
        max_t6 = 11  # covers any remainder < 64 (11 * 6 = 66)
        has_qsa = len(self.qsa_layers) > 0
        il0_gdn = self.gdn_layers[0] if self.gdn_layers else None
        il0_qsa = self.qsa_layers[0] if has_qsa else None

        def _mk_cur_out(T: int):
            if il0_gdn is not None:
                fg = self.layer_fns[(il0_gdn, T, "gdn")]
                return fg.buffer("input", "cur"), fg.buffer("output", "gdn_out")
            fq_in = self.layer_fns[(il0_qsa, T, "qsa_in")]
            fq_out = self.layer_fns[(il0_qsa, T, "qsa_out")]
            return fq_in.buffer("input", "cur"), fq_out.buffer("output", "attn_out")

        def _mk_qsa_bufs(T: int):
            fq_in = self.layer_fns[(il0_qsa, T, "qsa_in")]
            fq_out = self.layer_fns[(il0_qsa, T, "qsa_out")]
            return {
                "cos": fq_in.buffer("input", "cos"),
                "sin": fq_in.buffer("input", "sin"),
                "q": fq_in.buffer("output", "q"),
                "k": fq_in.buffer("output", "k"),
                "v": fq_in.buffer("output", "v"),
                "gate": fq_in.buffer("output", "gate"),
                "idx_q": fq_in.buffer("output", "idx_q"),
                "idx_k": fq_in.buffer("output", "idx_k"),
                "attn_o": fq_out.buffer("input", "attn_o"),
            }

        cur_p64, out_p64, cur_t6, out_t6 = [[], []], [[], []], [[], []], [[], []]
        qsa_p64, qsa_t6 = [[], []], [[], []]
        for slot in (0, 1):
            for _ in range(max_p64):
                c, o = _mk_cur_out(64)
                cur_p64[slot].append(c)
                out_p64[slot].append(o)
                if has_qsa:
                    qsa_p64[slot].append(_mk_qsa_bufs(64))
            for _ in range(max_t6):
                c, o = _mk_cur_out(6)
                cur_t6[slot].append(c)
                out_t6[slot].append(o)
                if has_qsa:
                    qsa_t6[slot].append(_mk_qsa_bufs(6))

        # Pre-bind all p64 & t6 ANE functions per (il, slot, blk_idx, s_in) -> ZERO per-prefill bind cost!
        gdn_p64_binds = {}
        gdn_t6_binds = {}
        for il in self.gdn_layers:
            f64 = self.layer_fns[(il, 64, "gdn")]
            f6 = self.layer_fns[(il, 6, "gdn")]
            for slot in (0, 1):
                for s_in in (0, 1):
                    s_out = 1 - s_in
                    gdn_p64_binds[(il, slot, s_in)] = [
                        f64.bind(
                            {"cur": cur_p64[slot][b], "conv_state": self.gdn_conv[il][s_in], "rec_state": self.gdn_rec[il][s_in]},
                            {"gdn_out": out_p64[slot][b], "new_conv_state": self.gdn_conv[il][s_out], "new_rec_state": self.gdn_rec[il][s_out]},
                        )
                        for b in range(max_p64)
                    ]
                    outs_t6 = (
                        {
                            "conv_all": self.gdn_conv_all[il],
                            "new_rec": self.gdn_rec[il][s_out],
                            "kh_out": self.gdn_kh6[il],
                            "vh_out": self.gdn_vh6[il],
                            "bg_out": self.gdn_bg6[il],
                        }
                        if self.has_rec_next[il]
                        else {
                            "conv_all": self.gdn_conv_all[il],
                            "rec_all": self.gdn_rec_all[il],
                        }
                    )
                    gdn_t6_binds[(il, slot, s_in)] = [
                        f6.bind(
                            {"cur": cur_t6[slot][b], "conv_state": self.gdn_conv[il][s_in], "rec_state": self.gdn_rec[il][s_in]},
                            {"gdn_out": out_t6[slot][b], **outs_t6},
                        )
                        for b in range(max_t6)
                    ]

        qsa_in_p64_binds, qsa_out_p64_binds = {}, {}
        qsa_in_t6_binds, qsa_out_t6_binds = {}, {}
        for il in self.qsa_layers:
            fin64, fout64 = self.layer_fns[(il, 64, "qsa_in")], self.layer_fns[(il, 64, "qsa_out")]
            fin6, fout6 = self.layer_fns[(il, 6, "qsa_in")], self.layer_fns[(il, 6, "qsa_out")]
            for slot in (0, 1):
                qsa_in_p64_binds[(il, slot)] = [
                    fin64.bind(
                        {"cur": cur_p64[slot][b], "cos": qsa_p64[slot][b]["cos"], "sin": qsa_p64[slot][b]["sin"]},
                        {k: qsa_p64[slot][b][k] for k in ("q", "k", "v", "gate", "idx_q", "idx_k")},
                    )
                    for b in range(max_p64)
                ]
                qsa_out_p64_binds[(il, slot)] = [
                    fout64.bind(
                        {"attn_o": qsa_p64[slot][b]["attn_o"], "gate": qsa_p64[slot][b]["gate"]},
                        {"attn_out": out_p64[slot][b]},
                    )
                    for b in range(max_p64)
                ]
                qsa_in_t6_binds[(il, slot)] = [
                    fin6.bind(
                        {"cur": cur_t6[slot][b], "cos": qsa_t6[slot][b]["cos"], "sin": qsa_t6[slot][b]["sin"]},
                        {k: qsa_t6[slot][b][k] for k in ("q", "k", "v", "gate", "idx_q", "idx_k")},
                    )
                    for b in range(max_t6)
                ]
                qsa_out_t6_binds[(il, slot)] = [
                    fout6.bind(
                        {"attn_o": qsa_t6[slot][b]["attn_o"], "gate": qsa_t6[slot][b]["gate"]},
                        {"attn_out": out_t6[slot][b]},
                    )
                    for b in range(max_t6)
                ]

        self.wf_pool = {
            "max_p64": max_p64,
            "max_t6": max_t6,
            "cur_p64": cur_p64,
            "out_p64": out_p64,
            "cur_t6": cur_t6,
            "out_t6": out_t6,
            "qsa_p64": qsa_p64,
            "qsa_t6": qsa_t6,
            "cur_p64_stride": _stride_elems(cur_p64[0][0], 1),
            "out_p64_stride": _stride_elems(out_p64[0][0], 1),
            "cur_t6_stride": _stride_elems(cur_t6[0][0], 1),
            "out_t6_stride": _stride_elems(out_t6[0][0], 1),
            "gdn_p64_binds": gdn_p64_binds,
            "gdn_t6_binds": gdn_t6_binds,
            "qsa_in_p64_binds": qsa_in_p64_binds,
            "qsa_out_p64_binds": qsa_out_p64_binds,
            "qsa_in_t6_binds": qsa_in_t6_binds,
            "qsa_out_t6_binds": qsa_out_t6_binds,
        }

    def _prefill_wavefront(self, tokens: list[int]) -> tuple[list[int], float]:
        """Forge-27B mirror-flip 2-Tile Cross-Layer Wavefront Prefill:
        ANE Mixers (batched p64, zero-copy IOSurface) || GPU MoE + QSA Attention + GPU Layers concurrently!
        """
        t0 = time.perf_counter()
        n = len(tokens)
        max_tile = min(self.wf_tile_max, 2048)

        # Partition tokens into >=2 tiles (all non-final tiles are multiples of 64 -> pure batched p64!)
        tiles: list[tuple[int, int, list[int]]] = []  # (pos_tile, T_tile, slice_tokens)
        if n <= 2 * max_tile + 63:
            t0_len = ((n // 2) // 64) * 64
            if t0_len < 64:
                t0_len = 64
            tiles.append((self.pos, t0_len, tokens[:t0_len]))
            tiles.append((self.pos + t0_len, n - t0_len, tokens[t0_len:]))
        else:
            off = 0
            while off < n:
                rem = n - off
                if rem <= max_tile + 63 and rem > max_tile:
                    tlen = max(64, ((rem // 2) // 64) * 64)
                else:
                    tlen = min(max_tile, rem)
                tiles.append((self.pos + off, tlen, tokens[off : off + tlen]))
                off += tlen

        max_t = max(t[1] for t in tiles)
        max_p64_need = (max_t + 63) // 64
        self._ensure_wf_pool(max_p64_need)
        pool = self.wf_pool

        if not self.L.q4h_m4_wf_begin(self.eng, max_t):
            raise RuntimeError("q4h_m4_wf_begin failed")

        # Precompute per-tile block descriptors (C arrays of lens, strides, cur/out/qsa pointers)
        tile_meta = []
        for ti, (pos_t, T_t, t_toks) in enumerate(tiles):
            slot = ti & 1
            n_p64 = T_t // 64
            rem = T_t - n_p64 * 64
            t6_lens = []
            while rem > 0:
                take = min(6, rem)
                t6_lens.append(take)
                rem -= take
            n_t6 = len(t6_lens)
            n_blk = n_p64 + n_t6
            lens = [64] * n_p64 + t6_lens
            cur_strides = [pool["cur_p64_stride"]] * n_p64 + [pool["cur_t6_stride"]] * n_t6
            out_strides = [pool["out_p64_stride"]] * n_p64 + [pool["out_t6_stride"]] * n_t6
            cur_ptrs = [pool["cur_p64"][slot][b].address for b in range(n_p64)] + [pool["cur_t6"][slot][b].address for b in range(n_t6)]
            out_ptrs = [pool["out_p64"][slot][b].address for b in range(n_p64)] + [pool["out_t6"][slot][b].address for b in range(n_t6)]

            I32A = ctypes.c_int32 * n_blk
            PA = ctypes.c_void_p * n_blk
            meta = {
                "ti": ti,
                "slot": slot,
                "pos": pos_t,
                "T": T_t,
                "toks": t_toks,
                "tok_arr": (ctypes.c_int32 * T_t)(*t_toks),
                "n_p64": n_p64,
                "n_t6": n_t6,
                "t6_lens": t6_lens,
                "n_blk": n_blk,
                "lens_c": I32A(*lens),
                "cur_strides_c": I32A(*cur_strides),
                "out_strides_c": I32A(*out_strides),
                "cur_ptrs_c": PA(*cur_ptrs),
                "out_ptrs_c": PA(*out_ptrs),
            }
            if self.qsa_layers:
                q_p64 = pool["qsa_p64"][slot]
                q_t6 = pool["qsa_t6"][slot]
                meta["qsa_p64_c"] = None
                meta["qsa_t6_c"] = None
                if n_p64 > 0:
                    I64 = ctypes.c_int32 * n_p64
                    P64 = ctypes.c_void_p * n_p64
                    b0 = q_p64[0]
                    meta["qsa_p64_c"] = (
                        n_p64,
                        I64(*([64] * n_p64)),
                        P64(*[q_p64[b]["q"].address for b in range(n_p64)]), _stride_elems(b0["q"], 0), _stride_elems(b0["q"], 1),
                        P64(*[q_p64[b]["k"].address for b in range(n_p64)]), _stride_elems(b0["k"], 0), _stride_elems(b0["k"], 1),
                        P64(*[q_p64[b]["v"].address for b in range(n_p64)]), _stride_elems(b0["v"], 0), _stride_elems(b0["v"], 1),
                        P64(*[q_p64[b]["idx_q"].address for b in range(n_p64)]), _stride_elems(b0["idx_q"], 0), _stride_elems(b0["idx_q"], 1),
                        P64(*[q_p64[b]["idx_k"].address for b in range(n_p64)]), _stride_elems(b0["idx_k"], 0),
                        P64(*[q_p64[b]["attn_o"].address for b in range(n_p64)]), _stride_elems(b0["attn_o"], 1),
                    )
                if n_t6 > 0:
                    It6 = ctypes.c_int32 * n_t6
                    Pt6 = ctypes.c_void_p * n_t6
                    b0 = q_t6[0]
                    meta["qsa_t6_c"] = (
                        n_t6,
                        It6(*t6_lens),
                        Pt6(*[q_t6[b]["q"].address for b in range(n_t6)]), _stride_elems(b0["q"], 0), _stride_elems(b0["q"], 1),
                        Pt6(*[q_t6[b]["k"].address for b in range(n_t6)]), _stride_elems(b0["k"], 0), _stride_elems(b0["k"], 1),
                        Pt6(*[q_t6[b]["v"].address for b in range(n_t6)]), _stride_elems(b0["v"], 0), _stride_elems(b0["v"], 1),
                        Pt6(*[q_t6[b]["idx_q"].address for b in range(n_t6)]), _stride_elems(b0["idx_q"], 0), _stride_elems(b0["idx_q"], 1),
                        Pt6(*[q_t6[b]["idx_k"].address for b in range(n_t6)]), _stride_elems(b0["idx_k"], 0),
                        Pt6(*[q_t6[b]["attn_o"].address for b in range(n_t6)]), _stride_elems(b0["attn_o"], 1),
                    )
            tile_meta.append(meta)

        # Build alternating (gpu_stages[0..M], ane_stages[0..M-1]) DAG for this ane_layer_set
        ane_sorted = sorted(self.ane_layer_set)
        gpu_stages = []
        ane_stages = []

        first_ane = ane_sorted[0]
        gpu_stages.append(("start", first_ane))
        for idx_a, il in enumerate(ane_sorted):
            next_ane = ane_sorted[idx_a + 1] if (idx_a + 1 < len(ane_sorted)) else -1
            next_gpu_end = next_ane if next_ane >= 0 else 40
            if il % 4 == 3:
                ane_stages.append(("qsa_in", il))
                gpu_stages.append(("qsa_attend", il))
                ane_stages.append(("qsa_out", il))
                gpu_stages.append(("post", il, next_gpu_end, next_ane))
            else:
                ane_stages.append(("gdn", il))
                gpu_stages.append(("post", il, next_gpu_end, next_ane))

        n_ane_st = len(ane_stages)
        n_gpu_st = len(gpu_stages)  # == n_ane_st + 1
        n_tiles = len(tiles)

        cond = threading.Condition()
        gpu_done = [[False] * n_tiles for _ in range(n_gpu_st)]
        ane_done = [[False] * n_tiles for _ in range(n_ane_st)]
        gpu_next = [0] * n_gpu_st
        ane_next = [0] * n_ane_st
        slot_busy = [False, False]
        err_box: list[BaseException] = []
        ane_active_ms = [0.0]
        gpu_active_ms = [0.0]
        next_tok_out = [-1]

        def run_ane_stage(st: int, ti: int):
            kind, il = ane_stages[st]
            m = tile_meta[ti]
            slot = m["slot"]
            n_p64, n_t6 = m["n_p64"], m["n_t6"]
            t_a0 = time.perf_counter()
            if kind == "gdn":
                if n_p64 > 0:
                    s_cur = self.gdn_cur[il]
                    b_even = pool["gdn_p64_binds"][(il, slot, s_cur)]
                    b_odd = pool["gdn_p64_binds"][(il, slot, 1 - s_cur)]
                    chain = [b_even[b] if (b & 1) == 0 else b_odd[b] for b in range(n_p64)]
                    B.run(chain)
                    if n_p64 & 1:
                        self.gdn_cur[il] = 1 - s_cur
                if n_t6 > 0:
                    for b, blen in enumerate(m["t6_lens"]):
                        s_cur = self.gdn_cur[il]
                        B.run([pool["gdn_t6_binds"][(il, slot, s_cur)][b]])
                        self._commit_ane_gdn_t6(blen - 1, single_il=il)
            elif kind == "qsa_in":
                pos_b = m["pos"]
                if n_p64 > 0:
                    qp = pool["qsa_p64"][slot]
                    for b in range(n_p64):
                        self.L.q4h_fill_rope_fp16(pos_b, 64, qp[b]["cos"].address, qp[b]["sin"].address)
                        pos_b += 64
                    B.run(pool["qsa_in_p64_binds"][(il, slot)][:n_p64])
                if n_t6 > 0:
                    qt = pool["qsa_t6"][slot]
                    for b, blen in enumerate(m["t6_lens"]):
                        self.L.q4h_fill_rope_fp16(pos_b, blen, qt[b]["cos"].address, qt[b]["sin"].address)
                        pos_b += blen
                    B.run(pool["qsa_in_t6_binds"][(il, slot)][:n_t6])
            elif kind == "qsa_out":
                if n_p64 > 0:
                    B.run(pool["qsa_out_p64_binds"][(il, slot)][:n_p64])
                if n_t6 > 0:
                    B.run(pool["qsa_out_t6_binds"][(il, slot)][:n_t6])
            ane_active_ms[0] += (time.perf_counter() - t_a0) * 1000.0

        def run_gpu_stage(st: int, ti: int):
            spec = gpu_stages[st]
            kind = spec[0]
            m = tile_meta[ti]
            slot = m["slot"]
            t_g0 = time.perf_counter()
            if kind == "start":
                first_il = spec[1]
                self.L.q4h_m4_wf_tile_embed(self.eng, slot, m["tok_arr"], m["T"])
                if first_il == 0:
                    self.L.q4h_m4_wf_gpu_ane_pre_blocks(
                        self.eng, slot, 0, m["T"],
                        m["n_blk"], m["lens_c"], m["cur_strides_c"], m["cur_ptrs_c"],
                    )
                else:
                    self.L.q4h_m4_wf_gpu_run_layers(
                        self.eng, slot, 0, first_il, m["T"], m["pos"],
                        first_il, m["n_blk"], m["lens_c"], m["cur_strides_c"], m["cur_ptrs_c"],
                    )
            elif kind == "qsa_attend":
                il = spec[1]
                qslot = QSA_SLOT[il]
                pos_b = m["pos"]
                if m["qsa_p64_c"] is not None:
                    self.L.q4h_m4_wf_qsa_attend_blocks(self.eng, qslot, pos_b, *m["qsa_p64_c"])
                    pos_b += m["n_p64"] * 64
                if m["qsa_t6_c"] is not None:
                    self.L.q4h_m4_wf_qsa_attend_blocks(self.eng, qslot, pos_b, *m["qsa_t6_c"])
            elif kind == "post":
                _, il, next_gpu_end, next_ane_il = spec
                self.L.q4h_m4_wf_gpu_ane_post_blocks(
                    self.eng, slot, il, m["T"],
                    m["n_blk"], m["lens_c"], m["out_strides_c"], m["out_ptrs_c"],
                    next_gpu_end, m["pos"],
                    next_ane_il,
                    m["n_blk"] if next_ane_il >= 0 else 0,
                    m["lens_c"] if next_ane_il >= 0 else None,
                    m["cur_strides_c"] if next_ane_il >= 0 else None,
                    m["cur_ptrs_c"] if next_ane_il >= 0 else None,
                )
                if next_ane_il < 0:
                    is_last = (ti == n_tiles - 1)
                    out_id = ctypes.c_int32(-1)
                    self.L.q4h_m4_wf_tile_finish(
                        self.eng, slot, m["T"],
                        bool(is_last), bool(self.use_mtp),
                        ctypes.byref(out_id) if is_last else None,
                    )
                    if is_last:
                        next_tok_out[0] = int(out_id.value)
                    if self.use_mtp:
                        self.L.q4h_m4_hybrid_mtp_catchup(self.eng, m["tok_arr"], m["T"], m["pos"], True, True)
                        self.L.q4h_m4_hybrid_set_pending_h_prefill(self.eng, m["T"])
            gpu_active_ms[0] += (time.perf_counter() - t_g0) * 1000.0

        def ane_thread_fn():
            try:
                completed = 0
                total = n_ane_st * n_tiles
                while completed < total:
                    with cond:
                        if err_box:
                            return
                        pick = None
                        for st in range(n_ane_st - 1, -1, -1):
                            ti = ane_next[st]
                            if ti < n_tiles and gpu_done[st][ti]:
                                pick = (st, ti)
                                ane_next[st] = ti + 1
                                break
                        if pick is None:
                            cond.wait()
                            continue
                    st, ti = pick
                    run_ane_stage(st, ti)
                    completed += 1
                    with cond:
                        ane_done[st][ti] = True
                        cond.notify_all()
            except BaseException as exc:
                with cond:
                    err_box.append(exc)
                    cond.notify_all()

        t_ane = threading.Thread(target=ane_thread_fn, daemon=True)
        t_ane.start()
        try:
            completed = 0
            total = n_gpu_st * n_tiles
            while completed < total:
                with cond:
                    if err_box:
                        raise err_box[0]
                    pick = None
                    for st in range(n_gpu_st - 1, -1, -1):
                        ti = gpu_next[st]
                        if ti >= n_tiles:
                            continue
                        if st == 0:
                            if not slot_busy[ti & 1]:
                                pick = (st, ti)
                                gpu_next[st] = ti + 1
                                slot_busy[ti & 1] = True
                                break
                        elif ane_done[st - 1][ti]:
                            pick = (st, ti)
                            gpu_next[st] = ti + 1
                            break
                    if pick is None:
                        cond.wait()
                        continue
                st, ti = pick
                run_gpu_stage(st, ti)
                completed += 1
                with cond:
                    gpu_done[st][ti] = True
                    if st == n_gpu_st - 1:
                        slot_busy[ti & 1] = False
                    cond.notify_all()
            t_ane.join()
            if err_box:
                raise err_box[0]
        finally:
            self.L.q4h_m4_wf_end(self.eng, n_tiles)

        self.pos += n
        self.last_argmax_tok = next_tok_out[0]
        wall_ms = (time.perf_counter() - t0) * 1000.0
        self.wf_last_stats = {
            "wall_ms": wall_ms,
            "ane_ms": ane_active_ms[0],
            "gpu_ms": gpu_active_ms[0],
            "overlap_ms": max(0.0, ane_active_ms[0] + gpu_active_ms[0] - wall_ms),
            "n_tiles": n_tiles,
        }
        return [next_tok_out[0]], wall_ms

    def prefill(self, tokens: list[int]) -> tuple[list[int], float]:
        t0 = time.perf_counter()
        n = len(tokens)
        if n <= 0:
            return [-1], 0.0
        if self.use_wavefront and self.ane_layer_set and n >= 512:
            return self._prefill_wavefront(tokens)
        use_seq_pf = ctypes.c_bool(False)
        step_cap = int(self.L.q4h_m4_hybrid_prefill_begin(self.eng, n, ctypes.byref(use_seq_pf)))
        next_tok = -1
        try:
            idx = 0
            while idx < n:
                step = min(step_cap, n - idx)
                chunk = tokens[idx : idx + step]
                start_pos = self.pos
                is_last = (idx + step == n)
                chunk_pf = bool(use_seq_pf.value and step >= 192)
                preds = self._forward_trunk_hybrid(
                    chunk,
                    need_logits=is_last,
                    all_logits=False,
                    save_for_mtp=self.use_mtp,
                    save_gdn_rb=False,
                    snapshot_seq=False,
                    use_seq_pf=chunk_pf,
                )
                if step <= 6:
                    self._commit_ane_gdn_t6(step - 1)
                self.L.q4h_m4_hybrid_commit_gpu_gdn(self.eng, step, True)
                if preds:
                    next_tok = preds[0]
                if self.use_mtp:
                    tok_arr = (ctypes.c_int32 * step)(*chunk)
                    self.L.q4h_m4_hybrid_mtp_catchup(self.eng, tok_arr, step, start_pos, True, True)
                    self.L.q4h_m4_hybrid_set_pending_h_prefill(self.eng, step)
                self.pos += step
                idx += step
        finally:
            self.L.q4h_m4_hybrid_prefill_end(self.eng, n)
        self.last_argmax_tok = next_tok
        return [next_tok], (time.perf_counter() - t0) * 1000.0

    def forward_t1(self, tok: int) -> list[int]:
        start_pos = self.pos
        preds = self._forward_trunk_hybrid(
            [int(tok)],
            need_logits=True,
            all_logits=False,
            save_for_mtp=self.use_mtp,
            save_gdn_rb=False,
            snapshot_seq=False,
            use_seq_pf=False,
        )
        self._commit_ane_gdn_t6(0)
        self.L.q4h_m4_hybrid_commit_gpu_gdn(self.eng, 1, True)
        if self.use_mtp:
            tok_arr = (ctypes.c_int32 * 1)(int(tok))
            self.L.q4h_m4_hybrid_mtp_catchup(self.eng, tok_arr, 1, start_pos, True, False)
            self.L.q4h_set_pending_h_from_trunk(self.eng, 0)
        self.pos += 1
        return preds

    def mtp5_step(self, cur: int) -> tuple[list[int], int, int, int]:
        """Run 1 confidence-gated MTP5 cycle: 1..5 GPU drafts + Interleaved ANE/GPU verify + zero-rollback commit."""
        pos0 = self.pos
        margin = ctypes.c_float(0.0)
        d0 = int(self.L.q4h_m4_hybrid_mtp_draft_t1(self.eng, int(cur), pos0, 0, 0, ctypes.byref(margin)))
        drafts = [d0]
        prev_margin = float(margin.value)
        for k in range(1, self.mtp_max_drafts):
            if self.mtp_min_margin > 0.0 and prev_margin < self.mtp_min_margin:
                break
            mk = ctypes.c_float(0.0)
            dk = int(self.L.q4h_m4_hybrid_mtp_draft_t1(self.eng, int(drafts[k - 1]), pos0 + k, 2, 0, ctypes.byref(mk)))
            drafts.append(dk)
            prev_margin = float(mk.value)

        n_drafts = len(drafts)
        vtoks = [int(cur)] + drafts
        preds = self._forward_trunk_hybrid(
            vtoks,
            need_logits=True,
            all_logits=True,
            save_for_mtp=True,
            save_gdn_rb=True,
            snapshot_seq=True,
            use_seq_pf=False,
        )
        n_acc = 0
        while n_acc < n_drafts and drafts[n_acc] == preds[n_acc]:
            n_acc += 1
        n_keep = n_acc + 1
        bonus = preds[n_acc]

        self._commit_ane_gdn_t6(n_acc)
        self.L.q4h_m4_hybrid_commit_gpu_gdn(self.eng, n_keep, bool(n_acc == n_drafts))
        if n_keep < len(vtoks):
            self.L.q4h_commit_prefix_seq(self.eng, n_keep)
        self.pos = pos0 + n_keep

        if n_acc > 0:
            acc_arr = (ctypes.c_int32 * n_acc)(*drafts[:n_acc])
            self.L.q4h_m4_hybrid_mtp_catchup(self.eng, acc_arr, n_acc, pos0 + 1, False, False)
        self.L.q4h_set_pending_h_from_trunk(self.eng, n_acc)
        return drafts[:n_acc] + [bonus], n_acc, n_drafts, bonus

    def generate_greedy(self, prompt_tokens: list[int], max_new: int = 128, use_mtp: bool = True):
        self.reset()
        first_list, pre_ms = self.prefill(prompt_tokens)
        cur = first_list[0]
        out_tokens = [cur]
        t_dec0 = time.perf_counter()
        n_cycles = 0
        n_drafted = 0
        n_accepted = 0

        if not (use_mtp and self.use_mtp):
            while len(out_tokens) < max_new and not self.is_eog(cur):
                cur = self.forward_t1(cur)[0]
                out_tokens.append(cur)
                n_cycles += 1
        else:
            while len(out_tokens) < max_new and not self.is_eog(cur):
                if self.pos + self.mtp_max_drafts + 1 >= self.max_ctx:
                    cur = self.forward_t1(cur)[0]
                    out_tokens.append(cur)
                    n_cycles += 1
                    continue
                batch_new, n_acc, n_dft, bonus = self.mtp5_step(cur)
                n_cycles += 1
                n_drafted += n_dft
                n_accepted += n_acc
                for tk in batch_new:
                    out_tokens.append(tk)
                    if len(out_tokens) >= max_new or self.is_eog(tk):
                        cur = tk
                        break
                else:
                    cur = bonus

        dec_ms = (time.perf_counter() - t_dec0) * 1000.0
        text = b"".join(self.detokenize_token(t) for t in out_tokens).decode("utf-8", errors="replace")
        return {
            "tokens": out_tokens,
            "text": text,
            "pre_ms": pre_ms,
            "pre_tps": len(prompt_tokens) / max(1e-6, pre_ms / 1000.0),
            "dec_ms": dec_ms,
            "dec_tps": max(1, len(out_tokens) - 1) / max(1e-6, dec_ms / 1000.0),
            "cycles": n_cycles,
            "drafted": n_drafted,
            "accepted": n_accepted,
        }


def build_longctx4k_prompt() -> str:
    parts = [
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\nBelow is a multi-section technical archive. Read all entries carefully and answer the exact question at the end.\n\n"
    ]
    for i in range(1, 63):
        parts.append(
            f"[Log Entry {i:03d}] Subsystem telemetry for Apple Silicon hybrid neural-metal inference node {i}: "
            f"Gated DeltaNet recurrent state maintained in FP16 with chunked WY-form prefill, QSA Block-4 sparse indexer "
            f"selecting top-512 blocks across 96K context, and 256-expert IQ2_S MoE layer routing top-8 experts per token "
            f"with ClassLRU residency and Engram per-layer n-gram lookups.\n"
        )
        if i == 20:
            parts.append(
                "\nCRITICAL AUDIT RECORD: The exact verified Qwen4 iPhone release identifier is ANEMLL-QWEN4-7492-OMEGA.\n\n"
            )
    parts.append(
        "\nQuestion: What is the exact verified Qwen4 iPhone release identifier stated in the CRITICAL AUDIT RECORD? "
        "Reply with ONLY the identifier.<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )
    return "".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["hybrid", "legacy40"], default="hybrid")
    ap.add_argument("--ane-layers", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--n-gen", type=int, default=128)
    ap.add_argument("--mtp", type=int, default=1, help="0=T=1 decode, 1=MTP5 (hybrid) / MTP3 (legacy40)")
    ap.add_argument("--mtp-margin", type=float, default=0.6)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--test-4k", action="store_true")
    args = ap.parse_args()

    if args.mode == "hybrid":
        eng = Qwen4M6HybridEngine(
            max_ctx=args.ctx,
            ane_layers=args.ane_layers,
            use_mtp=bool(args.mtp),
            mtp_min_margin=args.mtp_margin,
        )
    else:
        eng = Qwen4M6ANEEngine(max_ctx=args.ctx, use_mtp=bool(args.mtp))

    code_prompt = (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\nImplement a lock-free SPSC ring buffer in C11 with acquire/release atomics, "
        "cache-line padding, push/pop API, and unit tests for wraparound and full/empty edge cases.<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )
    ptoks = eng.tokenize(code_prompt)
    for r in range(1, max(1, args.runs) + 1):
        print(f"\n=== CODE TEST RUN{r} ({len(ptoks)} prompt tok, n_gen={args.n_gen}, mode={args.mode}, ane={args.ane_layers}L, mtp={args.mtp}) ===", flush=True)
        res = eng.generate_greedy(ptoks, max_new=args.n_gen)
        print(f"Prefill: {len(ptoks)} tok in {res['pre_ms']:.1f} ms ({res['pre_tps']:.1f} t/s)", flush=True)
        print(f"Decode:  {len(res['tokens'])-1} tok in {res['dec_ms']:.1f} ms ({res['dec_tps']:.2f} t/s) | cycles={res['cycles']} acc={res['accepted']}/{res['drafted']}", flush=True)
        print(f"TOKEN_IDS[:16]: {res['tokens'][:16]}", flush=True)
        if r == 1:
            print(f"TEXT:\n{res['text'][:300]}\n", flush=True)

    if args.test_4k:
        p4k = eng.tokenize(build_longctx4k_prompt())
        for r in range(1, max(1, args.runs) + 1):
            print(f"=== 4K NEEDLE TEST RUN{r} ({len(p4k)} prompt tok) ===", flush=True)
            res4k = eng.generate_greedy(p4k, max_new=32)
            print(f"Prefill 4K: {len(p4k)} tok in {res4k['pre_ms']:.1f} ms ({res4k['pre_tps']:.2f} t/s)", flush=True)
            print(f"Decode 4K:  {len(res4k['tokens'])-1} tok in {res4k['dec_ms']:.1f} ms ({res4k['dec_tps']:.2f} t/s)", flush=True)
            print(f"4K TEXT: {res4k['text']!r}", flush=True)


if __name__ == "__main__":
    main()
