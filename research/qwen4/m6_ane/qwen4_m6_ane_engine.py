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
import sys
import time
from pathlib import Path

import numpy as np

BRIDGE_DIR = Path(__file__).resolve().parents[3] / "coreai" / "swift_bridge"
sys.path.insert(0, str(BRIDGE_DIR))
import coreai_bridge as B  # noqa: E402

ANE_DIR = Path(os.environ.get("QWEN4_ANE_DIR", "/Volumes/SSD4TB/Qwen4-35B-A3B/ane_m6_int8"))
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
        "q4h_qsa_reset": ([P], None),
        "q4h_qsa_attend": ([P, I, I, I, P, I, I, P, I, I, P, I, I, P, I, I, P, I, P, I], None),
        "q4h_argmax_fp16": ([P, I, I, I, I32P], None),
        "q4h_copy_logits_row_f32": ([P, I, I, I, F32P], None),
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
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--n-gen", type=int, default=64)
    ap.add_argument("--mtp", type=int, default=0, help="0=T=1 decode parity check, 1=MTP3")
    ap.add_argument("--test-4k", action="store_true")
    args = ap.parse_args()

    eng = Qwen4M6ANEEngine(max_ctx=args.ctx, use_mtp=bool(args.mtp))

    code_prompt = (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\nImplement a lock-free SPSC ring buffer in C11 with acquire/release atomics, "
        "cache-line padding, push/pop API, and unit tests for wraparound and full/empty edge cases.<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )
    ptoks = eng.tokenize(code_prompt)
    print(f"\n=== CODE TEST ({len(ptoks)} prompt tok, n_gen={args.n_gen}, mtp={args.mtp}) ===", flush=True)
    res = eng.generate_greedy(ptoks, max_new=args.n_gen, use_mtp3=bool(args.mtp))
    print(f"Prefill: {len(ptoks)} tok in {res['pre_ms']:.1f} ms ({res['pre_tps']:.1f} t/s)", flush=True)
    print(f"Decode:  {len(res['tokens'])-1} tok in {res['dec_ms']:.1f} ms ({res['dec_tps']:.2f} t/s) | cycles={res['cycles']} acc={res['accepted']}/{res['drafted']}", flush=True)
    print(f"TOKEN_IDS[:24]: {res['tokens'][:24]}", flush=True)
    print(f"TEXT:\n{res['text'][:400]}\n", flush=True)

    if args.test_4k:
        p4k = eng.tokenize(build_longctx4k_prompt())
        print(f"=== 4K NEEDLE TEST ({len(p4k)} prompt tok) ===", flush=True)
        res4k = eng.generate_greedy(p4k, max_new=24, use_mtp3=bool(args.mtp))
        print(f"Prefill 4K: {len(p4k)} tok in {res4k['pre_ms']:.1f} ms ({res4k['pre_tps']:.2f} t/s)", flush=True)
        print(f"Decode 4K:  {len(res4k['tokens'])-1} tok in {res4k['dec_ms']:.1f} ms ({res4k['dec_tps']:.2f} t/s)", flush=True)
        print(f"4K TEXT: {res4k['text']!r}", flush=True)


if __name__ == "__main__":
    main()
