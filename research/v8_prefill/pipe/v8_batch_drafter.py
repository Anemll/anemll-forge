"""A3: Batched GPU DFlash2 Drafter (libgpu_drafter_batch.dylib).

Streams the 5-layer 4-bit GPTQ DFlash2 drafter (892 MiB) + shared 4-bit LM head (606 MiB) ONCE on the GPU
across all B = 1..8 active client slots simultaneously, with GPU top-16 extraction and per-slot GPU KV rings.

Replaces B x sequential ANE CoreAIDrafter calls (~13.8 ms x B = 55.3 ms at B=4) with a single batched GPU pass
(~12-16 ms total for B=2..4).
"""
from __future__ import annotations

import ctypes as C_
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

TMAX = 64
HID = 5120
FEAT_DIM = 25600
TOP_K = 16


def _select_t(rows: int) -> int:
    if rows <= 16:
        return 16
    if rows <= 32:
        return 32
    return 64


class V8BatchDrafter:
    """Batched GPU DFlash2 drafter sharing the target's mmap'd 4-bit LM head."""

    def __init__(
        self,
        drafter_gpu_dir: Path,
        lm_head_dir: Path,
        engine_dir: Path,
        emb: np.ndarray,
        pc: torch.Tensor,
        sc: torch.Tensor,
        max_batch: int = 8,
        lmax: int = 98304,
        unrot: Any = None,
        mask_scale: float | None = None,
        log=print,
    ):
        self.log = log
        self.max_batch = int(max_batch)
        self.emb = emb
        self.pc = pc
        self.sc = sc
        self.unrot = unrot

        man = json.loads((Path(drafter_gpu_dir) / "manifest.json").read_text())
        self.mask_id = int(man["mask_token_id"])
        self.mask_emb = np.asarray(emb[self.mask_id], dtype=np.float32)
        if self.unrot is not None:
            self.mask_emb = self.unrot(self.mask_emb).astype(np.float32)
        self.mask_scale = float(
            os.environ.get("V8B_DRAFT_MASK_SCALE", "0.7") if mask_scale is None else mask_scale
        )

        dylib_path = Path(engine_dir) / "libgpu_drafter_batch.dylib"
        metal_path = Path(engine_dir) / "drafter_batch.metal"
        if not dylib_path.is_file():
            raise FileNotFoundError(
                f"{dylib_path} not built yet (build with: zsh {engine_dir}/build_engines.sh drafter)"
            )
        g = C_.CDLL(str(dylib_path))
        g.df_init.restype = C_.c_int32
        g.df_init.argtypes = [C_.c_char_p, C_.c_char_p, C_.c_char_p, C_.c_char_p, C_.c_int32, C_.c_int32]
        g.df_reset_slot.restype = C_.c_int32
        g.df_reset_slot.argtypes = [C_.c_int32]
        g.df_rewind_slot.restype = C_.c_int32
        g.df_rewind_slot.argtypes = [C_.c_int32, C_.c_int32]
        g.df_add_context_batch.restype = C_.c_double
        g.df_add_context_batch.argtypes = [C_.c_int32, C_.POINTER(C_.c_int32), C_.POINTER(C_.c_int32)]
        g.df_propose_batch.restype = C_.c_double
        g.df_propose_batch.argtypes = [C_.c_int32, C_.POINTER(C_.c_int32), C_.POINTER(C_.c_int32), C_.c_float]
        for fn in ("df_ctx_feat_ptr", "df_noise_ptr", "df_hp_ptr", "df_top_vals_ptr", "df_top_ids_ptr"):
            getattr(g, fn).restype = C_.c_void_p
            getattr(g, fn).argtypes = []
        self.g = g

        bp = Path(lm_head_dir) / "lm_head_4b.bin"
        mp = Path(lm_head_dir) / "lm_head_meta.bin"
        hv = g.df_init(
            str(drafter_gpu_dir).encode(),
            str(bp).encode(),
            str(mp).encode(),
            str(metal_path).encode(),
            self.max_batch,
            int(lmax),
        )
        if hv <= 0:
            raise RuntimeError(f"df_init failed ({hv})")
        self.vocab_size = int(hv)

        # Zero-copy numpy views into Swift shared staging buffers
        self._ctx_raw = np.ctypeslib.as_array((C_.c_uint16 * (FEAT_DIM * TMAX)).from_address(g.df_ctx_feat_ptr())).view(
            np.float16
        )
        self._noise_raw = np.ctypeslib.as_array((C_.c_float * (HID * TMAX)).from_address(g.df_noise_ptr()))
        self._hp_raw = np.ctypeslib.as_array((C_.c_float * (TMAX * 256)).from_address(g.df_hp_ptr())).reshape(TMAX, 256)
        self._tvals_raw = np.ctypeslib.as_array((C_.c_float * (TMAX * TOP_K)).from_address(g.df_top_vals_ptr())).reshape(
            TMAX, TOP_K
        )
        self._tids_raw = np.ctypeslib.as_array((C_.c_int32 * (TMAX * TOP_K)).from_address(g.df_top_ids_ptr())).reshape(
            TMAX, TOP_K
        )

        # Per-slot pending context queue: list of (feat_1d_fp16 (25600,), pos_int)
        self._pending: dict[int, list[tuple[np.ndarray, int]]] = {i: [] for i in range(self.max_batch)}
        self.log(
            f"[batch] V8BatchDrafter ready (libgpu_drafter_batch.dylib, 5 layers + GPU LM head V={self.vocab_size}, "
            f"max_slots={self.max_batch}, mask_scale={self.mask_scale})"
        )

    @classmethod
    def try_create(cls, gpu_manifest: Path, engine_dir: Path, engine: Any, max_batch: int = 8, log=print):
        """Auto-detect packed GPU drafter + lm_head in `gpu_manifest.parent` and instantiate if present."""
        if os.environ.get("V8B_GPU_DRAFTER", "1") == "0" or engine.drafter is None:
            return None
        fdir = os.environ.get("V8B_GPU_FAST_DIR", "")
        tdir = Path(fdir) if fdir and (Path(fdir) / "drafter_gpu" / "manifest.json").is_file() else Path(gpu_manifest).parent
        ddir = tdir / "drafter_gpu"
        if not ((ddir / "manifest.json").is_file() and (tdir / "lm_head_4b.bin").is_file()):
            return None
        d = engine.drafter
        lmax = max(getattr(engine.model, "ladder", [98304]))
        return cls(
            ddir,
            tdir,
            engine_dir,
            engine.model.emb,
            d.pc,
            d.sc,
            max_batch=max_batch,
            lmax=lmax,
            unrot=getattr(d, "unrot", None),
            log=log,
        )

    def reset_slot(self, slot_id: int) -> None:
        self._pending[slot_id] = []
        assert self.g.df_reset_slot(int(slot_id)) == 0

    def rewind_slot(self, slot_id: int, keep_pos: int) -> None:
        self._pending[slot_id] = [(f, p) for (f, p) in self._pending[slot_id] if p < keep_pos]
        assert self.g.df_rewind_slot(int(slot_id), int(keep_pos)) == 0

    def queue_context(self, slot_id: int, feats: np.ndarray, positions: Any) -> None:
        """Queue target tap features `(N, 25600)` fp16 at absolute `positions` for `slot_id`."""
        arr = np.asarray(feats, dtype=np.float16)
        if arr.ndim == 1:
            arr = arr[None, :]
        q = self._pending[slot_id]
        for row, p in zip(arr, positions):
            q.append((row, int(p)))
        # Keep only the most recent 2048 rows if a huge prompt was prefilled at once
        if len(q) > 2048:
            del q[:-2048]

    def flush_slots(self, slot_ids: list[int] | None = None) -> float:
        """Flush all pending context rows across `slot_ids` in batched GPU chunks of up to 64 rows."""
        if slot_ids is None:
            slot_ids = list(self._pending.keys())
        all_items: list[tuple[int, np.ndarray, int]] = []
        for sid in slot_ids:
            q = self._pending.get(sid)
            if q:
                for f, p in q:
                    all_items.append((sid, f, p))
                q.clear()
        if not all_items:
            return 0.0

        tot_ms = 0.0
        for i0 in range(0, len(all_items), TMAX):
            chunk = all_items[i0 : i0 + TMAX]
            nr = len(chunk)
            T = _select_t(nr)
            mat = self._ctx_raw[: FEAT_DIM * T].reshape(FEAT_DIM, T)
            sids_c = (C_.c_int32 * nr)()
            pos_c = (C_.c_int32 * nr)()
            for j, (sid, feat, pos) in enumerate(chunk):
                if self.unrot is not None:
                    f32 = self.unrot(feat.astype(np.float32).reshape(-1, HID)).reshape(-1)
                    mat[:, j] = f32.astype(np.float16)
                else:
                    mat[:, j] = feat
                sids_c[j] = sid
                pos_c[j] = pos
            dt = self.g.df_add_context_batch(nr, sids_c, pos_c)
            if dt < 0:
                raise RuntimeError(f"df_add_context_batch(nr={nr}) failed ({dt})")
            tot_ms += dt
        return tot_ms

    def propose_batch(
        self,
        slot_ids: list[int],
        anchors: list[int],
        positions: list[int],
    ) -> list[tuple[list[int], np.ndarray, np.ndarray, np.ndarray]]:
        """Run ONE batched GPU DFlash2 forward + LM head + Top-16 across `slot_ids`.

        Returns per-slot `(drafts_7, cand_7x16_i32, unary_7x16_f32, hp_7x256_f32)`.
        """
        B = len(slot_ids)
        assert 1 <= B <= self.max_batch and B * 8 <= TMAX
        # 1. Flush any pending accepted/prefill context rows across these slots in ONE batched GPU call
        self.flush_slots(slot_ids)

        # 2. Pack [anchor_emb, mask_emb x 7] for all B slots into noiseIn [5120][T] fp32
        T = _select_t(B * 8)
        noise = self._noise_raw[: HID * T].reshape(HID, T)
        for b, anc in enumerate(anchors):
            e = np.asarray(self.emb[int(anc)], dtype=np.float32)
            if self.unrot is not None:
                e = self.unrot(e).astype(np.float32)
            r0 = b * 8
            noise[:, r0] = e
            noise[:, r0 + 1 : r0 + 8] = self.mask_emb[:, None]

        sids_c = (C_.c_int32 * B)(*(int(s) for s in slot_ids))
        p0s_c = (C_.c_int32 * B)(*(int(p) for p in positions))
        dt = self.g.df_propose_batch(B, sids_c, p0s_c, C_.c_float(self.mask_scale))
        if dt < 0:
            raise RuntimeError(f"df_propose_batch(B={B}) failed ({dt})")

        # 3. CPU selector walk per slot using GPU top-16 (cand, unary) + hp (takes < 0.15 ms/slot)
        results: list[tuple[list[int], np.ndarray, np.ndarray, np.ndarray]] = []
        for b, anc in enumerate(anchors):
            r0 = b * 8
            hp = np.array(self._hp_raw[r0 + 1 : r0 + 8], dtype=np.float32)           # (7, 256)
            unary = np.array(self._tvals_raw[b * 7 : (b + 1) * 7], dtype=np.float32)  # (7, 16)
            cand = np.array(self._tids_raw[b * 7 : (b + 1) * 7], dtype=np.int32)      # (7, 16)
            pred = int(anc)
            drafts: list[int] = []
            for i in range(7):
                sc_i = self.sc[torch.as_tensor(cand[i], dtype=torch.int64)].float().numpy()
                pc_p = self.pc[pred].float().numpy()
                s_vec = unary[i] + sc_i @ (pc_p * hp[i])
                pred = int(cand[i, int(np.argmax(s_vec))])
                drafts.append(pred)
            results.append((drafts, cand, unary, hp))
        return results
