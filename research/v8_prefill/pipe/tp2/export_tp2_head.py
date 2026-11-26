"""Export TP2 vocab-split LM head artifacts (runs on m6b, zero RAM on m6):
  1. Final RMSNorm weights + scalar LUT4 lm_head [0:124160] (half vocab = 124,160 rows, Rank 0; Rank 1 is symmetric).
  2. Core AI ANE packages (shared T=8 + T=16 weights, mode 2 bonded):
       - head_tp0_half.aimodel   : full half-vocab [0:124160] (4 parts x 31,040)
       - head_tp0_ane64k.aimodel : hybrid ANE slice [0:64000]  (2 parts x 32,000)
  3. Metal 4.1 GPU tiled 4-bit scalar LUT4 weights for [0:124160]:
       - lm_head_tp0.idx4t  ([1940, 80, 128, 4] uint32 = 303.1 MiB; offset 1000*80*128*16 for [64000:124160]!)
       - lm_head_tp0.lut    ([16] fp16)
       - lm_head_tp0.scale  ([124160] fp16)
       - final_norm.f32     ([5120] fp32)
  4. Real-scale FP32 reference logits + argmax for T=8 and T=16 parity verification.
"""
from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file

V02 = "/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v02"
sys.path[:0] = [V02 + "/coreai", V02 + "/scripts"]

os.environ.setdefault("EXPORT_DIR", os.path.expanduser("~/tp2/src_sa"))
os.environ.setdefault("MODEL", os.path.expanduser("~/tp2/src_model"))

import qwen38_coreai_build as B  # noqa: E402
import qwen38_ane_model as M  # noqa: E402

HID = 5120
VOCAB = 248320
V_HALF = VOCAB // 2  # 124160 (= 1940 * 64)
V_ANE_HYB = 64000    # 1000 * 64 (ANE slice); GPU slice = [64000:124160] = 60160 (= 940 * 64)


class SliceHead(nn.Module):
    """Final RMSNorm + scalar LUT4 lm_head slice [v0:v1] in `parts` QConv parts: x (1, H, 1, T) -> (T, v1-v0)."""

    def __init__(self, normw_f16: torch.Tensor, lut: np.ndarray, idx: np.ndarray, scale: np.ndarray,
                 v0: int, v1: int, T: int, parts: int):
        super().__init__()
        self.T = T
        self.register_buffer("normw", normw_f16.view(1, HID, 1, 1).clone())
        step = -(-(v1 - v0) // parts)
        mods = []
        for a in range(v0, v1, step):
            b = min(a + step, v1)
            W = {"h/lut": lut, "h/idx": np.ascontiguousarray(idx[a:b]), "h/scale": np.ascontiguousarray(scale[a:b])}
            mods.append(B.QConv(W, "h"))
        self.parts = nn.ModuleList(mods)

    def example(self):
        return (torch.randn(1, HID, 1, self.T, dtype=torch.float16) * 0.5,)

    def forward(self, x):
        h = B.rms_hidden(x, self.normw)
        return torch.cat([p(h).reshape(-1, self.T).transpose(0, 1) for p in self.parts], 1)


class WrapHeadT(nn.Module):
    def __init__(self, mod: SliceHead, T: int):
        super().__init__()
        self.mod = mod
        self.T = T

    def example(self):
        return (torch.randn(1, HID, 1, self.T, dtype=torch.float16) * 0.5,)

    def forward(self, x):
        h = B.rms_hidden(x, self.mod.normw)
        return torch.cat([p(h).reshape(-1, self.T).transpose(0, 1) for p in self.mod.parts], 1)


def pack_lut4_scalar_tiled(idx: np.ndarray, out_path: Path):
    """Pack [V, K] uint8 (0..15) into Metal 4.1 uint4 tiled layout [V/64, K/64, 128, 4] uint32.
    Each thread (tid = lq*32 + lr) owns 16 k-values (lq*16..+15) x 2 rows (2*lr, 2*lr+1) = 16 packed bytes = uint4."""
    V, K = idx.shape
    assert V % 64 == 0 and K % 64 == 0, (V, K)
    nTG, nK = V // 64, K // 64
    # Process in chunks of 100 TGs to keep peak RAM tiny (<200 MB!)
    with open(out_path, "wb") as f:
        for tg0 in range(0, nTG, 100):
            tg1 = min(tg0 + 100, nTG)
            c = np.ascontiguousarray(idx[tg0 * 64 : tg1 * 64], np.uint8)
            c = c.reshape(tg1 - tg0, 32, 2, nK, 4, 16)
            packed = (c[:, :, 0] & 0x0F) | ((c[:, :, 1] & 0x0F) << 4)  # [B, 32, nK, 4, 16] uint8
            tiled = np.ascontiguousarray(packed.transpose(0, 2, 3, 1, 4))  # [B, nK, 4, 32, 16] uint8
            f.write(tiled.tobytes())


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.set_num_threads(8)
    ck = M.Checkpoint()
    normw = (1.0 + ck.get("model.language_model.norm.weight").float()).numpy().astype(np.float32)
    normw_f16 = torch.from_numpy(normw.astype(np.float16))
    normw.tofile(out / "final_norm.f32")

    print("Loading lm_head.safetensors...", flush=True)
    t = load_file(M.EXPORT_DIR / "lm_head.safetensors")
    lut = np.ascontiguousarray(t["lm_head.lut"].numpy(), np.float16)    # [16, 1]
    idx = np.ascontiguousarray(t["lm_head.idx"].numpy(), np.uint8)      # [248320, 5120]
    scale = np.ascontiguousarray(t["lm_head.scale"].numpy().reshape(-1), np.float16)  # [248320]
    del t
    gc.collect()

    # 1. Pack Metal 4.1 GPU tiled weights for half-vocab [0:V_HALF]
    print(f"Packing GPU tiled scalar LUT4 [0:{V_HALF}]...", flush=True)
    lut.reshape(-1).tofile(out / "lm_head_tp0.lut")
    scale[:V_HALF].tofile(out / "lm_head_tp0.scale")
    pack_lut4_scalar_tiled(idx[:V_HALF], out / "lm_head_tp0.idx4t")

    # 2. Compute exact FP32 reference for T=8 and T=16 using realistic hidden states (with outlier channels)
    rng = np.random.default_rng(20261126)
    x16 = (rng.standard_normal((HID, 16)).astype(np.float32) * 0.8)
    x16[17, :] *= 12.0   # realistic residual-stream outlier channels
    x16[1029, :] *= -9.0
    x16_f16 = x16.astype(np.float16)
    np.ascontiguousarray(x16_f16[:, :8]).tofile(out / "x_T8.f16")
    np.ascontiguousarray(x16_f16).tofile(out / "x_T16.f16")

    # Reference quantized matmul: h = rms(x) * normw, logits = (deq(W) @ h) * scale
    lut_f32 = lut.reshape(-1).astype(np.float32)
    for T in (8, 16):
        xt = x16_f16[:, :T].astype(np.float32)  # [H, T]
        inv = 1.0 / np.sqrt(np.mean(xt * xt, axis=0, keepdims=True) + 1e-6)
        ht = (xt * inv) * normw[:, None]  # [H, T]
        logits = np.empty((T, V_HALF), np.float32)
        for a in range(0, V_HALF, 4096):
            b = min(a + 4096, V_HALF)
            w_sub = lut_f32[idx[a:b]] * scale[a:b, None].astype(np.float32)  # [B, H]
            logits[:, a:b] = (w_sub @ ht).T
        np.ascontiguousarray(logits, np.float32).tofile(out / f"ref_logits_tp0_T{T}.f32")
        amax = np.argmax(logits, axis=1).astype(np.int32)
        amax.tofile(out / f"ref_argmax_tp0_T{T}.i32")
        print(f"  ref T={T}: argmax={amax.tolist()} max_logit={logits.max(axis=1).round(2).tolist()}", flush=True)

    # 3. Export Core AI ANE half-vocab [0:V_HALF] and hybrid slice [0:V_ANE_HYB] (shared T=8 + T=16!)
    B.KNOWN_LUTS.clear()
    print(f"Exporting Core AI head_tp0_half [0:{V_HALF}] (T=8 + T=16 shared)...", flush=True)
    m_half = SliceHead(normw_f16, lut, idx, scale, 0, V_HALF, 8, parts=4).eval().to(torch.float16)
    m_half_16 = WrapHeadT(m_half, 16).eval()
    mb_half = B.save_program([("head_T8", m_half, ["x"], ["logits"]), ("head_T16", m_half_16, ["x"], ["logits"])],
                             out / "head_tp0_half.aimodel")
    del m_half, m_half_16
    gc.collect()

    B.KNOWN_LUTS.clear()
    print(f"Exporting Core AI head_tp0_ane64k [0:{V_ANE_HYB}] (T=8 + T=16 shared)...", flush=True)
    m_hyb = SliceHead(normw_f16, lut, idx, scale, 0, V_ANE_HYB, 8, parts=2).eval().to(torch.float16)
    m_hyb_16 = WrapHeadT(m_hyb, 16).eval()
    mb_hyb = B.save_program([("head_T8", m_hyb, ["x"], ["logits"]), ("head_T16", m_hyb_16, ["x"], ["logits"])],
                            out / "head_tp0_ane64k.aimodel")
    del m_hyb, m_hyb_16
    gc.collect()

    print(f"DONE in {time.time()-t0:.1f}s: head_half={mb_half:.1f}MB, head_ane64k={mb_hyb:.1f}MB", flush=True)


if __name__ == "__main__":
    main()
