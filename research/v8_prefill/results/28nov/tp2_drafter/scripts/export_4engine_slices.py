#!/usr/bin/env python3
"""Export small test .aimodel slices for 4-Engine Concurrent ANE||GPU testing:
  1. ffn_core_5l_F3072.aimodel (5 distinct layers, F_ane=3072 ch = 118 MB)
  2. head_T8_62k.aimodel       (1 single LUT4 lm_head matmul, V=62080 x 5120 = 159 MB)
  3. head_T8_52k.aimodel       (1 single LUT4 lm_head matmul, V=52096 x 5120 = 133 MB)
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from safetensors import safe_open

FORGE_DIR = Path("/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge")
sys.path.insert(0, str(FORGE_DIR / "coreai"))
sys.path.insert(0, str(FORGE_DIR / "coreai/swift_bridge"))

import qwen38_coreai_build as B  # noqa: E402
import coreai_bridge as CB  # noqa: E402

DRAFT_EXPORT = Path("/Users/anemll/Models/dflash2/export/drafter_lut4_gptq_q7_cal")
OUT_DIR = Path("/tmp/tp2_draft_ane_bench")
T = 8
RESID_SCALE = 256.0
LUT_F = {"down": 1 / 64, "default": 1 / 16}
f16 = torch.float16
torch.set_grad_enabled(False)


def qconv(w, name):
    sub = {k.replace(name + "/", "x/"): v for k, v in w.items() if k.startswith(name + "/")}
    return B.QConv(sub, "x")


def export_ffn_core(F_ane: int):
    out = OUT_DIR / f"ffn_core_5l_F{F_ane}.aimodel"
    if out.exists():
        return out
    t0 = time.time()
    w = {}
    with safe_open(DRAFT_EXPORT / "drafter_quant.safetensors", "np") as f:
        for i in range(5):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                base = f"layers.{i}.mlp.{proj}.weight"
                name = f"layers.{i}.mlp.{proj}"
                lut = f.get_tensor(f"{base}.lut").astype(np.float32)
                idx = f.get_tensor(f"{base}.idx")
                sc = f.get_tensor(f"{base}.scale").astype(np.float32)
                if proj == "down_proj":
                    idx = idx[:, :F_ane]
                    sc = sc / RESID_SCALE
                else:
                    idx, sc = idx[:F_ane, :], sc[:F_ane]
                fold = LUT_F["down" if proj == "down_proj" else "default"]
                w[f"{name}/lut"] = (lut * fold).astype(np.float16)
                w[f"{name}/idx"] = np.ascontiguousarray(idx)
                w[f"{name}/scale"] = (sc / fold).astype(np.float16)

    class FfnCoreLayer(nn.Module):
        def __init__(self, i):
            super().__init__()
            p = f"layers.{i}.mlp."
            self.gate = qconv(w, p + "gate_proj")
            self.up = qconv(w, p + "up_proj")
            self.down = qconv(w, p + "down_proj")

        def forward(self, m):
            return self.down(B.silu(self.gate(m), "tanh") * self.up(m))

    class Core(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList(FfnCoreLayer(i) for i in range(5))

    class Ent(nn.Module):
        def __init__(self, core, i):
            super().__init__()
            self.core, self.i = core, i

        def example(self):
            return (torch.zeros(1, 5120, 1, T, dtype=f16),)

        def forward(self, m):
            return self.core.layers[self.i](m)

    B.KNOWN_LUTS.clear()
    core = Core().eval().to(f16)
    entries = [(f"c{i}", Ent(core, i), ["m"], ["y"]) for i in range(5)]
    mb = B.save_program(entries, out)
    print(f"Exported {out.name} ({mb:.1f} MB in {time.time() - t0:.1f}s)", flush=True)
    return out


def export_head_slice(V_ane: int, tag: str):
    out = OUT_DIR / f"head_T8_{tag}.aimodel"
    if out.exists():
        return out
    t0 = time.time()
    rng = np.random.default_rng(42)
    lut = np.linspace(-1.0, 1.0, 16, dtype=np.float16).reshape(16, 1)
    idx = rng.integers(0, 16, size=(V_ane, 5120), dtype=np.uint8)
    sc = np.full((V_ane,), 0.05, dtype=np.float16)

    class HeadPart(nn.Module):
        def __init__(self):
            super().__init__()
            nparts = 4
            step = -(-V_ane // nparts)
            self.parts = nn.ModuleList(
                B.QConv({"h/lut": lut, "h/idx": np.ascontiguousarray(idx[a:min(a + step, V_ane)]),
                         "h/scale": sc[a:min(a + step, V_ane)]}, "h")
                for a in range(0, V_ane, step)
            )

        def example(self):
            return (torch.zeros(1, 5120, 1, T, dtype=f16),)

        def forward(self, x):
            return torch.cat([p(x) for p in self.parts], 1)

    B.KNOWN_LUTS.clear()
    h = HeadPart().eval().to(f16)
    mb = B.save_program([("h8", h, ["x"], ["logits"])], out)
    print(f"Exported {out.name} (V={V_ane}, {mb:.1f} MB in {time.time() - t0:.1f}s)", flush=True)
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    export_ffn_core(3072)
    export_head_slice(62080, "62k")
    export_head_slice(52096, "52k")


if __name__ == "__main__":
    main()
