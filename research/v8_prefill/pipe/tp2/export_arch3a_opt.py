"""Export Arch 3A optimization test artifacts (real Qwen3.8-27B V8 L0..L3):
  1. tp0_ffn_L00-03_T8_T16.aimodel: shared-weight Core AI package with BOTH T=8 and T=16 entries (8192 ch)
  2. tp0_ffn6k_L00-03_T8.aimodel:   6144-ch Core AI half-FFN (6 Hadamard blocks) for ANE||GPU co-execution probe
  3. ref_T16/:  FP32 references for T=16 L0..L3 mixers (verifies T=16 Metal 4.1 kernels)
  4. ref_p64/:  FP32 reference for L3 attention at p0=64 (72 tokens total: 64 history + 8 verify, verifies multi-tile INT8 KV)
Reuses gpu_tp0/, gpu_tp1/, and tp1_ffn_L00-03.aimodel already exported in BASE_DIR.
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

V02 = "/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v02"
PIPE = str(Path(__file__).resolve().parents[1])
V8DIR = str(Path(__file__).resolve().parents[2] / "v8")
sys.path[:0] = [V02 + "/coreai", V02 + "/scripts", PIPE, V8DIR]

os.environ.setdefault("EXPORT_DIR", os.path.expanduser("~/Models/vq27b/export/release_vq3pA_mixh_s600_k1_mat"))
os.environ.setdefault("MODEL", "/Volumes/SSD4TB/Qwen3.8-27B")
os.environ.setdefault("MLP_SILU", "tanh")

import qwen38_coreai_build as B  # noqa: E402
import qwen38_ane_model as M  # noqa: E402
import ref_layers as REF  # noqa: E402

HID = 5120
INTER = 17408


def sub_qconv(W: dict, key: str, rows=None, cols=None) -> nn.Module:
    lut, idx = W[f"{key}/lut"], W[f"{key}/idx"]
    cd = lut.shape[1]
    d = {f"{key}/lut": lut}
    if rows is not None:
        d[f"{key}/idx"] = np.ascontiguousarray(idx[rows[0] // cd : rows[1] // cd])
        if f"{key}/scale" in W:
            d[f"{key}/scale"] = np.ascontiguousarray(W[f"{key}/scale"].reshape(-1)[rows[0] : rows[1]])
    else:
        d[f"{key}/idx"] = np.ascontiguousarray(idx[:, cols[0] : cols[1]])
        if f"{key}/scale" in W:
            d[f"{key}/scale"] = W[f"{key}/scale"]
    return B.QConv(d, key)


class HalfFFN(nn.Module):
    def __init__(self, W: dict, layer_idx: int, b0: int, b1: int, T_val: int):
        super().__init__()
        self.i = layer_idx
        self.T = T_val
        self.register_buffer(
            "ln2",
            torch.from_numpy((1.0 + W[f"{layer_idx}/post_attention_layernorm.weight"]).astype(np.float16)).view(1, HID, 1, 1),
        )
        r_in, r_mid = B.mlp_rotation(W, layer_idx)
        self.rin = B.Hadamard(HID, r_in) if r_in is not None else nn.Identity()
        if r_mid is not None:
            full_mid = B.Hadamard(INTER, r_mid)
            w_sub = full_mid.conv.weight[b0:b1].clone()
            conv = nn.Conv2d(b1 - b0, b1 - b0, 1, groups=(b1 - b0) // 1024, bias=False)
            conv.weight = nn.Parameter(w_sub, requires_grad=False)
            self.rmid = conv
        else:
            self.rmid = nn.Identity()
        k = lambda m: f"{layer_idx}/mlp.{m}_proj.weight"
        self.g = sub_qconv(W, k("gate"), rows=(b0, b1))
        self.u = sub_qconv(W, k("up"), rows=(b0, b1))
        self.d = sub_qconv(W, k("down"), cols=(b0, b1))

    def example(self):
        return (torch.randn(1, HID, 1, self.T, dtype=torch.float16) * 0.3,)

    def forward(self, x):
        h = B.rms_hidden(x, self.ln2)
        h = self.rin(h)
        a = self.rmid(B.silu(self.g(h), B.MLP_SILU) * self.u(h))
        return self.d(a)


class WrapT(nn.Module):
    """Wraps an existing HalfFFN module to trace with a second T while sharing exact weight tensors."""

    def __init__(self, mod: HalfFFN, T_val: int):
        super().__init__()
        self.mod = mod
        self.T = T_val

    def example(self):
        return (torch.randn(1, HID, 1, self.T, dtype=torch.float16) * 0.3,)

    def forward(self, x):
        return self.mod(x)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    ref16 = out / "ref_T16"
    ref64 = out / "ref_p64"
    ref16.mkdir(exist_ok=True)
    ref64.mkdir(exist_ok=True)

    t0 = time.time()
    ck = M.Checkpoint()
    lt = M.cfg()["layer_types"]

    # T=16 dense input
    rng16 = np.random.default_rng(123)
    x16_nt = (rng16.standard_normal((16, HID)) * 0.5).astype(np.float16)
    np.ascontiguousarray(x16_nt.T, np.float16).tofile(ref16 / "x0.f16")
    x_ref16 = torch.from_numpy(x16_nt.astype(np.float32))

    # p0=64 multi-tile L3 attention test: 72 tokens (64 history + 8 verify)
    rng64 = np.random.default_rng(777)
    x72_nt = (rng64.standard_normal((72, HID)) * 0.5).astype(np.float16)
    # Save 9 blocks of [HID, 8] fp16
    for blk in range(9):
        np.ascontiguousarray(x72_nt[blk * 8 : (blk + 1) * 8].T, np.float16).tofile(ref64 / f"x_blk{blk}.f16")

    entries_t8_t16 = []
    entries_6k = []
    B.KNOWN_LUTS.clear()

    for i in range(4):
        kind = "gdn" if lt[i] == "linear_attention" else "attn"
        print(f"=== Opt export Layer {i} ({kind}) ===", flush=True)
        W = B.layer_arrays(ck, i)
        m_in, m_out = W.get(f"{i}/mix.rotation", [-1, -1])
        r_in, r_mid = W.get(f"{i}/mlp.rotation", [-1, -1])

        # T=16 FP32 ref (mixer + FFN)
        with torch.no_grad():
            h1 = REF.rms(x_ref16, 1.0 + REF.t(W[f"{i}/input_layernorm.weight"]))
            mix_d = REF.gdn(W, i, h1, m_in, m_out) if kind == "gdn" else REF.attn(W, i, h1, m_in, m_out)
            x_mid = x_ref16 + mix_d
            h2 = REF.rot(REF.rms(x_mid, 1.0 + REF.t(W[f"{i}/post_attention_layernorm.weight"])), r_in)
            a2 = REF.rot(REF.silu(REF.proj(W, f"{i}/mlp.gate_proj.weight", h2)) * REF.proj(W, f"{i}/mlp.up_proj.weight", h2), r_mid)
            ffn_d = REF.proj(W, f"{i}/mlp.down_proj.weight", a2)
            x_ref16 = x_mid + ffn_d
        np.ascontiguousarray(mix_d.numpy().T, np.float32).tofile(ref16 / f"mix_delta_L{i}.f32")
        np.ascontiguousarray(x_mid.numpy().T, np.float32).tofile(ref16 / f"after_mix_L{i}.f32")
        np.ascontiguousarray(x_ref16.numpy().T, np.float32).tofile(ref16 / f"after_layer_L{i}.f32")

        # p0=64 multi-tile L3 attention FP32 reference (on all 72 tokens; save last 8 rows [64:72])
        if i == 3:
            with torch.no_grad():
                x72_f = torch.from_numpy(x72_nt.astype(np.float32))
                h72 = REF.rms(x72_f, 1.0 + REF.t(W[f"{i}/input_layernorm.weight"]))
                mix72 = REF.attn(W, i, h72, m_in, m_out)
            np.ascontiguousarray(mix72[64:72].numpy().T, np.float32).tofile(ref64 / "mix_delta_L3_p64.f32")
            print("  saved ref_p64/mix_delta_L3_p64.f32 (72 tokens -> last 8 rows)", flush=True)

        # Shared-weight T=8 + T=16 Core AI half-FFN (8192 ch)
        m8 = HalfFFN(W, i, 0, 8192, 8).eval().to(torch.float16)
        m16 = WrapT(m8, 16).eval()
        entries_t8_t16.append((f"ffn_L{i}_T8", m8, ["x"], ["y"]))
        entries_t8_t16.append((f"ffn_L{i}_T16", m16, ["x"], ["y"]))

        # 6144-ch Core AI half-FFN (T=8) for ANE||GPU co-execution probe
        m6k = HalfFFN(W, i, 0, 6144, 8).eval().to(torch.float16)
        entries_6k.append((f"ffn_L{i}", m6k, ["x"], ["y"]))

        del W
        gc.collect()

    mb_shared = B.save_program(entries_t8_t16, out / "tp0_ffn_L00-03_T8_T16.aimodel")
    mb_6k = B.save_program(entries_6k, out / "tp0_ffn6k_L00-03_T8.aimodel")
    print(f"Saved tp0_ffn_L00-03_T8_T16.aimodel ({mb_shared:.1f} MB) and tp0_ffn6k_L00-03_T8.aimodel ({mb_6k:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
