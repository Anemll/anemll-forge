"""Export 4 real Qwen3.8-27B V8 layers (L0..L3: 3 GDN + 1 Full Attention) for Arch 3A TP2:
  - FP32 ground-truth references via ref_layers.py (T=8 channel-major [5120, 8])
  - Core AI T=8 bonded half-FFN packages (tp0: [0:8192], tp1: [8192:17408]) using exact V8 VQ3 2x64+pcs weights
  - GPU-native packed TP2 half-mixer weights (gpu_tp0/, gpu_tp1/) using exact V8 vector 2x16+pcs + rank-64 low-rank + INT8 KV proj

Usage:
  EXPORT_DIR=~/Models/vq27b/export/release_vq3pA_mixh_s600_k1_mat \
  MODEL=/Volumes/SSD4TB/Qwen3.8-27B \
  /Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python \
  export_arch3a_4l.py <OUT_DIR>
"""
from __future__ import annotations

import gc
import json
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

T = 8
HID = 5120
INTER = 17408
TP_FFN_BOUNDS = [(0, 8192), (8192, 17408)]  # 8 blocks vs 9 blocks of 1024


def sub_qconv(W: dict, key: str, rows: tuple[int, int] | None = None, cols: tuple[int, int] | None = None) -> nn.Module:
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
    """TP2 half-FFN without residual add: x (1, 5120, 1, T) -> y_r (1, 5120, 1, T)."""

    def __init__(self, W: dict, layer_idx: int, b0: int, b1: int):
        super().__init__()
        self.i = layer_idx
        self.T = T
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
        return (torch.randn(1, HID, 1, T, dtype=torch.float16) * 0.3,)

    def forward(self, x):
        h = B.rms_hidden(x, self.ln2)
        h = self.rin(h)
        a = self.rmid(B.silu(self.g(h), B.MLP_SILU) * self.u(h))
        return self.d(a)


def pack_vq2x16(idx: np.ndarray, lut: np.ndarray, scale: np.ndarray, lr_a: np.ndarray, lr_b: np.ndarray, out_dir: Path, prefix: str) -> dict:
    """Pack 4-bit vector 2x16 indices: [R_pairs, K] uint8 (values 0..15) -> [R_pairs, K//2] uint8 (lo=even k, hi=odd k)."""
    assert lut.shape == (16, 2), lut.shape
    rp, K = idx.shape
    assert K % 2 == 0
    idx_u8 = np.ascontiguousarray(idx, np.uint8)
    packed = (idx_u8[:, 0::2] & 0x0F) | ((idx_u8[:, 1::2] & 0x0F) << 4)
    np.ascontiguousarray(packed, np.uint8).tofile(out_dir / f"{prefix}.idx4")
    np.ascontiguousarray(lut, np.float16).tofile(out_dir / f"{prefix}.lut")
    np.ascontiguousarray(scale.reshape(-1), np.float16).tofile(out_dir / f"{prefix}.scale")
    np.ascontiguousarray(lr_a, np.float16).tofile(out_dir / f"{prefix}.lra")
    np.ascontiguousarray(lr_b, np.float16).tofile(out_dir / f"{prefix}.lrb")
    return {
        "idx": f"{prefix}.idx4",
        "lut": f"{prefix}.lut",
        "scale": f"{prefix}.scale",
        "lra": f"{prefix}.lra",
        "lrb": f"{prefix}.lrb",
        "cout": int(rp * 2),
        "cin": int(K),
        "rank": int(lr_a.shape[1]),
    }


def save_i8(w8: np.ndarray, sc: np.ndarray, lr_a: np.ndarray, lr_b: np.ndarray, out_dir: Path, prefix: str) -> dict:
    np.ascontiguousarray(w8, np.int8).tofile(out_dir / f"{prefix}.i8")
    np.ascontiguousarray(sc.reshape(-1), np.float16).tofile(out_dir / f"{prefix}.scale")
    np.ascontiguousarray(lr_a, np.float16).tofile(out_dir / f"{prefix}.lra")
    np.ascontiguousarray(lr_b, np.float16).tofile(out_dir / f"{prefix}.lrb")
    return {
        "w8": f"{prefix}.i8",
        "scale": f"{prefix}.scale",
        "lra": f"{prefix}.lra",
        "lrb": f"{prefix}.lrb",
        "cout": int(w8.shape[0]),
        "cin": int(w8.shape[1]),
        "rank": int(lr_a.shape[1]),
    }


def export_gpu_mixer_rank(W: dict, i: int, kind: str, rank: int, out_dir: Path) -> dict:
    w32 = lambda nm, a: (np.ascontiguousarray(a, np.float32).tofile(out_dir / nm), nm)[1]
    w16 = lambda nm, a: (np.ascontiguousarray(a, np.float16).tofile(out_dir / nm), nm)[1]
    L: dict = {
        "i": i,
        "kind": kind,
        "ln1": w32(f"L{i}_ln1.f32", 1.0 + W[f"{i}/input_layernorm.weight"]),
        "vq": {},
        "i8": {},
    }
    m_in, m_out = [int(v) for v in W.get(f"{i}/mix.rotation", [-1, -1])]
    assert m_in >= 0 and m_out >= 0
    L["rot_in"] = w32(f"L{i}_rot_in.f32", np.random.default_rng(m_in).choice([-1.0, 1.0], HID))
    s_out = np.random.default_rng(m_out).choice([-1.0, 1.0], 6144)
    c0, c1 = (0, 3072) if rank == 0 else (3072, 6144)
    L["rot_out"] = w32(f"L{i}_rot_out.f32", s_out[c0:c1])

    if kind == "gdn":
        p = f"{i}/linear_attn."
        # qkv rows: Q[0..2048), K[2048..4096), V[4096..10240)
        if rank == 0:
            q_sl, k_sl, v_sl = slice(0, 1024), slice(2048, 3072), slice(4096, 7168)
            qp_sl, kp_sl, vp_sl = slice(0, 512), slice(1024, 1536), slice(2048, 3584)
            z_sl, zp_sl = slice(0, 3072), slice(0, 1536)
            h_sl = slice(0, 24)
        else:
            q_sl, k_sl, v_sl = slice(1024, 2048), slice(3072, 4096), slice(7168, 10240)
            qp_sl, kp_sl, vp_sl = slice(512, 1024), slice(1536, 2048), slice(3584, 5120)
            z_sl, zp_sl = slice(3072, 6144), slice(1536, 3072)
            h_sl = slice(24, 48)

        kq = p + "in_proj_qkv.weight"
        idx_qkv = np.concatenate([W[kq + "/idx"][qp_sl], W[kq + "/idx"][kp_sl], W[kq + "/idx"][vp_sl]], axis=0)
        sc_qkv = np.concatenate([W[kq + "/scale"][q_sl], W[kq + "/scale"][k_sl], W[kq + "/scale"][v_sl]], axis=0)
        lra_qkv = np.concatenate([W[kq + "/lr_a"][q_sl], W[kq + "/lr_a"][k_sl], W[kq + "/lr_a"][v_sl]], axis=0)
        L["vq"]["qkv"] = pack_vq2x16(idx_qkv, W[kq + "/lut"], sc_qkv, lra_qkv, W[kq + "/lr_b"], out_dir, f"L{i}_qkv")

        kz = p + "in_proj_z.weight"
        L["vq"]["z"] = pack_vq2x16(
            W[kz + "/idx"][zp_sl], W[kz + "/lut"], W[kz + "/scale"][z_sl], W[kz + "/lr_a"][z_sl], W[kz + "/lr_b"], out_dir, f"L{i}_z"
        )

        ko = p + "out_proj.weight"
        L["vq"]["out"] = pack_vq2x16(
            W[ko + "/idx"][:, c0:c1], W[ko + "/lut"], W[ko + "/scale"], W[ko + "/lr_a"], W[ko + "/lr_b"][:, c0:c1], out_dir, f"L{i}_out"
        )

        # ab: [64, 5120] fp16 (0..23 = b, 32..55 = a; padded to 64 for 8x8 tiles)
        ab = np.zeros((64, HID), np.float32)
        ab[0:24] = W[p + "in_proj_b.weight"][h_sl]
        ab[32:56] = W[p + "in_proj_a.weight"][h_sl]
        L["ab"] = w16(f"L{i}_ab.f16", ab)

        cw_full = W[p + "conv1d.weight"][:, 0].T  # [4, 10240]
        cw = np.concatenate([cw_full[:, q_sl], cw_full[:, k_sl], cw_full[:, v_sl]], axis=1)  # [4, 5120]
        L["conv_w"] = w32(f"L{i}_convw.f32", cw)
        L["neg_a"] = w32(f"L{i}_nega.f32", -np.exp(W[p + "A_log"][h_sl]))
        L["dt"] = w32(f"L{i}_dt.f32", W[p + "dt_bias"][h_sl])
        L["normw"] = w32(f"L{i}_normw.f32", W[p + "norm.weight"])
    else:
        p = f"{i}/self_attn."
        if rank == 0:
            q_sl, qp_sl = slice(0, 6144), slice(0, 3072)
            kv_sl = slice(0, 512)
        else:
            q_sl, qp_sl = slice(6144, 12288), slice(3072, 6144)
            kv_sl = slice(512, 1024)

        kq = p + "q_proj.weight"
        L["vq"]["q"] = pack_vq2x16(
            W[kq + "/idx"][qp_sl], W[kq + "/lut"], W[kq + "/scale"][q_sl], W[kq + "/lr_a"][q_sl], W[kq + "/lr_b"], out_dir, f"L{i}_q"
        )
        for nm in ("k", "v"):
            kn = p + f"{nm}_proj.weight"
            L["i8"][nm] = save_i8(
                W[kn + "/int8"][kv_sl], W[kn + "/scale"][kv_sl], W[kn + "/lr_a"][kv_sl], W[kn + "/lr_b"], out_dir, f"L{i}_{nm}"
            )
        ko = p + "o_proj.weight"
        L["vq"]["o"] = pack_vq2x16(
            W[ko + "/idx"][:, c0:c1], W[ko + "/lut"], W[ko + "/scale"], W[ko + "/lr_a"], W[ko + "/lr_b"][:, c0:c1], out_dir, f"L{i}_o"
        )
        L["qn"] = w32(f"L{i}_qn.f32", 1.0 + W[p + "q_norm.weight"])
        L["kn"] = w32(f"L{i}_kn.f32", 1.0 + W[p + "k_norm.weight"])
    return L


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    ref_dir = out / "ref"
    ref_dir.mkdir(exist_ok=True)
    gdirs = [out / "gpu_tp0", out / "gpu_tp1"]
    for d in gdirs:
        d.mkdir(exist_ok=True)

    t0 = time.time()
    ck = M.Checkpoint()
    cfg = M.cfg()
    lt = cfg["layer_types"]

    # Deterministic dense hidden input x0 [T, HID] (scale ~0.5, typical Qwen3.8-27B hidden RMS)
    rng = np.random.default_rng(42)
    x0_nt = (rng.standard_normal((T, HID)) * 0.5).astype(np.float16)
    # Channel-major [HID, T] fp16 for GPU/ANE
    np.ascontiguousarray(x0_nt.T, np.float16).tofile(ref_dir / "x0.f16")

    x_ref = torch.from_numpy(x0_nt.astype(np.float32))
    ffn_entries: list[list[tuple]] = [[], []]
    gpu_layers: list[list[dict]] = [[], []]

    for i in range(4):
        kind = "gdn" if lt[i] == "linear_attention" else "attn"
        print(f"=== Exporting real Layer {i} ({kind}) ===", flush=True)
        W = B.layer_arrays(ck, i)

        # 1. FP32 reference for mixer and FFN separately
        m_in, m_out = W.get(f"{i}/mix.rotation", [-1, -1])
        r_in, r_mid = W.get(f"{i}/mlp.rotation", [-1, -1])
        with torch.no_grad():
            h1 = REF.rms(x_ref, 1.0 + REF.t(W[f"{i}/input_layernorm.weight"]))
            mix_delta = REF.gdn(W, i, h1, m_in, m_out) if kind == "gdn" else REF.attn(W, i, h1, m_in, m_out)
            x_mid = x_ref + mix_delta
            h2 = REF.rot(REF.rms(x_mid, 1.0 + REF.t(W[f"{i}/post_attention_layernorm.weight"])), r_in)
            a2 = REF.rot(REF.silu(REF.proj(W, f"{i}/mlp.gate_proj.weight", h2)) * REF.proj(W, f"{i}/mlp.up_proj.weight", h2), r_mid)
            ffn_delta = REF.proj(W, f"{i}/mlp.down_proj.weight", a2)
            x_out = x_mid + ffn_delta

        np.ascontiguousarray(mix_delta.numpy().T, np.float32).tofile(ref_dir / f"mix_delta_L{i}.f32")
        np.ascontiguousarray(x_mid.numpy().T, np.float32).tofile(ref_dir / f"after_mix_L{i}.f32")
        np.ascontiguousarray(ffn_delta.numpy().T, np.float32).tofile(ref_dir / f"ffn_delta_L{i}.f32")
        np.ascontiguousarray(x_out.numpy().T, np.float32).tofile(ref_dir / f"after_layer_L{i}.f32")

        # 2. GPU half-mixer weights for rank 0 and rank 1
        for r in (0, 1):
            gpu_layers[r].append(export_gpu_mixer_rank(W, i, kind, r, gdirs[r]))

        # 3. Core AI half-FFN modules + host fp16 parity check
        m0 = HalfFFN(W, i, *TP_FFN_BOUNDS[0]).eval().to(torch.float16)
        m1 = HalfFFN(W, i, *TP_FFN_BOUNDS[1]).eval().to(torch.float16)
        with torch.no_grad():
            xm16 = torch.from_numpy(x_mid.numpy().T.astype(np.float16)).view(1, HID, 1, T)
            y01 = (m0(xm16).float() + m1(xm16).float()).view(HID, T).T
            rel = float((y01 - ffn_delta).norm() / ffn_delta.norm())
            cos = float(torch.nn.functional.cosine_similarity(y01.flatten(), ffn_delta.flatten(), 0))
            print(f"  host fp16 TP0+TP1 FFN parity vs fp32 ref: rel={rel:.5f} cos={cos:.6f}", flush=True)
        ffn_entries[0].append((f"ffn_L{i}", m0, ["x"], ["y"]))
        ffn_entries[1].append((f"ffn_L{i}", m1, ["x"], ["y"]))

        x_ref = x_out
        del W
        gc.collect()

    # Save GPU manifests
    rot_dim = int(cfg["head_dim"] * cfg["rope_parameters"]["partial_rotary_factor"])
    rope_theta = float(cfg["rope_parameters"]["rope_theta"])
    for r in (0, 1):
        man = {
            "rank": r,
            "T": T,
            "hid": HID,
            "eps": float(cfg["rms_norm_eps"]),
            "rot_dim": rot_dim,
            "rope_theta": rope_theta,
            "layers": gpu_layers[r],
        }
        (gdirs[r] / "manifest.json").write_text(json.dumps(man, indent=2))

    # Save Core AI .aimodel packages (one per rank, 4 layers each -> ~180-204 MB)
    for r in (0, 1):
        pkg = out / f"tp{r}_ffn_L00-03.aimodel"
        mb = B.save_program(ffn_entries[r], pkg)
        print(f"Saved {pkg.name}: {mb:.1f} MB", flush=True)
    B.KNOWN_LUTS.clear()
    print(f"ALL DONE in {time.time() - t0:.1f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
