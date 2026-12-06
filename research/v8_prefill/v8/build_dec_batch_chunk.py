"""Build an 8-layer shared-weight CoreAI package for continuous-batching ANE decode + V8 prefill.

Each 8-layer package (chunk_L{a:02d}-{a+7:02d}.aimodel) shares ONE copy of the C1 weights across:
  1. V8Engine prefill entries:
       ffn_L{i}, ffn2_L{i}              (T=64 FFN for all 8 layers)
       ffnq2_L{a+2}, offn2_L{a+3}       (attention proj fusion, group 0)
       ffnq2_L{a+6}, offn2_L{a+7}       (attention proj fusion, group 1)
  2. Batched fused 8-layer decode entries for each S in BATCH_SIZES (default 1,2,4):
       dva_B{S}, dvba_B{S}, dvb_B{S}    (chain8: T = S*8)
       tdva_B{S}, tdvba_B{S}            (tree8 with per-slot anc + ctap: T = S*8)

All batched entries use zero-loop vectorized 3D GDN ops (S*nv heads, N=1 depthwise conv2d
over (1, cdim, S, 11)), so op counts stay constant across S=1/2/4 and compile natively on ANE.

Usage:
    EXPORT_DIR=... MODEL=/Volumes/SSD4TB/Qwen3.8-27B \\
      BUILDPY build_dec_batch_chunk.py OUT_DIR FIRST_LAYER [TAPS]
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
V8_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "coreai"), str(ROOT / "scripts"), str(V8_DIR)]

os.environ.setdefault("KV_CACHE_DTYPE", "kv8")
os.environ.setdefault("KV_KEYS_T", "1")
os.environ.setdefault("GDN_FAST", "1")
os.environ.setdefault("QCONV_INT8", "0")
os.environ.setdefault("V8_SPLIT", "8192,9216")
os.environ.setdefault("V8_ATTPROJ", "1")

import qwen38_coreai_build as B  # noqa: E402
import qwen38_ane_model as M  # noqa: E402
import chunkmlp as CM  # noqa: E402

SPLIT = [int(v) for v in os.environ["V8_SPLIT"].split(",")]
BATCH_SIZES = [int(s) for s in os.environ.get("BATCH_SIZES", "1,2,4").split(",") if s]
INCLUDE_TREE = os.environ.get("INCLUDE_TREE", "1") != "0"
INCLUDE_PREFILL = os.environ.get("INCLUDE_PREFILL", "1") != "0"


class Ffn(nn.Module):
    def __init__(self, layer, T: int = 64):
        super().__init__()
        self.layer, self.T = layer, T

    def example(self):
        return (torch.randn(1, B.hid, 1, self.T, dtype=torch.float16) * 0.3,)

    def forward(self, x):
        return self.layer.cmlp(x)


class Ffn2(nn.Module):
    def __init__(self, layer, T: int = 64):
        super().__init__()
        self.layer, self.T = layer, T

    def example(self):
        return tuple(torch.randn(1, B.hid, 1, self.T, dtype=torch.float16) * 0.3 for _ in range(2))

    def forward(self, xa, xb):
        return self.layer.cmlp(xa), self.layer.cmlp(xb)


class FfnQ2(nn.Module):
    """Fused previous-layer FFN + attention layer input norm / q, k, v projections (V8Engine attproj)."""

    def __init__(self, lprev, la, T: int = 64):
        super().__init__()
        self.lprev, self.la, self.T = lprev, la, T

    def example(self):
        return tuple(torch.randn(1, B.hid, 1, self.T, dtype=torch.float16) * 0.3 for _ in range(2))

    def _one(self, x):
        y = self.lprev.cmlp(x)
        a = self.la.mix
        h = B.rms_hidden(y, self.la.ln1)
        hq = a.rmix(h) if a.rmix is not None else h
        q, k, v = a.project(hq)
        return y, q, k, v

    def forward(self, xa, xb):
        return self._one(xa) + self._one(xb)


class OFfn2(nn.Module):
    """Fused attention output projection + residual + FFN (V8Engine attproj)."""

    def __init__(self, la, T: int = 64):
        super().__init__()
        self.la, self.T = la, T

    def example(self):
        f = torch.float16
        return (
            torch.randn(1, B.nh * B.hd, 1, self.T, dtype=f) * 0.3,
            torch.randn(1, B.nh * B.hd, 1, self.T, dtype=f) * 0.3,
            torch.randn(1, B.hid, 1, self.T, dtype=f) * 0.3,
            torch.randn(1, B.hid, 1, self.T, dtype=f) * 0.3,
        )

    def _one(self, o, x):
        a = self.la.mix
        o = a.rout(o) if a.rout is not None else o
        return self.la.cmlp(x + a.o(o))

    def forward(self, oa, ob, xa, xb):
        return self._one(oa, xa), self._one(ob, xb)


def _shift_const(T: int, dtype):
    s = np.zeros((4, T, T + 3), np.float16)
    for t in range(4):
        s[t, np.arange(T), np.arange(T) + t] = 1
    return torch.from_numpy(s).to(dtype)


def gdn_verify_vec(
    mix,
    h,
    conv_b,
    conv_sel_b,
    rec_b,
    pend_b,
    commit_b,
    commit_last_b,
    n_slots: int,
    anc_b=None,
    ctap_b=None,
):
    """Zero-loop vectorized batched GDN verify over S slots (T = S * 8 rows)."""
    S = n_slots
    T = S * 8
    nv, nk, dk, dv, kd, cdim = B.nv, B.nk, B.dk, B.dv, B.kd, B.cdim
    qkv, z, b_raw, a_raw = mix.proj(h, T)
    qkv_s = qkv.reshape(cdim, S, 8).permute(1, 2, 0)  # (S, 8, cdim)
    rows = torch.cat([torch.bmm(conv_sel_b, conv_b), qkv_s], 1)  # (S, 11, cdim)

    rcm = rows.permute(0, 2, 1)  # (S, cdim, 11)
    cw4 = mix.cw.transpose(0, 1).reshape(cdim, 1, 1, 4)
    cv4 = F.conv2d(rcm.permute(1, 0, 2).reshape(1, cdim, S, 11), cw4, groups=cdim)  # (1, cdim, S, 8)
    conv = cv4.reshape(cdim, S, 8).permute(1, 0, 2)  # (S, cdim, 8)
    if ctap_b is not None:
        d3 = ctap_b - _shift_const(8, rows.dtype).unsqueeze(0)  # (S, 4, 8, 11)
        d = d3.permute(0, 1, 3, 2).reshape(S, 44, 8)
        rw = torch.cat([rcm * mix.cw[t].reshape(1, cdim, 1) for t in range(4)], 2)  # (S, cdim, 44)
        conv = B.silu(conv + torch.bmm(rw, d))
    else:
        conv = B.silu(conv)

    qq, kk, vv = conv[:, :kd, :], conv[:, kd : 2 * kd, :], conv[:, 2 * kd :, :]

    def heads_k(t):
        t = t.reshape(S, nk, dk, 8).permute(0, 1, 3, 2)
        return t.reshape(S, nk, 1, 8, dk).repeat(1, 1, nv // nk, 1, 1).reshape(S * nv, 8, dk)

    def l2n(t, s_):
        return t * torch.rsqrt((t * t).sum(-1, keepdim=True) + 1e-6) * s_

    qh = l2n(heads_k(qq), dk**-0.5 * B.GDN_SQ)
    kh = l2n(heads_k(kk), 1.0)
    vh = vv.reshape(S, nv, dv, 8).permute(0, 1, 3, 2).reshape(S * nv, 8, dv)
    vh = vh * B.GDN_SV if B.GDN_SV != 1 else vh

    b_v = b_raw.reshape(nv, S, 8, 1).permute(1, 0, 2, 3).reshape(S * nv, 8, 1)
    a_v = a_raw.reshape(nv, S, 8, 1).permute(1, 0, 2, 3).reshape(S * nv, 8, 1)
    dt_v = mix.dt.repeat(S, 1, 1)
    neg_a_v = mix.neg_a.repeat(S, 1, 1)
    beta = torch.sigmoid(b_v)
    g = B.softplus(a_v + dt_v) * neg_a_v

    cm = commit_b.repeat(1, nv, 1, 1).reshape(S * nv, 8, 1)
    cl = commit_last_b.repeat(1, nv, 1, 1).reshape(S * nv, 8, 1)

    kp = pend_b[:, 0:8, 0:dk]
    up = pend_b[:, 8:16, 0:dv]
    wkp = pend_b[:, 16:24, 0:dk]
    cum_p = pend_b[:, 24:25, 0:8].reshape(S * nv, 8, 1)
    total = (cum_p * cl).sum(1, keepdim=True)
    kd_ = kp * cm * torch.exp(torch.clamp(total - cum_p, max=0))
    s1 = rec_b * torch.exp(total) + kd_.transpose(1, 2) @ (up - wkp @ rec_b)

    if anc_b is not None:
        eye8 = torch.from_numpy(np.eye(8, dtype=np.float16)).unsqueeze(0)
        l_inc = anc_b.unsqueeze(1).repeat(1, nv, 1, 1).reshape(S * nv, 8, 8)
        l_str = l_inc - eye8
        cum = torch.bmm(g.reshape(S * nv, 1, 8), l_inc.transpose(1, 2)).reshape(S * nv, 8, 1)
    else:
        l_inc, l_str = B.tri(8, False), B.tri(8, True)
        cum = (g.reshape(S * nv, 1, 8) @ l_inc.T).reshape(S * nv, 8, 1)

    pair = torch.exp(torch.clamp(cum - cum.reshape(S * nv, 1, 8), max=0)) * l_inc
    kb, vb = kh * beta, vh * beta
    n = (kb @ kh.transpose(1, 2)) * (pair * l_str)
    x = B.tri_solve(n, torch.cat([vb, kb * torch.exp(cum)], -1), 8)
    u, wk = x[..., :dv], x[..., dv:]
    crow = torch.cat([cum.reshape(S * nv, 1, 8), torch.zeros(S * nv, 1, dv - 8, dtype=cum.dtype)], 2)
    pend_out = torch.cat([kh, u, wk, crow], 1)
    vn = u - wk @ s1
    o_v = (qh * torch.exp(cum)) @ s1 + ((qh @ kh.transpose(1, 2)) * pair) @ vn
    o = o_v.reshape(S, nv, 8, dv).permute(1, 0, 2, 3).reshape(nv, T, dv)
    return mix.finish(o, z, T), rows, s1, pend_out


class DecAVec(nn.Module):
    """Part A of a 4-layer group: 3 batched GDN layers + FFNs, then attention Q/K/V/RoPE."""

    def __init__(self, layers, gdn_j, taps, n_slots: int, tree: bool = False):
        super().__init__()
        self.layers, self.gdn_j, self.taps = layers, gdn_j, list(taps)
        self.n_slots, self.tree = n_slots, tree
        self.T = n_slots * 8

    def input_names(self):
        names = ["x", "cos", "sin", "conv_sel", "commit", "commit_last"]
        names += [f"{s}{j}" for j in self.gdn_j for s in ("conv", "rec", "pend")]
        if self.tree:
            names += ["anc", "ctap"]
        return names

    def output_names(self):
        return (
            ["xr", "q", "g", "kt", "vt"]
            + [f"tap{l}" for l in self.taps]
            + [f"{s}{j}_out" for j in self.gdn_j for s in ("conv", "rec", "pend")]
        )

    def example(self):
        f = torch.float16
        S, T = self.n_slots, self.T
        ex = [
            torch.randn(1, B.hid, 1, T, dtype=f) * 0.02,
            torch.ones(T, B.rot, dtype=f),
            torch.zeros(T, B.rot, dtype=f),
            torch.zeros(S, 3, B.P + 3, dtype=f),
            torch.zeros(S, 1, B.P, 1, dtype=f),
            torch.zeros(S, 1, B.P, 1, dtype=f),
        ]
        for _ in self.gdn_j:
            ex += [
                torch.zeros(S, B.P + 3, B.cdim, dtype=f),
                torch.zeros(S * B.nv, B.dk, B.dv, dtype=f),
                torch.zeros(S * B.nv, 3 * B.P + 1, B.dv, dtype=f),
            ]
        if self.tree:
            ex += [
                torch.tril(torch.ones(8, 8, dtype=f)).unsqueeze(0).repeat(S, 1, 1),
                torch.zeros(S, 4, 8, 11, dtype=f),
            ]
        return tuple(ex)

    def forward(self, x, cos, sin, conv_sel, commit, commit_last, *rest):
        T, nh, nkv, hd, rot = self.T, B.nh, B.nkv, B.hd, B.rot
        it = iter(rest)
        gdn_in = {j: (next(it), next(it), next(it)) for j in self.gdn_j}
        anc = next(it) if self.tree else None
        ctap = next(it) if self.tree else None
        taps_out, gdn_out = [], []
        for j, layer in enumerate(self.layers):
            h = B.rms_hidden(x, layer.ln1)
            if j in gdn_in:
                cr, rc, pd = gdn_in[j]
                y, rows, s1, pend_out = gdn_verify_vec(
                    layer.mix,
                    h,
                    cr,
                    conv_sel,
                    rc,
                    pd,
                    commit,
                    commit_last,
                    self.n_slots,
                    anc_b=anc,
                    ctap_b=ctap,
                )
                gdn_out += [rows, s1, pend_out]
                x = layer.cmlp(x + y)
                if layer.i in self.taps:
                    taps_out.append(x)
                continue
            a = layer.mix
            hq = a.rmix(h) if a.rmix is not None else h
            q_o, k_o, v_o = a.project(hq)

            def tmajor(t_, c):
                return t_.reshape(c, T).transpose(0, 1)

            qg = tmajor(q_o, 2 * nh * hd).reshape(T, nh, 2 * hd)
            qh, gate = B.rms_last(qg[:, :, :hd], a.qn), qg[:, :, hd:]
            kh = B.rms_last(tmajor(k_o, nkv * hd).reshape(T, nkv, hd), a.kn)
            vh = tmajor(v_o, nkv * hd).reshape(T, nkv, hd)
            c3, s3 = cos.reshape(T, 1, rot), sin.reshape(T, 1, rot)

            def rope(t_):
                r, rest_ = t_[..., :rot], t_[..., rot:]
                return torch.cat(
                    [r * c3 + torch.cat([-r[..., rot // 2 :], r[..., : rot // 2]], -1) * s3, rest_], -1
                )

            q_out = rope(qh).permute(1, 0, 2)  # (nh, T, hd)
            g_out = gate.permute(1, 0, 2)
            kt, vt = rope(kh).permute(1, 0, 2), vh.permute(1, 0, 2)  # (nkv, T, hd)
            return (x, q_out, g_out, kt, vt, *taps_out, *gdn_out)
        raise AssertionError("no attention layer")


class DecBVec(nn.Module):
    """Part B of a 4-layer group: attention output proj + residual + FFN."""

    def __init__(self, la, n_slots: int):
        super().__init__()
        self.la, self.n_slots, self.T = la, n_slots, n_slots * 8

    def example(self):
        f = torch.float16
        return (
            torch.randn(1, B.nh * B.hd, 1, self.T, dtype=f) * 0.3,
            torch.randn(1, B.hid, 1, self.T, dtype=f) * 0.3,
        )

    def forward(self, o, x):
        a = self.la.mix
        o = a.rout(o) if a.rout is not None else o
        return self.la.cmlp(x + a.o(o))


class DecBAVec(nn.Module):
    """Fused Part B of group 0 + Part A of group 1 in a single ANE call."""

    def __init__(self, b: DecBVec, a: DecAVec, tap_prev: bool):
        super().__init__()
        self.b, self.a, self.tap_prev = b, a, tap_prev

    def input_names(self):
        return ["o", "xr_prev"] + self.a.input_names()[1:]

    def output_names(self):
        return (["y_prev"] if self.tap_prev else []) + self.a.output_names()

    def example(self):
        return self.b.example() + self.a.example()[1:]

    def forward(self, o, xr_prev, *rest):
        y = self.b(o, xr_prev)
        out = self.a(y, *rest)
        return (y, *out) if self.tap_prev else out


def build_chunk(out: Path, l0: int, taps_all: list[int]):
    assert l0 % 8 == 0, f"FIRST_LAYER must be a multiple of 8 (got {l0})"
    out.mkdir(parents=True, exist_ok=True)
    B.OUT = out
    layers = list(range(l0, l0 + 8))
    t0 = time.time()

    ck = M.Checkpoint()
    B.KNOWN_LUTS.clear()
    W = {}
    for i in layers:
        W.update(B.layer_arrays(ck, i))
    mods = nn.ModuleList(B.LayerW(W, i) for i in layers).eval().to(torch.float16)
    for m in mods:
        m.cmlp = CM.ChunkMLP(W, m, SPLIT).eval().to(torch.float16)
        object.__setattr__(m, "mlp", m.cmlp)
        m.gate = m.up = m.down = m.rmid = None
    del W
    gc.collect()

    groups = [nn.ModuleList(mods[:4]), nn.ModuleList(mods[4:])]
    ginfo = []
    for gi, g in enumerate(groups):
        gdn_j = [j for j, m in enumerate(g) if m.kind == "linear_attention"]
        att_j = [j for j, m in enumerate(g) if m.kind != "linear_attention"]
        assert att_j == [3], f"group {gi}: expected attention at index 3, got {att_j}"
        # Taps inside DecA are GDN layers only (attention layer tap on group 0 is y_prev in DecBA;
        # attention layer tap on group 1 is y from DecB).
        gdn_taps = [m.i for j, m in enumerate(g) if j in gdn_j and m.i in taps_all]
        att_tap = g[-1].i in taps_all
        ginfo.append(
            {
                "layers": [g[0].i, g[-1].i],
                "gdn_j": gdn_j,
                "att_j": att_j,
                "taps": [m.i for m in g if m.i in taps_all],
                "gdn_taps": gdn_taps,
                "att_tap": att_tap,
            }
        )

    entries = []
    if INCLUDE_PREFILL:
        for m in mods:
            entries.append((f"ffn_L{m.i}", Ffn(m, 64).eval(), ["x"], ["y"]))
            entries.append((f"ffn2_L{m.i}", Ffn2(m, 64).eval(), ["xa", "xb"], ["ya", "yb"]))
        byi = {m.i: m for m in mods}
        for m in mods:
            if m.kind != "linear_attention" and m.i - 1 in byi:
                entries.append(
                    (
                        f"ffnq2_L{m.i - 1}",
                        FfnQ2(byi[m.i - 1], m, 64).eval(),
                        ["xa", "xb"],
                        ["ya", "qa", "ka", "va", "yb", "qb", "kb", "vb"],
                    )
                )
                entries.append(
                    (f"offn2_L{m.i}", OFfn2(m, 64).eval(), ["oa", "ob", "xa", "xb"], ["ya", "yb"])
                )

    g0, g1 = ginfo
    y_prev_tap = bool(g0["att_tap"])
    y_last_tap = bool(g1["att_tap"])
    batch_io = {}

    for ns in BATCH_SIZES:
        a0 = DecAVec(groups[0], g0["gdn_j"], g0["gdn_taps"], ns, tree=False).eval()
        b0 = DecBVec(groups[0][-1], ns).eval()
        a1 = DecAVec(groups[1], g1["gdn_j"], g1["gdn_taps"], ns, tree=False).eval()
        b1 = DecBVec(groups[1][-1], ns).eval()
        ba = DecBAVec(b0, a1, y_prev_tap).eval()
        spec = [
            (f"dva_B{ns}", a0, a0.input_names(), a0.output_names()),
            (f"dvba_B{ns}", ba, ba.input_names(), ba.output_names()),
            (f"dvb_B{ns}", b1, ["o", "x"], ["y"]),
        ]
        if INCLUDE_TREE:
            ta0 = DecAVec(groups[0], g0["gdn_j"], g0["gdn_taps"], ns, tree=True).eval()
            ta1 = DecAVec(groups[1], g1["gdn_j"], g1["gdn_taps"], ns, tree=True).eval()
            tba = DecBAVec(b0, ta1, y_prev_tap).eval()
            spec += [
                (f"tdva_B{ns}", ta0, ta0.input_names(), ta0.output_names()),
                (f"tdvba_B{ns}", tba, tba.input_names(), tba.output_names()),
            ]
        entries += spec
        batch_io[str(ns)] = {n: {"in": i, "out": o} for n, _, i, o in spec}

    fname = f"chunk_L{layers[0]:02d}-{layers[-1]:02d}.aimodel"
    mb = B.save_program(entries, out / fname)
    info = {
        "file": fname,
        "layers": [layers[0], layers[-1]],
        "entries": [x[0] for x in entries],
        "groups": ginfo,
        "batch_sizes": BATCH_SIZES,
        "include_tree": INCLUDE_TREE,
        "include_prefill": INCLUDE_PREFILL,
        "batch_io": batch_io,
        "y_prev_tap": y_prev_tap,
        "y_last_tap": y_last_tap,
        "y_prev_layer": groups[0][-1].i if y_prev_tap else None,
        "y_last_layer": groups[1][-1].i if y_last_tap else None,
        "mb": round(mb),
        "split_ffn": SPLIT,
    }
    (out / f"{fname}.info.json").write_text(json.dumps(info, indent=1))
    print(f"{fname}: {len(entries)} entries, {mb:.0f} MB in {time.time() - t0:.1f}s", flush=True)


def main():
    out = Path(sys.argv[1])
    l0 = int(sys.argv[2])
    taps = [int(t) for t in (sys.argv[3] if len(sys.argv) > 3 else "5,19,33,47,61").split(",") if t]
    build_chunk(out, l0, taps)


if __name__ == "__main__":
    main()
