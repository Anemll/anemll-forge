"""Export-only (ZERO M6 CoreAI compile!) Qwen4-35B-A3B CoreAI .aimodel probe packages for on-device iPhone-A20-Pro ANE / Dual-ANE benchmarking.

Writes directly to /Volumes/SSD4TB/tmp/qwen4_ane_probe/:
  1. qwen4_gdn_fullop_1L.aimodel  (~23 MB LUT4, exact full-op Qwen4 GDN layer: t1, t4, t16)
  2. qwen4_dense_4L_proj.aimodel  (~88 MB LUT4, 3 GDN + 1 QSA dense projections: t1, t4, p64, p128)
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import coreai_torch
from coreai_opt.casting import cast_to_16_bit_precision
from coreai_opt.coreai_utils.common import CompressionGranularity
from coreai_opt.coreai_utils.passes.weight_palettization import palettize_weights
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D = 2048
NK = 16
NV = 32
DK = 128
DV = 128
KD = NK * DK        # 2048
VD = NV * DV        # 4096
CDIM = KD + KD + VD # 8192
SHARED_FF = 512

OUT_DIR = Path("/Volumes/SSD4TB/tmp/qwen4_ane_probe")


def scale_free_rms_norm_c(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mx = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-4)
    xs = x / mx
    return xs * torch.rsqrt((xs * xs).mean(dim=1, keepdim=True) + (eps / (mx * mx))) * weight


def safe_softplus(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x, min=0.0) + torch.log1p(torch.exp(-x.abs()))


class Qwen4FullOpGDNLayer(nn.Module):
    """Exact Qwen4-35B-A3B full-op GDN layer (45.22M params)."""
    def __init__(self):
        super().__init__()
        self.qkv = nn.Conv2d(D, CDIM, 1, bias=False)
        self.z_proj = nn.Conv2d(D, VD, 1, bias=False)
        self.a_proj = nn.Conv2d(D, NV, 1, bias=False)
        self.b_proj = nn.Conv2d(D, NV, 1, bias=False)
        self.o_proj = nn.Conv2d(VD, D, 1, bias=False)
        self.sh_gu = nn.Conv2d(D, 2 * SHARED_FF, 1, bias=False)
        self.sh_down = nn.Conv2d(SHARED_FF, D, 1, bias=False)
        self.hc_a1 = nn.Conv2d(D, 1024, 1, bias=False)
        self.hc_a2 = nn.Conv2d(1024, D, 1, bias=False)
        self.hc_m1 = nn.Conv2d(D, 1024, 1, bias=False)
        self.hc_m2 = nn.Conv2d(1024, D, 1, bias=False)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.015)
        self.register_buffer("in_norm_w", torch.ones(1, D, 1, 1, dtype=torch.float16))
        self.register_buffer("mlp_norm_w", torch.ones(1, D, 1, 1, dtype=torch.float16))
        self.register_buffer("gdn_norm_w", torch.ones(1, 1, DV, dtype=torch.float16))
        self.register_buffer("cw", torch.randn(CDIM, 1, 1, 4, dtype=torch.float16) * 0.1)
        self.register_buffer("neg_a", (-torch.exp(torch.zeros(NV, 1, 1))).to(torch.float16))
        self.register_buffer("dt_bias", torch.zeros(NV, 1, 1, dtype=torch.float16))

    def forward(self, x, conv_state, rec_state):
        T = x.shape[-1]
        h = scale_free_rms_norm_c(x, self.in_norm_w)
        qkv = self.qkv(h)
        z = self.z_proj(h).reshape(NV, DV, T).permute(0, 2, 1)
        a = self.a_proj(h).reshape(NV, T, 1)
        b = self.b_proj(h).reshape(NV, T, 1)

        conv_in = torch.cat([conv_state, qkv], dim=-1)
        new_conv_state = conv_in[:, :, :, -3:]
        conv_out = F.silu(F.conv2d(conv_in, self.cw, groups=CDIM)).reshape(CDIM, T)

        qq, kk, vv = conv_out[:KD], conv_out[KD : 2 * KD], conv_out[2 * KD :]

        def prep_qk(t, scale):
            t = t.reshape(NK, DK, T).permute(0, 2, 1)
            t = t.reshape(NK, 1, T, DK).repeat(1, NV // NK, 1, 1).reshape(NV, T, DK)
            return t * torch.rsqrt((t * t).sum(-1, keepdim=True) + 1e-6) * scale

        q = prep_qk(qq, DK ** -0.5)
        k = prep_qk(kk, 1.0)
        v = vv.reshape(NV, DV, T).permute(0, 2, 1)

        beta = torch.sigmoid(b)
        decay = torch.exp(torch.clamp(safe_softplus(a + self.dt_bias) * self.neg_a, min=-10.0, max=0.0))

        S = rec_state
        outs = []
        for t in range(T):
            kt = k[:, t : t + 1, :]
            qt = q[:, t : t + 1, :]
            vt = v[:, t : t + 1, :]
            bt = beta[:, t : t + 1, :]
            gt = decay[:, t : t + 1, :]
            S = S * gt
            kv_mem = torch.matmul(kt, S)
            delta = (vt - kv_mem) * bt
            S = S + torch.matmul(kt.transpose(1, 2), delta)
            ot = torch.matmul(qt, S)
            outs.append(ot)
        o = torch.cat(outs, dim=1)

        o_mx = o.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
        os_ = o / o_mx
        o = os_ * torch.rsqrt((os_ * os_).mean(dim=-1, keepdim=True) + (1e-6 / (o_mx * o_mx))) * self.gdn_norm_w
        o = (o * F.silu(z)).permute(0, 2, 1).reshape(1, VD, 1, T)

        x = x + self.o_proj(o) + self.hc_a2(self.hc_a1(x)) * 0.01
        hm = scale_free_rms_norm_c(x, self.mlp_norm_w)
        gu = self.sh_gu(hm)
        g, u = gu[:, :SHARED_FF, :, :], gu[:, SHARED_FF:, :, :]
        x = x + self.sh_down(F.silu(g) * u) + self.hc_m2(self.hc_m1(x)) * 0.01
        return x, new_conv_state, S


class Qwen4GdnDenseProj(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkvz = nn.Conv2d(D, 12288, 1, bias=False)
        self.o_proj = nn.Conv2d(4096, D, 1, bias=False)
        self.sh_gu = nn.Conv2d(D, 2 * SHARED_FF, 1, bias=False)
        self.sh_down = nn.Conv2d(SHARED_FF, D, 1, bias=False)
        self.hc_a1 = nn.Conv2d(D, 1024, 1, bias=False)
        self.hc_a2 = nn.Conv2d(1024, D, 1, bias=False)
        self.hc_m1 = nn.Conv2d(D, 1024, 1, bias=False)
        self.hc_m2 = nn.Conv2d(1024, D, 1, bias=False)
        self.register_buffer("n1", torch.ones(1, D, 1, 1, dtype=torch.float16))
        self.register_buffer("n2", torch.ones(1, D, 1, 1, dtype=torch.float16))

    def forward(self, x):
        h = scale_free_rms_norm_c(x, self.n1)
        qkvz = self.qkvz(h)
        v = qkvz[:, 4096:8192, :, :]
        z = qkvz[:, 8192:12288, :, :]
        x = x + self.o_proj(v * F.silu(z)) + self.hc_a2(self.hc_a1(x)) * 0.01
        hm = scale_free_rms_norm_c(x, self.n2)
        gu = self.sh_gu(hm)
        g, u = gu[:, :SHARED_FF, :, :], gu[:, SHARED_FF:, :, :]
        x = x + self.sh_down(F.silu(g) * u) + self.hc_m2(self.hc_m1(x)) * 0.01
        return x


class Qwen4QsaDenseProj(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Conv2d(D, 8192, 1, bias=False)
        self.kv_proj = nn.Conv2d(D, 1024, 1, bias=False)
        self.idx_qk = nn.Conv2d(D, 640, 1, bias=False)
        self.o_proj = nn.Conv2d(4096, D, 1, bias=False)
        self.sh_gu = nn.Conv2d(D, 2 * SHARED_FF, 1, bias=False)
        self.sh_down = nn.Conv2d(SHARED_FF, D, 1, bias=False)
        self.hc_a1 = nn.Conv2d(D, 1024, 1, bias=False)
        self.hc_a2 = nn.Conv2d(1024, D, 1, bias=False)
        self.hc_m1 = nn.Conv2d(D, 1024, 1, bias=False)
        self.hc_m2 = nn.Conv2d(1024, D, 1, bias=False)
        self.register_buffer("n1", torch.ones(1, D, 1, 1, dtype=torch.float16))
        self.register_buffer("n2", torch.ones(1, D, 1, 1, dtype=torch.float16))

    def forward(self, x):
        h = scale_free_rms_norm_c(x, self.n1)
        qg = self.q_proj(h)
        q, gq = qg[:, :4096, :, :], qg[:, 4096:, :, :]
        _ = self.kv_proj(h)
        _ = self.idx_qk(h)
        x = x + self.o_proj(q * torch.sigmoid(gq)) + self.hc_a2(self.hc_a1(x)) * 0.01
        hm = scale_free_rms_norm_c(x, self.n2)
        gu = self.sh_gu(hm)
        g, u = gu[:, :SHARED_FF, :, :], gu[:, SHARED_FF:, :, :]
        x = x + self.sh_down(F.silu(g) * u) + self.hc_m2(self.hc_m1(x)) * 0.01
        return x


class Qwen4Dense4LChunk(nn.Module):
    """3 GDN + 1 QSA dense projections + shared experts + mHC (175.37M params)."""
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([
            Qwen4GdnDenseProj(), Qwen4GdnDenseProj(), Qwen4GdnDenseProj(), Qwen4QsaDenseProj()
        ])
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.015)

    def forward(self, x):
        for lyr in self.layers:
            x = lyr(x)
        return x


def patch_synthetic_lut4():
    from coreai_opt.coreai_utils._utils.palettize_utils import LutParams
    from coreai_opt.coreai_utils.passes import weight_palettization as wp
    memo = {}

    def compress(original_data, mode, *args, **kwargs):
        sig = (original_data.shape, bytes(original_data.ravel()[:8].tobytes()))
        if sig in memo:
            return memo[sig]
        seed = int.from_bytes(sig[1][:4], "little") ^ (original_data.size & 0xFFFFFFFF)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, 16, size=original_data.shape, dtype=np.uint8)
        lut = np.linspace(-0.04, 0.04, 16, dtype=np.float16)
        res = LutParams(indices=idx, lut=lut.reshape(*(1,) * original_data.ndim, 16, 1), vector_axis=None)
        memo[sig] = res
        return res

    wp._blockwise_compress = compress
    wp._is_cluster_dim_valid = lambda op, cd, axis: list(op.result.type.shape)[axis] % cd == 0


def export_pkg(
    name: str,
    mod: nn.Module,
    entries: dict[str, tuple],
    input_names: list[str],
    output_names: list[str],
    pkg_path: Path,
):
    if pkg_path.exists():
        shutil.rmtree(pkg_path)
    t0 = time.time()
    mod = mod.eval().to(torch.float16)
    n_params = sum(p.numel() for p in mod.parameters())
    conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    with torch.no_grad():
        for ename, sample_inputs in entries.items():
            ep = torch.export.export(mod, sample_inputs, strict=False).run_decompositions(coreai_torch.get_decomp_table())
            cast_to_16_bit_precision(ep)
            conv.add_exported_program(
                ep,
                input_names=input_names,
                output_names=output_names,
                entrypoint_name=ename,
            )
    prog = conv.to_coreai()
    prog = palettize_weights(
        prog,
        lut_dtype=None,
        n_bits=4,
        granularity=CompressionGranularity.PER_TENSOR,
        cluster_dim=1,
        weight_num_threshold=4096,
        enable_fast_kmeans_mode=False,
    )
    prog.optimize()
    prog.save_asset(pkg_path)
    sz = sum(f.stat().st_size for f in pkg_path.rglob("*") if f.is_file()) / 1e6
    print(f"[EXPORT-ONLY] {name}: {n_params/1e6:.2f}M params | entries={list(entries.keys())} | size={sz:.1f} MB | {time.time()-t0:.1f}s -> {pkg_path}", flush=True)


def main():
    torch.manual_seed(42)
    patch_synthetic_lut4()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Exact full-op 1-layer Qwen4 GDN (t1, t4, t8)
    gdn = Qwen4FullOpGDNLayer()
    cs = torch.zeros(1, CDIM, 1, 3, dtype=torch.float16)
    rs = torch.zeros(NV, DK, DV, dtype=torch.float16)
    export_pkg(
        "qwen4_gdn_fullop_1L",
        gdn,
        {
            "t1": (torch.randn(1, D, 1, 1, dtype=torch.float16) * 0.05, cs, rs),
            "t4": (torch.randn(1, D, 1, 4, dtype=torch.float16) * 0.05, cs, rs),
            "t8": (torch.randn(1, D, 1, 8, dtype=torch.float16) * 0.05, cs, rs),
        },
        ["x", "conv_state", "rec_state"],
        ["y", "new_conv_state", "new_rec_state"],
        OUT_DIR / "qwen4_gdn_fullop_1L.aimodel",
    )

    # 2. 4-layer Qwen4 dense projections (3 GDN + 1 QSA) for Dual-ANE & prefill scaling (t1, t4, p64, p128)
    dense4 = Qwen4Dense4LChunk()
    export_pkg(
        "qwen4_dense_4L_proj",
        dense4,
        {
            "t1":   (torch.randn(1, D, 1, 1, dtype=torch.float16) * 0.05,),
            "t4":   (torch.randn(1, D, 1, 4, dtype=torch.float16) * 0.05,),
            "p64":  (torch.randn(1, D, 1, 64, dtype=torch.float16) * 0.05,),
            "p128": (torch.randn(1, D, 1, 128, dtype=torch.float16) * 0.05,),
        },
        ["x"],
        ["y"],
        OUT_DIR / "qwen4_dense_4L_proj.aimodel",
    )


if __name__ == "__main__":
    main()
