#!/usr/bin/env python3
"""Compute exact weight sizes and directly measured achieved DRAM GB/s from 28 Nov raw logs."""
import os, re, statistics

BASE = "/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-tp2/research/v8_prefill/results/28nov/tp2_bw_mem/raw_logs"

# Exact measured on-disk byte counts (decimal MB = 1e6 bytes, matching GB/s = MB / ms)
# Verified on m6:/Users/anemll/tp2deploy/model64_c1_gpu8k/tp0 & m6b:~/tp2/model64_c1_gpu8k/tp1
R0_MIX_MB  = 2887.95   # 64L target mixers (GDN L00-23 VQ2x16 336.92 + GDN L24-63 LUT4 1859.14 + Attn 16L 691.90)
R1_MIX_MB  = 2888.21
R0_FFN_MB  = 3186.28   # 64L target decode FFN VQ2x64 (8,192 ch)
R1_FFN_MB  = 3576.61   # 64L target decode FFN VQ2x64 (9,216 ch)
R0_ANE_PF  = 3117.71   # 64L target prefill FFN WL3A8 (8K ch, 8 aimodels)
R1_ANE_PF  = 3502.14   # 64L target prefill FFN WL3A8 (9K ch, 8 aimodels)
HEAD_HALF  = 317.85    # 124,160 x 5120 LUT4 weights (318.12 MB aimodel bundle)
DRF_BODY   = 466.65    # 5L DFlash2 balanced 8704/8704 (93.33 MB x 5) per Mac
DRF_FC_SEL = 35.49     # fc.lut4t32 (32.77) + selector_hp (2.62) + norms (0.10)

PEAK_1X = 170.0
PEAK_2X = 340.0

def kv_read_mb_per_mac(pos):
    # 16 full-attn layers, 2 KV heads/rank, D=256, INT8 K8 + V8 + FP16 scales = 1032 B/row/layer
    return 16 * pos * 1032 / 1e6

def parse_worker(path):
    ver, pf = [], []
    with open(path) as f:
        for line in f:
            m = re.search(r"PROF R(\d+) VERIFY p0=(\d+) T=(\d+) \| wall=([\d.]+) ms \| gpu_mix=([\d.]+) gpu_ffn=([\d.]+) \(gpu=(\d+)%\) \| ane=([\d.]+) \| rdma=([\d.]+) \| cpu=([\d.]+)", line)
            if m:
                ver.append(dict(p0=int(m.group(2)), T=int(m.group(3)), wall=float(m.group(4)),
                                gmix=float(m.group(5)), gffn=float(m.group(6)), rdma=float(m.group(9)), cpu=float(m.group(10))))
            m2 = re.search(r"PROF R(\d+) (PF\S+) p0=(\d+) nv=(\d+) \| wall=([\d.]+) ms \(64L_eq=([\d.]+) ms, (\d+) tok/s\) \| gpu_mix=([\d.]+) gpu_ffn=([\d.]+) \(gpu=(\d+)%\) \| ane_busy=([\d.]+) ane_wait=([\d.]+) \| rdma_wait=([\d.]+) \| cpu=([\d.]+)", line)
            if m2:
                pf.append(dict(tag=m2.group(2), p0=int(m2.group(3)), nv=int(m2.group(4)), wall=float(m2.group(5)),
                               tps=int(m2.group(7)), gmix=float(m2.group(8)), ane_busy=float(m2.group(11)),
                               ane_wait=float(m2.group(12)), rdma_wait=float(m2.group(13)), cpu=float(m2.group(14))))
    return ver, pf

v0, pf0 = parse_worker(f"{BASE}/03_worker_r0_prof.log")
v1, pf1 = parse_worker(f"{BASE}/04_worker_r1_prof.log")

print("=== 1. DECODE VERIFY BANDWIDTH (MB / ms = GB/s) ===")
for name, lo, hi, T, pos_rep in [
    ("2K T=8",  50, 2000, 8, 250),
    ("2K T=16", 50, 2000, 16, 200),
    ("8K T=8",  7000, 9000, 8, 7640),
    ("32K T=8", 30000, 40000, 8, 32220),
]:
    r0 = [x for x in v0 if lo <= x["p0"] < hi and x["T"] == T]
    r1 = [x for x in v1 if lo <= x["p0"] < hi and x["T"] == T]
    m0 = lambda k: statistics.median([x[k] for x in r0])
    m1 = lambda k: statistics.median([x[k] for x in r1])
    kv = kv_read_mb_per_mac(pos_rep)
    gmix0, gmix1 = m0("gmix"), m1("gmix")
    gffn0, gffn1 = m0("gffn"), m1("gffn")
    wall0, wall1 = m0("wall"), m1("wall")
    mix_bw0 = (R0_MIX_MB + kv) / gmix0
    mix_bw1 = (R1_MIX_MB + kv) / gmix1
    mix_bw2 = (R0_MIX_MB + R1_MIX_MB + 2*kv) / max(gmix0, gmix1)
    ffn_bw0 = R0_FFN_MB / gffn0
    ffn_bw1 = R1_FFN_MB / gffn1
    ffn_bw2 = (R0_FFN_MB + R1_FFN_MB) / max(gffn0, gffn1)
    body_mb2 = R0_MIX_MB + R1_MIX_MB + R0_FFN_MB + R1_FFN_MB + 2*kv
    body_bw2 = body_mb2 / max(wall0, wall1)
    gpu_bw2 = body_mb2 / max(gmix0+gffn0, gmix1+gffn1)
    print(f"\n[{name}] n={len(r0)}, pos~{pos_rep}, KV/Mac={kv:.1f} MB")
    print(f"  Mixers 64L: R0={gmix0:.2f}ms ({mix_bw0:.1f} GB/s) | R1={gmix1:.2f}ms ({mix_bw1:.1f} GB/s) | 2x sync={mix_bw2:.1f} GB/s ({100*mix_bw2/PEAK_2X:.1f}%)")
    print(f"  FFN    64L: R0={gffn0:.2f}ms ({ffn_bw0:.1f} GB/s) | R1={gffn1:.2f}ms ({ffn_bw1:.1f} GB/s) | 2x sync={ffn_bw2:.1f} GB/s ({100*ffn_bw2/PEAK_2X:.1f}%)")
    print(f"  Body   64L: wall={max(wall0,wall1):.2f}ms | RDMA R0/R1={m0('rdma'):.2f}/{m1('rdma'):.2f}ms | CPU={m0('cpu'):.2f}/{m1('cpu'):.2f}ms")
    print(f"              GPU-only BW={gpu_bw2:.1f} GB/s ({100*gpu_bw2/PEAK_2X:.1f}%) | Body wall BW={body_bw2:.1f} GB/s ({100*body_bw2/PEAK_2X:.1f}%)")

print("\n=== 2. END-TO-END VERIFY & DRAFTER BANDWIDTH (from 04b_server_prof.log) ===")
for label, vms, pos in [("8K T=8 e2e verify", 59.8, 7640), ("32K T=8 e2e verify", 64.7, 32220)]:
    tot_mb = R0_MIX_MB + R1_MIX_MB + R0_FFN_MB + R1_FFN_MB + 2*HEAD_HALF + 2*kv_read_mb_per_mac(pos)
    bw = tot_mb / vms
    print(f"  {label:22s}: {tot_mb:7.1f} MB / {vms:5.1f} ms = {bw:5.1f} GB/s ({100*bw/PEAK_2X:.1f}% of 340 GB/s)")

drf_ring_mb = 5 * 2 * 4 * 2056 * 128 * 2 / 1e6  # 21.05 MB/Mac
for label, ms, mb in [
    ("2K Draft 5L body (gpu=4.72ms)", 4.72, 2*DRF_BODY),
    ("8K-32K Draft 5L body+ring (gpu=4.95ms)", 4.95, 2*(DRF_BODY + drf_ring_mb)),
    ("Live Draft head_T8 (3.01ms, w/ overlap)", 3.01, 2*HEAD_HALF),
    ("Raw 2x ANE head_T8 (2.269ms)", 2.269, 2*HEAD_HALF),
    ("Raw 4-Engine head_T8 (2.099ms)", 2.099, 2*HEAD_HALF),
    ("2K Draft total (7.78ms, body+head)", 7.78, 2*(DRF_BODY + HEAD_HALF)),
    ("8K-32K Draft total (8.01ms, body+ring+head)", 8.01, 2*(DRF_BODY + drf_ring_mb + HEAD_HALF)),
]:
    bw = mb / ms
    print(f"  {label:44s}: {mb:6.1f} MB / {ms:5.2f} ms = {bw:5.1f} GB/s ({100*bw/PEAK_2X:.1f}% of 340 GB/s)")

print("\n=== 3. PREFILL PF4096 STAGE PROFILE (8x512 tiles, compute-bound) ===")
for i in range(len(pf0)):
    if pf0[i]["nv"] == 4096:
        w_mix_2x = 8 * (R0_MIX_MB + R1_MIX_MB)
        w_ane_2x = 8 * (R0_ANE_PF + R1_ANE_PF)
        w_tot_2x = w_mix_2x + w_ane_2x
        w_bw = w_tot_2x / pf0[i]["wall"]
        print(f"  p0={pf0[i]['p0']:5d}: wall={pf0[i]['wall']:6.1f}ms ({pf0[i]['tps']:4d} tok/s) | R0 gmix={pf0[i]['gmix']:6.1f} ane={pf0[i]['ane_busy']:6.1f} | R1 gmix={pf1[i]['gmix']:6.1f} ane={pf1[i]['ane_busy']:6.1f} | weight-stream={w_bw:.1f} GB/s")
