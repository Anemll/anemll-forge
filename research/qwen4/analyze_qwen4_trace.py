#!/usr/bin/env python3
"""
Trace-driven Qwen4-35B-A3B expert locality, cache policy, and iPhone Duo (A20 Pro)
performance simulator.

Reads real binary router traces captured by ds4 (DS4_QWEN4_ROUTER_TRACE):
  Header: uint32 magic=0x51345254 ('Q4RT'), version=1, n_experts=256, n_slots=8
  Records: uint32 layer, n_tokens, n_slots, unique; int32 ids[n_tokens * n_slots]
"""

import argparse
import collections
import heapq
import json
import math
import os
import re
import struct
import sys
from pathlib import Path

MAGIC = 0x51345254
N_LAYERS = 40
N_EXPERTS = 256
TOP_K = 8
D_MODEL = 2048
MOE_INTER = 512
SINGLE_PROJ_ELEMS = D_MODEL * MOE_INTER  # 1,048,576 elements per projection

# Exact GGML bits-per-weight (bytes per 256-elem superblock * 8 / 256)
GGML_BPW = {
    "IQ1_S":   50 * 8 / 256,   # 1.5625
    "IQ1_M":   56 * 8 / 256,   # 1.7500
    "IQ2_XXS": 66 * 8 / 256,   # 2.0625
    "IQ2_XS":  74 * 8 / 256,   # 2.3125
    "IQ2_S":   82 * 8 / 256,   # 2.5625
    "Q2_K":    84 * 8 / 256,   # 2.6250
    "IQ3_XXS": 98 * 8 / 256,   # 3.0625
    "IQ3_S":   110 * 8 / 256,  # 3.4375
    "IQ4_XS":  136 * 8 / 256,  # 4.2500
    "Q4_K":    144 * 8 / 256,  # 4.5000
    "Q5_K":    176 * 8 / 256,  # 5.5000
    "Q6_K":    210 * 8 / 256,  # 6.5625
    "Q8_0":    34 * 8 / 32,    # 8.5000
    "BF16":    16.0,
    "F32":     32.0,
}


def load_ista_per_layer_bytes(alloc_path: Path):
    """Parse ISTA GSQ-RCO 2.75 bpw allocation into exact bytes per expert per layer."""
    projs = collections.defaultdict(dict)
    pat = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight:\s+(\S+)")
    with open(alloc_path) as f:
        for line in f:
            m = pat.match(line.strip())
            if m:
                il, proj, qtype = int(m.group(1)), m.group(2), m.group(3)
                if il < N_LAYERS:
                    projs[il][proj] = qtype
    per_layer = []
    for il in range(N_LAYERS):
        b = 0
        for proj in ("gate", "up", "down"):
            qt = projs[il].get(proj, "IQ2_S")
            b += int(round(SINGLE_PROJ_ELEMS * GGML_BPW[qt] / 8.0))
        per_layer.append(b)
    return per_layer, projs


def build_format_profiles(ista_alloc_path: Path):
    """Return dict of format_name -> list[40] exact bytes per routed expert."""
    # Forge 2x16 + pcs: 1,048,576 * 2b/8 = 262,144 B payload + ~4 KiB scales/LUT = 266,240 B/proj -> 800 KiB/expert (819,200 B)
    forge_2x16 = [819_200] * N_LAYERS

    # Forge ISTA-shaped mixed VQ:
    #   L00-05: gate/up 1.75b (2x16 sparse/4x64 ~230 KiB), down 2x16 (273 KiB) -> 733 KiB
    #   L06-31: gate/up 2x16 (273 KiB), down VQ3 (3.08b = 404 KiB) -> 950 KiB
    #   L32-39: gate/up/down VQ3 (3.08b = 404 KiB) -> 1,212 KiB
    # Average ~960 KiB/E (~9.83 GB total routed, ~2.44 bpw routed)
    forge_mixed = []
    for il in range(N_LAYERS):
        if il <= 5:
            forge_mixed.append(230_000 * 2 + 273_067)   # ~733 KB
        elif il <= 31:
            forge_mixed.append(273_067 * 2 + 403_702)   # ~950 KB
        else:
            forge_mixed.append(403_702 * 3)             # ~1,211 KB

    # ISTA GSQ-RCO 2.75 bpw exact per-layer from tensor-allocation file
    ista_275, _ = load_ista_per_layer_bytes(ista_alloc_path)

    # Unsloth UD-IQ2_XXS (~2.35 bpw routed est: IQ2_XXS gate/up + IQ2_XS/IQ3_XXS down)
    unsloth_iq2_xxs = [int(round(3 * SINGLE_PROJ_ELEMS * 2.35 / 8.0))] * N_LAYERS

    # Unsloth UD-IQ2_S (~2.78 bpw routed est: IQ2_S gate/up + IQ3_XXS/IQ3_S down)
    unsloth_iq2_s = [int(round(3 * SINGLE_PROJ_ELEMS * 2.78 / 8.0))] * N_LAYERS

    # DS4 Q4_K Routed (4.50 bpw exact: 144 B / 256 elems * 3 * 1,048,576 = 1,769,472 B = 1.6875 MiB)
    ds4_q4k = [int(round(3 * SINGLE_PROJ_ELEMS * GGML_BPW["Q4_K"] / 8.0))] * N_LAYERS

    return {
        "Forge 2x16 (2.08b)": forge_2x16,
        "Forge Mixed-VQ (2.44b)": forge_mixed,
        "Unsloth UD-IQ2_XXS (~2.35b)": unsloth_iq2_xxs,
        "ISTA GSQ-RCO 2.75b (exact)": ista_275,
        "Unsloth UD-IQ2_S (~2.78b)": unsloth_iq2_s,
        "DS4 Q4_K Routed (4.50b)": ds4_q4k,
    }


def read_trace(path: Path):
    """Parse binary Q4RT file into list of (layer, n_tokens, n_slots, ids_list)."""
    records = []
    with open(path, "rb") as f:
        hdr = f.read(16)
        if len(hdr) < 16:
            raise ValueError(f"Short trace header in {path}")
        magic, ver, n_exp, n_slots = struct.unpack("<4I", hdr)
        if magic != MAGIC:
            raise ValueError(f"Bad magic {hex(magic)} in {path}")
        while True:
            rh = f.read(16)
            if len(rh) < 16:
                break
            layer, n_tok, slots, unique = struct.unpack("<4I", rh)
            n_ids = n_tok * slots
            raw = f.read(n_ids * 4)
            if len(raw) < n_ids * 4:
                break
            ids = list(struct.unpack(f"<{n_ids}i", raw))
            records.append((layer, n_tok, slots, unique, ids))
    return records


def extract_decode_and_prefill(records):
    """
    Returns:
      prefill_by_layer[il]: list of lists of expert_ids (per prefill token)
      decode_by_layer[il]: list of lists of 8 expert_ids (per decode step)
      mtp_decode: list of lists of 8 expert_ids (layer 40)
    """
    prefill = [[] for _ in range(N_LAYERS)]
    decode = [[] for _ in range(N_LAYERS)]
    mtp_decode = []
    for layer, n_tok, slots, unique, ids in records:
        if layer == 40:
            for t in range(n_tok):
                mtp_decode.append(ids[t * slots : (t + 1) * slots])
            continue
        if layer >= N_LAYERS:
            continue
        if n_tok > 1:
            for t in range(n_tok):
                prefill[layer].append(ids[t * slots : (t + 1) * slots])
        else:
            decode[layer].append(ids[:slots])
    return prefill, decode, mtp_decode


def sim_per_layer_lru(prefill, decode, per_layer_bytes, budget_bytes, warmup_prefill=True):
    """Per-layer equal byte budget LRU. Returns (hits, misses, miss_bytes, warmup_misses_bytes)."""
    # Equal slot count per layer if uniform, or proportional byte cap per layer
    total_model_bytes = sum(b * N_EXPERTS for b in per_layer_bytes)
    hits = misses = 0
    miss_bytes = 0
    for il in range(N_LAYERS):
        eb = per_layer_bytes[il]
        # Allocate budget proportionally to layer size (same fraction of experts per layer)
        layer_budget = budget_bytes * (eb * N_EXPERTS) / total_model_bytes
        cap = max(0, min(N_EXPERTS, int(layer_budget // eb)))
        cache = collections.OrderedDict()
        if warmup_prefill and cap > 0:
            for toks in prefill[il]:
                for e in toks:
                    if e in cache:
                        cache.move_to_end(e)
                    else:
                        if len(cache) >= cap:
                            cache.popitem(last=False)
                        cache[e] = True
        for toks in decode[il]:
            for e in toks:
                if cap == 0:
                    misses += 1
                    miss_bytes += eb
                elif e in cache:
                    hits += 1
                    cache.move_to_end(e)
                else:
                    misses += 1
                    miss_bytes += eb
                    if len(cache) >= cap:
                        cache.popitem(last=False)
                    cache[e] = True
    return hits, misses, miss_bytes


def sim_global_lru(prefill, decode, per_layer_bytes, budget_bytes, warmup_prefill=True):
    """Global byte-budget LRU across all 40 layers in true token-by-token order."""
    n_dec = min(len(decode[il]) for il in range(N_LAYERS))
    cache = collections.OrderedDict()  # (il, e) -> byte_size
    used_bytes = 0

    def access(il, e, count_stats=True):
        nonlocal used_bytes, hits, misses, miss_bytes
        key = (il, e)
        eb = per_layer_bytes[il]
        if key in cache:
            if count_stats:
                hits += 1
            cache.move_to_end(key)
        else:
            if count_stats:
                misses += 1
                miss_bytes += eb
            if eb <= budget_bytes:
                while used_bytes + eb > budget_bytes and cache:
                    _, evicted_b = cache.popitem(last=False)
                    used_bytes -= evicted_b
                cache[key] = eb
                used_bytes += eb

    hits = misses = miss_bytes = 0
    if warmup_prefill and budget_bytes > 0:
        n_pre = min(len(prefill[il]) for il in range(N_LAYERS))
        for t in range(n_pre):
            for il in range(N_LAYERS):
                for e in prefill[il][t]:
                    access(il, e, count_stats=False)

    for t in range(n_dec):
        for il in range(N_LAYERS):
            for e in decode[il][t]:
                access(il, e, count_stats=True)
    return hits, misses, miss_bytes


def sim_global_lfu_decay(prefill, decode, per_layer_bytes, budget_bytes, warmup_prefill=True):
    """
    Fast 2-queue SLRU (probationary 20% + protected 80%) global byte-budget cache.
    Protects hot experts from one-shot cold scans without O(N) victim scans.
    """
    n_dec = min(len(decode[il]) for il in range(N_LAYERS))
    prob = collections.OrderedDict()  # (il, e) -> bytes
    prot = collections.OrderedDict()  # (il, e) -> bytes
    prob_used = 0
    prot_used = 0
    prot_cap = int(budget_bytes * 0.80)
    hits = misses = miss_bytes = 0

    def access(il, e, count_stats=True):
        nonlocal prob_used, prot_used, hits, misses, miss_bytes
        key = (il, e)
        eb = per_layer_bytes[il]
        if key in prot:
            if count_stats:
                hits += 1
            prot.move_to_end(key)
            return
        if key in prob:
            if count_stats:
                hits += 1
            prob_used -= prob.pop(key)
            # Promote to protected
            if eb <= prot_cap:
                while prot_used + eb > prot_cap and prot:
                    dk, db = prot.popitem(last=False)
                    prot_used -= db
                    prob[dk] = db
                    prob_used += db
                prot[key] = eb
                prot_used += eb
                while prob_used + prot_used > budget_bytes and prob:
                    _, db = prob.popitem(last=False)
                    prob_used -= db
            else:
                prob[key] = eb
                prob_used += eb
            return
        if count_stats:
            misses += 1
            miss_bytes += eb
        if eb <= budget_bytes:
            while prob_used + prot_used + eb > budget_bytes:
                if prob:
                    _, db = prob.popitem(last=False)
                    prob_used -= db
                elif prot:
                    _, db = prot.popitem(last=False)
                    prot_used -= db
                else:
                    break
            prob[key] = eb
            prob_used += eb

    if warmup_prefill and budget_bytes > 0:
        n_pre = min(len(prefill[il]) for il in range(N_LAYERS))
        for t in range(n_pre):
            for il in range(N_LAYERS):
                for e in prefill[il][t]:
                    access(il, e, count_stats=False)

    for t in range(n_dec):
        for il in range(N_LAYERS):
            for e in decode[il][t]:
                access(il, e, count_stats=True)
    return hits, misses, miss_bytes


def sim_belady_per_layer(decode, per_layer_bytes, budget_bytes):
    """Belady OPT oracle (per-layer proportional budget) over decode sequence."""
    total_model_bytes = sum(b * N_EXPERTS for b in per_layer_bytes)
    hits = misses = miss_bytes = 0
    for il in range(N_LAYERS):
        eb = per_layer_bytes[il]
        layer_budget = budget_bytes * (eb * N_EXPERTS) / total_model_bytes
        cap = max(0, min(N_EXPERTS, int(layer_budget // eb)))
        seq = [e for toks in decode[il] for e in toks]
        n = len(seq)
        # Precompute next occurrence index
        next_pos = [n] * n
        last_seen = {}
        for i in range(n - 1, -1, -1):
            e = seq[i]
            if e in last_seen:
                next_pos[i] = last_seen[e]
            last_seen[e] = i
        cache = set()
        # max-heap of (-next_use, expert)
        heap = []
        latest_next = {}
        for i, e in enumerate(seq):
            nxt = next_pos[i]
            if cap == 0:
                misses += 1
                miss_bytes += eb
                continue
            if e in cache:
                hits += 1
                latest_next[e] = nxt
                heapq.heappush(heap, (-nxt, e))
            else:
                misses += 1
                miss_bytes += eb
                if len(cache) >= cap:
                    while heap:
                        neg_u, cand = heapq.heappop(heap)
                        if cand in cache and latest_next.get(cand) == -neg_u:
                            cache.remove(cand)
                            break
                cache.add(e)
                latest_next[e] = nxt
                heapq.heappush(heap, (-nxt, e))
    return hits, misses, miss_bytes


def sim_mtp_window_unique(decode, K=4):
    """
    For consecutive K-token windows (simulating MTP T=K verification),
    compute exact mean unique experts per layer per K-token step,
    plus cache miss bytes when all K tokens' unique misses are deduplicated!
    """
    n_dec = min(len(decode[il]) for il in range(N_LAYERS))
    n_win = n_dec // K
    if n_win == 0:
        return 0.0, 0.0
    total_uniq = 0
    for w in range(n_win):
        for il in range(N_LAYERS):
            s = set()
            for t in range(w * K, (w + 1) * K):
                s.update(decode[il][t])
            total_uniq += len(s)
    mean_uniq_per_layer = total_uniq / (n_win * N_LAYERS)
    mean_uniq_per_tok = mean_uniq_per_layer / K
    return mean_uniq_per_layer, mean_uniq_per_tok


def sim_mtp_global_lru(prefill, decode, per_layer_bytes, budget_bytes, K=4):
    """
    Simulate MTP T=K batch verification with global LRU cache:
    Within each K-token verification pass, unique experts per layer are fetched ONCE!
    Returns (total_slot_evals, unique_miss_bytes_per_step, unique_misses_per_layer).
    """
    n_dec = min(len(decode[il]) for il in range(N_LAYERS))
    n_win = n_dec // K
    cache = collections.OrderedDict()
    used_bytes = 0

    def access_set(il, experts_set, count_stats=True):
        nonlocal used_bytes, total_miss_bytes, total_unique_misses, total_unique_evals
        eb = per_layer_bytes[il]
        if count_stats:
            total_unique_evals += len(experts_set)
        for e in experts_set:
            key = (il, e)
            if key in cache:
                cache.move_to_end(key)
            else:
                if count_stats:
                    total_unique_misses += 1
                    total_miss_bytes += eb
                if eb <= budget_bytes:
                    while used_bytes + eb > budget_bytes and cache:
                        _, evicted_b = cache.popitem(last=False)
                        used_bytes -= evicted_b
                    cache[key] = eb
                    used_bytes += eb

    total_miss_bytes = total_unique_misses = total_unique_evals = 0
    if budget_bytes > 0:
        n_pre = min(len(prefill[il]) for il in range(N_LAYERS))
        for t in range(n_pre):
            for il in range(N_LAYERS):
                access_set(il, set(prefill[il][t]), count_stats=False)

    for w in range(n_win):
        for il in range(N_LAYERS):
            s = set()
            for t in range(w * K, (w + 1) * K):
                s.update(decode[il][t])
            access_set(il, s, count_stats=True)
    return n_win, total_unique_evals, total_unique_misses, total_miss_bytes


def project_alexduo_tps(
    miss_mb_per_tok: float,
    hit_mb_per_tok: float,
    dense_ms: float = 8.23,       # 3-bit dense backbone (10.98 ms for LUT4)
    gdn_ms: float = 1.51,         # Measured 30L GDN FP32 on iPhone-A20-Pro
    qsa_ms: float = 1.25,         # Measured 10L QSA kv8 (24K-64K) on iPhone-A20-Pro
    nand_gb_s: float = 4.00,      # Measured F_NOCACHE cold NAND on iPhone-A20-Pro
    gpu_moe_gb_s: float = 68.5,   # Measured Metal resident MoE on iPhone-A20-Pro
    overlap_eff: float = 0.75,    # Fraction of GPU MoE + Dense hidden behind NAND misses
):
    """
    Overlap-aware iPhone-A20-Pro (A20 Pro) latency model calibrated directly to real
    measured iPhone-A20-Pro numbers (bench_ssd_moe_2x16 + bench_qwen4_dense_qsa):
      - Resident GPU MoE time = hit_mb / gpu_moe_gb_s
      - Cold NAND miss stream + NEON compute = miss_mb / nand_gb_s (NEON overlaps NAND)
      - Dense + GDN + QSA runs in parallel with next/current layer NAND misses on ANE/GPU:
        In our single-CB iPhone-A20-Pro measurement at 38% cache, 15.17 ms MoE + ~10.98 ms dense
        yields ~26–29 ms total. Here we model per-layer critical path conservatively:
          MoE_step = max(nand_ms, gpu_moe_ms) + 0.25 * min(nand_ms, gpu_moe_ms)
          Total_ms = dense_ms + gdn_ms + qsa_ms + MoE_step  (conservative: ZERO dense/NAND overlap)
          Overlapped_ms = gdn_ms + qsa_ms + max(dense_ms + gpu_moe_ms, nand_ms) + 0.15 * min(dense_ms + gpu_moe_ms, nand_ms)
    Returns (conservative_tps, overlapped_tps, conservative_ms, overlapped_ms, nand_ms).
    """
    nand_ms = (miss_mb_per_tok / 1000.0) / nand_gb_s * 1000.0
    gpu_moe_ms = (hit_mb_per_tok / 1000.0) / gpu_moe_gb_s * 1000.0
    moe_step_ms = max(nand_ms, gpu_moe_ms) + (1.0 - overlap_eff) * min(nand_ms, gpu_moe_ms)
    cons_ms = dense_ms + gdn_ms + qsa_ms + moe_step_ms
    # Cross-engine overlap (CoreAI ANE dense + GPU/NEON NAND MoE)
    ovl_ms = gdn_ms + qsa_ms + max(dense_ms + gpu_moe_ms, nand_ms) + 0.15 * min(dense_ms + gpu_moe_ms, nand_ms)
    return 1000.0 / cons_ms, 1000.0 / ovl_ms, cons_ms, ovl_ms, nand_ms


def project_alexduo_mtp_tps(
    miss_mb_per_step: float,
    hit_mb_per_step: float,
    mean_accepted: float = 3.07,  # Dec 7 updated MTP (3 drafts -> mean 3.07 tok/step)
    dense_t4_ms: float = 16.5,    # Dual-ANE T=4 (vs 24.83 ms measured LUT4 GPU T=4)
    mtp_draft3_ms: float = 4.5,   # 3x single-layer MTP drafts (98K vocab slice)
    gdn_t4_ms: float = 2.2,       # 30L GDN T=4
    qsa_t4_ms: float = 1.9,       # 10L QSA T=4
    nand_gb_s: float = 4.00,
    gpu_moe_t4_gb_s: float = 79.8,# Measured Metal T=4 MoE on iPhone-A20-Pro
):
    nand_ms = (miss_mb_per_step / 1000.0) / nand_gb_s * 1000.0
    gpu_moe_ms = (hit_mb_per_step / 1000.0) / gpu_moe_t4_gb_s * 1000.0
    moe_ms = max(nand_ms, gpu_moe_ms) + 0.25 * min(nand_ms, gpu_moe_ms)
    cons_step_ms = dense_t4_ms + gdn_t4_ms + qsa_t4_ms + mtp_draft3_ms + moe_ms
    ovl_step_ms = gdn_t4_ms + qsa_t4_ms + mtp_draft3_ms + max(dense_t4_ms + gpu_moe_ms, nand_ms) + 0.15 * min(dense_t4_ms + gpu_moe_ms, nand_ms)
    return mean_accepted / (cons_step_ms / 1000.0), mean_accepted / (ovl_step_ms / 1000.0), cons_step_ms, ovl_step_ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+", help="One or more Q4RT .bin trace files")
    ap.add_argument(
        "--ista-alloc",
        default="/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/ista_iq2s_2.75bpw_allocation.txt",
    )
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    formats = build_format_profiles(Path(args.ista_alloc))
    print("=== Routed Expert Total Sizes (40L x 256E = 10,240 experts, 32.212B params) ===")
    for name, plb in formats.items():
        tot_gb = sum(b * N_EXPERTS for b in plb) / 1e9
        avg_kb = sum(plb) / N_LAYERS / 1024.0
        print(f"  {name:30s}: {tot_gb:6.2f} GB total  (avg {avg_kb:7.1f} KiB/expert, min {min(plb)/1024:.0f} / max {max(plb)/1024:.0f} KiB)")

    # Concatenate all traces for combined analysis, AND print per-trace stats
    all_prefill = [[] for _ in range(N_LAYERS)]
    all_decode = [[] for _ in range(N_LAYERS)]
    per_trace_summary = {}

    for tp in args.traces:
        p = Path(tp)
        recs = read_trace(p)
        pre, dec, mtp = extract_decode_and_prefill(recs)
        n_pre = min(len(pre[il]) for il in range(N_LAYERS))
        n_dec = min(len(dec[il]) for il in range(N_LAYERS))
        print(f"\n=== Trace: {p.name} (prefill={n_pre} tok, decode={n_dec} tok, mtp_calls={len(mtp)}) ===")
        uniq_per_layer = [len({e for toks in dec[il] for e in toks}) for il in range(N_LAYERS)]
        # Top-K static coverage across decode tokens
        cov = {}
        for k in (16, 32, 48, 64, 80, 96, 128):
            tot_c = tot_n = 0
            for il in range(N_LAYERS):
                cnt = collections.Counter(e for toks in dec[il] for e in toks)
                tot_n += sum(cnt.values())
                tot_c += sum(v for _, v in cnt.most_common(k))
            cov[k] = 100.0 * tot_c / max(1, tot_n)
        print(
            f"  Unique experts visited/layer (decode): min={min(uniq_per_layer)}, "
            f"median={sorted(uniq_per_layer)[20]}, mean={sum(uniq_per_layer)/N_LAYERS:.1f}, max={max(uniq_per_layer)} / 256"
        )
        print(
            "  Static Top-K coverage: "
            + ", ".join(f"top-{k}={cov[k]:.1f}%" for k in (32, 48, 64, 80, 96, 128))
        )
        for K in (2, 3, 4):
            mu_l, mu_t = sim_mtp_window_unique(dec, K=K)
            print(f"  Consecutive T={K} window unique experts/layer: {mu_l:.2f} / {8*K} ({mu_l/(8*K)*100:.1f}% of naive, {mu_t:.2f} unique E/tok)")

        # Layer band uniqueness (early L00-05, mid L06-31, late L32-39)
        b_early = sum(uniq_per_layer[0:6]) / 6
        b_mid = sum(uniq_per_layer[6:32]) / 26
        b_late = sum(uniq_per_layer[32:40]) / 8
        print(f"  Mean unique experts by band: L00-05={b_early:.1f}, L06-31={b_mid:.1f}, L32-39={b_late:.1f}")

        per_trace_summary[p.name] = {
            "n_prefill": n_pre,
            "n_decode": n_dec,
            "uniq_per_layer": uniq_per_layer,
            "static_top_k_pct": cov,
        }
        for il in range(N_LAYERS):
            all_prefill[il].extend(pre[il])
            all_decode[il].extend(dec[il])

    total_dec_tok = min(len(all_decode[il]) for il in range(N_LAYERS))
    print(f"\n=====================================================================")
    print(f"COMBINED WORKLOAD ({len(args.traces)} traces, {total_dec_tok} total decode tokens)")
    print(f"=====================================================================")
    mu4_l, mu4_t = sim_mtp_window_unique(all_decode, K=4)
    print(f"Combined T=4 consecutive unique experts/layer: {mu4_l:.2f} / 32 ({mu4_l/32*100:.1f}% -> {32/mu4_l:.2f}x dedup)")

    # Sweep wired GPU cache budgets (GB)
    budgets_gb = [0.0, 2.0, 2.5, 3.0, 3.2, 3.5]
    results_json = {"per_trace": per_trace_summary, "combined_decode_tokens": total_dec_tok, "matrix": []}

    print(
        f"\n{'Format':28s} | {'Bank':>5s} | {'LRU%':>5s} | {'gLRU%':>5s} | {'SLRU%':>5s} | {'OPT%':>5s} | "
        f"{'MissMB/t':>8s} | {'T=1 (cons/ovl)':>15s} | {'MTP4 (cons/ovl)':>15s}"
    )
    print("-" * 116)

    for fmt_name, plb in formats.items():
        avg_eb_mb = (sum(plb) / N_LAYERS) / 1e6
        tot_tok_mb = avg_eb_mb * N_LAYERS * TOP_K  # total routed MB touched per token (approx)
        for bgb in budgets_gb:
            bbytes = int(bgb * 1e9)
            h_lru, m_lru, mb_lru = sim_per_layer_lru(all_prefill, all_decode, plb, bbytes)
            h_glru, m_glru, mb_glru = sim_global_lru(all_prefill, all_decode, plb, bbytes)
            h_lfu, m_lfu, mb_lfu = sim_global_lfu_decay(all_prefill, all_decode, plb, bbytes)
            h_opt, m_opt, mb_opt = sim_belady_per_layer(all_decode, plb, bbytes)

            tot = h_glru + m_glru
            p_lru = 100.0 * h_lru / tot
            p_glru = 100.0 * h_glru / tot
            p_lfu = 100.0 * h_lfu / tot
            p_opt = 100.0 * h_opt / tot

            # Use Global LFU-Decay (realistic Flash-MoE / ds4 hotness+aging policy) for MB/tok & tok/s
            miss_mb_tok = (mb_lfu / 1e6) / total_dec_tok
            # Exact total bytes touched per decode token
            exact_tot_mb_tok = sum(len(all_decode[il]) * TOP_K * plb[il] for il in range(N_LAYERS)) / 1e6 / total_dec_tok
            hit_mb_tok = max(0.0, exact_tot_mb_tok - miss_mb_tok)

            c_tps, o_tps, c_ms, o_ms, nand_ms = project_alexduo_tps(miss_mb_tok, hit_mb_tok)

            # MTP T=4 global LRU miss MB/step
            n_win, u_evals, u_misses, u_miss_b = sim_mtp_global_lru(all_prefill, all_decode, plb, bbytes, K=4)
            mtp_miss_mb_step = (u_miss_b / 1e6) / max(1, n_win)
            mtp_tot_mb_step = (u_evals * (sum(plb) / N_LAYERS) / 1e6) / max(1, n_win)
            mtp_hit_mb_step = max(0.0, mtp_tot_mb_step - mtp_miss_mb_step)
            mc_tps, mo_tps, _, _ = project_alexduo_mtp_tps(mtp_miss_mb_step, mtp_hit_mb_step)

            print(
                f"{fmt_name:28s} | {bgb:4.1f}G | {p_lru:4.1f}% | {p_glru:4.1f}% | {p_lfu:4.1f}% | {p_opt:4.1f}% | "
                f"{miss_mb_tok:8.1f} | {c_tps:6.1f} / {o_tps:5.1f} t/s | {mc_tps:6.1f} / {mo_tps:5.1f} t/s"
            )
            results_json["matrix"].append({
                "format": fmt_name,
                "bank_gb": bgb,
                "lru_hit_pct": round(p_lru, 2),
                "glru_hit_pct": round(p_glru, 2),
                "lfu_hit_pct": round(p_lfu, 2),
                "opt_hit_pct": round(p_opt, 2),
                "miss_mb_per_tok": round(miss_mb_tok, 2),
                "alexduo_t1_cons_tps": round(c_tps, 2),
                "alexduo_t1_ovl_tps": round(o_tps, 2),
                "mtp4_miss_mb_per_step": round(mtp_miss_mb_step, 2),
                "alexduo_mtp4_cons_tps": round(mc_tps, 2),
                "alexduo_mtp4_ovl_tps": round(mo_tps, 2),
            })
        print("-" * 116)

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(results_json, f, indent=2)
        print(f"Saved JSON summary to {args.json_out}")


if __name__ == "__main__":
    main()
