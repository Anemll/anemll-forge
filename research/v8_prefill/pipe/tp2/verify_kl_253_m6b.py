"""Full 253-position KL, Top-1/Top-5, Logit Cosine & DFlash2 Tap Cosine audit vs served v8_dec8ts_sa (Claude 03:40 #4).

Loads the exact served CoreAIQwenBridge build on m6b (~/pp2/build_sa, already compiled & cached for
anemll-forge/.venv/bin/python — zero new Core AI cache entries, zero m6:8765 touch!) and compares
all 253 teacher-forced positions from tp2_253.npz against the served model's own full logits & taps.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

V02 = "/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v02"
PIPE = "/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/pipe"
sys.path[:0] = [V02 + "/scripts", PIPE]


def softmax_logp(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x64 = x.astype(np.float64)
    m = x64.max()
    z = x64 - m
    lse = np.log(np.sum(np.exp(z)))
    logp = z - lse
    return np.exp(logp), logp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp2-npz", required=True)
    ap.add_argument("--cases-dir", required=True)
    ap.add_argument("--build-dir", default=str(Path("~/pp2/build_sa").expanduser()))
    args = ap.parse_args()

    os.environ.setdefault("MODEL", str(Path("~/Models/anemll-forge-qwen3.8-27B-192K/model").expanduser()))
    os.environ.setdefault("EMBED_NPY", str(Path("~/Models/anemll-forge-qwen3.8-27B-192K/model/embed_tokens_fp16.npy").expanduser()))
    os.environ.setdefault("SILU", "tanh")
    os.environ.setdefault("MLP_SILU", "tanh")
    os.environ.setdefault("GDN_SQ", "16")
    os.environ.setdefault("GDN_SV", "64")
    os.environ.setdefault("MLP_DS", "1")
    os.environ.setdefault("MLP_DS_DYN", "0")
    os.environ.setdefault("V3_KV_IN", "1")
    os.environ.setdefault("V3_PREFILL", "0")
    os.environ.setdefault("RUNTIME", "coreai")
    os.environ.setdefault("MPSGRAPH_ANE_BONDED_COMPILE_MODE", "2")

    from dec_split import patch_runtime
    patch_runtime()
    from qwen38_coreai_model import CoreAIQwenBridge

    tp2 = np.load(args.tp2_npz, allow_pickle=True)
    tp2_lg = tp2["logits"]    # [253, 248320] fp16
    tp2_taps = tp2["taps"]    # [253, 25600] fp16
    tp2_am = tp2["argmax"]    # [253]
    refgen = tp2["refgen"]    # [253]
    cidx = tp2["cidx"]        # [253]
    names = [str(x) for x in tp2["names"]]

    mb = CoreAIQwenBridge(ctx=8192, ladder=[8192], root=Path(args.build_dir), kv_cache_dtype="auto")
    cdir = Path(args.cases_dir)
    cases = json.loads((cdir / "cases.json").read_text())

    srv_lg_list = []
    srv_taps_list = []
    for c in cases:
        cname = c["name"]
        prompt_ids = np.fromfile(cdir / f"{cname}_prompt.i32", dtype=np.int32).tolist()
        ref_gen = np.fromfile(cdir / f"{cname}_refgen.i32", dtype=np.int32).tolist()
        mb.reset()
        seq = prompt_ids + ref_gen[:-1]
        pos = 0
        i = 0
        while i < len(seq):
            blk = seq[i : i + 8]
            n = len(blk)
            lg = mb.call(blk, logits=True)
            feats = mb.features(n)
            mb.accept(n)
            for r in range(n):
                p_abs = pos + r
                if p_abs >= len(prompt_ids) - 1:
                    srv_lg_list.append(lg[r].copy())
                    srv_taps_list.append(feats[r].copy())
            pos += n
            i += n

    srv_lg = np.stack(srv_lg_list[: len(refgen)], axis=0)
    srv_taps = np.stack(srv_taps_list[: len(refgen)], axis=0)

    N = len(refgen)
    kl_st = np.zeros(N, np.float64)
    kl_ts = np.zeros(N, np.float64)
    lcos = np.zeros(N, np.float64)
    tcos = np.zeros(N, np.float64)
    top1_srv_ref = 0
    top1_tp2_srv = 0
    top5_tp2_srv = 0
    top1_tp2_ref = 0
    diffs = []

    for i in range(N):
        sl = srv_lg[i].astype(np.float64)
        tl = tp2_lg[i].astype(np.float64)
        p_s, logp_s = softmax_logp(sl)
        p_t, logp_t = softmax_logp(tl)
        kl_st[i] = float(np.sum(p_s * (logp_s - logp_t)))
        kl_ts[i] = float(np.sum(p_t * (logp_t - logp_s)))
        lcos[i] = float(np.dot(sl, tl) / (np.linalg.norm(sl) * np.linalg.norm(tl) + 1e-30))
        st = srv_taps[i].astype(np.float64)
        tt = tp2_taps[i].astype(np.float64)
        tcos[i] = float(np.dot(st, tt) / (np.linalg.norm(st) * np.linalg.norm(tt) + 1e-30))

        s_am = int(np.argmax(sl))
        t_am = int(tp2_am[i])
        r_am = int(refgen[i])
        if s_am == r_am:
            top1_srv_ref += 1
        if t_am == s_am:
            top1_tp2_srv += 1
        if t_am == r_am:
            top1_tp2_ref += 1
        top5 = np.argpartition(-sl, 5)[:5]
        if t_am in top5:
            top5_tp2_srv += 1
        if t_am != s_am:
            s_gap = float(sl[s_am] - sl[t_am])
            t_gap = float(tl[t_am] - tl[s_am])
            # Also compute position within case
            c_start = int(np.searchsorted(cidx, cidx[i]))
            diffs.append((names[int(cidx[i])], i - c_start, s_am, t_am, r_am, s_gap, t_gap, kl_st[i], lcos[i]))

    print("\n=== FULL 253-POSITION PARITY & KL AUDIT (TP2 64L vs Served v8_dec8ts_sa build_sa) ===")
    print(f"  Served build_sa vs live 8765 refgen top-1: {top1_srv_ref}/{N} ({100.0 * top1_srv_ref / N:.2f}%)")
    print(f"  TP2 vs Served build_sa top-1 agreement:    {top1_tp2_srv}/{N} ({100.0 * top1_tp2_srv / N:.2f}%)")
    print(f"  TP2 vs Served build_sa top-5 agreement:    {top5_tp2_srv}/{N} ({100.0 * top5_tp2_srv / N:.2f}%)")
    print(f"  TP2 vs live 8765 refgen top-1 agreement:   {top1_tp2_ref}/{N} ({100.0 * top1_tp2_ref / N:.2f}%)")
    print(f"  KL(served || TP2): median={np.median(kl_st):.5f}  mean={np.mean(kl_st):.5f}  p90={np.percentile(kl_st, 90):.5f}  p99={np.percentile(kl_st, 99):.5f}  max={np.max(kl_st):.5f}")
    print(f"  KL(TP2 || served): median={np.median(kl_ts):.5f}  mean={np.mean(kl_ts):.5f}  p90={np.percentile(kl_ts, 90):.5f}  p99={np.percentile(kl_ts, 99):.5f}  max={np.max(kl_ts):.5f}")
    print(f"  Logit cosine:      median={np.median(lcos):.6f}  mean={np.mean(lcos):.6f}  min={np.min(lcos):.6f}")
    print(f"  DFlash2 tap cos:   median={np.median(tcos):.6f}  mean={np.mean(tcos):.6f}  min={np.min(tcos):.6f}")

    print("\n  Per-case breakdown:")
    for ci, nm in enumerate(names):
        sel = (cidx == ci)
        n_c = int(sel.sum())
        am_s = np.argmax(srv_lg[sel], axis=1)
        m_c = int((tp2_am[sel] == am_s).sum())
        print(f"    {nm:<15s}: top1={m_c:2d}/{n_c} ({100.0 * m_c / n_c:5.1f}%) | "
              f"KL med={np.median(kl_st[sel]):.5f} mean={np.mean(kl_st[sel]):.5f} max={np.max(kl_st[sel]):.5f} | "
              f"lcos med={np.median(lcos[sel]):.6f} | tap_cos med={np.median(tcos[sel]):.6f}")

    if diffs:
        print(f"\n  All {len(diffs)} top-1 diffs (TP2 vs Served build_sa):")
        for nm, pos_c, s_am, t_am, r_am, s_gap, t_gap, klv, cv in diffs:
            print(f"    {nm}@{pos_c:<3d}: srv={s_am} tp2={t_am} (live8765={r_am}) | "
                  f"srv_gap={s_gap:.3f} tp2_gap={t_gap:.3f} | KL={klv:.5f} lcos={cv:.6f}")


if __name__ == "__main__":
    main()
