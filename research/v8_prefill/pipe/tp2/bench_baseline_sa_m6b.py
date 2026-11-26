"""Same-window like-for-like single-Mac served baseline on m6b (Rule 10 / Blocking #2).
Times the EXACT served build ~/pp2/build_sa (v8_dec8ts_sa: tree8 + super-adapter + rung slices + head_T8)
on m6b in the exact same window as our TP2 Arch 3A runs, using already-compiled Core AI cache entries (0 compiles).
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

V02 = Path("/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v02")
PIPE = Path("/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/pipe")
sys.path[:0] = [str(V02 / "scripts"), str(PIPE), str(PIPE / "dual")]

TREE_PARENT = np.array([-1, 0, 1, 2, 0, 4, 1, 6], np.int64)
TREE_DEPTH = np.array([0, 1, 2, 3, 1, 2, 2, 3], np.int64)
TOK = np.array([1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007], np.int64)


def stats(xs):
    a = np.sort(np.asarray(xs, np.float64))
    n = len(a)
    return float(a[n // 2]), float(a[int(0.1 * n)]), float(a[int(0.9 * n)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=4)
    args = ap.parse_args()

    import qwen38_server as S
    from dec_split import patch_runtime
    import tree_verify as TV

    patch_runtime()
    B = "/Users/anemll/Models/anemll-forge-qwen3.8-27B-192K"
    sys.argv = [
        "bench_baseline_sa_m6b.py",
        "--hf", f"{B}/model",
        "--model-dir", "/Users/anemll/pp2/build_sa",
        "--ctx", "98304",
        "--runtime", "coreai",
        "--kv-cache-dtype", "auto",
        "--plain",
    ]
    a = S.parse()
    t0 = time.perf_counter()
    eng = S.Engine(a)
    mb = eng.model
    print(f"LOADED build_sa in {time.perf_counter() - t0:.2f}s | ctx={mb.ctx} ladder={mb.ladder}", flush=True)

    # Set up ReplicaTree (same as dual_replica.py)
    class RT(TV.Tree):
        def __init__(self, m):
            self.e, self.log, self.mb = None, print, m
            ents = set(m.chunks[0]["fns"])
            self.ctx_t8 = sorted(int(e[3:-1]) * 1024 for e in ents if e.startswith("t8_"))
            f = m.chunks[0]["fns"][f"t8_{self.ctx_t8[0] // 1024}k"]
            for n in ("anc", "ctap"):
                b = f.buffer("input", n)
                m.inp[n] = (b, b.np)
            m._plans = {}
            self.split, self.split_ok = None, False
            self.ms, self.lam, self.req, self.rec = {}, 0.05, self._req_stats(), None

    rt = RT(mb)
    anc, ctap, lo, hi = TV.masks(TREE_PARENT)

    # 1. Measure standalone head_T8 + embedding lookup
    emb = np.load(f"{B}/model/embed_tokens_fp16.npy", mmap_mode="r")
    _ = np.array(emb[TOK])  # warmup page-in
    embed_t = []
    for _ in range(50):
        ts = time.perf_counter()
        _ = np.ascontiguousarray(emb[TOK].T)
        embed_t.append((time.perf_counter() - ts) * 1e6)
    em_med, em_p10, em_p90 = stats(embed_t)
    print(f"SINGLE_SA EMBED_T8: med {em_med:.1f} us (p10 {em_p10:.1f} p90 {em_p90:.1f})", flush=True)

    # Measure head_T8 standalone using mb.head
    h = mb.head
    import coreai_bridge as CB
    hx = h.buffer("input", "x")
    hout = {n_: h.buffer("output", n_) for n_ in h.output_names}
    hplan = CB.Plan([h.bind({"x": hx}, hout)])
    for _ in range(args.warmup):
        hplan.run()
    ht = []
    for _ in range(args.iters * 2):
        ts = time.perf_counter()
        hplan.run()
        ht.append((time.perf_counter() - ts) * 1e3)
    hm, hp10, hp90 = stats(ht)
    print(f"SINGLE_SA HEAD_T8 (Core AI ANE): med {hm:.2f} ms (p10 {hp10:.2f} p90 {hp90:.2f})", flush=True)

    # 2. Measure full 64L + head verify at 8K, 32K, 64K (both tree8 t8_<ctx>k and chain v8_<ctx>k)
    for ctx in (8192, 32768, 65536):
        mb.reset()
        if mb.ctx != ctx:
            mb.resize(ctx)
        mb.pos = min(ctx - 64, max(64, ctx - 256))
        mb.hi = mb.pos
        mb.pending = 0

        # Tree8 verify (64L + head)
        for _ in range(args.warmup):
            rt.call(TOK, TREE_DEPTH, anc, ctap, lo, hi)
            mb.pending = 0
        tt, ct = [], []
        for _ in range(args.iters):
            ts = time.perf_counter()
            rt.call(TOK, TREE_DEPTH, anc, ctap, lo, hi)
            t1 = time.perf_counter()
            rt.compact([0, 1, 6, 7], False)
            mb.accept(4)
            t2 = time.perf_counter()
            tt.append((t1 - ts) * 1e3)
            ct.append((t2 - t1) * 1e3)
            mb.pos -= 4
            mb.hi = mb.pos
        tm, tp10, tp90 = stats(tt)
        cm, cp10, cp90 = stats(ct)
        print(f"SINGLE_SA TREE8 ctx={ctx:5d} (64L+head): med {tm:6.2f} ms (p10 {tp10:6.2f} p90 {tp90:6.2f}) | commit+accept {cm:.2f} ms", flush=True)

        # Chain8 verify (64L + head)
        mb.pending = 0
        for _ in range(args.warmup):
            mb.call(TOK.tolist())
            mb.pending = 0
        vt = []
        for _ in range(args.iters):
            ts = time.perf_counter()
            mb.call(TOK.tolist())
            vt.append((time.perf_counter() - ts) * 1e3)
            mb.pending = 0
        vm, vp10, vp90 = stats(vt)
        print(f"SINGLE_SA CHAIN8 ctx={ctx:5d} (64L+head): med {vm:6.2f} ms (p10 {vp10:6.2f} p90 {vp90:6.2f})", flush=True)


if __name__ == "__main__":
    main()
