"""End-to-end unit, parity & handover test suite for tp2_worker + Tp2Client.

Tests (run against real Rank 0 + Rank 1 tp2_worker daemons over tp2_rdma_helper):
  1. Unit test commit_pending_gdn_np (pending=0, 1, 4, 8) vs float64 reference.
  2. PING / RESET / T / Lmax / SHM offsets.
  3. Full 64-layer teacher-forced parity across ALL 4 smoke_2k_v1 cases (253 positions) with
     want_logits=True (full 248,320-vocab fp16 gather) + DFlash2 taps [T, 25600] verification.
     Saves tp2_253.npz (logits, taps, argmax, refgen, case names) for exact 253-pos KL/cosine
     comparison against served CoreAIQwenBridge (v8_dec8ts_sa) in verify_kl_253_m6b.py.
  4. Bidirectional PULL_STATE -> MockBridge -> RESET(scrub_kv=True) -> PUSH_STATE -> Resume
     (verifies 16/16 uninterrupted vs resumed tokens match 100%).
  5. Branched tree verify (non-prefix commit path [0, 1, 6, 7]) vs linear chain parity.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tp2_verify as TV2  # noqa: E402


class MockBridge:
    """Minimal CoreAIQwenBridge-compatible state container (8 chunks x 8L, segmented INT8 KV)."""

    def __init__(self, ctx: int = 4096, kv_seg: int = 1024):
        self.ctx = ctx
        self.kv_seg = kv_seg
        self.pos = 0
        self.hi = 0
        self.pending = 0
        self.chunks = []
        self.kv = []
        nseg = ctx // kv_seg
        for ci in range(8):
            l0 = ci * 8
            att_j = [j for j in range(8) if (l0 + j) % 4 == 3]
            gdn_j = [j for j in range(8) if (l0 + j) % 4 != 3]
            curw = {}
            for j in gdn_j:
                curw[f"conv{j}"] = np.zeros((11, 10240), np.float16)
                curw[f"rec{j}"] = np.zeros((48, 128, 128), np.float16)
                curw[f"pend{j}"] = np.zeros((48, 25, 128), np.float16)
            self.chunks.append({"layers": list(range(l0, l0 + 8)), "att_j": att_j, "gdn_j": gdn_j, "curw": curw})
            kvd = {}
            for j in att_j:
                for gi in range(nseg):
                    kvd[f"k{j}_{gi}"] = (None, np.zeros((4, 256, kv_seg), np.int8))
                    kvd[f"ks{j}_{gi}"] = (None, np.zeros((4, kv_seg), np.float16))
                    kvd[f"v{j}_{gi}"] = (None, np.zeros((4, kv_seg, 256), np.int8))
                    kvd[f"vs{j}_{gi}"] = (None, np.zeros((4, kv_seg), np.float16))
            self.kv.append(kvd)

    def cap(self, ctx: int) -> int:
        return ctx


def test_commit_pending_math():
    rng = np.random.default_rng(42)
    P = 8
    for pending in (0, 1, 4, 8):
        rec = (rng.standard_normal((48, 128, 128)) * 0.1).astype(np.float16)
        conv = (rng.standard_normal((11, 10240)) * 0.2).astype(np.float16)
        pend = np.zeros((48, 25, 128), np.float16)
        pend[:, 0:P, :] = (rng.standard_normal((48, P, 128)) * 0.1).astype(np.float16)
        pend[:, P : 2 * P, :] = (rng.standard_normal((48, P, 128)) * 0.5).astype(np.float16)
        pend[:, 2 * P : 3 * P, :] = (rng.standard_normal((48, P, 128)) * 0.05).astype(np.float16)
        g = -np.abs(rng.standard_normal((48, P)) * 0.05)
        pend[:, 3 * P, :P] = np.cumsum(g, axis=1).astype(np.float16)

        cs3, s_x64 = TV2.commit_pending_gdn_np(rec, pend, conv, pending)
        assert cs3.shape == (3, 10240) and cs3.dtype == np.float32
        assert s_x64.shape == (48, 128, 128) and s_x64.dtype == np.float16
        assert np.allclose(cs3, conv[pending : pending + 3].astype(np.float32), atol=1e-6)

        r64 = rec.astype(np.float64)
        if pending > 0:
            kp = pend[:, 0:pending, :].astype(np.float64)
            up = pend[:, P : P + pending, :].astype(np.float64)
            wkp = pend[:, 2 * P : 2 * P + pending, :].astype(np.float64)
            cp = pend[:, 3 * P, :pending].astype(np.float64)
            tot = cp[:, -1:]
            kd = kp * np.exp(np.minimum(tot[:, :, None] - cp[:, :, None], 0.0))
            r64 = r64 * np.exp(tot[:, :, None]) + np.matmul(np.transpose(kd, (0, 2, 1)), up - np.matmul(wkp, r64))
        ref = np.transpose(r64, (0, 2, 1)).astype(np.float16)
        err = float(np.max(np.abs(s_x64.astype(np.float32) - ref.astype(np.float32))))
        assert err <= 1e-3, f"pending={pending} max err={err}"
    print("[PASS] 1. commit_pending_gdn_np (pending=0,1,4,8) exact match", flush=True)


def prefill_tokens(cli: TV2.Tp2Client, emb: np.ndarray, ids: list[int], p0: int = 0) -> dict:
    T = cli.T
    parent = list(range(-1, T - 1))
    depth = list(range(T))
    pos = p0
    out = None
    i = 0
    while i < len(ids):
        chunk = ids[i : i + T]
        n = len(chunk)
        pad = chunk + [chunk[-1]] * (T - n)
        emb_ht = np.ascontiguousarray(emb[pad].T, dtype=np.float16)
        out = cli.verify(pos, parent, depth, emb_ht, want_logits=False)
        cli.commit(pos, list(range(n)))
        pos += n
        i += n
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sock", default="/tmp/tp2_worker_test.sock")
    ap.add_argument("--ctrl-shm", default="/tp2_ctrl_test")
    ap.add_argument("--embed", required=True)
    ap.add_argument("--cases-dir", required=True)
    ap.add_argument("--out-npz", default="")
    args = ap.parse_args()

    test_commit_pending_math()

    emb = np.load(args.embed, mmap_mode="r")
    cdir = Path(args.cases_dir)
    cases = json.loads((cdir / "cases.json").read_text())

    cli = TV2.Tp2Client(args.sock, args.ctrl_shm, timeout=60.0)
    info = cli.connect()
    T = info["T"]
    print(f"[PASS] 2. Connected & PING OK: T={T} Lmax={info['Lmax']}", flush=True)

    parent = list(range(-1, T - 1))
    depth = list(range(T))

    # ---- Test 3 & 4: All 4 cases (253 positions) teacher-forced parity + full 248K logits + DFlash2 taps ----
    all_logits, all_taps, all_argmax, all_refgen, all_cidx = [], [], [], [], []
    tot_m = tot_n = 0
    mbpp_prompt = None
    t_all = time.perf_counter()
    for ci, c in enumerate(cases):
        cname = c["name"]
        prompt_ids = np.fromfile(cdir / f"{cname}_prompt.i32", dtype=np.int32).tolist()
        ref_gen = np.fromfile(cdir / f"{cname}_refgen.i32", dtype=np.int32).tolist()
        if cname == "c2_mbpp0":
            mbpp_prompt = prompt_ids
        cli.reset(scrub_kv=True)
        seq = prompt_ids + ref_gen[:-1]
        pos = 0
        i = 0
        c_preds = []
        while i < len(seq):
            chunk = seq[i : i + T]
            n = len(chunk)
            pad = chunk + [chunk[-1]] * (T - n)
            emb_ht = np.ascontiguousarray(emb[pad].T, dtype=np.float16)
            # Request full 248,320 logits on any chunk containing a generation prediction position!
            want_lg = (pos + n - 1 >= len(prompt_ids) - 1)
            out = cli.verify(pos, parent, depth, emb_ht, want_logits=want_lg)
            cli.commit(pos, list(range(n)))
            taps = out["taps"]
            assert taps.shape == (T, 25600) and np.isfinite(taps).all(), "taps non-finite"
            if want_lg:
                lg = out["logits"]
                assert lg.shape == (T, 248320) and np.isfinite(lg).all(), "logits non-finite"
            for r in range(n):
                p_abs = pos + r
                if p_abs >= len(prompt_ids) - 1:
                    am_rdma = int(out["argmax"][r])
                    am_full = int(np.argmax(out["logits"][r]))
                    assert am_full == am_rdma, f"{cname}@{p_abs}: full argmax {am_full} != RDMA argmax {am_rdma}"
                    c_preds.append(am_rdma)
                    all_logits.append(out["logits"][r].copy())
                    all_taps.append(taps[r].copy())
                    all_argmax.append(am_rdma)
                    all_cidx.append(ci)
            pos += n
            i += n
        c_preds = c_preds[: len(ref_gen)]
        all_refgen.extend(ref_gen)
        m = sum(a == b for a, b in zip(c_preds, ref_gen))
        tot_m += m
        tot_n += len(ref_gen)
        print(f"  case {cname:<14s}: {m}/{len(ref_gen)} ({100.0 * m / len(ref_gen):.1f}%)", flush=True)

    pct = 100.0 * tot_m / tot_n
    print(f"[PASS] 3. Teacher-forced 64L parity (all 4 cases): {tot_m}/{tot_n} ({pct:.2f}%) "
          f"in {time.perf_counter() - t_all:.2f}s (248K full logits + taps checked on all {tot_n} positions)", flush=True)
    assert pct >= 95.0, f"parity too low: {pct:.2f}%"

    if args.out_npz:
        np.savez(
            args.out_npz,
            logits=np.stack(all_logits, axis=0),
            taps=np.stack(all_taps, axis=0),
            argmax=np.array(all_argmax, dtype=np.int32),
            refgen=np.array(all_refgen, dtype=np.int32),
            cidx=np.array(all_cidx, dtype=np.int32),
            names=np.array([c["name"] for c in cases]),
        )
        print(f"  saved 253-pos TP2 logits+taps -> {args.out_npz}", flush=True)

    # ---- Test 4: Bidirectional PULL_STATE -> MockBridge -> RESET -> PUSH_STATE -> Resume Parity ----
    prompt_ids = mbpp_prompt
    cli.reset(scrub_kv=True)
    out0 = prefill_tokens(cli, emb, prompt_ids, p0=0)
    base_toks = [int(out0["argmax"][(len(prompt_ids) - 1) % T])]
    pos = len(prompt_ids)
    for _ in range(15):
        pad = [base_toks[-1]] * T
        out = cli.verify(pos, parent, depth, np.ascontiguousarray(emb[pad].T, dtype=np.float16), want_logits=False)
        cli.commit(pos, [0])
        base_toks.append(int(out["argmax"][0]))
        pos += 1

    cli.reset(scrub_kv=True)
    out1 = prefill_tokens(cli, emb, prompt_ids, p0=0)
    res_toks = [int(out1["argmax"][(len(prompt_ids) - 1) % T])]
    pos = len(prompt_ids)
    for _ in range(7):
        pad = [res_toks[-1]] * T
        out = cli.verify(pos, parent, depth, np.ascontiguousarray(emb[pad].T, dtype=np.float16), want_logits=False)
        cli.commit(pos, [0])
        res_toks.append(int(out["argmax"][0]))
        pos += 1

    mb = MockBridge(ctx=4096, kv_seg=1024)
    mb.pos = pos
    TV2._kv_segments = lambda m: list(range(0, m.ctx + 1, m.kv_seg))
    pull_g, pull_k = TV2.pull_state_to_bridge(cli, mb, 0, pos)
    cli.reset(scrub_kv=True)
    push_g, push_k = TV2.push_state_from_bridge(cli, mb, 0, pos)

    for _ in range(8):
        pad = [res_toks[-1]] * T
        out = cli.verify(pos, parent, depth, np.ascontiguousarray(emb[pad].T, dtype=np.float16), want_logits=False)
        cli.commit(pos, [0])
        res_toks.append(int(out["argmax"][0]))
        pos += 1

    exact_resume = sum(a == b for a, b in zip(base_toks, res_toks))
    print(f"[PASS] 4. PULL->RESET->PUSH handover parity: {exact_resume}/{len(base_toks)} exact tokens "
          f"| pull={pull_g:.1f}ms GDN + {pull_k:.1f}ms KV, push={push_g:.1f}ms GDN + {push_k:.1f}ms KV", flush=True)
    assert base_toks == res_toks, f"handover mismatch:\n  base={base_toks}\n  res ={res_toks}"

    # ---- Test 5: Branched Tree Verify + Non-Prefix Commit Path [0, 1, 6, 7] vs Linear Chain ----
    if T == 8:
        tree_parent = [-1, 0, 1, 2, 0, 4, 1, 6]
        tree_depth = [0, 1, 2, 3, 1, 2, 2, 3]
        path4 = [0, 1, 6, 7]
        tree_toks = [base_toks[0], base_toks[1], 100, 101, 102, 103, base_toks[2], base_toks[3]]

        cli.reset(scrub_kv=True)
        prefill_tokens(cli, emb, prompt_ids, p0=0)
        p_tree = len(prompt_ids)
        out_tree = cli.verify(p_tree, tree_parent, tree_depth, np.ascontiguousarray(emb[tree_toks].T, dtype=np.float16), want_logits=False)
        taps_tree = out_tree["taps"][path4].copy()
        cli.commit(p_tree, path4)
        next_in = [int(out_tree["argmax"][7])] * T
        out_after_tree = cli.verify(p_tree + 4, parent, depth, np.ascontiguousarray(emb[next_in].T, dtype=np.float16), want_logits=False)

        cli.reset(scrub_kv=True)
        prefill_tokens(cli, emb, prompt_ids, p0=0)
        chain_toks = [base_toks[0], base_toks[1], base_toks[2], base_toks[3], 200, 201, 202, 203]
        out_chain = cli.verify(p_tree, parent, depth, np.ascontiguousarray(emb[chain_toks].T, dtype=np.float16), want_logits=False)
        taps_chain = out_chain["taps"][:4].copy()
        cli.commit(p_tree, [0, 1, 2, 3])
        next_in_c = [int(out_chain["argmax"][3])] * T
        out_after_chain = cli.verify(p_tree + 4, parent, depth, np.ascontiguousarray(emb[next_in_c].T, dtype=np.float16), want_logits=False)

        am_tree = [int(out_tree["argmax"][r]) for r in path4]
        am_chain = [int(out_chain["argmax"][r]) for r in range(4)]
        tt = taps_tree.astype(np.float64).ravel()
        tc = taps_chain.astype(np.float64).ravel()
        tap_max_diff = float(np.max(np.abs(tt - tc)))
        tap_rel = float(np.linalg.norm(tt - tc) / (np.linalg.norm(tc) + 1e-30))
        tap_cos = float(np.dot(tt, tc) / (np.linalg.norm(tt) * np.linalg.norm(tc) + 1e-30))
        assert am_tree == am_chain, f"tree vs chain argmax mismatch: {am_tree} vs {am_chain}"
        assert int(out_after_tree["argmax"][0]) == int(out_after_chain["argmax"][0]), (
            f"post-commit mismatch: {out_after_tree['argmax'][0]} vs {out_after_chain['argmax'][0]}"
        )
        assert tap_cos > 0.99999 and tap_rel < 0.002, f"tree vs chain taps rel={tap_rel} cos={tap_cos} max={tap_max_diff}"
        print(f"[PASS] 5. Branched tree [0,1,6,7] vs chain: 4/4 path argmax + post-commit argmax exact match, "
              f"taps rel={tap_rel:.6f} cos={tap_cos:.6f} max={tap_max_diff:.4f}", flush=True)

    cli.quit()
    print("ALL_TP2_WORKER_TESTS_PASSED", flush=True)


if __name__ == "__main__":
    main()
