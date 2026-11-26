"""Dual-branch tree verify: the verify replica (m6b; 25 Nov 2026, branch RDMA). A copy of the served target (the
same build, the same runtime patches: dec_split.patch_runtime, tree entries, rung slicing) that verifies the second
tree of every decode cycle while the controller's Mac (m6, dual_tree.py) verifies the first. No drafter, no
prefill engine: its state comes from the controller ("sync") and then follows cycle by cycle.

Messages (pp2_net framing, one TCP connection):
  sync    {pos, pending, ctx, hi, r0, r1} + every chunk's DeltaNet buffers + KV rows [r0, r1)   -> "ok"
  verify  {tok, depth, parent} (8 rows; row 0 = the anchor)                    -> "logits" [8, V] fp32, or "none"
  take    {k1} + the winner's rows 0..k1-1 (dual_common.rows_payload)          (no reply; then accept(k1))
  give    {path} (this side won): compact(path), rows 0..k1-1 + features       -> "rows" (then accept(k1))
  ping                                                                         -> "pong" {pos, ctx, pending}
Run it with the served model arguments plus --plain (no drafter), e.g.
  python dual_replica.py --hf MODEL --model-dir BUILD --ctx 98304 --runtime coreai --kv-cache-dtype auto --plain
and the served environment (SILU, GDN_SQ, ..., TREE=1, RUNG_SLICE)."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PIPE = HERE.parent
V02 = Path(os.environ.get("V8_V02", "/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v02"))
sys.path[:0] = [str(V02 / "scripts"), str(PIPE), str(PIPE / "pp2"), str(HERE)]

import dual_common as DC  # noqa: E402
import pp2_net as N  # noqa: E402


def jlog(path, rec):
    rec = dict(rec, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    print(json.dumps(rec), flush=True)
    if path:
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")


def make_tree_class():
    import tree_verify as TV

    class ReplicaTree(TV.Tree):
        """tree_verify.Tree's verify call and compaction without the drafter (the controller builds the trees)."""

        def __init__(self, mb, log=print):
            self.e, self.log, self.mb = None, log, mb
            ents = set(mb.chunks[0]["fns"])
            self.ctx_t8 = sorted(int(e[3:-1]) * 1024 for e in ents if e.startswith("t8_"))
            assert self.ctx_t8, "no t8_<ctx>k entries: not a dec8t build"
            f = mb.chunks[0]["fns"][f"t8_{self.ctx_t8[0] // 1024}k"]
            for n in ("anc", "ctap"):
                b = f.buffer("input", n)
                mb.inp[n] = (b, b.np)
            mb._plans = {}
            self.split, self.split_ok = None, False
            self.ms, self.lam, self.req, self.rec = {}, 0.05, self._req_stats(), None
    return TV, ReplicaTree


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--dual-port", type=int, default=18766)
    p.add_argument("--dual-log", default=None)
    v, rest = p.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    import qwen38_server as S
    a = S.parse()
    from dec_split import patch_runtime
    patch_runtime()   # one Model per 8-layer package, the entries through the manifest's aliases (as the server)
    t0 = time.time()
    eng = S.Engine(a)
    mb = eng.model
    TV, ReplicaTree = make_tree_class()
    rt = ReplicaTree(mb, S.log)
    if os.environ.get("RUNG_SLICE"):
        import rung_slice
        rung_slice.install(eng, rt, S.log)
    jlog(v.dual_log, {"event": "ready", "load_s": round(time.time() - t0, 1), "ctx": mb.ctx, "ladder": mb.ladder,
                      "P": int(mb.P), "t8": rt.ctx_t8, "port": v.dual_port})
    ls = N.listen(v.dual_port)
    while True:
        s, addr = N.accept(ls)
        jlog(v.dual_log, {"event": "connected", "peer": str(addr)})
        nv = nt = ng = 0
        try:
            while True:
                tag, meta, ar = N.recv_msg(s)
                if tag == "bye":
                    break
                if tag == "sync":
                    t = time.perf_counter()
                    DC.apply_state(mb, meta, ar)
                    N.send_msg(s, "ok", {"pos": int(mb.pos), "ctx": int(mb.ctx), "hi": int(mb.hi), "s": round(time.perf_counter() - t, 4)})
                    jlog(v.dual_log, {"event": "sync", "pos": int(mb.pos), "ctx": int(mb.ctx), "rows": [meta["r0"], meta["r1"]],
                                      "mb": round(sum(x.nbytes for x in ar.values()) / 1e6, 1),
                                      "s": round(time.perf_counter() - t, 4)})
                elif tag == "verify":
                    tok, depth, parent = (np.asarray(meta[k], np.int64) for k in ("tok", "depth", "parent"))
                    if len(tok) == 8 and list(parent) == list(range(-1, 7)):   # a chain (lookup chains, a chain A):
                        out = (mb.call([int(x) for x in tok]), False)             # the served chain entry (v8 / v8s)
                    else:
                        anc, ctap, lo, hi = TV.masks(parent)
                        out = rt.call(tok, depth, anc, ctap, lo, hi)
                    if out is None:
                        N.send_msg(s, "none", {"pos": int(mb.pos), "ctx": int(mb.ctx)})
                        continue
                    lg, split = out
                    nv += 1
                    fp_rows = [int(x) for x in meta.get("fp_rows", [0])]   # row 0 (state guard) + requested shared rows
                    info = {"split": bool(split), "last": mb._last, "pos": int(mb.pos),
                            "fp": {str(r): DC.fingerprint(lg[r]) for r in fp_rows}}
                    if meta.get("ifp"):   # debug: what the call read
                        info["ifp"] = DC.input_fingerprints(mb)
                    if meta.get("mode") == "greedy":   # walk tree B here: only the path goes back
                        path, nxt = DC.greedy_walk(lg, parent, tok, set(int(x) for x in meta.get("stops", [])), S.argmax)
                        N.send_msg(s, "walked", {**info, "path": [int(x) for x in path], "nxt": int(nxt)})
                    else:                              # the requested rows' logits (sampled: B's rows outside tree A)
                        rows = [int(r) for r in meta.get("rows", range(len(tok)))]
                        N.send_msg(s, "logits", {**info, "rows": rows}, {"lg": np.ascontiguousarray(lg[rows], np.float32)})
                elif tag == "take":   # small (K / V rows) first, then the tape rows ("take_big"), then accept
                    k1 = int(meta["k1"])
                    DC.apply_small(mb, ar, k1)
                    tag2, meta2, ar2 = N.recv_msg(s)
                    assert tag2 == "take_big" and int(meta2["k1"]) == k1, (tag2, meta2)
                    DC.apply_big(mb, ar2, k1)
                    mb.accept(k1)
                    nt += 1
                elif tag == "give":
                    path = [int(x) for x in meta["path"]]
                    k1 = len(path)
                    feats = np.array(mb.features(8)[path])
                    rt.compact(path, False)
                    small = DC.rows_small(mb, k1)
                    small["feats"] = feats
                    N.send_msg(s, "rows", {"k1": k1}, small)          # the controller continues on these
                    N.send_msg(s, "rows_big", {"k1": k1}, DC.rows_big(mb, k1))   # applied there during its draft
                    mb.accept(k1)
                    ng += 1
                elif tag == "kvzero":   # newly bound segments the controller never wrote: zero here too
                    DC.zero_kv_rows(mb, int(meta["r0"]), int(meta["r1"]))
                elif tag == "kvrows":   # newly bound segments with data on the controller: copy them
                    DC.apply_state(mb, {**meta, "pos": int(mb.pos), "ctx": int(mb.ctx), "pending": int(mb.pending),
                                        "hi": int(mb.hi)}, {**ar, **{f"s{ci}_{n}": w for ci, ch in enumerate(mb.chunks)
                                                                    for n, w in ch["curw"].items()}})
                elif tag == "hash":   # debug: the whole state's fingerprints (KV rows [0, r1))
                    N.send_msg(s, "hashes", DC.state_fingerprints(mb, meta.get("r1")))
                elif tag == "ping":
                    N.send_msg(s, "pong", {"pos": int(mb.pos), "ctx": int(mb.ctx), "pending": int(mb.pending), "hi": int(mb.hi)})
                else:
                    raise ValueError(f"unknown message {tag}")
        except (ConnectionError, OSError) as e:
            jlog(v.dual_log, {"event": "disconnected", "err": str(e), "verify": nv, "take": nt, "give": ng})
        except Exception as e:  # noqa: BLE001  a broken cycle: drop the connection; the controller resyncs
            import traceback
            jlog(v.dual_log, {"event": "failed", "err": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-1500:]})
        finally:
            s.close()


if __name__ == "__main__":
    main()
