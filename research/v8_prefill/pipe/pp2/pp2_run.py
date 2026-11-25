"""PP2 driver (25 Nov 2026, branch RDMA).

  selftest  one process, all 64 layers: the unsplit V8 run vs stage A (0-31) then stage B (32-63) fed with A's blocks.
            Must be bit-identical (last hidden, logits, KV rows, DeltaNet states, taps). Times both.
  serve-b   stage B server (m6b): layers 32-63; per job receives 64-row blocks over TCP, runs, returns the last hidden,
            the KV rows and DeltaNet states of its layers (handback) and its tap features.
  run-a     stage A (m6): layers 0-31 + head; streams each block to serve-b as it leaves layer 31; head on the returned
            hidden; optional check against a selftest reference (--ref).

x0 files: [n, 5120] fp16 embedding rows of a prompt (make_x0.py on the Mac that has the embedding table)."""
import argparse
import hashlib
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def setup_paths(a):
    for p in (a.bridge_dir, a.kvc_dir):
        if p:
            sys.path.insert(0, str(Path(p).expanduser()))
    sys.path.insert(0, str(HERE))
    os.environ.setdefault("MPSGRAPH_ANE_BONDED_COMPILE_MODE", "2")
    # the served V8 engine's environment (v8_server_tree.sh / process 3027 on 25 Nov)
    for k, v in {"FUSE": "all", "I8": "1", "I8T": "1", "I8TV": "_k256", "LUTC": "1", "I8A": "1", "I8KV": "1", "TKV": "2048",
                 "QKE": "tg", "F8": "x", "QK8": "1", "LRM": "1", "GDN_SQ": "16", "GDN_SV": "64", "MLP_DS": "1",
                 "MLP_DS_DYN": "0", "MLP_SILU": "tanh", "SILU": "tanh", "V3_KV_IN": "1"}.items():
        os.environ.setdefault(k, v)


def parse_layers(s):
    a, b = (int(x) for x in s.split("-"))
    return list(range(a, b + 1))


def build_stage(a, layers, head=None, log=print):
    import pp2_stage as P
    out = Path(a.work).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    hwx_paths = None
    if a.hwx_map:
        hwx_paths = {int(k): v for k, v in json.loads(Path(a.hwx_map).expanduser().read_text()).items()}
    man, used = P.filter_gpu_manifest(Path(a.gpu_manifest).expanduser(), layers,
                                      out / f"gpu_manifest_L{layers[0]}-{layers[-1]}.json",
                                      tables_dir=Path(a.tables_dir).expanduser() if a.tables_dir else None, hwx_paths=hwx_paths)
    log(f"pp2: GPU manifest {man} (HWX {used})")
    loader = None
    if a.journal:   # the M6's Core AI deployment journal (C/deployment_journal/m6.jsonl), as pkg_entry_probe.py does
        import hashlib
        sys.path.insert(0, "/Users/anemll/Documents/Codex/ios-prefill-20261030/claude_full96_prep/freeze_eight_row_v4")
        import coreai_bridge as B
        import deploy_journal as DJ
        J = DJ.Journal({"driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "plan_sha256": "n/a",
                        "out": "pp2 stage", "mode": "pp2_stage"}, f"pp2-{os.getpid()}-{int(time.time())}")
        dev = DJ.m6_device()

        def loader(path, fns):
            path = Path(path)
            pk = {"path": str(path), "label": f"pp2 {path.name}", "files": [path.name],
                  "main_hash": (path / "main.hash").read_bytes().hex()}
            aid = J.attempt(dev, pk, functions=fns, request={"compute": "ane"})
            t0 = time.time()
            try:
                m = B.Model(str(path), compute="ane")
            except Exception as e:  # noqa: BLE001
                J.result(dev, aid, pk, "failed", error=f"{type(e).__name__}: {e}")
                raise
            J.result(dev, aid, pk, "ok", model_load_s=time.time() - t0)
            return m
    sm = P.StageModel(Path(a.build).expanduser(), layers, a.ctx, head=Path(head).expanduser() if head else None, log=log,
                      loader=loader)
    st = P.V8Stage(sm, man, Path(a.engine_dir).expanduser(), dylib=a.dylib, streams=a.streams, k8v16=bool(a.k8v16),
                   lmax=a.lmax, log=log)
    return sm, st


def jlog(path, rec):
    rec = dict(rec, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    print(json.dumps(rec), flush=True)
    if path:
        with open(Path(path).expanduser(), "a") as f:
            f.write(json.dumps(rec) + "\n")


def same(a, b):
    return bool(np.array_equal(np.asarray(a).view(np.uint8), np.asarray(b).view(np.uint8)))


def sha(x):
    return hashlib.sha1(np.ascontiguousarray(x)).hexdigest()


def cmd_selftest(a):
    """Layers --layers (default 0-63) unsplit vs split at --split (default the middle). x0 feeds the first layer of the
    range (embedding rows; for a range starting past 0 that is a synthetic but deterministic residual, enough for the
    bit-exactness and timing checks). Compared by sha1 per block / layer (no big copies, 32K fits beside the model).
    --save-ref writes <stem>_n<N>.npz (last_h, logits) + .json (sha1 of every KV layer and DeltaNet state)."""
    layers = parse_layers(a.layers)
    L0, L1 = layers[0], layers[-1] + 1
    S = a.split if a.split is not None else L0 + (L1 - L0) // 2
    sm, st = build_stage(a, layers, head=a.head if L1 == 64 else None)
    x0 = np.load(Path(a.x0).expanduser(), mmap_mode="r")
    for n in a.lengths:
        xs = np.ascontiguousarray(x0[:n])
        for rep in range(a.reps):
            fin = {}
            rf = st.run_range(L0, L1, n, x0=xs, sink=lambda k, h: fin.__setitem__(k, sha(h)), keep_taps=False)
            kvf = sm.kv_hashes(0, n)
            stf = {L: [sha(c_), sha(r_)] for L, (c_, r_) in st.states().items()}
            lf = st.head_logits(rf["last_h"]) if sm.head is not None and rf["last_h"] is not None else None
            blocks, fin2 = {}, {}
            ra = st.run_range(L0, S, n, x0=xs, sink=lambda k, h: blocks.__setitem__(k, h), keep_taps=False)
            rb = st.run_range(S, L1, n, src=lambda k: blocks.pop(k), sink=lambda k, h: fin2.__setitem__(k, sha(h)),
                              reset=False, keep_taps=False)
            kvs = sm.kv_hashes(0, n)
            sts = {L: [sha(c_), sha(r_)] for L, (c_, r_) in st.states().items()}
            ls_ = st.head_logits(rb["last_h"]) if sm.head is not None and rb["last_h"] is not None else None
            merged = {k: {**ra["taps"].get(k, {}), **rb["taps"].get(k, {})} for k in set(ra["taps"]) | set(rb["taps"])}
            rec = {"mode": "selftest", "layers": [L0, L1], "split": S, "n": n, "rep": rep,
                   "full_s": round(rf["seconds"], 4), "full_tok_s": round(rf["tok_s"], 1),
                   "a_s": round(ra["seconds"], 4), "b_s": round(rb["seconds"], 4),
                   "a_tok_s": round(ra["tok_s"], 1), "b_tok_s": round(rb["tok_s"], 1),
                   "a_ane_busy_s": round(ra["ane_busy_s"], 4), "b_ane_busy_s": round(rb["ane_busy_s"], 4),
                   "out_same": fin == fin2,
                   "last_h_same": rf["last_h"] is None or same(rf["last_h"], rb["last_h"]),
                   "kv_same": kvf == kvs, "states_same": stf == sts,
                   "taps_same": {k: dict(v) for k, v in merged.items()} == {k: dict(v) for k, v in rf["taps"].items()}}
            if lf is not None:
                rec.update(logits_same=same(lf, ls_), argmax=int(np.argmax(lf)), logits_max=float(lf.max()))
            jlog(a.log, rec)
        if a.save_ref:
            ref = Path(a.save_ref).expanduser()
            stem = ref.with_name(ref.stem + f"_n{n}")
            np.savez(stem.with_suffix(".npz"), last_h=rf["last_h"] if rf["last_h"] is not None else np.zeros(1),
                     logits=lf if lf is not None else np.zeros(1))
            stem.with_suffix(".json").write_text(json.dumps({"kv": {str(L): v for L, v in kvf.items()},
                                                             "states": {str(L): v for L, v in stf.items()},
                                                             "taps": {str(k): v for k, v in rf["taps"].items()}}))


def cmd_serve_b(a):
    """Stage B server. Messages from stage A: "sync" {p0, r0} + KV rows [r0, p0) of this stage's attention layers and
    its DeltaNet states at p0 (warm start); "job" {n, p0, snap_at, want, kv, kv_pad, states, v16, taps} then the
    span's "blk" messages; "bye". A job's "result": last_h, KV rows (k/v/ks/vs<L>, [p0, p0 + n or n_pad)), V-copy rows
    (vc<L>), final DeltaNet states (conv/rec<L>), snapshot captures (cap<pos>_conv/rec<L>), wanted taps (tap<L>_<k>)."""
    import pp2_net as N
    sm, st = build_stage(a, parse_layers(a.layers))
    L0, L1 = sm.layers[0], sm.layers[-1] + 1
    ls = N.listen(a.port)
    jlog(a.log, {"mode": "serve-b", "event": "listening", "port": a.port, "layers": [L0, L1], "ctx": sm.ctx})
    while True:
        s, addr = N.accept(ls)
        jlog(a.log, {"mode": "serve-b", "event": "connected", "peer": str(addr)})
        try:
            while True:
                tag, meta, ar = N.recv_msg(s)
                if tag == "bye":
                    break
                if tag == "sync":
                    t = time.perf_counter()
                    p0, r0 = int(meta["p0"]), int(meta["r0"])
                    kv = {L: (ar[f"k{L}"], ar[f"v{L}"], ar[f"ks{L}"], ar[f"vs{L}"]) for L in sm.att_layers if f"k{L}" in ar}
                    states = {L: (ar[f"conv{L}"], ar[f"rec{L}"]) for L in sm.gdn_layers if f"conv{L}" in ar}
                    st.sync(p0, r0, kv, states)
                    N.send_msg(s, "synced", {"s": round(time.perf_counter() - t, 4)})
                    jlog(a.log, {"mode": "serve-b", "event": "sync", "p0": p0, "r0": r0, "kv_layers": len(kv),
                                 "states": len(states), "s": round(time.perf_counter() - t, 4)})
                    continue
                assert tag == "job", tag
                n, p0 = int(meta["n"]), int(meta.get("p0", 0))
                n_pad = -(-n // 128) * 128
                nb = n_pad // 64
                store, cv, t_first = {}, threading.Condition(), [None]

                def receiver():
                    for _ in range(nb):
                        tg, mt, br = N.recv_msg(s)
                        assert tg == "blk", tg
                        with cv:
                            if t_first[0] is None:
                                t_first[0] = time.perf_counter()
                            store[int(mt["k"])] = br["h"]
                            cv.notify_all()

                def get(k, deadline_s=300.0):
                    t_end = time.perf_counter() + deadline_s
                    with cv:
                        while k not in store:
                            left_s = t_end - time.perf_counter()
                            if left_s <= 0:
                                raise TimeoutError(f"block {k} not received in {deadline_s:.0f} s")
                            cv.wait(timeout=left_s)
                        return store.pop(k)
                wl = meta.get("want")
                wset = set(int(k) for k in wl) if wl is not None else None
                snap_at = [int(x) for x in meta.get("snap_at", [])]
                rt = threading.Thread(target=receiver, daemon=True)
                tj = time.perf_counter()
                rt.start()
                r = st.run_range(L0, L1, n, p0=p0, src=get, reset=(p0 == 0),
                                 want=(lambda k: k in wset) if wset is not None else None, snap_at=snap_at)
                rt.join()
                t_run = time.perf_counter()
                arrays = {"last_h": r["last_h"] if r["last_h"] is not None else np.zeros(1, np.float16)}
                rows = n_pad if meta.get("kv_pad", False) else n
                if meta.get("kv", True):
                    for L, (k_, v_, ks_, vs_) in sm.kv_rows(p0, rows).items():
                        arrays.update({f"k{L}": k_, f"v{L}": v_, f"ks{L}": ks_, f"vs{L}": vs_})
                if meta.get("v16", False):
                    for L, vc in st.vcopy_rows(p0, rows).items():
                        arrays[f"vc{L}"] = vc
                if meta.get("states", True):
                    for L, (c_, r_) in st.states().items():
                        arrays.update({f"conv{L}": c_, f"rec{L}": r_})
                for sp, d in r["caps"].items():
                    for L, (c_, r_) in d.items():
                        arrays.update({f"cap{sp}_conv{L}": c_, f"cap{sp}_rec{L}": r_})
                if meta.get("taps", False):
                    for k, d in r["taps"].items():
                        for L, f in d.items():
                            arrays[f"tap{L}_{k}"] = f
                stats = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                         if k not in ("last_h", "taps", "caps")}
                stats.update(job_s=round(t_run - tj, 4), first_block_wait_s=round((t_first[0] or tj) - tj, 4),
                             result_mb=round(sum(np.asarray(x).nbytes for x in arrays.values()) / 1e6, 1))
                N.send_msg(s, "result", stats, arrays)
                jlog(a.log, {"mode": "serve-b", "event": "job", "p0": p0, **stats})
        except (ConnectionError, OSError) as e:
            jlog(a.log, {"mode": "serve-b", "event": "disconnected", "err": str(e)})
        except Exception as e:  # noqa: BLE001  a failed job: drop the connection, stage A falls back
            jlog(a.log, {"mode": "serve-b", "event": "job_failed", "err": f"{type(e).__name__}: {e}"})
        finally:
            s.close()


def cmd_run_a(a):
    import pp2_net as N
    sm, st = build_stage(a, parse_layers(a.layers), head=a.head)
    L0, L1 = sm.layers[0], sm.layers[-1] + 1
    x0 = np.load(Path(a.x0).expanduser())
    s = N.connect(a.peer, a.port)
    for n in a.lengths:
        for rep in range(a.reps):
            sq = queue.Queue()
            sent = {"bytes": 0, "s": 0.0}

            def sender():
                while True:
                    it = sq.get()
                    if it is None:
                        return
                    k, h = it
                    t = time.perf_counter()
                    N.send_msg(s, "blk", {"k": k}, {"h": h})
                    sent["s"] += time.perf_counter() - t
                    sent["bytes"] += h.nbytes
            t0 = time.perf_counter()
            N.send_msg(s, "job", {"n": n, "p0": 0, "kv": bool(a.kv), "states": bool(a.kv), "taps": bool(a.taps)})
            th = threading.Thread(target=sender, daemon=True)
            th.start()
            ra = st.run_range(L0, L1, n, x0=x0[:n], sink=lambda k, h: sq.put((k, h)))
            t_a = time.perf_counter()
            sq.put(None)
            th.join()
            tag, rb, ar = N.recv_msg(s)
            t_b = time.perf_counter()
            assert tag == "result", tag
            logits = st.head_logits(ar["last_h"]) if sm.head is not None else None
            t_h = time.perf_counter()
            rec = {"mode": "run-a", "n": n, "rep": rep, "wall_s": round(t_b - t0, 4), "tok_s": round(n / (t_b - t0), 1),
                   "a_s": round(ra["seconds"], 4), "a_done_s": round(t_a - t0, 4), "b_s": rb.get("seconds"),
                   "b_job_s": rb.get("job_s"), "b_first_wait_s": rb.get("first_block_wait_s"),
                   "send_mb": round(sent["bytes"] / 1e6, 1), "send_busy_s": round(sent["s"], 4),
                   "result_mb": rb.get("result_mb"), "result_rx_s": round(t_b - t_a, 4), "head_s": round(t_h - t_b, 4)}
            if logits is not None:
                rec.update(argmax=int(np.argmax(logits)), logits_max=float(logits.max()))
            if a.ref:
                rf = Path(a.ref).expanduser()
                stem = rf.with_name(rf.stem + f"_n{n}")
                if stem.with_suffix(".npz").exists():
                    R = np.load(stem.with_suffix(".npz"))
                    rec["last_h_same_as_ref"] = same(R["last_h"], ar["last_h"])
                    if logits is not None and R["logits"].size > 1:
                        rec["logits_same_as_ref"] = same(R["logits"], logits)
                    J = json.loads(stem.with_suffix(".json").read_text())
                    kv_ok = all([sha(ar[f"{p}{L}"]) for p in ("k", "v", "ks", "vs")] == J["kv"][str(L)]
                                for L in range(L1, 64) if f"k{L}" in ar)
                    st_ok = all([sha(ar[f"conv{L}"]), sha(ar[f"rec{L}"])] == J["states"][str(L)]
                                for L in range(L1, 64) if f"conv{L}" in ar)
                    rec.update(handback_kv_same_as_ref=kv_ok, handback_states_same_as_ref=st_ok,
                               handback_n_kv=sum(1 for k in ar if k.startswith("ks")),
                               handback_n_states=sum(1 for k in ar if k.startswith("conv")))
            jlog(a.log, rec)
    N.send_msg(s, "bye")
    s.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["selftest", "serve-b", "run-a"])
    p.add_argument("--build", required=True)
    p.add_argument("--gpu-manifest", required=True)
    p.add_argument("--tables-dir", default=None)
    p.add_argument("--hwx-map", default=None, help="JSON {source HWX index: local model.hwx path}")
    p.add_argument("--engine-dir", required=True)
    p.add_argument("--dylib", default="libgpu_v8_f8q_uwlr.dylib")
    p.add_argument("--bridge-dir", default=None)
    p.add_argument("--kvc-dir", default=None, help="dir of qwen38_kv_cache.py")
    p.add_argument("--head", default=None)
    p.add_argument("--layers", default="0-63")
    p.add_argument("--split", type=int, default=None)
    p.add_argument("--ctx", type=int, default=32768)
    p.add_argument("--lmax", type=int, default=32768)
    p.add_argument("--streams", type=int, default=8)
    p.add_argument("--k8v16", type=int, default=1)
    p.add_argument("--x0", default=None)
    p.add_argument("--lengths", type=lambda s: [int(x) for x in s.split(",")], default=[2048])
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--peer", default="10.1.12.62")
    p.add_argument("--port", type=int, default=18765)
    p.add_argument("--kv", type=int, default=1)
    p.add_argument("--taps", type=int, default=1)
    p.add_argument("--ref", default=None)
    p.add_argument("--save-ref", default=None)
    p.add_argument("--work", default="~/pp2/work")
    p.add_argument("--journal", type=int, default=0, help="1 on the M6: journal every Core AI load")
    p.add_argument("--log", default=None)
    a = p.parse_args()
    setup_paths(a)
    {"selftest": cmd_selftest, "serve-b": cmd_serve_b, "run-a": cmd_run_a}[a.cmd](a)


if __name__ == "__main__":
    main()
