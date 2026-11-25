"""PP2 inside the served V8 prefill (25 Nov 2026, branch RDMA). V8PrefillPP2 is v8_engine.V8Prefill with run() split
across two Macs: this Mac (the decoding one, whose bridge holds all 64 layers) runs layers [0, PP2_SPLIT) through the
shared schedule (pp2_stage.schedule, the served per-layer work), streams every 64-row block's residual to the stage-B
server (pp2_run.py serve-b on m6b, layers [PP2_SPLIT, 64)), and applies what comes back:
  * B's KV rows [p0, p0 + n_pad) -> the bridge's INT8 KV segments (what decode and later prefills read);
  * B's own e4m3 V-copy rows -> this GPU engine's V copy (later local continuations stay exact);
  * B's DeltaNet states -> this GPU engine (v8_set_state), then the served _handover writes every layer's state into
    the bridge, exactly as after a local run;
  * B's tap features (wanted blocks only) and snapshot captures, merged with the local ones in position order;
  * the last token's hidden -> the head here (no head weights on m6b).
Warm continuations (p0 > 0): B's KV rows [remote_ok, p0) and its layers' DeltaNet states at p0 are first pushed from
the bridge (decode and local runs wrote them here); m6b refills its V copy from those INT8 rows like the single-Mac
engine does. rewind(pos) lowers remote_ok. Spans shorter than PP2_MIN, or with the stage-B server unreachable, run
locally (super().run); a failure inside a PP2 run raises, and the server's existing fallback continues on the bridge.
Env: PP2_PEER (host), PP2_PORT (18765), PP2_SPLIT (32), PP2_MIN (1024 tokens), PP2_RETRY_S (60).
"""
import os
import queue
import threading
import time

import numpy as np

import pp2_net as N
import pp2_stage as P
from v8_engine import NL, TP, V8Prefill


class V8PrefillPP2(V8Prefill):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.peer = os.environ["PP2_PEER"]
        self.port = int(os.environ.get("PP2_PORT", "18765"))
        self.split = int(os.environ.get("PP2_SPLIT", "32"))
        self.pp2_min = int(os.environ.get("PP2_MIN", "1024"))
        self.retry_s = float(os.environ.get("PP2_RETRY_S", "60"))
        self.b_att = [L for L in self.att if L >= self.split]
        self.b_gdn = [L for L in self.gdn if L >= self.split]
        self.remote_ok = 0      # B's KV rows [0, remote_ok) on the stage-B Mac equal the bridge's
        self.sock, self.down_until = None, 0.0
        self.pp2_runs = 0
        self.check = os.environ.get("PP2_CHECK", "0") == "1"
        self.log(f"pp2: PP2 on: layers {self.split}-{NL - 1} on {self.peer}:{self.port}, spans >= {self.pp2_min} tokens")

    # ---- connection ----
    def _conn(self):
        if self.sock is None:
            self.sock = N.connect(self.peer, self.port, timeout=5)
            self.remote_ok = 0
            self.log(f"pp2: connected to stage B {self.peer}:{self.port}")
        return self.sock

    def _drop(self, why):
        try:
            if self.sock is not None:
                self.sock.close()
        except OSError:
            pass
        self.sock, self.remote_ok = None, 0
        self.down_until = time.time() + self.retry_s
        self.log(f"pp2: stage B dropped ({why}); local V8 for {self.retry_s:.0f} s")

    def rewind(self, pos):
        super().rewind(pos)
        self.remote_ok = min(self.remote_ok, pos)

    # ---- the bridge's KV / state views ----
    def _starts(self):
        return self.KC.seg_starts(self.mb.kv_seg, self.mb.cap(self.mb.ctx))

    def _kv_views(self, layers):
        mb, out = self.mb, {}
        ns = len(self._starts()) - 1
        for L in layers:
            ci, j = self._where(L)
            out[L] = [(mb.kv[ci][f"k{j}_{gi}"][1], mb.kv[ci][f"v{j}_{gi}"][1], mb.kv[ci][f"ks{j}_{gi}"][1],
                       mb.kv[ci][f"vs{j}_{gi}"][1]) for gi in range(ns)]
        return out

    def _kv_read(self, layers, r0, r1):
        starts, out = self._starts(), {}
        for L, segs in self._kv_views(layers).items():
            parts = [[], [], [], []]
            for gi, (kn, vn, ksn, vsn) in enumerate(segs):
                s0, s1 = starts[gi], starts[gi + 1]
                a, b = max(r0, s0), min(r1, s1)
                if a >= b:
                    continue
                parts[0].append(np.array(kn[:, :, a - s0:b - s0]))
                parts[1].append(np.array(vn[:, a - s0:b - s0, :]))
                parts[2].append(np.array(ksn[:, a - s0:b - s0]))
                parts[3].append(np.array(vsn[:, a - s0:b - s0]))
            out[L] = tuple(np.concatenate(x, 2 if i == 0 else 1) for i, x in enumerate(parts))
        return out

    def _push(self, s, p0):
        """Warm start: B's KV rows [remote_ok, p0) and B's DeltaNet states at p0, from the bridge, to stage B."""
        mb, r0 = self.mb, min(self.remote_ok, p0)
        arrays = {}
        if p0 > r0:
            for L, (k_, v_, ks_, vs_) in self._kv_read(self.b_att, r0, p0).items():
                arrays.update({f"k{L}": k_, f"v{L}": v_, f"ks{L}": ks_, f"vs{L}": vs_})
        for L in self.b_gdn:
            ci, j = self._where(L)
            cur = mb.chunks[ci]["stw"][mb.par]
            arrays[f"conv{L}"] = np.ascontiguousarray(cur[f"conv{j}"][:3], np.float16)
            arrays[f"rec{L}"] = np.ascontiguousarray(cur[f"rec{j}"], np.float16).reshape(48, 128, 128)
        t = time.perf_counter()
        N.send_msg(s, "sync", {"p0": p0, "r0": r0}, arrays)
        tag, meta, _ = N.recv_msg(s)
        assert tag == "synced", tag
        return {"push_rows": p0 - r0, "push_mb": round(sum(x.nbytes for x in arrays.values()) / 1e6, 1),
                "push_s": round(time.perf_counter() - t, 4)}

    def _vcheck(self, p0, n):
        """PP2_CHECK=1: B's V-copy rows [p0, p0 + n) here (e4m3) against the bridge's INT8 V x scale, per layer the mean
        relative error. Own or converted rows: e4m3 rounding (a few %); stale or misplaced rows: ~1."""
        lut = np.zeros(256, np.float32)
        for b in range(256):
            sg, e, m = b >> 7, (b >> 3) & 15, b & 7
            v = (m / 8) * 2.0 ** -6 if e == 0 else (np.nan if (e == 15 and m == 7) else (1 + m / 8) * 2.0 ** (e - 7))
            lut[b] = -v if sg else v
        worst = 0.0
        rows = self._kv_read(self.b_att, p0, p0 + n)
        for L in self.b_att:
            vc = P.vcopy_view(self.g, L, self.lmax)[:, p0:p0 + n, :]
            got = lut[np.concatenate([vc[0::2], vc[1::2]], axis=2)]
            ref = rows[L][1].astype(np.float32) * rows[L][3].astype(np.float32)[:, :, None]
            worst = max(worst, float(np.nanmean(np.abs(got - ref)) / max(float(np.mean(np.abs(ref))), 1e-12)))
        return worst

    # ---- the run ----
    def run(self, ids, p0, ingest=None, decode_room=64, snap_at=(), on_snap=None):
        if len(ids) < self.pp2_min or time.time() < self.down_until or self.APJ or p0 % (2 * TP):
            return super().run(ids, p0, ingest, decode_room, snap_at, on_snap)
        try:
            s = self._conn()
        except OSError as e:
            self._drop(f"connect: {e}")
            return super().run(ids, p0, ingest, decode_room, snap_at, on_snap)
        try:
            return self._run_pp2(s, ids, p0, ingest, decode_room, snap_at, on_snap)
        except Exception as e:  # noqa: BLE001
            self._drop(f"{type(e).__name__}: {str(e)[:120]}")
            raise

    def _run_pp2(self, s, ids, p0, ingest, decode_room, snap_at, on_snap):
        mb, g = self.mb, self.g
        n = len(ids)
        assert n > 0 and self.can_start(p0, n), (p0, n)
        t_in = time.perf_counter()
        n_pad = -(-n // (2 * TP)) * 2 * TP
        ids = list(ids) + [ids[-1]] * (n_pad - n)
        if p0 == 0:
            g.v8_reset()
            self.gpu_pos = 0
        assert self.gpu_pos == p0, f"GPU state at {self.gpu_pos}, run from {p0}: sync_from_bridge first"
        assert mb.fit(p0 + n_pad + decode_room), "context too small"
        if self.kv8:
            self._register_segments()
        t_f, f0 = time.perf_counter(), 0
        if self.k8v16 and p0 > 0:
            if self.fill_from:
                f0 = min(self.v16_ok, p0) // TP * TP
                assert g.v8_kv8_v16_fill_from(f0, p0) >= 0, "K8V16 fill failed"
            else:
                assert g.v8_kv8_v16_fill(p0) >= 0, "K8V16 fill failed"
            self.v16_ok = p0
        t_f = time.perf_counter() - t_f
        push = self._push(s, p0) if p0 > 0 else {"push_rows": 0, "push_mb": 0.0, "push_s": 0.0}
        want = (lambda a_, n_: True) if ingest is None else getattr(ingest, "wants", lambda a_, n_: True)
        nb = n_pad // TP
        wblocks = [k for k in range(nb) if k * TP < n and want(p0 + k * TP, TP)]
        wset = set(wblocks)
        N.send_msg(s, "job", {"n": n, "p0": p0, "snap_at": [int(x) for x in snap_at], "want": wblocks, "kv": True,
                              "kv_pad": True, "states": True, "v16": bool(self.k8v16), "taps": True})
        sq, sent = queue.Queue(), {"s": 0.0, "err": None}

        def sender():
            try:
                while True:
                    it = sq.get()
                    if it is None:
                        return
                    t = time.perf_counter()
                    N.send_msg(s, "blk", {"k": it[0]}, {"h": it[1]})
                    sent["s"] += time.perf_counter() - t
            except Exception as e:  # noqa: BLE001
                sent["err"] = e
        th = threading.Thread(target=sender, daemon=True)
        th.start()
        emb, blocks = mb.emb, [ids[i:i + TP] for i in range(0, n_pad, TP)]
        t0 = time.perf_counter()
        try:
            ra = P.schedule(self, list(range(self.split)), n, p0, lambda k: np.asarray(emb[blocks[k]], np.float16),
                            sink=lambda k, h: sq.put((k, h)), taps=[t for t in self.taps if t < self.split],
                            want=lambda k: k in wset, snap_at=snap_at, gdn=self.gdn)
        finally:
            sq.put(None)
            th.join()
        t_a = time.perf_counter()
        if sent["err"] is not None:
            raise sent["err"]
        tag, rb, ar = N.recv_msg(s)
        assert tag == "result", (tag, rb)
        t1 = time.perf_counter()
        # ---- apply stage B's part ----
        P.write_kv_rows(self._kv_views(self.b_att), self._starts(), p0,
                        {L: (ar[f"k{L}"], ar[f"v{L}"], ar[f"ks{L}"], ar[f"vs{L}"]) for L in self.b_att})
        if self.k8v16:
            for L in self.b_att:
                vc = ar[f"vc{L}"]
                P.vcopy_view(g, L, self.lmax)[:, p0:p0 + vc.shape[1], :] = vc
        if self.check and self.k8v16:
            e = self._vcheck(p0, n)
            self.log(f"pp2: check: B V-copy rows [{p0}, {p0 + n}) vs INT8 x scale: mean rel err (worst layer) {e:.4f}")
            assert e < 0.25, f"PP2 V-copy rows look stale: {e:.3f}"
        for L in self.b_gdn:
            c_, r_ = np.ascontiguousarray(ar[f"conv{L}"]), np.ascontiguousarray(ar[f"rec{L}"])
            assert g.v8_set_state(L, c_.ctypes.data, r_.ctypes.data) == 0
        self._handover(p0, n)
        self.gpu_pos = p0 + n
        self.v16_ok = p0 + n
        self.remote_ok = p0 + n
        self.pp2_runs += 1
        caps = {sp: dict(ra["caps"].get(sp, {})) for sp in snap_at}
        for sp in snap_at:
            for L in self.b_gdn:
                caps[sp][L] = (ar[f"cap{sp}_conv{L}"], ar[f"cap{sp}_rec{L}"])
        feats = {k: dict(v) for k, v in ra["feats"].items()}
        for k in wblocks:
            for L in self.taps:
                if L >= self.split and f"tap{L}_{k}" in ar:
                    feats.setdefault(k, {})[L] = ar[f"tap{L}_{k}"]
        pend_snaps = sorted(snap_at)
        for k in range((n + TP - 1) // TP):
            while pend_snaps and pend_snaps[0] <= p0 + k * TP:
                sp = pend_snaps.pop(0)
                if on_snap is not None:
                    on_snap(sp, self._snap_dict(sp, caps[sp]))
            if ingest is not None and k in feats and all(L in feats[k] for L in self.taps):
                m = min(TP, n - k * TP)
                ingest(np.concatenate([feats[k][L][:m] for L in self.taps], axis=1), np.arange(p0 + k * TP, p0 + k * TP + m))
        hx = self.hx.np
        hx[:] = 0
        hx[0, :, 0, 0] = ar["last_h"]
        self.hplan.run()
        logits = np.array(self.hout["logits"].np[0], np.float32)
        st = {"tokens": n, "padded": n_pad - n, "seconds": t1 - t0, "post_s": time.perf_counter() - t1,
              "setup_s": t0 - t_in, "fill_s": t_f, "fill_rows": (p0 - f0) if self.k8v16 and p0 > 0 else 0,
              "tok_s": n / (t1 - t0), "logits": logits, "pp2": True, "a_s": round(t_a - t0, 4),
              "b_s": rb.get("seconds"), "b_first_wait_s": rb.get("first_block_wait_s"),
              "result_mb": rb.get("result_mb"), "send_busy_s": round(sent["s"], 4), **push}
        self.log(f"pp2: {n} tok at {p0}: {st['seconds']:.2f}s ({st['tok_s']:.0f} tok/s), A {st['a_s']:.2f}s, "
                 f"B {st['b_s']}s (first block wait {st['b_first_wait_s']}s), result {st['result_mb']} MB, "
                 f"push {push['push_rows']} rows / {push['push_mb']} MB in {push['push_s']}s")
        return st
