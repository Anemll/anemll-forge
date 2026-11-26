"""Dual-branch tree verify, the controller (m6; 25 Nov 2026, branch RDMA; plan: results/25nov/two_mac/PROPOSAL.md
section 3E / 6 / 8, offline gate e0/). Installed over tree_verify's cycle when DUAL_PEER is set (v8_server.py).

Per decode cycle (non-split contexts, i.e. the 8K-64K entries; elsewhere the served cycle):
  draft    the served DFlash2 proposal and tree A (tree_verify.build_tree; the chain entry when A is the chain)
  tree B   the prompt-lookup chain (ngram_draft.lookup over the committed tokens + anchor, >= DUAL_LOOKUP_MIN tokens of
           match) when it adds a node outside A, else the next nodes of the drafter's best-first pool (DUAL_POOL nodes)
           that are not in A, each with its ancestors, 8 rows (dual_common.tree_b; E0 variants d / a). When B would add
           nothing, the replica verifies A itself (it must run one verify call per cycle to stay in step).
  verify   B goes to the replica (m6b, dual_replica.py) first; A runs here at the same time.
  accept   greedy: each tree walked with its own logits (the served walk), the longer path wins (A on ties); sampled:
           tree_verify.walk_sampled over the union tree (a node's logits from A when A has it, else from B), the winner
           is the tree holding the whole accepted path (each tree is prefix-closed).
  commit   A won: compact + accept here, A's rows 0..k sent ("take"). B won: the replica compacts and sends its rows and
           tap features ("give"), written into this bridge's buffers, then the drafter context and accept here.
Any replica error degrades the cycle to tree A alone (A's rows are still in place) and marks the replica for a resync.
The replica's state is pushed in full ("sync") when it is stale: after a prefill, restore or reset here, or a cycle
it did not see. Env: DUAL_PEER, DUAL_PORT (18766), DUAL_LOOKUP_MIN (6), DUAL_POOL (63), DUAL_RETRY_S (60),
DUAL_LOOKUP (1: lookup chains as tree B; 0: drafter trees only)."""
import os
import time

import numpy as np

import dual_common as DC
import pp2_net as N


def _sha(row):
    import hashlib
    return hashlib.sha1(np.ascontiguousarray(row)).hexdigest()[:16]


class Dual:
    def __init__(self, eng, tree, log=print):
        import ngram_draft as NG
        import tree_verify as TV
        self.NG, self.TV = NG, TV
        self.e, self.t, self.mb, self.log = eng, tree, eng.model, log
        self.peer = os.environ["DUAL_PEER"]
        self.port = int(os.environ.get("DUAL_PORT", "18766"))
        self.min_match = int(os.environ.get("DUAL_LOOKUP_MIN", "6"))
        self.pool = int(os.environ.get("DUAL_POOL", "32"))
        self.retry_s = float(os.environ.get("DUAL_RETRY_S", "60"))
        self.use_lookup = os.environ.get("DUAL_LOOKUP", "1") == "1"
        self.debug = os.environ.get("DUAL_DEBUG", "0") == "1"
        self.test = os.environ.get("DUAL_TEST", "")   # same_b: tree B = tree A row for row, B wins ties (invariant test)
        self.sock, self.down_until = None, 0.0
        self.dirty, self.rep_ok, self.rep_hi, self.rep_ctx, self.rep_cap = True, 0, 0, None, 0
        self.th = None
        self.req = self._req()
        self._start_sender()
        mb = self.mb
        r0, rs0 = mb.restore, mb.reset

        sn0 = mb.snapshot

        def restore(snap, *a, **k):   # a 'sysk' snapshot carries its KV rows: they are written back from row 0
            self._settle(strict=False)
            self._dirty(0 if "kv" in snap else int(snap["pos"]))
            return r0(snap, *a, **k)

        def reset(*a, **k):
            self._settle(strict=False)
            self._dirty(0)
            return rs0(*a, **k)

        def snapshot(*a, **k):        # decode snapshots, 'gen' after a reply: never a half-applied tape
            self._settle()
            return sn0(*a, **k)
        mb.restore, mb.reset, mb.snapshot = restore, reset, snapshot
        p0 = eng.prefill

        def prefill(*a, **k):
            self._settle()
            self._dirty(int(self.mb.pos))
            return p0(*a, **k)
        eng.prefill = prefill
        f0 = eng._feed

        def _feed(*a, **k):           # tokens fed outside a cycle (e.g. the forced "</think>" at the reasoning budget)
            self._settle()
            self._dirty(int(self.mb.pos))
            return f0(*a, **k)
        eng._feed = _feed
        v8 = getattr(eng, "v8", None)
        if v8 is not None and hasattr(v8, "rewind"):   # the server's own "KV rows from pos on are about to be rewritten"
            rw0 = v8.rewind

            def rewind(pos, *a, **k):
                self._dirty(int(pos))
                return rw0(pos, *a, **k)
            v8.rewind = rewind
        self.log(f"dual: BANNER dual-branch tree verify with the replica at {self.peer}:{self.port} | tree B = "
                 f"{'lookup chain (match >= ' + str(self.min_match) + ') else ' if self.use_lookup else ''}drafter pool "
                 f"({self.pool} nodes) | non-split contexts only")

    @staticmethod
    def _req():
        return {"cycles": 0, "dual": 0, "served": 0, "b_won": 0, "b_lookup": 0, "b_tree": 0, "b_same": 0, "extra": 0,
                "tok": 0, "wait_ms": 0.0, "commit_ms": 0.0, "sync": 0, "sync_ms": 0.0, "sync_mb": 0.0, "degraded": 0,
                "mismatch": 0, "shared_n": 0, "shared_eq": 0, "b_test": 0, "test_same_path": 0, "sync_diff": 0,
                "sync_full": 0, "lazy": 0, "grow_zero": 0, "grow_rows": 0, "ms_total": 0.0}

    # ---- one ordered sender thread: the commit's rows go out while the next draft runs ----
    def _start_sender(self):
        import queue
        import threading
        self.sq, self.send_err = queue.Queue(), None
        self.extracted = threading.Event()
        self.extracted.set()
        self.big_thread, self.big_err = None, None
        self.lazy = None

        def run():
            while True:
                s_, tag, meta, arrays = self.sq.get()
                try:
                    if callable(arrays):   # extraction deferred to this thread (the tape rows of a "take")
                        try:
                            arrays = arrays()
                        finally:
                            self.extracted.set()
                    if self.send_err is None:
                        N.send_msg(s_, tag, meta, arrays)
                except Exception as e:  # noqa: BLE001
                    self.send_err = e
                finally:
                    self.sq.task_done()
        threading.Thread(target=run, daemon=True).start()

    def _settle(self, strict=True):
        """Before anything reads or writes this bridge's DeltaNet buffers outside a dual cycle (the next verify, a
        sync, a served cycle, a snapshot, a prefill, a restore / reset, the end of a request): a deferred "take"
        extraction done, and B's tape rows of a "give" received and applied. strict=False (restore / reset, which
        overwrite the state anyway): a lost transfer only drops the replica."""
        self.extracted.wait()
        if self.lazy is not None:   # a "same" cycle's verify reply (B could not win): only its row-0 guard is left
            fp_a0, p_ = self.lazy
            self.lazy = None
            try:
                tag, meta, _ = N.recv_msg(self.sock)
                if tag in ("walked", "logits") and meta["fp"]["0"] != fp_a0:
                    self.req["mismatch"] += 1
                    self.log(f"dual: row-0 logits differ at {p_} (same cycle): replica resynced")
                    self._dirty(0)
                elif tag not in ("walked", "logits"):
                    self._dirty(0)
            except Exception as e:  # noqa: BLE001
                self._drop(f"lazy reply: {type(e).__name__}: {str(e)[:120]}")
        th = self.big_thread
        if th is not None:
            th.join()
            self.big_thread = None
            if self.big_err is not None and not strict:
                e, self.big_err = self.big_err, None
                self._drop(f"rows_big (state being replaced): {e}")
            if self.big_err is not None:
                e, self.big_err = self.big_err, None
                # B's tokens and K / V rows are committed here but its tape rows never arrived: the state cannot be
                # completed. Start cold (the next prefill from 0) and fail this request rather than continue wrong.
                self.log(f"dual: tree B's tape rows lost ({type(e).__name__}: {str(e)[:120]}): model state reset")
                self._drop(f"rows_big: {e}")
                self.mb.reset()
                raise RuntimeError(f"dual: tree B's tape rows lost: {e}")

    def _bg_big(self, s, k1):
        import threading
        mb = self.mb
        self.big_err = None

        def run():
            try:
                tag, meta, big = N.recv_msg(s)
                assert tag == "rows_big" and int(meta["k1"]) == k1, (tag, meta)
                DC.apply_big(mb, big, k1)
            except Exception as e:  # noqa: BLE001
                self.big_err = e
        self.big_thread = threading.Thread(target=run, daemon=True)
        self.big_thread.start()

    def _send(self, s, tag, meta=None, arrays=None):
        if self.send_err is not None:
            raise RuntimeError(f"earlier send failed: {self.send_err}")
        self.sq.put((s, tag, meta, arrays))

    # ---- replica connection / state ----
    def _dirty(self, q):
        self.dirty = True
        self.rep_ok = min(self.rep_ok, int(q))

    def _conn(self):
        if self.sock is None:
            self.sock = N.connect(self.peer, self.port, timeout=5)
            self.dirty, self.rep_ok, self.rep_ctx = True, 0, None
            # the replica may hold KV rows above our high-water mark (an earlier, longer session): rows the verify can
            # still read through the inexact mask ("leftover" rows), so every sync covers [rep_ok, max(hi, rep_hi))
            N.send_msg(self.sock, "ping")
            tag, pm, _ = N.recv_msg(self.sock)
            self.rep_hi = int(pm.get("hi", 0))
            self.log(f"dual: connected to the replica {self.peer}:{self.port}")
        return self.sock

    def _drop(self, why):
        try:
            if self.sock is not None:
                self.sock.close()
        except OSError:
            pass
        self.sock, self.dirty, self.rep_ok = None, True, 0
        self.lazy = None         # its reply can no longer be read (Neon 17:53)
        self.sq.join()           # queued sends to the old socket fail fast (send_err set): drained
        self.send_err = None
        self.down_until = time.time() + self.retry_s
        self.log(f"dual: replica dropped ({why}); served cycles for {self.retry_s:.0f} s")

    def _sync(self, s):
        if not self.dirty:
            return
        mb = self.mb
        t = time.perf_counter()
        # KV rows the verify can read through the inexact mask must match too ("leftover" rows: stale rows above the
        # position, V8 prefill pad rows above hi): the whole bound range [0, cap) on the first sync of a connection and
        # whenever the context entry changed, else [rep_ok, hi + 128)
        cap = int(mb.cap(mb.ctx))
        full = self.rep_ctx is None                      # a new connection: the whole bound range
        grow = None
        if not full and int(mb.ctx) != self.rep_ctx and cap > self.rep_cap:
            grow = (self.rep_cap, cap)                   # a bigger entry: only its newly bound segments
        r0, r1 = (0, cap) if full else (self.rep_ok, min(cap, int(mb.hi) + 128))
        if grow is not None:
            r1 = min(r1, grow[0])
        meta, arrays = DC.state_payload(mb, r0, max(r0, r1))
        self._send(s, "sync", meta, arrays)
        tag, rm, _ = N.recv_msg(s)
        assert tag == "ok" and rm["pos"] == mb.pos and rm["ctx"] == mb.ctx, (tag, rm, mb.pos, mb.ctx)
        if grow is not None:
            if DC.kv_rows_zero(mb, *grow):
                self._send(s, "kvzero", {"r0": grow[0], "r1": grow[1]})
                self.req["grow_zero"] += 1
            else:
                gm, ga = DC.state_payload(mb, *grow)
                self._send(s, "kvrows", {"r0": grow[0], "r1": grow[1]}, {k: v for k, v in ga.items() if not k.startswith("s")})
                self.req["grow_rows"] += 1
        self.dirty, self.rep_ok, self.rep_ctx, self.rep_cap = False, int(mb.hi), int(mb.ctx), cap
        self.rep_hi = int(mb.hi)
        self.req["sync_full"] += int(full)
        if self.debug:   # DUAL_DEBUG=1: right after the sync, both states must fingerprint the same
            self._send(s, "hash", {"r1": r1})
            tag, theirs, _ = N.recv_msg(s)
            mine = DC.state_fingerprints(mb, r1)
            diff = [k for k in mine if mine[k] != theirs.get(k)]
            self.req["sync_diff"] += int(bool(diff))
            if diff:
                self.log(f"dual: DEBUG state after sync at {mb.pos} differs in {len(diff)} items: "
                         f"{', '.join(diff[:8])}{' ...' if len(diff) > 8 else ''} | pos/pending/ctx/hi here "
                         f"{mine['pos']}/{mine['pending']}/{mine['ctx']}/{mine['hi']} there {theirs.get('pos')}/"
                         f"{theirs.get('pending')}/{theirs.get('ctx')}/{theirs.get('hi')}")
        q = self.req
        q["sync"] += 1
        q["sync_ms"] += 1e3 * (time.perf_counter() - t)
        q["sync_mb"] += sum(x.nbytes for x in arrays.values()) / 1e6

    def _usable(self, p):
        t = self.t
        if time.time() < self.down_until:
            return False
        mb, need = self.mb, p + 8
        ctx = mb.ctx if need <= mb.cap(mb.ctx) else next((c for c in mb.ladder if mb.cap(c) >= need), None)
        if ctx is None or ctx not in t.ctx_t8:   # e.g. crossing into the 96K entry (split verify): served cycle
            return False
        return t.split is None or not t.split.use(p)

    # ---- the cycle ----
    def cycle(self, eng, anchor, samp, rng, seen, hist, dry, orig):
        mb, d = self.mb, eng.drafter
        if self.th is None:
            self.th = self.NG.TokenHistory(list(eng.fed))
        self.req["cycles"] += 1
        p = mb.pos
        ok = (samp[0] == 0 or self.TV.SAMPLED) and hasattr(d, "flush") and self._usable(p)
        if not ok or self.dirty or self.sock is None:
            self._settle()
        s = None
        if ok:
            try:
                s = self._conn()
                self._sync(s)
            except Exception as e:  # noqa: BLE001
                self._drop(f"{type(e).__name__}: {str(e)[:120]}")
                s = None
        if s is None:
            self._dirty(p)
            self.req["served"] += 1
            r = self.TV.Tree.cycle(self.t, eng, anchor, samp, rng, seen, hist, dry, orig)
            self.th.extend(r[1])
            return r
        r = self._dual(s, eng, anchor, samp, rng, seen, hist, dry)
        self.th.extend(r[1])
        return r

    def _dual(self, s, eng, anchor, samp, rng, seen, hist, dry):
        import qwen38_server as S
        TV, t, mb, d = self.TV, self.t, self.mb, eng.drafter
        temp = samp[0]
        p = mb.pos
        t0 = time.perf_counter()
        if t0 < eng.verify_end + S.DRAFT_GAP:
            time.sleep(eng.verify_end + S.DRAFT_GAP - t0)
        path0, info = d.propose(anchor, p)
        drafts = [int(x) for x in path0]
        f = info._make_logits
        cl = dict(zip(f.__code__.co_freevars, (c.cell_contents for c in f.__closure__)))
        raw, rr = cl["raw"], cl.get("r")
        cand = info["cand"].numpy()
        unary = np.take_along_axis(raw, cand, 1).astype(np.float32) * (1.0 if rr is None else np.asarray(rr, np.float32)[:, None])
        hp = info["hp"].numpy().astype(np.float32)
        parentA, tokA, depthA, probA, ctok, cprob = TV.build_tree(anchor, cand, unary, hp, t.pc, t.sc)
        chain = TV.is_chain(parentA, tokA, ctok)
        if chain:
            parentA, tokA = np.arange(-1, 7), np.array([anchor] + drafts, np.int64)
            depthA = np.arange(8)
        keysA = DC.keys_of(parentA, tokA)
        if self.test == "same_b":   # invariant test: B = tree A row for row; B wins ties (every commit via "give")
            parentB, tokB, depthB, orderB, kindB = parentA, tokA, depthA, list(keysA), "test"
        else:
            lk = self.NG.lookup(self.th.with_anchor(anchor), 7, self.min_match, 64) if self.use_lookup else None
            keysB, kindB = DC.tree_b(keysA, [()], lk[0]) if lk else (None, None)
            if keysB is None and chain:   # a branched B (tree entry) would make the chain A (chain entry) wait ~10 ms
                keysB, kindB = set(keysA), "same"
            if keysB is None:
                pool = TV.build_tree(anchor, cand, unary, hp, t.pc, t.sc, n=self.pool)
                keysB, kindB = DC.tree_b(keysA, DC.keys_of(pool[0], pool[1]), None)
            if keysB is None:
                keysB, kindB = set(keysA), "same"
            parentB, tokB, depthB, orderB = DC.tree_rows(anchor, keysB)
        t1 = time.perf_counter()
        sent = True
        rowA = {k: r for r, k in enumerate(keysA)}
        rowB = {k: r for r, k in enumerate(orderB)}
        b_only = [rowB[k] for k in orderB if k not in rowA]
        shared = [k for k in keysA[1:] if k in rowB]
        diag = self.test == "same_b" or self.req["dual"] % 8 == 0   # shared-node diagnostic: every 8th cycle (~1 ms a row)
        fp_rows = [0] + ([rowB[k] for k in shared] if diag else [])
        vmeta = {"tok": tokB.tolist(), "depth": depthB.tolist(), "parent": parentB.tolist(), "fp_rows": fp_rows,
                 "ifp": bool(self.debug and self.req["mismatch"] < 2)}
        if temp == 0:   # greedy: the replica walks tree B itself; only its path comes back
            vmeta.update(mode="greedy", stops=sorted(int(x) for x in eng.stops))
        else:           # sampled: the logits of B's rows outside tree A (A's own rows serve the shared nodes)
            vmeta.update(mode="full", rows=b_only)
        try:
            self._send(s, "verify", vmeta)
        except Exception as e:  # noqa: BLE001
            self._drop(f"verify send: {e}")
            sent = False
        self._settle()   # B's tape rows from the last cycle in place (they arrived during this cycle's draft)
        if self.sock is not s:   # the settle dropped the replica (lazy reply / tape transfer): no reply to wait for
            sent = False
        # tree A here, as served (the chain entry for a chain-shaped A)
        splitA = False
        if chain:
            lgA = mb.call([anchor] + drafts)
        else:
            anc, ctap, lo, hi = TV.masks(parentA)
            out = t.call(tokA, depthA, anc, ctap, lo, hi)
            if out is None:   # no tree entry for this context: the chain (tree B not used this cycle)
                parentA, tokA, depthA = np.arange(-1, 7), np.array([anchor] + drafts, np.int64), np.arange(8)
                keysA = DC.keys_of(parentA, tokA)
                rowA = {k: r for r, k in enumerate(keysA)}
                lgA = mb.call([anchor] + drafts)
                kindB = "same"
            else:
                lgA, splitA = out
        t2 = eng.verify_end = time.perf_counter()
        if sent and kindB == "same" and not vmeta["ifp"]:   # B cannot win: do not wait for its reply now
            self.lazy = (DC.fingerprint(lgA[0]), p)
            sent = False
            self.req["lazy"] += 1
        if int(mb.ctx) != self.rep_ctx:   # this call moved to another context entry (the replica did too): its newly
            self.dirty = True             # bound KV rows get the full push next cycle; the row-0 guard covers this one
        ifp_here = DC.input_fingerprints(mb) if vmeta["ifp"] else None
        rep = None
        if sent:
            try:
                tag, meta, ar = N.recv_msg(s)
                if tag == "none":   # no entry there (should not happen after _usable): this cycle on A, then resync
                    self.log(f"dual: the replica had no verify entry at {p} ({meta}): resync")
                    self._dirty(0)
                elif tag not in ("walked", "logits"):
                    raise RuntimeError(f"replica could not verify ({tag} {meta})")
                else:
                    rep = (meta, ar)
            except Exception as e:  # noqa: BLE001
                self._drop(f"verify: {type(e).__name__}: {str(e)[:120]}")
                rep = None
        t2b = time.perf_counter()
        if rep is not None:
            fp = rep[0]["fp"]
            if DC.fingerprint(lgA[0]) != fp["0"]:
                # both trees hold the anchor row with the same context: different logits = the replica's state is not ours
                self.req["mismatch"] += 1
                if self.req["mismatch"] <= 3:
                    self.log(f"dual: row-0 logits differ at {p}: tree B ignored, replica resynced")
                if ifp_here is not None and "ifp" in rep[0]:
                    th = rep[0]["ifp"]
                    dd = [k for k in ifp_here if ifp_here[k] != th.get(k)]
                    self.log(f"dual: DEBUG inputs of the row-0 mismatch at {p} (entry here {mb._last}, there "
                             f"{rep[0].get('last')}): {len(dd)} differ: {', '.join(dd[:10])}")
                rep = None
                self._dirty(0)
            elif diag:   # diagnostic: the nodes both trees hold, bit-identical logits or not
                for k in shared:
                    self.req["shared_n"] += 1
                    self.req["shared_eq"] += int(DC.fingerprint(lgA[rowA[k]]) == fp[str(rowB[k])])
        # ---- accept ----
        win, path, nxt = "A", None, None
        undo, rng_state = [], None
        if temp == 0:
            pA, nA = DC.greedy_walk(lgA, parentA, tokA, eng.stops, S.argmax)
            path, nxt = pA, nA
            if rep is not None and kindB != "same":
                pB, nB = [int(x) for x in rep[0]["path"]], int(rep[0]["nxt"])
                if kindB == "test":
                    self.req["test_same_path"] += int(pB == pA and nB == nA)
                if len(pB) > len(pA) or (kindB == "test" and len(pB) == len(pA)):
                    win, path, nxt = "B", pB, nB
        else:
            top_p, top_k, presence = samp[1], samp[2], samp[3]
            srcB = {int(r): rep[1]["lg"][i] for i, r in enumerate(rep[0]["rows"])} if rep is not None else {}
            # union node ids: A's rows first in A's (best-first) order, then B-only nodes in B's order; walk_sampled
            # tries siblings by id
            ukeys = list(keysA) + ([k for k in orderB if k not in rowA] if rep is not None else [])
            uid = {k: i for i, k in enumerate(ukeys)}
            src = [lgA[rowA[k]] if k in rowA else srcB[rowB[k]] for k in ukeys]
            kids = {}
            for k in ukeys:
                if k:
                    kids.setdefault(uid[k[:-1]], {})[k[-1]] = uid[k]

            def row_dist(v_, toks_):
                return eng.dist(src[v_], temp, top_p, top_k, seen, presence, None if hist is None else hist + toks_, dry)

            def on_accept(t_):
                undo.append((t_, seen[t_]))
                seen[t_] = 1.0
            rng_state = rng.bit_generator.state
            upath, nxt, _ = TV.walk_sampled(row_dist, kids, rng, eng.stops, on_accept)
            pk = [ukeys[i] for i in upath]
            if all(k in rowA for k in pk):
                path = [rowA[k] for k in pk]
            else:
                win, path = "B", [rowB[k] for k in pk]
                j_ = next(i for i, k in enumerate(pk) if k not in rowA)
                extra_s = len(pk) - j_   # tree A alone stops at node j_ - 1 (all of its children rejected there)
            t.req["sampled"] += 1
        k1 = len(path)
        tokW = tokB if win == "B" else tokA
        # ---- commit ----
        t3 = time.perf_counter()
        if win == "B":
            try:
                self._send(s, "give", {"path": [int(x) for x in path]})
                tag, meta, pay = N.recv_msg(s)
                assert tag == "rows" and int(meta["k1"]) == k1, (tag, meta)
            except Exception as e:  # noqa: BLE001  B's rows unavailable: tree A's own path (its rows are in place)
                self._drop(f"give: {type(e).__name__}: {str(e)[:120]}")
                self.req["degraded"] += 1
                win = "A"
                for t_, v_ in reversed(undo):   # the union walk's accepted tokens and random draws never happened
                    seen[t_] = v_
                if rng_state is not None:
                    rng.bit_generator.state = rng_state
                path, nxt = DC.greedy_walk(lgA, parentA, tokA, eng.stops, S.argmax) if temp == 0 else self._sampled_a(
                    eng, lgA, parentA, tokA, samp, rng, seen, hist, dry)
                k1, tokW = len(path), tokA
        if win == "B":
            DC.apply_small(mb, pay, k1)
            d.add_context(pay["feats"], np.arange(p, p + k1), flush=False)
            mb.accept(k1)
            self._bg_big(s, k1)   # the tape rows: received and applied while the next draft runs
            q = self.req
            q["b_won"] += 1
            q["b_" + kindB] += 1
            q["extra"] += k1 - len(DC.greedy_walk(lgA, parentA, tokA, eng.stops, S.argmax)[0]) if temp == 0 else extra_s
        else:
            t.compact(path, splitA)
            feats = mb.features(8)[path]
            d.add_context(feats, np.arange(p, p + k1), flush=False)
            mb.accept(k1)
            if self.sock is not None and not self.dirty:
                try:
                    curw = [ch["curw"] for ch in mb.chunks]   # this cycle's parity set: unchanged until the call after next
                    self._send(s, "take", {"k1": k1}, DC.rows_small(mb, k1))
                    self.extracted.clear()
                    self._send(s, "take_big", {"k1": k1}, lambda: DC.rows_big(mb, k1, curw))
                except Exception as e:  # noqa: BLE001
                    self._drop(f"take: {type(e).__name__}: {str(e)[:120]}")
        if temp == 0:
            for r_ in path[1:]:
                seen[int(tokW[r_])] = 1.0
        if self.sock is None:
            self._dirty(p)
        elif not self.dirty:
            self.rep_ok = int(mb.hi)
            self.rep_hi = max(self.rep_hi, int(mb.hi))
        t4 = time.perf_counter()
        for key, dt in (("draft", t1 - t0), ("verify", t2 - t1), ("sample", t3 - t2), ("ctx", t4 - t3)):
            eng.tm[key] += dt
        eng.cycles += 1
        eng.acc_hist[min(k1 - 1, 7)] += 1
        q = self.req
        q["dual"] += 1
        q["tok"] += k1
        q["wait_ms"] += 1e3 * (t2b - t2)
        q["commit_ms"] += 1e3 * (t4 - t3)
        q["ms_total"] += 1e3 * (t4 - t0)
        t._account("tree" if not chain else "chain", mb.ctx, 1e3 * (t2 - t1), k1, False)
        t._note(t0, t1, t4, k1)
        committed = [anchor] + [int(tokW[r_]) for r_ in path[1:]]
        return [int(tokW[r_]) for r_ in path[1:]] + [int(nxt)], committed

    def _sampled_a(self, eng, lgA, parentA, tokA, samp, rng, seen, hist, dry):
        temp, top_p, top_k, presence = samp
        kids = {}
        for r_ in range(1, len(tokA)):
            kids.setdefault(int(parentA[r_]), {})[int(tokA[r_])] = r_

        def row_dist(v_, toks_):
            return eng.dist(lgA[v_], temp, top_p, top_k, seen, presence, None if hist is None else hist + toks_, dry)

        def on_accept(t_):
            seen[t_] = 1.0
        path, nxt, _ = self.TV.walk_sampled(row_dist, kids, rng, eng.stops, on_accept)
        return path, nxt

    def request_end(self):
        q = self.req
        if q["cycles"]:
            dn = max(q["dual"], 1)
            self.log(f"dual: {q['cycles']} cycles ({q['dual']} dual, {q['served']} served): tree B won {q['b_won']} "
                     f"(lookup {q['b_lookup']}, tree {q['b_tree']}), +{q['extra']} tokens over tree A alone "
                     f"({100 * q['extra'] / max(1, q['tok'] - q['extra']):+.1f}% tok/cycle; net of the overhead "
                     f"{100 * ((q['tok'] / max(1, q['tok'] - q['extra'])) / (1 + (q['wait_ms'] + q['commit_ms'] + q['sync_ms']) / max(1.0, q['ms_total'])) - 1):+.1f}%), "
                     f"{q['tok'] / dn:.2f} tok/cycle | B wait {q['wait_ms'] / dn:.2f} ms, commit {q['commit_ms'] / dn:.2f} "
                     f"ms per dual cycle | sync {q['sync']}x ({q['sync_full']} full, entry growth {q['grow_zero']} zeroed / {q['grow_rows']} copied) "
                     f"{q['sync_mb']:.0f} MB {q['sync_ms']:.0f} ms | degraded "
                     f"{q['degraded']}, row-0 mismatch {q['mismatch']} | lazy (same) cycles {q['lazy']} | shared nodes bit-identical "
                     f"{q['shared_eq']}/{q['shared_n']}"
                     + (f" | test same_b: same path {q['test_same_path']}/{q['dual']}" if self.test else "")
                     + (f" | debug: syncs with a state difference {q['sync_diff']}" if self.debug else ""))
        self.req = self._req()
        self.th = None


def install(eng, log=print):
    t = eng.tree
    D = Dual(eng, t, log)
    t.cycle = D.cycle
    gen0 = eng.generate

    def generate(*a, **k):
        try:
            return gen0(*a, **k)
        finally:
            try:
                D._settle()
            finally:
                D.request_end()
    eng.generate = generate
    eng.dual = D
    return D
