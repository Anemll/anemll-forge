"""Continuous-batching decode backend for 2-Mac RDMA TP2 (C=1/2/4).

- B == 1: delegates to the native single-client `Tp2Verifier.cycle` fast path
  (91.6 tok/s, dynamic T=8/T=16, EXTEND16, prompt lookup).
- B >= 2: pairs active decoding slots into `TP2_OP_VERIFY_BATCH2` (B=2 x T=8 = T=16)
  passes on both Macs with fused per-slot Metal 4 GPU DFlash2 drafting
  (`TP2_OP_DRAFT_STEP` with `TP2_DFLAG_COMMIT`), overlapped `pre_kv` behind `head_T16`,
  zero-TCP greedy argmax / RDMA top-K sampling, and dynamic per-slot KV growth.
"""
from __future__ import annotations

import os
import time
from typing import Any

import numpy as np


class Tp2BatchBackend:
    """Two-Mac TP2 continuous batching decode backend (B=2 x T=8 = T=16)."""

    handle_single = False
    supports_tree = True

    def __init__(self, engine: Any, log=print):
        self.engine = engine
        self.mb = engine.model
        self.tp2 = getattr(engine, "tp2", None)
        if self.tp2 is None:
            raise RuntimeError("Tp2BatchBackend requires tp2_verify.install(engine) first")
        self.cli = self.mb.cli
        if not getattr(self.cli, "has_multi_slot", False) or not getattr(self.cli, "has_batch2", False):
            raise RuntimeError(
                "Tp2BatchBackend requires tp2_worker started with --slots >= 2 and --T 16 "
                f"(got multi_slot={getattr(self.cli, 'has_multi_slot', False)}, "
                f"batch2={getattr(self.cli, 'has_batch2', False)})"
            )
        self.log = log
        self.prof = os.environ.get("V8B_PROF") == "1"
        self.has_batch4 = bool(getattr(self.cli, "has_batch4", False))
        self.has_draft_batch = bool(getattr(self.cli, "has_draft_batch", False))
        self.log(
            f"[batch] Tp2BatchBackend ready (T={self.cli.T}, batch2=1, batch4={int(self.has_batch4)}, "
            f"draft_batch={int(self.has_draft_batch)}, gpu_draft={int(self.tp2._can_gpu_draft())}, "
            f"emb_ids={int(self.cli.has_emb_ids)}, topk_rdma={int(self.cli.has_topk_rdma)})"
        )

    def can_batch_slots(self, slots: list[Any]) -> bool:
        return True

    def sync_slot_to_bridge(self, slot: Any) -> None:
        """Flush any deferred Metal 4 commit on `slot` before prefill, snapshot, clone, or release."""
        tp2 = self.tp2
        pool = getattr(self.engine, "_batch_pool", None)
        if pool is not None and pool.active_slot is slot:
            cm = tp2._deferred_commit if tp2._deferred_commit is not None else slot.tp2_deferred_commit
            tp2._deferred_commit = cm
            slot.tp2_deferred_commit = cm
        else:
            cm = slot.tp2_deferred_commit
        if cm is None:
            return
        if pool is not None:
            pool.activate(slot)
        else:
            self.mb.tp2_set_slot(slot.slot_id)
        tp2._deferred_commit = cm
        slot.tp2_deferred_commit = None
        tp2._flush_deferred_commit(ingest_taps=True)
        slot.tp2_deferred_commit = None
        if pool is not None:
            pool._save_active()

    def _draft_slot_t8(self, slot: Any, req: Any, pool: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """Run T=8 DFlash2 draft + fused background commit for `slot`."""
        eng = self.engine
        mb = self.mb
        tp2 = self.tp2
        d = eng.drafter
        pool.activate(slot)
        p = int(mb.pos)
        anchor = int(req.anchor)

        if d is None:
            tok = np.full(8, anchor, dtype=np.int64)
            parent = np.arange(-1, 7, dtype=np.int64)
            depth = np.arange(8, dtype=np.int64)
            pool._save_active()
            return parent, tok, depth, False

        use_gd = tp2._can_gpu_draft()
        lazy = hasattr(d, "flush")

        if use_gd:
            if tp2._d_ring_gen != tp2._gpu_ring_gen or tp2._gpu_draft_pos != p:
                if tp2._d_ring_gen != tp2._gpu_ring_gen:
                    tp2._flush_deferred_commit(ingest_taps=False)
                    if lazy:
                        d.flush()
                    self.cli.draft_sync_ring(d.ring, d.slot_pos)
                    tp2._gpu_ring_gen = tp2._d_ring_gen
                else:
                    tp2._flush_deferred_commit(ingest_taps=True)
                xfer_rows = list(d.pending) if lazy else []
                if lazy:
                    d.pending = []
                while len(xfer_rows) > 8:
                    self.cli.draft_step(0, p, xfer_rows=xfer_rows[:8], ingest_only=True)
                    xfer_rows = xfer_rows[8:]
                ids_tk, vals_tk, r_out, hp_out, dprof = self.cli.draft_step(
                    anchor, p, anchor_emb=mb.emb[anchor], xfer_rows=xfer_rows, top_k=16
                )
            else:
                cm = tp2._deferred_commit
                tp2._deferred_commit = None
                ids_tk, vals_tk, r_out, hp_out, dprof = self.cli.draft_step(
                    anchor,
                    p,
                    anchor_emb=mb.emb[anchor],
                    commit_p0=cm[0] if cm is not None else 0,
                    commit_path=cm[1] if cm is not None else None,
                    top_k=16,
                )
                tp2.req["commit_ms"] += dprof["cm_ms"]
            parent, tok, depth, is_tree = tp2.fast.build_tree_from_gpu_draft(
                anchor, ids_tk, vals_tk, r_out, hp_out, 7, tp2.topc, tp2.tau, top_k=16, use_tree=tp2.use_tree
            )
            tp2._gpu_draft_pos = p
        else:
            if lazy and len(d.pending) >= d.R + d.RP:
                d.flush()
            if tp2.fast is not None and tp2.fast.can_drafter:
                parent, tok, depth, is_tree = tp2.fast.propose_and_build_tree(
                    anchor, p, 7, tp2.topc, tp2.tau, top_k=16, use_tree=tp2.use_tree
                )
            else:
                path0, info = d.propose(anchor, p)
                drafts = [int(t) for t in path0]
                if tp2.use_tree and tp2.pc is not None and info is not None and hasattr(info, "_make_logits"):
                    f = info._make_logits
                    cl = dict(zip(f.__code__.co_freevars, (c.cell_contents for c in f.__closure__)))
                    raw, rr = cl["raw"], cl.get("r")
                    cand = info["cand"].numpy()
                    unary = np.take_along_axis(raw, cand, 1).astype(np.float32) * (
                        1.0 if rr is None else np.asarray(rr, np.float32)[:, None]
                    )
                    hp = info["hp"].numpy().astype(np.float32)
                    parent, tok, depth, _, ctok, _ = tp2.TV.build_tree(
                        anchor, cand, unary, hp, tp2.pc, tp2.sc, n=7, topc=tp2.topc, tau=tp2.tau
                    )
                    is_tree = not tp2.TV.is_chain(parent, tok, ctok)
                else:
                    tok = np.array([anchor] + drafts[:7], dtype=np.int64)
                    parent = np.arange(-1, 7, dtype=np.int64)
                    depth = np.arange(8, dtype=np.int64)
                    is_tree = False

        pool._save_active()
        return parent[:8], tok[:8], depth[:8], bool(is_tree)

    def _accept_slot(
        self,
        slot: Any,
        req: Any,
        parent: np.ndarray,
        tok: np.ndarray,
        am: np.ndarray,
        tk_ids: np.ndarray | None,
        tk_vals: np.ndarray | None,
        lg: np.ndarray | None,
        scheduler: Any,
    ) -> tuple[list[int], list[int], list[int]]:
        eng = self.engine
        tp2 = self.tp2
        S = scheduler.S
        temp, top_p, top_k, presence = req.samp
        eng.min_p = float(req.min_p or 0.0)

        kids: dict[int, dict[int, int]] = {}
        for r_ in range(1, 8):
            kids.setdefault(int(parent[r_]), {})[int(tok[r_])] = r_

        if temp > 0:
            fast_s = tp2.fast
            min_p = float(req.min_p or 0.0)
            breakers = getattr(eng, "breakers", frozenset())

            def row_dist(v_, toks_):
                h_ = req.out + toks_
                if tk_ids is not None and tk_vals is not None and fast_s is not None:
                    k_use = min(int(top_k), int(tk_ids.shape[1])) if top_k else int(tk_ids.shape[1])
                    return fast_s.sample_dist_topk(
                        tk_ids[v_, :k_use],
                        tk_vals[v_, :k_use],
                        temp,
                        top_p,
                        req.seen,
                        presence,
                        h_,
                        req.dry_cfg,
                        min_p,
                        breakers,
                        S.dry_matches,
                    )
                if lg is not None and fast_s is not None and top_k and 0 < top_k <= 1024:
                    r_ = fast_s.sample_dist(
                        lg[v_], temp, top_p, top_k, req.seen, presence, h_, req.dry_cfg, min_p, breakers, S.dry_matches
                    )
                    if r_ is not None:
                        return r_
                return eng.dist(lg[v_], temp, top_p, top_k, req.seen, presence, h_, req.dry_cfg)

            def on_accept(t_):
                req.seen[t_] = 1.0

            path, nxt, _ = tp2.TV.walk_sampled(row_dist, kids, req.rng, eng.stops, on_accept)
        else:
            v, path, nxt = 0, [0], None
            while True:
                a = int(am[v])
                c = kids.get(v, {}).get(a)
                if c is None or a in eng.stops:
                    nxt = a
                    break
                req.seen[a] = 1.0
                path.append(c)
                v = c

        k1 = len(path)
        k = k1 - 1
        req.acc_hist[min(k, 7)] += 1
        acc_toks = [int(tok[r_]) for r_ in path[1:]]
        new_toks = acc_toks + [int(nxt)]
        committed = [int(req.anchor)] + acc_toks
        return new_toks, committed, path

    def _ensure_slot_gpu_ring_synced(self, slot: Any, pool: Any) -> None:
        """Ensure slot's TP2 GPU drafter KV ring is synced before calling batched draft_batch()."""
        eng = self.engine
        tp2 = self.tp2
        d = eng.drafter
        if d is None:
            return
        if pool.active_slot is slot:
            need_sync = (tp2._d_ring_gen != tp2._gpu_ring_gen) or (tp2._gpu_draft_pos != int(slot.pos))
        else:
            need_sync = (slot.tp2_d_ring_gen != slot.tp2_gpu_ring_gen) or (slot.tp2_gpu_draft_pos != int(slot.pos))
        if not need_sync:
            return
        pool.activate(slot)
        p = int(self.mb.pos)
        lazy = hasattr(d, "flush")
        if tp2._d_ring_gen != tp2._gpu_ring_gen:
            tp2._flush_deferred_commit(ingest_taps=False)
            if lazy:
                d.flush()
            self.cli.draft_sync_ring(d.ring, d.slot_pos)
            tp2._gpu_ring_gen = tp2._d_ring_gen
        else:
            tp2._flush_deferred_commit(ingest_taps=True)
        xfer_rows = list(d.pending) if lazy else []
        if lazy:
            d.pending = []
        while len(xfer_rows) > 0:
            chunk = xfer_rows[:8]
            self.cli.draft_step(0, p, xfer_rows=chunk, ingest_only=True)
            xfer_rows = xfer_rows[8:]
        tp2._gpu_draft_pos = p
        pool._save_active()

    def _draft_group_t8(
        self, group: list[Any], pool: Any
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """Draft T=8 trees for 2..4 slots in ONE batched GPU drafter pass (falling back to per-slot)."""
        eng = self.engine
        tp2 = self.tp2
        use_gd = tp2._can_gpu_draft()
        B = len(group)
        if use_gd and self.has_draft_batch and eng.drafter is not None and 2 <= B <= 4:
            for sl in group:
                # CRITICAL: A C=1 slot may hold a T=16 (EXTEND16) deferred commit (stride=16, up to 16 rows).
                # draft_batch / VERIFY_BATCH2 / VERIFY_BATCH4 only commit T=8 buffers (stride=8, <=8 rows),
                # so flush any single-slot (or >8-row) deferred commit via TP2_OP_DRAFT_STEP before entering batch!
                cm_chk = tp2._deferred_commit if (pool.active_slot is sl and tp2._deferred_commit is not None) else sl.tp2_deferred_commit
                need_single_flush = bool(getattr(sl, "tp2_last_was_single", False)) or (
                    cm_chk is not None and (len(cm_chk[1]) > 8 or any(int(r) >= 8 for r in cm_chk[1]))
                )
                if need_single_flush and cm_chk is not None:
                    self.sync_slot_to_bridge(sl)
                sl.tp2_last_was_single = False
                self._ensure_slot_gpu_ring_synced(sl, pool)
            slot_ids: list[int] = []
            p0s: list[int] = []
            anc_ids: list[int] = []
            cm_p0s: list[int] = []
            cm_paths: list[list[int] | None] = []
            for sl in group:
                rq = sl.request
                slot_ids.append(sl.slot_id)
                p0s.append(int(sl.pos))
                anc_ids.append(int(rq.anchor))
                cm = tp2._deferred_commit if (pool.active_slot is sl and tp2._deferred_commit is not None) else sl.tp2_deferred_commit
                sl.tp2_deferred_commit = None
                if pool.active_slot is sl:
                    tp2._deferred_commit = None
                if cm is not None:
                    cm_p0s.append(int(cm[0]))
                    cm_paths.append(list(cm[1]))
                else:
                    cm_p0s.append(0)
                    cm_paths.append(None)
            ids_tk, vals_tk, r_out, hp_out, dprof = self.cli.draft_batch(
                slot_ids, p0s, anc_ids, cm_p0s, cm_paths, top_k=16
            )
            tp2.req["commit_ms"] += dprof["cm_ms"]
            pars, toks, deps = [], [], []
            for b, sl in enumerate(group):
                par, tok, dep, _ = tp2.fast.build_tree_from_gpu_draft(
                    anc_ids[b], ids_tk[b], vals_tk[b], r_out[b], hp_out[b],
                    7, tp2.topc, tp2.tau, top_k=16, use_tree=tp2.use_tree,
                )
                pars.append(par[:8])
                toks.append(tok[:8])
                deps.append(dep[:8])
                sl.tp2_gpu_draft_pos = p0s[b]
                if pool.active_slot is sl:
                    tp2._gpu_draft_pos = p0s[b]
            return pars, toks, deps

        pars, toks, deps = [], [], []
        for sl in group:
            par, tok, dep, _ = self._draft_slot_t8(sl, sl.request, pool)
            pars.append(par)
            toks.append(tok)
            deps.append(dep)
        return pars, toks, deps

    def step_decode(self, ready: list[Any], scheduler: Any) -> None:
        """Execute one continuous-batching decode round across `ready` (B=2..4).

        - B=3..4 with `has_batch4` (and greedy or RDMA top-K): ONE `VERIFY_BATCH4` (T=32) + ONE `DRAFT_BATCH` (T=32)!
        - B=2 (or full-logits fallback): `VERIFY_BATCH2` (T=16) + ONE `DRAFT_BATCH` (T=16)!
        """
        pool = scheduler.pool
        eng = self.engine
        mb = self.mb
        tp2 = self.tp2
        use_gd = tp2._can_gpu_draft()
        B_total = len(ready)

        # Fast path: single-pass B=3..4 (T=32) verify + batched B=3..4 drafter!
        if 3 <= B_total <= 4 and self.has_batch4 and use_gd:
            reqs = [sl.request for sl in ready]
            sampled_reqs = [r for r in reqs if r.temp > 0]
            can_b4 = True
            want_tk = 0
            if sampled_reqs:
                can_rdma_tk = (
                    tp2.use_topk_rdma
                    and self.cli.has_topk_rdma
                    and tp2.fast is not None
                    and all(r.top_k and 0 < int(r.top_k) <= 1024 for r in sampled_reqs)
                )
                if can_rdma_tk:
                    want_tk = max(int(r.top_k) for r in sampled_reqs)
                else:
                    can_b4 = False
            if can_b4:
                t_d0 = time.perf_counter()
                pars, toks, deps = self._draft_group_t8(ready, pool)
                dt_draft = time.perf_counter() - t_d0

                p0s = [int(sl.pos) for sl in ready]
                sids = [sl.slot_id for sl in ready]
                t_v0 = time.perf_counter()
                out = self.cli.verify_batch4(sids, p0s, pars, deps, toks, want_topk=want_tk)
                dt_ver = time.perf_counter() - t_v0

                t_s0 = time.perf_counter()
                am = out["argmax"]
                tk_ids = out.get("topk_ids")
                tk_vals = out.get("topk_vals")
                accepted = []
                for b, sl in enumerate(ready):
                    o0, o1 = b * 8, (b + 1) * 8
                    accepted.append(
                        self._accept_slot(
                            sl, reqs[b], pars[b], toks[b],
                            am[o0:o1],
                            tk_ids[o0:o1] if tk_ids is not None else None,
                            tk_vals[o0:o1] if tk_vals is not None else None,
                            None,
                            scheduler,
                        )
                    )
                dt_samp = time.perf_counter() - t_s0

                t_c0 = time.perf_counter()
                k1s = []
                for b, sl in enumerate(ready):
                    new_t, com_t, path_t = accepted[b]
                    k1 = len(path_t)
                    k1s.append(k1)
                    sl.tp2_deferred_commit = (p0s[b], path_t)
                    sl.tp2_gpu_draft_pos = p0s[b] + k1
                    sl.pos = p0s[b] + k1
                    sl.hi = max(int(sl.hi), sl.pos)
                    sl.pending = 0
                    sl.fed.extend(com_t)
                    if pool.active_slot is sl:
                        mb.pos = sl.pos
                        mb.hi = max(int(mb.hi), sl.hi)
                        mb.pending = 0
                        eng.fed = list(sl.fed)
                        tp2._deferred_commit = sl.tp2_deferred_commit
                        tp2._gpu_draft_pos = sl.tp2_gpu_draft_pos
                dt_ctx = time.perf_counter() - t_c0

                scheduler.total_batch_cycles += 1
                scheduler.last_batch_size = B_total
                if self.prof:
                    self.log(
                        f"[tp2-batch4] cyc={scheduler.total_batch_cycles} slots={sids} "
                        f"draft={dt_draft*1e3:.1f}ms ver={dt_ver*1e3:.1f}ms (lay={out['ms_layers']:.1f} head={out['ms_head']:.1f}) "
                        f"samp={dt_samp*1e3:.1f}ms ctx={dt_ctx*1e3:.1f}ms acc={k1s}"
                    )
                inv_b = 1.0 / float(B_total)
                for b, sl in enumerate(ready):
                    rq = reqs[b]
                    nw = accepted[b][0]
                    rq.cycles += 1
                    rq.tm["draft"] += dt_draft * inv_b
                    rq.tm["verify"] += dt_ver * inv_b
                    rq.tm["sample"] += dt_samp * inv_b
                    rq.tm["ctx"] += dt_ctx * inv_b
                    scheduler._emit_tokens(sl, rq, nw)
                    if not rq.done:
                        rq.anchor = nw[-1]
                return

        i = 0
        while i + 1 < len(ready):
            slot_a, slot_b = ready[i], ready[i + 1]
            i += 2
            req_a, req_b = slot_a.request, slot_b.request

            t_d0 = time.perf_counter()
            pars, toks, deps = self._draft_group_t8([slot_a, slot_b], pool)
            par_a, par_b = pars[0], pars[1]
            tok_a, tok_b = toks[0], toks[1]
            dep_a, dep_b = deps[0], deps[1]
            dt_draft = time.perf_counter() - t_d0

            p_a = int(slot_a.pos)
            p_b = int(slot_b.pos)

            # Determine minimal RDMA/TCP logit payload needed for this pair
            want_lg = False
            want_tk = 0
            sampled_reqs = [r for r in (req_a, req_b) if r.temp > 0]
            if sampled_reqs:
                can_rdma_tk = (
                    tp2.use_topk_rdma
                    and self.cli.has_topk_rdma
                    and tp2.fast is not None
                    and all(r.top_k and 0 < int(r.top_k) <= 1024 for r in sampled_reqs)
                )
                if can_rdma_tk:
                    want_tk = max(int(r.top_k) for r in sampled_reqs)
                else:
                    want_lg = True

            t_v0 = time.perf_counter()
            if self.cli.has_emb_ids:
                out = self.cli.verify_batch2(
                    slot_a.slot_id, p_a, par_a, dep_a, tok_a,
                    slot_b.slot_id, p_b, par_b, dep_b, tok_b,
                    emb_ht=None, want_logits=want_lg, want_topk=want_tk,
                )
            else:
                tok16 = np.concatenate([tok_a, tok_b])
                emb_ht = np.ascontiguousarray(mb.emb[tok16].T, dtype=np.float16)
                out = self.cli.verify_batch2(
                    slot_a.slot_id, p_a, par_a, dep_a, tok_a,
                    slot_b.slot_id, p_b, par_b, dep_b, tok_b,
                    emb_ht=emb_ht, want_logits=want_lg, want_topk=want_tk,
                )
            dt_ver = time.perf_counter() - t_v0

            t_s0 = time.perf_counter()
            am = out["argmax"]
            tk_ids = out.get("topk_ids")
            tk_vals = out.get("topk_vals")
            lg = out.get("logits")
            new_a, com_a, path_a = self._accept_slot(
                slot_a, req_a, par_a, tok_a,
                am[:8],
                tk_ids[:8] if tk_ids is not None else None,
                tk_vals[:8] if tk_vals is not None else None,
                lg[:8] if lg is not None else None,
                scheduler,
            )
            new_b, com_b, path_b = self._accept_slot(
                slot_b, req_b, par_b, tok_b,
                am[8:16],
                tk_ids[8:16] if tk_ids is not None else None,
                tk_vals[8:16] if tk_vals is not None else None,
                lg[8:16] if lg is not None else None,
                scheduler,
            )
            dt_samp = time.perf_counter() - t_s0

            t_c0 = time.perf_counter()
            k1_a, k1_b = len(path_a), len(path_b)
            if use_gd:
                slot_a.tp2_deferred_commit = (p_a, path_a)
                slot_a.tp2_gpu_draft_pos = p_a + k1_a
                slot_b.tp2_deferred_commit = (p_b, path_b)
                slot_b.tp2_gpu_draft_pos = p_b + k1_b
            else:
                self.cli.commit_batch2(slot_a.slot_id, p_a, path_a, slot_b.slot_id, p_b, path_b)
                if eng.drafter is not None:
                    taps = out["taps"]
                    feats_a = np.array(taps[path_a], dtype=np.float16, copy=True)
                    feats_b = np.array(taps[[8 + r_ for r_ in path_b]], dtype=np.float16, copy=True)
                    lazy = hasattr(eng.drafter, "flush")
                    for sl_, f_, p0_, k1_ in ((slot_a, feats_a, p_a, k1_a), (slot_b, feats_b, p_b, k1_b)):
                        pool.activate(sl_)
                        if lazy:
                            eng.drafter.add_context(f_, np.arange(p0_, p0_ + k1_), flush=False)
                        else:
                            eng.drafter.add_context(f_, np.arange(p0_, p0_ + k1_))
                        pool._save_active()

            # Update slot & active engine metadata
            for sl_, p0_, k1_, com_ in ((slot_a, p_a, k1_a, com_a), (slot_b, p_b, k1_b, com_b)):
                sl_.pos = p0_ + k1_
                sl_.hi = max(int(sl_.hi), sl_.pos)
                sl_.pending = 0
                sl_.fed.extend(com_)
                if pool.active_slot is sl_:
                    mb.pos = sl_.pos
                    mb.hi = max(int(mb.hi), sl_.hi)
                    mb.pending = 0
                    eng.fed = list(sl_.fed)
                    tp2._deferred_commit = sl_.tp2_deferred_commit
                    tp2._gpu_draft_pos = sl_.tp2_gpu_draft_pos
            dt_ctx = time.perf_counter() - t_c0

            scheduler.total_batch_cycles += 1
            scheduler.last_batch_size = B_total
            if self.prof:
                self.log(
                    f"[tp2-batch] cyc={scheduler.total_batch_cycles} pair=({slot_a.slot_id},{slot_b.slot_id}) "
                    f"draft={dt_draft*1e3:.1f}ms ver={dt_ver*1e3:.1f}ms (lay={out['ms_layers']:.1f} head={out['ms_head']:.1f}) "
                    f"samp={dt_samp*1e3:.1f}ms ctx={dt_ctx*1e3:.1f}ms acc=[{k1_a},{k1_b}]"
                )
            for sl_, rq_, nw_ in ((slot_a, req_a, new_a), (slot_b, req_b, new_b)):
                rq_.cycles += 1
                rq_.tm["draft"] += dt_draft * 0.5
                rq_.tm["verify"] += dt_ver * 0.5
                rq_.tm["sample"] += dt_samp * 0.5
                rq_.tm["ctx"] += dt_ctx * 0.5
                scheduler._emit_tokens(sl_, rq_, nw_)
                if not rq_.done:
                    rq_.anchor = nw_[-1]

        # Odd slot (B == 3): run single-slot TP2 decode cleanly
        if i < len(ready) and ready[i].state == "decoding":
            scheduler._step_decode_single_safe(ready[i])
            scheduler.last_batch_size = B_total
