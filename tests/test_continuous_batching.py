"""Unit and concurrency tests for continuous batching (batch_state.py + batch_scheduler.py)."""
from __future__ import annotations

import json
import sys
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "research" / "v8_prefill" / "pipe"))

import qwen38_server as S  # noqa: E402
from batch_scheduler import BatchRequest, BatchScheduler, make_batched_handler  # noqa: E402
from batch_state import SlotPool  # noqa: E402

VOCAB = 64
STOP_ID = 0


class FakeTokenizer:
    """Tiny reversible tokenizer: token i -> chr(64 + i) for 1..63, 0 = EOS."""

    def apply_chat_template(self, msgs, tools=None, add_generation_prompt=True, tokenize=False, **kw):
        return "|".join(f"{m['role']}:{m['content']}" for m in msgs)

    def encode(self, text, add_special_tokens=False):
        return [1 + (ord(c) % (VOCAB - 2)) for c in text] or [1]

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        return "".join("" if t == STOP_ID else chr(64 + (int(t) % 26) + 1) for t in ids)

    def convert_tokens_to_ids(self, tok):
        return STOP_ID

    def convert_ids_to_tokens(self, ids):
        return [chr(64 + (i % 26) + 1) for i in ids]


class FakeSlotModel:
    """Deterministic stateful model supporting isolated per-slot KV histories for parity testing.

    Next-token logits are a deterministic function of `(last_token, position, state_hash)` so ANY
    cross-slot contamination immediately causes a mismatch against single-client execution!
    """

    def __init__(self, ladder=(8192, 16384, 32768)):
        self.ladder = list(ladder)
        self.ctx = self.ladder[0]
        self.pos = 0
        self.pending = 0
        self.hi = 0
        self.par = 0
        self.kv_cache_dtype = "kv8"
        self.kv_cache_formats = ("kv8",)
        self._last = None
        self._n = 0
        self._prefill = False
        self.slot_histories: dict[int, list[int]] = {0: []}
        self.active_slot_id = 0
        self.last_feats = None
        self.logits = None

    def cap(self, ctx):
        return ctx - 64

    def fit(self, need):
        for c in self.ladder:
            if self.cap(c) >= need:
                self.ctx = c
                return True
        return False

    def make_slot_state(self, slot_id, target_ctx):
        self.slot_histories[slot_id] = []
        return {"history": self.slot_histories[slot_id]}

    def activate_slot(self, slot_id, kv, pos, pending):
        self.active_slot_id = slot_id
        self.slot_histories.setdefault(slot_id, [])

    def _hist(self):
        return self.slot_histories[self.active_slot_id]

    def reset(self, shrink=True):
        self.slot_histories[self.active_slot_id] = []
        self.pos = 0
        self.pending = 0

    def snapshot(self):
        return {"pos": self.pos, "hist": list(self._hist())}

    def restore(self, snap):
        self.slot_histories[self.active_slot_id] = list(snap["hist"])
        self.pos = snap["pos"]
        self.pending = 0

    @staticmethod
    def logits_for(history: list[int]) -> np.ndarray:
        # Deterministic next token in [1..VOCAB-1], derived from full history prefix
        h = 17
        for i, t in enumerate(history[-16:]):
            h = (h * 31 + int(t) + (len(history) - i)) % 1000003
        nxt = 1 + (h % (VOCAB - 2))
        row = np.full(VOCAB, -10.0, dtype=np.float32)
        row[nxt] = 10.0
        return row

    def feed(self, ids, on_features=None, logits=True):
        h = self._hist()
        p0 = len(h)
        h.extend(int(t) for t in ids)
        self.pos = len(h)
        self.hi = max(self.hi, self.pos)
        if on_features is not None:
            feats = np.arange(len(ids) * 4, dtype=np.float16).reshape(len(ids), 4) + p0
            on_features(feats, np.arange(p0, p0 + len(ids)))
        if logits:
            self.logits = self.logits_for(h)
            return self.logits
        return None

    def step(self, tok):
        return self.feed([tok], logits=True)

    def call(self, ids, logits=True):
        # Speculative verify over [anchor, d0..d6] without mutating committed history until accept()
        base = list(self._hist())
        rows = []
        cur = list(base)
        for t in ids:
            cur.append(int(t))
            rows.append(self.logits_for(cur))
        self._cand_ids = list(ids)
        self._n = len(ids)
        self.last_feats = np.arange(len(ids) * 4, dtype=np.float16).reshape(len(ids), 4) + len(base)
        self.logits = np.stack(rows, axis=0)
        return np.array(self.logits) if logits else None

    def features(self, n):
        return self.last_feats[:n]

    def accept(self, k):
        h = self._hist()
        h.extend(int(t) for t in self._cand_ids[:k])
        self.pos = len(h)
        self.pending = k
        self.hi = max(self.hi, self.pos)


class FakeDrafter:
    """Deterministic drafter proposing 7 tokens with configurable match length per slot."""

    def __init__(self, match_k=3):
        self.W = 64
        self.R = 8
        self.RP = 64
        self.match_k = match_k
        self.slot_pos = np.full(self.W, -1, np.int64)
        self.pending = []
        self.rings: dict[int, list] = {0: []}
        self.active_slot_id = 0

    def make_slot_ring(self, slot_id):
        self.rings[slot_id] = []
        return self.rings[slot_id]

    def activate_slot(self, slot_id, ring, slot_pos, pending):
        self.active_slot_id = slot_id
        self.rings.setdefault(slot_id, [])

    def reset(self):
        self.slot_pos[:] = -1
        self.pending = []
        self.rings[self.active_slot_id] = []

    def add_context(self, feats, positions, flush=True):
        self.pending.extend(zip(feats, [int(p) for p in positions]))
        if flush:
            self.flush()

    def flush(self, keep=None):
        keep = self.R if keep is None else keep
        while len(self.pending) > keep:
            _, p = self.pending.pop(0)
            self.slot_pos[p % self.W] = p

    def propose(self, anchor, p0, top_k=16):
        self.flush()
        for _, p in self.pending:
            self.slot_pos[p % self.W] = p
        self.pending = []
        # Propose 7 deterministic tokens (some will match, some will reject -> tests partial accept!)
        drafts = [1 + ((int(anchor) + p0 + i) % (VOCAB - 2)) for i in range(7)]
        return drafts, {}


class FakeBatchBackend:
    """Reference batched backend verifying `verify_batch` + `accept_batch` across B >= 2 slots."""

    def __init__(self, model: FakeSlotModel):
        self.model = model
        self.batch_calls: list[int] = []
        self._pending_blocks: dict[int, list[int]] = {}

    def verify_batch(self, slots, blocks):
        self.batch_calls.append(len(slots))
        logits_list, feats_list = [], []
        self._pending_blocks.clear()
        for slot, blk in zip(slots, blocks):
            base = list(self.model.slot_histories[slot.slot_id])
            cur = list(base)
            rows = []
            for t in blk:
                cur.append(int(t))
                rows.append(self.model.logits_for(cur))
            logits_list.append(np.stack(rows, axis=0))
            feats_list.append(np.arange(len(blk) * 4, dtype=np.float16).reshape(len(blk), 4) + len(base))
            self._pending_blocks[slot.slot_id] = list(blk)
        return logits_list, feats_list

    def accept_batch(self, slots, accepted_counts):
        for slot, k in zip(slots, accepted_counts):
            blk = self._pending_blocks[slot.slot_id]
            h = self.model.slot_histories[slot.slot_id]
            h.extend(int(t) for t in blk[:k])
            slot.pos = len(h)
            slot.pending = 0
            slot.hi = max(slot.hi, slot.pos)


class FakeEngine(S.Engine):
    def __init__(self, with_drafter=True, ladder=(8192, 16384, 32768)):
        self.model = FakeSlotModel(ladder=ladder)
        self.v2 = True
        self.drafter = FakeDrafter() if with_drafter else None
        self.ngram = None
        self.tokens = None
        self.tok = FakeTokenizer()
        self.a = SimpleNamespace(
            cors_origin="",
            think=False,
            summary_think=False,
            max_tokens=64,
            presence=0.0,
            presence_nothink=0.0,
            min_p=0.0,
            dry=0.0,
            dry_base=1.75,
            dry_allowed=8,
            loop_guard=0,
            loop_span=1536,
        )
        self.ctx = self.model.cap(ladder[-1])
        self.stops = {STOP_ID}
        self.budgets = {}
        self.think_stop = [2, 3]
        self.think_close = 4
        self.think_forced = 0
        self.think_n = None
        self.min_p = 0.0
        self.breakers = frozenset()
        self.im_start = 60
        self.user_hdr = [60, 61]
        self.fed = []
        self.snaps = {}
        self.lock = threading.Lock()
        self.cycles = 0
        self.verify_end = 0.0
        self.acc_hist = [0] * 8
        self.tm = dict.fromkeys(("draft", "verify", "sample", "ctx", "host"), 0.0)
        self.v8 = None
        self.dec8 = None
        self.tree = None


def _make_req(rid: str, ids: list[int], max_tokens: int = 12, temp: float = 0.0) -> BatchRequest:
    return BatchRequest(
        rid=rid,
        created=0,
        ids=list(ids),
        max_tokens=max_tokens,
        temp=temp,
        top_p=1.0,
        top_k=20,
        stop=[],
        seed=42,
        presence=0.0,
        dry=0.0,
        think_budget=0,
        min_p=0.0,
        thinking=False,
        tools=None,
        stream=True,
        include_usage=False,
    )


def _drain(req: BatchRequest):
    deltas = []
    while True:
        kind, payload = req.events.get(timeout=5.0)
        if kind == "delta":
            deltas.append(payload)
        elif kind == "done":
            return "".join(deltas), payload
        elif kind == "error":
            raise AssertionError(f"request failed: {payload}")


class ContinuousBatchingTests(unittest.TestCase):
    def test_dynamic_kv_pool_growth_and_lru_eviction(self):
        eng = FakeEngine(with_drafter=False, ladder=(8192, 16384, 32768))
        pool = SlotPool(eng, max_batch=3, kv_pool_tokens=24576, log=lambda m: None)
        # Slot 0 already holds 8192. Acquire slot 0 and slot 1 at 8192 each (16384 used).
        s0 = pool.acquire([1, 2, 3], 100)
        self.assertEqual(s0.slot_id, 0)
        s1 = pool.acquire([4, 5, 6], 100)
        self.assertEqual(s1.slot_id, 1)
        self.assertEqual(pool.allocated_tokens(), 16384)

        # Release slot 0 (warm idle, holds 8192) and grow slot 1 to 16384 -> fits within 24576!
        pool.activate(s0)
        eng.fed = [1, 2, 3]
        pool.release(s0, keep_cache=True)
        self.assertTrue(pool.ensure_capacity(s1, 10000))
        self.assertEqual(s1.allocated_ctx, 16384)
        self.assertEqual(pool.allocated_tokens(), 24576)

        # Now grow slot 1 to 32768 -> exceeds kv_pool_tokens (24576) even after evicting s0 -> False
        self.assertFalse(pool.ensure_capacity(s1, 20000))

        # Acquire a new slot (s2) when pool is full (24576/24576): must evict warm idle s0 to allocate s2!
        s2 = pool.acquire([7, 8, 9], 100)
        self.assertIsNotNone(s2)
        self.assertEqual(s2.slot_id, 2)
        self.assertLessEqual(pool.allocated_tokens(), 24576)
        self.assertEqual(s0.allocated_ctx, 0)

    def test_prefix_aware_slot_acquisition_avoids_thrashing(self):
        eng = FakeEngine(with_drafter=False)
        pool = SlotPool(eng, max_batch=2, kv_pool_tokens=32768, log=lambda m: None)
        s0 = pool.acquire([10, 11, 12], 50)
        pool.activate(s0)
        eng.fed = [10, 11, 12, 13]
        pool.release(s0, keep_cache=True)

        s1 = pool.acquire([20, 21, 22], 50)
        self.assertEqual(s1.slot_id, 1)  # empty slot preferred over evicting warm s0
        pool.activate(s1)
        eng.fed = [20, 21, 22, 23]
        pool.release(s1, keep_cache=True)

        # Follow-up for client A must re-acquire slot 0; follow-up for client B must re-acquire slot 1!
        a2 = pool.acquire([10, 11, 12, 13, 14], 50)
        b2 = pool.acquire([20, 21, 22, 23, 24], 50)
        self.assertEqual(a2.slot_id, 0)
        self.assertEqual(b2.slot_id, 1)

    def test_two_and_four_clients_parity_interleaved_and_batched(self):
        prompts = [
            [5, 6, 7, 8, 9],
            [15, 16, 17, 18, 19, 20],
            [25, 26, 27],
            [35, 36, 37, 38, 39, 40, 41],
        ]
        # Ground truth: run each prompt alone on a fresh single-client engine
        expected = []
        for p in prompts:
            e = FakeEngine(with_drafter=True)
            text, _, n, _, _ = e.generate(p, 14, 0.0, 1.0, 20, [], 42, lambda d: None, 0.0, 0.0, 0, 0.0)
            expected.append((text, n))

        # Test both interleaved (Step 1A) and batched backend (Step 1B hook) for 4 concurrent clients
        for use_backend in (False, True):
            eng = FakeEngine(with_drafter=True)
            backend = FakeBatchBackend(eng.model) if use_backend else None
            sched = BatchScheduler(
                eng, S, max_batch=4, kv_pool_tokens=32768, prefill_chunk=128, batch_backend=backend, log=lambda m: None
            )
            reqs = [_make_req(f"r{i}", p, max_tokens=14) for i, p in enumerate(prompts)]
            for r in reqs:
                sched.submit(r)
            for _ in range(200):
                if not sched.step_once():
                    break
            for i, r in enumerate(reqs):
                text, res = _drain(r)
                self.assertEqual((text, res["tokens"]), expected[i], f"mismatch client {i} (batched={use_backend})")
            if use_backend:
                self.assertTrue(any(b >= 2 for b in backend.batch_calls), f"expected batched calls, got {backend.batch_calls}")
            for s in sched.pool.slots:
                if s.allocated_ctx > 0:
                    self.assertEqual(s.pos, len(s.fed), f"slot {s.slot_id} pos/fed drift (batched={use_backend})")

    def test_chunked_prefill_interleaves_with_active_decoder(self):
        eng = FakeEngine(with_drafter=False)
        sched = BatchScheduler(eng, S, max_batch=2, kv_pool_tokens=32768, prefill_chunk=64, log=lambda m: None)

        # Client 1 starts decoding
        r1 = _make_req("c1", [1, 2, 3, 4], max_tokens=20)
        sched.submit(r1)
        sched.step_once()  # prefills c1 and emits first token
        self.assertEqual(sched.pool.slots[0].state, "decoding")

        # Client 2 arrives with a 320-token prompt (5 chunks of 64)
        r2 = _make_req("c2", [10 + (i % 20) for i in range(320)], max_tokens=5)
        sched.submit(r2)

        c1_progress_during_c2_prefill = []
        for _ in range(10):
            sched.step_once()
            if sched.pool.slots[1].state == "prefilling":
                c1_progress_during_c2_prefill.append(len(r1.out))

        # Client 1 MUST have kept decoding tokens while Client 2 was still prefilling!
        self.assertGreaterEqual(len(c1_progress_during_c2_prefill), 3)
        self.assertGreater(c1_progress_during_c2_prefill[-1], c1_progress_during_c2_prefill[0])

        # Finish both
        for _ in range(100):
            if not sched.step_once():
                break
        _, res1 = _drain(r1)
        _, res2 = _drain(r2)
        self.assertEqual(res1["tokens"], 20)
        self.assertEqual(res2["tokens"], 5)

    def test_concurrent_http_sse_and_health(self):
        eng = FakeEngine(with_drafter=True)
        backend = FakeBatchBackend(eng.model)
        sched = BatchScheduler(
            eng, S, max_batch=2, kv_pool_tokens=32768, prefill_chunk=64, batch_backend=backend, log=lambda m: None
        )
        sched.start()
        srv = S.ThreadingHTTPServer(("127.0.0.1", 0), make_batched_handler(eng, sched, S))
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            def call_sse(msg_text):
                body = json.dumps({
                    "model": S.MODEL_ID,
                    "messages": [{"role": "user", "content": msg_text}],
                    "max_tokens": 12,
                    "temperature": 0.0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }).encode()
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=body,
                    headers={"Content-Type": "application/json"},
                )
                chunks = []
                with urllib.request.urlopen(req, timeout=10) as resp:
                    for raw in resp:
                        line = raw.decode().strip()
                        if line.startswith("data: ") and line != "data: [DONE]":
                            chunks.append(json.loads(line[6:]))
                return chunks

            results = {}
            threads = [
                threading.Thread(target=lambda k=k, m=m: results.__setitem__(k, call_sse(m)))
                for k, m in (("a", "alpha prompt"), ("b", "beta prompt"))
            ]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=10)

            self.assertEqual(set(results), {"a", "b"})
            for k in ("a", "b"):
                usage = [c["usage"] for c in results[k] if "usage" in c]
                self.assertEqual(len(usage), 1)
                self.assertEqual(usage[0]["completion_tokens"], 12)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                h = json.loads(resp.read().decode())
            self.assertEqual(h["batch"]["max_batch"], 2)
            self.assertEqual(h["batch"]["total_requests"], 2)
        finally:
            srv.shutdown()
            srv.server_close()
            sched.stop()

    def test_single_to_batch_transition_flushes_pending_and_syncs_back(self):
        eng = FakeEngine(with_drafter=True)
        # Add prefill_block / features_prefill to FakeSlotModel so pending flush path executes
        eng.model.has_prefill = lambda: True

        def prefill_block(ids, logits=True):
            h = eng.model._hist()
            p0 = len(h)
            h.extend(int(t) for t in ids)
            eng.model.pos = len(h)
            eng.model.pending = 0
            eng.model.hi = max(eng.model.hi, eng.model.pos)
            eng.model._pf_feats = np.arange(len(ids) * 4, dtype=np.float16).reshape(len(ids), 4) + p0
            return eng.model.logits_for(h) if logits else None

        eng.model.prefill_block = prefill_block
        eng.model.features_prefill = lambda n: eng.model._pf_feats[:n]

        backend = FakeBatchBackend(eng.model)
        gpu_live = set()
        synced_back = []
        backend.can_batch_slots = lambda slots: all((s.slot_id in gpu_live) or (s.pending == 0) for s in slots)
        orig_verify = backend.verify_batch

        def wrapped_verify(slots, blocks):
            for s in slots:
                assert s.slot_id in gpu_live or s.pending == 0
                gpu_live.add(s.slot_id)
            return orig_verify(slots, blocks)

        def sync_to_bridge(slot):
            if slot.slot_id in gpu_live:
                gpu_live.discard(slot.slot_id)
                slot.pending = 0
                synced_back.append(slot.slot_id)

        backend.verify_batch = wrapped_verify
        backend.sync_slot_to_bridge = sync_to_bridge

        sched = BatchScheduler(
            eng, S, max_batch=2, kv_pool_tokens=32768, prefill_chunk=64, batch_backend=backend, log=lambda m: None
        )
        # Client 1 starts alone and runs 2 single-client speculative steps (leaving slot0.pending > 0)
        r1 = _make_req("r1", [5, 6, 7, 8], max_tokens=16)
        sched.submit(r1)
        sched.step_once()
        sched.step_once()
        self.assertGreater(sched.pool.slots[0].pending, 0)

        # Client 2 joins mid-stream -> must flush slot 0 pending cleanly, then batch both, then sync back on finish!
        r2 = _make_req("r2", [15, 16, 17, 18], max_tokens=10)
        sched.submit(r2)
        for _ in range(100):
            if not sched.step_once():
                break

        t1, res1 = _drain(r1)
        t2, res2 = _drain(r2)
        self.assertEqual(res1["tokens"], 16)
        self.assertEqual(res2["tokens"], 10)
        self.assertTrue(any(b == 2 for b in backend.batch_calls))
        self.assertIn(0, synced_back)
        self.assertIn(1, synced_back)

        # Verify bit-exact parity against single-client execution!
        for prompt, max_tok, got in (([5, 6, 7, 8], 16, t1), ([15, 16, 17, 18], 10, t2)):
            e = FakeEngine(with_drafter=True)
            exp_text, _, _, _, _ = e.generate(prompt, max_tok, 0.0, 1.0, 20, [], 42, lambda d: None, 0.0, 0.0, 0, 0.0)
            self.assertEqual(got, exp_text)

    def test_dec_batch_lazy_tree_commit_parity(self):
        """Verify V8DecBatch lazy commit + _flush_lazy_numpy matches exact sequential GDN recurrence on a tree path."""
        from v8_dec_batch import _flush_lazy_numpy, _make_lazy_mats, _tree_masks

        rng = np.random.default_rng(7)
        # Branched tree: 0 -> 1 -> 3, 0 -> 2 -> 5 -> 7, 1 -> 4, 2 -> 6
        parent = [-1, 0, 0, 1, 1, 2, 2, 5]
        path = [0, 2, 5, 7]
        anc, _ctap = _tree_masks(parent)
        l_inc = anc.astype(np.float64)
        l_str = l_inc - np.eye(8)

        nv, dk, dv = 48, 128, 128
        kh = rng.standard_normal((nv, 8, dk)) * 0.1
        vh = rng.standard_normal((nv, 8, dv)) * 0.1
        beta = rng.uniform(0.05, 0.5, size=(nv, 8, 1))
        g = -rng.uniform(0.01, 0.3, size=(nv, 8, 1))
        s0 = rng.standard_normal((nv, dk, dv)) * 0.05

        # Build WY/UT pending tape along tree anc
        cum = np.matmul(g.reshape(nv, 1, 8), l_inc.T).reshape(nv, 8, 1)
        pair = np.exp(np.minimum(cum - cum.reshape(nv, 1, 8), 0.0)) * l_inc
        kb, vb = kh * beta, vh * beta
        n = np.matmul(kb, kh.transpose(0, 2, 1)) * (pair * l_str)
        inv = np.linalg.inv(np.eye(8)[None, :, :] + n)
        rhs = np.concatenate([vb, kb * np.exp(cum)], axis=-1)
        x = np.matmul(inv, rhs)
        u, wk = x[..., :dv], x[..., dv:]
        crow = np.zeros((nv, 1, dv), np.float64)
        crow[:, 0, :8] = cum.reshape(nv, 8)
        pend = np.concatenate([kh, u, wk, crow], axis=1).astype(np.float16)

        # Sequential ground-truth recurrence along accepted tree path [0, 2, 5, 7]
        s_ref = s0.copy()
        for r in path:
            s_ref = s_ref * np.exp(g[:, r : r + 1, :])
            pred = np.matmul(kh[:, r : r + 1, :], s_ref)  # (nv, 1, dv)
            delta = (vh[:, r : r + 1, :] - pred) * beta[:, r : r + 1, :]
            s_ref = s_ref + np.matmul(kh[:, r : r + 1, :].transpose(0, 2, 1), delta)

        # Flush via V8DecBatch's lazy commit
        conv = rng.standard_normal((11, 10240)).astype(np.float16)
        conv_ref = conv[[3 + 2, 3 + 5, 3 + 7]].copy()
        rec = s0.astype(np.float16).copy()
        csel, cm, cl, has_p = _make_lazy_mats(path)
        self.assertTrue(has_p)
        _flush_lazy_numpy(conv, rec, pend, csel, cm, cl)

        np.testing.assert_allclose(conv[:3], conv_ref, atol=1e-3)
        np.testing.assert_allclose(rec.astype(np.float32), s_ref.astype(np.float32), atol=5e-3, rtol=1e-2)
        self.assertEqual(float(np.max(np.abs(pend))), 0.0)

    def test_decode_steps_per_prefill_ratio_and_system_snapshot_clone(self):
        """Verify decode_steps_per_prefill paces big prefills and cross-slot 'system' snapshot clone reuses prefix."""
        eng = FakeEngine(with_drafter=False)
        # Attach minimal _kv_rows + kv-aware _restore to FakeEngine to exercise cross-slot system cloning.
        kv_store: dict[int, np.ndarray] = {}
        orig_restore = eng._restore

        def _kv_rows(n, put=None):
            sid = sched.pool.active_slot.slot_id
            if put is None:
                return {"k": kv_store.get(sid, np.zeros(n, np.float32))[:n].copy()}
            kv_store[sid] = put["k"].copy()
            return {}

        def _restore_with_kv(snap):
            orig_restore(snap)
            if "kv" in snap:
                _kv_rows(len(snap["ids"]), put=snap["kv"])
                eng.snaps["system"] = {k: v for k, v in snap.items() if k != "kv"}

        eng._kv_rows = _kv_rows
        eng._restore = _restore_with_kv

        sched = BatchScheduler(
            eng, S, max_batch=2, kv_pool_tokens=32768, prefill_chunk=64, decode_steps_per_prefill=3, log=lambda m: None
        )
        # 1) Slot 0 runs a short request and saves a 'system' snapshot of prefix [10, 11, 12, 13]
        sys_prefix = [10, 11, 12, 13]
        r0 = _make_req("r0", sys_prefix + [20, 21], max_tokens=20)
        sched.submit(r0)
        sched.step_once()  # slot 0 prefills + emits 1st token
        s0 = sched.pool.slots[0]
        sched.pool.activate(s0)
        eng.snaps["system"] = {"ids": list(sys_prefix), **eng.model.snapshot()}
        kv_store[0] = np.full(16, 42.0, np.float32)
        sched.pool._save_active()

        # 2) Submit slot 1 with same sys_prefix + 320 new tokens while slot 0 is actively decoding
        r1 = _make_req("r1", sys_prefix + list(range(100, 420)), max_tokens=4)
        sched.submit(r1)
        prefill_steps = 0
        decode_steps_during_pf = 0
        for _ in range(40):
            s1_before = sched.pool.slots[1].request.prefill_cursor if sched.pool.slots[1].request else -1
            s0_before = len(r0.out)
            sched.step_once()
            if sched.pool.slots[1].state == "prefilling":
                if r1.prefill_cursor > s1_before:
                    prefill_steps += 1
                if len(r0.out) > s0_before:
                    decode_steps_during_pf += 1
            elif r1.prefill_initialized and r1.prefill_cursor >= len(r1.ids):
                break
        # Cross-slot clone must have reused the 4-token system prefix!
        self.assertEqual(r1.prefill_reused, 4)
        # Active decoder (slot 0) must advance multiple decode cycles per chunked prefill step (>= 2x)
        self.assertGreaterEqual(decode_steps_during_pf, prefill_steps * 2)

    def test_v8_chunked_prefill_stops_on_128_boundary(self):
        """Verify intermediate V8 chunks stop at 128-aligned span_end instead of falling through to bridge."""
        eng = FakeEngine(with_drafter=False)
        v8_calls: list[tuple[int, int]] = []
        bridge_calls: list[int] = []

        class _FakeV8:
            def can_start(self, i, n):
                return i % 128 == 0 and n >= 128

            def sync_from_bridge(self):
                pass

            def rewind(self, n):
                pass

        eng.v8 = _FakeV8()
        eng.v8min = 256
        eng._v8_start = lambda i, end: ((i + 127) // 128) * 128
        eng._v8_pairs = lambda rem: (rem // 128, 0)
        orig_feed = eng._feed

        def _feed_blocks(ids_, ingest):
            bridge_calls.append(len(ids_))
            out = orig_feed(ids_, ingest)
            eng.model.pending = 0
            return out

        def _feed_spy(ids_, ingest=None, **kw):
            bridge_calls.append(len(ids_))
            return orig_feed(ids_, ingest)

        def _v8_seg(ids, i, end, cuts, ingest, done):
            v8_calls.append((i, end))
            eng.fed.extend(ids[i:end])
            eng.model.pos += end - i
            return end, np.zeros(64, dtype=np.float32)

        eng._feed_blocks = _feed_blocks
        eng._feed = _feed_spy
        eng._v8_segments = _v8_seg

        sched = BatchScheduler(eng, S, max_batch=2, kv_pool_tokens=32768, prefill_chunk=512, log=lambda m: None)
        s0 = sched.pool.acquire([1] * 2000, 2200)
        sched.pool.activate(s0)
        # Seed slot 0 at unaligned cached position 200 (200 % 128 = 72 -> 56 tokens to 256)
        eng.fed = [1] * 200
        eng.model.pos = 200
        sched.pool._save_active()

        req = _make_req("r_align", [1] * 2000, max_tokens=2)
        s0.request = req
        req.slot_id = 0
        # Chunk 1: aligns 200->256 via 1 bridge call (56 tok), then V8 256->640 (384 tok), STOPS at 640!
        sched._step_prefill(s0, req, 512)
        self.assertEqual(req.prefill_cursor, 640)
        self.assertEqual(bridge_calls, [56])
        self.assertEqual(v8_calls, [(256, 640)])
        # Chunk 2: starts aligned at 640 -> pure 512 V8 tokens (640->1152), ZERO bridge calls!
        sched._step_prefill(s0, req, 512)
        self.assertEqual(req.prefill_cursor, 1152)
        self.assertEqual(bridge_calls, [56])
        self.assertEqual(v8_calls, [(256, 640), (640, 1152)])

    def test_tp2_multi_slot_pool_clone_and_batch2_backend(self):
        """Verify TP2 multi-slot SlotPool, local 'system' clone, and Tp2BatchBackend B=2/B=4 pairing."""
        tp2_dir = str(Path(__file__).resolve().parents[1] / "research" / "v8_prefill" / "pipe" / "tp2")
        if tp2_dir not in sys.path:
            sys.path.insert(0, tp2_dir)
        from tp2.tp2_batch_backend import Tp2BatchBackend

        ops_log: list[tuple] = []

        class _FakeTp2Cli:
            T = 16
            Lmax = 32768
            has_multi_slot = True
            has_batch2 = True
            has_emb_ids = True
            has_topk_rdma = True
            has_gpu_draft = True

            def __init__(self):
                self.slot_lmax = {0: 8192}
                self.active_slot = 0
                self.sys_pos = 0
                self.verify_b2_calls = 0

            def set_slot(self, sid, need_ctx=0, keep_rows=0):
                self.active_slot = sid
                cur = self.slot_lmax.get(sid, 0)
                if need_ctx > cur:
                    for rung in (8192, 16384, 32768):
                        if rung >= need_ctx:
                            cur = rung
                            break
                    self.slot_lmax[sid] = cur
                ops_log.append(("set_slot", sid, need_ctx))
                return cur

            def free_slot(self, sid):
                self.slot_lmax[sid] = 0
                ops_log.append(("free_slot", sid))

            def save_sys(self, sid, pos):
                self.sys_pos = pos
                ops_log.append(("save_sys", sid, pos))
                return 1.0

            def clone_slot(self, src, dst, n_tokens, need_ctx=0, use_sys=True):
                lmax = self.set_slot(dst, max(need_ctx, n_tokens), 0)
                ops_log.append(("clone_slot", src, dst, n_tokens, use_sys))
                return lmax, 2.5

            def draft_sync_ring(self, ring, slot_pos):
                return 1.0

            def draft_step(self, anchor, p0, anchor_emb=None, commit_p0=0, commit_path=None, xfer_rows=None, top_k=16, ingest_only=False):
                if ingest_only:
                    return None, None, None, None, {"cm_ms": 0.1, "gpu_ms": 0.1, "head_ms": 0.0, "tot_ms": 0.2}
                ids = np.tile(np.arange(1, 1 + top_k, dtype=np.uint32), (7, 1))
                vals = np.zeros((7, top_k), dtype=np.float32)
                r_out = np.ones(7, dtype=np.float32)
                hp_out = np.zeros((7, 256), dtype=np.float16)
                return ids, vals, r_out, hp_out, {"cm_ms": 0.1, "gpu_ms": 3.0, "head_ms": 2.0, "tot_ms": 5.0}

            def verify_batch2(self, sa, p0a, para, depa, toka, sb, p0b, parb, depb, tokb, emb_ht=None, want_logits=False, want_topk=0):
                self.verify_b2_calls += 1
                # Accept 2 draft tokens per slot (path [0, 1, 2], next token = (tok[2] + 3) % 40 + 5)
                am = np.zeros(16, dtype=np.int64)
                for off, tk in ((0, toka), (8, tokb)):
                    am[off + 0] = int(tk[1])
                    am[off + 1] = int(tk[2])
                    am[off + 2] = (int(tk[2]) + 3) % 40 + 5
                return {
                    "argmax": am,
                    "maxval": np.ones(16, dtype=np.float32),
                    "logits": None,
                    "topk_ids": None,
                    "topk_vals": None,
                    "taps": np.zeros((16, 8), dtype=np.float16),
                    "ms_layers": 45.0,
                    "ms_head": 3.0,
                    "ms_total": 48.0,
                }

            def commit(self, p0, path):
                return 0.2

        eng = FakeEngine(with_drafter=True)
        cli = _FakeTp2Cli()
        mb = eng.model
        mb.is_tp2_only = True
        mb.has_multi_slot = True
        mb.cli = cli
        mb.T = 16
        mb.ladder = [8192, 16384, 32768]
        mb.ctx = 8192
        mb.Lmax = 8192
        mb.active_slot_id = 0
        mb.emb = np.zeros((64, 8), dtype=np.float16)
        mb.cap = lambda c: int(c) - 64
        mb.tp2_set_slot = lambda sid, need_ctx=0, keep_rows=0: (
            setattr(mb, "active_slot_id", sid) or cli.set_slot(sid, need_ctx, keep_rows)
        )
        mb.tp2_free_slot = lambda sid: cli.free_slot(sid)
        mb.tp2_save_sys = lambda sid, pos: cli.save_sys(sid, pos)
        mb.tp2_clone_slot = lambda src, dst, n_tok, need_ctx=0, use_sys=True: cli.clone_slot(src, dst, n_tok, need_ctx, use_sys)

        class _FakeFast:
            can_drafter = True
            def build_tree_from_gpu_draft(self, anchor, ids_tk, vals_tk, r_out, hp_out, n, topc, tau, top_k=16, use_tree=True):
                tok = np.array([anchor] + [((anchor + j) % 40) + 5 for j in range(1, 8)], dtype=np.int64)
                return np.arange(-1, 7, dtype=np.int64), tok, np.arange(8, dtype=np.int64), False

        class _FakeTp2Verifier:
            use_tree = True
            use_topk_rdma = True
            topc = 4
            tau = 1.5
            fast = _FakeFast()
            _deferred_commit = None
            _gpu_draft_pos = -1
            _d_ring_gen = 0
            _gpu_ring_gen = 0
            req = {"commit_ms": 0.0}
            def _can_gpu_draft(self):
                return True
            def _flush_deferred_commit(self, ingest_taps=True):
                self._deferred_commit = None

        eng.tp2 = _FakeTp2Verifier()
        eng.user_hdr = [1, 2]
        backend = Tp2BatchBackend(eng, log=lambda m: None)
        sched = BatchScheduler(eng, S, max_batch=4, kv_pool_tokens=65536, prefill_chunk=512, batch_backend=backend, log=lambda m: None)

        # Submit 2 concurrent requests sharing a 300-token system prompt (user_hdr = [1, 2])
        sys_p = [7] * 300
        r0 = _make_req("tp2_r0", sys_p + [1, 2, 10, 11], max_tokens=10)
        r1 = _make_req("tp2_r1", sys_p + [1, 2, 20, 21], max_tokens=10)
        sched.submit(r0)
        sched.submit(r1)
        for _ in range(80):
            if not sched.step_once():
                break
        _, res0 = _drain(r0)
        _, res1 = _drain(r1)
        self.assertEqual(res0["tokens"], 10)
        self.assertEqual(res1["tokens"], 10)
        self.assertGreater(cli.verify_b2_calls, 0)
        self.assertIn(("save_sys", 0, 300), ops_log)
        self.assertTrue(any(op[0] == "clone_slot" and op[1] == 0 and op[2] == 1 and op[3] == 300 for op in ops_log))

    def test_tp2_batch4_and_draft_batch_dispatch(self):
        """Verify Tp2BatchBackend dispatches single-pass VERIFY_BATCH4 (B=3..4) and DRAFT_BATCH (B=2..4)."""
        tp2_dir = str(Path(__file__).resolve().parents[1] / "research" / "v8_prefill" / "pipe" / "tp2")
        if tp2_dir not in sys.path:
            sys.path.insert(0, tp2_dir)
        from tp2.tp2_batch_backend import Tp2BatchBackend

        class _FakeTp2Cli4:
            T = 16
            Lmax = 32768
            has_multi_slot = True
            has_batch2 = True
            has_batch4 = True
            has_draft_batch = True
            has_emb_ids = True
            has_topk_rdma = True
            has_gpu_draft = True

            def __init__(self):
                self.slot_lmax = {0: 8192}
                self.active_slot = 0
                self.verify_b4_bs: list[int] = []
                self.draft_batch_bs: list[int] = []
                self.commit_batch_calls = 0

            def set_slot(self, sid, need_ctx=0, keep_rows=0):
                self.active_slot = sid
                cur = self.slot_lmax.get(sid, 0)
                if need_ctx > cur:
                    cur = 8192
                    self.slot_lmax[sid] = cur
                return cur

            def free_slot(self, sid):
                self.slot_lmax[sid] = 0

            def save_sys(self, sid, pos):
                return 0.5

            def clone_slot(self, src, dst, n_tokens, need_ctx=0, use_sys=True):
                return self.set_slot(dst, max(need_ctx, n_tokens), 0), 1.0

            def draft_sync_ring(self, ring, slot_pos):
                return 0.5

            def draft_step(self, anchor, p0, anchor_emb=None, commit_p0=0, commit_path=None, xfer_rows=None, top_k=16, ingest_only=False):
                if ingest_only:
                    return None, None, None, None, {"cm_ms": 0.1, "gpu_ms": 0.1, "head_ms": 0.0, "tot_ms": 0.2}
                ids = np.tile(np.arange(1, 1 + top_k, dtype=np.uint32), (7, 1))
                vals = np.zeros((7, top_k), dtype=np.float32)
                return ids, vals, np.ones(8, dtype=np.float32), np.zeros((7, 256), dtype=np.float16), {"tot_ms": 5.0}

            def draft_batch(self, slot_ids, p0s, anc_ids, cm_p0s, cm_paths, top_k=16):
                B = len(slot_ids)
                self.draft_batch_bs.append(B)
                ids = np.tile(np.arange(1, 1 + top_k, dtype=np.uint32), (B, 7, 1))
                vals = np.zeros((B, 7, top_k), dtype=np.float32)
                r_out = np.ones((B, 8), dtype=np.float32)
                hp_out = np.zeros((B, 7, 256), dtype=np.float16)
                return ids, vals, r_out, hp_out, {"cm_ms": 0.0, "gpu_ms": 6.0, "head_ms": 7.0, "tot_ms": 13.0}

            def verify_batch4(self, slot_ids, p0s, parents, depths, tok_ids, want_topk=0):
                B = len(slot_ids)
                self.verify_b4_bs.append(B)
                am = np.zeros(32, dtype=np.int64)
                for b in range(B):
                    tk = tok_ids[b]
                    am[b * 8 + 0] = int(tk[1])
                    am[b * 8 + 1] = int(tk[2])
                    am[b * 8 + 2] = (int(tk[2]) + 3) % 40 + 5
                return {
                    "argmax": am,
                    "maxval": np.ones(32, dtype=np.float32),
                    "logits": None,
                    "topk_ids": None,
                    "topk_vals": None,
                    "taps": None,
                    "ms_layers": 79.0,
                    "ms_head": 5.6,
                    "ms_total": 84.6,
                }

            def verify_batch2(self, sa, p0a, para, depa, toka, sb, p0b, parb, depb, tokb, emb_ht=None, want_logits=False, want_topk=0):
                am = np.zeros(16, dtype=np.int64)
                for off, tk in ((0, toka), (8, tokb)):
                    am[off + 0] = int(tk[1])
                    am[off + 1] = int(tk[2])
                    am[off + 2] = (int(tk[2]) + 3) % 40 + 5
                return {"argmax": am, "maxval": np.ones(16, dtype=np.float32), "logits": None, "topk_ids": None, "topk_vals": None, "taps": None, "ms_layers": 65.0, "ms_head": 3.0, "ms_total": 68.0}

            def commit_batch(self, sa, p0a, patha, sb, p0b, pathb):
                self.commit_batch_calls += 1
                return 0.2

            def commit(self, p0, path):
                return 0.1

        eng = FakeEngine(with_drafter=True)
        cli = _FakeTp2Cli4()
        mb = eng.model
        mb.is_tp2_only = True
        mb.has_multi_slot = True
        mb.cli = cli
        mb.T = 16
        mb.ladder = [8192, 16384, 32768]
        mb.ctx = 8192
        mb.Lmax = 8192
        mb.active_slot_id = 0
        mb.emb = np.zeros((64, 8), dtype=np.float16)
        mb.cap = lambda c: int(c) - 64
        mb.tp2_set_slot = lambda sid, need_ctx=0, keep_rows=0: (
            setattr(mb, "active_slot_id", sid) or cli.set_slot(sid, need_ctx, keep_rows)
        )
        mb.tp2_free_slot = lambda sid: cli.free_slot(sid)
        mb.tp2_save_sys = lambda sid, pos: cli.save_sys(sid, pos)
        mb.tp2_clone_slot = lambda src, dst, n_tok, need_ctx=0, use_sys=True: cli.clone_slot(src, dst, n_tok, need_ctx, use_sys)

        class _FakeFast4:
            can_drafter = True
            def build_tree_from_gpu_draft(self, anchor, ids_tk, vals_tk, r_out, hp_out, n, topc, tau, top_k=16, use_tree=True):
                tok = np.array([anchor] + [((anchor + j) % 40) + 5 for j in range(1, 8)], dtype=np.int64)
                return np.arange(-1, 7, dtype=np.int64), tok, np.arange(8, dtype=np.int64), False

        class _FakeTp2Verifier4:
            use_tree = True
            use_topk_rdma = True
            topc = 4
            tau = 1.5
            fast = _FakeFast4()
            _deferred_commit = None
            _gpu_draft_pos = -1
            _d_ring_gen = 0
            _gpu_ring_gen = 0
            req = {"commit_ms": 0.0}
            def _can_gpu_draft(self):
                return True
            def _flush_deferred_commit(self, ingest_taps=True):
                self._deferred_commit = None

        eng.tp2 = _FakeTp2Verifier4()
        eng.user_hdr = [1, 2]
        backend = Tp2BatchBackend(eng, log=lambda m: None)
        sched = BatchScheduler(eng, S, max_batch=4, kv_pool_tokens=65536, prefill_chunk=512, batch_backend=backend, log=lambda m: None)

        reqs = [_make_req(f"b4_r{i}", [7] * 32 + [1, 2, 10 + i, 20 + i], max_tokens=40) for i in range(4)]
        for r in reqs:
            sched.submit(r)
        for _ in range(200):
            if not sched.step_once():
                break
        for r in reqs:
            _, res = _drain(r)
            self.assertEqual(res["tokens"], 40)
        self.assertIn(4, cli.verify_b4_bs)
        self.assertIn(4, cli.draft_batch_bs)

    def test_prefill_slot_picking_prevents_slot3_starvation(self):
        """Verify _pick_prefill_slot uses FIFO arrival order (no slot-ID starvation) and prioritizes tiny <=128 continuations."""
        eng = FakeEngine()
        sched = BatchScheduler(eng, S, max_batch=4, kv_pool_tokens=16384, prefill_chunk=256, log=lambda m: None)
        s0, s1, s2, s3 = sched.pool.slots
        # Newer long prompt on slot 0, older long prompt on slot 3 -> slot 3 MUST win (FIFO, not slot_id!)
        r_new = _make_req("new_s0", [5] * 400, max_tokens=4)
        r_old = _make_req("old_s3", [6] * 400, max_tokens=4)
        r_old.t_enqueued = 100.0
        r_new.t_enqueued = 200.0
        s0.state = "prefilling"; s0.request = r_new
        s3.state = "prefilling"; s3.request = r_old
        pick, rem = sched._pick_prefill_slot([s0, s3])
        self.assertIs(pick, s3)
        self.assertEqual(rem, 400)

        # Tiny <=128-token continuation on slot 2 jumps ahead of long prefills regardless of slot_id
        r_tiny = _make_req("tiny_s2", [7] * 60, max_tokens=4)
        r_tiny.t_enqueued = 300.0
        s2.state = "prefilling"; s2.request = r_tiny
        pick2, rem2 = sched._pick_prefill_slot([s0, s2, s3])
        self.assertIs(pick2, s2)
        self.assertEqual(rem2, 60)

        # Short <=1024-token turn (e.g. 210 tok) jumps ahead of a huge 63k cold prefill
        r_huge = _make_req("huge_s0", [8] * 4000, max_tokens=4)
        r_huge.t_enqueued = 10.0
        r_short = _make_req("short_s1", [9] * 210, max_tokens=4)
        r_short.t_enqueued = 500.0
        s0.state = "prefilling"; s0.request = r_huge
        s1.state = "prefilling"; s1.request = r_short
        pick3, rem3 = sched._pick_prefill_slot([s0, s1])
        self.assertIs(pick3, s1)
        self.assertEqual(rem3, 210)

    def test_sys_static_prefix_cut_and_multi_snapshot_tp2_clone(self):
        """Verify _find_static_sys_cut isolates static system prefix before dynamic date/cwd footers and
        allows cross-slot TP2 local cloning even when multiple distinct system snapshot lengths exist."""
        class _WordTok:
            def __init__(self):
                self.vocab = {
                    1: "STATIC ",
                    2: "\nCurrent date: 2026-12-06",
                    3: "\nCurrent date: 2026-12-07",
                    4: "\nCurrent working directory: /tmp/a",
                    5: "\nCurrent working directory: /tmp/b",
                    9: "<|im_start|>user\n",
                }
            def decode(self, ids, skip_special_tokens=False):
                return "".join(self.vocab.get(t, f"t{t} ") for t in ids)

        eng = FakeEngine()
        eng.tok = _WordTok()
        eng.user_hdr = [9]
        eng.model.is_tp2_only = True
        eng.model.has_multi_slot = True
        eng.model._tp2_sys_positions = []
        cloned = []
        eng.model.tp2_save_sys = lambda sid, pos: None
        eng.model.tp2_set_slot = lambda sid, need_ctx=0, keep_rows=0: max(8192, need_ctx)
        def _fake_clone(src, dst, n_tokens, need_ctx=0, use_sys=True):
            cloned.append((src, dst, n_tokens, use_sys))
            return max(8192, need_ctx), 12.0
        eng.model.tp2_clone_slot = _fake_clone

        sched = BatchScheduler(eng, S, max_batch=4, kv_pool_tokens=32768, prefill_chunk=1024, log=lambda m: None)
        static_prefix = [1] * 600
        # Session A: 600 static + 10 dynamic date/cwd + user_hdr + user prompt
        ids_a = static_prefix + [2] + [4] * 9 + [9] + [10] * 30
        sys_cut_a = 610
        cut = sched._find_static_sys_cut(ids_a, sys_cut_a)
        self.assertEqual(cut, 600)

        # Populate slot 0 as warm donor with BOTH sys_static (600) and system (610), plus a second saved pos (700)
        s0, s1 = sched.pool.slots[0], sched.pool.slots[1]
        s0.initialized = True
        s0.fed = list(ids_a)
        s0.snaps = {
            "sys_static": {"ids": list(static_prefix), "tp2_sys_saved": True},
            "system": {"ids": list(ids_a[:sys_cut_a]), "tp2_sys_saved": True},
        }
        eng.model._tp2_sys_positions = [600, 610, 700]
        eng.model._tp2_sys_pos = 700  # Even though latest global pos is 700, 600 is in the 4-entry bank!

        # Session B has different date/cwd footer -> misses 'system', MUST hit 'sys_static' at 600 via TP2 local clone!
        ids_b = static_prefix + [3] + [5] * 12 + [9] + [11] * 30
        res = sched._try_clone_system_snapshot(s1, ids_b)
        self.assertIsNotNone(res)
        reused, how = res
        self.assertEqual(reused, 600)
        self.assertIn("sys_static", how)
        self.assertEqual(cloned, [(0, 1, 600, True)])

    def test_summary_compaction_frees_kv_and_skips_tp2_sysk(self):
        """Verify one-shot compaction/summary requests release KV on finish (keep_cache=False),
        never pollute system snapshots, and skip slow Python _save_sysk on TP2 multi-slot."""
        eng = FakeEngine()
        eng.model.is_tp2_only = True
        eng.model.has_multi_slot = True
        eng.model.tp2_set_slot = lambda sid, need_ctx=0, keep_rows=0: max(8192, need_ctx)
        freed = []
        eng.model.tp2_free_slot = lambda sid: freed.append(sid)
        sysk_calls = []
        eng._save_sysk = lambda ids: sysk_calls.append(len(ids))

        sched = BatchScheduler(eng, S, max_batch=2, kv_pool_tokens=32768, prefill_chunk=256, log=lambda m: None)
        req = _make_req("compact_0", [20, 21, 22, 23, 24], max_tokens=2)
        req.is_summary = True
        sched.submit(req)
        for _ in range(30):
            sched.step_once()
            if req.done:
                break
        self.assertTrue(req.done)
        self.assertEqual(sysk_calls, [], "TP2 multi-slot must skip slow Python _save_sysk!")
        self.assertEqual(sched.pool.slots[0].state, "idle")
        self.assertEqual(sched.pool.slots[0].allocated_ctx, 0, "Compaction slot KV must be freed on finish!")
        self.assertIn(0, freed)

    def test_pool_status_is_read_only_and_never_clobbers_active_slot(self):
        """Regression test: HTTP /health calls pool.status() concurrently with the scheduler thread.
        status() MUST NEVER call _save_active() or clobber active_slot.pos / tp2_deferred_commit."""
        eng = FakeEngine()
        class _FakeTp2:
            _deferred_commit = None
            _gpu_draft_pos = 0
            _d_ring_gen = 0
            _gpu_ring_gen = 0
        eng.tp2 = _FakeTp2()
        sched = BatchScheduler(eng, S, max_batch=2, kv_pool_tokens=32768, prefill_chunk=256, log=lambda m: None)
        s0 = sched.pool.slots[0]
        sched.pool.active_slot = s0
        s0.pos = 37500
        s0.tp2_deferred_commit = (37496, [0, 1, 2, 3])
        # Simulate mid-transition mismatch on shared engine/model (e.g. during activate(s1) or verify_batch2)
        eng.model.pos = 12288
        eng.tp2._deferred_commit = None

        st = sched.pool.status()
        self.assertEqual(s0.pos, 37500, "status() must never overwrite active_slot.pos from mb.pos!")
        self.assertEqual(s0.tp2_deferred_commit, (37496, [0, 1, 2, 3]), "status() must never wipe tp2_deferred_commit!")
        self.assertEqual(st["slots"][0]["pos"], 37500)

    def test_single_t16_to_batch_flushes_commit_before_draft_batch(self):
        """Regression test: a C=1 slot with a T=16 (EXTEND16) deferred commit MUST flush via
        sync_slot_to_bridge before draft_batch(), never passing a T=16 commit into T=8 draft_batch."""
        from tp2.tp2_batch_backend import Tp2BatchBackend
        eng = FakeEngine()
        class _Cli:
            T = 16
            has_multi_slot = True
            has_batch2 = True
            has_batch4 = True
            has_draft_batch = True
            has_emb_ids = True
            has_topk_rdma = True
            def __init__(self):
                self.draft_batch_calls = []
            def draft_batch(self, slot_ids, p0s, anc_ids, cm_p0s, cm_paths, top_k=16):
                self.draft_batch_calls.append((list(slot_ids), list(cm_p0s), [None if x is None else list(x) for x in cm_paths]))
                B = len(slot_ids)
                return (
                    np.zeros((B, 7, top_k), dtype=np.int32),
                    np.zeros((B, 7, top_k), dtype=np.float32),
                    np.zeros((B, 8), dtype=np.float32),
                    np.zeros((B, 7, 256), dtype=np.float16),
                    {"cm_ms": 0.0},
                )
        cli = _Cli()
        eng.model.cli = cli
        eng.model.is_tp2_only = True
        eng.model.has_multi_slot = True
        eng.model.tp2_set_slot = lambda sid, need_ctx=0, keep_rows=0: max(8192, need_ctx)
        flushed = []
        class _Fast:
            def build_tree_from_gpu_draft(self, anc, *a, **k):
                return np.arange(-1, 7), np.full(8, anc), np.arange(8), False
        class _Tp2:
            _deferred_commit = None
            _gpu_draft_pos = 100
            _d_ring_gen = 0
            _gpu_ring_gen = 0
            req = {"commit_ms": 0.0}
            fast = _Fast()
            topc = 4
            tau = 0.0
            use_tree = False
            def _can_gpu_draft(self): return True
            def _flush_deferred_commit(self, ingest_taps=True):
                flushed.append((self._deferred_commit, ingest_taps))
                self._deferred_commit = None
        eng.tp2 = _Tp2()
        import types
        eng.drafter = types.SimpleNamespace(pending=[])
        backend = Tp2BatchBackend(eng, log=lambda m: None)
        sched = BatchScheduler(eng, S, max_batch=4, kv_pool_tokens=32768, prefill_chunk=256, batch_backend=backend, log=lambda m: None)
        s0, s1 = sched.pool.slots[0], sched.pool.slots[1]
        s0.initialized = s1.initialized = True
        eng.model.pos = 100
        s0.pos = s1.pos = 100
        s0.tp2_gpu_draft_pos = s1.tp2_gpu_draft_pos = 100
        s0.tp2_gpu_ring_gen = s1.tp2_gpu_ring_gen = 0
        s0.request = _make_req("r0", [1] * 10, max_tokens=4); s0.request.anchor = 5
        s1.request = _make_req("r1", [2] * 10, max_tokens=4); s1.request.anchor = 6
        # Slot 0 just came from C=1 EXTEND16 with a 3-row T=16 deferred commit (even <=8 rows has stride=16!)
        s0.tp2_last_was_single = True
        s0.tp2_deferred_commit = (97, [0, 1, 2])
        # Slot 1 has a normal batch T=8 deferred commit
        s1.tp2_last_was_single = False
        s1.tp2_deferred_commit = (98, [0, 1])

        backend._draft_group_t8([s0, s1], sched.pool)
        self.assertEqual(len(flushed), 1, "C=1 slot must flush via sync_slot_to_bridge before draft_batch!")
        self.assertEqual(flushed[0][0], (97, [0, 1, 2]))
        self.assertFalse(s0.tp2_last_was_single)
        self.assertEqual(cli.draft_batch_calls[0][2], [None, [0, 1]], "draft_batch must NOT receive slot 0's T=16 commit!")

    def test_kv_shrink_on_cold_reset_and_partial_prefix(self):
        """Verify oversized slots shrink on cold reset (keep=0) and post-compaction partial prefix reuse
        (keep=match with fed cleared so GDN restores from snapshot), with 2k hysteresis against thrashing."""
        eng = FakeEngine()
        eng.model.is_tp2_only = True
        eng.model.has_multi_slot = True
        eng.model.ladder = [8192, 16384, 32768, 49152, 65536, 81920]
        eng.model.ctx = 65536
        eng.model.cap = lambda c: int(c) - 64
        eng.ctx = 81920
        calls = []

        def fake_set_slot(sid, need_ctx=0, keep_rows=0, allow_shrink=False):
            calls.append((sid, need_ctx, keep_rows, allow_shrink))
            return need_ctx if need_ctx > 0 else 65536

        eng.model.tp2_set_slot = fake_set_slot
        eng.model.tp2_free_slot = lambda sid: None
        sched = BatchScheduler(eng, S, max_batch=2, kv_pool_tokens=131072, slot_max_ctx=81920, prefill_chunk=256, log=lambda m: None)
        s0 = sched.pool.slots[0]
        s1 = sched.pool.slots[1]
        s1.state = "decoding"  # Busy sibling so acquire must reuse s0
        s0.ctx = 65536
        s0.allocated_ctx = 65536
        s0.pos = 65124
        s0.fed = list(range(65124))
        s0.snaps = {"sys_static": {"ids": list(range(5890))}, "gen": {"ids": list(range(65124))}}
        eng.model.pos = 65124
        eng.fed = list(s0.fed)
        eng.snaps = dict(s0.snaps)

        # Case 1: Cold prompt (34k) on oversized 65k slot -> shrinks to 49152 with keep_rows=0
        cold_ids = [999] * 34000
        got = sched.pool.acquire(cold_ids, 34000 + 192)
        self.assertIs(got, s0)
        self.assertEqual(s0.allocated_ctx, 49152)
        self.assertEqual(s0.pos, 0)
        self.assertEqual(s0.fed, [])
        self.assertIn((0, 49152, 0, True), calls)

        # Reset slot 0 back to 65k with sys_static at 5890 for Case 2 (post-compaction partial prefix)
        sched.pool.release(s0, keep_cache=True)
        calls.clear()
        s0.ctx = 65536
        s0.allocated_ctx = 65536
        s0.pos = 65124
        s0.fed = list(range(65124))
        s0.snaps = {"sys_static": {"ids": list(range(5890))}, "gen": {"ids": list(range(65124))}}
        eng.model.pos = 65124
        eng.fed = list(s0.fed)
        eng.snaps = dict(s0.snaps)

        # Compacted 34k prompt sharing sys_static (5890 tok) -> shrinks 65536 -> 49152 keeping 5890 KV rows,
        # clearing fed so _init_slot_prefill MUST restore GDN from sys_static, and dropping stale gen snap!
        compacted_ids = list(range(5890)) + [777] * (34000 - 5890)
        got = sched.pool.acquire(compacted_ids, 34000 + 192)
        self.assertIs(got, s0)
        self.assertEqual(s0.allocated_ctx, 49152)
        self.assertEqual(s0.pos, 5890)
        self.assertEqual(s0.fed, [], "Partial shrink MUST clear fed so GDN restores from snapshot!")
        self.assertIn("sys_static", s0.snaps)
        self.assertNotIn("gen", s0.snaps, "Snapshots past keep_rows must be dropped!")
        self.assertIn((0, 49152, 5890, True), calls)

        # Case 3: Warm prompt within 2k of 49152 cap (48000 tok) on 65536 slot -> hysteresis keeps 65536!
        sched.pool.release(s0, keep_cache=True)
        calls.clear()
        s0.ctx = 65536
        s0.allocated_ctx = 65536
        s0.pos = 48000
        s0.fed = list(range(48000))
        eng.model.pos = 48000
        eng.fed = list(s0.fed)
        near_cap_ids = list(range(48000)) + [42] * 50
        got = sched.pool.acquire(near_cap_ids, 48050 + 192)
        self.assertIs(got, s0)
        self.assertEqual(s0.allocated_ctx, 65536, "Must not thrash-shrink when within 2k of rung cap!")
        self.assertFalse(any(c[3] for c in calls))

    def test_reclaim_shrinks_oversized_idle_before_evicting(self):
        """Under KV pool pressure, _reclaim_for must shrink oversized warm idle slots (0% cache loss)
        before evicting any warm idle slot."""
        eng = FakeEngine()
        eng.model.is_tp2_only = True
        eng.model.has_multi_slot = True
        eng.model.ladder = [8192, 16384, 32768, 49152, 65536, 81920]
        eng.model.ctx = 65536
        eng.model.cap = lambda c: int(c) - 64
        eng.ctx = 81920
        freed_slots = []
        eng.model.tp2_set_slot = lambda sid, need_ctx=0, keep_rows=0, allow_shrink=False: need_ctx if need_ctx > 0 else 65536
        eng.model.tp2_free_slot = lambda sid: freed_slots.append(sid)

        # Pool cap = 196608: s0=65536 (idle, pos=34000 -> oversized!), s1=65536 (idle, pos=53000), s2=65536 (decoding)
        sched = BatchScheduler(eng, S, max_batch=3, kv_pool_tokens=196608, slot_max_ctx=81920, prefill_chunk=256, log=lambda m: None)
        s0, s1, s2 = sched.pool.slots
        for s, st, pos, last_u in ((s0, "idle", 34000, 100.0), (s1, "idle", 53000, 50.0), (s2, "decoding", 65460, 200.0)):
            s.initialized = True
            s.state = st
            s.ctx = 65536
            s.allocated_ctx = 65536
            s.pos = pos
            s.fed = list(range(pos))
            s.last_used = last_u
        sched.pool.active_slot = s2
        eng.model.pos = 65460
        eng.fed = list(s2.fed)

        # Slot 2 needs to grow 65536 -> 81920 (+16384). Even though s1 is older LRU, s0 is oversized
        # (34k fits in 49152), so shrinking s0 frees 16384 with ZERO evictions and 100% cache preserved!
        ok = sched.pool.ensure_capacity(s2, 65600)
        self.assertTrue(ok)
        self.assertEqual(s2.allocated_ctx, 81920)
        self.assertEqual(s0.allocated_ctx, 49152)
        self.assertEqual(s0.pos, 34000)
        self.assertEqual(len(s0.fed), 34000, "Shrinking idle slot to fit pos must preserve 100% of fed!")
        self.assertEqual(s1.allocated_ctx, 65536, "Warm slot 1 must NOT be evicted when shrinking s0 suffices!")
        self.assertEqual(freed_slots, [])

    def test_static_sys_cut_detects_pi_xml_cwd_tag(self):
        """Verify _find_static_sys_cut detects Pi v0.87+ <cwd> XML section tags so sessions in
        different directories share the static system prefix."""
        eng = FakeEngine()
        prefix_txt = "You are an expert coding assistant. " * 20 + "<skills>\n" + ("skill line\n" * 40) + "</skills>\n"
        cwd_txt = "<cwd>\n/Users/anemll/projects/c1\n</cwd>\n"
        full_txt = prefix_txt + cwd_txt
        # Byte-level fake tokenizer: 1 token per char
        class _CharTok:
            def decode(self, ids, skip_special_tokens=False):
                return "".join(chr(t) for t in ids)
        eng.tok = _CharTok()
        sched = BatchScheduler(eng, S, max_batch=2, kv_pool_tokens=32768, prefill_chunk=256, log=lambda m: None)
        ids = [ord(c) for c in full_txt]
        cut = sched._find_static_sys_cut(ids, len(ids))
        self.assertGreater(cut, 256)
        self.assertEqual(eng.tok.decode(ids[:cut]), prefix_txt[:-1], "Must cut right before \\n<cwd>!")

    def test_layer_sliced_pf2048_interleaves_decode_and_handles_cancel(self):
        """Verify TP2_OP_PREFILL2048 layer slicing interleaves decode steps between 16L micro-slices,
        completes the chunk on layer 64 with exact fed/pos/logits, and drops partial-layer cache on cancel."""
        eng = FakeEngine()
        eng.model.is_tp2_only = True
        eng.model.has_multi_slot = True
        eng.model.ladder = [8192, 16384]
        eng.model.ctx = 8192
        eng.model.Lmax = 8192
        eng.model.cap = lambda c: int(c) - 64
        eng.ctx = 8192
        import types
        eng.model.cli = types.SimpleNamespace(has_pf2048=True)
        eng.model.tp2_set_slot = lambda sid, need_ctx=0, keep_rows=0, allow_shrink=False: max(8192, need_ctx)
        freed = []
        eng.model.tp2_free_slot = lambda sid: freed.append(sid)

        slices_seen = []

        def fake_feed_slice(ids_chunk, layer_start, layer_end, on_features=None, logits=False):
            slices_seen.append((len(ids_chunk), layer_start, layer_end, logits))
            if layer_end >= 64:
                eng.model.pos += len(ids_chunk)
                eng.model.hi = max(eng.model.hi, eng.model.pos)
                lg = np.zeros(getattr(eng.model, "vocab", 64), dtype=np.float32)
                lg[10] = 10.0
                return (lg if logits else None), 275.0
            return None, 275.0

        eng.model.feed_pf2048_slice = fake_feed_slice
        sched = BatchScheduler(
            eng, S, max_batch=2, kv_pool_tokens=16384, prefill_chunk=1024,
            decode_steps_per_prefill=1, prefill_duty=1.0, log=lambda m: None,
        )
        # Put slot 0 into active decoding first, then submit a 1024-tok prompt on slot 1
        r_dec = _make_req("dec0", [1, 2, 3, 4], max_tokens=20)
        sched.submit(r_dec)
        sched.step_once()  # prefill + first token on slot 0 -> slot 0 is now decoding!
        self.assertEqual(sched.pool.slots[0].state, "decoding")

        r_pf = _make_req("pf1", [7] * 1024, max_tokens=10)
        sched.submit(r_pf)
        # 4 steps -> 4 x 16L slices (0..16, 16..32, 32..48, 48..64) interleaved with slot 0 decode!
        for _ in range(4):
            sched.step_once()
        self.assertEqual(
            slices_seen,
            [(1024, 0, 16, True), (1024, 16, 32, True), (1024, 32, 48, True), (1024, 48, 64, True)],
        )
        self.assertEqual(sched.pool.slots[1].state, "decoding")
        self.assertGreaterEqual(len(sched.pool.slots[1].fed), 1024)
        self.assertGreaterEqual(len(r_dec.out), 5, "Decoder must keep advancing between every 16L prefill slice!")

        # Test cancel mid-slice: slot 1 starts a new 1024-tok sliced prefill, cancels after layer 16 -> drops cache!
        r_pf.cancel_event.set()
        sched.step_once()  # clean finish of r_pf
        freed.clear()
        slices_seen.clear()
        r_pf2 = _make_req("pf2", [9] * 1024, max_tokens=2)
        sched.submit(r_pf2)
        sched.step_once()  # runs slice 0..16 only
        self.assertIsNotNone(r_pf2.prefill_slice)
        r_pf2.cancel_event.set()
        sched.step_once()  # reaps cancelled mid-slice request with keep_cache=False
        self.assertIsNone(r_pf2.prefill_slice)
        self.assertIn(1, freed, "Mid-slice cancel must drop partial-layer GDN/KV cache!")

    def test_nullable_json_schema_tool_args_typed_correctly(self):
        """Regression test: nullable schemas like type=['integer','null'] or anyOf (Grok CLI / Pydantic)
        must serialize numeric/boolean/array XML tool args as JSON literals, not strings."""
        tools = [{
            "type": "function",
            "function": {
                "name": "get_command_or_subagent_output",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "task_ids": {"type": "array"},
                        "timeout_ms": {"type": ["integer", "null"]},
                        "retries": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                        "label": {"type": ["string", "null"]},
                    },
                },
            },
        }]
        args = S.typed_args(
            "get_command_or_subagent_output",
            {"task_ids": '["t1"]', "timeout_ms": '"30000"', "retries": "2", "label": "42"},
            tools,
        )
        self.assertEqual(args, {"task_ids": ["t1"], "timeout_ms": 30000, "retries": 2, "label": "42"})
        region = (
            "<tool_call><function=get_command_or_subagent_output>"
            '<parameter=task_ids>["t1"]</parameter>'
            '<parameter=timeout_ms>"30000"</parameter>'
            "<parameter=retries>2</parameter>"
            "<parameter=label>42</parameter>"
            "</function></tool_call>"
        )
        calls = S.stream_calls(region, tools, final=True)
        self.assertEqual(len(calls), 1)
        self.assertEqual(json.loads(calls[0][1]), {"task_ids": ["t1"], "timeout_ms": 30000, "retries": 2, "label": "42"})


if __name__ == "__main__":
    unittest.main()
