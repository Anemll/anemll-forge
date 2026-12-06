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


if __name__ == "__main__":
    unittest.main()
