"""Option B: Unified Two-Mac TP2 Prefill (T=64) + TP2 Decode Bridge for v8_server.py (TP2_ONLY=1).

Replaces CoreAIQwen (build_sa, 11.6 GiB) + V8Prefill (libgpu_v8, 2.5 GiB + 3.0 GiB duplicate KV)
inside v8_server.py on m6 with a thin adapter over the persistent two-Mac tp2_worker daemon.
Both prefill (OP_PREFILL64, 64-token blocks) and decode (OP_VERIFY / OP_COMMIT, T=8/T=16)
operate directly on the workers' single shared weight + KV + GDN state with 0 ms handover.

If the DFlash2 drafter is a body-only (nohead) package, loads ONLY the target's head.aimodel
(~0.64 GiB) so CoreAIDrafter works completely unmodified; skips all 8 target chunk packages.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from tp2_verify import (
    TP2_HID,
    TP2_KV_MAX_CHUNK,
    TP2_NLAYERS,
    TP2_PF_T,
    Tp2Client,
)

ATTN_LAYERS = [i for i in range(TP2_NLAYERS) if i % 4 == 3]
GDN_LAYERS = [i for i in range(TP2_NLAYERS) if i % 4 != 3]


class Tp2Bridge:
    """CoreAIQwen-compatible model interface backed 100% by two-Mac tp2_worker (prefill + decode)."""

    is_tp2_only = True

    def __init__(
        self,
        hf_dir: Path | str,
        model_dir: Path | str | None = None,
        ctx: int = 98304,
        sock_path: str | None = None,
        ctrl_shm: str | None = None,
        load_head: bool = False,
        log=print,
        cli: Tp2Client | None = None,
    ):
        self.log = log
        self.hf_dir = Path(os.path.expanduser(str(hf_dir)))
        self.model_dir = Path(os.path.expanduser(str(model_dir))) if model_dir else None
        self.sock_path = sock_path or os.environ.get("TP2_SOCK", "/tmp/tp2_worker_r0.sock")
        self.ctrl_shm = ctrl_shm or os.environ.get("TP2_CTRL_SHM", "/tp2_ctrl_r0")

        if cli is not None:
            self.cli = cli
            info = cli.ping()
        else:
            self.cli = Tp2Client(sock_path=self.sock_path, ctrl_shm_name=self.ctrl_shm)
            info = self.cli.connect()

        if not info.get("has_pf64", False):
            raise RuntimeError(
                "TP2_ONLY=1 requires tp2_worker loaded with T=64 prefill entries (ffn_L*_T64), "
                "but connected worker reported has_pf64=False"
            )

        self.T = int(info["T"])
        self.Lmax = int(info["Lmax"])
        self.ctx = min(int(ctx), self.Lmax)
        self.ladder = [self.ctx]
        self.pos = 0
        self.hi = 0
        self.pending = 0
        self.kv_seg = 0
        self.compile_guide = None
        self._last_taps: np.ndarray | None = None
        self._short_max = int(os.environ.get("TP2_PF_SHORT_MAX", str(self.T)))

        # Read-only mmap of embed_tokens_fp16.npy (clean file-backed pages, 0 anonymous RAM)
        emb_path = self.hf_dir / "embed_tokens_fp16.npy"
        if emb_path.is_file():
            self.emb = np.load(str(emb_path), mmap_mode="r")
        else:
            raise FileNotFoundError(f"Tp2Bridge requires {emb_path}")

        # Optional: load ONLY head.aimodel (~0.64 GiB) when DFlash2 drafter is body-only (nohead)
        self.head_model = None
        self.head = None
        if load_head:
            if self.model_dir is None:
                raise ValueError("Tp2Bridge(load_head=True) requires model_dir with manifest.json + head.aimodel")
            man = json.loads((self.model_dir / "manifest.json").read_text())
            head_file = self.model_dir / man["head"]["file"]
            import coreai_bridge as B
            t0 = time.perf_counter()
            self.head_model = B.Model(head_file, compute="ane")
            hfn = "h8"
            self.head = self.head_model.function(hfn)
            self.log(f"tp2_only: loaded shared head {head_file.name} ({hfn}) for nohead drafter in {time.perf_counter() - t0:.2f}s")

        self.log(
            f"tp2_only: bridge ready (T={self.T}, pf64=1, pf128={int(getattr(self.cli, 'has_pf128', False))}, "
            f"pf256={int(getattr(self.cli, 'has_pf256', False))}, topk_rdma={int(getattr(self.cli, 'has_topk_rdma', False))}, "
            f"Lmax={self.Lmax}, ctx={self.ctx}, short_max={self._short_max}, head={'shared' if self.head is not None else 'none'})"
        )

    # ---- Capacity & reset ----
    def cap(self, ctx: int) -> int:
        # Leave 64 rows of safety margin for the final T=64 prefill block
        return min(int(ctx), self.Lmax - TP2_PF_T)

    def fit(self, need: int) -> bool:
        return int(need) <= self.cap(self.ctx)

    def tp(self) -> int:
        return TP2_PF_T

    def has_prefill(self) -> bool:
        return True

    def reset(self, scrub_kv: bool = False) -> None:
        self.cli.reset(scrub_kv=scrub_kv)
        self.pos = 0
        self.hi = 0
        self.pending = 0
        self._last_taps = None

    # ---- Snapshots (GDN states + optional KV rows for sysk) ----
    def snapshot(self) -> dict:
        t0 = time.perf_counter()
        gdn = {}
        for L in GDN_LAYERS:
            gdn[L] = self.cli.pull_gdn_layer(L)
        dt = 1e3 * (time.perf_counter() - t0)
        self.log(f"tp2_only: snapshot at pos={self.pos} (48 GDN layers pulled in {dt:.0f} ms)")
        return {"pos": self.pos, "tp2_gdn": gdn}

    def restore(self, snap: dict) -> None:
        t0 = time.perf_counter()
        gdn = snap["tp2_gdn"]
        for L in GDN_LAYERS:
            cs0, s0, cs1, s1 = gdn[L]
            self.cli.push_gdn_layer(L, cs0, s0, cs1, s1)
        self.pos = int(snap["pos"])
        self.pending = 0
        dt = 1e3 * (time.perf_counter() - t0)
        self.log(f"tp2_only: restored snapshot pos={self.pos} (48 GDN layers pushed in {dt:.0f} ms)")

    def pull_kv_rows(self, n: int) -> dict:
        """Pull KV rows [0, n) across all 16 attention layers from TP2 workers (flat {key: ndarray} for v8_server 'sysk')."""
        n = int(n)
        if n <= 0:
            return {}
        out = {}
        for L in ATTN_LAYERS:
            p = 0
            while p < n:
                cn = min(TP2_KV_MAX_CHUNK, n - p)
                (k0, ks0, v0, vs0), (k1, ks1, v1, vs1) = self.cli.pull_kv_chunk(L, p, cn)
                out[(L, p, "k0")] = k0.copy()
                out[(L, p, "ks0")] = ks0.copy()
                out[(L, p, "v0")] = v0.copy()
                out[(L, p, "vs0")] = vs0.copy()
                out[(L, p, "k1")] = k1.copy()
                out[(L, p, "ks1")] = ks1.copy()
                out[(L, p, "v1")] = v1.copy()
                out[(L, p, "vs1")] = vs1.copy()
                p += cn
        return out

    def push_kv_rows(self, n: int, kv_dict: dict) -> None:
        """Push saved KV rows [0, n) back to TP2 workers (for v8_server 'sysk' restore)."""
        if not kv_dict:
            return
        keys = sorted({(k[0], k[1]) for k in kv_dict})
        for L, p in keys:
            self.cli.push_kv_chunk(
                L, p,
                kv_dict[(L, p, "k0")], kv_dict[(L, p, "ks0")], kv_dict[(L, p, "v0")], kv_dict[(L, p, "vs0")],
                kv_dict[(L, p, "k1")], kv_dict[(L, p, "ks1")], kv_dict[(L, p, "v1")], kv_dict[(L, p, "vs1")],
            )

    # ---- Embeddings helper ----
    def _gather_ht(self, ids_arr: np.ndarray, width: int) -> np.ndarray:
        n = len(ids_arr)
        ht = np.zeros((TP2_HID, width), dtype=np.float16)
        ht[:, :n] = self.emb[ids_arr].T
        return ht

    # ---- Prefill (T=64 blocks + fast T=8/16 chain path for tiny <= T spans) ----
    def _feed_chain_chunk(self, chunk: list[int], on_features=None, want_logits: bool = False):
        T = self.T
        n = len(chunk)
        assert 1 <= n <= T
        p0 = self.pos
        pad = chunk + [chunk[-1]] * (T - n)
        emb_ht = np.ascontiguousarray(self.emb[np.asarray(pad, dtype=np.int64)].T, dtype=np.float16)
        parent = list(range(-1, T - 1))
        depth = list(range(T))
        res = self.cli.verify(p0, parent, depth, emb_ht, want_logits=want_logits)
        self.cli.commit(p0, list(range(n)))
        self.pos = p0 + n
        self.hi = max(self.hi, self.pos)
        if on_features is not None and getattr(on_features, "wants", lambda a, m: True)(p0, n):
            on_features(res["taps"][:n].copy(), np.arange(p0, p0 + n, dtype=np.int64))
        if want_logits:
            return np.asarray(res["logits"][n - 1], dtype=np.float32).copy()
        return None

    def prefill_block(self, ids_block, logits: bool = True, want_taps: bool = True):
        """Feed 1..64 tokens in one T=64 TP2 prefill call; caches taps for features_prefill()."""
        ids_list = [int(t) for t in ids_block]
        nv = len(ids_list)
        assert 1 <= nv <= TP2_PF_T
        p0 = self.pos
        if not self.fit(p0 + nv):
            raise ValueError(f"{p0 + nv} positions exceed TP2 context {self.cap(self.ctx)}")
        emb_ht = self._gather_ht(np.asarray(ids_list, dtype=np.int64), TP2_PF_T)
        res = self.cli.prefill64(p0, emb_ht, nv=nv, want_logits=logits, want_taps=want_taps)
        self.pos = p0 + nv
        self.hi = max(self.hi, self.pos)
        self._last_taps = res["taps"].copy() if want_taps and res["taps"] is not None else None
        if logits:
            return np.asarray(res["logits"], dtype=np.float32).copy()
        return None

    def features_prefill(self, n: int) -> np.ndarray:
        assert self._last_taps is not None and len(self._last_taps) >= n
        return self._last_taps[:n]

    def feed(self, ids, on_features=None, logits: bool = True):
        """Feed arbitrary token sequence through TP2 (T=64 prefill blocks + T=8/16 fast path for tiny tails)."""
        ids_list = [int(t) for t in ids]
        total = len(ids_list)
        if total == 0:
            return None
        if not self.fit(self.pos + total):
            raise ValueError(f"{self.pos + total} positions exceed TP2 context {self.cap(self.ctx)}")

        out_logits = None
        off = 0
        t_start = time.perf_counter()
        n_pf256 = 0
        n_pf128 = 0
        n_pf64 = 0
        n_chain = 0
        use_pf256 = bool(getattr(self.cli, "has_pf256", False)) and os.environ.get("TP2_PF256", "1") == "1"
        use_pf128 = bool(getattr(self.cli, "has_pf128", False)) and os.environ.get("TP2_PF128", "1") == "1"

        while off < total:
            rem = total - off
            is_last = False
            # Fast chain path for tiny spans or tiny final tails (<= self._short_max, default T=8)
            if rem <= self._short_max and rem <= self.T:
                is_last = True
                out_logits = self._feed_chain_chunk(
                    ids_list[off : off + rem],
                    on_features=on_features,
                    want_logits=logits and is_last,
                )
                off += rem
                n_chain += 1
                continue

            p0 = self.pos
            # 4-stream pipelined T=256 (4 x T=64) prefill when no drafter taps are needed (~98.5% of 32K prompt!)
            if use_pf256 and rem > 3 * TP2_PF_T and (p0 + 4 * TP2_PF_T <= self.Lmax):
                nv_tot = min(4 * TP2_PF_T, rem)
                wants = on_features is not None and getattr(on_features, "wants", lambda a, m: True)(p0, nv_tot)
                if not wants:
                    is_last = (off + nv_tot == total)
                    hts = [
                        self._gather_ht(
                            np.asarray(ids_list[off + s * TP2_PF_T : min(off + (s + 1) * TP2_PF_T, off + nv_tot)], dtype=np.int64),
                            TP2_PF_T,
                        )
                        for s in range(4)
                    ]
                    res = self.cli.prefill256(p0, hts, nv_tot=nv_tot, want_logits=bool(logits and is_last))
                    self.pos = p0 + nv_tot
                    self.hi = max(self.hi, self.pos)
                    if logits and is_last:
                        out_logits = np.asarray(res["logits"], dtype=np.float32).copy()
                    off += nv_tot
                    n_pf256 += 1
                    continue

            # 2-stream pipelined T=128 (2 x T=64) prefill (used when taps needed or 65..192 remaining)
            if use_pf128 and rem > TP2_PF_T and (p0 + 2 * TP2_PF_T <= self.Lmax):
                nv_tot = min(2 * TP2_PF_T, rem)
                is_last = (off + nv_tot == total)
                wants = on_features is not None and getattr(on_features, "wants", lambda a, m: True)(p0, nv_tot)
                emb_a = self._gather_ht(np.asarray(ids_list[off : off + TP2_PF_T], dtype=np.int64), TP2_PF_T)
                emb_b = self._gather_ht(np.asarray(ids_list[off + TP2_PF_T : off + nv_tot], dtype=np.int64), TP2_PF_T)
                res = self.cli.prefill128(
                    p0, emb_a, emb_b, nv_tot=nv_tot,
                    want_logits=bool(logits and is_last),
                    want_taps=bool(wants),
                )
                self.pos = p0 + nv_tot
                self.hi = max(self.hi, self.pos)
                if wants and res["taps"] is not None:
                    on_features(res["taps"].copy(), np.arange(p0, p0 + nv_tot, dtype=np.int64))
                if logits and is_last:
                    out_logits = np.asarray(res["logits"], dtype=np.float32).copy()
                off += nv_tot
                n_pf128 += 1
                continue

            nv = min(TP2_PF_T, rem)
            is_last = (off + nv == total)
            wants = on_features is not None and getattr(on_features, "wants", lambda a, m: True)(p0, nv)
            emb_ht = self._gather_ht(np.asarray(ids_list[off : off + nv], dtype=np.int64), TP2_PF_T)
            res = self.cli.prefill64(
                p0, emb_ht, nv=nv,
                want_logits=bool(logits and is_last),
                want_taps=bool(wants),
            )
            self.pos = p0 + nv
            self.hi = max(self.hi, self.pos)
            if wants and res["taps"] is not None:
                on_features(res["taps"].copy(), np.arange(p0, p0 + nv, dtype=np.int64))
            if logits and is_last:
                out_logits = np.asarray(res["logits"], dtype=np.float32).copy()
            off += nv
            n_pf64 += 1

        dt = time.perf_counter() - t_start
        if total >= 64 or n_pf64 > 0 or n_pf128 > 0 or n_pf256 > 0:
            self.log(
                f"tp2_pf: {total} tok ({n_pf256}xT256, {n_pf128}xT128, {n_pf64}xT64, {n_chain}xT{self.T}) in {1e3 * dt:.0f} ms "
                f"({total / max(dt, 1e-9):.0f} tok/s)"
            )
        return out_logits

    # ---- Plain / chain decode interface (tree verify overrides draft_cycle via tp2_verify.install) ----
    def call(self, ids_block) -> np.ndarray:
        ids_list = [int(t) for t in ids_block]
        T = self.T
        n = len(ids_list)
        assert 1 <= n <= T
        pad = ids_list + [ids_list[-1]] * (T - n)
        emb_ht = np.ascontiguousarray(self.emb[np.asarray(pad, dtype=np.int64)].T, dtype=np.float16)
        parent = list(range(-1, T - 1))
        depth = list(range(T))
        res = self.cli.verify(self.pos, parent, depth, emb_ht, want_logits=True)
        self._last_taps = res["taps"].copy()
        return np.asarray(res["logits"][:n], dtype=np.float32).copy()

    def features(self, k: int) -> np.ndarray:
        assert self._last_taps is not None
        return self._last_taps[:k]

    def accept(self, k: int) -> None:
        k = int(k)
        self.cli.commit(self.pos, list(range(k)))
        self.pos += k
        self.hi = max(self.hi, self.pos)

    def step(self, tok_id: int) -> np.ndarray:
        lg = self.call([int(tok_id)])
        self.accept(1)
        return lg[0]
