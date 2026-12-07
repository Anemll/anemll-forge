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
        self.max_Lmax = int(info["Lmax"])
        self.max_ctx = min(int(ctx), self.max_Lmax)
        self.has_multi_slot = bool(info.get("has_multi_slot", False))
        self.has_batch2 = bool(info.get("has_batch2", False))
        if self.has_multi_slot:
            rungs = [c for c in (8192, 16384, 24576, 32768, 49152, 65536, 81920, 98304, 131072, 196608) if c <= self.max_ctx]
            if not rungs or rungs[-1] != self.max_ctx:
                rungs.append(self.max_ctx)
            self.ladder = sorted(set(rungs))
            self.Lmax = self.ladder[0]
            self.ctx = self.ladder[0]
        else:
            self.Lmax = self.max_Lmax
            self.ctx = self.max_ctx
            self.ladder = [self.ctx]
        self.active_slot_id = 0
        self._slot_lmax = {0: self.Lmax}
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
            f"tp2_only: bridge ready (T={self.T}, dyn_t8={int(getattr(self.cli, 'has_dyn_t8', False))}, "
            f"multi_slot={int(self.has_multi_slot)}, batch2={int(self.has_batch2)}, "
            f"pf64=1, pf128={int(getattr(self.cli, 'has_pf128', False))}, "
            f"pf256={int(getattr(self.cli, 'has_pf256', False))}, pf768={int(getattr(self.cli, 'has_pf768', False))}, "
            f"pf1024={int(getattr(self.cli, 'has_pf1024', False))}, pf2048={int(getattr(self.cli, 'has_pf2048', False))}, "
            f"pf4096={int(getattr(self.cli, 'has_pf4096', False))}, emb_ids={int(getattr(self.cli, 'has_emb_ids', False))}, "
            f"topk_rdma={int(getattr(self.cli, 'has_topk_rdma', False))}, "
            f"Lmax={self.max_Lmax}, ladder={self.ladder}, short_max={self._short_max}, head={'shared' if self.head is not None else 'none'})"
        )

    # ---- Capacity, multi-slot control & reset ----
    def cap(self, ctx: int) -> int:
        # Leave 64 rows of safety margin for the final T=64 prefill block
        return min(int(ctx) - TP2_PF_T, self.max_Lmax - TP2_PF_T)

    def fit(self, need: int) -> bool:
        return int(need) <= self.cap(self.ctx)

    def tp2_set_slot(self, slot_id: int, need_ctx: int = 0, keep_rows: int = 0, allow_shrink: bool = False) -> int:
        lmax = self.cli.set_slot(slot_id, need_ctx=need_ctx, keep_rows=keep_rows, allow_shrink=allow_shrink)
        self.active_slot_id = int(slot_id)
        self._slot_lmax[int(slot_id)] = lmax
        self.Lmax = lmax
        if lmax > 0:
            self.ctx = lmax
        return lmax

    def tp2_free_slot(self, slot_id: int) -> None:
        self.cli.free_slot(slot_id)
        self._slot_lmax[int(slot_id)] = 0
        if self.active_slot_id == int(slot_id):
            self.Lmax = 0

    def tp2_save_sys(self, slot_id: int, pos: int) -> float:
        return self.cli.save_sys(slot_id, pos)

    def tp2_clone_slot(self, src_id: int, dst_id: int, n_tokens: int, need_ctx: int = 0, use_sys: bool = True) -> tuple[int, float]:
        dst_lmax, ms = self.cli.clone_slot(src_id, dst_id, n_tokens, need_ctx=need_ctx, use_sys=use_sys)
        self._slot_lmax[int(dst_id)] = dst_lmax
        if self.active_slot_id == int(dst_id):
            self.Lmax = dst_lmax
            self.ctx = dst_lmax
        return dst_lmax, ms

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
        n = len(chunk)
        T = 8 if (getattr(self.cli, "has_dyn_t8", False) and n <= 8) else self.T
        assert 1 <= n <= T
        p0 = self.pos
        pad = chunk + [chunk[-1]] * (T - n)
        emb_ht = np.ascontiguousarray(self.emb[np.asarray(pad, dtype=np.int64)].T, dtype=np.float16)
        parent = list(range(-1, T - 1))
        depth = list(range(T))
        res = self.cli.verify(p0, parent, depth, emb_ht, want_logits=want_logits, T_override=T)
        self.cli.commit(p0, list(range(n)))
        self.pos = p0 + n
        self.hi = max(self.hi, self.pos)
        if on_features is not None and getattr(on_features, "wants", lambda a, m: True)(p0, n):
            on_features(res["taps"][:n], np.arange(p0, p0 + n, dtype=np.int64))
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
        n_pf2048 = 0
        n_pf1024 = 0
        n_pf768 = 0
        n_pf256 = 0
        n_pf128 = 0
        n_pf64 = 0
        n_chain = 0
        use_pf4096 = bool(getattr(self.cli, "has_pf4096", False)) and os.environ.get("TP2_PF4096", "1") == "1"
        use_pf2048 = bool(getattr(self.cli, "has_pf2048", False)) and os.environ.get("TP2_PF2048", "1") == "1"
        use_emb_ids = bool(getattr(self.cli, "has_emb_ids", False)) and os.environ.get("TP2_EMB_IDS", "1") == "1"
        use_pf1024 = bool(getattr(self.cli, "has_pf1024", False)) and os.environ.get("TP2_PF1024", "1") == "1"
        use_pf768 = bool(getattr(self.cli, "has_pf768", False)) and os.environ.get("TP2_PF768", "1") == "1"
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
            # NP8x T_GPU=512 + Ffn8_1io (NP8=2..8 -> 769..4096 tok): 4096 = 1x4096 (D=4!), 0-copy emb via IDs + 0-copy taps!
            if use_pf2048 and rem > 768:
                max_span = 4096 if use_pf4096 else 2048
                if max_span == 4096 and 4096 < rem <= 4608:
                    nv_tot = 3584
                elif max_span == 2048 and 2048 < rem <= 2560:
                    nv_tot = 1536
                else:
                    nv_tot = min(max_span, rem)
                np8 = (nv_tot + 511) // 512
                if np8 >= 2 and p0 + np8 * 512 <= self.Lmax:
                    is_last = (off + nv_tot == total)
                    wants = on_features is not None and getattr(on_features, "wants", lambda a, m: True)(p0, nv_tot)
                    if use_emb_ids:
                        res = self.cli.prefill2048(
                            p0, None, nv_tot=nv_tot,
                            want_logits=bool(logits and is_last),
                            want_taps=bool(wants),
                            token_ids=np.asarray(ids_list[off : off + nv_tot], dtype=np.int32),
                        )
                    else:
                        hts = [
                            self._gather_ht(
                                np.asarray(ids_list[off + p * 512 : min(off + (p + 1) * 512, off + nv_tot)], dtype=np.int64),
                                512,
                            )
                            for p in range(np8)
                        ]
                        res = self.cli.prefill2048(
                            p0, hts, nv_tot=nv_tot,
                            want_logits=bool(logits and is_last),
                            want_taps=bool(wants),
                        )
                    self.pos = p0 + nv_tot
                    self.hi = max(self.hi, self.pos)
                    if wants and res["taps"] is not None:
                        on_features(res["taps"], np.arange(p0, p0 + nv_tot, dtype=np.int64))
                    if logits and is_last:
                        out_logits = np.asarray(res["logits"], dtype=np.float32).copy()
                    off += nv_tot
                    n_pf2048 += 1
                    continue
            # NP4x T_GPU=256 + Ffn4 (NP4=2..4, 385..1024 tok) cross-layer pipelined prefill WITH full tap support!
            # 4096 = 4x1024 (EXACT! zero remainders!); 1025..1408 -> 768 + rem (avoids slow padded NP4=2 on <385 tok!).
            if use_pf1024 and rem > 384:
                nv_tot = 768 if (1024 < rem <= 1408) else min(4 * 256, rem)
                np4 = (nv_tot + 255) // 256
                if p0 + np4 * 256 <= self.Lmax:
                    is_last = (off + nv_tot == total)
                    wants = on_features is not None and getattr(on_features, "wants", lambda a, m: True)(p0, nv_tot)
                    hts = [
                        self._gather_ht(
                            np.asarray(ids_list[off + p * 256 : min(off + (p + 1) * 256, off + nv_tot)], dtype=np.int64),
                            256,
                        )
                        for p in range(np4)
                    ]
                    res = self.cli.prefill1024(
                        p0, hts, nv_tot=nv_tot,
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
                    n_pf1024 += 1
                    continue
            # NPx T_GPU=128 (NP=2..6, 129..768 tok) cross-layer pipelined prefill WITH full tap support!
            # Smart remainder split: 769..1024 -> 512 (NP=4, D=2) + rem (NP=3..4) so 4096 = 4x768 + 2x512 (zero T_GPU=64!).
            if use_pf768 and rem > 128:
                nv_tot = 512 if (768 < rem <= 1024) else min(6 * 128, rem)
                np_cnt = (nv_tot + 127) // 128
                if p0 + np_cnt * 128 <= self.Lmax:
                    is_last = (off + nv_tot == total)
                    wants = on_features is not None and getattr(on_features, "wants", lambda a, m: True)(p0, nv_tot)
                    hts = [
                        self._gather_ht(
                            np.asarray(ids_list[off + p * 128 : min(off + (p + 1) * 128, off + nv_tot)], dtype=np.int64),
                            128,
                        )
                        for p in range(np_cnt)
                    ]
                    res = self.cli.prefill768(
                        p0, hts, nv_tot=nv_tot,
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
                    n_pf768 += 1
                    continue
            # 4-stream pipelined T=256 (4 x T=64) prefill WITH full tap support!
            if use_pf256 and rem > 3 * TP2_PF_T and (p0 + 4 * TP2_PF_T <= self.Lmax):
                nv_tot = min(4 * TP2_PF_T, rem)
                wants = on_features is not None and getattr(on_features, "wants", lambda a, m: True)(p0, nv_tot)
                is_last = (off + nv_tot == total)
                hts = [
                    self._gather_ht(
                        np.asarray(ids_list[off + s * TP2_PF_T : min(off + (s + 1) * TP2_PF_T, off + nv_tot)], dtype=np.int64),
                        TP2_PF_T,
                    )
                    for s in range(4)
                ]
                res = self.cli.prefill256(
                    p0, hts, nv_tot=nv_tot,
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
        if total >= 64 or n_pf64 > 0 or n_pf128 > 0 or n_pf256 > 0 or n_pf768 > 0 or n_pf1024 > 0 or n_pf2048 > 0:
            self.log(
                f"tp2_pf: {total} tok ({n_pf2048}xT2048, {n_pf1024}xT1024, {n_pf768}xT768, {n_pf256}xT256, {n_pf128}xT128, {n_pf64}xT64, {n_chain}xT{self.T}) in {1e3 * dt:.0f} ms "
                f"({total / max(dt, 1e-9):.0f} tok/s)"
            )
        return out_logits

    def feed_pf2048_slice(
        self,
        ids_chunk,
        layer_start: int,
        layer_end: int,
        on_features=None,
        logits: bool = False,
    ) -> tuple[Any, float]:
        """Run one contiguous layer slice [layer_start, layer_end) of TP2_OP_PREFILL2048 (513..4096 tok).
        Advances `self.pos`/`self.hi` and delivers taps/logits only on the final slice (`layer_end == 0 or >= 64`)."""
        ids_list = [int(t) for t in ids_chunk]
        nv_tot = len(ids_list)
        np8 = (nv_tot + 511) // 512
        p0 = self.pos
        assert 512 < nv_tot <= 4096 and p0 + np8 * 512 <= self.Lmax, (nv_tot, p0, self.Lmax)
        wants = on_features is not None and getattr(on_features, "wants", lambda a, m: True)(p0, nv_tot)
        use_emb_ids = bool(getattr(self.cli, "has_emb_ids", False)) and os.environ.get("TP2_EMB_IDS", "1") == "1"
        hts = None
        tids = None
        if layer_start == 0:
            if use_emb_ids:
                tids = np.asarray(ids_list, dtype=np.int32)
            else:
                hts = [
                    self._gather_ht(
                        np.asarray(ids_list[p * 512 : min((p + 1) * 512, nv_tot)], dtype=np.int64),
                        512,
                    )
                    for p in range(np8)
                ]
        res = self.cli.prefill2048(
            p0,
            hts,
            nv_tot=nv_tot,
            want_logits=bool(logits),
            want_taps=bool(wants),
            token_ids=tids,
            layer_start=int(layer_start),
            layer_end=int(layer_end),
        )
        out_logits = None
        is_final = (layer_end == 0 or layer_end >= 64)
        if is_final:
            self.pos = p0 + nv_tot
            self.hi = max(self.hi, self.pos)
            if wants and res.get("taps") is not None:
                on_features(res["taps"].copy(), np.arange(p0, p0 + nv_tot, dtype=np.int64))
            if logits and res.get("logits") is not None:
                out_logits = np.asarray(res["logits"], dtype=np.float32).copy()
        return out_logits, float(res.get("ms_total", 0.0))

    # ---- Plain / chain decode interface (tree verify overrides draft_cycle via tp2_verify.install) ----
    def call(self, ids_block) -> np.ndarray:
        ids_list = [int(t) for t in ids_block]
        n = len(ids_list)
        T = 8 if (getattr(self.cli, "has_dyn_t8", False) and n <= 8) else self.T
        assert 1 <= n <= T
        pad = ids_list + [ids_list[-1]] * (T - n)
        emb_ht = np.ascontiguousarray(self.emb[np.asarray(pad, dtype=np.int64)].T, dtype=np.float16)
        parent = list(range(-1, T - 1))
        depth = list(range(T))
        res = self.cli.verify(self.pos, parent, depth, emb_ht, want_logits=True, T_override=T)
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
