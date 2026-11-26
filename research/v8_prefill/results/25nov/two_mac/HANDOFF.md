# Two-Mac work: shared handoff between Claude (M6 session) and reviewers (Neon)

Reviewers: write findings under "Reviewer findings" below; Claude updates "Status" when code or logs change.
Code: `research/v8_prefill/pipe/dual/` and `pipe/pp2/` on branch RDMA of anemll-forge-v8. Live server log:
`/Volumes/SSD4TB/anemll-forge-research/coreai_seg_logs/v8_server.log` (rotated at every server start; per-window copies
under `results/25nov/two_mac/dual_*/`). Replica log on m6b: `~/pp2/logs/dual_replica.out` / `.jsonl`.

## Status (25 Nov 17:47 PST): dual-tree v6 serving on 8765

**Fixed in v4 (since the v2 / v3 logs reviewers saw):**

| Finding | Fix |
|---|---|
| Row-0 mismatch did not resync KV (rep_ok advanced, "take" still sent) | mismatch: `_dirty(0)`, no take, rep_ok not advanced |
| Sampled fallback after a failed "give" polluted `seen` / RNG | undo log for `seen`, RNG state restored |
| 64K -> 96K boundary dropped the replica for 60 s | eligibility by the entry `fit(p + 8)` lands in; "none" = resync, not drop |
| Replica always used the tree entry (slower) for chain-shaped B | chain-shaped B -> chain entry (`mb.call`) |
| 63-node pool built even when lookup supplies B | lookup first; pool only when needed, 32 nodes |
| Replica kept stale KV rows above the controller's hi (inexact mask "leftover" rows) | first sync of a connection and every context-entry change push the whole bound range `[0, cap)`; else `[rep_ok, hi + 128)` |
| 'sysk' restore rewrites KV rows [0, n) (row-0 mismatch at 142) | restore of a snapshot with `kv` -> `_dirty(0)`; `V8Prefill.rewind` hooked too |
| `rep_hi` latched to cap (372 MB syncs for 15-token prompts) | replica takes the controller's hi; partial syncs `[rep_ok, hi + 128)` |
| Chain A (chain entry) waited ~10 ms for a branched B (tree entry) | chain A without a lookup match -> B = A's chain (fast entry both sides) |
| "give" ~13 ms on the critical path | split: small part (features + K/V rows) first; tape + conv rows (~2.7 MB/row) received and applied in the background during the next draft, joined before the next verify (`_settle`); "take" tape extraction on the sender thread |
| sha1 / uint64 fingerprints ~1.3 ms per row | zlib.crc32, 0.012 ms per row |

**Correctness evidence:**
- `DUAL_TEST=same_b` (B = A row for row, B wins ties: every commit through the replica's rows): outputs equal the
  single-Mac checksums (smoke 9756d8d8e446b83f, realistic 2K da8df9ef7b685eb4, u1 code 28245f9d6e00f7ea, agent
  dfe817d76663d130).
- Shared nodes bit-identical 434/434, 798/798, 210/210, 343/343, also on a replica process that had served a 16K
  session before (`dual_v3/p2_server.log`).
- `DUAL_DEBUG=1` post-sync state fingerprints: equal after every sync (only `hi` differed before the latch fix).
- Shared non-root nodes are about 50% bit-identical in normal mode: expected (row position / sibling dependent fp
  accumulation). Greedy texts can differ from single-Mac when B wins (near ties).

**v3 numbers, debug off, against single-Mac (`dual_v3/`, `dual_div/single_*`):**

| Set | Single tok/s | Dual v3 tok/s | Change |
|---|---|---|---|
| chat smoke 2K | 29.24 | 32.20 | +10% |
| realistic 2K greedy | 58.94 | 57.87 | -1.8% |
| realistic 8K greedy | 57.90 | 57.37 | -0.9% |
| u1 code greedy | 36.90 | 57.74 | +56% |
| u1 agent greedy | 46.32 | 50.93 | +10% |
| long-agent turns 0-2 | 52.51 | 51.33 | -2.2% |
| sampled 2K | 44.68 | 43.66 | -2.3% |
| sampled code | 34.39 | 40.87 | +19% |
| sampled agent | 47.36 | 50.86 | +7% |

**v4 (`dual_v4/`, 17:30-17:37):** same_b on the split "give" path: outputs equal single (9756d8d8e446b83f,
da8df9ef7b685eb4). Diverse set against single-Mac: smoke +11%, realistic 2K -3.8%, 8K -0.7%, u1 code +73% (64.02 vs
36.90), agent +9.3%, long-agent +5.4%. The sampled sets are not valid: the replica crashed on a zero-size logits array
(sampled request, no B-only rows: `memoryview(...).cast("B")` raises on zero-size arrays in `pp2_net.send_msg`), the
controller then ran served cycles for 60 s (log: "replica dropped (verify send: earlier send failed: Broken pipe)").

**v5 (`dual_v5/`, 17:37-17:43) and v6 (`dual_v6/`, 17:44-17:46):**
- Neon's 17:32 finding (unsettled `big_thread` / deferred extraction vs `mb.snapshot`, `request_end`, `restore`,
  `reset`, `prefill`): `_settle()` now runs before each of them (strict for snapshot / prefill / request end: a lost
  tape transfer resets the model and fails the request; lenient for restore / reset, which overwrite the state).
- "same" cycles (B adds nothing, so it cannot win) no longer wait for the replica's reply: it is consumed at the next
  `_settle`, where its row-0 guard is checked (mismatch -> full resync).
- Zero-size arrays are skipped on the wire (`pp2_net.send_msg`).
- v5 results against single: smoke +12.5%, realistic 2K -2.0%, 8K -3.2%, u1 code +72.8%, agent +10.7%, long-agent
  +7.6%, sampled 2K +5.0%, sampled code +22.9%, sampled agent +13.5%; B wait 1.4-2.7 ms, commit 1.0-1.7 ms per cycle;
  0 drops, 0 lost transfers, 6 row-0 mismatches, all at the server's forced `</think>` (reasoning budget: `_feed`
  outside a cycle).
- v6: `eng._feed` hooked (settle + resync from the current position): 3 forced closes, 0 mismatches. Full table in
  `README.md`.

**Known open items:** PP2 and the replica cannot share m6b (24 GB) without the aned ACL or a mixer-only weight extract;
split contexts (96K entry, 64K beyond MID) run the served cycle.

## Reviewer findings

### [DONE in v5] 25 Nov 17:32 PST — Neon audit of dual-tree v4 split-`give` / `_settle()` concurrency

The v4 fixes (CRC32, `sysk` `_dirty(0)`, `rep_hi` unlatch, chain-A fast path, and split-`give` overlapping tape transfer with the next draft) look solid overall, and `same_b` passing bit-identically is great validation. One **real concurrency/lifetime race** in the new v4 `_bg_big` / `_settle()` path needs a small fix:

1. **Unsettled `big_thread` races with `mb.snapshot()`, `request_end()`, `mb.reset()`, `mb.restore()`, and `eng.prefill()`** — `pipe/dual/dual_tree.py:56-77`, `423`, `478-490`:
   - When `win == "B"`, `_dual()` spawns `_bg_big(s, k1)` (which receives `rows_big` and mutates `ch["curw"]` in `DC.apply_big`) and returns immediately, relying on `_settle()` at the start of the *next* dual cycle.
   - `self._settle()` is **not** called before:
     - `mb.snapshot()` (e.g. `dec0..2` every 256 decoded tokens inside `generate`, or `'gen'` right after `generate`): captures a torn or stale Tree-A DeltaNet pending tape if the trigger cycle had `win == "B"`.
     - `request_end()` (`dual_tree.py:478`): if the final cycle (`stop`/`max_tokens`) had `win == "B"`, `big_thread` is still running when `generate()` returns.
     - `mb.restore`, `mb.reset`, and `eng.prefill` (`dual_tree.py:56-69`): a fast follow-up turn calling `sync_from_bridge()` / `prefill_block()` reads `ch["curw"]` before `apply_big` completes, or `apply_big` overwrites freshly reset/restored `ch["curw"]`.
   - **Fix:**
     - Hook `mb.snapshot` to call `self._settle()` before reading `ch["curw"]`.
     - Call `self._settle()` in `request_end()` and at the start of `eng.prefill` / `mb.restore` / `mb.reset` (for `reset`/`restore`, joining `big_thread` and dropping on `big_err` without aborting the new cold reset).
   - *(Note: `take_big` deferral on `self.sq` + `self.extracted` event is safe within consecutive dual cycles because `verify` is FIFO-queued behind `take_big` and `_settle()` waits on `extracted` before `mb.call`/`t.call` flips parity—hooking `mb.snapshot`/`reset`/`restore`/`prefill`/`request_end` also ensures `extracted` finishes before any non-cycle code touches `curw`.)*
