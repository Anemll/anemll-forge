# Windows 9, 9b and 9c, 26 Nov 2026 05:53-06:16 PST: Neon's 4d90740 redeployed on the served TP2, plus failure tests

**Serving now:**
- forge pid 2173 from `C/tp2srv/start_tp2.sh`;
- m6 rank 0 worker from `C/tp2srv/tp2/bin` (pinned `4d90740` plus my `cycle()` drop-path fix), with its model on m6's internal disk at `/Users/anemll/tp2deploy/tp0`;
- m6b rank 1 worker from `~/tp2/deploy`, built from `src_4d90740`.

Previous build for rollback: `C/tp2srv/tp2/{src,bin}.prev-0428`, `tp2_verify.py.prev-0428`, m6b `~/tp2/deploy.prev-0428`.

## What went wrong on the way
- **Window 9** (`../run_window9.out`): rank 1 died at load with `func ffn_L0_T8: nilError`.
  - I had linked the m6b binary as `tp2_worker.new` and renamed it, so its ad-hoc code signature said `Identifier=tp2_worker.new`. Core AI and aned key their cache to that identity.
  - Relinking straight to `tp2_worker` fixed it. The script restored the previous build automatically.
- **Window 9b** (`../run_window9b.out`): A and B passed. C1 killed the worker mid-request, then rolled back needlessly.
  - The killed request never logs a completion line, so `gate_8765.sh` reported a request in flight. That's a script bug, not Pi.
- **Window 9c** (`../run_window9c.out`): redeploy, C1 and C2 all passed.

## A. Validation (9b / 9c)

| Bench | Previous TP2 (04:28) | 4d90740 | Notes |
|---|---:|---:|---|
| Worker footprint, m6 / m6b | 5.37 / 5.35 GB | **1.73 / 1.72 GB** | GPU weights file-backed; 1.5 GB is the 96K half KV |
| Worker load | 18 s | 2 s (GPU 0.1-0.2 s) | |
| 2K greedy | 39.62 tok/s | 39.42-40.20 tok/s | checksum `56bff81f2fcd1d89` identical over 4 runs and 3 restarts |
| 2K sampled | 34.16 | **38.01** | |
| long-agent turns 0-2 | 68.87 | 67.59 | |
| short continuations | 0.91 s mean (old path) | **12-29 tok in 170-320 ms** on TP2 (2-4 calls) | |

## B. Baseline for full TP2 / Option B (9b, current build)
- **Cold prefill:**

  | Context | Prefill | Decode | Verify |
  |---|---|---:|---:|
  | 8K | 7,699 tok, TTFT 15.2 s | 84.2 tok/s | 95.7 ms |
  | 32K | 24,851 tok in 50.7 s = **490 tok/s** | 79.6 tok/s | 104.5 ms |
  | 64K | 33,043 tok in 93.3 s = **354 tok/s** | 70.6 tok/s | 142.9 ms |

- **Continued prefill**, long-agent turns 1-6 (8.6K → 24.2K): 1,337-4,404 tok spans at **332-436 tok/s**.
  - Turns 3-6 generate only 12-29 tokens, and their few cycles average 148-461 ms of verify. That's the slow first verify after a prefill.
- **Memory after the 64K run:**
  - forge is 7.9 GB, the worker 1.76 GB;
  - swap is 5.05 GB, system free 13%.
  - Forge's own watchdog is ~2 GB of swap from its kill line. Forge itself is now the memory problem.

## C. Failure tests
- **C1, m6b worker killed mid-request (9b):**
  - The client saw a truncated stream, with no error and no `finish_reason`.
  - Forge noticed only ~30 s later: `tp2: disconnected (commit: TimeoutError: timed out) with mb_dirty=True -> invalidated forge prompt cache`.
- **C1, dead worker between requests (9c):**
  - Every following cycle fell back to the single Mac (29.47 tok/s, 0 TP2 cycles). The outputs are coherent and the same answers as TP2's, diverging at near-ties.
  - After a worker restart, TP2 came back with checksum `56bff81f2fcd1d89`, the same as before the kill.
- **C2, `TP2_SLOW_MS=1` (9c):**
  - 4 slow-ANE warnings: forge pulled state from TP2, dropped, fell back, reconnected and pushed state back, all within requests (5 + 6 TP2 cycles, 154 fallback).
  - No errors and coherent outputs. A normal restart then served TP2 again with the same checksum.

Final memory: forge 4.7 GB, worker 1.76 / 1.74 GB, swap 1.35 GB, 57% free.
