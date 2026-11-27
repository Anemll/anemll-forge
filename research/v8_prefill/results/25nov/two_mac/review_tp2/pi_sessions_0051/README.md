# Pi sessions 27 Nov 00:51-01:12 PST on the TP2-only build (prefill and decode speed)

- **Served build:** `C/tp2osrv/start_tp2_c1.sh` (forge pid 80260, up since 00:48:26).
  - `TP2_ONLY=1`: prefill and decode both run on the two Macs. There are 0 target chunks and 0 V8 GPU tables in forge.
  - Drafter: `drafter/c1_jobB_gptq`. This is a different drafter from the 18:28 session (`all3`).
  - Before this, short starts at 00:29-00:33 compared the drafters (Job B, Job D, all3).
  - No HANDOFF post covers the switch.
- **Files:**
  - `v8_server_0048-0112.log`: the server log.
  - `pi_session_0050_pagoda.jsonl` and `pi_session_0100_tetris.jsonl`: the Pi sessions.
  - `parse.py`: the per-request parser.
- **Requests:** all are TP2 with 0 fallback. The 00:48:39 33-token greedy smoke is excluded.
- **State after the sessions:** forge RSS 1.7 GB, swap 775 MB, 64 GiB internal free.

## Totals

| | Session 1 (00:51, voxel pagoda) | Session 2 (01:00, Tetris) | Both |
|---|---:|---:|---:|
| Requests | 4 | 28 | 32 |
| Context | 5.9K to 29.0K | 5.9K to 34.6K | |
| Prefill | 7,499 tok in 7.5 s = **1,004 tok/s** | 4,655 tok in 10.7 s = **434 tok/s** | 668 tok/s |
| Decode | 21,538 tok in 450.5 s = **47.8 tok/s** | 23,987 tok in 524.6 s = **45.7 tok/s** | 46.7 tok/s |
| Prefill share of busy time | 1.6% | 2.0% | 1.8% |

## Prefill by feed size

| Feed | Feeds | Speed | Time per feed |
|---|---:|---:|---:|
| Cold 5,936 (system prompt plus "hi") | 1 | **1,069 tok/s** (tp2_pf 1,109) | 5.55 s |
| 801-2,000 tok | 2 | 824 tok/s | 1.50-1.65 s |
| 301-800 tok | 3 | 675 tok/s | 0.64-0.99 s |
| 101-300 tok | 7 | 501 tok/s | 0.22-0.57 s |
| up to 100 tok | 19 | 140 tok/s | 0.18-0.39 s |

- **The smallest feeds are fixed cost.** A feed of up to 64 tokens is one T64 call (157-175 ms) plus ~25 ms for the snapshot pull.
- **The two slowest small feeds came after an idle gap:**
  - 01:00:50: 30 tokens in 363 ms, after 2 minutes idle;
  - 01:09:44: 39 tokens in 347 ms, after 97 s idle.
  - Warm feeds of the same size take 157-175 ms. The cause is not measured.

## Decode

| Context | Turns (200+ tok) | Decode | Verify |
|---|---:|---:|---:|
| 5-12K | 4 | 49.4 tok/s | 69.7-75.3 ms |
| 12-20K | 5 | 38.2 tok/s | 77.0-79.2 ms |
| 20-28K | 6 | 47.7 tok/s | 73.0-79.2 ms |
| 28-36K | 6 | 41.1 tok/s | 78.4-81.4 ms |

- **Speed is set mostly by acceptance, not context.**
  - Cycle time: 82-93 ms in every turn (draft 11.4-11.8 ms).
  - Tokens per verify: 2.89 to 5.81.
- **Best turn:** the Tetris file write, 4,668 tokens at **70.8 tok/s** (5.81 tok/verify).
- **Worst turn:** 1,072 tokens at 31.7 tok/s (2.89 tok/verify), mostly thinking.
- **By turn size:**
  - 10 turns of 1,000+ tokens: 38,984 tokens at 47.5 tok/s;
  - 22 shorter turns: 6,541 tokens at 42.4 tok/s.

## Same pagoda prompt: the 18:28 session on the earlier served build against session 1

The 18:28 build was TP2 decode with single-Mac V8 prefill, `TP2_VERIFY`, and the `all3` drafter. The 00:51 build is `TP2_ONLY` with the Job B drafter.

| | 26 Nov 18:28 | 27 Nov 00:51 |
|---|---:|---:|
| Prompt feed after the system snapshot | 1,431 tok in 4.3 s = 332 tok/s | 1,401 tok in 1.50 s = **936 tok/s** |
| Turn 1 total | 12,702 tok at 36.8 tok/s | 16,074 tok at **45.6 tok/s** |
| Thinking (6,145-token budget) | ~28.6 tok/s | ~35.3 tok/s (174 s) |
| HTML pasted as chat text | ~50 tok/s | ~55.6 tok/s (9,929 tok in ~179 s) |
| File write turn | 6,807 tok at 48.0 tok/s | 4,665 tok at **59.9 tok/s** |
| Verify, 13-23K | 86-94 ms | 73-75 ms |
| Cycle | 102-120 ms | 85-87 ms |
| Mid feeds (117-456 tok) | 129-335 tok in 1.5-9.0 s | 0.22-0.64 s |
| Session decode | 38.7 tok/s | **47.8 tok/s** |

- **Two things changed at once:** the build (`TP2_ONLY`) and the drafter (Job B). The outputs are sampled.
  - Verify and cycle times don't depend on the drafter, so the 12-19 ms faster verify is the build.
  - Higher tokens per verify can come from either change.
- **The model still pastes the whole HTML file as chat text in turn 1, then writes it again with the tool.**
  - That cost ~179 s here (~130 s at 18:28).
  - This is model behaviour, not the server.

## Session 2 notes (Tetris)

- **The task:** write, test and fix. The user then reported "piece does not rotate", then "x or up flips piece horizontally".
  - The model spent ~4.5 minutes writing logic, CDP and screenshot tests before the second report.
  - It then fixed `rotateCells` (a flip, not a 90-degree rotation).
- **A client-side abort:** one bash call (a headless Chrome screenshot script) hung and was aborted at 01:09:12. There was no server request during it.
