# Pi session 28 Nov 04:42-04:48 PST (voxel pagoda, same prompt as 26 Nov 18:28 and 27 Nov 00:51): decode tok/s

- **Server:** the same as `../pi_session_0433/`: forge pid 94559 (started 00:35), TP2_ONLY, Job B drafter, `gpu_draft=1`.
- **Requests:** 9, all TP2, 0 fallback. Context 7.3K to 26.3K.
- **Files:** `v8_server_0035-0448.log` (server log), `pi_session_pagoda.jsonl` (Pi session).

## Totals

- **Decode:** 18,261 tokens in 343.3 s = **53.2 tok/s**.
- **Prefill:** 2,152 tokens in 4.0 s = 538 tok/s.
  - The 1,399-token prompt after the system snapshot: 1.5 s = 930 tok/s.
  - Feeds of 171-291 tok: 0.36-0.50 s.
  - Feeds of 16-29 tok: 0.17-0.25 s.
- **Busy time:** 99% decode.

| Time | Context | Generated | Decode | Tok/verify | Cycle (draft / verify) |
|---|---:|---:|---:|---:|---:|
| 04:41:59 | 7,324 | 11,533 (thinking 6,167 to the budget, then the whole HTML as chat text, 5,365) | 48.9 tok/s | 3.64 | 74 ms (8.0 / 65.8) |
| | | Thinking only: 6,144 tok in ~152 s | ~40.4 tok/s | ~3.0 | |
| | | HTML answer only: ~5,365 tok in ~84 s | ~64 tok/s | | |
| 04:46:45 | 18,873 | 5,305 (file write, after the user's "file not written?") | **69.8 tok/s** | 5.16 | 73 ms (8.0 / 65.0) |
| 04:48:02-04:48:30 | 24.2K-26.1K | 7 tool turns, 73-351 tok each (1,423 in all) | 41-70 tok/s | 3.22-5.21 | 75-78 ms (8.1-8.5 / 66.0-69.6) |

## The same prompt on three builds

| | 26 Nov 18:28 (TP2 verify, V8 prefill, all3) | 27 Nov 00:51 (TP2_ONLY, Job B) | 28 Nov 04:42 (TP2_ONLY, Job B, gpu_draft) |
|---|---:|---:|---:|
| 1.4K prompt feed | 332 tok/s | 936 tok/s | 930 tok/s |
| Thinking (6,144 budget) | ~28.6 tok/s | ~35.3 tok/s | **~40.4 tok/s** |
| HTML as chat text | ~50 tok/s | ~55.6 tok/s | **~64 tok/s** |
| File write turn | 48.0 tok/s | 59.9 tok/s | **69.8 tok/s** |
| Cycle at 13-26K | 102-120 ms | 85-91 ms | **73-78 ms** |
| Verify at 13-26K | 86-101 ms | 73-79 ms | 65-70 ms |
| Session decode | 38.7 tok/s | 47.8 tok/s | **53.2 tok/s** |

- **Again the model pasted the whole file as chat text first.**
  - This time it wrote the file only after the user asked "file not written?".
  - That cost ~84 s, about 25% of this session's decode time.
  - This is model behaviour, not the server.
- **The outputs are sampled,** so the per-turn speeds change with acceptance.
  - Cycle and verify times don't depend on the output, so they are the clean comparison.
