# Pi session 28 Nov 04:33-04:35 PST (Tetris, same prompt as 27 Nov 01:00): decode tok/s

- **Server:** forge pid 94559, started 28 Nov 00:35:04, TP2_ONLY with the Job B drafter (`c1_jobB_gptq`).
  - The banner now logs `gpu_draft=1`. Draft time is 7.9 ms, down from 11.5 ms.
  - Neon's newest commit is `4dafac8` (27 Nov 14:31, Metal 4 decode/drafter pipeline). No HANDOFF post covers it or this restart.
- **Requests:** 6, all TP2, 0 fallback. The 00:35:07-00:35:16 startup smokes are excluded.
- **Files:** `v8_server_0035-0435.log` (server log), `pi_session_tetris_nv27.jsonl` (Pi session). Parsed with `../pi_sessions_0051/parse.py`.

| Time | Context | Feed | Prefill | Generated | Decode | Tok/verify | Cycle (draft / verify) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 04:33:16 | 5,959 | 5,959 cold | 5.6 s = 1,064 tok/s | 71 | 54.0 tok/s | 3.94 | 73 ms (10.3 / 62.5) |
| 04:33:23 | 6,049 | 19 | 0.20 s | 4,469 (file write) | **86.0 tok/s** | 5.97 | 69 ms (7.9 / 60.6) |
| 04:34:15 | 10,549 | 31 | 0.30 s | 793 (655 thinking) | 41.8 tok/s | 3.10 | 74 ms (7.9 / 65.8) |
| 04:34:34 | 11,361 | 19 | 0.30 s | 314 | 67.9 tok/s | 4.83 | 71 ms (7.9 / 62.7) |
| 04:34:39 | 11,712 | 37 | 0.20 s | 387 | 50.2 tok/s | 3.65 | 73 ms (7.9 / 64.5) |
| 04:34:47 | 12,137 | 38 | 0.20 s | 382 | 45.4 tok/s | 3.35 | 74 ms (7.9 / 65.6) |

- **Session decode:** 6,416 tokens in 92.9 s = **69.1 tok/s**.
- **Session prefill:** 6,103 tokens in 6.8 s = 898 tok/s.
  - The cold system prompt: 1,064 tok/s (tp2_pf 1,115).
  - The five small feeds (19-38 tok): 155-227 ms each.
- **Decode is 93% of busy time.**

## Against the same Tetris prompt on 27 Nov 01:00 (`../pi_sessions_0051/`, same drafter)

| | 27 Nov 01:00 | 28 Nov 04:33 |
|---|---:|---:|
| File write turn | 4,668 tok at 70.8 tok/s (5.81 tok/verify) | 4,469 tok at **86.0 tok/s** (5.97) |
| Cycle, 6-12K | 82-87 ms | **69-74 ms** |
| Draft | 11.4-11.8 ms | **7.9 ms** |
| Verify, 6-12K | 69.7-75.3 ms | **60.6-65.8 ms** |
| Cold 5.9K system prompt | 1,069 tok/s | 1,064 tok/s |
| Small feeds (19-38 tok) | 160-175 ms warm | 155-227 ms |

- **The file write is +21% faster.**
  - The cycle is 13 ms shorter: draft -3.6 ms, verify -9 ms.
  - Acceptance is about the same (5.97 against 5.81 tok/verify).
- **Prefill is unchanged.**
- **The session totals are not comparable:** 27 Nov ran 28 requests to 34.6K context, this one 6 requests to 12.5K. The model finished in one pass and the user reported no bug.
