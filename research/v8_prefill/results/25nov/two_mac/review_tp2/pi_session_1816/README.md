# Pi session 26 Nov 18:16-18:19 PST on the served TP2 build (tp2srv, 4d90740 + fix)

- **The task:** "make a game of tetris in HTML save in ./tetris-tp2/, test and fix" (Pi entry `qwen38-27b-ane-v8-97k`, thinking medium).
- **Result:** 12 requests. The output is `11/x2/tetris-tp2/index.html` (423 lines); its JS passes `node --check`, and Pi's headless smoke ran 600 frames.
- **Serving:** forge pid 64223 (started 16:36:58 by Neon's restore), TP2 decode with single-Mac V8 prefill. 1,455 TP2 cycles, 0 fallback.

| # | Prompt | New tokens | Prefill | Gen | tok/s | tok/verify | Verify |
|---|---:|---:|---|---:|---:|---:|---:|
| 1 | 5,931 | 5,931 cold | 11.2 s (529 tok/s, V8) | 41 | 18.9 | 3.42 | 150.8 ms (first cycles after prefill) |
| 2 | 6,004 | 32 | 1.1 s (TP2 short feed 853 ms) | 3,843 | 58.8 | 5.92 | 80.0 ms |
| 3-9 | 9,873-12,150 | 17-77 | 0.3-0.9 s (TP2 short feed) | 154-668 | 28.5-42.7 | 2.74-4.15 | 79.2-80.7 ms |
| 10 | 12,669 | 351 | 3.4 s (V8: bridge 98 rows 1,812 ms + 253 tok 1.3 s) | 410 | 56.4 | 6.12 | 88.6 ms |
| 11-12 | 13,111-13,265 | 32-42 | 0.4-0.6 s | 112-234 | 30.2-34.7 | 2.96-3.39 | 81 ms |

- **Totals:**
  - 6,835 generated tokens in 145.3 s (47.0 tok/s); without turn 2, 37.4 tok/s.
  - Prefill 20.4 s, of which the cold turn 1 was 11.2 s.
  - Wall time 178 s.
- **Cycle:** 96-98 ms, made up of verify ~80 ms, draft 13-14.5 ms (serial), sample ~1 ms and ctx 1.5 ms.
- **Per request:** push and pull ~42-48 ms each. The 8K to 16K context switch took 562 ms, once.
