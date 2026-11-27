# Pi session 26 Nov 18:28-18:42 PST: voxel pagoda garden (Three.js), served TP2 build (tp2srv, 4d90740 + fix)

- **Shape:** 14 requests, context 7,319 to 31,367 tokens, all cycles on TP2, 0 fallback.
- **Prefill:** 2,415 tokens in 24.6 s, which is **98 tok/s** overall.
  - The first request needed 1,431 new tokens after the system snapshot restore (5,888 reused). They took 4.3 s, **332 tok/s** (V8 362 tok/s).
  - Short feeds of 13-83 tokens ran on TP2 as T=8 calls at 35-73 tok/s, mostly 0.3-0.7 s each. The 83-token feed took 1.8 s over 11 calls.
  - Three feeds of 129-335 tokens at 27-30K context went through V8. The 335-token one took **9.0 s (37 tok/s)**: bridge 87 rows 2,718 ms, V fill 1,475 ms (22,720 rows mirrored from TP2), and 248 tokens in 3.5 s.
- **Decode:** 23,064 tokens in 596.5 s, which is **38.7 tok/s**.
  - Turn 1: 12,702 tokens at 36.8 tok/s. That's 6,145 thinking tokens at ~28.6 tok/s (budget-closed), then 6,557 tokens of HTML at ~50 tok/s.
  - Turn 1 wrote the whole file as chat text, not as a tool call.
  - Turn 2 wrote it again with the write tool: 6,807 tokens at 48.0 tok/s.
  - The 12 small turns averaged 32.5 tok/s at 3.0-4.5 tokens per verify.
  - The cycle was 102-120 ms. Verify rose from 86 ms at ~13K to 94-101 ms at ~30K. Draft took 14-15 ms.
- **Time split:** the server was busy 621 s: decode 96%, prefill 4%.
- **Model:** the duplicated file costs ~130 s. The write was truncated at the end, so it patched in a second `</html>` block and then removed it. After the user's follow-up it fixed two 6-argument `box()` calls; one, in `tier()`, ran a loop to about 16 million.
