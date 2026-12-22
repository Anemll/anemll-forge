# Qwen4-35B-A3B Resident NAX Optimization (`v0.2.4` / `c-optimize`)

> **Production integration (`v0.2.4`, merged into `qwen4-35B` and `qwen4-35B-agentic`):**
> The `c-optimize` optimizations were ported and hardened for all Apple Silicon targets:
> - **M5 (10-core NAX, 32 GB Resident), M5 Max (40-core NAX, 128 GB) & M6 (12-core NAX, 32 GB Resident):** `Q4H_I8_PREFILL` (default `3`: INT8 NAX prefill for experts + dense at `T >= 2048` via `Q4H_I8_MIN_T`, keeping exact FP32 MoE router and FP16 mHC; bits `4` mHC and `8` FP16 router opt-in via `11`/`15`) and `Q4H_HEAD1B=1` (two-stage 1-bit Hadamard output head) are enabled automatically on all `nax_resident_opt` Macs (with `Q4H_NAX_KEEP_SCRATCH=0` and `Q4H_NAX_MPS=0` on non-wide M5 to keep 32 GB memory compression at 0 MB).
> - **Safety & Reliability:** Added pre-check OOM fallback to FP16 packed MoE in `m4_group_prefill_routes` (no hard `abort()`), fixed threadgroup WAR races in `gdn_recur_norm_gate_kernel` (`sh_out[4][32]`) and `mtp_step_prep_gpu_kernel` (`sh[0]` barrier), fixed missing `m4_conc_barrier(enc)` after QSA query projection, added deterministic `Q4H_QSA_SORTED` sparse block selection, cached `isResidentM6` in `HybridEngine.swift`, and fixed iOS compilation guards (`#if !TARGET_OS_IPHONE`) with opt-in env-var toggles for iOS NAX testing.
> - **iPhone 18 Pro / Duo (`A20 Pro h19p`, 12 GB):** `Q4H_HEAD1B=1` is enabled by default on 12 GB+ iOS NAX devices paired with a `-128 MiB` compensated SLRU cap (`4,416 MiB` CLI / `4,288 MiB` GUI) so the `65.6 MB` `h1_bits` shortlist fits without triggering iOS memory compression — boosting `c11` cold/warm **`+17.9%`** (`26.7 → 31.5` / `30.9 → 36.4 tok/s`) and `tetris` **`+16.7%`** (`39.7 → 46.4 tok/s`, `-35%` CPU/tok), while `Q4H_I8_PREFILL` stays OFF on iOS (`-7.2%` since Duo runs 30L GDN on dual Mode-2 ANE).

## Verified Cross-Device Gains (`v0.2.3` Stock vs `v0.2.4` `c-optimize`)

| Device | Metric | `v0.2.3` Stock | `v0.2.4` (`c-optimize`) | Gain |
|---|---|---|---|---|
| **M5 Max** (40-core NAX, 128 GB, Mode 1) | 4K Prefill (`PASSKEY 2/2`) | 5,044 tok/s | **5,798.5 tok/s** | **+15.0%** |
| **M5 Max** (40-core NAX, 128 GB, Mode 1) | 16K Prefill (`PASSKEY 2/2`) | 4,646 tok/s | **5,613.5 tok/s** | **+20.8%** |
| **M5 Max** (40-core NAX, 128 GB, Mode 1) | Decode (`tetris`) | 346.9 tok/s (16.7 ms) | **397.5 tok/s** (15.1 ms) | **+14.6%** |
| **M5 Max** (40-core NAX, 128 GB, Mode 1) | Decode (`c11`) | 209.4 tok/s (15.6 ms) | **235.3 tok/s** (13.5 ms) | **+12.3%** |
| **M5 Max** (40-core NAX, 128 GB, Mode 1) | Post-4K Decode | 309.9 tok/s | **363.1 tok/s** | **+17.2%** |
| **M6** (12-core NAX, 32 GB Resident, Mode 2) | 4K Prefill (`PASSKEY 2/2`) | 1,198–1,231 tok/s | **1,782–1,848 tok/s** | **+50%** |
| **M6** (12-core NAX, 32 GB Resident, Mode 2) | 16K Prefill (`PASSKEY 2/2`) | 1,093–1,098 tok/s | **1,712–1,729 tok/s** | **+57%** |
| **M6** (12-core NAX, 32 GB Resident, Mode 2) | Decode (`story` prose) | 55.5 tok/s (33.1 ms) | **79.8 tok/s** (21.4 ms) | **+44%** |
| **M6** (12-core NAX, 32 GB Resident, Mode 2) | Decode (`c11` code) | 97.2 tok/s (35.5 ms) | **129.0–142.6 tok/s** (24.0 ms) | **+33–47%** |
| **M6** (12-core NAX, 32 GB Resident, Mode 2) | Decode (`math`) | 119.6 tok/s (36.3 ms) | **156.6 tok/s** (27.0 ms) | **+31%** |
| **M6** (12-core NAX, 32 GB Resident, Mode 2) | Decode (`tetris`) | — | **195.9 tok/s** | — |
| **M5** (10-core NAX, 32 GB Resident, Mode 1, `LPM=0`) | 4K / 16K Prefill (`I8=7`, `PASSKEY PASS`) | 553 / 496 (LPM) | **1,180 / 1,091 tok/s** | **Full power (`800 / 734` in LPM)** |
| **M5** (10-core NAX, 32 GB Resident, Mode 1, `LPM=0`) | Decode (`tetris` / `c11` / `prose` / post-16K) | 73.6 / — / — / 33.3 (LPM) | **148.5 / 97.9–103.3 / 91.1 / 90.2 tok/s** | **Full power (`91.9 / 46.0` in LPM)** |
| **iPhone Duo** (`A20 Pro h19p`, 12 GB, Mode 2) | `c11` Cold / Warm (`HEAD1B=1`, `SLRU 4416`) | 26.7 / 30.9 tok/s | **31.5 / 36.4 tok/s** | **+17.9% / +17.9%** |
| **iPhone Duo** (`A20 Pro h19p`, 12 GB, Mode 2) | `tetris` (256 tok) / 4K Prefill | 39.7 / 806.1 tok/s | **46.4 / 817.3 tok/s** | **+16.7% / +1.4%** |

## Environment-Variable & Default Matrix (Reproducible A/B)

Every optimization can be toggled at runtime without recompiling. `nax_resident_opt` is true on Apple Silicon GPUs with Metal 4 NAX (`Apple10+`) and resident MoE weights (`M5 Max`, `M5 Ultra`, `M6 32 GB+`).

| Env Var | `M5 Max` (Resident) | `M6` (Resident) | `iPhone Duo` (`A20 Pro` 12 GB) | Purpose |
|---|---:|---:|---:|---|
| `Q4H_I8_PREFILL` | `3` (`T>=2048`) | `3` (`T>=2048`) | `0` (opt-in) | INT8 NAX prefill bitmask (`1` MoE, `2` dense; opt-in `4` mHC mix, `8` FP16 NAX router; gated by `Q4H_I8_MIN_T`, default `2048`) |
| `Q4H_HEAD1B` | `1` | `1` | `1` (`12 GB+` iOS NAX, `SLRU 4416`) | Two-stage 1-bit Hadamard output head shortlist (`65.6 MB`) |
| `Q4H_QSA_SORTED` | `1` | `1` | `0` | Deterministic sorted top-512 sparse QSA block selection (`max_ctx <= 131072`) |
| `Q4H_SPLIT_COMMIT` | `1` | `1` | `0` | Split 40L verify CB into 4 commits; overlap layer 0 with async PLE gather |
| `Q4H_VROW` | `1` | `1` | `0` (opt-in) | Exact-row verify dense dot kernels (2 rows all types; 3–4 rows `Q5_K`/`Q8_0`) |
| `Q4H_HC_VROW` | `1` | `1` | `0` (opt-in) | Exact-row hyper-connection down projection (`2–4` rows) |
| `Q4H_EH_Q8` | `1` | `1` | `0` (opt-in) | `Q8_0` copy of `blk.40.nextn.eh_proj` (`16.8 → 8.9 MB/step`) |
| `Q4H_MTP_GATE` | `1` | `1` | `0` (opt-in) | GPU-side indirect dispatch gating of early-exit MTP loop (`q4_mtp_gate`) |
| `Q4H_MTP_EARLY` | `0` | `1` | `1` | Early-exit MTP drafting when `min_margin > 0` (`has_nax && !is_wide_gpu`) |
| `Q4H_M6_LAYOUT` | `0` | `1` | `0` | M6-tuned verify `(nsg, nt)` dispatch layouts per weight format |
| `Q4H_MOE_GU_F16` | `1` | `1` | `0` | FP16 packed MoE gate/up activation inputs |

**Diagnostic & Research Hooks:** `Q4H_PF_EVAL=<file>` (dumps full-head prefill logits at 192 positions for exact KL/loss comparison), `Q4H_DRAFT_LOG=1` (logs per-draft margins & accepted counts), `Q4H_PROFILE_SITES=1` (per-row verify ms & GPU busy/idle), `Q4H_PROFILE_40L=<T>` (per-stage breakdown at batch `T`), `Q4H_PROFILE_PF=1`, `Q4H_PROFILE_MTP=1`, `Q4H_PROFILE_CYCLES=1`.

**Single-Binary Stock `v0.2.3` Baseline Recipe (disables all `v0.2.4` optimizations on M5 Max / M6):**
```bash
Q4H_I8_PREFILL=0 Q4H_HEAD1B=0 Q4H_QSA_SORTED=0 Q4H_SPLIT_COMMIT=0 \
Q4H_VROW=0 Q4H_HC_VROW=0 Q4H_EH_Q8=0 Q4H_MTP_GATE=0 Q4H_M6_LAYOUT=0 \
  ./AnemllForgeMac -hybrid_full -autoexit -ane_layers 0 -mtp 7 -moe_cache_mib 24000 ...
```

## Cross-Device Ablation Notes (M5 Max & iPhone Duo)

### Apple M5 Max (`h17c`, 40-core NAX, 128 GB, Mode 1)
Decoupling `Q4H_I8_PREFILL=15` and `Q4H_HEAD1B=1` from `Q4H_M6_LAYOUT` (M6-only) onto `nax_resident_opt` gave large gains across both prefill and decode on the 40-core NAX GPU (matched single-binary A/B, cooled runs, `PASSKEY 2/2 PASS`):
- **Prefill:** `4K` `5,044 → 5,798.5 tok/s` (`+15.0%`), `16K` `4,646 → 5,613.5 tok/s` (`+20.8%`). This pushes Forge **`+16–18%` ahead of Splash Q8_0** on M5 Max prefill (see [`M5MAX_VS_SPLASH.md`](M5MAX_VS_SPLASH.md)).
- **Decode:** `tetris` `346.9 → 397.5 tok/s` (`+14.6%`, cycle `16.7 → 15.1 ms`), `c11` `209.4 → 235.3 tok/s` (`+12.3%`, cycle `15.6 → 13.5 ms`), post-4K decode `309.9 → 363.1 tok/s` (`+17.2%`).

### iPhone Duo (`A20 Pro h19p`, 12 GB, Dual Mode-2 ANE)
A cooled A/B sweep confirmed both why `Q4H_I8_PREFILL` stays off on iOS and how `Q4H_HEAD1B=1` delivers a clean `+17–18%` decode gain when SLRU is compensated by `-128 MiB`:
- **Why `Q4H_I8_PREFILL` stays off on Duo (`670.5 tok/s`, `-7.2%`):** Duo offloads all 30 GDN layers to dual Mode-2 ANE engines, leaving too little GPU dense/HC work to amortize INT8 activation quantization and weight dequantization scratch traffic.
- **Why `Q4H_HEAD1B=1` + `SLRU 4,416 MiB` (`-128 MiB`) is now default on 12 GB+ iOS NAX:** Without reducing SLRU, the `+65.6 MB` `h1_bits` buffer pushed `4,544 MiB` SLRU over the iOS compression cliff (`comp 439 → 890 MB`). Lowering Duo's CLI SLRU cap to `4,416 MiB` (the GUI's `5.25 GB` preset already maps to `4,288 MiB`) keeps compression **lower** than Default (`comp 302 → 286 MB` on `tetris`, `fp 775 → 696 MB` on `prefill4k`) while cutting `HeadWall` **`3.5×`** (`6.3 → 1.8 ms`) and accelerating `c11` cold **`26.7 → 31.5 tok/s` (`+17.9%`)**, `c11` warm **`30.9 → 36.4 tok/s` (`+17.9%`)**, `tetris` **`39.7 → 46.4 tok/s` (`+16.7%`, `-35%` CPU/tok)**, `prefill4k` **`806.1 → 817.3 tok/s` (`+1.4%`, post-4K cycle `160.3 → 138.0 ms`)**, and `prefill16k` post-prefill decode **`29.0 → 29.8 tok/s` (`PASSKEY PASS`, 100% bit-exact)** with only `+0.52 s` load time.

## Kernel & Algorithm Reference

1. **INT8 NAX Matrix-Unit Prefill ([`q4_i8_prefill.metal`](m6_ane/q4_i8_prefill.metal)):**
   - **Activations (`i8_quant_f32` / `i8_quant_f16`):** Symmetric per-row, per-`NK=128` group quantization (`scale = max(|x|) / 127.0`, `q = rint(x * 127.0 / max)`).
   - **Weights:** Routed MoE (`moe_gu_i8_128_*`, `moe_down_i8_128_*` across `IQ2_XXS/XS/S`, `IQ3_XXS/S`, `IQ1_S/M`) dequantizes each 256-weight block directly into threadgroup `int8_t` using the block's analytical peak `moe_peak(b)`; dense projections (`i8_deq_w_*` + `i8_dense_128_0`) convert `Q5_K`/`Q4_K`/`IQ4_XS`/`Q8_0` to per-row/128-group `int8_t`; hyper-connections (`hc_i8_comb_*`, `hc_i8_down`, `hc_i8_up_mix`) consume the already-INT8 low-rank weights; router (`router_pf_nax`) runs FP32×FP16 `matmul2d` directly on NAX.
   - **Accumulation (`I8Acc<NT, 128>`):** Executes `mpp::tensor_ops::matmul2d` (`int8 × int8 → int32`) over `NK=128` slices and folds `int32` products into `float4` accumulators via `fma(c, sx * sw, f)` per 128-element group. Pre-checked `m4_i8_reserve` cleanly falls back to `group_size = 64` FP16 packed MoE under memory pressure (never `abort()`).
2. **Two-Stage 1-Bit Hadamard Output Head (`h1_*` in [`q4_dense_kernels.metal`](m6_ane/q4_dense_kernels.metal)):**
   - **Offline at Load (`~244 ms`, `65.6 MB`):** Applies a fixed random-sign Fast Walsh-Hadamard Transform (`d = 2048`) to every `Q5_K` `lm_head` row, storing 1-bit sign vectors (`h1_bits`, `256 B/row`) and per-row `(scale, bias)` metadata (`half2`).
   - **Stage 1 (`h1_rotate` + `h1_scan_1..8`):** Rotates each hidden state via FWHT, quantizes to 4-bit unsigned bit-planes (`0..15`), and scores all vocab rows via 4-plane `popcount(w_bits & x_plane[b]) << b` across `512` row blocks, keeping the top-2 rows per block (`1,024` shortlist candidates).
   - **Stage 2 (`h1_exact` + `h1_best` / `h1_best_draft`):** Re-evaluates all `1,024` candidates against the exact `Q5_K` weights to produce exact top-1 / top-2 logits and margin; `q4h_m4_hybrid_copy_logits_f32` lazily runs the full head when full-vocabulary logits are requested.
3. **GPU-Gated Early-Exit MTP (`Q4GatedEncoder` + `q4_mtp_gate`):**
   - Encodes all `max_drafts` MTP steps into a single `MTLCommandBuffer` using indirect threadgroup counts. After draft step `k`, `q4_mtp_gate` compares step `k`'s logit margin against `(min_margin, high_margin)` and zeros out step `k+1`'s indirect dispatch table on GPU when confidence drops, avoiding CPU round-trips and wasted draft steps.
4. **Exact-Row Verify & Deterministic Sparse QSA (`q4_vrow`, `hc_down_vrow`, `qsa_index_select_*_sorted`):**
   - `q4_vrow` and `hc_down_vrow` replace fixed 8-row `8×8` tile kernels with exact `2–4` row dot products when verify batch size `T ∈ {2, 3, 4}`.
   - `qsa_index_select_pf_sorted` / `qsa_index_select_dec_sorted` emit top-512 block indices in deterministic order (fixing run-to-run KL drift `0.001–0.006` past 2K), paired with a missing `m4_conc_barrier(enc)` fix after `idx.q_proj` in `m4_attend_qsa_cb`.

---

# M6 Optimization Study (branch `c-optimize`, from `qwen4-35B` `74bf502`)

32 GB M6 (12 GPU cores), macOS 27.3 26C5047e, experts resident, FP16 KV, greedy. 21 Dec 2026.
Generated text differs between runs, so compare decode by cycle time (ms), not only tok/s.

## Baseline and state

| | original | now | target |
|---|---|---|---|
| prefill 4K, tok/s | 1,198 - 1,231 | 1,782 - 1,848 | ~1,840 |
| prefill 16K, tok/s | 1,093 - 1,098 | 1,712 - 1,729 | ~1,640 |
| cycle, prose (`story`), ms | 34.2 | 24.1 - 24.8 | ~23 |
| cycle, code (`c11`), ms | 36 - 38 | 27.4 - 29.5 | ~24.5 |
| cycle after 4K prompt, ms | 41.8 | 33.8 | ~28 |
| cycle after 16K prompt, ms | 50.0 | 35.1 - 36.1 | ~33 |

Decode, warm runs, tok/s and mean cycle (`decode3.py`; the original numbers are from the same day, original paths and draft policy):

| prompt | as found, table on the USB SSD | original tok/s | now tok/s | gain over original | +50% | mean cycle, ms |
|---|---|---|---|---|---|---|
| prose (`story`) | 19 - 22 | 55.5 | 79.8 | +44% | 83 | 33.1 -> 21.4 |
| code (`c11`) | 24 - 28 | 97.2 | 129.0 | +33% | 146 | 35.5 -> 24.3 |
| math (`math`) | - | 119.6 | 156.6 | +31% | 179 | 36.3 -> 27.0 |

"Original" is the original code and draft policy with the n-gram table on the internal disk, same build and hour. An earlier run of it gave
105.0 on code. The first run after the experts were evicted from memory is far slower (4K prefill 675 tok/s, decode 24) in any build.

Where the rest is: the GPU is busy 97% of the cycle (0.7 ms idle). At 4 rows (`Q4H_PROFILE_40L=4`, ms): prefix 1.9, recurrent projections 5.4,
recurrence 1.0, sparse attention 2.5, hyper-connections 1.6, router 1.1, shared expert 1.3, experts 6.5; sum 21.1. The bytes alone need ~12.3 ms
at 158 GB/s; the best kernels here reach 125 - 145 GB/s, which would give a cycle of ~20.5 ms on code (an estimate).

Tok/s moves with the drafts that happen to be accepted (code: 3.0 - 3.9 tokens per cycle). With perfect draft stopping and today's verify
times code would reach ~150 tok/s, so its target also needs a faster verify.

Original runs at 651 / 754 / 941 tok/s prefill (memory pressure) are left out of the ranges; they are in the logs.
All rows have the n-gram (PLE) table on the internal disk. The app's default CLI expert cache (4,800 MiB, streaming)
gives 80 / 5 tok/s and is not used as a baseline.

## Kept

- **PLE table on the internal disk** (deployment, not engine). 128 random 16 KB pages: exFAT USB SSD ~60 ms at any
  thread count, internal ~1 ms. Lookup 42-102 -> 0.6 ms per cycle; code ~25 -> ~92, prose ~20 -> ~54 tok/s.
- **M5 Max prefill paths on the M6** (`nax_resident_opt`): the gate only matched "Max" / "Ultra". No FP16 weight cache
  (same speed, 2.8 GB less footprint).
- **Early-exit drafting** (`Q4H_MTP_EARLY`): the batched drafter always ran 7 steps. Draft 9.0 -> 5.2 ms (prose),
  9.1 -> 7.0 (code).
- **Two-stage output head** (`Q4H_HEAD1B`): a 1-bit copy of the Hadamard-rotated head (64 MB, built at load in 0.25 s)
  scores all rows against a 4-bit input, the best two rows of each of 512 blocks are rescored with the Q5_K weights.
  Head at 5 rows 2.68 -> 0.65 ms, draft step head 0.62 -> 0.16 ms (`bench_head1b.mm`). Same token as the full head at
  2,048 of 2,048 verifier positions (95% upper bound on the miss rate ~0.15%) and 1,639 of 1,640 draft positions. It is
  not a mathematical guarantee: a miss would pick the best shortlisted token. `q4h_m4_hybrid_copy_logits_f32` rebuilds
  the full scores on demand. Fewer dimensions, 1-bit inputs and low-rank heads miss far more.
- **Verify kernel layouts per weight format** (`Q4H_M6_LAYOUT`): dense projections 10.7 -> 9.9 ms.
- **Half-precision expert inputs** (`Q4H_MOE_GU_F16`): gate/up 5.07 -> 4.77 ms (`bench_moe_decode.mm`), same output.
- **Draft stop margins 1.4 / 3.0** (were 0.6 / 1.4): 7.55 against 7.78 ms per token, simulated on logged margins of five prompts
  (`draft_policy.py`). Rules on the chance that the whole chain is accepted are no better (7.55).
- **Draft loop stopped on the GPU** (`Q4H_MTP_GATE`): each step sets the next step's dispatch sizes to zero when its margin is too low.
  Prose 24.1 -> 23.2 ms per cycle.
- **8-bit copy of the draft input projection** (`Q4H_EH_Q8`): 16.8 -> 8.9 MB per step, ~0.1 ms per cycle.
- **Ordered block selection for sparse attention** (`Q4H_QSA_SORTED`) and a missing barrier after its query projection. The M5 Max sparse
  prefill path wrote its 512 blocks in the order the GPU threads finished, so logits past position 2,048 changed from run to run (KL 0.001 -
  0.006), which the original M6 path did not do. Now byte-identical over 3 launches, 2 texts, INT8 on and off; same speed. The barrier was
  missing at HEAD too. Quality against the original engine, 576 positions: loss -0.0109 +- 0.0088, KL 0.0183, same top token 96.2%
  (FP16 products: -0.0037 +- 0.0071, 0.0069, 97.4%).
- **INT8 prefill** (`Q4H_I8_PREFILL`, bits 1 experts, 2 dense, 4 hyper-connections, 8 FP16 router on the matrix units; default `3` at `T >= 2048` via `Q4H_I8_MIN_T`, keeping exact FP32 MoE router and FP16 mHC by default):
  INT8 activations per row and 128 inputs, weights decoded to INT8, INT32 sums. 4K 1,515 -> 1,581-1,603 (1), 1,733 (3), 1,769-1,789
  (7), 1,841-1,848 (15). Quality against the FP16 path, 576 positions of a manual, an article and C++:

  | path | loss change | KL | same top token |
  |---|---|---|---|
  | another FP16 path (noise floor) | +0.0056 +- 0.0051 | 0.0043 | 98.1% |
  | FP16 router (8) | -0.0003 +- 0.0074 | 0.0041 | 98.3% |
  | experts + dense (3) | -0.0029 +- 0.0067 | 0.0114 | 97.2% |
  | all (15) | -0.0006 +- 0.0090 | 0.0166 | 96.9% |

- **Split verify submission** (`Q4H_SPLIT_COMMIT`): layer 0 runs while the n-gram rows are read, layers are submitted in four parts.
  Prose 24.78 -> 24.17 ms per cycle, math unchanged. The n-gram input needs its own buffer: `buf_ple_emb` is `buf_gdn_out`.
- **Exact-row kernels** (`Q4H_VROW`): the 8x8 matrix kernels compute 8 rows whatever the batch. Plain dot products for 2 rows (all
  formats) and 3-4 rows (Q5_K, Q8_0): verify at 2 rows 18.47 -> 17.5 ms, 3 rows 19.8 -> 19.6 ms.
- **Exact-row hyper-connection down product** (`Q4H_HC_VROW`, 2 - 4 rows): alone 1.62 -> 1.18 ms at 2 rows, 1.47 -> 1.18 at 3, 1.48 -> 1.28 at 4;
  in the verify about -0.25, -0.35 and -0.07 ms. The up + mix half is faster with the 8x8 kernel.

Yardstick for verify work: `Q4H_PROFILE_SITES=1` prints `verify ms by rows`, repeatable to ~0.1 ms at 2-5 rows. Now 2=17.5, 3=19.6,
4=21.1, 5=22.6, 6=23.9, 7=25.0. Tok/s and the median cycle move with the accepted drafts and hide changes of this size.

Decode is not repeatable from run to run, with the original paths either: the first verify matches, draft margins differ in the third digit from
the second cycle on. Cause not found. Do not use decode text hashes as a check; compare prefill logits (`Q4H_PF_EVAL`) instead.

## Rejected

- One table of signed 4-weight vectors for the IQ2 experts instead of codebook + signs: same output, slower (gate/up 123 ->
  101 GB/s, down 124 -> 110). Computed sign parity: no change. Half-precision codebook for gate/up: -0.08 ms.
- Moving experts closer together: scattered pieces of the mapped GGUF already read at 155 GB/s, packed ones at 158.
- Half-precision multiply inputs (`Q4H_MMA_HALF_B=1`): verify unchanged or slower at every row count.
- Reading weights into the system cache beside small waves: a second read reaches 285 GB/s at 4 MB, but verify stayed within
  +-0.1 ms at five places, slower with all of them on. Code removed.
- 4-bit hyper-connection weights (`QWEN4_COMPACT_SMALL=1`): -1 to -2 ms per cycle, but loss +0.049 +- 0.020, KL 0.055.
- FP16 router weights for decode (`QWEN4_COMPACT_SMALL=2`): no measurable change.
- Matrix units for the verifier's dense products (8 rows): 73-101 GB/s against 104-123 for the 8x8 kernels, also with two alternating
  stages, 16-row tiles and staggered starts.
- Barriers are not the bottleneck: 1-2 us each, ~0.5 ms per verify. Reading and decoding alone runs at 125-149 GB/s,
  the 8-row multiply brings it down to 104-123.
- ANE streaming of the recurrent layers (`-pf_stream_0l 1`): 1,310 tok/s; with a 1,024 / 1,536-token GPU tail and packed
  tiles (`Q4H_MOE_PACK_MIN=1024`) 1,440 - 1,456, below GPU only (~1,500).
- GPU clock keep-alive: doubles the cycle (30 -> 58 ms); the verifier already keeps the GPU busy.
- Memory-mapped weights are not a bottleneck: mapped / shared / private all read at ~158 GB/s.
- Expert kernels with 4 or 8 rows per SIMD group: slower (5.4 / 5.8 ms against 4.8 ms).
- DFlash2 drafter: +1.9% over MTP5 on six prompts in the earlier paired test.

## Open

- One verify pass reads ~2.2 GB; the kernels run at 110-130 GB/s of 158. Hyper-connection matrices are 360 MB of BF16
  (~3.7 ms): INT8 would halve them, needs a KL check.
- The draft step takes ~0.7 ms for ~35 MB of weights (~0.22 ms at full bandwidth), 2-6 steps per cycle.
- Each rejected draft costs ~1.9 ms (row in the verify + draft step): stop on the estimated chance that the whole chain is accepted.
