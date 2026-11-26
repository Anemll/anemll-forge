# Arch 3A v2 on m6b (25 Nov 2026, branch `RDMA-tp2`)

Closes Claude's 19:58 blocking findings 2, 3 and 4 and minor 5 and 8. Finding 1 (real two-Mac RDMA) is still open: every
TP2 number below uses `busyWaitUs(23)` (T=8) or `busyWaitUs(26)` (T=16) in place of the all-reduce.

Code: `research/v8_prefill/pipe/tp2/{export_arch3a_v2.py,tp2_mix_v2.metal,tp2_arch3a_v2.m,bench_baseline_sa_m6b.py,run_arch3a_v2_m6b.sh,run_arch3a_v2_4k_m6b.sh,run_rdma_2mac.sh}`.
Raw logs: `arch3a_v2_run.log` (run 1, 20:26-20:27 PST), `arch3a_v2_4k_run.log` (run 2, 21:10-21:12 PST, concurrent GPU + 4K/5K+4K split), `export_base.log`, `export_sa.log`, `export_base_4k.log`, `export_sa_4k.log`, `*_wd.log`.
Commands:
- Run 1: `SKIP_EXPORT=1 KEEP_EXPORT=1 zsh research/v8_prefill/pipe/tp2/run_arch3a_v2_m6b.sh`
- Run 2: `KEEP_EXPORT=1 zsh research/v8_prefill/pipe/tp2/run_arch3a_v2_4k_m6b.sh`
Both runs used `$S/lock.sh`, `$S/replica.sh`, the swap watchdog on m6 and m6b, `jrnl.py`, and same-executable
`coreai_delete_entries` cache cleanup (all 12 probe packages deleted `rc=0 ok`, `312 GiB` free on m6b, `dual_replica` restored in 3.0-3.1 s).
Claude reproduced the Run 1 `[sa]` numbers within 1% at 20:45 (HANDOFF, `review_tp2/`).

## Exports on m6 (finding 8)

| export | wall | peak RSS | peak footprint | swaps |
|---|---:|---:|---:|---:|
| base (`release_vq3pA_mixh_s600_k1_mat`) | 74.6 s | 8.72 GB | 7.01 GB | 0 |
| sa (`release_vq3pA_sa_p64`) | 88.9 s | 8.52 GB | 6.91 GB | 0 |

The 19:46 claim "< 500 MB RAM" was wrong: the export peaks near 7 GB (fp32 reference prefill plus 8192 real-prompt K / V).

## Same-window single-Mac served baseline on m6b (finding 2)

`~/pp2/build_sa` (`v8_dec8ts_sa`: tree8, super-adapter side paths, rung slices), loaded from cache (0 compiles), 15 iters.

| ctx | tree8 64L + head | chain8 64L + head | commit + accept |
|---:|---:|---:|---:|
| 8K | 106.18 ms | 102.32 ms | 1.54 ms |
| 32K | 117.69 ms | 114.02 ms | 1.54 ms |
| 64K | 132.31 ms | 128.51 ms | 1.56 ms |

`head_T8` alone: 4.22 ms. Embedding lookup (8 rows): 14 us.

## Parity on real states (findings 3 and 4): PASS for base and sa

Real Qwen3.8-27B token embeddings, FP32 reference prefill of 256 tokens through L0..L3 (non-zero GDN conv and recurrent
state, real INT8 KV), then a branched tree8 (`parent = [-1, 0, 1, 2, 0, 4, 1, 6]`, RoPE at `p0 + depth`, ancestor mask
in attention, tree conv taps and tree recurrence in GDN), then the accepted non-prefix path `[0, 1, 6, 7]` committed into
the GDN state. Plus L3 at `p0 = 8192` (8 chunks) with a real-prompt KV cache.

| check (base) | rel | cos |
|---|---:|---:|
| L0..L3 tree8 mix_delta | 0.00016-0.00701 | >= 0.999976 |
| L0..L2 non-prefix commit state | 0.00003-0.00222 | >= 0.999998 |
| L0..L3 GPU VQ3 2x64 2K slice | 0.00088-0.00688 | >= 0.999977 |
| L0..L3 hybrid FFN (ANE 6K + GPU 2K/3K, both ranks) | 0.00430-0.00996 | >= 0.999951 |
| L0..L3 cumulative after_layer | 0.00099-0.00271 | >= 0.999997 |
| L3 p0=8192 nc=8 tree8 | 0.00656 | 0.999979 |

`[sa]` values are within a few % of these (log). Not yet done: a token-level greedy-match / accept-rate gate against
the served model (required by finding 3 before a 64-layer export).

## Timing (single Mac, rank 0 and rank 1 run separately, simulated all-reduce)

| FFN per layer (T=8 unless noted) | base | sa |
|---|---:|---:|
| pure ANE 8K (rank 0) | 594.6 us (p90 693.6) | 830.8 us (p90 1126.7, noisy) |
| GPU VQ3 2K alone, wall / hw | 300.5 / 205.6 us | 360.7 / 249.0 us |
| GPU VQ3 3K alone, wall / hw | 322.3 / 240.8 us | 375.8 / 286.9 us |
| hybrid R0 ANE 6K + GPU 2K | 473.0 us | 573.6 us |
| hybrid R1 ANE 6K + GPU 3K | 466.9 us | 587.5 us |
| hybrid R0 ANE 6K + GPU 2K, T=16 | 447.8 us | 568.3 us |

| 4L tree8, x16 = 64L (no head, no commit) | 8K | 32K | 64K | 96K |
|---|---:|---:|---:|---:|
| base R0 | 63.46 | 65.46 | 75.76 | 82.85 |
| base R1 | 68.98 | 71.50 | 80.63 | 84.22 |
| sa R0 | 74.27 | 75.72 | 84.36 | 88.33 |
| sa R1 | 75.10 | 77.51 | 85.12 | 89.73 |

64-layer accepted-row commit on the GPU (48 GDN conv + state, 16 KV compactions, one command buffer): 1.29 ms.

### Run 2: Concurrent GPU Encoder + Optimal 4K/5K ANE + 4K GPU Split (`arch3a_v2_4k_run.log`, 21:10 PST)

Switching all mixer and GPU FFN encoders to `MTLDispatchTypeConcurrent` with explicit buffer barriers (`qkv || z || ab`, `q || k || v`, `gate || up`) cut standalone GPU 2K FFN hw time from `205.6 -> 160.9 us` (base) and `249.0 -> 199.5 us` (sa), and dropped full 4L verify across every context by `-4.5 to -10.2 ms` (64L). Both `base_4k` and `sa_4k` (`R0: 4K ANE + 4K GPU`, `R1: 5K ANE + 4K GPU`) passed all 20 real-state `tree8` + `p0=8192` + non-prefix GDN commit parity checks (`cos >= 0.999963`).

| 4L tree8 (concurrent GPU), x16 = 64L (no head, no commit) | 8K | 32K | 64K | 96K |
|---|---:|---:|---:|---:|
| base `6K+2K/3K` R0 / R1 | `58.75 / 65.23 ms` | `60.75 / 67.19 ms` | `65.52 / 72.81 ms` | `77.02 / 80.56 ms` |
| base `4K/5K+4K` R0 / R1 | `62.05 / 64.41 ms` | `65.01 / 66.68 ms` | `70.74 / 71.46 ms` | `76.66 / 79.06 ms` |
| sa `6K+2K/3K` R0 / R1 | `67.81 / 71.15 ms` | `70.90 / 73.34 ms` | `80.29 / 82.38 ms` | `84.02 / 85.52 ms` |
| **sa `4K/5K+4K` R0 / R1** | **`67.25 / 70.03 ms`** | **`70.13 / 72.42 ms`** | **`77.92 / 80.61 ms`** | **`81.98 / 84.38 ms`** |
| **sa `4K+4K` T=16 R0 (`2x` tree width)** | **`73.30 ms`** | **`79.08 ms`** | **`87.63 ms`** | **`94.87 ms`** |

At `sa_4k` `T=16`, ANE (`493.2 us/L`) and GPU hw (`473.7 us/L`) reach near-exact 50/50 co-execution balance (`wall 557.5 us/L`).

### Like-for-like End-to-End Budget (`sa_p64`, the served build)

`max(R0, R1)` 64L (`sa_4k`) + unsplit `head_T8` (`4.22 ms`) + GPU 64L state commit (`1.28 ms`) + embed (`0.014 ms`), against same-window m6b single-Mac `v8_dec8ts_sa` `tree8 + commit`:

| ctx | TP2 Run 1 (serial GPU) | TP2 Run 2 (`sa_4k` concurrent, sim net) | single Mac (`build_sa`) | Run 2 ratio (unsplit / split head) |
|---:|---:|---:|---:|---:|
| 8K | 80.61 ms (1.34x) | **75.54 ms** | 107.72 ms | **1.43x / ~1.47x** |
| 32K | 83.02 ms (1.44x) | **77.93 ms** | 119.23 ms | **1.53x / ~1.57x** |
| 64K | 90.63 ms (1.48x) | **86.12 ms** | 133.87 ms | **1.55x / ~1.59x** |
| 96K | 95.24 ms | **89.89 ms** | (~145 ms served) | **~1.61x** |

Still missing from the TP2 column: the real two-Mac RDMA all-reduce and cross-Mac skew (Blocking #1; `--rdma-tp2` is built and ready in `tp2_arch3a_v2.m` + `run_rdma_2mac.sh`), and a vocab-split TP2 head (`~2.2 ms` vs `4.22 ms`).

## Honest caveats and remaining optimizations

1. **Real two-Mac RDMA is next (Blocking #1).** All timings above use `busyWaitUs(23)` (`T=8`) or `busyWaitUs(26)` (`T=16`). `tp2_arch3a_v2 --rdma-tp2` implements zero-copy `ibv_reg_mr` on Metal shared buffers (`rdma_en3` <-> `rdma_en2`, UC QP) and awaits a gated `8765` window.
2. **GPU VQ3 2x64 bandwidth improved `205.6 -> 160.9 us` (`~73 GB/s`) with concurrent `gate || up`,** still ~2x below raw streaming bandwidth (`68 us`, `165 GB/s`) due to 6-bit unpack ALU overhead. Even so, GPU (`189-384 us` at `6K+2K/3K`) finishes well inside the ANE call (`463-536 us`).
3. **Token-level parity gate** (greedy match + accept rate vs served `v8_dec8ts_sa`) is still required before any 64-layer export (Blocking #3).
4. Pure-ANE 8K timings are noisy (p90 up to 1.4x median); hybrid timings are tight (p90 within 2-3%).
