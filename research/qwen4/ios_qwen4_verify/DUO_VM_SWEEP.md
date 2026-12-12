# Duo cache size, compression and output-head timing

**All 14 launches passed retrieval and returned the same 48-token hash, `32d08002dd963729`.** All used 4,500 ANE calls during prefill and 460 during ten verification cycles. Four passed 700 tok/s prefill. None passed 80 tok/s decode. [Per-launch measurements](DUO_VM_SWEEP.csv) include startup conditions, actual occupancy, the four residency checks, memory and task counters.

## Results

Pairs A and B are shown in order. Other columns are arithmetic means, including the mean of the two within-run medians for cycles 2–10. Raw decode change compares the paired task energy counter with 4,160 / 96. All runs timed the same number of tokens.

| Cache MiB | Seed | Seeded MiB | Prefill tok/s A / B | Decode tok/s A / B | SLRU % | MB/tok | Read ms | Raw decode change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,160 | 96 | 3,122 | 659.32 / 650.15 | 28.64 / 28.45 | 85.0 | 33.83 | 620 | +0.0% |
| 3,584 | 96 | 3,097 | 724.69 / 498.48 | 28.79 / 29.62 | 83.0 | 38.63 | 672 | +6.5% |
| 3,072 | 96 | 2,956 | 703.23 / 658.86 | 25.07 / 25.95 | 78.7 | 47.33 | 810 | +7.2% |
| 2,560 | 96 | 2,547 | 725.98 / 490.29 | 24.53 / 24.62 | 71.7 | 59.96 | 1000 | +14.3% |
| 4,160 | 48 | 1,802 | 697.85 / 656.22 | 26.31 / 25.56 | 77.9 | 49.11 | 852 | +1.1% |
| 4,160 | 64 | 2,402 | 727.42 / 496.23 | 29.39 / 29.73 | 81.8 | 41.23 | 725 | -1.4% |
| 4,160 | 72 | 2,678 | 665.25 / 656.11 | 28.91 / 28.45 | 82.8 | 38.23 | 683 | -3.3% |

| Cache / seed | Decode page-ins | Decode decomp. | Verify page-ins | Verify decomp. | Head wait ms | HeadWall ms | Cycle 1 ms | Later median ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,160 / 96 | 878 | 206,780 | 646 | 205,958 | 80 | 86 | 371 | 143 |
| 3,584 / 96 | 1,046 | 220,080 | 727 | 219,633 | 77 | 84 | 370 | 138 |
| 3,072 / 96 | 792 | 226,062 | 724 | 225,611 | 82 | 89 | 387 | 169 |
| 2,560 / 96 | 394 | 197,939 | 351 | 197,506 | 74 | 79 | 376 | 188 |
| 4,160 / 48 | 20 | 134,485 | 20 | 134,182 | 83 | 89 | 433 | 150 |
| 4,160 / 64 | 41 | 144,544 | 37 | 144,198 | 72 | 78 | 370 | 134 |
| 4,160 / 72 | 36 | 169,269 | 32 | 168,988 | 80 | 86 | 375 | 140 |

**Capacity.** At 3,584 MiB, peak footprint sampled at verification ends fell by 466 MiB on average. The pair decoded 2.3% faster than the control and used 6.5% more raw decode energy. At 2,560 MiB, one launch recorded zero page-ins during decode, yet took 1,909.4 ms with 197,715 decompressions and 1,002.7 ms of expert reads. Reducing capacity to this level made misses more expensive overall.

**Seeding.** At 4,160 MiB, seed 64 cut average decode decompressions by 30.1%, reduced CPU time per token from 19.26 to 15.44 ms and improved mean decode from 28.55 to 29.56 tok/s. It also raised read volume by 21.9%. Seed 72 had the lowest raw decode counter. Seed 48 cut decompressions further but increased first-cycle latency. No tested limit eliminated compression. The 64 pair included a thermally throttled 496.23 tok/s prefill, so the 12.7% drop in the combined raw counter needs a cooler repeat.

**Head.** All 56 residency snapshots reported 21,341 of 21,341 pages. Every head window had zero page-ins. The 14 launches averaged 78.1 ms of head waits out of 596.6 ms of verification waits. The first and final in-decode scans averaged 5.1 and 7.4 ms. These observations do not support repeated output-weight eviction as the dominant cause of delay on this build. The first launch after installation was slower despite similar decompressions and head time.

**Drafts.** The 38–41 draft steps per launch each have two host synchronization points. Average time spent submitting and waiting was 49.6 ms for routing and 45.4 ms for output, within 178.5 ms of draft time including catch-up. These intervals include actual accelerator work. Removing both waits entirely would still leave a large gap to 80 tok/s.

## Measurement

This experiment varies total expert cache size and the per-layer prefill seed limit independently. Each cold process runs the 17,847-token retrieval prompt with the signed Release chat engine, 32K context, compact drafts and a budget of 48 output tokens. Prefill predicts token one. Decode times the remaining 47, including the first verification cycle. A new process clears the app's expert cache, though iOS can retain file pages. No other changes to cache ranking or attention warmup are enabled.

Use bonded mode 2 before starting the process. Reuse only the verified mode-2 bundles. Set `Q4H_PROFILE_CYCLES=1`, `Q4H_DEBUG_MEM=1`, `Q4H_DUO_VM=1` and `Q4H_PREFILL_SEED` to the desired limit. Use the following launch arguments, substituting the cache size in MiB.

    -hybrid_full -max_ctx 32768 -moe_cache_mib 4160 -prompt prefill18k -n_gen 48 -runs 1 -long_prefill duoCompact -autoexit

Record the first launch after install separately. For seed 96 run two launches at each of 4160, 3584, 3072 and 2560 MiB. Restore 4160 MiB and run pairs with limits 48, 64 and 72. Start the next trial in each pair as soon as iOS reports fair or nominal thermal state. Allow at least 155 seconds of cooldown between pairs. The order is fixed and temperature can change during a run. The small sample and shared file cache limit causal comparisons.

From this directory, supply the 14 individual console logs to the analyzer. It checks retrieval, hash, actual committed tokens, ANE calls, NAX and Accelerate paths, per-cycle timings and monotonic VM counters. The sweep check requires two different logs per configuration.

    python3 -B analyze_duo_vm.py --require-sweep "$LOGS"/vm19_{full,mid,low,min,s48,s64,s72}{a,b}.log > DUO_VM_SWEEP.csv
    python3 -B analyze_duo_vm.py --require-sweep --cycles "$LOGS"/vm19_{full,mid,low,min,s48,s64,s72}{a,b}.log > cycles.csv
    python3 -B verify_duo_benchmark.py --require-target "$LOGS"/vm19_{full,mid,low,min,s48,s64,s72}{a,b}.log

## How to read the counters

- Entry page-ins are cumulative through the beginning of prefill. Decode deltas cover the full generation loop. Verification deltas sum the individual verification intervals. Head intervals are nested inside verification. Draft intervals exclude catch-up after verification. Adding all columns would double-count events.
- The VM counters cover the whole app. A page can contribute more than once. Multiplying events by the page size gives an equivalent volume. It cannot identify individual allocations, the thread that waited or the duration of a fault. Subtracting summed GPU execution times on timeout buffers from host waits cannot isolate kernel time.
- The Q5_K output matrix spans 248,320 rows × 8 blocks × 176 bytes, or 333.44 MiB. The engine registers it as a dense view. The usual dense warmup already touches that view every 16 KiB. A second head-only warmup would repeat this work. Four mincore samples inspect the actual 21,341 pages covering the matrix, before and after warmup, just before the first verification head and at decode end. They cannot exclude changes between samples.
- Head wait is the sum of waits for the head command buffers. These buffers can queue behind earlier work. HeadWall is reconstructed from a rounded per-cycle wall-time mean. The first head scan is included in cycle one and the final scan in overall decode. Throughput includes both. The median of later cycles describes the same cold turn. A follow-up turn requires a retained conversation.
- Read MB are logical requested bytes. I/O intervals include read scheduling and can overlap GPU work. Raw iOS task energy counters are useful for comparisons on the same connected phone. They are uncalibrated and cannot establish battery life or joules per token.

## First launch after installation

The separate 4,160 MiB / 96 launch had **105,679** page-ins before prefill. Dense warmup took 169.6 ms. Prefill ran at 697.95 tok/s and decode at 17.20 tok/s. Decode added 1,299 page-ins and 205,290 decompressions. Verification accounted for 872 and 204,900 respectively. All four output-head samples were fully resident. Head intervals registered zero page-ins and 82 decompressions. The head accounted for **71.51 of 1,497.21 ms** of verification waits. The first cycle took 361.80 ms and cycles 2–10 had a median of 215.32 ms.

## Interpreting the earlier runs

The [warmup trial](DUO_BENCHMARK.md#attention-cache-warmup-and-metal-timeouts) had 74,307 decompressions in the first verification alone. The [router comparison](DUO_BENCHMARK.md#router-measurements-on-duo) reported cumulative page-ins at prefill entry. The fastest combined run spent 492.66 ms in verification waits across all layers. The largest single wait per cycle does not give the sum of waits for that layer.

That run requested about 1.464 GB for 47 decode tokens. At a hypothetical 3 GB/s, transferring that many bytes takes 488 ms. This corresponds to about 96 tokens/s for reads alone. An 80 tok/s budget leaves about 100 ms for all non-overlapped work under those assumptions. Measured expert read intervals totaled 546 ms and decode took 1,398.3 ms. Neither the logical byte count nor these timers establish a physical throughput ceiling. More cache hits and less non-overlapped work both matter.

## Eviction experiment

An additional `Q4H_DROP_EVICTED=1` trial used 4,160 MiB and seed 96. After pinning active experts, the engine issues MADV_FREE only for whole pages inside occupied victim slots, before overwriting their weights. Each shared boundary page stays intact. The option defaults to off. Use `--require-discard` to check the advisory calls and exclude runs with failures. Successful advice cannot prove that iOS reclaimed a page.

The phone accepted 405 calls covering 360.9 MiB in 23.41 ms. The run reached 615.82 prefill and 27.88 decode tok/s with the correct hash. The phone went from fair to serious. These timings give no reason to enable the option by default.
