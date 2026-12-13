# Pinning the seeded expert cache on Duo

**December 12, 2026 · A20 Pro · Qwen4-35B-A3B · development build 0.1.3 (1) plus an opt-in switch**

Targets for this round are 100 tok/s decode and 1,000 tok/s prefill. Neither is met. Cold decode on the 17,847-token retrieval prompt now repeats at about 50 tok/s, up from a 33.74 median. Prefill averaged 742 tok/s over the last eight launches, with a best of 752.05.

## What was wrong

At the start of decode about 3.5 GB of the expert cache was held by the iOS memory compressor. The cache is seeded layer by layer during the last prefill pass and then sits untouched for up to twelve seconds while prefill continues, so the system compresses it. A cache hit during verification then needs its pages decompressed while the GPU waits. In the first launch of this round 1.8 s of a 3.7 s decode was spent blocked before GPU work began.

## The change

`Q4H_LOCK_SLAB` is a bit mask, off by default.

| Bit | Pins | Result |
| ---: | --- | --- |
| 1 | Seeded expert slots, as each layer is written | Keep. Removes the stall. |
| 2 | The whole cache after prefill scratch is released | No better than bit 1 and pins more. |
| 4 | File-backed dense weights | Drop. iOS refused part of the lock and the stall returned. |
| 8 | Used attention key and value rows | No gain, about 390 MiB more footprint. |
| 16 | Cache slots as they fill during decode, under a byte cap | Keep for chat. Removes slow launches on a short prompt. |

The cache is unpinned at the start of the next prefill and at the start of the memory-pressure trim. The trim path has not been exercised on a phone.

## Results

All launches use the reference arguments at 32K context and a 48-token answer, and every launch that decoded returned hash `32d08002dd963729`. The [full table](DUO_LOCK_SLAB.tsv) has every launch, including cycle times, memory and task counters.

| Pinning | Thermal | Launches | Prefill tok/s | Cold decode tok/s | Wait before GPU ms |
| --- | --- | ---: | --- | --- | --- |
| Off | fair to serious | 2 | 688.87, 467.18 | 12.60, 23.48 | 1,809, 538 |
| Seeds | fair to serious | 2 | 639.13, 474.11 | 43.98, 41.42 | 25, 15 |
| Seeds, external cooling | nominal to fair | 5 | 709.12, 697.42, 703.66, 696.03, 712.49 | 48.42, 47.88, 50.12, 50.59, 49.56 | 16–20 |
| Seeds + attention rows, cooling | nominal | 4 | 706.72, 693.97, 705.90, 628.70 | 50.50, 48.67, 51.25, 48.47 | 0–8 |
| Seeds + on fill (mask 17), cooling | nominal | 2 | 736.55, 752.05 | 50.37, 50.77 | 15, 16 |
| Seeds + dense weights, cooling | nominal to fair | 2 | 648.02, 690.51 | 18.48, 19.90 | 1,363, 1,242 |

The raw decode task energy counter does not show a clear saving. The two unpinned launches read 2.29 and 0.89 ×10⁹, and the seeds-pinned launches read 1.10–1.30 ×10⁹. The lower unpinned reading came from a launch at serious thermal state. The counter is uncalibrated and the phone was on power.

There is no unpinned control with external cooling, so the cooled rows show repeatability, not the size of the gain at equal temperature. One pinned launch with concurrent reads and chained GPU submissions still stalled in its first cycle (19.93 tok/s) with no lock failure; its pair reached 47.63.

## How much can be pinned

Pinning 3,350 MiB of seeds succeeded on every launch. Adding 1,741 MiB of dense weights made the lock fail on two cache layers (error 60) at about 4.9 GB pinned. The app was not terminated in any launch. Tests ran with the app in the foreground and nothing else active, so behaviour with other apps resident or after backgrounding is untested.

## Waiting on the GPU: spin against power

During decode the host spins for up to 1,500 µs before sleeping on each GPU wait. With mask 17 and a 3,600 MiB cap, two launches per setting on the retrieval prompt:

| Wait | Prefill tok/s | Cold decode tok/s | Interrupt wakeups in decode | Raw decode counter ×10⁻⁹ |
| --- | --- | --- | --- | --- |
| 1,500 µs spin (default) | 744.11, 705.98 | 49.65, 49.43 | 34,830, 35,100 | 1.25, 1.29 |
| 500 µs spin | 703.66, 738.01 | 46.33, 49.46 | 15,328, 15,574 | 1.26, 1.25 |
| No spin | 738.93, 709.47 | 49.26, 48.12 | 22, 27 | 1.18, 1.21 |
| Event wait | 736.32, 625.39 | 49.92, 10.64 | 50, 910 | 1.21, 2.32 |

Removing the spin lowered the raw decode counter by about 6% and decode speed by about 1.7%, which is within the spread between launches. The counter is uncalibrated.

The 10.64 launch is a pinning failure, not a wait-mode effect. Three seed layers were refused during prefill (error 35), 559 MiB of the cache was compressed when decode began, and pin-on-fill then spent 1.57 s on 22 refused locks in the first cycle. The build now stops trying after two refusals until the next long prefill. The limit on pinned memory depends on what else the phone is holding and was lower on this launch than on the eighteen before it.

Eight further launches on the build with the back-off alternated no spin and the default spin. None stalled. Two had two refused locks each and decoded normally.

| Wait | Launches | Prefill tok/s, mean (range) | Cold decode tok/s, mean (range) | Raw decode counter ×10⁻⁹, mean |
| --- | ---: | --- | --- | ---: |
| No spin | 4 | 741.74 (727.91–749.76) | 50.05 (49.66–50.57) | 1.146 |
| 1,500 µs spin | 4 | 742.96 (731.10–751.69) | 50.25 (49.29–50.92) | 1.243 |

Over these four pairs, removing the spin lowered the counter by 7.8% for 0.4% less decode speed.

## Cache size and draft count

Eleven-draft verification needs 96 slots per layer and stops with an error below about 4,160 MiB. With seven drafts and seeds pinned:

| Cache MiB | Prefill tok/s | Cold decode tok/s | Footprint at end MiB | Raw decode counter ×10⁻⁹ |
| ---: | ---: | ---: | ---: | ---: |
| 4,160 | 678.10 | 45.54 | 4,720 | 1.53 |
| 3,584 | 670.11 | 43.61 | 4,386 | 1.08 |
| 3,584, attention rows also pinned | 700.17 | 45.98 | 4,776 | 1.45 |

One launch each. A 4,672 MiB cache with the whole cache pinned reached 725.05 and 40.08 and ended at a 5,507 MiB footprint.

## A longer, less predictable reply

A 62-token code prompt with a 256-token reply does not seed the cache from a long prefill, so bit 1 pins nothing there. Bit 16 pins cache slots as they fill during decode, an equal share of every layer up to `Q4H_LOCK_CAP_MIB` (default 3,600). All rows use five drafts, a 4,160 MiB cache and a cold reply followed by a warm repeat in the same process.

| Pinning | Launches | Cold tok/s | Warm tok/s |
| --- | ---: | --- | --- |
| Off | 5 | 8.09, 33.71, 34.23, 37.02, 40.39 | 18.40, 37.32, 25.60, 39.97, 42.10 |
| On fill, 3,600 MiB cap | 2 | 36.68, 38.04 | 41.54, 41.75 |
| On fill, 4,200 MiB cap | 2 | 36.98, 39.63 | 42.23, 40.45 |

Pinning does not raise the best case. It removes the slow launches: warm replies stayed between 40.45 and 42.23 tok/s. Unpinned launches were slower when more of the cache was compressed during the reply, except the 8.09 launch, whose cause is not identified. The raw decode counter was similar in both groups.

In three of the four pinned launches the warm repeat failed to pin two to four layers (error 60) after the build released and re-took every pin at the start of the repeat. The failures show the limit moves between about 3.3 and 4.2 GB, so the cap should stay at or below 3,600 MiB. The current build keeps pins across short follow-up turns and releases them only for a prompt of 512 tokens or more. With mask 17 it ran three replies in one process at 33.26 cold and 41.14 and 40.94 warm with no lock failure.

With seven and eleven drafts on this prompt, cold decode was 34.28 and 35.16 tok/s with 61.8% and 50.0% of drafts accepted, against 63.8% with five. Outputs differed between launches, as in earlier builds. Cycles with almost no reads took about 56 ms, which caps this kind of text near 60 tok/s at 3.5 tokens per cycle.

## Where prefill time goes

With `Q4H_PROFILE_SITES=1` the engine records the GPU interval of every command buffer. On one launch at 695.19 tok/s (25.67 s), 812 buffers covered 22.85 s of GPU time with almost no overlap between them (23.08 s summed), inside a 25.13 s span. The GPU is busy about 90% of prefill.

| Stage | GPU s |
| --- | ---: |
| Attention layers, ten layers run one whole pass at a time | 8.4 |
| Routed experts | 5.7 |
| Other expert buffers | 4.6 |
| After each recurrent layer: residual, hyper-connection mix, router | 2.8 |
| Key and value projections | 1.0 |

The thirty recurrent layers take about 410 ms each and are paced by the ANE, which waits on the GPU for only about 1.3 s in total. During the ten attention layers the GPU works alone for about 9.8 s while the ANE is idle.

Two consequences follow. Letting the ANE overlap the attention layers can recover at most the 2.3–2.8 s the GPU is idle, a ceiling near 780 tok/s on this launch. Reaching 1,000 tok/s (17.85 s) needs the GPU to do at least 5 s less work as well, by faster kernels or by moving work to the CPU or ANE.

Two existing kernel options were retested under the stable conditions. The 64-key attention normalisation ran at 735.61, 749.57 and 746.20 tok/s against an eight-launch baseline mean of 742, and it changes the first-token scores (22.94 against 22.48 for the top token). Half-precision expert lookup tables ran at 635.97 and 697.46. Neither is a gain. Two baseline launches in that sweep were slow (682.84, 663.33) and one of them stalled in decode after two refused locks.

## Second long prefill in one process

A second 17,847-token prefill in the same process runs in a reduced-memory mode that borrows cache memory as scratch and then returns that range to the kernel. With pinning on, the app was terminated with signal 5 at the end of that prefill. With pinning off it completed. The build now pins nothing during or after a prefill that borrows cache memory, until the next long prefill that does not borrow. After the fix the two-reply launch completed with the reference hash on both replies.

That second prefill is slow with or without pinning (340.44 and 352.32 tok/s) and its decode stalls (10.78 and 17.55 tok/s). This path predates the pinning work.

## Tally and limits

- Cooled, unpinned control: 701.63 tok/s prefill and 19.60 tok/s cold decode.
- With mask 17, 4 of 28 launches had a slow cold decode (10.64, 9.76, 28.54, 27.32 tok/s). Three of the four logged refused locks; the launch at 28.54 was not checked.
- In a normal cold decode (936 ms for 47 tokens) about 390 ms is expert reads from flash, 1.45 GB over five cycles. The last two cycles take about 113 ms for 7–8 tokens, of which 35 ms is reads.
- In the recurrent layers the ANE (12.5 s) and the GPU (about 10.8 s) are both close to busy for the whole phase. Summed over prefill, the two units do about 35 s of work in 25.7 s, so even perfect overlap and balance would only just reach 17.85 s. 1,000 tok/s needs less work per token, not only better scheduling.

## Cold decode reads

Existing seeding and miss-handling options, one launch each with mask 17 and no spin. None changes the read volume or the hit rate.

| Option | Prefill tok/s | Cold decode tok/s | Reads per cycle MB | Cache hits |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 700.06 | 45.39 | 286.0 | 83.9% |
| Seed lookahead 8 | 746.13 | 48.91 | 288.7 | 83.8% |
| Seed lookahead 24 | 752.49 | 50.00 | 287.4 | 83.8% |
| Parallel demand reads | 737.49 | 47.66 | 287.6 | 83.8% |
| Vacant-slot staging | 750.90 | 49.07 | 289.8 | 83.7% |
| 4,672 MiB cache | 699.34 | 44.10 | 276.3 | 84.6% |
| 4,672 MiB cache, seed limit 110 | 622.63 | 3.08 | 278.9 | 84.5% |

`--retain-tail 1` and `--hit-pages 4` did not produce a log in this combination. A larger cache raises hits by under one point, leaves about 1.0 GB available, and one of its two launches collapsed to 3.08 tok/s. The misses are experts that the last prompt tokens did not use, so more slots do not catch them.

## M6 schedule switches on the phone

The two M6 prefill changes that do not depend on resident experts already exist here as switches. One launch each unless noted, mask 17, no spin. First-token scores are identical in every launch.

| Switches | Prefill tok/s | Cold decode tok/s |
| --- | --- | --- |
| None | 741.03 | 50.55 |
| `Q4H_HC_WIDE=1` | 670.80 | 36.05 |
| `Q4H_HC_FUSE=1` | 739.95 | 49.74 |
| Both, two launches | 752.09, 751.99 | 50.62, 50.58 |

Both together are 1.3% above the eight-launch baseline mean of 742 and inside the range baselines have reached (752.49). The wide-only launch was slow in both phases and was not repeated.

## The 120-second prefill

One launch took 119.6 s for prefill (149.16 tok/s) with only about 22 s inside the timed stages. Its log shows the cause. Setting up the one ANE decode layer failed at startup with `Foundation._GenericObjCError error 0`, although the chunk itself had loaded from cache in under a second. The app's recovery then deleted the whole Core AI cache (775 logged entries plus `deleteAll`). Every one of the ten long-prefill chunks was recompiled during prefill at about 10.4 s each, 18:45:38 to 18:47:14.

Recovery now proceeds in steps: retry the setup without deleting anything, then delete and recompile only the decode chunks that failed, and clear the whole cache only if that also fails. `Q4H_FAKE_SETUP_FAILS=N` makes the first N setups fail for testing.

| Injected failures | Recovery taken | Ready s | Prefill tok/s | Cold decode tok/s |
| ---: | --- | ---: | ---: | ---: |
| 1 | Retry, cache kept | 1.79 | 781.40 | 48.15 |
| 2 | Decode chunk recompiled, other entries kept | 1.51 | 692.82 | 49.51 |

Both returned the reference hash and no prefill chunk was recompiled. The original failure was not reproduced, so its trigger is unknown. It followed a launch under heavy memory pressure (3.08 tok/s, 4,672 MiB cache) and about 45 minutes of idle time. If the system has really discarded the compiled programs for the prefill chunks, each of those still recompiles once, about 10 s per chunk, through the existing per-chunk path.

## Reproduce

From `research/qwen4/expert_prefetch`, with the phone identifier in `DEVICE`:

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
Q4H_EXTRA_ENV='{"Q4H_LOCK_SLAB":"1"}' python3 benchmark.py @duo013.args local/pinned.log --device "$DEVICE" --passes
```

`Q4H_CACHE_MIB`, `Q4H_N_GEN`, `Q4H_RUNS` and `Q4H_PROMPT` override the cache size, reply length, repeat count and prompt. The strict verifier accepts only the defaults. `Q4H_PROFILE_SITES=1` in the extra environment prints the prefill GPU breakdown.
