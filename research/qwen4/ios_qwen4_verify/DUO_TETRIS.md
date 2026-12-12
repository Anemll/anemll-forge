# Duo shared experts and chat streaming

December 12, 2026 · [Per-reply measurements](DUO_TETRIS.csv) · [Separate 18 Pro Max tests](TETRIS_012_VS_013.md)

## Why was Max slower?

In the [matched 48-token test](#same-answer-on-max-and-duo), Max spent longer inside the CoreAI submission path and waiting on Metal. Only 4.3 ms separated the mean expert read times across an entire warm ANE reply. Changing the shared experts to GPU narrowed the mean decode gap from 283 to 124 ms. The remaining difference and the [earlier 0.1.2 gap](#did-the-max-gap-start-in-013) rule out a single 0.1.3 setting as the full explanation. The exact cause remains open because the OS and app builds differed.

For a fresh 0.1.3 chat, **Engine Settings → Decode shared experts** starts at **ANE when available**. GPU requires a saved preference on supported hardware. Selecting GPU leaves six recurrent layers and eligible long-prompt work on ANE. The CLI can independently override either choice with `-ane_shexp`.

## Was 0.1.2 faster with shared experts on ANE?

Warm decode on the Duo averaged **51.30 tok/s on ANE and 49.56 on GPU**. That small lead changed direction between launches. From Send through the last token, GPU finished slightly sooner on average. The first ANE launch generated a different answer and required fewer verification cycles. These runs do not establish an ANE advantage for equivalent work.

| 0.1.2 setting | Cold tok/s | Warm tok/s | Warm cycles | Warm seconds including prefill |
| --- | ---: | ---: | ---: | ---: |
| ANE, first launch | 39.26 | 54.07 / 56.33 | 25 / 25 | 3.224 / 2.830 |
| GPU, first launch | 37.40 | 49.06 / 50.71 | 28 / 28 | 3.201 / 3.093 |
| GPU, second launch | 36.65 | 47.90 / 50.58 | 29 / 28 | 3.256 / 3.109 |
| ANE, second launch | 33.31 | 47.48 / 47.31 | 25 / 28 | 3.564 / 3.441 |

The four warm ANE replies averaged 25.75 verification cycles and 14.50 MB of logical expert reads per decoded token. GPU averaged 28.25 cycles and 16.96 MB per token. The one warm ANE answer matching the GPU fingerprint reached 47.31 tok/s. Even runs with the same text can use different proposal batches.

### Shorter output check

The same chat prompt with a 48-token output limit yielded the following rates on 0.1.2. The first two pairs matched in text fingerprint, committed count and number of verification cycles. The second warm pair produced different answers. Each backend had one launch, GPU first.

| Run | ANE tok/s | GPU tok/s | ANE / GPU cycles | Same text fingerprint |
| --- | ---: | ---: | ---: | --- |
| Cold | 25.11 | 26.11 | 14 / 14 | Yes |
| First warm | 46.71 | 50.07 | 11 / 11 | Yes |
| Second warm | 46.61 | 42.74 | 11 / 14 | No |

## Same answer on Max and Duo

The [48-token CLI trial](TETRIS_48_DEVICES.csv) isolates timing more closely than chat. Both phones produced `3248d39f8c1cc3ea` on all twelve replies. On ANE, both warm replies on both phones accepted all 38 drafts in nine cycles. Each warm reply made 360 shared-expert and 54 recurrent ANE calls. Expert-cache hits exceeded 99%. The numbers below average two warm replies per setting.

| Phone and shared experts | Decode tok/s | Decode ms | ANE host ms | Shared join ms | Metal host wait ms | Expert reads ms | CPU ms/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 18 Pro Max, ANE | 48.73 | 964.5 | 390.9 | 292.1 | 430.6 | 30.5 | 10.82 |
| Duo, ANE | 69.00 | 681.8 | 212.9 | 142.1 | 345.2 | 26.2 | 5.27 |
| 18 Pro Max, GPU | 61.35 | 768.1 | 122.6 | — | 504.9 | 43.6 | 5.46 |
| Duo, GPU | 72.99 | 644.0 | 78.6 | — | 451.7 | 21.6 | 3.77 |

The Max took 282.7 ms longer with shared experts on ANE. The largest difference was in waiting for the shared expert to complete, up 150.0 ms. This is included in the ANE host column. Intervals can overlap. Shared-expert dispatch was similar at 2.49 vs 2.63 ms. The synchronous CoreAI encode interval, which includes binding setup, was 326.4 vs 158.3 ms. These are host measurements and cannot establish the speed of the ANE hardware. On GPU one Max reply took eight cycles. All other warm GPU replies took nine. Moving the shared experts to GPU reduced the raw decode task counter by 52.2% on Max and 26.5% on Duo in these short repeats. This counter does not measure battery drain.

This used the 59-token historical prompt with `-n_gen 48 -runs 3`, 16K context, 4,544 MiB cache, MTP5, thinking off, `Q4H_PROFILE_CYCLES=1` and `Q4H_PROFILE_SH=1`. The Max measurements came from the [earlier optimized build](DUO_BENCHMARK.md#matching-the-output) at nominal thermal state. The Duo ran the signed 0.1.3 build at fair. Neither trial used the chat view. These were separate launches on different OS builds. Max had iOS 27.2 and 256 GB of storage. Duo had iOS 27.3 and 512 GB. Both selected h19p, mask 0x70007 and Metal 4 NAX. All 13 common model manifests matched byte for byte and passed the bonded mode-2 check. This comparison cannot isolate the OS, cache specialization or device as the cause.

### Where the Max lost time

The difference persisted after startup. The [cycle records](TETRIS_48_CYCLES.csv) cover cycles 2–7 of each warm reply, the common stretch where every cycle committed six tokens. Each row below averages 12 cycles from two replies in one launch. Both devices used a 1,500 μs event window and a 6,000 ns polling interval. All intervals are in milliseconds per cycle. CPU time includes work across threads. Host waits and device intervals overlap.

| Phone and decode shared experts | Wall | CPU | Expert reads | Draft | Verification Metal wait | Output head wait | Output head GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Max, ANE | 106.64 | 57.67 | 4.40 | 10.36 | 47.14 | 9.00 | 5.73 |
| Duo, ANE | 69.14 | 21.06 | 3.72 | 10.56 | 31.66 | 6.02 | 5.74 |
| Max, ANE via GCD | 105.94 | 54.91 | 3.98 | 10.96 | 44.67 | 8.94 | 5.73 |
| Max, GPU | 86.89 | 26.49 | 5.72 | 10.85 | 55.40 | 8.24 | 5.73 |
| Duo, GPU | 69.78 | 15.09 | 3.10 | 10.49 | 46.68 | 6.15 | 5.74 |

On ANE, every sampled middle cycle on Max took longer than every sampled middle cycle on Duo (102.01–114.64 versus 64.98–73.90 ms). CPU time averaged 36.6 ms higher per cycle on Max. This process-wide measurement sums user and system CPU across threads, so it cannot identify which function consumed the difference. Switching the shared experts to GPU reduced the CPU gap to 11.4 ms per cycle and the elapsed gap from 37.5 to 17.1 ms.

The output head was the longest host wait and the longest timed-out GPU buffer in every sampled cycle. Its GPU interval comes from Metal start and end timestamps. With ANE shared experts Max spent about 3 ms longer waiting for the same head work while its mean GPU interval differed by less than 0.02 ms. The wait can include queued work before the buffer runs and time until the app resumes after completion. These logs cannot separate the two. Only buffers that needed blocking completion have GPU timestamps in this diagnostic.

With ANE shared experts, the six middle cycles account for about 225 of the 283 ms average warm gap. The first cycle accounts for about 9 ms. The small read and dispatch differences, nearly identical head GPU times and the GCD repeat point to investigating CoreAI submission and host synchronization first. An OS effect remains possible. A comparison with the same signed app and OS build on both phones would help separate those effects.

### Did the Max gap start in 0.1.3?

**The Max was also slower on 0.1.2.** The [Max](TETRIS_012_VS_013.csv) and [Duo](DUO_TETRIS.csv) chat logs contain two warm pairs with matching version, run number, original UI, cache size, backend, thermal state, prompt and decode lengths, committed count, cycle count, rounded cache hit rate and reply fingerprint. Both pairs used the 31-token shortcut, ANE shared experts and 4,544 MiB of expert cache. Each was the first warm reply with 94% cache hits and fair thermal pressure. All four replies had the same 414-byte text fingerprint `ec05812a4b65ad40`.

| Version | Trials, Max / Duo | Cycles | Committed | Decode tok/s, Max / Duo | ANE host ms/cycle, Max / Duo | Read ms, Max / Duo |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.1.2 | uiA2 / aneB2 | 25 | 129 | 35.25 / 47.48 | 38.8 / 15.1 | 821 / 673 |
| 0.1.3 | uiB3 / baseA3 | 24 | 127 | 32.42 / 56.50 | 41.2 / 15.4 | 870 / 671 |

Both versions timed 127 delivered decode tokens. The older engine advanced two extra positions in this pair. Max took approximately 928 ms longer on 0.1.2 and 1,670 ms longer on 0.1.3. The read intervals differed by only 148 and 200 ms. ANE host time includes recurrent work and shared-expert waits. These measurements can overlap. Each comparison has one pair and the two versions did different work. The earlier gap rules out a change specific to 0.1.3 as the sole explanation. These logs cannot distinguish OS scheduling, CoreAI runtime behavior and device differences.

## Measuring the CoreAI call on Duo

The [follow-up launches](DUO_TETRIS_COREAI.csv) used one signed 0.1.3 Release app on Duo, 16K capacity, 4,544 MiB of expert cache and the same 59-token CLI prompt. Every answer matched `3248d39f8c1cc3ea`. Thermal pressure stayed fair. Each row below averages the two warm replies in one launch. All times are milliseconds per reply.

| Shared expert path | Draft margins | Warm tok/s | Cycles | Dispatch | Encode with setup | Inside CoreAI | Submitting thread CPU inside CoreAI | Join |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ANE via Swift task | Default | 68.67 | 9 | 2.19 | 160.17 | 159.13 | 50.93 | 146.24 |
| ANE via GCD | Default | 74.66 | 8.5 | 1.68 | 136.04 | 135.62 | 45.58 | 117.01 |
| GPU | Default | 73.37 | 9 | — | — | — | — | — |
| ANE via Swift task | Zero | 78.82 | 8 | 2.00 | 133.64 | 132.60 | 42.66 | 119.33 |
| GPU | Zero | 78.31 | 8 | — | — | — | — | — |

With the default Swift task, 99.4% of the encode interval fell inside the synchronous CoreAI call. The calling thread used about 32% of that wall time on CPU. The difference can include waits inside the runtime and time off CPU. It cannot measure hardware execution. Switching to GCD saved about half a millisecond of dispatch per reply. One GCD reply also ran one fewer cycle. Max has no equivalent thread measurement yet.

For this short prompt the default task and GPU controls committed four tokens on cycle eight and one on cycle nine. Setting `-mtp_margin 0 -mtp_margin_hi 0` let the draft model propose a fourth token on cycle eight. The verifier accepted it in both warm replies on both paths, allowing the target to emit the fifth and final token in that cycle. The raw decode task counter fell 11.2% for the task and 7.3% for GPU. Other prompts can reject the extra drafts. The default confidence cutoffs are unchanged.

For a matched comparison, select the same OS build and signed app on both phones. Launch with bonded mode 2, `Q4H_PROFILE_CYCLES=1`, `Q4H_PROFILE_SH=1` and `-hybrid_full -max_ctx 16384 -moe_cache_mib 4544 -prompt tetris -n_gen 48 -runs 3 -ane_shexp 1 -autoexit`. Check the hash, cycles and shared call count first. Compare `ANE_SHARED_COREAI` wall and thread CPU per call. `ANE_SUBMIT` also measures dispatch, binding preparation and stream drain. Join overlaps submission, so these times cannot be added together.

## One more proposal at the output limit

The [24 replies](DUO_TETRIS_FINISH.csv) used another signed 0.1.3 build with normal confidence cutoffs. For each backend the [final proposal experiment](DUO_BENCHMARK.md#confidence-cutoffs-at-the-end-of-a-reply) ran in on, off, off, on order. Each launch generated one cold and two warm replies. All returned the 48-token reference hash at fair thermal pressure. An earlier GPU series with overlapping launches was excluded in full and repeated serially.

Rates divide total timed tokens by total decode seconds in each group. Each comparison has two cold or four warm replies per setting. Counter changes use the mean raw task counter during decode.

| Shared experts | Cache | Control tok/s | Final proposal tok/s | Mean cycles, control → trial | Counter change |
| --- | --- | ---: | ---: | ---: | ---: |
| ANE | Cold | 42.54 | 40.73 | 9 → 9 | +2.7% |
| ANE | Warm | 70.41 | 71.17 | 9 → 8.5 | −0.9% |
| GPU | Cold | 44.93 | 49.00 | 9 → 8 | −4.5% |
| GPU | Warm | 73.74 | 76.74 | 9 → 8.25 | −5.9% |

On warm ANE runs the verifier accepted two of four extra attempts. On warm GPU runs it accepted two of three. The fourth GPU run finished in eight cycles without needing the override. The GPU trial also used 7.0% less CPU time per decoded token. An eight-cycle reply can occur with either setting, and the cold ANE results moved in the opposite direction. The switch remains off in chat. No battery measurement was made.

## Chat streaming in 0.1.3

The updated view observes each reply separately and collects token bursts in a per-reply buffer. It refreshes text about 30 times per second, refreshes rate statistics up to four times per second while streaming and flushes the remaining text and statistics on completion. Stop checks can read the cancellation flag without a hop to the main actor. Automatic scrolling follows content height increases unless the user has scrolled up.

| Duo, 128-token answer | Cold tok/s | Warm tok/s | Warm cycles | Warm seconds including prefill |
| --- | ---: | ---: | ---: | ---: |
| 0.1.2 ANE | 36.29 | 51.30 | 25.75 | 3.265 |
| 0.1.2 GPU | 37.03 | 49.56 | 28.25 | 3.165 |
| 0.1.3 original ANE | 38.03 | 54.13 | 25.75 | 2.982 |
| 0.1.3 updated ANE | 42.51 | 56.48 | 25.75 | 2.934 |
| 0.1.3 updated GPU | 39.60 | 53.50 | 28.75 | 2.962 |

The updated ANE runs averaged 4.3% higher warm decode throughput than the original 0.1.3 ANE runs. Both groups produced the same mix of text fingerprints, with equal mean cycle counts. Average warm expert reads also finished 41 ms sooner. The total warm time from Send to completion improved by 48 ms. These small samples cannot separate the contribution of the UI changes from run-to-run variation. The GPU trials with the new view generated a different mix of text and took three more cycles on average. The difference in whole-reply time between ANE and GPU was 28 ms.

## Controls

The SwiftUI driver used the same 31-token Tetris HTML shortcut, thinking off, 16K context and a 4,544 MiB expert cache on one Duo. It launched each signed Release build with bonded mode 2, confirmed six active GDN layers, checked the shared expert status and timed three replies per process. Each warm run followed a conversation reset with the model and expert cache retained. As in the [Max test](TETRIS_012_VS_013.md#controls), prefill produced the first token. The 128-token and 48-token runs timed the following 127 and 47 tokens respectively. The 0.1.2 engine could advance beyond the last visible token. The CSV records both visible and committed counts and the FNV-1a fingerprint of the UTF-8 answer.

The driver selected the backend at launch with `-ane_shexp 1` or `-ane_shexp 0`. Both settings are supported in 0.1.2 at `c9c4312`. Only 0.1.3 has the user-facing setting. The driver lives outside the user build.

All 36 chat runs started and ended at fair thermal state with Low Power Mode off. The original 0.1.3 launches bracketed the other tests. Both 128-token backend comparisons ran in ANE, GPU, GPU, ANE order. Each table row includes two cold and four warm replies. For the 48-token check the test driver set a smaller output limit than the settings UI permits. The Max remained on the earlier 0.1.3 build during these tests.
