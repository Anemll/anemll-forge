# iPhone 18 Pro Max • 0.1.2 vs 0.1.3

December 12, 2026 · iOS 27.2 · signed Release builds · [individual runs](TETRIS_012_VS_013.csv)

**The chat shortcut reproduced a rate in the low 20s.** With ANE shared experts, 0.1.3 decoded 6.9% slower on a cold start and 13.8% slower on warm repeats in this test. The historical command-line prompt reached about 50 tok/s warm on both versions. The two prompts differ, and the command-line benchmark skips the chat view.

## Did 0.1.2 use ANE by default?

Yes, when the shared-expert bundle was available. At `c9c4312`, lines 788–815 of `AnemllForge/HybridEngine.swift` return true unless the launch argument `-ane_shexp 0` overrides it. Loading the 40-layer bundle installs the ANE callbacks. A missing bundle or load failure leaves the Metal path active. The [0.1.0 release notes](../../../HISTORY.md) already describe the six recurrent layers and 40 shared experts.

Our 0.1.2 Max comparison explicitly enabled ANE and both launches confirmed the shared expert was active. There was no GPU trial for 0.1.2 on that phone. The 36.89 versus 31.81 tok/s warm comparison measures a version difference with ANE selected in both versions. The 31.81 versus 36.54 comparison changes the shared-expert backend within 0.1.3. GPU keeps all six recurrent ANE layers active.

The design lets ANE run the shared expert while the GPU works on the routed experts. The [historical 64.64 tok/s warm run](../../../README_QWEN4_35B_ALPHA.md#verified-performance-iphone-18-pro--a20-pro-h19p-ios-273) used this split, a 4,800 MiB cache and 256 output tokens. The same change also updated draft scheduling and acceptance thresholds. It did not isolate the effect of ANE.

The [Duo follow-up](DUO_TETRIS.md) tested both settings on 0.1.2 and the updated 0.1.3 chat path. A [matching-output comparison](DUO_TETRIS.md#same-answer-on-max-and-duo) found higher waits for both ANE and Metal on Max. In warm chat with ANE enabled, the average ANE host time per cycle rose from 34.5 to 42.1 ms on Max between 0.1.2 and the original 0.1.3. On Duo the corresponding measurements were 15.3 and 15.8 ms. This timer includes recurrent execution and shared-expert waits.

## Tetris HTML in the chat view

Each row covers two fresh launches, each with one cold response and two repeats after resetting the conversation. The two warm measurements are listed in order after each cold measurement. All 18 runs started and ended at fair thermal state with Low Power Mode off. Each prompt contained 31 tokens with the thinking-off template.

| Version and decode shared experts | Launch 1 cold | Warm repeats | Launch 2 cold | Warm repeats | Mean cold | Mean warm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1.2 ANE | 26.48 | 35.25 / 42.67 | 24.28 | 34.34 / 35.31 | 25.38 | 36.89 |
| 0.1.3 ANE | 22.47 | 28.88 / 31.11 | 24.78 | 32.42 / 34.84 | 23.63 | 31.81 |
| 0.1.3 GPU | 26.66 | 31.02 / 32.66 | 25.99 | 41.25 / 41.23 | 26.33 | 36.54 |

The total wait from sending the prompt through the completed reply averaged 7.15 s cold and 4.25 s warm on 0.1.2. On 0.1.3 those figures were 7.55 and 5.07 s with ANE shared experts, or 6.93 and 4.33 s with GPU shared experts. The 0.1.3 picker is under **Engine Settings → Decode shared experts**. GPU leaves the six ANE recurrent layers enabled.

On 0.1.3 with ANE shared experts, the cold chat runs read 31.0 MB per decoded token at an 87% expert-cache hit rate. Warm repeats read 13.1 MB per token at 94.5%. Cold I/O intervals averaged 1.90 s versus 0.82 s warm. This helps explain the cold-start cost. Between versions, 0.1.2 actually had slightly longer warm read intervals (0.86 s) while finishing sooner. The timers cannot attribute the warm difference to storage alone.

Generated text varied. Both 0.1.3 ANE cold outputs and all six GPU outputs shared the same text fingerprint. One 0.1.2 cold output matched that group at 24.28 tok/s. The four 0.1.3 ANE warm outputs matched one 0.1.2 warm output at 35.25 tok/s. Treat the averages as small samples with different speculative acceptance and model work. They do not prove that the dispatch queue or any single code change caused the difference.

## Historical command-line benchmark

| Version | Thermal | Cold tok/s | Warm 1 | Warm 2 |
| --- | --- | ---: | ---: | ---: |
| 0.1.2 | serious | 34.76 | 42.05 | 51.61 |
| 0.1.3 | serious | 32.39 | 50.63 | 49.17 |
| 0.1.3 | fair | 34.31 | 52.52 | 52.35 |
| 0.1.2 | fair | 34.37 | 48.15 | 44.20 |

The 59-token benchmark averaged 34.57 cold and 46.50 warm on 0.1.2, versus 33.35 cold and 51.17 warm on 0.1.3. The first 16 generated IDs matched in all 12 runs. The older binary does not log the full token hash.

## Same shortcut outside chat

To isolate prompt choice from the chat path, the final 0.1.3 build also accepts `-prompt tetris_ui`. It uses the same shortcut text as the button. The 31-token prompt yielded 28.43 and 25.47 tok/s cold. Its warm rates were 39.37, 46.28, 40.84 and 45.13 tok/s. All six runs stayed at fair thermal pressure with ANE shared experts.

With the same prompt and settings, warm decode averaged **42.91 tok/s outside chat** and **31.81 in chat**. The 11.09 tok/s gap is larger than the 5.08 tok/s warm change between versions inside chat. The command-line test still renders benchmark logs. The chat path includes the displayed conversation, streaming, scrolling, stop checks and main-thread callbacks. Separate launches can also differ in model work and memory pressure. These measurements cannot isolate a rendering cost or establish the source of the version difference.

## Controls

- For the historical benchmark the source was the unmodified `c9c4312` release and the optimized 0.1.3 (1) working tree. Both used the same Xcode configuration, signing identity, phone, model files and bonded ANE mode 2. The test reinstalled the app before each launch, preserving local weights. Neither version rebuilt its CoreAI cache. No VM, per-cycle or queue profiling flags were set.
- The command-line arguments were `-hybrid_full -max_ctx 16384 -moe_cache_mib 4544 -ane_shexp 1 -prompt tetris -think off -mtp 5 -n_gen 128 -runs 3 -autoexit`. Each measured 127 tokens after prefill. Each verification cycle recorded 46 ANE calls. Warm means a new conversation with the model and expert cache retained in the same process.
- The SwiftUI comparison used temporary copies of both sources with the same test driver in the chat view model. On launch it set the in-memory settings to 5.50 GB (4,544 MiB of experts), 16K context, 128 output tokens and thinking off. It called the normal send action with the existing Tetris HTML shortcut text, awaited generation, recorded the rendered answer fingerprint and stats, then reset chat and waited 750 ms before each repeat. Streaming and scrolling stayed enabled. This driver is absent from the user build. ANE launch order was 0.1.3, 0.1.2, 0.1.2, 0.1.3. The two GPU launches came afterward.
- Version 0.1.2 labels the response as 128 tokens and divides the 127 tokens after prefill by elapsed time. It can advance state beyond the visible response on the final speculative batch. Version 0.1.3 reports and commits exactly 127 decode tokens in these trials. The CSV keeps delivered and committed counts separate. The UI hash is FNV-1a over the UTF-8 reply text and differs in definition from CLI token hashes.
