# Anemll Forge for iOS · 0.1.3 (1)

Development snapshot for review, December 12, 2026. This covers the iOS work since [0.1.2](../../../HISTORY.md) on the `qwen4-35B` branch. The [optimization log](OPTIMIZATIONS_SINCE_0.1.2.md) summarizes the sprint. The [benchmark notebook](DUO_BENCHMARK.md) has the launch controls, results and numerical checks for individual experiments.

## Choose a chat configuration

Open **Engine Settings** from the context indicator. On a supported A20 device with at least 5.50 GB selectable RAM, **32K presets · 5.50 GB** stages the four settings below. Review the selections and tap **Apply**. Cancel discards the changes. Both shortcuts keep the current thinking level and output limit. Changing the engine reloads the session.

| Shortcut | Context | RAM target | Long-context inference | Decode shared experts |
| --- | ---: | ---: | --- | --- |
| Compact drafts | 32K | 5.50 GB | Accelerate tail + compact drafts | ANE when available |
| Document retrieval | 32K | 5.50 GB | Accelerate tail + retrieval drafts | GPU |

**Compact drafts** is the starting point for a long general prompt. On a cold 17,847-token input, [two app-equivalent runs](DUO_BENCHMARK.md#compact-profile-in-the-app) gave 719.05 and 727.38 tok/s prefill, then 25.79 and 32.50 tok/s decode. The compact head reads 38.4 MiB of weights per proposal, down from 81 MiB. It adds recent prompt tokens and punctuation to a 32,768-row prefix.

**Document retrieval** uses passages that match the question to help choose which experts to retain. When recent text provides an unambiguous continuation it can also supply a draft. [Two launches](DUO_BENCHMARK.md#retrieval-drafts-in-the-app) gave 723.72 and 730.09 tok/s prefill, then 27.44 and 28.09 tok/s decode. The full target model verifies the proposals in both profiles. These runs used the same engine settings as chat and excluded UI drawing.

**Short chat** starts at 16K with automatic prefill, six recurrent ANE layers, ANE shared experts when available and up to five proposals per cycle (MTP5). Saved choices take precedence. The long-context menu activates above 16K. The two extra draft strategies require an eligible long prompt and enough memory. No chat preset performs speculative reads of next-layer experts.

| Warm Tetris HTML shortcut, 128 output tokens | 0.1.2 ANE | 0.1.3 ANE | 0.1.3 GPU |
| --- | ---: | ---: | ---: |
| [Duo with updated streaming](DUO_TETRIS.md#chat-streaming-in-013) | 51.30 | 56.48 | 53.50 |
| [18 Pro Max before the streaming change](TETRIS_012_VS_013.md) | 36.89 | 31.81 | 36.54 |

Values are mean warm decode tok/s. On Max, try **Decode shared experts → GPU** for repeated replies. This leaves ANE prefill and recurrent layers available. The [matched 48-token test](DUO_TETRIS.md#same-answer-on-max-and-duo) also favored GPU on Max. The phones ran different iOS builds. The 31-token chat shortcut, the 59-token CLI prompt and the long retrieval test have different workloads. Warm tests reuse an expert cache within the process.

## Where the work runs

| Stage | Changes in 0.1.3 |
| --- | --- |
| Prefill scheduling | Balance the passes, align intermediate boundaries to 128 tokens and use 32-bit route indices. With sufficient memory and an empty cache the 17,847-token input fits in 8,960 + 8,887 tokens. [Logical prefill reads](DUO_BENCHMARK.md#initial-matched-release-comparison) fell from 50.415 to 20.178 GB. |
| CoreAI ANE | Stream all 30 recurrent layers through ten p128 chunks. Batch GDN transfers. On eligible long profiles, run shared experts for those layers in 3,072-row blocks. With p3072 present this prompt uses 4,320 recurrent and 180 shared calls. Metal handles shared prefill if the optional bundle is unavailable. |
| Metal 4 NAX | Pair attention queries, reuse keys, group work by K/V head and split long decode attention over the cached sequence. Fuse gate and up projections, pack 32 or 64 routes and specialize small decode groups. [Paired expert kernels](DUO_BENCHMARK.md#fused-expert-projections) used 16.7% less GPU time in prefill and 22.4% less in decode. |
| Accelerate | Overlap the embedding value projection with ANE and GPU work. Tail profiles leave aligned K/V rows on NAX and send 55 trailing rows in each of ten attention layers to Accelerate for this prompt. Twenty SGEMM calls confirm the API path. Hardware AMX use was unobservable. |
| Memory and storage | Reserve K/V headroom, allocate scratch lazily, release expired embedding data early and hand off hidden states directly to draft K/V. Seed the expert cache from recent routes within memory limits. Bind active expert slots to Metal. At 32K and 5.50 GB the cache budget is 4,160 MiB. |
| Verification and chat | Select the target token on device, enforce output and context bounds, and commit only the verified prefix. Batch text and metrics so a streaming reply updates its own view and publishes global metrics at most four times per second. |

## Reproduce the fastest cold decode configuration

The [0.1.3 reference arguments](../expert_prefetch/duo013.args) select the fastest observed cold decode on this retrieval prompt. This is a CLI research profile. It changes the decode layer mask, draft count, cache layout and speculative reads together. It leaves saved chat settings untouched.

1. Use a signed **Release** build with the [project setup](../../../README.md), the same model weights, and the [bonded mode checks](#check-the-build) below. The benchmark launcher targets `com.anemll.forge`. Set `DEVICE` to the phone's CoreDevice identifier. Finish any active chat before launching.
2. From this directory, run the following command. It closes the existing app process and writes a new log. Use a fresh filename per launch.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
cd ../expert_prefetch
python3 benchmark.py @duo013.args local/reference.log --device "$DEVICE" --passes
```

3. Omit `--device "$DEVICE"` to verify an existing log offline. Add `--require-target` to enforce both **700 tok/s prefill and 80 tok/s decode** in one launch. From the iOS directory, `python3 summarize_duo_progress.py` reads the published CSVs without private logs.

To reproduce the [final pair of 64-column controls](DUO_BENCHMARK.md#verification-without-page-warming), use `python3 benchmark.py @duo013.args local/final.log --gpu-chain --parallel-demand --device "$DEVICE" --passes`. They used concurrent demand reads and combined GPU submissions. The results were **714.96 / 47.50** and **720.67 / 47.47** tok/s for prefill and cold decode. These two runs agree closely. The [earlier study](DUO_WIDE_CHAIN.csv) found more variation with these options.

The fixed configuration uses `duoRetrieval`, 32K capacity, 4,160 MiB of expert cache, one recurrent layer on ANE for decode and GPU shared experts. Up to eleven drafts are verified using two calls to the six-row ANE function and 64-column NAX projections on wide batches. Three layers (0, 14, 39) get 160 slots each. The ordinary seed cap is 96. The draft router can replace weak missing experts within 25% of the top-eight weight. The original learned scorer can read at most three missing experts one layer ahead. Chained GPU submissions, concurrent demand reads, CPU warming of expert hits and the prompt-specific tense hint are off.

| Signed Release launch | Prefill tok/s | Cold decode tok/s |
| --- | ---: | ---: |
| [Cache study, trial 3](DUO_DIVERSE_CACHE.csv) | 714.69 | 45.19 |
| [Cache study, trial 6](DUO_DIVERSE_CACHE.csv) | 723.93 | 47.69 |
| [Reader study, trial 3](DUO_DIVERSE_READS.csv) | 725.97 | 22.29 |
| [Separate GPU submissions, trial 2](DUO_WIDE_CHAIN.csv) | 714.01 | 19.46 |
| **Median of the four launches** | **719.31** | **33.74** |

All four retrieved the key, produced the same 48-token answer (`32d08002dd963729`) and accepted 42 of 45 proposals. Prefill emitted the first token. Five verification passes committed 12, 12, 8, 7 and 8 more tokens. The fastest decode took 985.5 ms. At 80 tok/s those 47 tokens would need 587.5 ms. The highest prefill rate, [744.44 tok/s](DUO_NAX_NORM.csv), came from a separate normalization experiment that decoded at 38.41 tok/s.

**Energy and repeatability.** A [same-build test of automatic tuning](DUO_BENCHMARK.md#long-prompt-with-task-counters) cut logical expert bytes by 33.6% and the combined iOS task energy counter by 9.7% in one pair. More speculative reads and CPU page warming sometimes raised the counter. Neither the counter nor CPU time measures joules per token or battery drain. Record thermal state at launch, after prefill and after decode. Separate the first run after installation and repeat in both orders. [Observed waits](DUO_BENCHMARK.md#repeating-the-160-slot-experiment) varied even with similar expert demand.

## Check the build

- Set `MPSGRAPH_ANE_BONDED_COMPILE_MODE=2` before offline compilation and process startup on h18 and h19p. The engine constructor sets the runtime default before CoreAI loads. After every CoreAI compile, check every delegate manifest with [verify_ane_manifest.py](../verify_ane_manifest.py). Pass `--arch h19p --functions 9` for each p128 chunk, `3` for each T6 recurrent chunk, or `40` for a shared-expert bundle. Reject missing entries, mixed modes and non-ANE placement. Remove stale mode-0 bundles and purge incompatible cached specializations before switching modes.
- The tested Duo set has ten p128 chunks, two T6 recurrent chunks and three shared-expert bundles (T6, p512, p3072). The app can run with fewer bundles. Reproducing this long benchmark requires p3072 in `Documents/ane_h19p_m2_shexp40_int8/shexp_all40_p3072.aimodelc`. A successful app launch alone does not confirm that path.
- Keep both Metal sources and their embedded `_src.h` versions together. Use a regular Release build without route tracing, checkpoint tests or the isolated tile diagnostic. The app target includes [ChatStream.swift](AnemllForge/ChatStream.swift) and [MTPDraftBudget.swift](AnemllForge/MTPDraftBudget.swift). Include the predictor headers and [route trace implementation](../m6_ane/q4_route_trace.inc.mm) with the engine.

Run these checks from this directory on a Mac with Xcode. Use a Python environment with NumPy and scikit-learn for the predictor suite.

```sh
set -e
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
OUT="$(mktemp -d)"
python3 -B -m unittest test_verify_duo_benchmark test_analyze_duo_vm
(cd .. && python3 -B -m unittest test_verify_ane_manifest)
(cd ../expert_prefetch && python3 -B -m unittest test_predict)
xcrun swiftc -swift-version 6 -O AnemllForge/ChatStream.swift test_chat_stream.swift -o "$OUT/stream"
"$OUT/stream"
xcrun swiftc -swift-version 6 -O AnemllForge/MTPDraftBudget.swift test_mtp_draft_budget.swift -o "$OUT/drafts"
"$OUT/drafts"
```

See [native Metal checks](DUO_BENCHMARK.md#numerical-checks-on-a-metal-mac) and [dense verification tests](DUO_BENCHMARK.md#reproducing-the-tile-tests) for the kernel suite. The [VM sweep](DUO_VM_SWEEP.md), [predictor replay](DUO_EXPERT_PREDICTION.html) and [18 versus 54 prompt study](../expert_prefetch/TRAINING.md) explain why the more aggressive experiments stay opt-in. The repository includes aggregate results. Raw traces, downloaded models, generated study archives and local signing details stay outside the change.
