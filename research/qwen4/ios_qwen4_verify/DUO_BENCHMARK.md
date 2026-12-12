# Duo inference checks

Start with the [0.1.3 chat settings and fixed benchmark](README.md). The [summary since 0.1.2](OPTIMIZATIONS_SINCE_0.1.2.md) separates automatic changes, selectable profiles and research experiments. The [four reference launches](README.md#reproduce-the-fastest-cold-decode-configuration) had median rates of 719.31 prefill and 33.74 cold decode tok/s. The best cold run paired 723.93 and 47.69.

[Changing the NAX verification tile](#nax-verification-tile-width) cut median GPU time for the dense projections by about 20% in isolation on Duo. All 534,863,616 compared values matched bitwise. The full cold tests ran slower with the new tile, including the [final comparison without page warming](#verification-without-page-warming). The default stays at 64 columns.

[Selective warming](#selective-warming-of-cached-experts) improved pooled cold decode under serious thermal pressure from 26.51 to 38.76 tok/s when restricted to layers 0–17 from pass three. Starting after a measured stall reached 23.10 tok/s. Both options remain experimental.

[Checking the residency of selected experts](#measuring-pages-in-pinned-expert-hits) showed that about 40% of observed cache hits had pages out of RAM. Warming affected slots raised pooled cold decode from 18.54 to 28.14 tok/s in two pairs under serious thermal pressure. CPU time per token more than doubled. This stays off in chat.

[Submitting chained work before the demand worker finishes](#submitting-chained-gpu-work-before-expert-reads-finish) put 339 of 355 eligible buffers in the queue early. Pooled cold decode fell from 22.34 to 17.44 tok/s. The new measurements place 99.8% of the unexplained wait time in the four comparison launches before the first pending expert buffer began GPU execution.

[Adaptive reads](#adapting-speculative-reads-to-the-time-before-demand) raised the mean number of useful experts ready before demand from 397 to 438 with a lower cutoff. Pooled decode went from 39.88 to 38.27 tok/s. The [104-launch analysis](#host-waits-across-five-verification-passes) shows where the longest Metal waits occurred in each verification pass.

[Expanding the IQ2 and IQ3 lookup tables](#fp16-lookup-tables-for-routed-experts) preserved every tested value. Pooled throughput on Duo moved from 694.22 to 710.61 prefill and 38.94 to 40.18 cold decode tok/s. The second pair reversed the decode result, and both raw decode energy counters rose. Chat keeps the original byte tables.

[A smaller draft head with alternate word forms](#keeping-word-spacing-and-punctuation-in-a-smaller-draft-head) reduced the weight data scored per neural proposal by 44.8% and saved 10.04 ms of drafting per answer on average. Pooled cold decode went from 41.82 to 42.50 tok/s. The second pair ran slower with the smaller head. It stays off in chat.

[Warming predicted cache hits on CPU](#warming-predicted-cache-hits-on-cpu) brought 516 useful predictions in on time at four slots per layer, yet consumed 40% more CPU time per token. The fair-state control reached 721.57 prefill and 47.61 cold decode tok/s. The option stays off.

[Combining GPU submissions during wide verification](#combining-gpu-submissions-during-wide-verification) removed 190 submissions on the long prompt. With concurrent reads the repeat reached 719.54 prefill and 46.57 cold decode tok/s. Waits before GPU execution varied by more than a second.

[Repeating the 160-slot experiment](#repeating-the-160-slot-experiment) gave 725.97 prefill and 22.29 cold decode tok/s. The same settings previously reached 45.19 and 47.69 cold tok/s. The largest timing difference was in host waits before GPU execution.

[Redistributing cache slots across layers](#redistributing-cache-slots-across-layers) reduced main-model expert reads by about 5% on the retrieval prompt. The two trials with 160 slots and the usual seed limit reached 45.19 and 47.69 cold tok/s. The [launch records](DUO_DIVERSE_CACHE.csv) include every control and the slower alternatives.

[Choosing draft experts by router weight](#choosing-draft-experts-by-router-weight) at a 25% limit saved 79.6 MB of draft reads per answer and about 31 ms of drafting in two pairs. The [eight launches](DUO_DRAFT_MASS.csv) kept the same output and five verification passes. The feature stays opt-in.

[Normalizing all 64 scores in a NAX attention tile](#one-normalization-per-nax-attention-tile) reduced GPU time on the Mac and reached 744.44 tok/s for 17,847 input tokens on Duo. The [Duo launches](DUO_NAX_NORM.csv) produced the same text with different first-token scores and verification batches. The option stays off.

[Overlapping demand reads with prediction](#overlapping-demand-reads-with-prediction) reduced the time spent waiting for missing experts in two pairs at a seed limit of 96. Cold decode improved in only one pair. The study also tests a lower seed limit with the same trained weights and the same 4,160 MiB cache.

The [D2 training study](../expert_prefetch/TRAINING.md) compares 18 and 54 training families on six phone traces at matched read counts. The larger training set gave no consistent gain. The earlier [signed timing pair](../expert_prefetch/TRAINING.md#signed-duo-timing) reached 37.85 versus 37.80 cold tok/s with the original scorers. See [the three launches](DUO_D2_TRANSFER.csv) for deadlines, thermal states and counters.

[Keeping the last two expert layers from prefill](#reusing-the-final-expert-layers-from-prefill) reduced trunk reads by about 161 MB per reply. With less memory available before verification the phone spent longer waiting for GPU work. The option stays off.

[Reading into vacant slots](#reading-predicted-experts-into-vacant-slots) avoided 254 MB of copying per reply in two pairs. CPU time per decoded token fell 4.86%. Both pairs finished sooner, but the speed difference was much smaller in the reverse pair. The [interactive replay](DUO_EXPERT_PREDICTION.html#limits) separates what better ranking can achieve from what needs more reads or different candidates.

[Keeping the draft experts resident](#resident-draft-weights-with-eleven-proposals) saved 86 ms of drafting per reply on average. It also added 228 MB of logical reads across prefill and decode. The test used the same predictor and eleven-proposal limit in both configurations.

The [twelve-row predictor study](#training-for-wider-verification) compares two sets of fitted weights on the same signed build. Use the [interactive replay](DUO_EXPERT_PREDICTION.html#fit) to hold the number of reads fixed. A separate [draft routing test](#limiting-draft-expert-reads) cut draft reads by 60% and needed three extra verification passes. Both experiments are opt-in.

The [draft preload and Metal wait trials](#prompt-ranked-draft-experts) count extra prefill reads and distinguish time spent waiting before, during and after a command buffer executes. [Individual measurements](DUO_DRAFT_AND_WAITS.csv) include the longest-wait layer in each verification cycle.

The [Duo Tetris tests](DUO_TETRIS.md) compare 0.1.2 and 0.1.3 with both shared-expert settings and measure the updated chat streaming path. The [matching-output comparison](DUO_TETRIS.md#same-answer-on-max-and-duo) separates shared-expert waits, Metal waits and storage times on Duo and 18 Pro Max.

**Fastest verified decode with the English hint** reached **728.77 prefill and 47.44 cold decode tok/s** on the [seven-draft experiment](#seven-drafts-with-the-six-row-ane-model) with an optional English tense hint developed on this prompt. With the hint off, the same build reached **729.64 and 44.46** and then **653.94 and 15.36** on a later repeat. The wide predictor had 85% precision across these two trials but showed no reliable speed or energy benefit. These experiments use one resident ANE recurrent layer and GPU shared experts during decode, with 30 recurrent layers and shared experts on ANE during prefill. They leave chat defaults unchanged. The 700 tok/s prefill target passes under some conditions. The 80 tok/s cold decode goal remains open.

The [eleven-draft study](#two-full-ane-blocks-per-verification-pass) reached **737.06 prefill and 46.27 cold decode tok/s**, followed by **733.65 and 45.87**. These runs used two six-row ANE calls for wide batches, NAX dense projections and the learned read predictor. They used no English hint. Both verified the same 48-token output in five passes. These remain command-line experiments.

The [read deadline study](#how-early-do-speculative-reads-finish) raised the cap to eight and measured when speculative weights arrived on this 12-row path. With one-layer lookahead, 746 useful weights were ready by demand in two runs at **46.07 and 45.89 cold tok/s**. Looking two layers ahead delivered 632 on time with the same predictor and nearly doubled unused traffic. The experiments leave chat settings unchanged.

The earlier [five-draft experiments](../expert_prefetch/README.md#live-device-results) reached **732.57 and 41.72** with the wider learned read predictor. The fastest control in that study reached **730.51 and 39.95** on an earlier build. The conservative setting reduced wasted speculative traffic versus the [original rule](DUO_EXPERT_PREDICTION.html) on a fixed trace. The wider setting covered 31.8% of misses on device and wasted 105 MB. GPU wait times varied widely, and the raw decode energy counter was higher with the predictor in four pairs. These tests do not establish a speed or energy benefit from speculative reads.

The installed [compact draft profile](#compact-profile-in-the-app) without those overrides reached **727.38 prefill and 32.5 decode tok/s** in an earlier build. Its first launch after installation gave 719.05 and 25.79. These tests use 17,847 prompt tokens at 32K context capacity with a 5.50 GB chat RAM budget. The first output token comes from prefill. All 47 subsequent tokens are timed, including the cold first cycle.

An earlier run with the [tuned Accelerate tail profile](#tuned-accelerate-tail-profile) reached **736.18 prefill and 30.25 decode tok/s**. The first launch of the same settings after installation measured 640.78 and 22.85.

Use the signed Release app with the existing h19p mode-2 bundles and the same model files on every run. The app uses the shared engine in `../m6_ane`. Keep both `q4_dense_kernels.metal` and `q4_moe_kernels.metal` in sync with their embedded `_src.h` headers. The app compiles the embedded sources.

For questions about a long document, **Accelerate tail + retrieval drafts** adds [prompt-based expert ranking and draft hints](#retrieval-drafts-in-the-app). It keeps the usual six ANE recurrent layers for decode. The shared-expert setting is independent. No preset enables speculative next-layer reads.

The [Duo long-context preset](#long-context-preset) reached **714.23 prefill and 25.26 decode tok/s** on the signed build with [separate draft timing](#separate-draft-timing). On a 17,847-token prompt, three of four launches using this configuration across builds exceeded 700 prefill tok/s. The [earlier peak](#wide-nax-attention-on-duo) was **715.85 prefill and 25.79 decode**. The thermally serious run reached 654.63 and 23.83. The fastest decode rate in the [4,096 MiB cache comparison](#4096-mib-cache) was **26.04 tok/s**. All five runs matched the reference output.

On the [updated tail path](#accelerate-tail-and-nax-query-order), ANE + NAX with the final partial K/V block on Accelerate reached **701.55 prefill and 21.73 decode tok/s**, or **711.99 and 23.04** with experimental query ordering. Both ran with a 96-slot cap. The fastest verified decode in the [ordinary read trial](#expert-reads-and-ane-scheduling) was **26.95 tok/s** with 679.39 prefill. [Chat-equivalent settings](#engine-settings-comparison) with 5.50 GB and 32K gave 650.41 and 25.47 with the Accelerate tail. The measurements do not demonstrate a battery improvement.

In Engine Settings select a context above 16K, then choose **ANE + NAX** under **Long-context inference** and apply. To offload the last partial K/V block as well, choose **ANE + NAX with Accelerate tail**. **Accelerate tail + compact drafts** adds a smaller [draft vocabulary](#draft-vocabulary) on eligible long prompts. Automatic keeps the standard engine settings. The choice applies to each new session on supported A20 devices. The app preserves the chosen RAM budget. The CLI equivalents are `-long_prefill duo`, `-long_prefill duoTail` and `-long_prefill duoCompact`.

Use `Q4H_DUO_LONG=1` for the same prefill preset through the launch environment. An [optional 96-slot seed cap](#retaining-more-experts) reached **705.67 prefill and 25.61 decode tok/s** with a 1.9% lower combined task counter than the 80-slot preset on the same build.

The preset uses ANE shared experts on the 30 GDN layers, batched GDN transfers, NAX attention and routed experts, and Accelerate for PLE. The [Accelerate K/V tail](#accelerate-on-the-wide-nax-tail) traded 3.3% lower prefill speed for a 5.5% lower combined task counter in one comparison. The counter does not establish battery savings.

In the [earlier shared-expert comparison](#shared-experts-during-prefill), the p512 path measured 502.10 prefill and 21.60 decode tok/s. The automatic settings on that build gave 484.40 and 22.14. The experimental path improved prefill 3.7% in that pair, while the combined raw task energy counter rose 1.9%. Adding Accelerate for the 55-row K/V tail gave 481.63 and 21.14. The new options remain off by default.

In an [earlier paired comparison](#long-prompt-with-task-counters), the broader automatic Duo tuning increased prefill by 1.9% and decode by 53.1%. The app requested 33.6% fewer expert bytes. The iOS task energy counter advanced 9.7% less across both stages in this pair. Battery drain was unavailable.

See [ANE layer counts](#more-ane-layers-on-duo), [fused expert kernels](#fused-expert-projections) and [Power Profiler](#power-profiler) for the component tests and the limits of the energy measurements.

## Reproduce

For the MTP11 reference see the [fixed configuration](README.md#reproduce-the-fastest-cold-decode-configuration). The following commands run the earlier automatic MTP5 control. From this directory, set `DEVICE` to the phone's CoreDevice identifier and `TEAM_ID` to your signing team. The commands replace the installed development app and terminate its current process. They preserve the data container. Use the same app identifier and existing verified mode 2 bundles.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
DD="$(mktemp -d)"
xcrun xcodebuild -project AnemllForge.xcodeproj -scheme AnemllForge \
    -configuration Release -destination generic/platform=iOS \
    -derivedDataPath "$DD" DEVELOPMENT_TEAM="$TEAM_ID" -quiet build
xcrun devicectl device install app --device "$DEVICE" \
    "$DD/Build/Products/Release-iphoneos/AnemllForge.app"

xcrun devicectl device process launch --device "$DEVICE" --terminate-existing \
    --console --environment-variables '{"MPSGRAPH_ANE_BONDED_COMPILE_MODE":"2"}' \
    --timeout 240 com.anemll.forge -- -hybrid_full -max_ctx 32768 \
    -moe_cache_mib 4416 -prompt prefill18k -n_gen 48 -runs 1 -autoexit \
    2>&1 | tee "$DD/duo.log"
python3 verify_duo_benchmark.py "$DD/duo.log"
```

Read the actual prompt length from `PROMPT_TOKENS` and the timing from `[RUN1_COLD] prefill`. The long prompt contains a fictional benchmark rate for retrieval. Ignore any speed quoted in generated text. The first token comes from prefill. Decode counts the subsequent tokens through the generation limit or end of text. `PASSKEY` checks the key only. `token_hash` covers all returned token IDs, including the first token. The code prompt can diverge across runs, so check acceptance, cycle time, cache hits and thermal state alongside throughput.

The verifier checks this specific cold workload, including the prompt length, h19p, bonded mode 2, reference token hash, nonzero ANE call counts, and exactly 47 tokens committed in decode. It rejects older runs that committed excess drafts. It also reports the fraction of decode spent in the first cycle and checks first, median and maximum times against the detailed cycle records when present. For the p512 experiment, add `--shared-layers 30` or `--shared-layers 39` to verify both passes, layer counts, NAX and the shared-expert totals. Add `--require-hybrid-prefill` to require the Accelerate K/V tail and PLE counters as well. Both options reject a launch that recompiled CoreAI models. Use `--require-prefill-target` for 700 prefill tok/s with full decode correctness checks. Use `--require-target` for at least 700 prefill and 80 decode tok/s in the same run. Rates are calculated from the elapsed times before the generated text. Call counts do not establish hardware utilization. Run `python3 -B -m unittest test_verify_duo_benchmark` to test the log and trace parsers without a device.

For short-context decode, use `-max_ctx 16384 -moe_cache_mib 4544 -prompt code -n_gen 128 -runs 2`. A warm run reuses the process and its expert cache. Cool the phone between trials. The automatic expert-cache budget can be overridden by an explicit `-moe_cache_mib`.

## Numerical checks on a Metal Mac

```sh
cd ../m6_ane
clang++ -std=c++17 -O2 -fobjc-arc -framework Foundation -framework Metal \
    test_qsa_split.mm -o "$DD/test_qsa_split"
"$DD/test_qsa_split"
clang++ -std=c++17 -O2 -fobjc-arc -framework Foundation -framework Metal \
    test_moe_routes.mm -o "$DD/test_moe_routes"
"$DD/test_moe_routes"
clang++ -std=c++17 -O2 -fobjc-arc -framework Foundation -framework Metal \
    -framework Accelerate test_moe_packed.mm -o "$DD/test_moe_packed"
MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 "$DD/test_moe_packed"
clang++ -std=c++17 -O2 -fobjc-arc -framework Foundation -framework Metal \
    -framework Accelerate test_moe_decode.mm -o "$DD/test_moe_decode"
MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 "$DD/test_moe_decode"
clang++ -std=c++17 -O2 -fobjc-arc -framework Foundation -framework Metal \
    -framework Accelerate test_mtp_experts.mm -o "$DD/test_mtp_experts"
MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 "$DD/test_mtp_experts"
TEST_DELAYED_POLLS=1 MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 "$DD/test_mtp_experts"
clang++ -std=c++17 -O2 -fobjc-arc -framework Foundation -framework Metal \
    -framework Accelerate test_hc_prefill.mm -o "$DD/test_hc_prefill"
MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 "$DD/test_hc_prefill"
clang++ -std=c++17 -O2 -fobjc-arc -framework Foundation -framework Metal \
    -framework Accelerate test_kv_tail.mm -o "$DD/test_kv_tail"
MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 "$DD/test_kv_tail"
clang++ -std=c++17 -O2 -fobjc-arc -framework Foundation -framework Metal \
    -framework Accelerate test_ane_surfaces.mm -o "$DD/test_ane_surfaces"
MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 "$DD/test_ane_surfaces"
```

Decode compares every output against the serial Metal kernel for 1 to 8 tokens at seven KV positions. A separate case puts a large logit just beyond the causal boundary of the first query in a pair. On an Apple10-family GPU, prefill checks every result for exact agreement between the 32-, 64- and 128-key variants. It also compares sampled rows and heads from both KV groups against a floating-point CPU reference, including odd lengths and partial final tiles. Both the MMA and NAX MoE tests use constant Q4_K matrices with known outputs for packed route indices 65,535, 65,536 and 71,679. They check both SwiGLU and weighted down projection. The draft test loads a sparse synthetic file with distinct markers for all 768 projections. It checks mapped and resident addressing, cache reuse, an undersized cache and a truncated file. The same test also checks recent route selection, truncated tiles, invalid expert IDs, the memory reserve and preservation of populated slots and borrowed scratch. The host GPU times are microbenchmarks.

The attention test also compares the single-query kernel with the paired version bit for bit. The mHC test compares all 260 outputs of the Q8 down projection and all 2,048 mixed outputs per token across 12 batch sizes from 24 to 8,960. It also checks the combined residual update and RMSNorm against the two original kernels for five batch sizes. Both tests of mHC check guard bytes, finiteness and bitwise agreement.

The K/V test uses a Metal blit to produce the shared input before CPU consumption and checks Accelerate against full NAX projections for tails of 1, 6, 32, 55, 64 and 127 tokens. The aligned prefix must match bitwise and the maximum absolute tail error must stay below 0.00002 on the synthetic inputs. The same executable tests p512 and p3072 shared-expert buffer packing, padding, strided readback, nonzero offsets and dispatch limits with Metal loopback. It checks scratch size accounting, aliasing in the long prefill pass and restoration of separate decode buffers after a fallback. CoreAI inference is tested on the phone.

## Measurement boundaries

**Read timing correction.** Runs before [separate draft timing](#separate-draft-timing) included draft bytes and the small PLE gather in the reported bandwidth, but only timed the main model’s expert reads. Historical SSD GB/s figures overestimate combined throughput. Prompt and decode wall times, byte totals, token hashes and task counters are unaffected.

The hybrid engine counts logical bytes requested for expert weights and PLE rows. This excludes mapped page faults, Core AI cache reads and filesystem overhead. CPU time is user plus system process time. ANE call counts include the shared expert. `ane_host_ms` measures host-side intervals including waits and is unsuitable for calculating ANE utilization. Absolute energy per token requires a separate energy measurement.

The CLI samples `TASK_POWER_INFO_V2` at the start and end of each stage. The `TASK` lines report differences for the app process, excluding setup, tokenization and the pause between stages. Interrupt and platform-idle wakeups are counts. The GPU and task energy fields are raw counters. An unchanged GPU or energy field, or any decreasing counter, is reported as `n/a`. A failed query produces `unavailable`. Compare these counters only for matching work on the same OS and device. They do not give a battery reading or a separate ANE measurement.

## Controls

For comparisons, add the desired keys to the launch JSON alongside `MPSGRAPH_ANE_BONDED_COMPILE_MODE`. Leave the latter at `2` at build time and launch.

| Control | Effect |
| --- | --- |
| `Q4H_DUO_LONG=1` | Opt in to the [long-context preset](#long-context-preset) on Duo above 16,384 context capacity. Individual flags take precedence. |
| `Q4H_DUO_AUTO=0` | Disable automatic Accelerate, per-layer decode views and cold two-pass tuning on the h19p T6 and p128 configuration. Explicit overrides still apply. |
| `Q4H_DECODE_LAYER_VIEWS=0` | Bind the entire cache to Metal during decode. Setting this to 1 opts into per-layer views on other configurations. |
| `Q4H_DECODE_WINDOW_SLOTS=1` | Give Metal page-aligned views of the groups of expert slots touched by a decode dispatch. Widths 1, 2, 4 and 8 require layer views, Metal 4 NAX MoE pipelines and Tier 2 argument buffers. |
| `Q4H_WARM_SEED_SLOTS=24` | During final draft KV catch-up on the independent Duo two-pass path, touch pages containing the 24 highest-ranked newly retained experts per layer. Range 1–128. |
| `Q4H_WARM_ATTENTION=1` | Read one byte per live 16 KiB page of the ten trunk attention K/V prefixes during the final draft update. See [attention cache warmup](#attention-cache-warmup-and-metal-timeouts). |
| `Q4H_ANE_SH_WORKER=1` | Reuse a Swift task per ANE shared-expert stream in prefill and decode. Each submission still waits for CoreAI completion before releasing its buffers to Metal. |
| `Q4H_DECODE_ALIGNED_READS=1` | Stage each missing trunk projection through a 16 KiB aligned read, then copy only its logical bytes into the pinned slot. Eight 1 MiB scratch ranges are shared by the batches. |
| `Q4H_DECODE_WINDOW_PREPARE=1` | Create the views for complete groups of freshly seeded expert slots during the final prefill pass. Requires a window size and separate buffers. |
| `Q4H_PREFILL_SEED_RANKED=1` | Insert the least frequent of the chosen experts first so that ClassLRU evicts them first when their priorities tie. |
| `Q4H_OVERLAP_DECODE_READS=1` | Start loading missing expert weights before grouping the trunk verification routes. Wait for the reads before submitting the GPU work that consumes them. |
| `Q4H_HC_WIDE=1` | Enable the 96-row down projection and register accumulation in the up projection for Q8 NAX batches of at least 2,048 tokens when both pipelines and 24 KiB of threadgroup memory are available. |
| `Q4H_HC_FUSE=1` | Combine the FP32 expert residual update and the next attention RMSNorm on eligible prefill batches of at least 2,048 tokens. Experimental and off by default. |
| `Q4H_QSA_ONE=1` | Enable the single-query attention kernel at positions 512 through 18,431 when split-K is enabled. |
| `Q4H_QSA_KEYS=32` | Restore the 32-key NAX attention tile. Use 64 for four query pairs per threadgroup or 128 for a single query pair. All variants default to 32-key normalization. |
| `Q4H_QSA_NORM64=3` | With the 64-key tile, normalize all 64 scores together for prefill (1), split verification (2) or both (3). The default 0 keeps the original 32-key steps. |
| `Q4H_QSA_DEPTH=256` | For 64-key attention, compute the full QK head dimension in one product. The default is 64 outside the long-context preset. This setting has no effect with 32 or 128 keys. |
| `Q4H_QSA_HEAD_ORDER=1` | For 64 keys and depth 256, group prefill tiles by K/V head and assign the longest causal windows first. The split decode grid stays unchanged. |
| `-pf_max_step 4224` | Restore fixed chunk lengths up to 4,224 tokens. Scratch can still be sized for the wider path. |
| `Q4H_PREFILL_SEED=0` | Skip reuse of experts from the last prefill pass. |
| `Q4H_PREFILL_SEED=48` | Try up to 48 experts per empty layer cache, including for shorter test prompts. |
| `Q4H_PREFILL_PASSAGE=1` | Include expert routes from a related prompt passage when seeding the first 12 layers. Use 2 to keep the ordinary number of retained slots. [Passage selection](#passage-selection) is off by default. |
| `Q4H_PREFILL_SEED_WINDOW=64` | Count routes from the last 64 tokens as in the earlier trials. The current default is 40. The range is 1 to 256, capped by the available tile. |
| `Q4H_PREFILL_RESERVE_MIB=1280` | For separate buffers on a cold NAX run only, allow seeding closer to the app memory limit. Accepted values are 1,280 through 2,047 MiB. Duo uses 1,280 MiB automatically on eligible two-pass prompts. Other paths default to 2,048 MiB. |
| `Q4H_PF_LAZY_SCRATCH=0` | Eagerly touch independent scratch pages. The Duo two-pass path lets the first writer fault them in. |
| `Q4H_TRIM_PLE=0` | Keep full-size PLE buffers until prefill ends. The Duo two-pass path releases the final pass projections early. |
| `Q4H_WARM_DECODE=0` | Keep prefill scratch through the final draft update and skip its concurrent dense weight preparation. |
| `Q4H_PROFILE_CYCLES=1` | Print CPU, wall, I/O and draft time per cycle plus the bytes requested. These diagnostics add overhead. |
| `-thermal_probe` | With `-hybrid_full -autoexit`, print iOS thermal state and Low Power Mode, then return before loading any weights. |
| `-spin_us 0` | Wait on command buffer completion directly. The regular polling path checks the shared event for up to 1,500 µs, requesting a 6,000 ns sleep between checks. |
| `Q4H_POLL_LEAD_US=200` | Sleep once before polling a newly submitted hybrid GPU trunk, draft or output head. Values from 1 to 500 microseconds are capped at the operation hint and the event timeout. Already signaled events and event waits bypass the delay. |
| `Q4H_WAIT_EVENT=1` | Block on the Metal shared event instead of checking it repeatedly. The timeout rounds the positive `-spin_us` value up to whole milliseconds. On timeout, wait for the command buffer to finish. The default remains polling. |
| `Q4H_MTP_DIRECT=1` | Read the equal-stride draft experts from the separate mapped GGUF. Bypass the CPU route lookup and the extra command-buffer wait. |
| `Q4H_MTP_DIRECT=2` | Reserve 256 draft slots and load them during prefill. An explicit smaller `-mtp_slots` selects the original lookup path. |
| `Q4H_MTP_SEED=16` | Rank draft experts on the final prompt batch and load up to 16 into the cold cache. The limit accepts 1–128. Requires the independent two-pass path, enough draft slots and a final batch of at least 16 rows. Leave direct mode off. |
| `Q4H_DRAFT_PREFIX=32768` | Select a [draft vocabulary](#draft-vocabulary) with an extended prefix on eligible two-pass prompts. Set to 0 to disable the extension, including in the compact profile. |
| `Q4H_QSA_NAX_DECODE=1` | Use the 64-key NAX kernel for split verification attention at 4,096 or more cached positions with 3 to 8 rows. Requires the split and NAX pipelines. |
| `Q4H_QSA_SPLIT=0` | Run the serial gated attention kernel in verifier and draft decode. |
| `Q4H_MOE_PACKED=0` | Disable the 64-route expert kernels. iOS selects them automatically for complete NAX tiles of at least 2,048 tokens. On Mac, set this to `1` to opt in. |
| `Q4H_LOOKUP_MIN=4` | Allow exact matches of at least four recent tokens to supply proposals for target verification. Valid thresholds range from 3 to 16. Off by default. |
| `Q4H_ACCELERATE_KV_TAIL=1` | In long sequential prefill, run the partial 128-row K/V block of each BF16 attention layer through Accelerate. The full queries and aligned K/V blocks stay on NAX. |
| `Q4H_KV_TAIL_TILES=0..16` | Add full 128-row tiles to the partial Accelerate tail on long prompts. Default 0. Check with `--kv-tail-tiles`. |
| `Q4H_DECODE_RESIDENCY_MIB=512` | Request Metal residency for up to 512 MiB of trunk projections after releasing prefill scratch. Off by default. Check with `--require-decode-residency`. |
| `Q4H_HOT_EXPERT_SLOTS=12` | Request Metal residency for the highest-ranked occupied slots in each layer. `Q4H_HOT_EXPERT_LAYERS` selects the number of initial layers and defaults to 40. Limited to 640 views and 512 MiB total. Leave the dense residency flag unset. |
| `Q4H_ANE_PF_BATCH=1` | Batch registered p64 or p128 GDN input and residual dispatches on Tier 2 devices using the Metal 4 library. Independent of the shared-expert option. |
| `Q4H_ANE_PF_SH_BLOCK=3072` | Select the separate p3072 shared-expert bundle and process 2,048 to 3,072 rows in one ANE call. Requires `Q4H_ANE_PF_SH=1` or `2`. Smaller tiles stay on the GPU. |
| `Q4H_ANE_PF_SH=1` | Use the optional h19p INT8 p512 ANE shared-expert bundle for GDN prefill tiles of 512 to 3,072 tokens. Set to `2` to include the shared experts on tiled QSA layers. Requires the Duo configuration and the [prefill bundle](#building-the-prefill-bundle). |
| `Q4H_ACCELERATE_PLE=1` | Run the first value projection through Accelerate SGEMM on batches of up to six tokens. This adds a 16 MiB float weight copy. |
| `Q4H_ACCELERATE_PLE=2` | Also overlap the bulk prefill SGEMM with the Metal key projection and the first ANE GDN. |
| `Q4H_PF_INDEPENDENT=1` | With all layer caches empty, try separate reclaimable prefill buffers so more layers can keep recent experts. Set to 0 to opt out. By default this requires 3,456 MiB beyond the estimated allocation. With a smaller copy reserve, the margin is the larger of 3,072 MiB and the reserve plus 1,408 MiB. |
| `-pf_tile_mode n3_x` | Divide each large pass into three tiles for the ANE and GPU pipeline. Intermediate boundaries align to the ANE step. The app defaults to this schedule for passes above 6,144 tokens and two halves otherwise. |
| `Q4H_PF_TWO_PASS=1` | Allow up to 8,960 tokens per pass for NAX prefill if the scratch and memory guards pass. At 17,847 tokens this permits two passes. Set to 0 to opt out. |

The first GDN chunks and all 40 shared experts stay resident on the ANE in the six-layer configuration. A large prefill can stream all ten GDN chunks. On h19p with the default six-layer mask, T6-only decode and p128 prefill bundles, the iOS app enables the Accelerate projection and per-layer decode views. For an empty cache where two passes can replace three (12,289 to 17,920 input tokens), the engine tries up to 8,960 tokens per pass. This requires the expert arena to be at least as large as the estimated scratch and prefetch buffers, and 3 GiB of headroom beyond that allocation. In this case the engine uses separate buffers and tries up to 64 expert slots per layer with a 1,280 MiB reserve. The usual NAX path can borrow two buffers in the expert-cache arena with up to 6,144 tokens per pass. A route packs the token index and its 3-bit top-k rank into a 32-bit integer in both Metal and host code. This prevents wraparound at token 8,192 on larger experimental passes. Chunks are balanced to keep the last pass eligible for streamed GDN. Outside the Duo two-pass case, on prompts of at least 8,192 tokens the final pass can seed up to 48 expert slots per eligible layer from the last 40 routed tokens. Seeding skips populated caches, retains a default reserve of 2 GiB at each copy decision and stops before any borrowed region. It can fill a partial layer when only some slots fit. Its cost includes extra memory copies and page faults.

The tested phone reported an app budget near 6.44 GB. On budgets below 6.7 GB, a fresh chat defaults to 5.50 GB total on large-memory phones (4,544 MiB of expert cache at 16K). Existing saved settings and manual choices are preserved. Larger context sizes reserve additional KV memory.

## Device observations

The following sections record successive development builds. Controls and defaults reported with an earlier measurement apply to that build. See the final section for the current long-prompt comparison.

Measurements used the 35B-A3B model, h19p, mode-2 int8, six resident GDN layers, 40 ANE shared experts, MTP5, and the signed Release app. The 13 installed manifests contained 544 bonded-mode fields, all 2. No offline Core AI compilation was needed.

| 17,847-token prompt, 32K context, 4,416 MiB expert cache | Prefill tok/s | Decode tok/s | Expert reads during prefill |
| --- | ---: | ---: | ---: |
| Fixed 4,224-token chunks, initial split decode | 275.84 | 9.98 | Five passes, byte counter unavailable |
| Balanced 6,016-token chunks, initial split decode | 279.94 | 8.89 | 30.257 GB |
| Balanced chunks, direct NAX attention and vectorized split decode, seeding off | 291.39 | 8.74 | 30.257 GB |
| First optimized build, fixed chunks, serial decode, seeding off | 263.86 | 8.91 | 50.415 GB |
| First optimized build, automatic chunks, split decode and seeding | 343.14 | 12.41 | 30.257 GB |

### Initial matched Release comparison

These last two rows use the same signed binary and the same updated NAX prefill kernel. The control adds `-pf_max_step 4224` and sets `Q4H_QSA_SPLIT=0` and `Q4H_PREFILL_SEED=0`. The scratch log shows allocation capacity even when the CLI limits the actual step. The automatic run went first after roughly 145 seconds of rest, then the control after 90 seconds. Both started and finished with iOS thermal state `serious`. Each is a single observation. The effects of thermal throttling and run order remain uncertain.

| Metric | Control | Automatic |
| --- | ---: | ---: |
| Actual chunks | 4 × 4,224 + 951 | 2 × 6,016 + 5,815 |
| Prefill time | 67.64 s | 52.01 s |
| Time for 47 subsequent tokens | 5.27 s | 3.79 s |
| Decode expert cache hit rate | 64.3% | 72.1% |
| Decode expert reads per token | 85.28 MB | 67.92 MB |
| Prefill CPU time per prompt token | 0.358 ms | 0.300 ms |
| Decode CPU time per token | 35.55 ms | 48.13 ms |
| Approximate total process CPU time for both stages | 8.06 s | 7.62 s |

The automatic run used 1,087 MiB of empty cache slots to retain experts. Both runs retrieved the passkey, completed 11 verification cycles, accepted 40 of 45 draft tokens, and emitted identical 48-token output (hash `32d08002dd963729`). The code does not change weights or truncate the prompt. The 700 tok/s prefill and 80 tok/s decode goals remain open.

The automatic run logged 4,320 prefill ANE calls and 506 decode calls. The last chunk remained eligible for all 30 GDN layers. The GPU timing counters attributed 29.5 s of prefill work to the trunk and 19.9 s to MoE. For decode, the expert path requested 290 MB per verification cycle. These counters can overlap. At the measured 4.64 tokens committed per cycle, 80 tok/s would require roughly 58 ms per cycle. The measured median was 256.5 ms.

### Shorter controls and tradeoffs

- The first optimized build selected 4,544 MiB without an explicit cache argument at 16K. Its short code prompt measured 21.54 cold and 22.01 warm tok/s under serious thermal pressure. With the same context cap, the deliberately oversized 18K prompt was rejected before inference. The app exits normally on this error, so automated runs should check the log for errors and the expected result lines.
- With seeding off on a 4,067-token prompt, the engine read 86.16 MB of experts per decode token, hit 63.4% of the cache and generated 14.38 tok/s. Forcing 48 slots per empty layer copied 1,238 MiB, reduced reads to 66.26 MB/token and reached 73.3% hits and 17.23 tok/s. The output hashes matched. Prefill took 11.67 s with seeding and 10.07 s without. Both runs reported serious thermal pressure. Seeding stays off by default for shorter prompts.
- In the initial cache-size sweep on the unmodified executable, the 62-token code prompt reached 41.06 cold and 51.90 warm tok/s with 4,544 MiB at fair thermal pressure. At 4,800 MiB, the nominal run measured 32.76 cold, then 38.41 and 24.97 warm. Cache size, generated sequences and thermal conditions can all affect throughput.
- Under serious thermal pressure the initial warm code run with a synchronous Accelerate projection generated 18.34 tok/s using 14.91 CPU ms/token. The GPU projection generated 26.00 tok/s using 11.07 CPU ms/token with the same output hash. This trial does not justify turning on Accelerate by default.
- Two Power Profiler traces of the short code command (three runs each) took 18.43 s before and 23.50 s during development. After removing duplicate samples, CPU instructions totaled about 62.6 and 67.9 billion. The later trace reported less CPU and GPU impact over its samples but ran longer. The phone was charging, so battery drain was unavailable. The measurements cannot establish a joules/token improvement.

On the Mac, 57 paired split decode cases agreed with serial attention within 2.09e-7 absolute error. Sixteen sampled NAX prefill cases stayed within 1.10e-4 of the CPU reference. Invalid padding after the end of the live value cache was filled with NaNs to detect accidental use.

A separate comparison on the M6 against the pre-change Metal source returned identical outputs in nine full-size prefill cases. The three shapes used by the 17,847-token run summed to 693 ms before and 434 ms after for one attention layer on that Mac. These times exclude projection, routing, model loading and decode.

## Follow-up checks

All of the following 17,847-token runs passed the retrieval check and produced token hash `32d08002dd963729`. The phone was under varying thermal pressure. Compare logical reads directly. Speed comparisons across these single trials are tentative.

| Trial | Initial thermal state | Prefill tok/s | Cold decode tok/s | Prefill reads GB | Decode reads MB/token |
| --- | --- | ---: | ---: | ---: | ---: |
| Earlier three-pass build after cooling | fair | 423.88 | 15.19 | 30.257 | 68.33 |
| Paired decode and asynchronous Accelerate, mode 2 | fair | 390.93 | 10.14 | 30.257 | 67.97 |
| Paired decode, independent buffers | serious | 295.00 | 12.81 | 30.257 | 56.63 |
| Same binary, borrowed buffers | serious | 259.27 | 12.66 | 30.257 | 67.75 |
| First 8,960-token pass test | serious | 213.90 | 7.22 | 20.178 | 71.88 |
| Updated attention, 8,960-token pass after four minutes idle | serious | 309.44 | 10.45 | 20.178 | 72.30 |
| Same binary, default 6,016-token pass after further profiling | serious | 209.05 | 7.69 | 30.257 | 68.39 |

Independent buffers retained 1,802 MiB of experts, compared with 1,087 MiB with borrowed buffers. Decode reads fell 16.4%, but the time for 47 tokens only fell from 3.71 to 3.67 seconds. The extra copies and memory cost keep this option experimental. The wider path used 8,960 + 8,887 tokens and retained 820 MiB of experts. Its main benefit was eliminating one complete read of the expert slabs. The final pair used different rest intervals. The second run followed a Core AI trace and a one-token smoke test, and the phone remained under serious thermal pressure. A sustained speed improvement for either layout is unproven.

At the 80 tok/s target, even the lowest measured long-context cold read rate of 56.63 MB/token implies 4.53 GB/s of expert requests. The legacy counter reported an optimistic 2.74 GB/s. Reducing misses matters even if compute overlaps every read. For the prefill target of 700 tok/s, 17,847 tokens must complete in 25.50 s. The fastest observed run spent 42.10 s in prefill, with 23.66 s attributed to trunk GPU work and 16.10 s to MoE GPU work. These are separate diagnostic counters and may overlap.

The asynchronous Accelerate test executed 14 projections in 172 ms total and spent 6 ms waiting for those tasks. A separate 4,067-token Time Profiler trace showed `cblas_sgemm$NEWLAPACK` called from the layer prefix. The Neural Engine instrument reported 13 cached model loads. Those events establish neither AMX instruction use nor ANE execution time. Accelerate is opt-in.

On the M6, pairing queries reduced the T=6 split attention time at position 17,847 from 1.19 ms to 0.71 ms. A separate 256-byte rescale buffer allowed the next QK tile to start without waiting on the previous value projection. The nine full-size prefill comparisons with the preceding shader were bit-identical. The three relevant shapes summed to 460 ms before and 423 ms after for one attention layer in one run. The two larger shapes (8,960 and 8,887) also matched exactly. These GPU timings exclude the rest of inference.

### Trace evidence

The following command records the actual function calls. The `prefill2k` argument selects a built-in workload. Its name is approximate. Use the larger benchmark above to measure throughput.

```sh
xcrun xctrace record --template 'Core AI' --device "$DEVICE" \
    --time-limit 60s --output "$DD/functions.trace" \
    --env MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 --env Q4H_ACCELERATE_PLE=2 \
    --launch -- com.anemll.forge -hybrid_full -max_ctx 16384 \
    -moe_cache_mib 4544 -prompt prefill2k -n_gen 16 -runs 1 -autoexit
xcrun xctrace export --input "$DD/functions.trace" \
    --xpath "/trace-toc/run[@number='1']/data/table[@schema='CoreAIProfile']" \
    --output "$DD/functions.xml"
```

Counting only `Function Execute` rows gave 948 Core AI calls. The 750 p128 and 30 p32 calls each covered 30 distinct GDN layer functions. The trace also contained 48 T6 GDN calls including the prefill tail, plus 120 T6 shared-expert calls across all 40 shared-expert functions. Nested MPSGraph events describe the same work. Summing nested scopes would double count it. The separate ANE hardware table exposed cached loads only.

A signed Release one-token smoke test produced one token from prefill and correctly reported zero decoded tokens, zero decode reads and zero decode throughput.

## Draft expert experiments

The default 128-slot cache takes 216 MiB. In each experiment, the GPU can use the raw eight routed IDs to compute the shared expert and routed MoE, combine the results and produce the next draft in the same command buffer as the router. The target model still verifies every draft. Only the MTP draft layer uses this path. The cache hit counter covers CPU lookups, so a displayed MTP hit rate of 0% can also mean no lookups were needed. Check the `MTP direct drafts` count. The mapped option can trigger file faults that do not appear in the explicit read total.

For a light check before launching a full trial, run the following with no inference in progress.

```sh
xcrun devicectl device process launch --device "$DEVICE" --console \
    --environment-variables '{"MPSGRAPH_ANE_BONDED_COMPILE_MODE":"2"}' \
    --timeout 30 com.anemll.forge -- -hybrid_full -thermal_probe -autoexit
```

For the following trials, a fresh process started only when the probe returned `fair` or `nominal`. Check the benchmark's own thermal state as well. Long runs can become throttled during prefill.

| 62-token code prompt, 4,544 MiB cache | Cold tok/s | Warm tok/s | Warm draft ms/cycle | Warm CPU ms/token | Warm app footprint MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mapped draft layer | 35.65 | 43.50 | 9.7 | 9.32 | 5,410 |
| Default draft cache | 33.66 | 40.08 | 8.5 | 7.58 | 5,675 |

All four stages were fair. The mapped option executed 262 drafts with no CPU cache lookups. Warm token hashes differed and the model committed 3.97 versus 3.26 tokens per cycle, so throughput alone cannot establish a benefit. The footprint is process memory reported by iOS and excludes some clean file-backed pages.

An experimental extension to four trunk layers plus the draft layer on the 17,847-token workload produced the expected hash but only 1.66 decode tok/s. The explicit prefill counter dropped to 26.709 GB while 3.548 GB of expert requests moved to mapped views. The trunk extension was removed.

With all 256 draft experts resident (432 MiB), the 17,847-token prompt ran at 375.35 prefill and 13.37 cold decode tok/s. The phone started fair and ended serious. All 48 drafts used direct routing, 40 were accepted and the output hash matched. Draft time was 26.3 ms/cycle versus 24.8 ms/cycle for the earlier 423.88 tok/s run with the default cache. The resident trial requested 63.38 MB per decode token, but filling the cache raised total explicit reads to 33.69 GB from 33.47 GB across prefill and decode. Both draft experiments remain opt-in.

## Preserving prefill output for draft KV

After the language head finishes, the engine hands the final residual buffer to the draft layer and reuses the expired PLE key buffer as scratch. This saves a copy of 8,192 floats per prompt token, or 557.7 MiB across 17,847 tokens. The original copy remains for wavefront execution and incompatible buffer sizes. The host test checks three successive handoffs with a short final pass and the wavefront fallback.

During draft KV catch-up, the CPU prepares at most 128 tokens at a time. It can fill the idle convolution buffer while Metal reads the previous batch, alternating inputs and waiting before either is reused. Small batches and wavefront execution keep the serial path.

The first run with the handoff used `Q4H_PF_TWO_PASS=1` and `Q4H_ACCELERATE_PLE=2` with serial draft KV catch-up. It started fair and ended serious. Prefill took 46.02 s (387.82 tok/s), including 762 ms of draft KV catch-up. Decode took 14.29 s (3.29 tok/s) despite a 161.5 ms median verification cycle. The mean was 1,299 ms across 11 cycles. The hash matched, but the run showed long stalls. The cause of those stalls is unresolved. Both settings were opt-in on that build.

## Decode limits

A verification batch of up to six rows can return up to five accepted drafts and one target prediction. The CLI and chat now limit the drafts to the smaller of the remaining output and context budgets minus one. The target alone predicts the final token when just one slot remains. In that case the engine also fills the missing draft KV entry for the input token. A tentative end token stops speculation and the target decides whether generation ends.

Earlier 48-token long-prompt runs could commit 51 tokens in decode while returning only 47 after the first token. The reported earlier throughput used the 47 returned tokens, but the model performed extra work and advanced the history beyond the displayed answer.

On the phone, `-prompt code -n_gen 2 -runs 1` generated IDs `[2, 15240]` both with MTP5 and with `-mtp 0`. The MTP5 run recorded one verification cycle, zero drafts and one committed token. Both requested 46.851 MB in decode.

## Matched runs with the decode limit

The following runs used one signed Release binary with the buffer handoff, pipelined draft KV and bounded speculation. Each fresh process started fair after cooling and ended serious. The 6-layer default went first, followed by the control. Both produced the reference 48-token hash, with 36 of 44 drafts accepted in 11 decode cycles. The control used the same settings as the initial matched comparison above.

| 17,847 prompt tokens, 47 decoded | Fixed control | Automatic |
| --- | ---: | ---: |
| Prefill tok/s | 371.68 | 376.93 |
| Decode tok/s | 9.44 | 13.00 |
| Prefill + decode elapsed | 53.00 s | 50.96 s |
| ANE calls (prefill + decode) | 4,914 + 506 | 4,320 + 506 |
| Prefill expert reads | 50.415 GB | 30.257 GB |
| Decode expert reads per token | 83.608 MB | 67.141 MB |
| Decode expert hit rate | 65.0% | 72.6% |
| Process CPU time, estimated from rounded counters | 6.91 s | 7.12 s |

The automatic path read 38.5% fewer expert bytes overall (33.41 versus 54.34 GB). It finished 3.8% sooner. Prefill throughput was 1.4% higher and decode throughput 37.8% higher in this pair. CPU time rose about 3%. Single trials under throttling cannot establish sustained speed or battery savings. In particular, both runs already used the buffer handoff and pipeline, so this comparison does not isolate either change.

For the default run the prefill timing attributed 25.98 s to trunk GPU work and 18.45 s to MoE GPU work. Draft KV took 596 ms. Reaching 700 tok/s requires 25.50 s for all prefill work. Decode at 80 tok/s allows only 53.4 ms per verification cycle at 47 tokens in 11 cycles. The engine requested 286.9 MB per cycle. The main model alone spent 102.2 ms per cycle on reads, nearly twice the entire time budget.

### More ANE layers on Duo

Only the `-ane_layers` argument changed from the automatic configuration above. Each process started fair and ended serious. The 15-layer test ran before the 9-layer test. Every run streamed or retained all 30 GDN layers during long prefill, recorded 4,320 prefill calls, used all 40 ANE shared experts in decode, and passed the reference hash and commit checks.

| Resident GDN layers | Footprint at ready | Prefill passes | Prefill tok/s | Decode tok/s | Decode ANE calls | Process CPU seconds |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 537 MB | 3 | 376.93 | 13.00 | 506 | 7.12 |
| 9 | 955 MB | 3 | 369.56 | 10.50 | 539 | 7.92 |
| 15 | 1,377 MB | 5 | 367.40 | 9.84 | 605 | 7.34 |

The phone had two T6-only chunks for the 6-layer configuration. Requesting more resident GDN layers used the larger p128 bundles. The 9-layer run still qualified for 6,016-token passes, while the 15-layer run dropped to a 4,224-token cap and requested 50.415 GB of prefill weights. Decode spent 18.5, 34.5 and 51.2 ms per cycle in the GDN host timing interval for 6, 9 and 15 layers. These single trials favor retaining the 6-layer default. A future higher-residency comparison would benefit from T6-only bundles for the additional layers.

## Larger expert groups and attention rescaling

On iOS the large-tile NAX path gathers routed activations into expert order once, reusing the down-projection buffer. Each threadgroup computes 32 output channels for up to 64 routed tokens with a reduction step of 64. The down projection scatters results into token order before the original top-8 reduction. The old kernels remain available for smaller tiles, partial hit/miss batches, incompatible buffers and missing pipelines.

The host test runs the production route planner and both paths with synthetic IQ2_S gate and up weights and IQ3_S down weights. It checks the permutation, nonzero offsets, edge guards and every reduced float for six lengths between 2,048 and 8,193. All matched. In one M6 run the 3,072-token tile took 18.84 ms with the original path and 14.65 ms with the packed path.

The first phone test covered only 57 tiles because the streamed ANE path had separate route grouping. After sharing the planner, the phone used 237 packed tiles for the same 17,847 tokens. A temporary diagnostic ran both versions twice in alternating order on the first tile of layers 0, 8, 16, 24, 32 and 38 in each pass. It used the actual routed inputs and model weights, including mixed IQ1, IQ2 and IQ3 formats. All 111,673,344 compared outputs agreed. GPU time summed over the 18 paired samples fell from 1,185.25 to 1,025.27 ms (13.5%). Every pair favored packing. The diagnostic added work to prefill and is excluded from end-to-end speed comparisons.

The attention kernel also skips rescaling when all 16 online softmax multipliers in a query pair are exactly one. Both simdgroups check all 16 rows. A single change triggers the original update. A test forces an unchanged maximum across two key tiles and then a larger score in just the last row. All 20 CPU-reference prefill cases stayed within 0.00012 absolute error. Nine full-size M6 comparisons against the preceding shader matched exactly. Summing the three shapes of the long prompt for one attention layer, the original and updated shaders took 443 and 336 ms in one trial. Reversing dispatch order gave 421 and 364 ms respectively. These timings cover one attention kernel on the Mac.

### History-assisted drafts

With a lookup threshold configured, the engine matches the suffix of committed history plus the current input and any neural drafts against earlier tokens. The longest matching suffix wins, with ties resolved in favor of the most recent occurrence. A span must cover all remaining draft positions. The full target model verifies every token and the committed portion alone enters KV catch-up. The CLI reports the proposed and accepted lookup tokens separately in `HISTORY`. These counts are a subset of `MTP5 STATS`.

### End-to-end follow-up on Duo

These single-process observations used a 4,416 MiB expert cache, 32K context, six resident GDN layers, and 48 output tokens. Each passed the reference hash, retrieval, and 47-token commit checks. All started fair and ended serious. Each packed run below used the new kernels on 237 tiles.

| Trial | Prefill tok/s | Decode tok/s | Decode reads MB/token | Process CPU seconds | End of decode footprint MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous automatic build with decode limit | 376.93 | 13.00 | 67.141 | 7.12 | 4,305 |
| Packed experts with four-token history lookup, before rescale change | 409.74 | 11.27 | 67.111 | 7.13 | 4,556 |
| Updated default with packed experts and rescale check | 400.54 | 13.08 | 66.192 | 7.27 | 3,966 |
| Same build with Accelerate and independent buffers | 411.86 | 13.33 | 55.470 | 7.42 | 5,109 |

History lookup proposed 16 of the 45 draft tokens, nine of which the verifier accepted. The answer took 12 cycles instead of 11. This option stays off. The default and final trials each took 4,320 ANE prefill calls and 506 ANE decode calls.

For the final trial add `"Q4H_ACCELERATE_PLE":"2","Q4H_PF_INDEPENDENT":"1"` inside the launch environment JSON, retaining bonded mode 2. The Accelerate projection ran 14 times (137.68 ms in GEMM, 1.12 ms waiting). Core AI and Metal activity and the Accelerate calls are verified. Hardware AMX dispatch is unconfirmed. Separate buffers retained 1,745.6 MiB of experts versus the default 1,087.4 MiB. This reduced decode read requests by 16.2% at a cost of 1,143 MB higher reported footprint and slightly more total process CPU time. The two settings changed together, so the rate difference cannot be attributed to either alone. Neither energy savings nor a sustained throughput improvement is established.

The combined run spent 43.33 s in prefill and 3.52 s decoding. To reach the throughput targets for this prompt those times must fall to 25.50 s and 0.588 s. At 55.47 MB per decoded token, 80 tok/s would request 4.44 GB/s. Even the optimistic legacy estimate of 2.72 GB/s would require reducing the read budget to 34 MB/token or less at full overlap.

## Duo cache and two-pass follow-up

The final prefill tile already contains the weights for the whole layer. To decide which experts to retain, a temporary diagnostic collected the previous 256 prompt routes and the actual verification routes per layer. Replaying the layer caches reproduced the 77.5% hit rate on the long prompt. With the same starting slot counts, counting the last 40 tokens instead of 64 reduced the predicted trunk misses from 2,446 to 2,248. On the related 4,067-token prompt the counts fell from 2,794 to 2,667. Both prompts use the retrieval template. These are replay estimates for the trunk alone. The device counters below include the draft model. The route diagnostic is absent from the app.

For verification batches of up to eight tokens, Metal can now bind the populated prefix of each layer's cache. The view starts at the preceding page boundary. The residual offset in the shader keeps each weight address unchanged. The cache grows its view in groups of 16 slots, bounded by the layer capacity. Failure to map a view keeps the original buffer and offset. The MTP slab is separate. This change aims to reduce work mapping the cache at decode startup. The observed timings do not isolate the cost of page decompression.

The NAX attention kernel now computes scores for 64 keys between threadgroup barriers. It keeps two sets of scale factors and applies normalization and value accumulation in the original order, 32 keys at a time. The 64-key and 32-key kernels agreed on every output of 25 Mac cases, including a partial tile followed by NaNs and a change in just one running maximum. Maximum error against sampled CPU rows was 0.000104. An additional comparison with the previous shader found zero maximum absolute difference across 218,480,640 values in eight large cases. For one attention layer at the two long-prompt shapes, Mac GPU time summed to 304.2 ms versus 357.7 ms. A separate prototype that changed the normalization order produced small numerical differences and was discarded.

### Cold device results

All rows use 17,847 prompt tokens, a 32K context, 4,416 MiB of expert cache and a 48-token answer. Each process started fair and finished serious. All passed the full hash, passkey and commit checks. The timings are single trials. Each used 4,320 prefill and 506 decode ANE calls.

| Configuration | Prefill tok/s | Decode tok/s | Expert reads GB total | Decode MB/token | CPU ms/decode token | CPU seconds total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous automatic build | 400.54 | 13.08 | 33.37 | 66.192 | 44.22 | 7.27 |
| Previous Accelerate and separate buffers | 411.86 | 13.33 | 32.86 | 55.470 | 42.91 | 7.42 |
| 40-token window, 64 slots, 1,280 MiB reserve | 418.16 | 13.73 | 32.24 | 42.099 | 43.55 | 7.28 |
| Two passes, three pipeline tiles per pass | 428.37 | 13.38 | 22.48 | 48.880 | 44.94 | 8.04 |
| Plus per-layer decode views | 438.65 | 19.66 | 22.49 | 49.282 | 25.24 | 7.33 |
| Plus 64-key NAX attention | 436.01 | 19.93 | 22.49 | 49.175 | 24.39 | 6.95 |
| Automatic settings before the first-cycle experiments | 432.44 | 19.93 | 22.50 | 49.314 | 24.71 | 7.30 |

The automatic run needed no tuning flags in the command above. The app reported `keys=64 duo=1 layer_views=1`, `step_cap=8960`, two buffers with no borrowed space, 236 packed tiles and a 1,994.9 MiB initial cache fill. Accelerate ran 13 projections in 142.52 ms, with less than 0.01 ms of logged join time. The first verification cycle took 642.6 ms and the median was 180.9 ms. The reference answer required 11 cycles. The first cycle alone exceeded the 587.5 ms budget for all 47 tokens at 80 tok/s.

The 32-key and 64-key trials with per-layer views both spent about 6 ms per cycle in the pre-ANE interval. The preceding full-cache trial took 32.5 ms in that interval. The change from 32 to 64 keys reduced reported prefill trunk GPU time from 21.75 to 20.91 s, but prefill elapsed increased from 40.69 to 40.93 s. The hardware, operating system, and thermal transitions can affect several timings together.

The same app ran the 62-token code prompt twice at 16K context and 4,544 MiB with a 96-token output limit. The cold and warm outputs had the same hash, `59c54f518dd3bf4f`. The engine committed 95 tokens after the first token in each run. It was thermally serious throughout, so the 22.18 cold and 23.76 warm decode tok/s only establish that both paths completed.

### Same-binary control

For the control, add `"Q4H_DUO_AUTO":"0","Q4H_QSA_KEYS":"32","Q4H_PREFILL_SEED_WINDOW":"64"` to the launch JSON. Keep bonded mode 2, the prompt, generation limit and memory settings unchanged. The same verifier accepts multiple logs and reports the elapsed time, process CPU seconds, logical read totals and output checks for each run.

| Same signed binary, fresh processes | Control | Duo automatic |
| --- | ---: | ---: |
| Pass sizes | 6,016 + 6,016 + 5,815 | 8,960 + 8,887 |
| Prefill tok/s | 416.81 | 432.44 |
| Decode tok/s | 14.15 | 19.93 |
| First verification cycle | 1,236.7 ms | 642.6 ms |
| Median verification cycle | 209.4 ms | 180.9 ms |
| Elapsed prefill and decode | 46.139 s | 43.628 s |
| Logical expert reads | 33.39 GB | 22.50 GB |
| Decode read requests | 66.581 MB/token | 49.314 MB/token |
| Trunk expert hit rate | 71.3% | 80.6% |
| Process CPU time per decode token | 38.78 ms | 24.71 ms |
| Process CPU time for both stages | 6.69 s | 7.30 s |
| End of decode footprint | 4,012 MB | 5,075 MB |

Duo automatic ran first, followed by a short cold and warm check and a cooldown before the control. Both long runs started fair and ended serious. Both retrieved the key, returned the same 48-token hash and committed exactly 47 tokens in 11 cycles. Automatic accepted 36 of 44 proposals and the control accepted 36 of 41. Automatic prefill was 3.75% faster and decode was 40.8% faster. The two stages took 5.44% less elapsed time in total. The first cycle accounted for about 62% of the decode time saved.

The automatic path requested 32.6% fewer expert bytes. CPU time per decode token fell 36.3%, while the extra prefill work raised total CPU time by 9.1%. The end-of-decode footprint grew by 1,063 MB. These measurements do not establish a change in joules per token. The default favors elapsed time and fewer read requests.

Reaching 700 tok/s would require prefill to fall from 41.27 to 25.50 seconds. At 80 tok/s, the measured decode read requests would require 3.95 GB/s before accounting for compute. The optimistic legacy estimate of 2.99 GB/s allows about 37.4 MB per token with perfect overlap. The verifier rejects the current run with `--require-target`.

A following run with `-spin_us 0` and otherwise automatic settings measured 436.94 prefill and 20.02 decode tok/s. It used 7.15 CPU seconds and requested 22.46 GB of expert weights. It passed the reference hash and accepted 36 of 41 drafts. The automatic run proposed three more drafts. The small difference in speed cannot be attributed to polling alone, so the default is unchanged.

## First verification cycle

Set `Q4H_PROFILE_CYCLES=1` in the launch environment to log the number of tokens, elapsed time, process CPU time, expert I/O time, logical expert bytes and draft time per verification cycle. Time is in ms and reads are in decimal MB. I/O and draft timings can overlap other work. The verifier checks sequence numbers, token totals, request bytes and elapsed time when these records are present. The first cycle is included in the overall rate.

The three switches for scratch, PLE and dense weight preparation default to enabled on the automatic cold Duo two-pass path. Set all three to 0 to reproduce the previous automatic configuration.

On the final independent pass, `Q4H_TRIM_PLE=1` lets the engine release the layer-1 key and value projections after the layer-3 routes are ready. The live residuals stay intact. Only 128 rows of workspace are needed to update the draft KV cache. The automatic run released 346 MiB early and retained 2,401.9 MiB of experts, compared with 1,994.9 MiB before this change. Borrowed buffers, unfinished Accelerate projections and earlier passes are excluded.

With `Q4H_WARM_DECODE=1`, the draft update retains the final hidden rows separately and switches the other large allocations back to decode size. It reads a byte per page of the dense weight mappings concurrently with the draft projection, then joins the worker before returning. Mapped reads are excluded from the explicit expert counters. When the optional `Q4H_MTP_DIRECT=2` loader is also selected, it can use the released space, subject to the existing 3 GiB check.

`Q4H_PF_LAZY_SCRATCH=1` lets the first writer fault in pages of the large independent scratch buffers. The allocation step fell from 225.2 ms to 0.3 ms in the instrumented trials. That moves some work into the first layer, so compare the full prefill time.

Every row below used the 17,847-token workload, started fair and ended serious. Each emitted the reference hash, verified 47 commits, and had 4,320 prefill and 506 decode ANE calls. Both automatic runs omitted per-cycle logging. These are single observations with different amounts of memory compression and throttling.

| Trial | Prefill tok/s | Decode tok/s | First cycle ms | Decode MB/token | CPU seconds | Total elapsed s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous automatic | 432.44 | 19.93 | 642.6 | 49.314 | 7.30 | 43.628 |
| Release PLE scratch | 416.23 | 20.35 | 676.6 | 42.607 | 7.44 | 45.187 |
| Release scratch and copy experts with a second Metal queue | 431.84 | 20.82 | 626.8 | 41.671 | 7.01 | 43.586 |
| Release scratch and warm both dense and expert pages on CPU | 427.43 | 22.40 | 473.1 | 42.838 | 9.27 | 43.852 |
| Release scratch, copy on the MoE command buffer and warm dense pages | 395.12 | 15.89 | 502.3 | 42.553 | 7.83 | 48.127 |
| Release scratch, warm dense pages and load 256 draft slots | 424.80 | 18.38 | 574.3 | 37.949 | 7.85 | 44.569 |
| Release scratch, warm dense pages and fault scratch on demand | 433.74 | 20.51 | 519.2 | 42.198 | 7.18 | 43.438 |
| Signed Release with all three changes enabled automatically | 434.32 | 21.27 | 519.4 | 41.872 | 6.78 | 43.302 |

The new automatic run reduced first-cycle time by 123.2 ms and logical read requests per decoded token by 15.1% versus the previous automatic build. The median cycle was almost unchanged at 180.7 ms. Both runs accepted 36 drafts, with 41 proposed in the new run and 44 in the previous one. The dense page warmup took 60.7 ms and finished before the draft update. Accelerate completed 13 projections in 121.63 ms. The log does not identify whether Accelerate used AMX.

Two experimental Metal copy paths were removed. The second queue produced implausibly low footprint readings after copying more than 2 GiB, which undermined the memory check. The asynchronous copy on the MoE command buffer slowed both stages. Touching all cached expert pages on the CPU produced the fastest decode but added 290.5 ms of waiting and increased total CPU time and elapsed time. The default touches only dense pages. The optional `Q4H_MTP_DIRECT=2` path reduced demand reads during decode, but it also loaded about 453 MB of draft weights up front and ran more slowly.

The CPU and logical byte counters are indicators of work. They omit some costs, including energy used by the ANE, GPU, memory compression and mapped reads. No joules per token were measured.

### Same-build check of the final three changes

The automatic run above went first. After cooling back to fair, the same executable ran with `Q4H_TRIM_PLE=0`, `Q4H_WARM_DECODE=0` and `Q4H_PF_LAZY_SCRATCH=0`. Both returned the reference tokens. The control accepted 36 of 44 proposals.

| Metric | Three changes disabled | Automatic |
| --- | ---: | ---: |
| Prefill tok/s | 438.34 | 434.32 |
| Decode tok/s | 20.57 | 21.27 |
| First verification cycle | 611.3 ms | 519.4 ms |
| Median verification cycle | 178.4 ms | 180.7 ms |
| Logical MB per decode token | 48.885 | 41.872 |
| End of decode footprint | 5,057 MB | 5,159 MB |
| Process CPU time | 6.89 s | 6.78 s |
| Elapsed prefill and decode | 43.000 s | 43.302 s |

The changes improved decode by 3.4% and reduced logical reads per decode token by 14.3%. Prefill was 0.9% slower in this pair and total elapsed time increased by 0.302 s. First-cycle savings exceeded the overall decode time saved. The steady-state median did not improve.

## Power Profiler

Instruments can launch the app without returning its console output to the Mac. The optional `-benchmark_log_id` takes a fresh UUID and redirects stdout to a new file under the app's temporary directory. It rejects invalid IDs and refuses to overwrite a file. Match the exported XML and log to the same app launch. For a fresh trace, reuse the `DEVICE` and `DD` settings above.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
id="$(uuidgen)"
base="$DD/$id"
xcrun xctrace record --template 'Power Profiler' --device "$DEVICE" \
    --time-limit 100s --output "$base.trace" --env MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 \
    --launch -- com.anemll.forge -hybrid_full -benchmark_log_id "$id" \
    -max_ctx 32768 -moe_cache_mib 4416 -prompt prefill18k -n_gen 48 -runs 1 -autoexit
xcrun devicectl device copy from --device "$DEVICE" --domain-type appDataContainer \
    --domain-identifier com.anemll.forge --source "tmp/forge-$id.log" --destination "$base.log"
xcrun xctrace export --input "$base.trace" \
    --xpath "//trace-toc/run/data/table[@schema='ProcessSubsystemPowerImpact']" \
    --output "$base-ProcessSubsystemPowerImpact.xml"
python3 verify_duo_benchmark.py --power "$base.log"
```

The verifier filters for one AnemllForge process, removes exact duplicate samples, rejects overlapping intervals within each subsystem and reports covered time. It sums CPU instructions and weights each subsystem impact score by the duration of that sample. Compare scores only within the same subsystem. The intervals include startup and can miss part of the last second or more. They have different boundaries for CPU and GPU. The trace lacks a separate ANE impact series. These scores cannot be converted to joules or added together to estimate total energy.

### Measured impact on Duo

The automatic run went first. The control used the same signed binary and added `--env Q4H_DUO_AUTO=0 --env Q4H_QSA_KEYS=32 --env Q4H_PREFILL_SEED_WINDOW=64` before `--launch`. This disables the broader Duo optimizations, including per-layer views, the two-pass prefill schedule and automatic Accelerate. Both runs started fair and ended serious, retrieved the passkey, matched the 48-token hash and accepted 36 of 41 drafts. The logs confirmed two passes and 2,401.9 MiB seeded for automatic, versus three passes and 1,087.4 MiB for control.

| Power Profiler measurement | Control | Automatic |
| --- | ---: | ---: |
| Prefill tok/s | 407.10 | 380.31 |
| Decode tok/s | 12.41 | 17.31 |
| Elapsed prefill and decode | 47.626 s | 49.642 s |
| Expert read requests | 33.37 GB | 22.14 GB |
| Process CPU time during inference | 7.80 s | 8.76 s |
| Sampled CPU instructions | 58.44 billion | 57.28 billion |
| CPU impact × sample duration | 123.27 over 50.99 s | 126.25 over 51.99 s |
| GPU impact × sample duration | 1,074.16 over 49.58 s | 980.64 over 50.57 s |

The automatic configuration reduced logical reads by 33.7%, sampled CPU instructions by 2.0% and duration-weighted GPU impact by 8.7%. CPU impact increased by 2.4% and inference took 2.016 s longer. In both `SystemPowerUsageLevel` exports iOS reported that the device was connected to power and battery drain was unavailable. This one pair shows mixed results. The results include profiler overhead and thermal throttling.

The build used for profiling also completed the 62-token code prompt twice with a 96-token generation cap. Both runs committed exactly 95 decode tokens. The first 16 token IDs matched, then the wording of a code comment diverged. The cold and warm rates of 32.74 and 24.71 decode tok/s have different output hashes and cannot be compared as identical workloads.

## Fused expert projections

During packed prefill the GPU now reads the input tile once to compute 32 gate and 32 up channels together. The down projection computes 64 output channels at a time. Each product uses a 32-route multiply if at most 32 routes remain in an expert group, otherwise 64. The largest output tile uses 16 KiB of threadgroup storage. The new host test distribution covers all widths from 1 through 64. It also checks that the packed encoder still uses half precision scratch when a separate 32-route pipeline is missing.

In grouped decode, each SIMD group reads its own input values directly into registers. The kernel selects a specialized loop for the actual number of routes in each group, from one to four. `test_moe_decode` compares the reduced output for split hits and misses to the existing eight-route kernels in a single dispatch sequence. It tests mixed widths, all singletons and all full groups with nonzero offsets and all eight expert formats.

Temporary device diagnostics timed old and new kernels twice each in alternating order on the same data. The prefill trial used the first 2,944-token tile of layers 0, 5, 10, 20, 25, 30 and 38 in both passes. Of 7,012 expert groups, 1,995 fit the smaller product. The decode trial warmed the inputs first, then used six-token batches from 11 layers, including groups that had required reads. This measures the kernels with weights available. The time to fetch missing weights and the overlap between I/O and computation are excluded.

| Duo paired samples | Prefill | Decode |
| --- | ---: | ---: |
| Faster pairs | 14 of 14 | 77 of 77 |
| Output floats compared | 84,410,368 | 946,176 |
| Different values | 0 | 0 |
| Sum of previous mean GPU times | 977.81 ms | 73.43 ms |
| Sum of new mean GPU times | 814.59 ms | 57.01 ms |
| Reduction in sampled GPU time | 16.7% | 22.4% |

These percentages apply to the sampled expert operations only. The extra diagnostic dispatches were removed before measuring throughput.

### Cold launches after removing diagnostics

All runs started fair, ended serious, and matched the reference hash. Each used 4,320 ANE calls during prefill and 506 in decode, with 36 accepted drafts. There were 41 proposals in the first two runs and 44 in the third.

| Signed Release configuration | Prefill tok/s | Decode tok/s | GPU trunk s | GPU experts s | CPU s | Elapsed s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Before expert kernel updates | 434.32 | 21.27 | 21.30 | 17.85 | 6.78 | 43.302 |
| Fused prefill only | 456.42 | 20.94 | 21.23 | 15.68 | 6.62 | 41.347 |
| Fused prefill and grouped decode | 461.16 | 21.26 | 21.30 | 15.22 | 6.60 | 40.911 |

Prefill throughput increased by 6.2% across the three builds. The measured end-to-end decode rate barely changed. Kernel savings can overlap SSD reads and the ANE shared expert. The 47 decoded tokens still required 2.210 s, versus a budget of 0.588 s at 80 tok/s.

### Attention tile experiments

The 128-key variant uses four SIMD groups per query pair. Each group computes 64 output dimensions. All four share 12,544 bytes of score, probability and scale storage. The input layout and 32-key normalization order stay the same. On M6, all eight full-size comparisons with 64 keys were bit-identical. For the 8,960 and 8,887 token passes the sum for one attention layer fell from 317.3 to 286.7 ms. These times exclude the other layers and come from the Mac.

On the phone, two 128-key launches measured 420.20 prefill and 20.45 decode tok/s, then 431.58 and 19.50. The first run used an override, and the second used a trial automatic setting. Both were slower than the earlier 64-key launch. The 128-key variant remains opt-in via `Q4H_QSA_KEYS=128`.

To isolate attention work from expert latency and CPU waits, a diagnostic dispatched each kernel twice on the same query, key, value and gate tensors. The 64-key control used four 64-element dot products per head. The other two used a single 256-element product. The control ran first and last. The order of the middle two was reversed on layer 23. The GPU intervals below are averages in ms. All 146,202,624 output floats across the four inputs matched exactly.

| Layer | Query tokens | Start | 64 keys, depth 64 | 64 keys, depth 256 | 128 keys, depth 256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 8,960 | 0 | 216.396 | 206.386 | 208.820 |
| 23 | 8,960 | 0 | 277.665 | 243.496 | 233.125 |
| 3 | 8,887 | 8,960 | 836.617 | 750.845 | 679.442 |
| 23 | 8,887 | 8,960 | 896.820 | 710.395 | 689.273 |
| Total | | | 2,227.498 | 1,911.122 | 1,810.660 |

The isolated 128-key kernel used 18.7% less GPU time in this trial. The two complete 128-key runs also spent 17.83 and 17.25 seconds on experts, compared with 15.22 in the 64-key run. The observed changes in whole-prompt times cannot be attributed to attention alone. The paired harness has been removed.

The dispatch code now checks which dense library compiled successfully. When it falls back to Metal 3, all three prefill call sites use its two-token grid and 27,648 bytes of scratch. The host test exercises the fallback and NAX paths against CPU samples in 25 cases, and checks exact equality for every output across the four NAX variants.

With 64 keys and depth 256, the first standalone test measured 452.55 prefill and 21.31 decode tok/s. It passed retrieval and the reference hash with 36 of 44 drafts accepted, took 41.642 s in total and used 6.72 CPU seconds. The 64-key, depth-64 configuration remains the default because both changes to tiling improved isolated attention timings without improving full-prompt time. Use `Q4H_QSA_DEPTH=256` or `Q4H_QSA_KEYS=128` to reproduce the alternatives.

### Power Profiler after the expert changes

These runs used the same Power Profiler template, 17,847-token input, 4,416 MiB cache and signed Release configuration. The phone started fair and ended serious in each run. The trace covers more than the inference interval. CPU instructions and impact scores are per sampled launch. The first row is the previous automatic run in the [profiled comparison](#measured-impact-on-duo). All rows used 64-key attention with depth 64.

| Profiled build | Prefill tok/s | Decode tok/s | Inference s | CPU s | Billion CPU instructions | CPU score × s | GPU score × s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before expert changes | 380.31 | 17.31 | 49.642 | 8.76 | 57.28 | 126.25 | 980.64 |
| Fused expert kernels | 464.93 | 19.64 | 40.779 | 6.71 | 62.05 | 144.25 | 994.44 |
| Fused, `-spin_us 0` | 452.21 | 17.57 | 42.141 | 7.15 | 53.90 | 114.31 | 978.69 |
| Fused, `-spin_us 200 -poll_ns 24000` | 444.25 | 19.03 | 42.644 | 7.03 | 50.23 | 112.35 | 954.34 |
| Fused, repeat default polling | 439.55 | 15.47 | 43.641 | 7.74 | 56.73 | 125.24 | 990.07 |

These measurements do not isolate the impact of polling. The first four CPU samples of the fused default launch accounted for 20.9 billion instructions, compared with 9.4 billion without polling, 9.6 billion with the shorter window and 9.5 billion on the default repeat. This early difference exceeds the total instruction difference between the first default launch and the run without polling. The repeat also had slower SSD reads and GPU layers. The phone was connected to power in each trace.

### Metal event waits

The next signed build sampled the app's counters around each stage. Four successive launches used `-max_ctx 16384 -moe_cache_mib 4544 -prompt code -n_gen 24 -runs 3` and `Q4H_WAIT_EVENT` settings 0, 1, 1, 0. All 12 decodes committed 23 tokens and matched the returned sequence hash `56835c4fde12e3c3`. Each setting includes two cold and four warm runs. These are arithmetic means under serious thermal pressure.

| Decode wait | tok/s | CPU ms/token | Interrupt wakeups per run | Raw task energy per run |
| --- | ---: | ---: | ---: | ---: |
| Poll | 38.73 | 11.12 | 29,188 | 575,897,020 |
| Wait for event | 33.46 | 13.29 | 244 | 578,168,183 |

Waiting for the event reduced interrupt wakeups by 99.2% but also reduced throughput by 13.6%. The raw task energy measurements varied greatly across launches. The GPU counter did not advance. Wakeup reductions alone do not establish energy savings.

The `test_mtp_experts` executable also checks the wait path with a real Metal blit. It checks the buffer after each signal, covers the missing-event and forced command-buffer paths, and deliberately waits for an unsignaled value to exercise timeout and subsequent reuse.

### Long prompt with task counters

These fresh launches used the same signed build without Instruments, in the order listed below. Each started at fair and ended at serious. Each used bonded mode 2 and passed retrieval, generation length and token hash checks. Use the reproduction command above for automatic polling. For the event trial add `"Q4H_WAIT_EVENT":"1"` to the launch environment. The last run used the [control settings](#same-binary-control) with regular polling. The control also uses the fused expert kernels.

| Configuration | Prefill tok/s | Decode tok/s | Elapsed s | CPU s | Logical expert GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Automatic with event waits | 489.48 | 21.82 | 38.615 | 6.23 | 22.15 |
| Automatic polling | 460.37 | 21.51 | 40.952 | 6.59 | 22.14 |
| Control polling | 451.69 | 14.05 | 42.856 | 6.32 | 33.36 |

| Configuration | Prefill interrupt wakeups | Decode interrupt wakeups | Prefill raw task energy | Decode raw task energy |
| --- | ---: | ---: | ---: | ---: |
| Automatic with event waits | 360 | 337 | 7,500,672,083 | 2,266,045,735 |
| Automatic polling | 11,409 | 77,348 | 7,329,611,601 | 2,384,499,189 |
| Control polling | 577 | 76,880 | 8,202,746,072 | 2,559,269,539 |

The event run took 2.34 s less overall, with 2.31 s of the difference in prefill. The GPU trunk and experts alone accounted for 2.31 s less reported GPU time. The event path applies mainly to decode, so the timing difference cannot be assigned to waiting. Both runs accepted 36 of 41 drafts. The raw task energy change was −5.0% during decode and +0.5% across both stages. The option stays off by default.

With regular polling, Duo tuning cut the number of passes from three to two, increased expert seeding from 1,087.4 to 2,401.9 MiB and raised the verifier expert hit rate from 71.9% to 82.6%. The first cycle dropped from 1,200.4 to 516.5 ms and the median from 231.7 to 178.5 ms. The process used 4.3% more CPU time overall and held about 679 MB more memory at the end of decode. The iOS task energy delta fell 10.6% for prefill and 6.8% for decode. All three runs recorded 4,320 prefill and 506 decode ANE calls. The automatic polling run used 13 Accelerate projections. These counters cannot establish AMX dispatch, ANE occupancy or whole-device energy. The thermal transitions and run order limit conclusions from a single trial of each setting.

The default took 38.77 s to prefill against a budget of 25.50 s. Reported GPU times were 21.27 s for the trunk and 15.22 s for the routed experts. At 47 commits across 11 cycles, 80 tok/s allows 53.4 ms per cycle. The measured average was 198.7 ms, including 61.4 ms for main-model reads alone. Storage time overlaps other work. Even with full overlap at the legacy estimate of 2.90 GB/s the read budget is only 36.25 MB/token, compared with 41.68 MB/token observed. Reducing reads alone will leave the 125.6 ms GPU-layer interval to address.

The final 62-token code regression used `-max_ctx 16384 -moe_cache_mib 4544 -prompt code -n_gen 96 -runs 2`. Both runs returned hash `2639b79015967326` with exactly 95 decode tokens. They measured 33.03 cold and 22.20 warm tok/s under serious thermal pressure.

## Large prefill batches and single-query decode

All phone runs in this section used a cold app launch with the same 17,847 input tokens, 32,768-token capacity, 4,416 MiB expert cache and 48 returned tokens as above. The thermal check required nominal or fair before starting. Unless marked otherwise, the long runs went from fair to serious and passed the reference token hash and passkey checks. The original configuration used 4,320 prefill and 506 decode ANE calls. The p512 experiments below add prefill calls.

### Selecting the expert cache limit

These first two trials used the previous build with per-cycle and memory logging enabled. Only the upper limit on the number of experts retained per empty layer changed. The engine still checks available memory before each layer copy.

| Limit | Seeded MiB | Compressed MiB before warmup | Prefill tok/s | Decode tok/s | Decode MB/token | First cycle ms | Median cycle ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 80 | 2,881 | 2,997 | 465.83 | 21.91 | 36.20 | 540 | 169 |
| 96 | 3,142 | 3,295 | 461.77 | 21.33 | 34.20 | 612 | 158 |

Retaining up to 96 experts saved another 2.00 MB per decoded token. The first verification cycle took 72 ms longer and total decode time increased. The 80-slot setting limits that tradeoff. Actual cache capacity, memory pressure and the recent route distribution can all lower the number of experts retained.

### Kernel checks

- The wide Q8 projection computes the 260 down outputs in three 96-row groups instead of five 64-row groups. The up projection accumulates the four gated streams in registers. On a Metal Mac, the 8,960-token pair took 9.29 ms versus 12.46 ms in a sample. Small batches sometimes slowed down. The phone keeps the original kernels below 2,048 tokens.
- A temporary phone diagnostic compared both projection paths on the same intermediate activations. Seven comparisons matched, then the process crashed in the ANE input packer. The diagnostic had replaced a shared activation buffer with a tile-sized allocation while a later tile could still access it. The diagnostic was removed. Its timings are excluded.
- On the phone, wide projection with the 80-slot cap ran at 482.56 prefill and 21.24 decode tok/s. Adding the optional combined residual update and RMSNorm gave 454.15 and 21.24 tok/s. Both trials logged per-cycle counters. Run-to-run GPU time also varied in other parts of the model. There is insufficient evidence to enable the fused operation by default.
- The single-query kernel skips the second attention score and softmax calculation when drafting a single token. Over eight Mac test launches, the median at position 4,093 fell from 0.212 to 0.135 ms and at 17,847 from 0.283 to 0.270 ms. At 65,535 it increased from 1.190 to 1.420 ms. The paired kernel remains the default. The one-query option also keeps the paired kernel above the tested target range and for multi-token verification.

### Event wait retest

A trial build automatically used shared-event waits during decode after a long cold two-pass prefill. The control on that build kept polling, the 64-slot cap and the previous projection and attention kernels. Both event trials used the wide projection, the 80-slot cap and single-query decode. The table follows launch order.

| Configuration | Prefill tok/s | Decode tok/s | First / median cycle ms | Decode interrupt wakeups | Raw task energy, both stages |
| --- | ---: | ---: | ---: | ---: | ---: |
| Event wait | 426.77 | 9.78 | 3,505 / 134 | 296 | 11,532,786,503 |
| Previous defaults | 473.75 | 21.38 | 517 / 175 | 77,397 | 9,823,993,596 |
| Event wait again | 457.51 | 13.14 | 723 / 244 | 2,948 | 10,382,329,731 |

In the first trial, one cycle accounted for 72.9% of decode time. The second event run avoided that stall, but its median cycle also exceeded the control. The GPU-layer interval, ANE interval and storage throughput all varied. The data do not establish which component caused the stall. The raw task energy counter advanced more in both event runs. The final build keeps polling by default and supports explicit `Q4H_WAIT_EVENT=1`. The verifier includes the entire stall when calculating throughput.

### Polling control on the same build

The trial with wider Q8 projections, single-query attention and an 80-slot cap produced 477.72 prefill and 21.56 decode tok/s. The first control with all three changes disabled reached 493.35 and 21.15 but changed part of the answer. It retrieved the passkey and failed the full output hash check. The repeat control matched the reference and reached 491.66 and 21.47. Both matched runs accepted 36 of 44 drafts. These results favor retaining the existing defaults.

| Matched configuration | Elapsed s | Decode MB/token | First / median cycle ms | CPU s | Raw task energy, both stages |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three experimental options | 39.539 | 36.61 | 573 / 160 | 6.51 | 10,206,059,845 |
| Previous defaults | 38.489 | 42.06 | 515 / 170 | 5.89 | 9,086,324,226 |

### ANE, NAX and Accelerate prefill

For 17,847 inputs, the two balanced passes contain 8,960 and 8,887 tokens. The ANE handles GDN on 30 layers. The second pass finishes with 55 tokens beyond a multiple of 128. The optional Accelerate path computes the key and value projections for those rows in each of the ten attention layers. The GPU computes the complete queries and aligned K/V prefix concurrently. A separate staging buffer prevents concurrent writes to the same Metal resource. A blit on the original queue joins the results before attention. The PLE projection still uses Accelerate.

In an identity projection on the Mac, NAX truncated FP32 input mantissas to ten fraction bits. Doing the same before SGEMM reduced peak absolute error on the synthetic 55-row tail from 0.001263 to 0.00000668. Accumulation order still differs. No AMX-specific counter was available.

| Trial | Prefill tok/s | Decode tok/s | CPU s | Raw task energy, both stages |
| --- | ---: | ---: | ---: | ---: |
| Four tiles per pass | 483.56 | 21.81 | 6.36 | 9,422,206,874 |
| Three tiles with Accelerate K/V tail | 449.81 | 21.34 | 6.54 | 9,357,731,722 |
| Three tiles without K/V tail | 472.00 | 21.35 | 6.43 | 9,560,827,146 |

The two three-tile launches used the same build. The tail completed 20 SGEMMs in 23.55 ms including conversion. End-to-end prefill slowed 4.7% and the combined task counter fell 2.1%. These are single trials with different thermal histories. Four tiles used a previous build with the same algorithm and the three experimental options disabled.

### Building the prefill bundle

The p512 path uses its own CoreAI model and compute stream. The Metal router packs the shared expert's input into padded 512-token FP16 blocks. CoreAI runs those blocks while Metal handles the routed experts. The next Metal command buffer reads only valid rows before the residual update. A failed launch switches subsequent tiles back to Metal. The prefill and T6 decode models have separate surfaces, functions and cache records.

To reproduce, use the CoreAI conversion environment with the original BF16 dense weights configured in `export_real_blk0_ane.py`. The offline compiler used for the phone was `coreai-build 3605.5.4`. If Xcode cannot find this tool by name, set `QWEN4_COREAI_BUILD` to its absolute path inside the installed Metal toolchain. Use a fresh output directory and keep bonded mode 2 at build and launch. The exporter checks the mode fields and ties the placement attributes to each optimized function using the manifest symbol map. To run the validator tests without CoreAI, use `python3 -B -m unittest test_verify_ane_manifest` from the parent directory. The phone test used 40 fully ANE-placed functions, 40 no-GPU markers and 160 mode-2 fields, with zero mode-0 fields. The manifest copied back from the phone matched the original byte for byte.

```sh
cd ..
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
export QWEN4_H19P_LUT4_DIR="$(mktemp -d)"
python3 export_qwen4_h19p_lut4.py --shexp-all40 --shexp-prefill-only \
    --pf-t 512 --trunk-bits 8 --platform iOS --arch h19p
name=shexp_all40_p512.aimodelc
python3 -B verify_ane_manifest.py --functions 40 --arch h19p \
    "$QWEN4_H19P_LUT4_DIR/$name"/main-*-delegates/MPSGraph/mpsExecutable.mpsgraphpackage/manifest.plist
dest=Documents/ane_h19p_m2_shexp40_int8/$name
xcrun devicectl device copy to --device "$DEVICE" \
    --domain-type appDataContainer --domain-identifier com.anemll.forge \
    --source "$QWEN4_H19P_LUT4_DIR/$name" --destination "$dest"
```

Add `"Q4H_ANE_PF_SH":"1"` to the launch environment. To also run Accelerate on the K/V tail, add `"Q4H_ACCELERATE_KV_TAIL":"1"`. Check for the `ANE shared prefill` and `Accelerate KV tail` totals after generation. To reproduce the larger block experiment, use `3072` in both `--pf-t` and the bundle filename in a fresh directory. Add `"Q4H_ANE_PF_SH_BLOCK":"3072"` to that launch. Use `--shared-block 3072` to require that specific block size during verification. Allow one full cache rebuild after installing another model. The added INT8 expert path uses different quantization from the original GPU shared experts, so check both passkey and complete generated token hash.

### Shared experts during prefill

The new model adds one matched set of 40 INT8 functions to the ten p128 GDN chunks, two T6 GDN chunks and one T6 shared-expert model used here. All 14 manifests read back from the phone matched the host copies. All 176 optimized functions had both placement attributes. All 704 bonded-mode fields were 2.

The first launch after adding the bundle reported a CoreAI cache rebuild. The 120.144 s prefill included recompilation of the ten streamed chunks and is excluded from inference comparisons. That launch stayed at fair. The next launch reused the cache. With 5,449 MiB available, 2,440.3 MiB of projected scratch and a 3,072 MiB reserve, the original eight input/output pairs triggered three passes. It measured 457.24 prefill and 17.53 decode tok/s, requested 33.24 GB of expert data in total and recorded 11,716,914,587 combined raw task energy units.

The three-tile schedule uses at most six pairs of 512-token surfaces. Dropping the two spare pairs saved 8 MiB. Reusing memory across attention, routing and shared-expert projections saved 61.25 MiB more in the 8,960-token pass. The engine could then keep two passes with 3,078 MiB remaining at admission. The 3,072 MiB guard was unchanged. There were 180 shared-expert tiles, 1,080 p512 calls and 535,410 valid token-layers. The elapsed time waiting for these calls overlaps GPU execution.

The following three launches used one signed build, the same cached bundles and a fresh process each time. They are listed in launch order. All three used the automatic Duo settings, including the original 30 GDN layers on ANE, NAX routed experts and 13 Accelerate PLE projections.

| Extra work offloaded | Prefill tok/s | Decode tok/s | CPU s | GPU expert s | Prefill raw task energy | Decode raw task energy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 shared experts and K/V tail | 481.63 | 21.14 | 6.88 | 14.063 | 7,996,761,036 | 1,760,223,177 |
| 30 shared experts | 502.10 | 21.60 | 6.01 | 13.601 | 7,560,193,267 | 2,364,942,884 |
| None | 484.40 | 22.14 | 6.49 | 14.701 | 7,321,741,193 | 2,414,420,939 |

The p512 path alone removed 1.10 s of reported GPU expert time and improved prefill 3.7% in this pair. It used 7.4% less CPU time. Decode fell 2.4% and the combined raw task counter rose 1.9%. The K/V tail took 27.77 ms for conversion and 20 SGEMMs, alongside 1.176 s waiting on p512 calls compared with 1.125 s without the tail. The tail trial lost 4.1% in prefill and recorded a 1.7% lower combined counter than p512 alone. Most of the counter difference came from decode. The task counters do not establish a battery improvement.

For the 502.10 tok/s run, prefill took 35.545 s against the 25.496 s target budget. The 47-token decode took 2.176 s against a 0.588 s budget. It requested 42.19 MB of expert data per decoded token. At 80 tok/s that would require 3.38 GB/s of reads at the same hit rate. The legacy estimate was 2.93 GB/s. The average GPU-layer interval of 124.1 ms also exceeded the 53.4 ms budget per verification cycle at the observed acceptance rate.

### Extending shared experts to attention layers

Set `Q4H_ANE_PF_SH=2` to include the nine attention layers whose output feeds a tiled GDN layer. Attention itself stays on NAX. The final layer has no such handoff and keeps its Metal shared expert. This build reuses the attention output buffer for keys before attention and uses the idle mHC workspace for the shared gate. At 8,960 tokens the change saves another 17.5 MiB. The combined run reported 2,361.6 MiB needed with 3,094.7 MiB of headroom. It used 234 tiles, 1,404 p512 calls, 696,033 valid token-layers and 5,724 total prefill ANE calls. The host waited 1.607 s for shared experts, including time concurrent with routed work. The 20 K/V SGEMMs took 20.77 ms including conversion.

For this configuration use `python3 -B verify_duo_benchmark.py --shared-layers 39 --require-hybrid-prefill "$DD/duo.log"` on a launch with both flags enabled and a warm CoreAI cache. Use `--shared-layers 30` for `Q4H_ANE_PF_SH=1`. Both settings use bonded compile mode 2.

The two unprofiled launches below used the same signed build. Between them the phone ran the Power Profiler comparison and short regression below. The second launch waited about five minutes for the thermal state to return to fair.

| 39 shared experts with | Prefill tok/s | Decode tok/s | GPU trunk s | GPU expert s | CPU s | Raw task energy, both stages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerate K/V tail | 457.67 | 19.27 | 22.092 | 14.724 | 7.42 | 10,427,650,615 |
| Full K/V on NAX | 485.43 | 20.99 | 20.565 | 13.898 | 6.86 | 10,669,178,800 |

Both returned the reference sequence, including the passkey, and ran 13 PLE projections via Accelerate. The tail trial had 5.7% lower prefill throughput and a 2.3% lower task counter. Full K/V on NAX was faster in each comparison with zero, 30 and 39 extra ANE shared experts. Differences in GPU times greatly exceed the SGEMM interval. Run order and thermal history prevent attributing the full differences to the CPU work. The 30-layer and 39-layer unprofiled comparisons used different builds.

### Power Profiler with p512

The same signed build ran the [Power Profiler command](#power-profiler) twice. The first launch used automatic Duo settings. The second added `--env Q4H_ANE_PF_SH=1` before `--launch`. Both went from fair to serious and matched the long-prompt reference. Both ran K/V on NAX and PLE on Accelerate.

| Metric | Automatic | 30 shared experts on ANE |
| --- | ---: | ---: |
| Prefill tok/s | 452.77 | 455.50 |
| Decode tok/s | 13.91 | 13.66 |
| Prefill and decode s | 42.797 | 42.621 |
| Prefill GPU expert s | 15.820 | 15.088 |
| Prefill GPU trunk s | 21.406 | 21.854 |
| Process CPU s during inference | 7.75 | 8.71 |
| Sampled CPU instructions, billions | 53.49 | 60.58 |
| CPU impact × sample duration | 110.31 over 45.02 s | 121.55 over 45.01 s |
| GPU impact × sample duration | 984.05 over 43.60 s | 970.85 over 43.59 s |
| Combined raw task energy | 10,047,943,237 | 10,933,093,808 |

With profiling active, prefill improved 0.6% and GPU expert time fell 4.6%. The sampled GPU impact fell 1.3% while CPU impact rose 10.2% and the raw task energy counter rose 8.8%. The traces include startup and profiling overhead. They do not measure ANE joules. Both system battery tables reported the phone was connected to power with no drain measurement. This evidence favors keeping the extra offload opt-in.

The same app also ran the 62-token code regression at automatic settings and `-n_gen 96 -runs 2`. Both runs returned hash `2639b79015967326` and committed exactly 95 tokens during decode. Cold decode ran at 36.86 tok/s and warm decode at 48.87 tok/s under serious thermal pressure.

## NAX for long verification batches

The GPU now has a split NAX attention option for the multi-token verifier. It uses the prefill kernel's matrix operations and online softmax on independent 64-key ranges. Each range packs a pair of queries into 8 KiB of threadgroup memory and returns an unnormalized value vector, maximum and sum. The existing reducer applies the gate once. Only the last range can contain partial keys. Draft steps, two-row batches, short contexts and devices without the required hardware keep their earlier path.

The Metal tests compare 73 SIMD decode cases with the serial implementation and check the NAX path on 30 long cases. Tests cover odd rows, a final partial key tile, poisoned unused values, output guards and a high-scoring future key at a partition boundary. The NAX kernel accumulates differently from the serial half dot products. In the boundary test a later row differed from serial by 0.00150. For that element the double-precision error was about 0.00150 for serial and 0.0000015 for NAX. The six boundary cases therefore compare every NAX element directly to double-precision CPU attention. Across the 30 cases, the largest absolute difference from the applicable reference was under 0.000018. At six queries and position 17,847, the Mac test measured 1.030 ms for the prior split kernel and 0.456 ms for NAX in one launch.

A separate Mac prefill sweep used the two production pass lengths. Reducing the number of simultaneous query pairs, staging queries in registers, and separating full tiles from the causal tail all preserved the output but failed to improve the control consistently. The prefill tile selection remains unchanged.

For the phone comparison use `Q4H_ANE_PF_SH=1` on both launches, then add `Q4H_QSA_NAX_DECODE=1` to the NAX launch. Pass `--shared-layers 30 --shared-block 512 --require-nax-decode` to the verifier for this launch. The extra check compares the ten attention dispatches per eligible cycle with the reported draft count and skipped one- or two-token batches. A fresh process still uses the warmed CoreAI specializations.

After about nine minutes of cooling before each launch, the same signed build gave the following results. The NAX trial ran first. Each launch started at fair, reached serious during prefill, retrieved the key and matched the complete token hash.

| Verification attention | Prefill tok/s | Decode tok/s | First cycle ms | Median ms | GPU layer ms/cycle | Raw task energy, prefill | Raw task energy, decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SIMD split | 593.51 | 23.16 | 507.4 | 155.3 | 117.6 | 8,734,864,223 | 2,488,224,871 |
| NAX split | 567.24 | 23.66 | 494.7 | 154.1 | 112.3 | 9,393,533,902 | 2,339,713,341 |

NAX ran 90 times over 510 token-layers. Both runs accepted 36 drafts in 11 cycles. The verifier proposed 41 drafts with SIMD and 44 with NAX. With NAX the measured decode throughput rose 2.2% and the decode task energy counter fell 6.0%. The prefill code was identical, yet its speed varied by 4.4%. With this much variation and a 4.5% higher combined counter on the NAX launch, the decode option remains experimental.

The 593.51 tok/s run needs to save 4.57 s of its 30.07 s prefill to reach 700 tok/s. The two-pass GPU intervals totaled 15.54 s for the trunk and 11.73 s for experts. Even removing all 1.08 s of shared-expert host waits would leave a gap, and much of that wait overlaps the routed expert GPU work. At 4.27 tokens per verification cycle, 80 tok/s requires 53.4 ms per cycle. The NAX trial averaged 180.6 ms with 63.1 ms of expert I/O and 112.3 ms of GPU layer time. Those intervals overlap.

## Larger ANE tiles and batched GDN transfers

`Q4H_ANE_PF_SH_BLOCK=3072` selects the additional `shexp_all40_p3072.aimodelc` in the same directory as the p512 shared-expert model. Follow [the export instructions](#building-the-prefill-bundle) and verify all 40 entries in the new manifest. Keep bonded mode 2 throughout export, build and launch. The runner validates the FP16 type, dimensions and strides of all 40 input and output bindings before registration. A failed shared-expert evaluation returns that tile to the GPU.

`Q4H_ANE_PF_BATCH=1` groups the existing p128 surfaces for input packing and residual updates. It keeps the original CoreAI bindings and arithmetic. The GPU reads the addresses only for registered Metal buffers with a compatible size, alignment and stride. Other layouts use direct bindings. The Metal test compares the two paths bit for bit for 1, 3, 22, 23, 24 and 70 blocks, including guard regions and padded strides.

After installing the extra bundle, the app rebuilt its cache. The first launch took 126.52 s for prefill with compilation included. The 15 manifests read back from the device matched the source copies. All 216 entry points had full ANE placement, and all 864 bonded-mode fields were 2.

To reproduce the batched trials, set these launch variables alongside bonded mode 2. Omit the block override for p512. Set `Q4H_ACCELERATE_KV_TAIL=1` and pass `--require-hybrid-prefill` to the verifier to also require the K/V tail.

```json
{"MPSGRAPH_ANE_BONDED_COMPILE_MODE":"2","Q4H_ANE_PF_SH":"1","Q4H_ANE_PF_SH_BLOCK":"3072","Q4H_ANE_PF_BATCH":"1","Q4H_QSA_NAX_DECODE":"1"}
```

```sh
python3 -B verify_duo_benchmark.py --shared-layers 30 --shared-block 3072 \
    --require-gdn-batch --require-nax-decode "$DD/duo.log"
```

The two passes have 70 and 69 complete p128 blocks. Packing and consuming each on 30 layers accounts for 8,340 transfers in 352 Metal dispatches. The remaining 55 rows take the existing GDN tail path. Across the two passes, p3072 replaces 1,080 p512 calls with 180 calls for the same 535,410 valid token-layers. There are still 4,320 other ANE prefill calls.

The first three trials below used one signed build. The script checked thermal state about every 69 seconds and relaunched as soon as the phone reported fair. Cooling took 4.8, 3.5 and 3.5 minutes respectively. Each reached serious before prefill ended. Each matched the reference hash, passed retrieval, and committed 47 decode tokens. All three used batched GDN transfers, 30 shared experts on ANE during prefill, NAX verification and 13 Accelerate PLE projections.

| Shared block and K/V tail | Prefill tok/s | Decode tok/s | Shared wait ms | GPU trunk s | GPU expert s | Raw prefill energy | Raw decode energy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| p3072, NAX | 473.42 | 20.41 | 749.84 | 20.791 | 14.709 | 7,903,303,890 | 2,490,332,258 |
| p512, NAX | 460.88 | 22.76 | 1,227.64 | 21.755 | 14.815 | 8,042,912,253 | 2,334,116,058 |
| p3072, Accelerate | 444.89 | 22.21 | 847.74 | 22.132 | 15.283 | 7,986,576,420 | 2,349,267,624 |

With K/V on NAX, p3072 reduced the shared-expert wait by 39% and increased prefill throughput by 2.7%. The raw task energy counter fell 1.7% for prefill and rose 0.2% overall. The launches differed in CPU time, GPU trunk time and draft counts, and comparing the block sizes does not isolate the effect of batching GDN transfers.

On p3072, the Accelerate tail used 20 SGEMMs for 550 token-layers in 26.18 ms including conversion. Prefill slowed 6.0% and the prefill counter rose 1.1%. The combined counter fell 0.6% due to the decode interval. Full K/V on NAX remains the default. The task counters cannot identify which matrix hardware executed the SGEMMs.

### Cooled p3072 run

After 8 minutes 38 seconds of cooling, the same p3072 build and settings as the first row reached **623.44 prefill and 24.19 decode tok/s**. Both the earlier p3072 run and this launch began at fair and reached serious during prefill. Thermal state alone proved insufficient to reproduce the speed.

| Metric | [Cooled p512 control](#nax-for-long-verification-batches) | Cooled p3072 with GDN batching and NAX verification |
| --- | ---: | ---: |
| Prefill s | 30.0702 | 28.6267 |
| Decode s | 2.0294 | 1.9431 |
| Prefill tok/s | 593.51 | 623.44 |
| Decode tok/s | 23.16 | 24.19 |
| Shared-expert wait ms | 1,084.62 | 594.73 |
| Prefill GPU trunk s | 15.538 | 14.984 |
| Prefill GPU expert s | 11.726 | 11.351 |
| First / median cycle ms | 507.4 / 155.3 | 487.4 / 152.3 |
| Process CPU s | 5.59 | 5.27 |
| Raw task energy, prefill | 8,734,864,223 | 8,400,181,530 |
| Raw task energy, decode | 2,488,224,871 | 2,470,795,547 |

Both cases used two passes, accepted 36 of 41 drafts in 11 cycles and returned the reference hash. Both kept all K/V on NAX. The p3072 launch recorded 352 GDN surface batches, 180 shared-expert calls, 80 NAX split verification dispatches over 460 token-layers and 13 Accelerate PLE projections. The two builds differed in several ways. The observed 5.0% prefill and 4.4% decode improvements and 3.1% lower combined task counter describe this pair of launches. The counters provide no estimate of battery drain.

Reaching 700 tok/s requires saving 3.13 s of prefill. The GPU trunk and expert intervals alone totaled 26.34 s against a 25.50 s overall budget. At 80 tok/s, 47 decode tokens allow 587.5 ms in total. The first cycle took 487.4 ms. Across 11 cycles the GPU layer interval averaged 110.1 ms and the expert reads averaged 61.3 ms against 53.4 ms available per cycle. Even with overlap, reducing shared-expert waits alone cannot meet either target.

The same build also ran the 62-token code prompt with a 16,384-token limit and 4,544 MiB cache. With the experimental settings disabled and a cap of 96 generated tokens, both runs committed 95 decode tokens, but a code comment diverged between cold and warm output. Earlier builds also exhibited this variability. With the p3072, GDN batching, NAX verification and Accelerate tail flags enabled and a 24-token generation cap, all three runs matched the earlier hash `56835c4fde12e3c3`. These short inputs exercise fallback behavior and do not trigger the long-context dispatches.

## Decode with selected expert slots

After a long prefill the cache can contain several GiB of weights, many of them compressed by iOS. A single decode layer usually needs a fraction of its slots. The window option gives the GPU a table of addresses indexed by physical slot. Only the windows used by the current dispatch are declared on the encoder. Adjacent windows can share a boundary page. The table preserves the exact byte offset from that page to the requested expert. The same views work after eviction because replacement changes the contents of a slot and keeps its address.

The counters report the sum of the lengths of all buffer declarations, including repeated requests and page padding. This differs from physical DRAM traffic and from the expert reads recorded by `WORK`. For the latest build, add `--decode-window-slots 1` to the [p3072 verification command](#larger-ane-tiles-and-batched-gdn-transfers). It checks that the expected window size ran, slice and buffer counts are consistent with the number of verification batches and routes, and no bind fell back to the original slab.

The Mac test compares the direct and grouped projections for all eight expert formats. It covers split dispatches, repeated slots, nonzero offsets, one to six queries, window sizes from one to eight slots and invalid slot IDs. A separate test uses a synthetic expert file with distinct gate, up and down planes. The early and serial reads each produced the same outputs as already resident weights with one, three and six rows for empty, partially populated and warm caches.

### Ordering the prefill cache

The last prefill tile selects up to the configured number of experts per layer by frequency within the last 40 tokens. All selected experts start with the same initial frequency class. Inserting the hottest first made them the oldest within that class. The ranked option reverses the insertion order after selection, preserving the selection, weights, per-layer capacity and memory reserve.

Replaying the saved routing traces with a 112-slot limit per layer reduced the projected trunk misses from 1,394 to 1,355 on the 17,847-token prompt and from 1,395 to 1,374 on the 4,067-token prompt. At a 64-slot limit the long trace instead predicted three extra misses. This replay models only trunk routing and replacement, independent of available memory, I/O, draft weights and thermal state.

### Measuring decode on the phone

All comparisons below started with the [p3072 controls](#larger-ane-tiles-and-batched-gdn-transfers) plus `Q4H_PROFILE_CYCLES=1` and `Q4H_DEBUG_MEM=1`. K/V ran on NAX and the PLE projections used Accelerate. Each launch used the same 17,847-token input and 32,768 context capacity. The first two groups used a 4,416 MiB cache. All timings include the first verification cycle.

For this first group, the earlier build used a 64-slot seed cap. It recorded the window totals before the fallback counter was introduced. All three runs retained 2,401 MiB of experts, started at fair and ended at serious after about 4.5 minutes of cooling. Each ran 4,500 prefill and 506 decode ANE calls, passed the passkey and token hash checks, and accepted 36 drafts in 11 cycles.

| Binding | Prefill tok/s | Decode tok/s | Cycle 1 ms | Cycle 1 CPU ms | Cycle 1 reads MB | Median ms | Raw decode energy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One slot at a time | 537.04 | 24.49 | 396.48 | 218.63 | 410.18 | 156.8 | 2,198,874,095 |
| Layer view | 528.62 | 8.75 | 3,287.48 | 650.62 | 413.37 | 143.8 | 3,789,636,955 |
| Layer view repeat | 566.67 | 23.88 | 485.90 | 379.44 | 413.15 | 145.7 | 2,434,751,528 |

For one-slot views there were 743 slices and 10,341 declared buffers. The layer-view run stalled on its first two cycles. The first cycle alone took 3.29 s while measured expert I/O took 164 ms. Dense page warmup also took 247 ms. The log does not identify the cause. The repeat used 44 drafts and both earlier trials used 41. Compared with the repeat, selecting active slots cut first-cycle latency 18.4% and first-cycle CPU time 42.4%. Median cycle time rose 7.6%. The full 47-token decode was 2.6% faster, with a 9.7% lower decode task counter. These single trials cannot establish a sustained advantage.

The next build added the fallback counter, insertion order, advance preparation and the option to start reads earlier. Both launches below used one-slot views, `Q4H_PREFILL_SEED=112`, `Q4H_PREFILL_SEED_RANKED=1` and `Q4H_DECODE_WINDOW_PREPARE=1`. They each prepared 3,394 views and retained 3,179.6 MiB. The same 1,280 MiB reserve remained in effect. Each launch accepted 36 of 41 drafts, matched the full output and recorded zero binding fallbacks.

| Read schedule | Prefill tok/s | Decode tok/s | Cycle 1 ms | Median ms | MB/decoded token | Raw prefill energy | Raw decode energy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Early | 585.46 | 19.39 | 356.59 | 198.3 | 32.943 | 8,387,686,421 | 2,386,231,947 |
| Regular | 604.94 | 22.65 | 364.60 | 166.9 | 33.247 | 8,275,648,366 | 2,182,006,774 |

With `Q4H_OVERLAP_DECODE_READS=1`, the CPU launched 342 file read batches after assigning and pinning cache slots. This allowed the encoder to group slots and prepare both the hit and miss commands while the reads ran. The hit commands could run immediately. The CPU joined the reads before submitting the miss commands. The 606.10 ms elapsed for those batches includes queue time. The host spent 548.08 ms waiting, leaving about 58 ms overlapping other work. These are host intervals for the trunk. The first cycle was faster but cycles three and four took 432 and 300 ms. Overall the regular schedule completed decode 349 ms sooner and used a lower task counter in this pair.

### 4,096 MiB cache

These trials used `-moe_cache_mib 4096` and a seed limit of 80 per layer. Each retained 2,874.8 MiB, with ranked insertion, regular reads and no advance preparation. Cooling took about 4.5 minutes in both cases. The only configuration change within the pair was the binding strategy. Each process committed 47 decode tokens in 11 cycles and accepted 36 of 41 drafts. The one-slot trial reported 735 slices without a fallback. Both matched the long reference sequence.

| Metric | One-slot views | Layer views |
| --- | ---: | ---: |
| Thermal state at launch / after prefill / after decode | fair / fair / serious | fair / serious / serious |
| Prefill tok/s | 635.58 | 665.07 |
| Decode tok/s | 26.04 | 25.56 |
| First cycle ms | 379.55 | 502.05 |
| First cycle CPU ms | 213.60 | 382.11 |
| Median cycle ms | 151.4 | 136.1 |
| Expert MB per decoded token | 37.293 | 37.598 |
| Prefill GPU trunk s | 14.601 | 14.033 |
| Prefill GPU expert s | 11.248 | 10.873 |
| Raw task energy, prefill | 8,554,880,468 | 8,203,925,137 |
| Raw task energy, decode | 2,206,765,295 | 2,417,442,630 |
| Total elapsed s | 29.885 | 28.673 |

Selecting active slots reduced first-cycle latency by 24.4% and first-cycle CPU time by 44.1%. The median cycle was 11.2% slower. Full decode improved by 1.9%, its task energy counter fell 8.7%, and the combined counter rose 1.3%. These settings use the same prefill implementation, so differences in prefill timing and power cannot be explained by the decode bindings. The experimental options remain off by default.

### Wide NAX attention on Duo

The following command reproduces the configuration that first reached 700 prefill tok/s. Start with the [Release build](#reproduce) and an installed, verified p3072 bundle with a warm CoreAI cache. Use a fresh process for each run. For the earlier 635.58 tok/s trial, remove `Q4H_QSA_DEPTH`, `--require-wide-qk` and `--require-prefill-target`. Also remove `Q4H_DECODE_WINDOW_SLOTS` and `--decode-window-slots 1` for the 665.07 layer-view control.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
xcrun devicectl device process launch --device "$DEVICE" --terminate-existing \
    --console --environment-variables '{"MPSGRAPH_ANE_BONDED_COMPILE_MODE":"2","Q4H_ANE_PF_SH":"1","Q4H_ANE_PF_SH_BLOCK":"3072","Q4H_ANE_PF_BATCH":"1","Q4H_QSA_NAX_DECODE":"1","Q4H_QSA_DEPTH":"256","Q4H_PREFILL_SEED":"80","Q4H_PREFILL_SEED_RANKED":"1","Q4H_DECODE_WINDOW_SLOTS":"1","Q4H_PROFILE_CYCLES":"1","Q4H_DEBUG_MEM":"1"}' \
    --timeout 240 com.anemll.forge -- -hybrid_full -max_ctx 32768 \
    -moe_cache_mib 4096 -prompt prefill18k -n_gen 48 -runs 1 -autoexit \
    2>&1 | tee "$DD/duo-4096.log"
python3 -B verify_duo_benchmark.py --shared-layers 30 --shared-block 3072 \
    --require-gdn-batch --require-nax-decode --decode-window-slots 1 \
    --require-wide-qk --require-prefill-target "$DD/duo-4096.log"
```

The 64-key NAX kernel uses one 256-wide QK product per head. The verifier checks the depth selection, successful 64-key pipeline and active NAX pass. Both passes still ran 8,340 GDN surface transfers in 352 dispatches total. All K/V rows ran on NAX. The 13 PLE projections ran through Accelerate. This verifies the library path only. The phone did not expose an AMX execution counter.

For 39 shared experts use `Q4H_ANE_PF_SH=2` with `--shared-layers 39` and omit the threshold check. This adds nine tiled attention layers to the 30 GDN layers. The last attention layer stays on Metal. Each shared layer contributes six ANE calls and 17,847 valid rows. CoreAI also executed 4,320 other prefill calls. All runs below used the same signed binary, passed retrieval, matched token hash `32d08002dd963729`, committed 47 decode tokens in 11 cycles and recorded zero binding fallbacks.

| Trial | Prefill tok/s | Decode tok/s | Shared calls | Shared wait ms | GPU trunk s | GPU experts s | First / median cycle ms | Raw prefill energy | Raw decode energy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 39 shared layers | 647.89 | 18.06 | 234 | 873.65 | 13.185 | 10.298 | 391.96 / 208.9 | 7,800,826,605 | 2,676,645,941 |
| 30 shared layers | 715.85 | 25.79 | 180 | 561.78 | 12.470 | 10.282 | 382.35 / 142.7 | 8,901,886,983 | 2,439,257,505 |
| 30 shared layers, repeat | 714.58 | 25.43 | 180 | 558.94 | 12.444 | 10.211 | 360.93 / 155.5 | 8,744,932,019 | 2,360,567,525 |

All three launches began and ended at fair and reported fair after prefill. The 39-layer trial cooled for about eight minutes. It spent 312 ms more waiting for shared experts than the first 30-layer trial. Its third, fourth and tenth decode cycles took 415, 316 and 387 ms. The decode configuration was identical, and the timing does not identify the cause of those stalls.

The 30-layer runs each followed about 4.5 minutes of cooling and measured 24.9313 and 24.9754 s for prefill. Their average rate was 715.22 tok/s, 12.5% higher than the earlier 635.58 one-slot trial with 64-wide products. The mean combined task counter rose 4.3% over that trial. The narrower trial ended at serious. Changes in thermals and GPU speed can affect both the time and the counter, so the difference cannot be attributed solely to the QK product.

At 715.85 tok/s, prefill finished 564 ms inside the 25.496 s budget. The 47 decode tokens took 1,822.4 ms against a budget of 587.5 ms. The 11 cycles allowed 53.4 ms each at the observed acceptance rate. The measured GPU-layer wall interval alone averaged 96.1 ms, including host waits. The main model alone spent 57.6 ms per cycle reading weights. This can overlap other work. At the measured 38.0 MB per decoded token, 80 tok/s would need 3.04 GB/s of logical reads. Even the optimistic legacy estimate was only 2.82 GB/s. Reaching the decode goal requires cutting both the verification time and the read cost or increasing the number of accepted tokens per verification.

### Accelerate on the wide NAX tail

For a fourth run on that signed build, add `"Q4H_ACCELERATE_KV_TAIL":"1"` to the launch environment and replace `--require-prefill-target` with `--require-hybrid-prefill`. The latter checks both shared-expert passes, the 20 K/V projections and all 13 PLE projections. This covers the 55 partial rows of the second pass across ten attention layers. The host measured 26.71 ms for conversion and matrix multiplication. GPU trunk time was 13.235 s and GPU expert time was 10.465 s. The launch stayed at fair, accepted 36 of 41 drafts and matched the reference hash.

| K/V on the same 30-layer configuration | Prefill tok/s | Decode tok/s | First / median cycle ms | Combined raw task energy |
| --- | ---: | ---: | ---: | ---: |
| NAX, mean of two runs | 715.22 | 25.61 | 371.64 / 149.1 | 11,223,322,016 |
| Accelerate tail | 691.44 | 24.39 | 379.18 / 163.1 | 10,604,307,140 |

Prefill was 3.3% slower with the Accelerate tail. The raw task counter was 5.5% lower overall, with 8,320,237,388 in prefill and 2,284,069,752 in decode. The 25.8115 s prefill missed 700 tok/s by 316 ms. The measurements do not establish energy savings in joules. The faster NAX path remains the default.

### Long-context preset

Select the preset in chat or use `-long_prefill duo` in the benchmark. An explicit `Q4H_DUO_LONG` launch variable overrides the session choice. The benchmark ignores saved chat settings. The session must have h19p Duo tuning enabled, T6 decode, p128 prefill, NAX and a context capacity above 16,384. Chat uses six resident GDN layers. The benchmark also accepts the [reduced GDN masks](#resident-gdn-layers-during-verification) with the long preset. The preset requests p3072 shared experts for the 30 GDN layers, batched GDN surfaces, 256-wide QK, NAX verification attention, one-slot decode views, ranked insertion and a seed cap of 80 on the cold two-pass path. The app keeps its current cache budget and memory checks. Individual environment overrides still work and a missing shared bundle leaves the shared projection on Metal. The basic preset keeps the K/V tail on NAX. The `duoTail` variant requests Accelerate for the tail, groups the NAX prefill by K/V head and increases the cold seed cap to 96. An explicit `Q4H_ACCELERATE_KV_TAIL` setting overrides that choice.

For the [command above](#wide-nax-attention-on-duo), keep the same arguments including the 4,096 MiB cache and replace the launch JSON with the following. The two diagnostic flags enable cycle and memory logs. The preset does not require them.

```json
{"MPSGRAPH_ANE_BONDED_COMPILE_MODE":"2","Q4H_DUO_LONG":"1","Q4H_PROFILE_CYCLES":"1","Q4H_DEBUG_MEM":"1"}
```

On the first preset launch the engine reported 180 p3072 calls, 352 GDN batches, 64-key NAX attention at depth 256 and 90 NAX verification calls. It retained 2,874.8 MiB of experts and recorded 765 one-slot slices without a fallback. It matched the long reference hash and passed retrieval. The phone went from fair to serious during prefill and stayed serious. Prefill reached 654.63 tok/s and decode 23.83 tok/s. The 700 tok/s result depends on operating conditions.

### Separate draft timing

The first preset test recorded 1,574 trunk misses and 140 draft misses. That corresponds to about 248 MB for drafts alone using the Q4_K weights. The first three cycles requested 959 MB of the 1.76 GB read in decode.

The updated counters measure the time around the draft layer's parallel reads and include it in the total decode I/O time. `PROFILE/CYC` divides the combined expert bytes by the combined read times. With `Q4H_PROFILE_CYCLES=1`, `READS/CYC` shows the separate time and bytes for main and draft expert reads plus the other bytes included in `WORK`. The verifier cross-checks the timing, volume and effective rate against cycle records and summaries. These are host read intervals. Their throughput includes memory cache hits and scheduling overhead. `METAL/CYC` reports sums of the available GPU timestamps on sampled command buffers. They exclude buffers without timestamps at collection and cannot measure total GPU utilization.

The following tests used the same signed build with the corrected counters, the preset above, 4,096 MiB of expert cache and the 17,847-token prompt. Each launch cooled for roughly 4.5 minutes and started from a fresh process. The polling interval is the requested sleep between checks of the shared Metal event, controlled by `-poll_ns`. Both tests stayed at fair throughout. They each produced the reference hash, 36 accepted drafts in 11 cycles, 4,500 prefill ANE calls, 506 decode ANE calls and no binding fallbacks.

| Metric | 32,000 ns | 6,000 ns (default) |
| --- | ---: | ---: |
| Prefill tok/s | 676.38 | 714.23 |
| Decode tok/s | 23.49 | 25.26 |
| Trunk / draft misses | 1,591 / 134 | 1,571 / 140 |
| Trunk / draft MB per cycle | 138.55 / 21.56 | 136.85 / 22.52 |
| Trunk / draft read ms per cycle | 63.42 / 7.30 | 54.46 / 7.80 |
| Combined expert GB/s | 2.26 | 2.56 |
| Sampled Metal trunk / expert ms per cycle | 12.64 / 17.87 | 16.71 / 21.88 |
| Prefill / decode interrupt wakeups | 2,919 / 15,418 | 11,536 / 72,889 |
| Raw task energy, prefill | 8,823,764,739 | 8,467,406,750 |
| Raw task energy, decode | 2,267,529,778 | 2,227,967,419 |

The 32,000 ns interval reduced decode interrupt wakeups 78.8%. The combined task counter rose 3.7%, prefill slowed 5.3% and decode slowed 7.0%. The default ran second. The draft counts and GPU intervals also differed, so this pair does not isolate the cost of polling. The preset keeps 6,000 ns.

Across the two manual 30-layer trials and the two equivalent preset launches with regular polling, median prefill was 714.41 tok/s. Summing tokens and dividing by the sum of each stage's times gave **698.81 prefill and 25.05 decode tok/s**. These four runs used three builds with the same inference settings. Their mean combined task counter was 2.0% higher than the earlier [623.44 tok/s run](#cooled-p3072-run). That older run used a different cache size. The combined counter on the 714.23 run was 1.6% lower than on the 623.44 run. The variation makes a general energy claim premature.

### Retaining more experts

For a third trial on that binary, keep the default polling interval and add `"Q4H_PREFILL_SEED":"96"` alongside `"Q4H_DUO_LONG":"1"`. This changes the number of weights retained per layer at the end of prefill while leaving the overall 4,096 MiB cache and 1,280 MiB reserve unchanged. Both launches stayed at fair, passed retrieval and the full hash, and accepted 36 drafts over 11 cycles. The 80-slot trial proposed 44 drafts and the 96-slot trial proposed 41.

| Metric | 80 slots | 96 slots |
| --- | ---: | ---: |
| Prefill tok/s | 714.23 | 705.67 |
| Decode tok/s | 25.26 | 25.61 |
| Retained experts MiB | 2,874.8 | 3,131.0 |
| Trunk / draft misses | 1,571 / 140 | 1,471 / 135 |
| First cycle MB / ms | 348.46 / 378.62 | 301.39 / 368.80 |
| Logical MB per decoded token | 37.302 | 35.053 |
| Trunk / draft read ms per cycle | 54.46 / 7.80 | 51.23 / 7.40 |
| Raw task energy, prefill | 8,467,406,750 | 8,212,160,620 |
| Raw task energy, decode | 2,227,967,419 | 2,284,602,620 |
| Elapsed s | 26.849 | 27.126 |

The higher limit saved 6.0% in requested bytes per decoded token. Prefill slowed 1.2% and decode improved 1.4%. The combined counter decreased 1.9% while the decode counter rose 2.5%. The preset keeps the lower limit for its shorter elapsed time and smaller retained footprint. The 96-slot result used 58.6 ms of reads per cycle against a 53.4 ms total budget for 80 tok/s. Even assuming complete overlap, the measured 2.55 GB/s would allow roughly 31.9 MB per token. Decode still needs substantially faster verification and lower read costs.

### Short-context regression

The final signed app ran `-max_ctx 16384 -moe_cache_mib 4544 -prompt code -n_gen 24 -runs 3` under three configurations. The explicit wide NAX switches produced 801 active-slot slices and no fallbacks. With just the long-context preset and diagnostics, the long preset stayed inactive at the 16,384 boundary. A third launch omitted all experimental switches. All nine runs generated the same 24-token hash `56835c4fde12e3c3` and committed exactly 23 tokens in decode. This checks the short path only. The earlier variability at 96 generated tokens has not been resolved.

## Cold decode on Duo

The next trials start with the [long-context preset](#long-context-preset) and `Q4H_PREFILL_SEED=96`. The workload remains 17,847 input tokens, 32,768 context capacity, 4,096 MiB of expert cache, MTP5 and 48 generated tokens. The 96-slot limit applies to the number of retained weights in each layer at the end of prefill. Decode can use all available slots. These options leave the verification math and the generation budget unchanged.

### Sources of expert reads

A replay of the earlier long-prompt route trace used per-layer capacities scaled from 4,416 to 4,096 MiB and rounded to whole slots, a 40-token selection window, ranked insertion and a 96-slot cap. The traced verification used 55 rows across 11 cycles. Weighted by each layer's byte stride, the replay projected 1,397 MB of requested trunk weights. The distinct experts absent at the start of decode accounted for 1,290 MB. Even an offline policy evicting the unpinned expert with the most distant next use needed all 1,290 MB. On a second trace from a 4,067-token prompt, the corresponding totals were 1,400 and 1,339 MB. This calculation uses stored routes to bound the opportunity for eviction changes. No future routes are available to the app. The replay excludes draft reads, compression, actual memory pressure and timing.

### Draft weight placement

In the previous launch with a 96-slot limit, iOS reported about 2,253 MiB available after prefill scratch release. The resident draft loader required 3,072 MiB even then, which kept the ordinary cache active. With `Q4H_MTP_DIRECT=2` on a cold, two-pass long preset, the updated loader can use that interval after scratch release. It accounts for all 432 MiB of draft weights, keeps the current prefill reserve through catch-up and leaves at least 768 MiB of projected headroom after the rest of the trunk cache fills. The 3,072 MiB check still applies before scratch release. If the test fails, the regular draft cache remains active. Publishing the direct buffer requires a complete load.

For validation, append `--draft-weights cached`, `--draft-weights mapped` or `--draft-weights resident` to the [wide NAX verification command](#wide-nax-attention-on-duo). Omit `--require-prefill-target` when examining a run below threshold. Direct modes verify the number of draft calls and logical bytes accessed across the eight Q4_K experts per token. These accesses can reuse weights and are separate from the file reads counted by `WORK`. Mapped faults are absent from the explicit read count.

The mapped and resident launches below used the same signed build. Both started fair, reached serious during prefill, matched the full output hash and committed 47 tokens in 11 cycles. Both executed 41 direct drafts, representing 580.39 MB of logical projection accesses. The earlier cached baseline stayed at fair and used a different build. All three ran 180 p3072 ANE shared-expert calls and the same NAX attention configuration.

| Metric | Cached, earlier 96-slot trial | Mapped | Resident |
| --- | ---: | ---: | ---: |
| Prefill tok/s | 705.67 | 597.82 | 607.19 |
| Decode tok/s | 25.61 | 9.87 | 21.32 |
| First / median cycle ms | 368.80 / 155.5 | 1,741.27 / 330.7 | 373.12 / 169.6 |
| Draft work ms per cycle | 20.1 | 32.8 | 11.4 |
| Trunk / draft misses | 1,471 / 135 | 1,475 / bypass | 1,482 / bypass |
| Prefill read GB | 20.178 | 20.178 | 20.631 |
| Explicit decode MB/token | 35.053 | 30.021 | 30.100 |
| Raw task energy, prefill | 8,212,160,620 | 8,873,495,840 | 8,706,684,781 |
| Raw task energy, decode | 2,284,602,620 | 3,084,494,570 | 2,211,107,855 |

With mapped drafts, the first cycle spent 257 ms on drafting. That explains only part of the 1.74 s elapsed. The resident run used 2,253 MiB of reported free memory at the start of warmup and had 1,811 MiB available at the end. It eliminated draft reads during decode but moved 453 MB of loading into prefill. The total requested volume increased from 21.83 to 22.05 GB versus the earlier cached trial. Both direct modes remain opt-in.

### Warming retained experts

With `Q4H_WARM_SEED_SLOTS=24`, four CPU workers touched a byte on each page covering the highest-ranked 24 retained slots per layer. They touched 901.1 MiB of the 3,131.0 MiB seed in 189.46 ms, finishing during the draft KV update. The join took less than 0.05 ms. Reported compressed memory fell from 3,387.3 to 2,482.2 MiB during the warmup interval, which also includes dense weight warmup.

This launch started fair and reached serious. It ran at 638.83 prefill and 23.95 decode tok/s with the reference hash, 1,470 trunk misses and 140 draft misses. The first cycle took 396.23 ms, including 136.27 ms of expert reads. The median cycle took 148.7 ms. The raw task counters advanced 8,792,292,096 during prefill and 1,976,148,214 during decode. The first cycle still took longer than in the earlier fair 96-slot launch, so the preset leaves seed warmup disabled. Use `--warm-seed-slots 24` to check the measured bytes and time.

### Expert reads and ANE scheduling

Use the 96-slot cap and the two diagnostic flags from the preset. The staged trial adds `Q4H_DECODE_ALIGNED_READS=1`. The worker trial adds `Q4H_ANE_SH_WORKER=1` to ordinary reads. A persistent Swift task processes one submission at a time for each of the two shared-expert streams. Both modes wait for CoreAI to finish before the next consumer can use the result.

Append `--draft-weights cached --shared-worker 0` to the wide NAX verification command for the control. Change the worker value to 1 for the persistent task. For staging, also pass `--require-aligned-reads`. The verifier checks one shared-expert call on all 40 layers per verification cycle, the total ANE calls including GDN, and the wait time. These are cumulative host waits, some of which overlap GPU work.

These three cold launches used the same signed binary, in the order shown. All returned the reference hash and passkey, accepted 36 of 41 drafts over 11 cycles and ran 4,500 prefill and 506 decode ANE calls. The 440 shared decode calls are included in the 506. The app reported zero binding fallbacks and executed 13 Accelerate PLE projections in each trial.

| Metric | Staged reads | Ordinary reads | Ordinary reads + worker |
| --- | ---: | ---: | ---: |
| Thermal at start / after prefill / end | fair / serious / serious | fair / fair / serious | fair / fair / fair |
| Prefill tok/s | 635.90 | 679.39 | 697.27 |
| Decode tok/s | 18.84 | 26.95 | 26.03 |
| First / median cycle ms | 365.21 / 208.1 | 357.42 / 144.7 | 363.73 / 155.7 |
| Shared ANE host wait ms, prefill / decode | 590.89 / 52.64 | 571.53 / 68.35 | 565.16 / 72.17 |
| Trunk / draft misses | 1,466 / 134 | 1,477 / 135 | 1,479 / 134 |
| Trunk / draft read ms per cycle | 71.42 / 7.50 | 50.08 / 7.14 | 50.60 / 7.11 |
| Process CPU s | 4.96 | 4.67 | 4.66 |
| Raw task energy, prefill | 8,573,387,301 | 8,340,849,726 | 8,519,076,692 |
| Raw task energy, decode | 2,414,580,883 | 2,205,898,142 | 2,226,938,151 |

Staging read 4,398 projections without falling back. Padding added 71.78 MB beyond the logical count. The third and fourth cycles took 495 and 337 ms. Trunk reads took 42.6% longer per cycle than direct reads into the cache slots. The worker run had 2.6% faster prefill, 3.4% slower decode and a 1.9% larger combined task counter than the ordinary control. Thermal states differed. Neither experiment changes the default.

At 26.95 tok/s, decode used 1,744.2 ms. Removing all 68.35 ms of host waits for shared experts would yield at most 28.05 tok/s with other times unchanged. For 80 tok/s, all 47 committed tokens must fit in 587.5 ms. Reads across the 11 cycles took 629.4 ms, and the GPU layer host interval averaged 94.8 ms per cycle. These times overlap. More ANE shared-expert submissions alone cannot cover the gap.

### Accelerate tail and NAX query order

The revised K/V tail converts K weights into its existing 4 MiB buffer while Metal produces the attention input. It waits for that input, computes the partial K projection via Accelerate, then reuses the buffer for V. The teardown reports K preparation as part of conversion and SGEMM time. It reports the remaining wait for the input separately. The final 55 rows are independent of the aligned NAX K/V prefix. Full Q remains on NAX.

With `Q4H_QSA_HEAD_ORDER=1`, each K/V head gets a contiguous set of threadgroups, starting with the queries that have the largest causal window. All 32-key softmax updates, K/V addresses, output indices and decode dispatches stay the same. The CPU reference test compares reordered and ordinary NAX results bitwise at lengths of 16, 17, 23, 32 and 65 tokens, including a final partial tile, a change of running maximum and NaNs outside the live cache.

A separate Metal Mac timing test used random data and the two real pass sizes. Each sample averaged two GPU times for each order, running the control first and last. For 8,960 queries at position zero, ordinary order took 78.59–79.12 ms and grouped order took 75.41–75.48 ms. For 8,887 queries at position 8,960, ordinary order took 213.03–215.44 ms and grouped order took 202.35–202.71 ms. Outputs matched bitwise. These timings cover one attention kernel on the Mac.

For the phone runs, keep the 96-slot cap, ordinary reads, the default shared-expert task settings and the diagnostic flags. Add `Q4H_ACCELERATE_KV_TAIL=1` and use `--require-hybrid-prefill` alongside the wide NAX, p3072, 30-layer, batch, decode, worker 0 and one-slot checks. To use the new NAX ordering as well, add `Q4H_QSA_HEAD_ORDER=1` to the app environment and `--require-head-order` to the verifier.

Both trials below ran on the same signed Release binary. The first selected the preset and tail through environment variables. The second selected the same profile via `-long_prefill duoTail`, which passes the chat picker's session setting to the engine, and enabled the head order flag. Both used a 4,096 MiB expert cache, a 96-slot cap and 3,121.5 MiB of seeded weights. Both stayed at fair, matched the full hash, passed retrieval, and accepted 36 of 44 drafts in 11 cycles. Each had 4,500 prefill ANE calls, 506 decode ANE calls, 20 Accelerate K/V projections, 13 Accelerate PLE projections and 90 NAX verification dispatches.

| Metric | Ordinary order | Grouped by K/V head |
| --- | ---: | ---: |
| Prefill tok/s from logged time | 701.55 | 711.99 |
| Decode tok/s | 21.73 | 23.04 |
| Prefill / decode ms | 25,439.4 / 2,162.9 | 25,066.2 / 2,040.1 |
| GPU trunk / expert time in prefill, ms | 12,814 / 10,404 | 12,564 / 10,350 |
| Shared ANE prefill / decode host wait ms | 556.57 / 62.62 | 559.09 / 65.35 |
| K preparation / K+V conversion and SGEMM ms | 2.26 / 10.31 | 2.46 / 10.26 |
| Waiting for the GPU prefix, cumulative ms | 472.05 | 455.60 |
| First / median verification cycle ms | 384.19 / 144.6 | 365.46 / 151.9 |
| Trunk / draft read ms per cycle | 59.68 / 7.81 | 58.18 / 7.89 |
| Raw task energy, prefill | 8,637,237,323 | 8,741,736,807 |
| Raw task energy, decode | 2,312,696,203 | 2,313,357,248 |

Both passed the verifier's 700 tok/s prefill check. The second launch finished prefill 373.2 ms sooner and the combined raw counter rose 1.0%. The changed dispatch order applies only to prefill. Decode variability includes longer early cycles. One pair is insufficient to establish energy savings or change the default ordering. The K/V times include conversion. The host waits for earlier work on the GPU queue before reading the input, so the prefix wait cannot be assigned to the CPU matrix multiplications. Accelerate dispatch is verified, while AMX hardware occupancy and whole-device joules remain unmeasured.

### Engine Settings comparison

The chat settings sheet exposes **Long-context inference** on supported A20 devices for context limits above 16,384. Automatic remains the default. A change to the choice reloads the engine when the settings are applied. A smaller context bypasses these optimizations even if the preference is saved. The CLI passes the same session choices without modifying chat preferences.

For the 32K context length and 5.50 GB chat RAM budget the app computes a 4,160 MiB expert cache. Set `DEVICE` and `DD` as in [Reproduce](#reproduce) and run the following once per profile, cooling the phone in between. Only the mode and diagnostic environment variables are set. The table below records the earlier settings. To reproduce those on the current build, add `"Q4H_PREFILL_SEED":"80","Q4H_QSA_HEAD_ORDER":"0"` to the launch environment for `duoTail`.

```sh
profile=duoTail  # use duo for the basic preset
xcrun devicectl device process launch --device "$DEVICE" --terminate-existing \
    --console --environment-variables '{"MPSGRAPH_ANE_BONDED_COMPILE_MODE":"2","Q4H_PROFILE_CYCLES":"1","Q4H_DEBUG_MEM":"1"}' \
    --timeout 240 com.anemll.forge -- -hybrid_full -max_ctx 32768 \
    -moe_cache_mib 4160 -long_prefill "$profile" -prompt prefill18k -n_gen 48 -runs 1 -autoexit \
    2>&1 | tee "$DD/$profile.log"
tail_check=
if [ "$profile" = duoTail ]; then tail_check=--require-hybrid-prefill; fi
python3 -B verify_duo_benchmark.py --require-wide-qk --shared-block 3072 --shared-layers 30 \
    --require-nax-decode --require-gdn-batch --decode-window-slots 1 --draft-weights cached \
    --shared-worker 0 $tail_check "$DD/$profile.log"
```

The two 17,847-token runs on the installed build below both matched the reference hash, passed retrieval and committed 47 decode tokens over 11 cycles, accepting 36 of 41 drafts. Both reported 180 p3072 shared-expert calls, 352 GDN transfer batches, 80 NAX decode dispatches and 13 Accelerate PLE projections. The tail setting also ran 20 K/V projections. The measurements exercise the engine options through the CLI. They do not include SwiftUI rendering.

| Metric | ANE + NAX with Accelerate tail | ANE + NAX |
| --- | ---: | ---: |
| Thermal at start / after prefill / end | fair / fair / fair | fair / serious / serious |
| Prefill tok/s | 650.41 | 594.24 |
| Decode tok/s | 25.47 | 26.22 |
| Elapsed s | 29.285 | 31.826 |
| Retained expert MiB | 2,872.9 | 2,874.8 |
| First / median cycle ms | 409.72 / 146.8 | 375.05 / 148.1 |
| Logical MB per decoded token | 37.289 | 37.048 |
| Raw task energy, prefill | 8,685,801,125 | 7,830,162,807 |
| Raw task energy, decode | 2,026,919,686 | 2,174,221,928 |

The tail run finished 2.54 seconds sooner and had a 7.1% higher combined task counter. Both the thermal state and GPU timings differed. This pair cannot isolate the effect of the tail or establish battery savings. The faster 711.99 tok/s run used the grouped ordering, the 96-slot limit and a 4,096 MiB cache. The [current tail profile](#tuned-accelerate-tail-profile) preserves the user's RAM choice.

### Short verification and CPU wakeups

The final Release build ran a 62-token code prompt with 16,384 context capacity, a 4,544 MiB expert cache and a 24-token generation budget. Five independent launches each ran once cold and twice warm. The first four selected `-long_prefill duoTail` and used ordinary polling, delayed polling, delayed polling and ordinary polling in that order. The fifth selected `-long_prefill duo` and `Q4H_ANE_SH_WORKER=1`. The long preset remained inactive at the context boundary. All 15 runs returned `56835c4fde12e3c3`, committed exactly 23 decode tokens and executed 40 shared ANE calls per cycle. All finished at serious thermal pressure. The earlier 96-token variability remains a separate issue.

Delayed polling sets `Q4H_POLL_LEAD_US=200`. The CPU sleeps once after submitting a longer GPU job if the event has not already signaled. It keeps the existing completion check, timeout and subsequent 6,000 ns polling interval. The two delayed launches recorded 705 and 738 waits with an initial sleep. The Mac test also covers delayed polling with a deliberately unsignaled event and reuse after a timeout.

| Six runs per setting | Ordinary polling | 200 μs initial sleep |
| --- | ---: | ---: |
| Decode tok/s over 138 tokens | 40.31 | 38.28 |
| Total verification cycles | 35 | 35 |
| Interrupt wakeups per 23 decode tokens | 27,194 | 22,933 |
| Mean decode CPU ms | 229.94 | 238.28 |
| Mean logical MB per decoded token | 9.87 | 9.91 |
| Mean raw task energy during decode | 654,279,220 | 631,467,848 |

The delay reduced interrupt wakeups by 15.7% and the raw decode counter by 3.5% while throughput fell 5.0%. Both controls had six cold verification cycles. The two delayed launches had five and six. Control throughput varied substantially with launch order. The initial sleep stays off by default.

## Resident GDN layers during verification

The long preset accepts two additional benchmark configurations. `-ane_layers 3` keeps layers 0, 1 and 2 resident. `-ane_mask 0x1` keeps only layer 0. Both use the first T6 bundle. The default six-layer option also keeps layers 16, 17 and 18 in a second bundle. All three keep the layer 0 input path for Accelerate and stream all 30 GDN layers on the ANE for long prefill. During decode, each cycle still uses the ANE for 40 shared experts. The remaining GDN layers use the Metal path and its existing recurrent state handoff. The smaller masks are opt-in and limited to the benchmark in the app.

Run the [Engine Settings comparison](#engine-settings-comparison) with `-long_prefill duoTail`, 4,096 MiB of expert cache and the selected mask. Add `"Q4H_PREFILL_SEED":"96","Q4H_QSA_HEAD_ORDER":"1"` to the launch environment and `--require-head-order --decode-gdn-layers 3` to the verifier for the three-layer variant. Change 3 to 1 or 6 as appropriate. The verifier checks the requested ANE mask, number of resident models, corresponding number of GPU layers and calls per verification cycle. Older `ANE_VERIFY` lines counted the shared-expert bundles as chunks. The current chunk count excludes those bundles. The call totals include their work.

With `Q4H_PROFILE_CYCLES=1`, the updated build also times the verification loop's Metal submissions and completion waits. Each `verify host` line covers the main model from input to logits, excluding neural drafts and rollback. Its `fallback` time is part of the wait total. It measures the remaining command-buffer wait when an event check exceeded the configured window. The longest interval is labeled with the host layer issuing the call. Layer 40 in these records represents the output head. A wait can include earlier queued work. Use `--require-verify-host` to cross-check rows against proposals and committed tokens, completion counts against the mask, and host times against each cycle. The single-row verification path consumes the device argmax directly and skips collecting the five prefill candidates.

All three cold launches ran 4,500 prefill ANE calls and accepted 36 drafts in 11 cycles. The six-layer and one-layer runs used the same signed binary with host profiling and 41 draft tokens each. The three-layer trial used the prior binary and drafted 44 tokens. Retrieval and the full token hash passed in all three.

| Metric | 1 GDN layer | 3 GDN layers | 6 GDN layers |
| --- | ---: | ---: | ---: |
| Thermal at start / after prefill / end | fair / fair / fair | fair / serious / serious | fair / fair / fair |
| Prefill tok/s | 690.20 | 654.83 | **723.79** |
| Decode tok/s | 22.07 | 22.11 | **28.15** |
| Prefill / decode ms | 25,857.6 / 2,129.2 | 27,254.6 / 2,125.9 | 24,657.7 / 1,669.5 |
| ANE calls in decode, including 440 shared | 451 | 473 | 506 |
| First / median cycle ms | 328.23 / 179.9 | 323.63 / 148.7 | 354.54 / 139.6 |
| GDN on ANE ms/cycle | 5.1 | 8.4 | 15.3 |
| GPU layer wall time ms/cycle | 149.5 | 119.4 | 90.6 |
| Trunk and draft reads ms/cycle | 67.68 | 67.55 | 56.70 |
| Verification submit / wait ms, total | 15.03 / 1,056.70 | unavailable | 15.66 / 622.74 |
| Of which waiting after timeout, ms | 523.86 | unavailable | 137.49 |
| End footprint MB | 5,251.9 | 5,255.7 | 5,355.6 |
| Process CPU s | 4.88 | 5.07 | 4.36 |
| Raw task energy, prefill | 8,993,337,729 | 8,559,598,578 | 8,292,246,989 |
| Raw task energy, decode | 2,332,764,369 | 2,329,330,036 | 2,341,488,177 |

Six layers decoded 27.5% faster than one in this pair. The combined task counter fell 6.1%, driven by prefill. The decode counter alone rose 0.4%. The one-layer run encountered two large stalls during verification. Storage timings and GPU waits varied, so this comparison cannot attribute the entire difference to the ANE mask. Six remains the default.

For 80 tok/s, 47 decoded tokens must finish within 587.5 ms. The six-layer run averaged 151.8 ms per cycle against a 53.4 ms budget. Its host waits for Metal alone totaled 622.74 ms. Its expert reads totaled 623.7 ms. These intervals overlap. The full 11-cycle decode needs to save 1,082 ms.

### Metal residency during decode

With `Q4H_DECODE_RESIDENCY_MIB=512`, the engine requests residency for dense trunk projection views during the transition to decode. It excludes the vocabulary head, expert arena and staging buffers. It caps the request at 512 MiB with a 1,536 MiB reserve. If reported headroom falls below 768 MiB at a verification boundary, the engine releases the request. It also releases it at the end of generation, new prefill, reset or teardown. Regular buffer bindings are unchanged. The log reports the request and setup time. It cannot tell how many pages actually remained resident.

These two launches used the same signed binary and the six-layer configuration above. Both kept 3,121.5 MiB of seeded experts, returned the expected hash and accepted 36 tokens over 11 cycles. The request covered 27 views totaling 501.81 MiB and added 69.28 ms of setup in prefill. The log passed `--require-decode-residency`. The control ran second.

| Metric | Residency requested | Off |
| --- | ---: | ---: |
| Thermal at start / after prefill / end | fair / fair / serious | fair / fair / fair |
| Prefill / decode tok/s | 671.78 / 22.18 | 700.67 / 24.97 |
| First / median / longest cycle ms | 350.14 / 158.9 / 395.9 | 377.49 / 152.5 / 377.5 |
| Drafted tokens | 41 | 44 |
| Verification wait / after timeout ms | 949.48 / 450.38 | 770.87 / 212.54 |
| Raw task energy, prefill | 8,484,586,899 | 8,346,824,155 |
| Raw task energy, decode | 2,438,233,459 | 2,230,337,682 |

In the residency trial, cycle three still spent 233.5 ms in Metal waits. Both thermal pressure and the draft count varied. The setting stays off. To diagnose future stalls, use `Q4H_PROFILE_CYCLES=1` and `Q4H_DEBUG_MEM=1` together. Subtract the `verify_begin` counters from `verify_end` for each batch. Faults, page-ins and decompressions are cumulative process counters. A value of −1 indicates an unavailable counter.

## Tuned Accelerate tail profile

Choosing **ANE + NAX with Accelerate tail** on a supported Duo above 16K selects grouped NAX attention and a 96-slot cap per layer on eligible cold two-pass prompts. The existing allocation and headroom checks can lower the number of retained experts. Automatic and the basic ANE + NAX profile retain their prior behavior. Use the [Engine Settings comparison](#engine-settings-comparison) command with `-long_prefill duoTail` and the diagnostic flags only. A 4,096 MiB cache matches the layer comparison. The 5.50 GB chat setting at 32K corresponds to 4,160 MiB.

For the updated profile use the following checks, changing the path to the captured log if needed.

```sh
python3 -B verify_duo_benchmark.py --require-head-order --require-hybrid-prefill \
    --shared-block 3072 --shared-layers 30 --require-nax-decode --require-gdn-batch \
    --decode-window-slots 1 --draft-weights cached --shared-worker 0 \
    --decode-gdn-layers 6 --require-verify-host --kv-tail-tiles 0 "$DD/duoTail.log"
```

The default tail covers 55 rows on the second pass of this prompt. Set `Q4H_KV_TAIL_TILES=16` in the app environment and pass `--kv-tail-tiles 16` to include the previous 16 full tiles as well. That moves 2,103 rows per attention layer to Accelerate. The first pass stays aligned and uses NAX throughout. On the second pass NAX handles full Q and the first 6,784 rows of K and V. The enlarged staging buffers are temporary. The baseline staging size returns at prefill teardown. The gap from the end of the GPU projection command to the start of the tail copy includes scheduling. Missing GPU timestamps lower the sample count.

The Metal Mac test compared both output planes against full NAX for nine tail sizes from 1 through 2,175. The aligned prefix matched bitwise, the largest absolute error was 0.0000074 and the guard bytes stayed intact. Accelerate SGEMM is observable here. AMX occupancy and whole-device energy remain unmeasured.

### Same-build results at the chat RAM budget

All four launches used the same signed build and 4,160 MiB expert cache. Each started a fresh process and a fresh model session. The OS file cache can persist across launches. All stayed at fair thermal pressure, verified the passkey and hash `32d08002dd963729`, and accepted 36 tokens in 11 verification cycles. All reported 4,500 ANE prefill calls including 180 shared-expert calls, 506 ANE decode calls including 440 shared-expert calls, 13 Accelerate PLE projections and 20 Accelerate K/V projections.

The table follows launch order. The first and last launches used the app's tail settings with no tuning overrides. The wide trial added only `Q4H_KV_TAIL_TILES=16`. The previous settings used `Q4H_PREFILL_SEED=80` and `Q4H_QSA_HEAD_ORDER=0`. For the previous settings use `--require-wide-qk` in place of `--require-head-order` in the verification command.

| Metric | After install | Wide tail | Previous settings | Repeat |
| --- | ---: | ---: | ---: | ---: |
| Seed cap / tail rows per attention layer | 96 / 55 | 96 / 2,103 | 80 / 55 | 96 / 55 |
| Prefill tok/s | 640.78 | 688.29 | 723.96 | **736.18** |
| Decode tok/s | 22.85 | 20.78 | 26.94 | **30.25** |
| Prefill / decode ms | 27,851.8 / 2,056.7 | 25,929.5 / 2,261.4 | 24,651.8 / 1,744.3 | 24,242.7 / 1,553.6 |
| Page-ins during prefill | 114,684 | 37,552 | 37,621 | 21,559 |
| Retained experts MiB | 3,122.3 | 3,140.2 | 2,872.9 | 3,122.3 |
| K/V conversion and SGEMM ms | 17.28 | 91.92 | 8.80 | 8.27 |
| GPU projection / gap to copy ms, 10 samples | 776.89 / 0.02 | 689.81 / 0.01 | 650.67 / 0.00 | 644.55 / 0.00 |
| Drafts proposed | 41 | 44 | 41 | 41 |
| First / median verification cycle ms | 354.61 / 161.7 | 364.64 / 181.1 | 364.72 / 142.3 | 337.00 / 123.7 |
| Metal waits during verification ms | 919.37 | 1,110.46 | 652.54 | 530.28 |
| Logical MB per decoded token | 34.583 | 34.963 | 37.597 | 35.033 |
| Process CPU seconds | 4.94 | 4.98 | 4.33 | 4.25 |
| Raw task energy, prefill | 9,100,108,496 | 8,656,591,967 | 8,371,762,297 | 8,162,535,750 |
| Raw task energy, decode | 2,329,998,082 | 2,505,974,996 | 2,289,467,482 | 2,534,840,954 |

The last two launches differed by 1.7% in prefill speed and 12.3% in decode speed in favor of the tuned setting. Requested decode bytes fell 6.8%. The prefill task counter fell 2.5%, the decode counter rose 10.7% and the combined counter rose 0.34%. The difference in page-ins between the two identical launches is larger than the differences between settings. These are individual observations. The app keeps the 55-row partial tile for this prompt and leaves extending the tail opt-in. Neither the absolute battery cost nor a sustained speedup follows from these trials.

In the repeat, all 11 longest per-cycle Metal waits were at the output head. The first cycle alone consumed 337 ms of the 587.5 ms decode budget for 80 tok/s. Expert read intervals totaled about 624 ms, and verification took 141.2 ms per cycle on average including drafting and rollback. At the observed 4.27 tokens per cycle the target budget is 53.4 ms. The full run passed `--require-prefill-target` and failed `--require-target`.

For the short-prompt check, a 16,384-token context, 4,544 MiB cache and 24-token generation cap ran once cold and twice warm with both the extended-tail and residency flags set. Neither path activated. The three runs returned the reference hash `56835c4fde12e3c3` and committed exactly 23 decode tokens each.

## Passage selection

The default cold two-pass path retains the most frequent experts used near the end of the prompt. An experiment also considers an earlier passage likely to be relevant to the final question. The extra work runs only with a separate prefill arena, an empty cache and the Duo long preset. It never uses future drafts, changes a router decision or skips token verification.

The planner looks for a 48-token passage containing at least four distinct terms from the final query window. It excludes terms with more than eight occurrences before that window. Ties favor later passages. During normal prefill it counts routed experts in the selected span in the first 12 layers. It keeps only a histogram of these routes and discards it after prefill. The recent window has twice the weight of the matched passage. Missing or incomplete matches leave the corresponding layer on the ordinary policy.

* `Q4H_PREFILL_PASSAGE=2` changes only the rankings. Add `--passage-seed rerank` to the [tuned tail checks](#tuned-accelerate-tail-profile).
* `Q4H_PREFILL_PASSAGE=1` can also retain up to 16 additional experts in each of the 12 layers. The same slot limit, available memory check and 1,280 MiB reserve still apply. Use `--passage-seed expand` to require actual additional slots.
* For the control, omit the variable and the corresponding check. Use the same 4,160 MiB cache, 32K context and 48 output tokens for each trial.

A temporary diagnostic captured the synthetic 17,847-token workload's route IDs. The diagnostic was removed from the app before the timed comparisons. Replaying the native planner and ClassLRU with the actual per-layer capacities, token counts and pinned experts reproduced 1,470 trunk misses and 1,410.0 MB in the diagnostic run. Reranking projected 1,399 misses and 1,352.3 MB. Allowing additional slots projected 1,347 misses and 1,309.3 MB. These estimates exclude the draft model and cannot predict stalls. The trace guided the choice of early layers, so results on this retrieval prompt may overstate the benefit on other workloads.

Of the 1,309.3 MB remaining in the expansion replay, 1,224.0 MB came from distinct weights absent when decoding began. With this initial cache, even ideal eviction decisions could save at most another 85.3 MB of trunk reads. The first cycle alone requested 230.9 MB before draft weights.

### Passage results on Duo

These four cold launches used the same signed Release build, in the order shown. Each stayed at fair thermal pressure, matched the retrieval key and full token hash, ran 4,500 prefill and 506 decode ANE calls, and accepted 36 of 41 drafts across 11 cycles. All three passage trials found 11 distinct query terms and used all 12 early layers. Both expansion trials added 126 slots across those layers. The first trial was the first model launch after installation.

| Metric | Expand | Rerank | Control | Expand repeat |
| --- | ---: | ---: | ---: | ---: |
| Prefill tok/s from logged time | 676.02 | 717.96 | **725.99** | 713.06 |
| Decode tok/s | 20.99 | 24.85 | **26.33** | 25.46 |
| Retained experts MiB | 3,225.3 | 3,122.3 | 3,122.3 | 3,225.3 |
| Trunk / draft misses | 1,345 / 135 | 1,393 / 134 | 1,470 / 135 | 1,341 / 134 |
| Logical MB per decoded token | 32.848 | 33.681 | 35.087 | 32.822 |
| Trunk read ms/cycle | 51.535 | 50.915 | 50.831 | 47.288 |
| Verification Metal wait ms | 1,139.49 | 779.31 | 693.47 | 764.44 |
| First cycle ms | 369.42 | 369.34 | 356.34 | 374.20 |
| Raw task energy, prefill | 8,564,657,118 | 8,372,146,471 | 8,505,181,023 | 8,528,748,353 |
| Raw task energy, decode | 2,502,197,046 | 2,233,366,584 | 2,276,292,536 | 2,224,672,755 |

On the repeat, expansion reduced logical bytes per decoded token by 6.5% relative to the control. Total trunk read time fell by 39.0 ms while Metal waits rose by 71.0 ms. The intervals can overlap. Decode throughput fell 3.3%. The raw decode counter fell 2.3% and the combined counter fell 0.26%. Reranking alone lowered the combined counter by 1.6% with 5.6% slower decode. Both options remain off by default. There is no clear end-to-end or battery benefit.

The native tests cover split tiles across passes, incomplete coverage, repeated terms, tie breaking, malformed expert IDs, reserve checks and bounded cache fills. At 16K context capacity, the expansion flag had no effect on the 62-token code prompt. The cold and two warm runs returned `56835c4fde12e3c3` and committed 23 decode tokens each.

## Draft vocabulary

The draft model normally scores the first 73,728 rows of the output matrix, cached as Q4_0. A trace of the retrieval test showed three consecutive one-token commits. The first correct prediction in that group was a single punctuation token outside this range. A draft that cannot propose that token forces an extra verification boundary in the answer.

The optional `Q4H_DRAFT_PREFIX` setting keeps 73,728, 32,768 or 16,384 cached rows and appends two groups of Q5_K rows from the original model. The first group contains up to 2,048 distinct normal tokens from the prompt in order of recency. The second contains up to 2,048 punctuation and whitespace pieces of at most four ASCII bytes. Only rows missing from the preceding groups are added. The selection code uses no benchmark answer or fixed token IDs. The retrieval trace informed the design, so the results may differ on other tasks and languages.

The engine prepares the extra rows during prefill after releasing scratch on the eligible cold two-pass Duo path. It requires 1,536 MiB of available memory, a compatible cached head and the original Q5_K matrix. If preparation fails, the engine keeps the normal draft vocabulary. The temporary storage for the extra weights is bounded at 5.5 MiB. A smaller prefix reduces the draft projection work while leaving the 81 MiB file mapping intact. These weight counts describe the logical matrix sizes. They do not measure memory bandwidth or SSD reads.

The draft confidence check uses logits from both groups and the prefix. The selected row is translated back to a token ID before verification. The target model still scores all 248,320 rows. Reducing the draft vocabulary can change acceptance and batch sizes. Each run must pass both retrieval and the full reference hash. A Metal Mac test compares gathered Q5_K rows with the original projections bit for bit, including an odd row count and guards around the output.

Use the [tuned tail profile](#tuned-accelerate-tail-profile) with 4,160 MiB of cache and the cycle and memory diagnostics. For the compact option use `-long_prefill duoCompact` and add `--draft-prefix 32768` to the verifier. The equivalent experimental configuration uses `-long_prefill duoTail` with `"Q4H_DRAFT_PREFIX":"32768"` in the launch environment. Substitute `73728` for the prefix in both the environment and the verifier to keep the entire cached head and add the new rows. For the control use `duoTail` and omit the prefix override and its check. The verifier checks the vocabulary size, neural proposal count and accepted extra proposals. It also checks one Accelerate PLE projection per prefill pass and one per verification cycle.

### Draft vocabulary results on Duo

The table shows four cold launches on one signed Release build, in order. The first was the first model launch after installation. All stayed at fair thermal pressure and passed retrieval, the 48-token hash and the 700 tok/s prefill check. Each ran 4,500 ANE prefill calls, 20 Accelerate K/V projections on the final 55 rows and one Accelerate PLE projection in each prefill pass and verification cycle. Each cycle used six GDN layers and 40 shared experts on ANE. The compact runs added 25 prompt and 1,759 punctuation rows. All three proposals from those extra rows were accepted in both runs.

| Metric | Extended 73,728 | Compact 32,768 | Control | Compact repeat |
| --- | ---: | ---: | ---: | ---: |
| Prefill tok/s | 719.35 | 728.46 | 730.90 | 718.20 |
| Decode tok/s | 23.79 | **32.46** | 30.54 | 30.19 |
| Decode ms | 1,976.0 | 1,447.8 | 1,538.8 | 1,556.8 |
| Verification cycles | 10 | 10 | 11 | 10 |
| Accepted / proposed | 37 / 38 | 37 / 41 | 36 / 41 | 37 / 38 |
| Draft projection MiB per proposal | 81.85 | 38.40 | 81.00 | 38.40 |
| Setup during prefill, ms | 3.79 | 4.96 | 0 | 5.55 |
| Summed draft time, ms | 188.97 | 174.72 | 191.87 | 172.61 |
| Decode ANE calls | 460 | 460 | 506 | 460 |
| Verification Metal wait, ms | 890.77 | 488.44 | 524.80 | 594.94 |
| First cycle, ms | 352.03 | 333.01 | 337.09 | 346.29 |
| Logical expert and PLE MB per decoded token | 33.729 | 33.971 | 34.917 | 33.765 |
| Raw task energy, prefill | 8,713,998,367 | 8,569,088,481 | 8,222,329,211 | 8,762,685,530 |
| Raw task energy, decode | 2,466,375,206 | 2,445,946,627 | 2,544,459,649 | 2,159,611,797 |

The compact vocabulary reduced the logical projection weight size per proposal by 52.6% and removed one verification cycle. The first compact run was 6.3% faster in decode than the control, and its repeat was 1.1% slower. Both took less time drafting. Host waits varied enough to obscure the effect on throughput. The raw decode counters fell 3.9% and 15.1%, while the combined counters rose 2.3% and 1.4%. These samples do not demonstrate whole-device battery savings. The compact option remains off by default.

At 32.46 tok/s the full 47-token decode still needs to save 860.3 ms to reach 80 tok/s. At ten cycles this would require 58.75 ms per cycle. The first cycle took 333 ms. Read intervals for main and draft experts totaled 603.7 ms, already above the entire 587.5 ms budget. These intervals can overlap GPU work. Removing even all 174.72 ms of draft time alone would leave the run well short of the goal.

### Compact profile in the app

The next signed Release build added the compact option to Engine Settings. These two cold launches used `-long_prefill duoCompact` with no draft prefix override. The CLI exercises the same session setting as chat and excludes SwiftUI rendering. Both runs stayed at fair thermal pressure, verified the passkey and all 48 output tokens, and accepted 37 of 38 proposals over 10 cycles. Both used 34,552 draft rows and accepted all three proposals from the added rows. Each ran 4,500 ANE prefill calls, 460 ANE decode calls, 70 NAX split verification calls, 20 Accelerate K/V projections and 12 Accelerate PLE projections. The counters establish the Accelerate path. The phone did not expose AMX occupancy.

| Metric | First launch after installation | Repeat |
| --- | ---: | ---: |
| Prefill tok/s | 719.05 | 727.38 |
| Decode tok/s | 25.79 | 32.5 |
| Decode ms | 1,822.6 | 1,445.9 |
| First cycle ms | 352.91 | 335.11 |
| Verification Metal wait ms | 749.16 | 496.35 |
| Expert read intervals ms | 713.41 | 604.13 |
| Raw task energy, prefill | 8,954,581,035 | 8,374,624,264 |
| Raw task energy, decode | 2,483,105,923 | 2,418,197,572 |

The app reported 32.50 tok/s on the repeat. Dividing 47 tokens by the rounded logged time gives 32.51. Both runs passed `--require-prefill-target` and failed the combined `--require-target` check. At 16K context capacity, the 62-token code prompt kept the regular draft head. One cold run and two warm runs within the same process returned the reference hash `56835c4fde12e3c3` and committed exactly 23 decode tokens each.

## Router scores for the cold expert cache

The router scores 256 experts and selects eight per token. The normal cold seed counts the last 40 tokens' selections, with ties in favor of lower expert IDs. The experiment gives each selected expert five votes and gives one vote to each of the following eight experts. This changes which weights the app copies into the cold cache. Inference still executes the original eight routed experts with unchanged weights.

Set `Q4H_PREFILL_NEAR=4` to allow up to four additional slots per layer beyond the ordinary fill. Values 1 through 16 are supported. The existing 96-slot ceiling, per-layer capacity, independent buffer requirement and 1,280 MiB reserve still apply. The experiment runs only on the cold Duo two-pass path. To also rank by the earlier matched passage, set `Q4H_PREFILL_PASSAGE=2`. Each passage selection then has half the weight of a recent selection. Neither experiment is enabled by default.

The final QSA pass produces all router logits together. GDN produces each tile's logits at offset zero while its route IDs have the full pass offset. The code reads the final window after the router completes, before packed expert projections reuse its storage. The planner retains a single histogram. It checks the selected eight against the GPU on every row, rejects nonfinite scores and drops incomplete windows. The planner never reads the following verification batches.

### Router replay

A temporary diagnostic on the 17,847-token retrieval workload recorded scores and selected experts for the tail of prefill and ten verification cycles. The phone reached serious thermal pressure. This run is for route analysis only. The original top eight agreed with sorting the scores on every captured row. The diagnostic was removed before the timed trials.

A native replay using the same cache planner, batch pinning, layer capacities and per-expert byte strides reproduced 1,429 trunk misses and 1,371.8 MB of reads. Adding the scores alone projected 1,354 misses and 1,299.1 MB. Combining scores with passage reranking projected 1,295 misses and 1,250.7 MB. The combined estimate uses the earlier trace of the same prompt for the passage, so it mixes observations from two runs. The replay estimates omit draft reads and memory pressure.

To check other positions, a separate replay used seven nonoverlapping 48-token regions from the end of the same prompt. Each used the preceding 40 tokens for ranking and eight batches of six tokens for the replay. Allowing four extra slots reduced the estimated bytes in all seven regions. The mean fell from 1,444.0 to 1,375.9 MB while the mean amount retained rose from 3,041.6 to 3,139.3 MiB. The ranking choices were informed by this prompt. Additional workloads would be needed to establish generality.

### Router measurements on Duo

Use the [compact profile](#draft-vocabulary) with the same cache and diagnostics. Add `--router-seed 4` to the existing verifier flags to require the planned limit, all 40 layers and a positive bounded number of additional slots. For the combined trial also use `--passage-seed rerank`. Omit both environment settings and their checks for the control.

These five cold launches used the same signed Release build in the order shown. Each passed retrieval and the full 48-token hash, committed 47 decode tokens in ten cycles, used 4,500 ANE prefill and 460 ANE decode calls, and ran 20 Accelerate K/V projections on the final 55 rows. The first three launches stayed at fair thermal pressure. Both repeats started nominal and ended fair. The router trials ranked all 40 layers in 3.88–4.70 ms and retained 120 extra slots. The combined trials also matched 11 terms across 12 layers. The controls used the unmodified compact draft profile.

| Metric | Router | Combined | Control | Combined repeat | Control repeat |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill tok/s | 722.82 | **731.35** | 710.98 | 658.95 | 666.08 |
| Decode tok/s | 21.10 | **33.61** | 20.14 | 11.05 | 11.82 |
| Accepted / proposed | 37 / 38 | 37 / 38 | 37 / 41 | 37 / 38 | 37 / 38 |
| Seeded MiB | 3,235.7 | 3,235.7 | 3,122.3 | 3,235.7 | 3,122.3 |
| Main model misses | 1,351 | 1,286 | 1,428 | 1,282 | 1,397 |
| Main model read MB | 1,296.70 | 1,241.19 | 1,371.19 | 1,235.09 | 1,335.96 |
| Total logical MB per decode token | 32.334 | 31.153 | 34.145 | 31.023 | 33.170 |
| Expert read intervals ms | 694.45 | 546.00 | 804.08 | 1,103.74 | 964.47 |
| Verification Metal waits ms | 1,149.84 | 492.66 | 1,142.82 | 2,614.23 | 2,557.05 |
| First cycle ms | 337.00 | 338.97 | 350.82 | 407.74 | 372.56 |
| Page-ins at prefill entry | 2,009 | 1,406 | 34,561 | 105,681 | 105,699 |
| Dense warmup ms | 81.6 | 67.9 | 82.9 | 374.5 | 224.6 |
| Raw task energy, prefill | 8,790,199,424 | 8,536,306,760 | 8,795,777,738 | 9,324,864,948 | 9,277,960,524 |
| Raw task energy, decode | 2,598,302,943 | 2,395,819,518 | 2,662,148,815 | 2,489,010,754 | 2,597,647,565 |

Across the two combined trials, logical reads per decoded token were 7.6% lower than across the two controls. Summed raw task counters were 7.1% lower in decode and 2.5% lower across both stages. The trials differed in initial page-ins, draft counts and Metal waits. Two comparisons cannot establish a consistent speed or battery benefit. The combined repeat read fewer bytes but ran slower than its control. The phone did not expose hardware AMX occupancy or whole-device joules.

The fastest run used 1,398.3 ms to decode 47 tokens. Reaching 80 tok/s requires saving 810.8 ms. Even without any expert read time, subtracting the full 546 ms would still leave 852.3 ms. I/O and GPU intervals can overlap. The three first launches passed the 700 tok/s prefill check and both repeats fell short. All five failed the combined throughput check.

With both flags present and the 32K compact profile enabled, the 62-token code prompt skipped the long-prompt cache planner and draft extension. One cold and two warm runs committed 23 decode tokens each and returned the reference hash `56835c4fde12e3c3`.

## Attention cache warmup and Metal timeouts

Add `Q4H_WARM_ATTENTION=1` to the [combined router trial](#router-measurements-on-duo) and pass `--warm-attention --require-timeout-gpu` to its verifier. This experiment runs after the trunk has completed, during the final draft K/V update, with separate buffers on the long two-pass path. It checks the memory reserve and all ten trunk layers before touching any pages. The draft layer and unused context stay outside the range. The option defaults to off.

With cycle profiling, the engine also reads the GPU timestamps for command buffers that already had to wait for completion after a shared-event timeout. This adds no additional synchronization. A missing timestamp reduces the sample count and fails the optional strict check. The GPU interval can start before the host waits. The host wait can include earlier queued work, scheduling and completion notification. Neither timer measures all GPU work.

One signed Release launch stayed at fair thermal pressure. It recorded 107,044 page-ins by prefill entry and warmed 348.6 MiB of K/V in 18.58 ms. Dense warmup took 216.9 ms and the final join took 4.5 ms. Prefill reached **651.77 tok/s**, followed by **16.75 tok/s** for 47 decode tokens. Retrieval and the full output hash passed with 37 accepted drafts out of 41, 4,500 ANE prefill calls and 460 decode calls. The task counters rose by 9,157,476,589 during prefill and 2,309,937,817 during decode. Both throughput targets were missed.

The first cycle took 340.12 ms with 74,307 decompressions during verification. The slowest cycle was the fifth at 478.34 ms. Across ten cycles, Metal host waits took 1,541.86 ms including 1,015.18 ms after timeout. The 204 corresponding GPU intervals summed to 329.23 ms. This leaves substantial host delay unexplained. A single run cannot isolate the effect of warming. Under the same flags the short code prompt skipped warmup and returned the reference hash in all three trials, with 33.45 cold and 55.23 and 57.03 warm decode tok/s.

## Cache capacity and initial occupancy

The [14-launch Duo sweep](DUO_VM_SWEEP.md) varied total capacity and prefill seed limits separately. The output head remained resident at all 56 samples. Reducing the seed cap to 64 at 4,160 MiB cut decompressions by 30.1% and gave 29.39 and 29.73 cold decode tok/s. Dropping capacity to 2,560 MiB cost more reads and produced 24.53 and 24.62 tok/s. Each launch verified 47 decode tokens, the exact 48-token hash and 4,500 + 460 ANE calls.

The optional `-followup` argument applies to `-prompt prefill18k -runs 1`. It preserves the conversation after the cold response, checks that 17,894 tokens were committed and submits the last prediction once with the next question. Under the same compact profile, one trial at 4,160 / 96 ran at 573.08 prefill and 22.52 cold decode tok/s. With the retained context it processed 38 additional inputs in 1,272 ms, retrieved the requested passkey and decoded 47 tokens at 31.61 tok/s. Cache hits reached 90.7% with 20.939 MB of logical reads per decode token. Both responses ended at serious thermal pressure. Check the second turn with `--followup-hash 9453b9b93707299f`. The teardown counters combine both turns, so use a single-turn launch for strict kernel totals.

### Top-2048 attention for draft proposals

Set `Q4H_MTP_SPARSE=1` with the 4,160 / 96 compact profile and VM diagnostics. Add `--require-draft-index` to the single-turn verifier. The existing M6 sparse reader depends on ANE index projections. This phone uses Metal for all eleven attention layers. The experiment uses block 40's learned projections for the draft alone. It preserves full attention for target verification and prefill. It requires compatible BF16 weights, NAX and a complete draft index. It switches to sparse attention at a zero-based position of 6,144. Short sequences, missing prefixes and unsupported configurations use dense attention.

The GPU keeps raw keys for rollback, pools completed four-token blocks, normalizes and rotates keys and queries, scores four heads, and selects 512 blocks in chronological order. The reader includes any final incomplete block. The verifier reconstructs exact coverage after each speculative rewind from the committed counts. The native `test_draft_index.mm` checks the projections, CPU score agreement, selection including ties, cache rewrites, short paths and a bitwise comparison against a physically gathered cache.

In one Duo launch the 38 proposals selected 77,877 of 679,061 visible keys. The same-build dense control and sparse launch both accepted 37 drafts, passed retrieval and produced the full reference hash. Draft time fell from 182.47 to 167.03 ms, but cold decode was 22.52 versus 22.39 tok/s. The dense trial ended at serious thermal pressure and the sparse run stayed fair. This test does not show an end-to-end improvement. The experiment stays off by default.

## iPhone 18 Pro Max shared experts

For the controlled app comparison see [0.1.2 versus 0.1.3 on the 18 Pro Max](TETRIS_012_VS_013.md). It covers the actual 31-token chat shortcut, a matching CLI prompt and the historical 59-token benchmark.

The signed optimized app is now **0.1.3 (1)**. The A20 settings picker **Decode shared experts** chooses ANE when available by default. GPU selects the existing Metal shared-expert computation, equivalent to `-ane_shexp 0`. The six recurrent ANE layers remain active. Long-prompt ANE settings are independent. The new setting persists and reloads the engine. Model weights and output rounding can differ between backends.

### Submission and completion

The 0.1.2 runner dispatched encoding on a dedicated user-interactive GCD queue and awaited completion in a detached Swift task. The optimized runner normally performs both in a single detached task. Set `Q4H_ANE_SH_QUEUE=1` to restore the earlier split for decode. The persistent worker experiment `Q4H_ANE_SH_WORKER=1` takes precedence over the queue. Enable `Q4H_PROFILE_SH=1` and `Q4H_PROFILE_CYCLES=1` to time submission until encoding starts, the synchronous encode call including binding setup, and return from encode through asynchronous completion. The semaphore wait overlaps those intervals. No stage measures isolated ANE hardware time.

Use `-hybrid_full -max_ctx 16384 -moe_cache_mib 4544 -prompt tetris -n_gen 128 -runs 2 -autoexit`. These tests used the same signed development binary on the 18 Pro Max before the version bump. All started and ended at nominal thermal state with Low Power Mode off. The phone had 13 verified h19p manifests, 136 entry points and 544 bonded-mode-2 fields. These are repeat prompts in the same process with the conversation reset. The second run times 127 decode tokens.

| Decode shared experts | Warm tok/s | Cycles | Dispatch ms | Encode ms | Drain ms | Join ms | Output hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Swift task A | 42.78 | 23 | 6.70 | 838.81 | 20.67 | 418.92 | `8bbc87b24f634e45` |
| GCD A | 34.69 | 25 | 4.83 | 1,289.12 | 29.51 | 747.73 | `830a080928ee8937` |
| GCD B | 39.06 | 25 | 5.38 | 1,128.44 | 28.98 | 614.32 | `830a080928ee8937` |
| Swift task B | 46.08 | 23 | 7.58 | 828.34 | 19.44 | 422.56 | `8bbc87b24f634e45` |
| Metal | 52.13 | 24 | — | — | — | — | `05db5a853866dadd` |
| Persistent worker | 34.62 | 25 | 10.02 | 1,432.36 | 21.83 | 880.04 | `830a080928ee8937` |

Warm logical expert read rates ranged from 1.93 to 2.09 GB/s. Dispatch time was too small to explain the joins. Switching to GCD alone did not recover the missing time. The outputs and counts differed, so the speed differences also include different work. An independent Release build from the unchanged source at `c9c4312` reached 31.06 and 50.12 warm tok/s under the same arguments. Both old runs committed 128 tokens in verification while displaying 127 decode tokens. That version lacks the full hash and truncates the final batch only after advancing model state. The results cannot establish a release regression.

### Matching the output

On the same phone, use `-n_gen 48 -runs 3` with the other arguments unchanged. All nine outputs including cold runs returned `3248d39f8c1cc3ea`. The two warm runs per configuration produced the following results. Each configuration had one launch. These samples used the final code before changing the build version to 0.1.3.

| Decode shared experts | Warm tok/s | Cycles | SLRU % | CPU ms/tok | Raw decode counter × 10⁻⁹ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Swift task | 48.45 / 49.01 | 9 / 9 | 99.4 / 99.7 | 10.89 / 10.75 | 2.079 / 2.101 |
| GCD | 47.17 / 51.88 | 9 / 9 | 99.6 / 99.5 | 11.06 / 9.96 | 2.196 / 2.001 |
| Metal | 64.47 / 58.23 | 8 / 9 | 99.7 / 99.2 | 5.12 / 5.80 | 0.930 / 1.067 |

Metal increased the mean of the two warm rates by 25.9% over the Swift task. CPU time per token fell by 49.5% and the raw decode counter by 52.2%. One Metal run used one fewer cycle. Even the nine-cycle Metal run reached 58.23 tok/s. These are short warm repeats of the same prompt. They do not establish battery savings, a general speedup for other conversations or a result for the Duo's 17,847-token target.

## Long-context decode shared experts on Duo

The signed 0.1.3 Release app used the [combined ranking trial](#router-measurements-on-duo), 32K context, 4,160 MiB expert cache and compact drafts. Both launches started at fair thermal pressure and finished prefill and decode at serious. GPU ran first. The only configuration change was `-ane_shexp 0` versus `-ane_shexp 1`. Both used `Q4H_PROFILE_SH=1`, `Q4H_PROFILE_CYCLES=1`, `Q4H_DEBUG_MEM=1`, `Q4H_PREFILL_SEED=96`, `Q4H_PREFILL_NEAR=4` and `Q4H_PREFILL_PASSAGE=2`.

| Decode shared experts | GPU | ANE |
| --- | ---: | ---: |
| Prefill tok/s | 531.90 | 594.82 |
| Cold decode tok/s | 29.59 | 28.63 |
| Decode time ms | 1,588.3 | 1,641.5 |
| First cycle ms | 325.5 | 359.1 |
| Accepted / proposed | 37 / 41 | 37 / 38 |
| ANE calls in decode | 60 | 460 |
| Shared expert join ms | — | 62.1 |
| Verification Metal wait ms | 705.9 | 695.9 |
| CPU ms per decoded token | 15.40 | 18.85 |
| Raw decode energy counter | 1,940,794,559 | 1,947,366,337 |

Both launches passed retrieval, committed 47 tokens after prefill in ten cycles and matched the full 48-token hash `32d08002dd963729`. Both verified 4,500 prefill ANE calls, including 180 p3072 shared calls, NAX attention, and 550 token-layers on the Accelerate K/V tail. For decode, verify the first log with `--gpu-shared --decode-gdn-layers 6` and the second with `--shared-worker 0 --decode-gdn-layers 6`. Both failed `--require-target`. The decode task counters differed by 0.34%. This pair does not support a universal backend change or explain the different prefill rates. The largest measured cost during verification remained the Metal host wait.

## Wider router ranking and deferred copies

With the same 17,847-token prompt, a native replay of ten verification cycles projected 1,250.7 MB of trunk reads at four extra slots and 1,172.4 MB at sixteen. Seven additional 48-token regions of the same prompt also favored sixteen in replay. The simulated mean fell from 1,375.7 to 1,302.1 MB. Replay cannot predict demand paging or how much cache the phone can fill.

A first phone trial at sixteen reached only 39 layers and failed the router check despite matching the answer. For limits above four, the two-pass path can now save the ranked IDs for layers 38 and 39 if the reserve prevents a full copy. After the final head finishes, it releases large scratch buffers and checks the source identity, available space and empty cache again before copying. This requires two independent weight buffers. Stale, borrowed or reused buffers are ineligible. The reserve still applies. The change leaves the usual four-slot trial and the app defaults alone.

The next two cold launches used one signed Release build, the same settings as the [ANE comparison](#long-context-decode-shared-experts-on-duo) and fair thermal state throughout. The wider trial ran first. Both passed retrieval, output hash `32d08002dd963729`, 37 of 38 drafts accepted, ten cycles, 4,500 prefill and 460 decode ANE calls and the Accelerate K/V tail. Neither met the 80 tok/s cold decode target.

| Measurement | Sixteen extra slots | Four extra slots |
| --- | ---: | ---: |
| Prefill tok/s | 710.34 | 727.60 |
| Cold decode tok/s | 18.97 | 33.43 |
| Seeded MiB | 3,382.5 | 3,235.7 |
| Logical reads MB per decode token | 30.954 | 30.983 |
| Read rate GB/s | 2.10 | 2.67 |
| Decode page-ins | 1,140 | 1,122 |
| Decode decompressions | 224,187 | 208,919 |
| Verification Metal wait ms | 1,380.21 | 493.76 |
| Shared expert join ms | 78.77 | 73.11 |
| Raw prefill + decode task counter | 11,297,373,180 | 10,780,422,099 |

The wider trial deferred one layer and filled all 96 requested slots in 39.689 ms. Check it with `--router-seed 16 --require-tail-seed --passage-seed rerank`. Omit `--require-tail-seed` if testing a launch where the reserve allowed all copies immediately. The verifier checks any reported deferral when router validation is enabled. The extra 146.8 MiB saved only 0.029 MB of reads per token in this pair. Four remains the better experimental starting point. The variation in Metal waits and storage speed precludes attributing the slowdown to a single cause. Task counters do not measure battery drain.

Two earlier trials started fair and ended serious. Disabling both draft confidence thresholds raised proposals from 38 to 46 with the same 37 acceptances and 28.03 tok/s versus 28.63. Separately, warming 56 slots per layer touched 2,102.6 MiB in 416.45 ms. Decode decompressions fell from 211,138 to 112,817 but decode reached only 28.74 tok/s and the combined task counter rose 3.8%. Neither change is enabled by default.

## Prompt-ranked draft experts

This trial changes the single Q4_K draft layer. The verification trunk retains the [four-slot ranking and matched passage](#router-measurements-on-duo). All launches used the compact draft vocabulary, 4,160 MiB cache, 32K context, six ANE GDN layers, ANE shared experts, NAX and the 55-row Accelerate K/V tail. All returned `32d08002dd963729` and passed retrieval after 17,847 prompt tokens, ten verification cycles, 37 of 38 proposals accepted and 47 timed decode tokens.

At the end of draft K/V catch-up, the last 55 prompt rows still have their pre-attention input and residual in scratch. The optional path projects queries against the populated causal K/V and stops at the draft router. It ranks the experts by frequency and loads the three projections of each selected expert into the ordinary empty cache. It reads no generated tokens, advances no positions and keeps the original draft and verification algorithms. Prefill time includes all extra computation and reads. The loader budgets the eventual full draft and trunk caches. A short read publishes no slots and still counts the bytes read.

To reproduce, set `Q4H_MTP_SEED=48` or `16` and add `--mtp-seed 48` or `16` to the cached draft checks. Omit the setting and flag for the control. A usage count credits each preloaded expert at most once, on its first access if still cached. A lower decode miss count alone can hide extra prefill reads.

| Trial | Prefill tok/s | Cold decode tok/s | Used / loaded | Draft misses | Draft reads incl. prefill MB | Draft time ms | Verification Metal wait ms | Combined task counter × 10⁻⁹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier control | 727.60 | 33.43 | — | 126 | 222.95 | 162.83 | 493.76 | 10.780 |
| All resident | 645.71 | 11.94 | — / 256 | 0 | 452.98 | 123.30 | 2,766.21 | 11.972 |
| 48 ranked | 654.03 | 16.73 | 33 / 48 | 93 | 249.50 | 147.25 | 1,722.51 | 11.143 |
| 48 control | 723.07 | 22.81 | — | 126 | 222.95 | 167.47 | 997.88 | 11.054 |
| 16 ranked | 696.00 | 20.18 | 10 / 16 | 116 | 233.57 | 163.16 | 1,255.30 | 11.217 |
| 16 control | 708.91 | 28.72 | — | 125 | 221.18 | 184.78 | 670.97 | 10.481 |

Each pair used one signed Release build. The 48 and 16 trials each ran first after installation. The resident trial started nominal and ended fair. All others stayed fair. The 48-slot selection used 8.182 ms for routing and 25.677 ms for loading. The 16-slot selection used 10.137 and 8.838 ms. Draft time excludes those prefill costs. Draft reads count all explicit draft expert reads, including resident setup. The raw task counter combines prefill and decode and has no battery calibration. All three preload trials increased total draft bytes. Neither ranked setting established a speed or energy benefit and both stay disabled by default.

### Timing a blocked Metal wait

`Q4H_PROFILE_CYCLES=1` now logs where each blocking wait falls relative to the same command buffer's GPU timestamps. The three values partition only the call to `waitUntilCompleted`, excluding the earlier shared-event wait. Use `--require-wait-split` to require valid timestamps and check every cycle against the total blocking time. Time before execution can include queued work, resource preparation and GPU scheduling. Time after execution includes notification and resuming the waiting thread. The intervals alone cannot identify a page fault or prove a hardware bottleneck.

| Launch | Before GPU ms | During GPU ms | After GPU ms |
| --- | ---: | ---: | ---: |
| 16 ranked | 595.47 | 157.67 | 16.25 |
| 16 control | 26.37 | 134.34 | 15.23 |

Cycles three and four accounted for 382.39 ms before GPU start in the ranked launch. The 569.10 ms difference between the two before-start totals accounted for most of the change in verification wait time. These two launches also differed in expert read speed and initial state. A causal attribution to draft preloading would require more trials.

### Metal residency for ranked expert slots

In a retrospective check of 19 long-prompt runs, the nine with at least 900 ms of verification waits all recorded their longest wait in cycle seven at layer 7. The remaining ten recorded it at layer 40, the output head. Selection required the same prompt and answer, 4,160 MiB cache, six recurrent ANE layers, 400 shared calls, 38 draft proposals, 37 accepted drafts, compact vocabulary, p3072 prefill, NAX, Accelerate tail and complete timeout GPU timestamps. The runs included different experiments. The cutoff and cycle were chosen after inspecting the results. Layer labels identify where the host waited. Pending expert work from the preceding layer can delay the current layer.

The next trials asked Metal to keep specific single-slot buffers resident. They used the same 1,536 MiB setup reserve and 768 MiB release threshold as the dense residency experiment. The engine keeps the original single-slot bindings, tracks references to the requested windows and releases the set at the end of generation. A request and a reference count cannot establish how many pages remained resident.

Use the four-slot router and passage configuration with the ordinary draft cache. Add `--require-wait-split` to the verifier. For a broad request set `Q4H_HOT_EXPERT_SLOTS=12` and check `--hot-expert-slots 12`. For an early-layer request set `Q4H_HOT_EXPERT_SLOTS=40` and `Q4H_HOT_EXPERT_LAYERS=12` and check `--hot-expert-slots 40 --hot-expert-layers 12`. Leave both variables and their verification flags unset for controls. The two profiles request 480 physical slot views each. Changes in the expert assigned to a slot preserve the same window.

For the residency trials, each launch followed a fresh install of the same signed app within its group, a 90-second cooldown and a thermal probe. All ended at fair thermal pressure with Low Power Mode off. The repeat control in group E started nominal. All others started fair. All passed retrieval and the full token hash with 4,500 prefill and 460 decode ANE calls. The [CSV](DUO_DRAFT_AND_WAITS.csv) lists launches in order. Groups A through C correspond to the three draft pairs above. Each letter identifies one build. Blank wait intervals predate the timing split.

| Trial in order | Prefill tok/s | Cold decode tok/s | Before GPU ms | Decode decompressions | Read rate GB/s | Raw decode × 10⁻⁹ | Raw total × 10⁻⁹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D, 40 layers × 12 slots | 718.28 | 22.45 | 450.99 | 190,418 | 2.26 | 2.308 | 11.120 |
| D, control | 729.77 | 24.79 | 292.62 | 214,822 | 2.26 | 2.482 | 10.888 |
| E, 12 layers × 40 slots | 728.69 | 29.99 | 77.07 | 187,978 | 2.46 | 2.356 | 10.928 |
| E, control | 730.46 | 25.06 | 275.75 | 212,904 | 2.23 | 2.520 | 11.153 |
| E, control repeat | 666.90 | 15.49 | 923.08 | 212,002 | 1.73 | 2.691 | 11.069 |
| E, 12 layers × 40 slots repeat | 720.23 | 22.53 | 381.84 | 195,178 | 2.07 | 2.473 | 11.861 |

Group D requested 454.3 MiB in 56.77 ms. The requested windows accounted for 2,061 of 9,515 slot references. Despite fewer decompressions, the single launch decoded 9.4% slower than its control. Group E requested 388.1 MiB in 45.84 and 56.64 ms. The selected windows accounted for 1,569 of 10,005 and 1,571 of 10,004 references. Both trials accepted 37 of 41 drafts. The two controls accepted 37 of 38. All four committed 47 tokens in ten cycles after prefill.

For group E, dividing total tokens by total time gives **724.44 prefill and 25.73 cold decode tok/s** with the request, compared with **697.23 and 19.15** for the controls. Mean combined elapsed time fell from 28.052 to 26.463 s. Mean wait before execution of the timed-out buffers fell from 599.42 to 229.45 ms. Expert read rates differed in both pairs, and the unusually slow repeat control accounts for most of the overall time difference. This small sample cannot isolate the effect of requesting residency.

The mean raw decode task counter fell 7.3%. The combined counter fell 2.0% in the first pair and rose 7.2% in the reverse pair, averaging **2.5% higher** with the request. These measurements support keeping the experiment opt-in. No launch reached 80 tok/s cold decode. The faster group E launch took 1,567.0 ms for 47 tokens against a budget of 587.5 ms. Its 77.07 ms of blocking time before GPU execution explains only a small part of that remaining gap.

## Recent prompt terms and consensus lookup

The 17,847-token retrieval prompt exposed two different kinds of draft errors. In one case, the draft model proposed a generic word instead of the name used in the question. After fixing that proposal, the next batch sometimes missed a formatting marker. This prompt informed both changes, so independent prompts are needed before enabling them by default. Neither experiment changes the target logits. The full verifier still checks every proposal and commits only the matching prefix plus its own prediction.

* `Q4H_DRAFT_RECENT=1` adds a hint to the compact draft vocabulary. It collects distinct word pieces from the final 64 prompt tokens and short punctuation pieces that occurred twice in the last 64 committed response tokens. The punctuation set is rebuilt at each batch to exclude rejected tokens. When the draft winner is a word outside the set, candidates in the set receive a three-logit bonus. A replacement uses its adjusted lead over the strongest alternative for the confidence check. The original confidence is retained when the choice is unchanged.
* `Q4H_LOOKUP_MIN=3` with `Q4H_LOOKUP_CONSENSUS=1` tries to fill the remaining draft positions from history. If several equally long matches have different continuations, the engine keeps drafting with MTP. It also declines to copy a tail containing a special token, standalone whitespace or ASCII punctuation other than hyphens, underscores and slashes. Non-ASCII bytes pass this filter. Without consensus, the [original lookup](#history-assisted-drafts) favors the most recent tie.
* The benchmark logs counts only. The history count and neural count must add up to the total drafts. Recent replacements are a subset of the neural count. Checks for the draft index, extra vocabulary rows and expert reads use only neural calls. The verifier's row count includes both sources.

Use the [router and passage ranking configuration](#router-measurements-on-duo) with `-long_prefill duoCompact -max_ctx 32768 -moe_cache_mib 4160 -ane_shexp 1 -prompt prefill18k -n_gen 48 -runs 1`. The control uses the same model assets, cold seed limit of 96, four extra router slots, passage reranking, six resident ANE GDN layers and ANE shared experts. Keep bonded mode 2 at build and launch. For the combined run, add the three environment settings above. Add `--require-recent-draft --consensus-min 3` to the control checks with `--draft-prefix 32768 --router-seed 4 --passage-seed rerank --require-wait-split`. Use `--require-target` to apply both throughput thresholds to a single run.

A development trial using only prompt words changed one proposal. The verifier accepted it, then rejected a later proposal. Total verification stayed at ten cycles. The control and this intermediate version ran at 22.17 and 29.27 decode tok/s respectively. Blocking time before GPU execution fell from 455.74 to 19.41 ms and expert read throughput rose from 2.29 to 2.63 GB/s. These differences prevent attributing the speedup to the prompt hint.

### Cold runs with the combined draft settings

The [five launches](DUO_RECENT_DRAFTS.csv) used one signed Release build and the same 17,847-token prompt. The first launch after installation reached serious thermal pressure. The next four launches used a 109-second cooldown before the thermal probe and ran in control, combined, combined, control order. The table reports the raw process task counter divided by one billion. It does not measure battery drain or joules.

| Launch | End thermal | Prefill tok/s | Decode tok/s | Cycles | Neural calls | Draft ms | Metal wait ms | Decode counter | Total counter |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1, combined | serious | 645.78 | 23.21 | 9 | 29 | 145.94 | 1065.64 | 2.247 | 11.214 |
| 2, control | fair | 729.18 | 31.30 | 10 | 38 | 169.68 | 564.33 | 2.206 | 10.788 |
| 3, combined | fair | 733.58 | 35.39 | 9 | 29 | 133.46 | 467.22 | 2.339 | 10.744 |
| 4, combined | fair | 665.59 | 18.79 | 9 | 29 | 137.16 | 1393.35 | 2.578 | 11.779 |
| 5, control | fair | 692.78 | 15.50 | 10 | 38 | 184.48 | 1716.14 | 2.463 | 10.920 |

All five launches passed retrieval and the full 48-token hash `32d08002dd963729`. Prefill used 4,500 ANE calls, NAX and 20 Accelerate K/V projections on the 55-row tail. The combined trials each accepted all 29 neural drafts, including two replacements, plus nine of nine history proposals. They committed 47 tokens in nine cycles with 414 decode ANE calls. Both controls accepted 37 of 38 neural drafts in ten cycles with 460 ANE calls.

Using launches 2–5 and dividing the total decoded tokens by total decode time for each setting gives **24.55 tok/s combined versus 20.73 control**, up 18.4%. Mean drafting time fell from 177.08 to 135.31 ms, draft misses fell from 125.5 to 108 and CPU time per token fell 8.8%. Logical reads per decoded token fell only 1.9%. Trunk misses still ranged from 1,274 to 1,288. The two pairs averaged 27.486 s combined versus 27.386 s control from the start of prefill through decode. Mean raw task counters rose 5.3% in decode and 3.8% across both stages. Neither experiment is enabled by default.

The faster pair had similar expert throughput at 2.68 and 2.70 GB/s. Blocking time before GPU execution was 17.34 and 19.61 ms. The reverse pair saw 1.88 and 1.66 GB/s with 709.92 and 922.36 ms of blocking time before GPU execution. Launch 4 also began with 105,609 page-ins already recorded. These changes in system conditions limit how much of the wall-time difference can be attributed to the draft strategy. A consistent reduction in proposal work did not guarantee a particular speed or energy saving.

The fastest launch took 1,328.1 ms to decode 47 tokens. Reaching 80 tok/s requires 587.5 ms, a further 740.6 ms reduction. Even removing all 133.46 ms of measured draft time would leave 1,194.64 ms. The 700 tok/s prefill check passed in launches 2 and 3. No launch passed the combined threshold.

## Earlier expert reads and Metal I/O

The [three cold launches](DUO_EARLY_READS.csv) used one signed 0.1.3 Release binary on Duo. All three passed retrieval and the full output hash, verified the 17,847-token hybrid prefill, accepted 38 of 38 drafts in nine cycles and used 4,500 prefill plus 414 decode ANE calls. Thermal pressure stayed fair. The first launch followed installation and had 105,693 page-ins recorded at prefill entry. Later launches had 7,439 and 1,220.

| Launch and trunk reader | Prefill tok/s | Decode tok/s | Read join ms | Blocking before GPU ms | CPU ms/token | Raw decode counter × 10⁻⁹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Metal I/O | 718.73 | 19.21 | 713.91 | 643.51 | 20.55 | 2.638 |
| 2. pread | 727.58 | 34.71 | 412.77 | 21.22 | 16.43 | 2.430 |
| 3. Metal I/O | 733.50 | 31.75 | 530.82 | 17.55 | 17.50 | 2.292 |

Launches 2 and 3 each read 1,276 missing trunk experts in 304 batches. The last two verification batches had different lengths. Metal I/O used 118 ms more join time and took 126 ms longer to decode. Its raw decode task counter was 5.7% lower and its interrupt wakeups rose from 49,745 to 53,196. The initial launch's much higher blocking time limits comparisons. This sample does not establish a repeatable energy saving.

To reproduce, use the [combined draft settings](#recent-prompt-terms-and-consensus-lookup) and add `Q4H_OVERLAP_DECODE_READS=1` to start trunk reads once the layer has pinned all hits. The control uses `pread`. Set `Q4H_METAL_IO=1` for one concurrent Metal I/O command buffer per layer with misses. It reads each projection directly to the assigned cache slot. The GPU can consume hits while reads are outstanding. Misses wait until the writer completes, with a retry via the ordinary reader on failure. This experiment requires the cold two-pass profile with single-slot windows and cannot combine with staging or victim discard. Draft reads are unchanged.

Add `--early-reader pread` or `--early-reader metal` to the verification command. For Metal I/O the verifier requires all trunk misses, matching logical bytes and batches, and zero errors. The join timer measures how long the engine waits before submitting the miss slice. Metal read elapsed time includes overlap through observed completion, while the ordinary reader stops its timer on its worker. Compare join and total decode time across readers. Both switches are off by default.

### CPU page preparation

An earlier A/B used a separate signed binary with early reads. Four CPU workers touched interior pages of 1,711 first-use seeded slots while reads were outstanding. This took 807 ms across the run. Decode reached 16.92 tok/s with 40.24 CPU ms per token, versus 18.28 tok/s with 19.37 CPU ms per token without preparation. Blocking before the GPU fell from 887 to 400 ms, but the added work outweighed the change. Both answers matched. The CPU preparation code was removed. A launch that triggered a CoreAI rebuild was excluded. The checker now rejects this case.

## Confidence cutoffs at the end of a reply

A [warm Tetris comparison](DUO_TETRIS.md#measuring-the-coreai-call-on-duo) found that proposing one more token could avoid a final verification cycle. The long retrieval test gave a different result. On a signed Release build using recent prompt terms and consensus lookup, adding `-mtp_margin 0 -mtp_margin_hi 0` produced the correct passkey and token hash. Prefill reached 738.89 tok/s and cold decode reached 34.88 tok/s. The target accepted 29 of 33 neural drafts and all nine copied drafts. Cycle six still committed just two tokens. Total decode took 1,347.5 ms and read 31.688 MB per token in nine cycles. With ordinary margins the [fastest previous run](#cold-runs-with-the-combined-draft-settings) accepted all 29 neural drafts, read 30.287 MB per token and used the same nine cycles. These were different builds. Removing confidence gates throughout the reply added work without reducing the number of verification cycles.

The narrower `Q4H_MTP_FINISH=1` experiment can override one confidence stop when a final draft plus the target prediction would use exactly the remaining output budget. It requires at least ten previously verified draft tokens with no rejection. Neither reaching the context limit nor configuring fewer draft steps can trigger this on its own. End-of-generation handling and target verification stay in place. The option is off by default. The `MTP_FINISH` record reports each attempt and whether the target accepted that last proposal. Tests cover generation limits, context boundaries, MTP modes and rejection history.

```sh
xcrun swiftc -swift-version 6 -O AnemllForge/MTPDraftBudget.swift test_mtp_draft_budget.swift -o /tmp/test_mtp_budget
/tmp/test_mtp_budget
```

Two more cold launches used the signed 0.1.3 build with recent prompt terms, consensus lookup, ordinary margins and `Q4H_MTP_FINISH=1`. Both verified the output hash, passkey, 4,500 prefill and 414 decode ANE calls, 29 accepted neural drafts and nine accepted history proposals. Neither triggered the final proposal override (`tried=0`). Both missed the combined throughput target.

| Launch | Prefill tok/s | Decode tok/s | Cycle 7 ms | Slowest cycle ms | Total blocking before GPU ms | CoreAI wall / submitting CPU ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First | 627.59 | 14.13 | 1,073.51 | 1,073.51 | 1,284.59 | 322.74 / 95.91 |
| Repeat | 698.41 | 20.88 | 181.20 | 449.25 | 607.98 | 250.51 / 74.42 |

In the first launch, cycle seven spent 736.90 ms in blocking waits before the timed GPU buffers started. Those 39 buffers reported 73.35 ms of GPU time. The verification interval included 110 page-ins and 12,150 decompressions. Counters alone cannot assign the wait to a particular allocation. The repeat had its longest delay on cycle three. These runs show large variation without a change to the proposal policy or answer.

## Predicting the next layer's experts

[Replay the Duo trace](DUO_EXPERT_PREDICTION.html) to change the score cutoff or the maximum number of early reads. [Device measurements](DUO_NEXT_EXPERTS.csv) record end-to-end performance separately.

The app makes three separate decisions. Only the real router chooses which of the 256 routed experts contribute to a token.

| When | Decision | Effect on storage |
| --- | --- | --- |
| End of prefill | [Keep weights](#router-scores-for-the-cold-expert-cache) that the prompt suggests will be useful in the answer. | A later cache hit avoids a read. The optional [retrieval preset](#retrieval-drafts-in-the-app) also considers near misses and a related passage. |
| While the previous layer runs | Optionally [estimate the next layer's routes](#what-the-gpu-predicts). | A useful early read can hide some latency. A wrong guess costs extra traffic. Both next-layer experiments are off by default. |
| Once the next layer has its full input | Choose eight routed experts per token and combine them with the shared expert. | Reuse cached or correctly staged weights and read any that are still missing. Repeated requests in the same batch use one copy. |

In [the Metal engine](../m6_ane/q4_metal4_full.inc.mm), follow `m4_encode_next_route` for the estimate, `M4NextRoute::select` for filtering and `M4NextReads` for staging. Native tests exercise the [speculative reader](../m6_ane/test_moe_decode.mm) and the [independent prompt cache policy](../m6_ane/test_mtp_experts.mm).

### What the GPU predicts

Each token uses eight of 256 routed experts at each layer. The shared expert runs independently. During verification the GPU applies the next layer's normalization, hyper-connection mixing and router weights to the current post-attention state. The current experts and the next attention step will still change that state. Reusing the router gives an estimate without training another network.

For each token we subtract its eighth-highest score from each candidate's score. We keep the largest margin for each expert across the batch, skip cached experts and read up to three missing experts with a margin of at least 0.3125. This is a difference in raw router scores. It has no probability units.

After submitting the current expert work, the CPU schedules separate gate, up and down reads into up to 6 MiB of scratch space. The real router chooses all eight experts from its final input. The cache pins its hits and assigns slots for its actual misses. A complete match on layer and expert lets us copy the staged weights. A short read falls back to the ordinary reader. An unused prediction takes bandwidth but never claims a cache slot. This is separate from MTP, which predicts output tokens.

In the first six-token batch, layer 23 predicted experts 48 and 93 for layer 24. Their margins were 0.761 and 0.377. The actual missing experts were 13, 48, 99 and 157. An early read could serve 48. We would discard 93 and still fetch the other three.

### How much can prediction cover?

A separate instrumented run recorded the scores, cache contents and actual selections without issuing early reads. Across nine cycles there were 1,275 distinct misses counted per layer and batch. The first layer accounted for 71 and has no predecessor. Of 351 remaining layer batches, 298 had misses. The table replays that trace with a limit of three guesses per batch.

| Minimum margin | Useful / early reads | Precision | Share of all misses predicted | Unused reads | Batches with every miss predicted |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1250 | 341 / 495 | 68.9% | 26.7% | 154 | 16 / 298 |
| 0.2500 | 239 / 294 | 81.3% | 18.7% | 55 | 11 / 298 |
| 0.3125 | 195 / 222 | 87.8% | 15.3% | 27 | 9 / 298 |
| 0.5000 | 112 / 120 | 93.3% | 8.8% | 8 | 6 / 298 |

Even perfect prediction at the same limit could cover at most 735 of 1,275 misses. Counting at most three misses per eligible batch gives this bound. Only 156 of 298 batches needed three or fewer. Predicting an expert can hide part of its read time, but its bytes still have to come from storage.

### Running the experiments

Use the [combined draft settings](#recent-prompt-terms-and-consensus-lookup), single-slot decode windows, the two-pass long profile and bonded mode 2 throughout. The experiments are off by default. Test one at a time.

- Set `Q4H_NEXT_MISSES=3` to stage missing experts and add `--next-misses 3` to the verifier. Leave early demand reads, aligned staging and victim discard disabled. The logged join time covers waiting for speculative reads. Planning time excludes GPU execution. Logical read totals include unused predictions. Since some reads run in the background, dividing the byte count by foreground read time cannot measure physical storage bandwidth.
- Set `Q4H_NEXT_HITS=12` to declare up to twelve unused seeded slots to Metal one layer early, with margin 0.125. Verify with `--next-hits 12`. This does not fetch missing weights. The byte count measures declared buffer lengths.
- Unset both for control launches. All three modes use the same target routing and verification logic.

### Expert prediction on Duo

All seven signed 0.1.3 launches started and ended at fair thermal pressure. They verified the same passkey, full token hash `32d08002dd963729`, 38 accepted proposals out of 38, nine cycles, 4,500 prefill ANE calls and 414 decode ANE calls. Prefill also used NAX and 20 Accelerate projections over the final 55 rows. AMX utilization was unavailable. The first build supported advance Metal declarations. The second added speculative storage reads. Each build used the same executable for its own control and experimental runs.

| Trial and mode | Prefill tok/s | Cold decode tok/s | Used / predicted | Blocking before GPU ms | CPU ms/token | Logical MB/token | Raw decode counter × 10⁻⁹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. cached | 723.97 | 24.16 | 1131 / 1232 | 402.49 | 17.524 | 30.192 | 2.430 |
| 2. control | 735.96 | 35.51 | — | 17.75 | 15.098 | 30.215 | 2.311 |
| 3. prefetch | 720.28 | 26.08 | 195 / 222 | 304.44 | 17.954 | 31.097 | 2.477 |
| 4. control | 715.73 | 33.52 | — | 20.63 | 16.082 | 29.962 | 2.079 |
| 5. prefetch | 726.96 | 33.61 | 196 / 223 | 17.14 | 17.810 | 31.011 | 2.128 |
| 6. prefetch | 721.43 | 26.39 | 195 / 221 | 317.83 | 18.123 | 31.146 | 2.290 |
| 7. control | 722.86 | 32.81 | — | 21.36 | 16.291 | 30.171 | 2.069 |

Trials 1 and 2 tested advance declarations of cached weights. Despite 91.8% of those declarations predicting a real hit, the first trial was slower and had 385 ms more blocking before GPU execution. The control took 1,323.5 ms for 47 tokens, just 4.6 ms faster than the earlier 35.39 tok/s result. Reaching 80 tok/s requires 587.5 ms. That small difference between best runs is within observed variation.

Trial 3 was the first launch after installing the second binary. Across all three prefetch trials, the reader used 586 of 666 predictions (88.0%), covering 586 of 3,873 trunk misses (15.1%). Unused predictions added 24.7 MB per response on average. The CPU spent 6.8–7.5 ms planning and submitting speculative work per response. Waiting for those reads took 0.8–1.6 ms. Neither timer measures the extra GPU work, copies or storage contention.

Trials 4–7 form a control, prefetch, prefetch, control comparison. Pooled decode fell from **33.16 to 29.56 tok/s**. Mean CPU time per token rose 11.0% and logical bytes per token rose 3.4%. The raw decode task counter rose 6.5% and the combined prefill and decode counter rose 0.2%. These counters do not establish battery consumption.

Trial 6 spent 317.83 ms blocked before GPU execution. This variability limits attribution of the slowdown. In trials 4 and 5, with similar blocking, prefetch reduced foreground trunk read time by about 50 ms across nine cycles. End-to-end decode improved by only 3.6 ms. Both prediction paths remain disabled by default.

## Proportional initial expert cache

The [next-layer replay](#how-much-can-prediction-cover) showed limited scope for hiding individual reads. Of 1,275 trunk misses, 1,215 were the first demand for a distinct layer and expert that was absent from the initial fill. The remaining 60 arose after eviction, including eviction of weights that prefill had retained. Meanwhile, 947 initial slots held experts never selected in this answer. Predicting which weights to keep at the end of prefill can save the reads themselves.

In that trace, the 947 unused initial slots held 903.8 MiB. First requests for missing weights accounted for 1,172.5 MB of the 1,230.2 MB of trunk reads. Perfect eviction decisions with the same initial contents could save at most 57.7 MB. With the same number of initial slots per layer, a hypothetical planner that knew the future could leave only 379 missing experts and 350.9 MB of reads by retaining the earliest demanded experts first. This lower bound uses the actual answer for analysis only. The device tests never supply future routes to the engine.

### Policy and replay

The existing cache gives more slots to layers with diverse routing. The new option applies a common percentage to each layer's actual capacity when choosing the initial fill. For example, at 80% the 138-slot layer gets a ceiling of 110 and the 74-slot layer gets 59. The absolute limit, rank shortlist, independent arena boundary and memory reserve still apply. Unfilled slots stay available during decode.

The replay used the measured prompt routes, last 384 rows of router scores, the earlier matched passage, and actual requested experts from nine verification cycles. It reproduced the initial membership of every layer, 3,235.7 MiB copied and all 1,275 misses with the original settings. With a 128-slot ceiling, up to 16 extra ranked entries and an 80% fill, it predicted 3,286.6 MiB copied, 1,241 misses and 1,203.6 MB of trunk reads versus 1,230.2 MB. The cache planner saw only the prompt. The verification trace was used to evaluate the plan.

Seven other 48-token segments of the same prompt simulated six-token batches after each 40-token ranking window. Mean trunk reads fell from 1,375.7 to 1,336.0 MB. All seven segments improved, with initial occupancy up from 3,139.3 to 3,168.9 MiB on average. These segments share a source prompt and omit passage ranking. They provide a check on the direction of change within that prompt. They cannot predict storage timing, memory pressure or behavior on unrelated chat prompts.

Use the [recent draft and consensus controls](#recent-prompt-terms-and-consensus-lookup) and `Q4H_PREFILL_PASSAGE=2` with the following values. Keep bonded mode 2 at build and launch.

| Test | Q4H_PREFILL_SEED | Q4H_PREFILL_NEAR | Q4H_PREFILL_FILL_PCT | Additional verifier flags |
| --- | ---: | ---: | ---: | --- |
| Control | 96 | 4 | unset | `--router-seed 4` |
| Higher ceiling | 128 | 8 | unset | `--seed-limit 128 --router-seed 8` |
| Proportional | 128 | 16 | 80 | `--seed-limit 128 --router-seed 16 --seed-percent 80` |

The percentage applies only to the experimental router ranking path. It does not change which experts the model actually uses. This comparison tests the three settings together. It cannot isolate the percentage alone.

### Accounting for earlier Metal work

With `Q4H_PROFILE_CYCLES=1`, the engine splits each blocking wait around the GPU start and end times of the buffer the host waited for. The new `wait prefix` record further partitions the portion before that buffer's GPU start. It clips the two previous expert buffers' GPU intervals to this portion, takes their union, and measures its overlap with the awaited buffer's reported kernel interval. If the awaited buffer is itself a pending expert buffer, the code excludes it from prior work. It uses existing completion checks without adding another wait.

Use `--require-wait-prefix` to check each cycle. The sum of prior GPU time and kernel time, minus their overlap, plus the remaining time must equal the measured wait before GPU execution, within print precision. Missing timestamps leave the corresponding duration unclassified. These intervals do not measure the earlier polling time and do not identify the underlying cause of a delay.

### Proportional fill on Duo

[Seven signed launches](DUO_PROPORTIONAL_SEED.csv) used the same 17,847-token prompt at 32K capacity, a 4,160 MiB cache, six ANE GDN layers in decode, ANE shared experts and NAX attention. The Accelerate tail executed 20 projections on the last 55 rows. Its underlying AMX activity was unavailable. The cold decode timer includes all 47 tokens after the first. All runs used the recent draft and consensus options. Each pair used one binary. Trials 1–2 tested the higher ceiling, 3–4 tested the new allocation, and 5–7 added the wait timing breakdown. All seven passed retrieval, matched the complete answer hash `32d08002dd963729` and accepted all 38 proposals across nine verification cycles. Each used 4,500 prefill and 414 decode ANE calls. The last three columns distinguish total blocking before the GPU buffer begins, the portion still unclassified, and the raw decode task counter.

| Trial and policy | Prefill tok/s | Decode tok/s | Initial MiB | Trunk misses | MB/token | Before GPU ms | Unclassified ms | Decode counter × 10⁻⁹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. higher ceiling | 668.42 | 13.13 | 3394.4 | 1226 | 29.404 | 1680.23 | — | 2.740 |
| 2. control | 724.81 | 24.26 | 3235.7 | 1271 | 30.136 | 422.29 | — | 2.395 |
| 3. proportional | 717.19 | 21.75 | 3286.6 | 1248 | 29.799 | 466.87 | — | 2.389 |
| 4. control | 723.89 | 24.00 | 3235.7 | 1263 | 29.929 | 390.09 | — | 2.328 |
| 5. control | 667.95 | 20.51 | 3235.7 | 1270 | 30.079 | 683.09 | 611.19 | 2.438 |
| 6. proportional | 719.35 | 33.38 | 3286.6 | 1231 | 29.359 | 19.23 | 0.69 | 2.080 |
| 7. control | 732.23 | 35.57 | 3235.7 | 1261 | 29.878 | 17.28 | 0.70 | 2.339 |

In trials 3–6 the comparison order was proportional, control, control, proportional. Pooled decode rose from 22.12 to 26.33 tok/s. Mean trunk misses fell from 1,266.5 to 1,239.5 and logical reads fell 1.4%. The raw decode counter fell 6.2% and the combined counter fell 0.36%. Two pairs cannot establish battery savings. Trial 3 had 105,677 page-ins before prefill and trial 5 reached serious thermal pressure at the end. These differences limit how much of the speed change we can credit to cache allocation.

In trial 5, earlier GPU intervals covered 47.19 ms of the 683.09 ms blocked before the awaited buffers started. Their kernel intervals covered 26.54 ms, with 1.83 ms shared between measurements. The remaining 611.19 ms was unclassified. In trial 6 this remainder fell to 0.69 ms. The change in unclassified time is much larger than the potential benefit from the small decrease in bytes read.

Trial 6 used three tokens then six for its last two batches. Trial 5 used six then three. Replaying exactly the same expert IDs with those two batch orders projected savings of 26.4 and 26.6 MB respectively. Actual route selections and read counts can still vary across launches.

The most comparable pair was trials 6 and 7 on the same binary. Both followed an 86-second cooldown, stayed fair, used the same verification batch sizes and had under 1 ms of unclassified delay. Their effective expert read rates were 2.66 and 2.68 GB/s. Proportional filling read 1.7% fewer bytes per token and used 7.7% more CPU time per token. It decoded 6.1% slower and took 0.52 seconds longer across both phases. Its raw decode task counter fell 11.1%, with a 0.87% decrease across both phases. This is a single pair. The proportional option stays off by default.

Trial 7 reached 732.23 prefill and 35.57 cold decode tok/s. This control took 1,321.5 ms to decode 47 tokens, only 2 ms less than the previous best and 734 ms above the 587.5 ms target. The first cycle took 346.86 ms, with 114.45 ms spent reading weights. Across all cycles explicit expert reads took 523.3 ms. Subtracting even that entire interval from wall time would leave 798.2 ms if everything else stayed fixed. The reads already overlap other work, so this arithmetic overstates the savings from hiding reads alone. Meeting the target will also require reducing verification time.

## Shared experts during long verification

After the [proportional fill comparison](#proportional-fill-on-duo), even a fast run had 61.39 ms waiting for shared experts across 360 calls. These are separate from the eight routed experts per token. Each layer needs its shared output before it can combine the residual for the next layer.

The new opt-in schedule selects the shared backend after the normal cache lookup. Each distinct routed expert missing in a layer counts once across the entire verification batch. At or above the threshold, ANE can overlap the shared computation with the reads. Below it, Metal executes both the routed and shared computations. With no threshold the ANE backend still starts immediately before cache lookup. Prefill and draft computation use their existing paths. No branch drops an expert.

The two backends use different numerical implementations. With the switch on, allocation and cache state can therefore affect rounding, including for the same input. Matching token hashes on this prompt do not guarantee identical answers on other prompts. This is a benchmark option, disabled in ordinary chat.

Use the [combined draft settings](#recent-prompt-terms-and-consensus-lookup), a 32K context, 4,160 MiB cache, 96 initial slots at most, four extra router slots, passage reranking, single-slot windows and bonded mode 2. Enable cycle, memory and shared timing. In addition to the standard checks, pass `--require-wait-prefix` and `--decode-gdn-layers` with the actual resident layer count.

| Decode shared backend | Launch setting | Additional checks |
| --- | --- | --- |
| ANE | `-ane_shexp 1` | `--shared-worker 0` |
| GPU | `-ane_shexp 0` | `--gpu-shared` |
| Mixed | `-ane_shexp 1` with `Q4H_ANE_SHARED_MIN_MISSES=3` | `--shared-worker 0 --shared-min-misses 3` |

The mixed path requires the long two-pass profile and a loaded ANE shared expert. The verifier reconciles actual calls with 40 shared computations per cycle, resident GDN calls and the trunk miss count. The native surface test alternates the FP16 column-major and FP32 row-major outputs, checking residuals and untouched rows with different values on the two paths.

### Shared schedule results on Duo

[Individual measurements](DUO_SHARED_SCHEDULE.csv) include both phase durations, thermal states, VM counters and the complete output hash. All runs used a 17,847-token retrieval prompt and timed 47 decode tokens after the first prediction. Each ran 30 recurrent layers and the p3072 shared experts on ANE during prefill. NAX ran attention and Accelerate handled the 55-row K/V tail. The GDN count below applies only to decode.

| Trial and shared path | ANE GDN layers | Prefill tok/s | Cold decode tok/s | Shared ANE / GPU calls | ANE join ms | Blocking before GPU ms | CPU ms/token | Logical MB/token | Raw decode counter × 10⁻⁹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. ANE | 6 | 732.23 | 35.57 | 360 / 0 | 61.39 | 17.28 | 15.324 | 29.878 | 2.339 |
| 2. GPU | 6 | 729.74 | 37.28 | 0 / 360 | 0 | 18.51 | 12.813 | 30.219 | 2.005 |
| 3. MIX | 6 | 720.38 | 19.76 | 197 / 163 | 27.74 | 670.48 | 17.245 | 29.841 | 2.257 |
| 4. GPU | 6 | 729.73 | 37.58 | 0 / 360 | 0 | 16.74 | 12.685 | 30.421 | 2.023 |
| 5. MIX | 6 | 727.56 | 35.94 | 192 / 168 | 27.55 | 16.88 | 14.100 | 29.910 | 2.155 |
| 6. GPU | 1 | 725.95 | 39.81 | 0 / 360 | 0 | 22.06 | 12.466 | 30.126 | 1.944 |
| 7. GPU | 1 | 726.88 | 39.64 | 0 / 360 | 0 | 23.08 | 12.500 | 30.003 | 1.936 |
| 8. GPU | 6 | 723.72 | 27.44 | 0 / 360 | 0 | 309.01 | 14.727 | 29.967 | 2.057 |
| 9. GPU | 6 | 730.09 | 28.09 | 0 / 360 | 0 | 263.27 | 13.937 | 30.062 | 2.060 |
| 10. GPU | 1 | 702.55 | 33.76 | 0 / 360 | 0 | 21.30 | 14.966 | 30.109 | 1.870 |

Trials 1 and 2 used one signed binary. Switching shared experts to GPU raised decode throughput by 4.8%, lowered CPU time per token by 16.4% and lowered the raw decode counter by 14.3%. The combined counter fell 2.6% and the full run took 22 ms longer. Both runs stayed at fair thermal pressure.

Trials 3–7 used the next binary with the mixed schedule available. Trial 3 was the first model launch after installation and had 670 ms of blocking before GPU execution. Trials 4 and 5 each had about 17 ms of blocking. GPU shared experts gave 4.6% more decode throughput with 10.0% less CPU time per token than the mixed schedule in that pair. The mixed schedule stays off.

Trials 6 and 7 used `-ane_mask 0x1` for the first recurrent layer, leaving prefill intact. With GPU shared experts, pooled decode rose from 37.43 tok/s in trials 2 and 4 to 39.73 in trials 6 and 7. CPU time per token fell 2.1% and the raw decode counter fell 3.7%. Average total time rose from 25.71 to 25.75 seconds. The combined counter changed by less than 0.1%. One of the two six-layer controls used the preceding build. These trials do not establish a battery benefit.

In trial 4, recurrent ANE work and its pre/post steps took 29.5 ms per cycle. In trial 6 the same counters summed to 9.0 ms. GPU layer time increased from 86.3 to 99.1 ms. Expert reads stayed close to 58 ms per cycle. One layer remains a benchmark setting because changing the ANE split changes the numerical path. The app normally keeps six layers.

### Retrieval drafts in the app

**Engine Settings → Long-context inference → Accelerate tail + retrieval drafts** is an opt-in profile above 16K on supported A20 devices. It leaves **Decode shared experts** and the RAM budget under separate control. It does not change saved preferences for existing users.

On an eligible cold two-pass prefill, the engine uses the compact profile plus these settings.

- For each of the last 40 prompt tokens, the eight selected experts get five votes each and the next eight get one each. The engine can retain up to four extra weights per layer within the usual 96-slot and memory limits. A matching 48-token passage also influences the first 12 layers at half the recent weight. This chooses which weights to keep while they are already in memory. It never changes the router's actual selection.
- When the compact draft head is ready, the draft model can favor recent terms. A match of at least three tokens can supply a continuation when equally long matches agree and the [history checks](#recent-prompt-terms-and-consensus-lookup) pass. Every draft is verified by the full model. The history option resets at each prefill and stays off on short prompts and when the compact head is unavailable.
- Next-layer expert prediction remains off. The [interactive replay](DUO_EXPERT_PREDICTION.html) shows what that separate experiment would read from storage.
- The profile works per session. Explicit environment overrides for the same options still take precedence for diagnostics.

Use `-long_prefill duoRetrieval -max_ctx 32768 -moe_cache_mib 4160 -ane_shexp 0 -prompt prefill18k -n_gen 48 -runs 1` to test the same session settings. Trials 8 and 9 used this option with only cycle, memory and shared timing diagnostics plus bonded mode 2. They ran through the app benchmark entry point. No tuning environment variables or layer overrides were supplied.

Both runs matched the retrieval key and token hash. They found 11 query terms, reranked the first 12 layers and used 120 extra cache slots across all 40 layers. Ranking took 4.57 and 4.80 ms. All nine proposals from history and all 29 neural proposals passed verification, including the two replacements from the recent-term hint.

The first launch after installation took 1,713.1 ms to decode 47 tokens. The repeat took 1,673.1 ms. Their prefill-entry page-in counts were 105,701 and 719. Both spent more than 260 ms blocked before GPU work started, versus under 19 ms in trials 2 and 4. The new preset reproduced the intended expert and draft decisions. The timings do not establish a speedup over those manual settings.

A separate 62-token code prompt used the retrieval preset with 32K context, 4,160 MiB cache and ANE shared experts. One cold and two warm runs each generated 24 tokens, matching the earlier short control hash `56835c4fde12e3c3`. The compact draft vocabulary, passage ranking, extra router slots and history lookup all stayed inactive.

Trial 10 used the same retrieval preset with the benchmark-only override `-ane_mask 0x1`. It reached 702.55 prefill and 33.76 cold decode tok/s. Relative to trial 9 the raw decode counter fell 9.3% and the combined counter fell 0.7%. Total time increased by 0.68 s. Blocking before GPU execution fell from 263 to 21 ms, so the 20% gain in decode speed cannot be assigned to the layer count alone.

All ten runs stayed at fair thermal pressure, passed retrieval and returned the same output hash `32d08002dd963729`. They accepted 38 of 38 proposals across nine verification cycles. All exceeded 700 prefill tok/s. The fastest took 1,180.6 ms to decode 47 tokens. Even subtracting all 522 ms spent in explicit expert reads would leave about 659 ms, above the 587.5 ms budget for 80 tok/s. End-to-end improvements also require a faster verification path. Read and compute intervals may overlap.

## Combining expert and trunk work on Metal

The [one-layer tests](#shared-schedule-results-on-duo) left more than 650 ms even after subtracting the full expert read interval. The CPU normally submits the final routed expert work for one layer, encodes the next layer's projections and attention in another buffer, then waits for that layer's router.

The opt-in scheduler keeps the early shared-expert and cached-expert submission on layers with missing weights. It ends the final expert encoder, opens the next GPU layer's encoder on that same command buffer and submits them together. Each GPU range ends with a separate submission. The last layer, ANE transitions and output head still have their original ordering. The cache lookup, router waits and the weights read from storage remain unchanged. Command-buffer timing now assigns the combined interval to the trunk. The trunk and expert GPU counters cannot be compared separately across these paths.

Use the [retrieval draft settings](#retrieval-drafts-in-the-app) with `-ane_mask 0x1` and GPU shared experts. Set `Q4H_CHAIN_GPU_TRUNK=1` for the combined path and `0` for the control. This option needs a long two-pass prefill and single-slot windows. ANE shared experts, speculative next-layer access and ordinary short prompts keep separate submissions. Add `--require-gpu-chain` to the verifier with `--gpu-shared --decode-gdn-layers 1 --require-wait-prefix` and the usual retrieval checks.

With one recurrent layer on ANE there is a single 39-layer GPU run. The verifier requires exactly 38 combinations and 42 waits per cycle. It reconciles submissions with 40 router buffers, 40 expert tails, one ANE input, one output head and one extra early submission per layer with missing weights. The native Metal test reads the expert output through a second encoder on the same buffer and compares it byte for byte with separate submissions on cold, mixed and hot routes.

[Individual launches](DUO_GPU_CHAIN.csv) include memory, task counters, GPU timings and output hashes.

| Trial and path | Prefill tok/s | Cold decode tok/s | Submits | Combined | Metal wait ms | Before GPU ms | Expert read ms | CPU ms/token | Raw decode counter × 10⁻⁹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. combined | 686.18 | 18.37 | 701 | 342 | 1518.13 | 768.86 | 828.61 | 18.158 | 2.115 |
| 2. separate | 717.87 | 39.92 | 1043 | 0 | 505.03 | 17.09 | 512.18 | 12.768 | 1.954 |
| 3. combined | 730.02 | 39.48 | 706 | 342 | 519.30 | 26.56 | 512.37 | 12.677 | 1.954 |

All three runs used the same signed 0.1.3 (1) binary, GPU shared experts, 30 prefill GDN layers on ANE, NAX and the 55-row Accelerate K/V tail. They passed the retrieval and token hash checks. Each accepted 38 of 38 drafts over nine cycles and made 378 verification waits.

Trial 1 was the first launch after installation. It spent 769 ms blocked before the GPU began executing the timed-out buffers. In trials 2 and 3 this fell to 17 and 27 ms. The control reached **717.87 prefill and 39.92 cold decode tok/s**. Its 1,177.4 ms for 47 tokens is still 589.9 ms over budget. The combined repeat took 1,190.6 ms, 13.2 ms longer. It submitted 337 fewer buffers than the control because it combined 342 and had five extra layers with missing weights. The raw decode counters were within 0.01% of one another. The combined path remains opt-in.

[Learning to predict missing experts](../expert_prefetch/README.md) uses a separate diagnostic build. Capturing hidden states and writing them to disk changes runtime. Its offline results measure routing predictions only.

## Seven drafts with the six-row ANE model

The Metal trunk supports verification batches of up to eight rows. The resident ANE GDN function accepts six. The experimental `-mtp 7` mode verifies a pending token and up to seven drafts. `-mtp 6` allows one fewer. The existing `-mtp 5` path remains the default. For a batch of seven or eight rows, the app runs the ANE layer over the first six rows, carries the state to the remaining one or two, then runs the remaining Metal layers on the whole batch. This preserves causal order and keeps one set of router and head submissions per batch. Accelerate handles the decode PLE matrix multiplication. These calls do not by themselves prove which Apple CPU matrix units executed.

The [Swift session](AnemllForge/HybridEngine.swift) keeps the input state and rollback buffers for the first block while the second one runs. It rotates buffer references to avoid copying the recurrent state. If the verifier accepts a prefix ending inside the first block, the app restores the first inputs and replays only that prefix. A prefix of exactly six takes the already computed first output. A prefix ending inside the tail replays from that first output. A complete batch uses the final output. All rows still pass through full target verification and ordinary cache pinning.

The path requires one ANE GDN layer at index zero, GPU shared experts during decode, NAX and enough slots to pin every routed expert for the chosen batch size. The learned read predictor can also score eight rows. Its training traces had at most six, so the larger batches test generalization of the same frozen parameters. The diagnostic activation collector still uses its original six-row schema.

### Validation

A temporary diagnostic build forced one bad draft per batch during the first seven batches of the fixed 17,847-token test. All seven batches had eight rows. They committed 1, 2, 3, 4, 5, 6 and 7 tokens in order. This exercises first-block replay, the exact block boundary and tail replay. The final 48-token hash was `32d08002dd963729` with correct retrieval. The diagnostic run took 11 cycles, accepted 36 of 70 drafts and made 21 decode ANE calls. It is excluded from timing comparisons. Neither diagnostic logging nor rejection injection is in the Release build.

The verifier checks the MTP mode, committed and verified row counts, extra ANE calls, both extra acceptance counts, the 47-token total and the full output hash. The native tests cover the per-layer capacity check, lookup bounds and both six- and eight-row grouped kernel and slot binding tests. In the I/O test, restore the route permutation between formats because the cold-cache case rewrites part of the synthetic route array.

### Cold device measurements

[All launches](DUO_SPLIT_VERIFY.csv) use the 32K retrieval profile, cache 4,160 MiB, 30 prefill GDN layers plus p3072 shared experts on ANE, NAX attention, Accelerate K/V tail and one ANE GDN layer during decode. The thermal probe allowed a nominal or fair start. Each trial is a distinct app launch and includes the first decode cycle. Trial letters identify two signed 0.1.3 (1) builds. B adds an optional English verb hint. The first trial on each build immediately followed installation. Wait before GPU is restricted to timed-out command buffers. The raw iOS task energy counter has no joule calibration.

| Trial | Draft cap | Early reads | Prefill tok/s | Cold decode tok/s | Passes | Accepted | Decode ANE calls | Draft ms | Read ms | Metal waits ms | Before GPU ms | CPU ms/token | Raw decode counter × 10⁻⁹ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1A | 7 | none | 677.49 | 16.72 | 7 | 40/41 | 13 | 163.34 | 812.23 | 1778.03 | 1174.93 | 18.982 | 2.087 |
| 2A | 7 | wide | 729.00 | 44.72 | 7 | 40/41 | 13 | 143.43 | 408.83 | 450.93 | 23.52 | 14.931 | 2.054 |
| 3A | 5 | wide | 708.63 | 15.00 | 9 | 38/38 | 9 | 135.33 | 508.99 | 2414.53 | 1659.42 | 21.256 | 2.578 |
| 4B | 7 + verb | wide | 681.58 | 22.33 | 6 | 41/41 | 12 | 145.78 | 551.51 | 1351.31 | 832.08 | 17.450 | 2.096 |
| 5B | 5 | wide | 720.11 | 23.45 | 9 | 38/38 | 9 | 137.17 | 519.08 | 1293.94 | 651.87 | 17.549 | 2.252 |
| 6B | 7 + verb | wide | 728.77 | 47.44 | 6 | 41/41 | 12 | 138.37 | 396.56 | 410.35 | 23.34 | 14.251 | 1.973 |
| 7B | 7 | wide | 729.64 | 44.46 | 7 | 40/41 | 13 | 140.92 | 405.84 | 461.23 | 34.93 | 14.695 | 2.044 |
| 8B | 5 | wide | 731.75 | 40.82 | 9 | 38/38 | 9 | 131.99 | 406.29 | 553.24 | 20.44 | 16.125 | 2.154 |
| 9B | 7 | none | 727.90 | 31.00 | 7 | 40/41 | 13 | 143.38 | 554.5 | 782.92 | 333.39 | 13.089 | 1.930 |
| 10B | 7 | none | 736.08 | 31.40 | 7 | 40/41 | 13 | 145.3 | 548.68 | 770.21 | 332.46 | 13.070 | 1.931 |
| 11B | 7 | wide | 653.94 | 15.36 | 7 | 40/41 | 13 | 167.75 | 717.06 | 2099.77 | 1398.73 | 21.592 | 2.165 |

### What changed

The five-draft controls accepted all 38 proposals in nine passes. Seven drafts without a hint accepted 40 of 41 in seven passes, with one token left for the last pass. Trial 2A made 818 Metal submissions and 294 waits, compared with 1,047 submissions and 378 waits for trial 5B. The larger batches also increased ANE calls from 9 to 13. The wide read policy found 343 useful experts in 404 early reads in 2A, covering 26.9% of the 1,276 trunk misses. An accurate guess can still arrive too late to hide the I/O.

**Same build, five versus seven drafts.** Trials 7B and 8B used the same wide policy, fair thermal states, and no verb hint. Increasing the cap from five to seven raised throughput **8.9%**, from 40.82 to 44.46 tok/s. The raw task counter fell 5.09% for decode and 1.08% for prefill plus decode. Measured CPU time per token fell 8.87%. This is one pair with relatively short GPU delays. The other five-draft trial on the same build was much slower.

| Measurement | Five drafts, 8B | Seven drafts, 7B |
| --- | ---: | ---: |
| Total decode ms | 1,151.5 | 1,057.1 |
| Metal submissions / waits | 1,044 / 378 | 819 / 294 |
| Metal waits ms | 553.24 | 461.23 |
| Expert read ms | 406.29 | 405.84 |
| Draft ms | 131.99 | 140.92 |
| Useful early reads / attempted | 401 / 505 | 344 / 402 |
| Trunk misses covered | 31.4% | 27.1% |
| Unused early reads MB | 102.43 | 58.29 |
| Decode interrupt wakeups | 53,738 | 44,179 |

A wider batch exposes more experts at once, but there are fewer prediction opportunities and the same three-read limit per layer. Trunk miss coverage fell even as precision rose from 79.4% to 85.6%. Recorded read time differed by less than half a millisecond. Metal waits fell by 92.01 ms, close to the 94.4 ms reduction in decode time. These intervals can overlap. This comparison changes batch size with prediction enabled in both trials.

**Experimental tense hint.** In a diagnostic run, the fifth pass proposed “appears” over “appeared” by about 0.11 logits. This observation inspired a narrow tie breaker. If a question at the end of the prompt uses “did” or “does” with a regular verb, the draft model can prefer the corresponding tense when the top two forms are less than 0.5 logits apart. It checks the last question mark in the final 64 prompt tokens and allows up to four words between the auxiliary and the verb. It leaves an existing recent-word substitution alone. Only the proposal changes. The full verifier still decides which tokens to keep.

The hint changed one proposal and cut verification to six passes of 8, 8, 8, 8, 7 and 8 rows. All 41 proposals passed. Six is the fewest possible passes at eight tokens per pass for 47 tokens. This rule was developed on this question and is specific to English. Treat it as a way to measure the cost of a last partial pass. It is off by default and has no established benefit on other tasks.

**Trial 6B** finished 47 tokens in 990.8 ms. It made 720 Metal submissions and 252 waits. The first pass spent 298.71 ms to produce eight tokens and requested 426.03 MB of expert weights. The full run requested 31.22 MB per decoded token. The learned policy correctly anticipated 337 of 1,251 trunk misses, using 332.03 MB of the 395.33 MB staged. Planning and observing cost 16.14 ms. The 5.14 ms spent joining speculative reads measures only the time to finish those reads after demand.

**Distance to 80 tok/s.** There is a 403.3 ms gap between trial 6B and the 587.5 ms budget. The trunk recorded 331.53 ms of read time and the draft model recorded 65.03 ms. Even subtracting 396.56 ms from the wall time would leave 594.24 ms. Real I/O overlaps other work. This arithmetic illustrates the need to reduce both storage waits and compute or synchronization costs. It does not set a hardware limit.

**Same build, with and without the hint.** Trials 6B and 7B were consecutive launches with fair thermal readings throughout. The final single-token pass of 7B took 51.28 ms. Trial 6B finished 66.3 ms sooner, including 11.59 ms less waiting before GPU execution. These intervals can overlap. The raw decode counter was 3.47% lower with the hint. The combined prefill and decode counter was only 0.19% lower. In contrast, trials 4B and 6B used identical settings and differed by 1,114.1 ms, including an 808.74 ms difference in measured waits before GPU execution. The data support a reduction in pass count. They cannot establish a sustained speedup or a battery saving.

**Why individual launches mislead.** Trials 5B and 6B both stayed at fair, with similar dense warmup times (159.6 and 152.3 ms) and decode decompression counts (210,535 and 211,338). Their recorded waits before GPU execution were 651.87 and 23.34 ms. The third pass of 5B alone spent 302.84 ms waiting for execution to start. A change in the number of decompressions alone cannot explain the speed difference between these runs. The counters do not identify which memory regions caused the waits.

**Prediction versus no prediction at seven drafts.** Trial 7B issued wide reads. Trials 9B and 10B used no read-ahead. All three kept the same seven prefixes and had fair thermal readings. Compared with 9B and 10B, 7B spent 149 and 143 ms less on expert reads. In exchange the CPU used 12% more time per token and the raw decode counter rose by about 5.9%. The combined counter was 1.1% lower than 9B and 2.0% higher than 10B.

Trials 9B and 10B spent 333 and 332 ms waiting before GPU execution on timed-out buffers versus 35 ms in 7B. The third pass alone had 206 and 200 ms of unexplained time before execution after accounting for earlier GPU and kernel activity. This limits how much of the difference in total time we can attribute to expert prediction.

**Repeat with prediction restored.** Trial 11B repeated 7B after the short prose checks. Precision was similar (84.9% versus 85.6%), yet throughput fell to 15.36 tok/s, with 1,399 ms waiting before GPU execution. Pass four alone lasted 1,101 ms. Prefill, which runs before the learned predictor is used, had already fallen to 653.94 tok/s despite another fair thermal reading.

Pooling all same-build seven-draft launches without the hint gives 94 timed tokens per policy. With wide prediction, 682 of 800 reads were useful, covering 26.9% of misses. Across trials 7B and 11B, throughput was **22.84 tok/s** versus **31.20** with prediction off in 9B and 10B. The wide policy averaged 561.45 ms in reported expert reads versus 551.59 ms without it. It used 4.58% more logical bytes per token. Its raw decode counter was 9.01% higher, while the combined counter was 2.62% lower because of variation during prefill. These runs include the large stall in 11B. Neither a reliable speed gain nor an energy saving has been demonstrated. Keep prediction off by default.

### Separate prose check

The 80-token database question exercises lower acceptance outside the retrieval benchmark. Use the same cache, context, ANE mask, shared settings and build B with `-prompt prose -n_gen 64 -runs 2`. Leave speculative reads and the tense hint off. The second inference reuses the expert cache in the same process. All four completions had the same 64-token hash `4f7b9928f728e74d`, with 63 timed tokens each.

| Draft cap | Cache | Decode tok/s | Passes | Accepted | Split batches | Decode ANE calls | Raw decode counter × 10⁻⁹ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | Cold | 27.96 | 26 | 37/87 | 0 | 26 | 1.743 |
| 7 | Cold | 28.72 | 25 | 38/94 | 7 | 32 | 1.688 |
| 5 | Warm | 40.24 | 25 | 38/82 | 0 | 25 | 1.227 |
| 7 | Warm | 39.51 | 25 | 38/90 | 6 | 31 | 1.247 |

Each seven-draft run accepted a sixth and a seventh draft just once. In the warm comparison both widths made 25 passes. The extra ANE calls and proposals gave no speed advantage there. These results support keeping five drafts as the default while testing whether recent acceptance can identify when a larger batch will pay off.

### Reproduce the batch comparison

Use the same signed Release binary and verified h19p mode-2 bundles as above. The [benchmark script](../expert_prefetch/benchmark.py) sets the mode before launching the app, enables timing and uses the one-layer mask. It terminates any running instance of this app, so finish active chat first. Run from `research/qwen4/expert_prefetch`. Wait for the device to cool between launches. Passing the same policy and log without `--device` checks the existing log. Use `--require-target` to apply both speed thresholds.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
python3 benchmark.py wide local/m5.log --mtp 5 --device "$DEVICE"
python3 benchmark.py wide local/m7.log --mtp 7 --device "$DEVICE"
python3 benchmark.py wide local/m7-verb.log --mtp 7 --verb-hint --device "$DEVICE"
```

For the original margin rule substitute `margin` for `wide`. For no read-ahead use `none`. The separate verb option sets `Q4H_DRAFT_VERB=1` and requires `--require-verb-hint` in the underlying verifier. The profiler logs the first five acceptance rates in the existing line and the sixth and seventh acceptance counts in `MTP_SPLIT`.

On Mac, build the grouped decode test as above, then run the same test with `TEST_EIGHT_ROWS=1`. Run the Swift draft budget tests and `python3 -B -m unittest test_verify_duo_benchmark test_analyze_duo_vm` in the app directory.

## Two full ANE blocks per verification pass

The command-line experiment extends the [split verifier](#seven-drafts-with-the-six-row-ane-model) to 11 proposals plus one pending input. The same bonded T6 GDN function runs twice when a batch exceeds six rows. The second call can now use all six rows. The other 39 layers, including ten attention layers, run on Metal as one batch. NAX attention divides its existing scratch among the query rows. The GPU stores all recurrent steps and nine rows of convolution history plus the new inputs for rollback. The usual compact draft head proposes tokens. The full target vocabulary still verifies them.

The original 4,160 MiB cache had 74 to 138 slots per layer. Twelve tokens can require 96 distinct experts at any layer. At startup the wider mode raises the minimum allocation, trimming slots from other layers using the existing byte budget. The measured allocation changed from 4,449 slots to 4,444, with 96 to 137 per layer at 4,159.8 MiB. The runtime checks that the entire batch can be pinned at every layer. It rejects a configuration that cannot fit. The control uses the same allocation explicitly. Ordinary chat keeps its original allocation and five-draft limit.

### Checking the second block

The Mac test mixed 48 hits with 48 misses in a full 96-slot layer. It verified that every active expert remained pinned. The Metal test ran 418 grouped and direct slices at six, eight and twelve rows. Tests of NAX attention now include all widths through 12 and check against the serial calculation. At 17,847 prior tokens and 12 rows the maximum absolute difference was 0.00000799. The Swift test enumerates every possible commit length for batches of seven through twelve.

Two temporary diagnostic builds on Duo put a wrong token into a 12-row batch before target verification. In the first run, positions 7, 8 and 9 produced the corresponding prefix lengths. Natural mismatches occurred earlier than the injected errors at positions 10 and 11. A second run tested those positions first and committed 11 and 10 immediately. Both runs finished with the reference hash. The tests exercised all five possible partial commits inside the second block. They used relaxed draft cutoffs and are excluded from timings. The signed Release app contains no injection.

### NAX projections for 9–12 rows

For a batch of nine rows or more, the usual dense kernel doubles its output tile from eight rows to sixteen. The new implementation specializes the 128-row NAX prefill kernel for 16 rows and enables it only for wide verification in the single-ANE-layer path. Attention already uses NAX in both modes. Drafting and batches of at most eight rows keep their original kernels. The same NAX kernel also scores the full 248,320-row output head for each wide batch. The log checker counts the eligible passes, total rows and all 249 projections per such pass, including the head. The other callers keep their original dispatch.

The [Metal test](../m6_ane/test_verify_dense.mm) checks Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, BF16 and FP16 weights at 6, 8, 9, 10, 11 and 12 rows. The 6- and 8-row controls matched bitwise and the larger projections stayed below 0.001 relative L2 error. One Mac run on synthetic Q5_K weights with 65,536 outputs and 2,048 channels took 1,584 μs for the existing kernel and 1,055 μs with NAX at twelve rows. Some smaller matrices slowed down on NAX. Only the table below measures end-to-end phone inference.

### Cold runs with a fixed cache allocation

[Per-launch counters](DUO_TWO_BLOCKS.csv) include the first timed cycle in every run. Each trial uses 17,847 prompt tokens, a 32K context and 47 timed decode tokens after the first output from prefill. Prefill runs 30 recurrent layers and their shared experts on ANE, attention on NAX and the final partial K/V block on Accelerate. The hardware matrix unit used by Accelerate was unobserved. Decode uses the first recurrent layer on ANE and shared experts on GPU. The trial letters distinguish two signed 0.1.3 (1) builds. All runs produced the 48-token hash `32d08002dd963729`. Trials 1A and 4B followed installation. Other launches followed a cooldown and a nominal or fair thermal probe.

| Trial | Dense projection | Draft cap | Read prediction | Prefill tok/s | Decode tok/s | Passes | Tokens committed per pass | ANE calls | MB/token | Read ms | Draft ms | Head ms | Metal waits ms | Before GPU ms | Decode counter × 10⁻⁹ |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1A | MMA | 11 | none | 715.75 | 25.28 | 5 | 12 12 8 6 9 | 10 | 32.009 | 599.0 | 171.76 | 57.0 | 1060.39 | 558.65 | 2.046 |
| 2A | MMA | 7 | none | 712.13 | 41.52 | 7 | 8 8 8 8 6 8 1 | 13 | 30.696 | 497.81 | 143.87 | 49.7 | 459.32 | 24.18 | 1.793 |
| 3A | MMA | 11 | none | 707.02 | 23.71 | 5 | 12 12 8 6 9 | 10 | 32.131 | 626.29 | 181.89 | 59.0 | 1151.84 | 619.28 | 2.003 |
| 4B | NAX | 11 | none | 684.28 | 28.27 | 5 | 12 12 8 6 9 | 10 | 32.068 | 582.03 | 172.63 | 38.5 | 879.96 | 446.15 | 1.895 |
| 5B | MMA | 11 | none | 721.85 | 21.74 | 5 | 12 12 8 6 9 | 10 | 32.270 | 674.19 | 172.62 | 56.5 | 1301.10 | 775.41 | 2.012 |
| 6B | NAX | 11 | none | 731.96 | 44.26 | 5 | 12 12 8 6 9 | 10 | 31.996 | 518.3 | 162.34 | 37.5 | 369.13 | 21.90 | 1.889 |
| 7B | NAX | 11 | wide | 737.06 | 46.27 | 5 | 12 12 8 6 9 | 10 | 32.750 | 423.87 | 163.95 | 36.5 | 401.22 | 26.43 | 1.974 |
| 8B | NAX | 11 | wide | 733.65 | 45.87 | 5 | 12 12 8 6 9 | 10 | 33.222 | 436.89 | 163.32 | 37.5 | 399.84 | 24.52 | 1.965 |
| 9B | NAX | 11 | none | 731.19 | 44.60 | 5 | 12 12 8 6 9 | 10 | 31.871 | 515.84 | 163.81 | 38.0 | 363.92 | 19.72 | 1.861 |

A is the first build with the 12-row path. B adds the optional NAX dense projections. MMA denotes the existing SIMD-group matrix multiplication. All 11-draft trials verified batches of 12, 12, 11, 7 and 9 rows. They accepted 42 of 46 proposals, including all six copied from the history. NAX dispatched 996 projections across four wide batches, including four full vocabulary evaluations covering 44 rows. The seven-row pass still used MMA. All trials verified 4,500 ANE calls in prefill. The ANE column counts decode calls only. The app did not use a question-specific verb hint in this study.

**Batching and output cost.** The first two full batches committed 24 tokens. Relative to the seven-draft control, the eleven-draft runs eliminated two target passes and three ANE calls at the cost of nine additional neural proposals. Recorded output-head time fell from 56.5 ms in 5B to 37.5 ms in 6B. This can account for only 19 ms of the 1,100 ms difference in decode time. The head measurement is rounded to 0.1 ms per pass. Timers overlap and should not be added to estimate elapsed time.

**Where long waits occurred.** The timeout sampler reports the prefix of a blocking wait before GPU execution starts. We subtract the union of the portions overlapping earlier GPU work and measured kernel activity to obtain the unexplained interval. The largest such interval in 1A, 3A, 4B and 5B occurred during the second pass, after 12 tokens and 562–576 MB of logical reads. It ranged from 288 to 458 ms. In 4B and 6B, the second pass started at 4,466.8 and 4,462.0 MiB of app footprint after 125,921 and 127,089 decompressions respectively. That pass had 288 ms of unexplained delay in 4B and 0.001 ms in 6B. Only 4B ended at serious thermal state. The samples do not establish a fixed memory threshold or a single cause. The CSV records each pass, its peak unexplained interval and the VM samples at the start of pass two. Start times are estimated from previous cycle durations plus the current draft time.

**Speculative reads.** Comparing 6B to 7B, recorded read time fell by 94.43 ms. Metal waits rose by 32.09 ms. Prediction planning and updating history cost 14.58 ms, excluding the GPU lookahead and copying the weights. Elapsed time fell by 46.1 ms. The predictor used 304 of 347 reads, covering 23.0% of 1,322 trunk misses and wasting 41.9 MB. Its measured 3.63 GB/s divides all logical expert bytes by the exposed read interval. Overlapped work makes this different from a physical flash bandwidth measurement.

**Forecast limits.** The [activation and history model](../expert_prefetch/README.md) was trained on batches of at most six rows. In 7B and 8B, 156 of 195 forecasts per launch had prior history. Of 697 early reads across the two launches, 604 were useful. That is 86.7% precision and 22.7% coverage of 2,657 trunk misses. Average unused traffic was 45.8 MB. At this read count, even perfect predictions could improve coverage by at most 3.5 percentage points. Fewer passes also reduce opportunities to issue three early reads per layer.

The 80 tok/s target allows 587.5 ms for these 47 tokens. The two wide trials averaged 1,020.25 ms. The gap of 432.75 ms exceeds the entire average recorded read interval of 430.38 ms. Even a hypothetical saving of that entire interval with all other costs fixed would fall short. Faster drafting and verification are also necessary. A storage-only estimate cannot predict a new schedule with different overlapping work.

### Reversing the order

Trials 6B through 9B used the same signed binary, cache, draft settings and NAX projections. The order was off, wide, wide, off. Thermal state stayed fair at all three samples per launch. The rate for each condition divides 94 tokens by both decode durations combined. Other columns give means over two launches.

| Read prediction | Trials | Cold tok/s | Decode ms | Read ms | Metal waits ms | CPU ms/token | Logical MB/token | Raw decode counter × 10⁻⁹ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Off | 6B, 9B | 44.43 | 1,057.85 | 517.07 | 366.53 | 12.08 | 31.93 | 1.875 |
| Wide | 7B, 8B | 46.07 | 1,020.25 | 430.38 | 400.53 | 13.72 | 32.99 | 1.970 |

Both prediction runs finished sooner than both controls. The 3.69% increase in pooled decode speed cost 13.56% more CPU time per token and 3.30% more logical bytes. Mean recorded read time fell by 86.69 ms and elapsed decode time fell by 37.60 ms. The raw decode task energy counter rose 5.04%. The combined prefill and decode counter fell 0.23%, entirely due to variation in prefill. The predictor is active only during decode. These counters have no calibration in joules. This one prompt and two launches per condition do not establish sustained gains or battery savings. The app keeps read prediction off by default.

### Reproduce the two-block test

Run from `research/qwen4/expert_prefetch` with verified h19p mode-2 bundles and the updated Release app. Each launch terminates the previous app instance. Wait for the phone to cool between tests. Omitting `--device` checks an existing log. Add `--require-target` to enforce both the 700 and 80 tok/s thresholds.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
python3 benchmark.py none local/control7.log --mtp 7 --match-slots --device "$DEVICE"
python3 benchmark.py none local/control11.log --mtp 11 --device "$DEVICE"
python3 benchmark.py none local/nax11.log --mtp 11 --nax-verify --passes --device "$DEVICE"
python3 benchmark.py wide local/nax11-wide.log --mtp 11 --nax-verify --passes --device "$DEVICE"
```

The script sets `Q4H_VERIFY_ROWS=12` on the seven-draft control, which gives it the same 96-slot minimum as the eleven-draft runs. The app derives the slot floor automatically for `-mtp 8` through `-mtp 11`. The NAX switch sets `Q4H_NAX_VERIFY=1`. The `wide` policy uses the wider learned predictor. The `--passes` option displays per-pass waits and memory counters after verification. These options do not change saved settings.

For local tests build `test_verify_dense.mm` like `test_qsa_split.mm`. Use `TEST_TWELVE_ROWS=1` with the existing grouped expert binding test. Run the Swift draft budget and Python verifier tests as above.

## How early do speculative reads finish?

The [previous comparison](#reversing-the-order) found that a one-layer forecast improved cold decode by 3.69% in four launches but raised the raw decode task counter. This experiment varies how far in advance the reader starts and how many experts it can fetch per layer. It uses the same trained [history predictor](../expert_prefetch/README.md) and leaves the model's routing intact.

The two-layer option projects the current post-attention residual through the mixing, normalization and router of layer L+2. It uses the same coefficients trained for L+1. This tests whether extra time offsets the loss in predictive accuracy when reusing those weights. A dedicated two-layer training set would be a separate study. There are 38 eligible target layers per pass at distance two and 39 at distance one. For five passes, the verifier requires 190 or 195 actual router observations, including 152 or 156 predictions with prior history respectively.

Two pending forecasts retain their own activation and logit arrays until the true target router runs. Each target updates only its own 16-row history. Even and odd targets use separate staging areas at distance two. A bank is reused after its pending reads join and all selected weights finish copying to the cache. A failed or unused prediction cannot evict a weight. The app reserves 2 MiB per possible read per bank, from 6 MiB for one bank at cap three to 32 MiB for two banks at cap eight. The scorer can issue fewer than the cap based on confidence.

A worker timestamps the return of each of the three weight reads. The demand timestamp is immediately before the regular loading path would start fetching missing weights for that layer. A useful prediction counts as ready if all three reads returned by then. A late prediction can still save part of a transfer. The window is the mean time from submitting a group to demand, weighted by useful experts. A GPU stall can increase the window without improving speed. Join time covers waiting for all the reads, including unused ones. It excludes copying the data to cache slots.

### Device trials

[Raw counters](DUO_PREFETCH_DEADLINES.csv) cover successive launches of the same signed 0.1.3 (1) binary on Duo. Each trial processed 17,847 prompt tokens, generated the same 48-token output and timed all 47 decode tokens. All trials used the [12-row verifier](#two-full-ane-blocks-per-verification-pass), one ANE recurrent layer during decode, NAX dense projections for wide batches and GPU shared experts. Each used 4,500 ANE prefill calls, ten ANE decode calls and 996 NAX dense projections. The five passes committed 12, 12, 8, 6 and 9 tokens. The fitted wide policy uses the same 0.55 cutoff at either distance.

| Trial | Policy | Layers ahead | Cap | Initial sleep μs | Prefill tok/s | Decode tok/s | Useful / issued | Ready | Miss coverage | Wasted MB | Window μs | Join ms | Read ms | Metal waits ms | Before GPU ms | CPU ms/token | Raw decode × 10⁻⁹ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | wide | 1 | 3 | 0 | 644.29 | 8.75 | 308/356 | 308 | 23.3% | 47.5 | 22179.07 | 0.011 | 703.14 | 4390.59 | 3632.70 | 26.759 | 2.721 |
| 2 | wide | 1 | 3 | 0 | 718.65 | 25.52 | 299/352 | 290 | 22.6% | 52.4 | 4281.41 | 2.514 | 617.68 | 992.76 | 500.63 | 16.410 | 2.102 |
| 3 | wide | 1 | 8 | 0 | 731.76 | 46.07 | 418/485 | 376 | 31.3% | 66.7 | 2284.14 | 11.768 | 408.84 | 414.95 | 32.52 | 15.147 | 2.024 |
| 4 | wide | 2 | 8 | 0 | 736.18 | 44.89 | 318/435 | 318 | 23.8% | 116.9 | 6688.87 | 0.010 | 440.93 | 408.87 | 31.42 | 14.546 | 2.023 |
| 5 | wide | 2 | 8 | 0 | 666.08 | 24.18 | 314/434 | 314 | 23.6% | 119.7 | 11692.93 | 0.005 | 548.32 | 1153.10 | 658.71 | 17.287 | 2.123 |
| 6 | wide | 1 | 8 | 0 | 733.23 | 45.89 | 419/479 | 370 | 31.7% | 59.9 | 2316.85 | 12.561 | 406.56 | 423.05 | 34.70 | 15.298 | 2.019 |
| 7 | wide | 1 | 8 | 500 | 705.89 | 38.35 | 416/485 | 398 | 31.2% | 68.7 | 3057.46 | 5.231 | 413.53 | 579.91 | 53.83 | 18.489 | 1.844 |
| 8 | wide | 1 | 8 | 500 | 734.68 | 43.74 | 423/488 | 385 | 31.7% | 64.8 | 2453.62 | 10.434 | 409.68 | 462.69 | 34.47 | 15.563 | 1.955 |
| 9 | wide | 1 | 8 | 0 | 734.78 | 45.56 | 423/485 | 380 | 31.9% | 61.6 | 2308.38 | 11.543 | 404.07 | 429.98 | 42.36 | 15.342 | 2.020 |

**The first launch stands apart.** Trial 1 immediately followed installation. At prefill entry the app had recorded 112,182 page-ins. It spent 3,633 ms waiting before GPU execution in decode. All 308 useful reads finished by demand, but 8.75 tok/s was the slowest result. Trial 2 recorded 649 page-ins at prefill entry and spent 501 ms waiting before GPU execution. These launches are included in the table. They do not provide a stable baseline for comparing cap three to cap eight.

**One layer versus two at cap eight.** In the first pair, trials 3 and 4 had 32.52 and 31.42 ms of waiting before GPU execution. Increasing the forecast distance stretched the mean window from 2.28 to 6.69 ms. The time waiting for speculative workers fell from 11.77 to 0.01 ms. All 318 useful two-layer reads finished on time. The one-layer forecast still delivered more weights on time, 376 out of 418 useful reads. Two-layer precision fell from 86.2% to 73.1%, and unused traffic rose by 50.2 MB. Recorded read time rose 32.09 ms and elapsed decode rose 26.9 ms. The raw decode counters differed by less than 0.1%.

Trials 3 through 6 used distances 1, 2, 2 and 1 at the same cap of eight. The table pools the two launches per distance. On-time coverage divides ready reads by all trunk misses including layer zero. Throughput uses total tokens divided by total time. Unused MB and join time are means per response.

| Distance | Trials | Useful / issued | Precision | Ready / useful | On-time coverage | All miss coverage | Unused MB | Join ms | Cold tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One layer | 3, 6 | 837 / 964 | 86.8% | 746 / 837 | 28.1% | 31.5% | 63.3 | 12.16 | 45.98 |
| Two layers | 4, 5 | 632 / 869 | 72.7% | 632 / 632 | 23.7% | 23.7% | 118.3 | 0.01 | 31.43 |

Trial 5 spent 659 ms waiting before GPU execution, so the pooled speed gap overstates the evidence for a scheduling effect. Both one-layer trials delivered more useful weights by demand than either two-layer trial. The results favor one layer with this predictor. Longer lookahead needs a scorer calibrated for the changed source activation. On these runs the mean raw decode counter at two layers was 2.55% higher. None of these counters measure battery drain or joules.

**Limits of further overlap.** In trials 3 and 6, even eliminating every wait for speculative reads without changing anything else would save only 12.16 ms of a 1,022.10 ms decode. The 80 tok/s target requires 587.5 ms. More useful predictions can also trim ordinary reads, but over both runs the entire recorded read interval averaged 407.70 ms. Saving that whole interval with all other work fixed would still leave 614.40 ms. These subtractions are illustrative. Reads and GPU work overlap.

### Polling less often during wide verification

The GPU event path normally checks for completion as soon as the command buffer is submitted. The delayed option waits once before checking when the job has a positive hint. It caps this first sleep at the hint or 500 μs, whichever is smaller. It preserves the 1,500 μs event window and regular 6,000 ns polling interval. This test holds the one-layer horizon and eight-read cap fixed.

In trial 7 the initial delay ran 280 times. Compared with trial 6, interrupt wakeups fell 31.1% and the raw decode counter fell 8.7%, while elapsed time rose 201.5 ms. The GPU execution intervals changed too. The output head was the longest timed-out GPU job in all five passes of both launches. Summing those five GPU intervals gave 34.94 and 44.62 ms, so the difference in host waits cannot be assigned solely to the polling change. The CSV reports that sum only when all five maxima occurred at the head.

Trials 6 through 9 used ordinary, delayed, delayed and ordinary polling. The phone reported fair thermal state at entry and at the end of each phase. Both delayed trials reported 280 waits with an initial sleep. None of the settings altered the output or commit lengths.

| Polling | Trials | Pooled prefill tok/s | Pooled decode tok/s | Mean interrupt wakeups | CPU ms/token | Mean raw decode × 10⁻⁹ | Mean combined raw × 10⁻⁹ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 6, 9 | 734.00 | 45.73 | 37,970 | 15.32 | 2.019 | 10.452 |
| Initial 500 μs limit | 7, 8 | 720.00 | 40.87 | 24,416 | 17.03 | 1.899 | 10.251 |

Delayed polling reduced interrupt wakeups by 35.7%, the raw decode counter by 5.93% and the combined counter by 1.92%. Decode throughput fell 10.63%, with more CPU time per token. The shorter comparison between trials 8 and 9 also favored ordinary polling for speed and delayed polling for the raw decode counter. The energy measurements are uncalibrated. The delay remains off by default.

Across the three ordinary one-layer trials at cap eight (3, 6, 9), cold decode ranged from 45.56 to 46.07 tok/s. The two [earlier three-read trials](#reversing-the-order) reached 45.87 and 46.27. The larger cap increased coverage without demonstrating a speed gain over that earlier build. The same-build cap-three controls both had larger waits before GPU execution. None of the nine trials reached 80 tok/s. The 20 Accelerate projections over the 55-row K/V tail are verified. No hardware counter established AMX execution.

### Reproduce the deadline measurements

Use the signed app with verified h19p mode-2 assets. The [benchmark utility](../expert_prefetch/benchmark.py) is in `research/qwen4/expert_prefetch`. Each command replaces a running app instance and requires a fresh log. Cool the phone and check thermal state between runs. Remove `--device "$DEVICE"` to validate an existing log. Add `--require-target` to enforce 700/80 tok/s.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
python3 benchmark.py wide local/near3.log --distance 1 --read-cap 3 --mtp 11 --nax-verify --device "$DEVICE"
python3 benchmark.py wide local/near8.log --distance 1 --read-cap 8 --mtp 11 --nax-verify --device "$DEVICE"
python3 benchmark.py wide local/near8-sleep.log --distance 1 --read-cap 8 --mtp 11 --nax-verify --poll-lead-us 500 --device "$DEVICE"
python3 benchmark.py wide local/far8.log --distance 2 --read-cap 8 --mtp 11 --nax-verify --device "$DEVICE"
```

The engine accepts `Q4H_NEXT_MISSES` from 1 through 8 and `Q4H_NEXT_DISTANCE` of 1 or 2. The benchmark defaults to one layer and three reads when prediction is enabled. The app's chat settings never enable it. The log verifier checks the requested distance, depth-specific forecast and observation counts, useful and unused bytes, ready and late counts, mean timing bounds, and the full output hash.

The [native test](../m6_ane/test_moe_decode.mm) checks a pair of simultaneous forecasts across all 38 target layers for two passes, wraps the history ring and verifies that even and odd reads return distinct bytes when consumed out of order. The existing tests retry incomplete reads and reject wrong layers. The [offline replay](../expert_prefetch/check_native.py) compares both three- and eight-read limits at both thresholds on one-layer forecasts. The current trace format has no L+2 estimates.

## Limiting draft expert reads

The largest traffic saving made the response slower. In [trials 2 and 3](DUO_DRAFT_ROUTING.csv), a one-read limit reduced traffic for the draft layer by 60% and saved 39 ms of drafting. Verification grew from five passes to eight. The phone spent another 134 ms waiting on Metal during verification, and the whole decode took 114 ms longer. Both runs stayed at fair thermal pressure. The raw decode counter rose 0.5%, well within the variation seen across launches.

This experiment changes **only the proposal model**. The earlier learned predictor still stages up to eight missing weights one layer ahead for the target. The new control acts independently in the single-token draft layer, block 40. The first proposal fills eight cold slots. Thereafter the draft router keeps cached choices and the strongest misses up to the configured limit. It fills remaining positions with the best cached alternatives and renormalizes their eight scores. The 40 target layers retain their original top eight and score the full vocabulary. Different proposals can still change verification widths, cache history and numerical rounding. All four launches passed retrieval and the complete reference hash `32d08002dd963729`.

| Trial | Draft read limit | Prefill tok/s | Cold tok/s | Draft reads | Draft MB | Draft I/O ms | All draft ms | Passes | Metal wait ms | Before GPU ms | Raw decode × 10⁻⁹ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 685.11 | 11.31 | 78 | 138.0 | 60.1 | 174.4 | 6 | 2,950 | 2,130 | 2.086 |
| 2 | Standard | 720.06 | 45.35 | 128 | 226.5 | 73.7 | 163.6 | 5 | 426 | 37 | 2.096 |
| 3 | 1 | 716.85 | 40.87 | 51 | 90.2 | 34.7 | 124.5 | 8 | 560 | 34 | 2.106 |
| 4 | 3 | 651.66 | 39.85 | 101 | 178.7 | 60.5 | 164.1 | 5 | 567 | 49 | 1.808 |

Trial 1 was the first launch after installation. It incurred 2,130 ms waiting before GPU execution in buffers that timed out. Trial 2 spent only 37 ms there even with **more** decompressions during decode (218,117 versus 214,281). These aggregate counters do not identify a faulting buffer or prove the cause of a stall. Trial 4 finished at serious thermal pressure. Its lower uncalibrated task counter does not establish lower battery use. Each policy ran once. The draft limit stays off by default.

The [CSV](DUO_DRAFT_ROUTING.csv) uses `draft_cap=8` for the unmodified router. The `cold` column counts misses in the original top eight against the cache actually present on each proposal. It cannot reconstruct the cache or proposal sequence an uncapped run would have seen. Compare actual `draft_misses` across trials for measured traffic. Trial 3 had no prompt matches and made 44 neural proposals. The uncapped control copied six tokens and made 40 neural proposals.

For reproduction, use the [deadline setup](#reproduce-the-deadline-measurements) and a fresh filename per launch. Omit `--draft-miss-cap` for the standard router. Values 1 to 7 set `Q4H_MTP_MISS_CAP` only for the cached, unseeded draft model on the long two-pass path. The checker reconciles the cold first step, altered proposal count, misses, bytes, history copies and target commits. The app does not enable this experiment in chat.

```sh
python3 benchmark.py wide local/draft1.log --distance 1 --read-cap 8 --mtp 11 --nax-verify --draft-miss-cap 1 --device "$DEVICE"
```

## Training for wider verification

The [new notebook and feature archive](../expert_prefetch/README.md#training-with-up-to-twelve-verification-rows) use the twelve-row verification path. The original model learned from batches of at most six rows and selected its thresholds with up to three reads per layer. The new model uses batches of at most twelve rows and tunes at most eight reads per layer. Both use the same 17 features, 16 hidden units and 16 rows of per-layer history. The original wider cutoff is 0.55. The new one is 0.53. Both tests allow eight early reads per layer at distance one.

**How much did ranking improve?** In the [fixed-trace replay](../expert_prefetch/offline12.csv) the twelve-row fit covered 518 misses instead of 418 on the long prompt. It issued 162 additional reads. With the six-row model's allocation held fixed at each decision it covered 413, a loss of five. The two models also tied at 2,423 useful reads when matched on validation. The traffic tradeoff depends on how many reads clear the cutoff. [Explore the two settings](DUO_EXPERT_PREDICTION.html#fit) with limits from one to eight.

### On-time predictions and phone speed

The [individual launches](DUO_PREFETCH_TRAINING.csv) used a signed Release build with tracing excluded. The timing starts after prefill returns the first token and includes all 47 cold decode tokens. We used 17,847 prompt tokens at 32K, 4,160 MiB of routed cache, two-pass prefill, the same uncapped draft router, GPU shared experts in decode, one recurrent layer on ANE and eleven drafts. Each run used the same 15 h19p bundles. All 864 mode fields across 216 entry points were 2. All runs had 4,500 prefill ANE calls, 10 decode ANE calls, 996 wide dense NAX projections and 20 Accelerate projections for the K/V tail. The logs establish the Accelerate path without identifying the hardware used internally.

Thermal states run from launch to prefill completion to decode completion. “Ready” counts useful expert reads fully staged when demand arrived. The denominator is all trunk misses. Read time covers ordinary trunk reads. Metal wait includes the measured time before GPU execution for timed-out buffers. The final column is the raw decode task counter, scaled for readability.

| Trial | Predictor | Thermal | Prefill tok/s | Cold tok/s | Useful / issued | Ready / misses | Unused MB | Read ms | Metal wait ms | Before GPU ms | Raw × 10⁻⁹ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | wide12 | fair/serious/serious | 603.81 | 24.39 | 508/634 | 469/1326 | 123.7 | 386.1 | 1233.8 | 721.8 | 2.056 |
| 2 | wide | fair/serious/serious | 664.51 | 38.81 | 420/482 | 398/1329 | 61.8 | 335.7 | 574.4 | 51.7 | 1.839 |
| 3 | wide12 | fair/fair/fair | 673.42 | 33.74 | 512/635 | 461/1320 | 120.8 | 377.5 | 724.6 | 240.3 | 1.938 |
| 4 | wide12 | fair/fair/fair | 693.59 | 38.62 | 515/640 | 496/1325 | 122.6 | 304.6 | 608.2 | 58.7 | 1.932 |
| 5 | wide | fair/fair/serious | 668.94 | 40.44 | 410/474 | 381/1330 | 63.7 | 341.1 | 525.7 | 43.4 | 1.833 |

Trial 1 followed installation. At prefill entry it already had 112,131 page-ins. It finished under serious thermal pressure, and 722 ms of host waits preceded GPU execution in timed-out buffers. It is shown separately from the following reversed pairs. All five launches passed retrieval with the same full hash `32d08002dd963729`. All made 40 neural proposals, copied six prompt tokens, accepted 42 of 46 proposals in five passes and committed 12, 12, 8, 6 and 9 tokens.

| Pooled runs | Prefill tok/s | Cold tok/s | On-time coverage | Useful / issued | Unused MB per reply | Raw decode × 10⁻⁹ | Raw total × 10⁻⁹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Six-row fit, 2 and 5 | 666.72 | 39.61 | 779 / 2,659 (29.3%) | 830 / 956 (86.8%) | 62.7 | 1.836 | 10.194 |
| Twelve-row fit, 3 and 4 | 683.36 | 36.01 | 957 / 2,645 (36.2%) | 1,027 / 1,275 (80.5%) | 121.7 | 1.935 | 10.148 |

Throughput divides total tokens by total wall time per phase. Counters are means per reply. The new predictor delivered 178 more weights on time across two replies, but issued 319 more requests. Mean time reading trunk misses changed from 338.42 to 341.04 ms. Mean Metal wait rose 116.33 ms, including a 101.96 ms increase before GPU execution. Trial 3 accounts for much of that difference.

In the reverse pair, trial 4 saved 36.54 ms reading trunk experts compared with trial 5. It spent 82.46 ms more waiting for Metal and finished 54.8 ms later. The predictor runs only during decode, so the prefill differences cannot be treated as predictor gains. Pooled decode fell 9.1%. The raw decode energy counter rose 5.4% and the combined counter fell 0.45%. These uncalibrated counters, thermal changes and two trials per setting do not establish battery savings or causation. Neither predictor is enabled in normal chat. The next useful test is to reduce unnecessary transfers while keeping on-time coverage, including testing the conservative cutoff on the phone. None of these runs met the 80 tok/s cold target.

### Reproducing the predictor comparison

Use a normal signed Release build on a configured Duo after verifying the h19p mode-2 manifests. The collector and draft read limit must be off. Each launch needs a fresh log. Repeat with reversed order after cooling. Use `--require-target` to additionally enforce the 700 and 80 tok/s targets. The same script without the device option checks an existing log.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
cd research/qwen4/expert_prefetch
python3 benchmark.py wide local/six-a.log --distance 1 --read-cap 8 --mtp 11 --nax-verify --device "$DEVICE"
python3 benchmark.py wide12 local/twelve-a.log --distance 1 --read-cap 8 --mtp 11 --nax-verify --device "$DEVICE"
```

`Q4H_NEXT_MODEL=wide12` selects the new wider threshold, while `history12` selects the conservative threshold. The existing `wide` and `history` names keep the old model. The verifier checks the trained width independently of the current verification width. Logs from before that field was added can only qualify as the original scorer. These are experimental launch options. Chat defaults are unchanged.

## Resident draft weights with eleven proposals

Would preloading all 256 draft experts help when the draft model runs 40 times per reply? The [four launches](DUO_WIDE_DRAFT_WEIGHTS.csv) ran back to back on the same signed build with time to cool between launches. They used the original six-row `wide` predictor, one-layer lookahead and at most three reads per layer. There was no draft miss limit or English hint. The 17,847-token input used 32K context and 4,160 MiB of routed cache. All four runs used GPU shared experts and one ANE recurrent layer for decode. Each run verified the same 48 tokens (`32d08002dd963729`) with 4,500 prefill ANE calls, ten decode ANE calls and 996 wide NAX projections. The partial K/V block used 20 Accelerate projections. The log does not identify the hardware chosen inside Accelerate.

The resident option (`Q4H_MTP_DIRECT=2`) reads 432 MiB during prefill. Timing includes that preload. This removes 128–129 draft misses from the 47 timed decode tokens. All trials had five passes with 12, 12, 11, 7 and 9 rows. The verifier counts six prompt copies separately from the 40 neural proposals. The target accepted 42 of the 46 proposals.

Thermal states are sampled at launch, after prefill and after decode. Read time covers trunk experts. The measured wait before GPU execution is part of Metal wait. Logical GB and total seconds include prefill and decode. Both raw counters are scaled by 10⁻⁹.

| Trial | Draft | Thermal | Prefill tok/s | Cold tok/s | Draft ms | Read ms | Metal wait ms | Before GPU ms | Logical GB | Total s | Raw decode | Raw total |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | resident | fair/fair/fair | 731.99 | 37.83 | 102.3 | 412.1 | 602.0 | 141.8 | 21.965 | 25.624 | 1.799 | 10.420 |
| 2 | cached | fair/fair/fair | 705.69 | 37.42 | 189.9 | 361.0 | 589.4 | 44.8 | 21.735 | 26.546 | 1.823 | 10.166 |
| 3 | cached | fair/serious/serious | 648.03 | 37.94 | 187.1 | 361.7 | 574.3 | 43.2 | 21.729 | 28.779 | 1.823 | 9.986 |
| 4 | resident | fair/serious/serious | 624.10 | 21.69 | 102.2 | 530.2 | 1411.3 | 827.5 | 21.955 | 30.763 | 1.878 | 10.989 |

Mean draft time fell from 188.52 to 102.24 ms. The first pair finished decode at similar speeds. Trial 4 spent 827.5 ms waiting before GPU execution. Pooling the 94 timed tokens per policy gives 37.68 tok/s cached and 27.57 resident. Pooled prefill was 675.63 and 673.76 tok/s. Average elapsed time for both phases increased 531 ms with residency. The raw decode task counter rose 0.83% and the combined counter rose 6.24%. These two pairs cannot isolate the cause of the waits or establish energy in joules. Keep ordinary draft caching.

To reproduce this comparison from `research/qwen4/expert_prefetch`, use distinct log names for each repeat and reverse the order in the second pair.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
python3 benchmark.py wide local/resident.log --mtp 11 --nax-verify --distance 1 --read-cap 3 --resident-draft --device "$DEVICE"
python3 benchmark.py wide local/cached.log --mtp 11 --nax-verify --distance 1 --read-cap 3 --device "$DEVICE"
```

## Reading predicted experts into vacant slots

The baseline reads each predicted expert into scratch space. A correct guess then needs a CPU copy into the cache. The experimental `Q4H_NEXT_VACANT=1` option starts the read in an unused slot of the next layer when one is available. It uses the original scratch allocation for overflow. The real router still pins its hits and chooses which misses to admit. The loader can exchange the newly assigned slots to keep a correctly predicted expert in place. It preserves the order of admissions and waits for all three projections before using the weight. A short read falls back to the ordinary loader. A wrong guess cannot evict a live weight.

The option affects only command-line runs with one-layer lookahead, single-slot windows, one recurrent layer on ANE and GPU shared experts during decode. The native tests exercised 1,280 slot permutations and subsequent eviction choices. They also checked 459 Metal slices across the decode suite, including complete and partial placement, scratch fallback, a wrong target layer and incomplete reads.

The [launch records](DUO_VACANT_SLOTS.csv) use the same signed 0.1.3 (1) Release build, ordinary draft cache and the settings above except that the original `wide` predictor could issue **eight** reads per layer. Check the two placement modes at the same read limit. Use a new log for each launch, run the first post-install launch separately and reverse the order in the second pair.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
cd research/qwen4/expert_prefetch
python3 benchmark.py wide local/staged.log --mtp 11 --nax-verify --distance 1 --read-cap 8 --device "$DEVICE"
python3 benchmark.py wide local/direct.log --mtp 11 --nax-verify --distance 1 --read-cap 8 --vacant --device "$DEVICE"
```

“Useful” counts all correct reads out of all attempts. “In place” counts weights used without a copy out of predictions written to empty slots. A skipped batch means every miss in that layer was already in place. Saved MB measure avoided CPU copies. They do not represent fewer bytes requested from storage. The two raw task counters are scaled by 10⁻⁹.

| Trial | Placement | Thermal | Prefill tok/s | Cold tok/s | Useful | In place | Skipped batches | Saved MB | Read ms | Metal wait ms | Before GPU ms | Raw decode | Raw total |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | direct | fair/fair/fair | 715.01 | 26.62 | 415/479 | 256/298 | 1 | 250.6 | 402.1 | 1058.1 | 579.7 | 2.032 | 10.663 |
| 2 | staged | fair/serious/serious | 666.42 | 25.43 | 416/479 | – | 0 | 0.0 | 426.4 | 1125.1 | 636.2 | 2.004 | 10.203 |
| 3 | direct | fair/fair/serious | 674.25 | 40.68 | 421/483 | 261/302 | 1 | 255.3 | 339.6 | 517.1 | 37.5 | 1.793 | 9.931 |
| 4 | direct | fair/fair/fair | 673.15 | 29.05 | 416/482 | 258/303 | 1 | 252.9 | 382.5 | 936.1 | 479.0 | 1.995 | 10.578 |
| 5 | staged | fair/fair/fair | 685.08 | 28.38 | 418/478 | – | 0 | 0.0 | 387.9 | 969.3 | 500.1 | 2.006 | 10.468 |

Trial 1 followed installation and started prefill with 112,122 page-ins. The following trials started with 632–2,005. All five used the same 17,847-token prompt and returned the same 48 tokens, hash `32d08002dd963729`, with 42 of 46 proposals accepted. The 15 h19p manifests read back after installation had 216 entry points and all 864 mode fields set to 2.

| Trials after installation | Pooled prefill tok/s | Pooled cold tok/s | CPU ms/decode token | Ready / misses | Unused MB/reply | Trunk read ms/reply | Total seconds/reply |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Staged, 2 and 5 | 675.62 | 26.82 | 17.295 | 758 / 2,662 | 61.0 | 407.14 | 28.168 |
| Direct, 3 and 4 | 673.70 | 33.90 | 16.455 | 763 / 2,666 | 63.7 | 361.04 | 27.877 |

Direct placement avoided copies for 519 of 837 useful predictions across both replies. It saved 254.12 MB of copying per reply and used 4.86% less CPU time per timed token. Logical reads averaged 21.744 GB staged and 21.750 GB direct. The raw decode counter fell 5.55% and the combined counter fell 0.78%. Two samples per setting and uncalibrated counters do not establish battery savings.

In the first pair, direct placement saved 692.8 ms of decode time. Measured waits before GPU execution fell 598.8 ms. In the reverse pair, direct placement saved 38.4 ms, including 21.1 ms shorter waits before GPU execution. That pair had similar thermal states, achieved 29.05 versus 28.38 tok/s and the combined counter rose 1.05% with direct placement. Much of the pooled speed difference depends on trial 3, which spent only 3.26 ms waiting before GPU execution outside preceding GPU work or measured kernel intervals. Trial 4 spent 406.05 ms there with the same settings. Neither pairing reached the 80 tok/s target. The option stays off by default.

## Reusing the final expert layers from prefill

The last two ping-pong buffers at the end of prefill contain all 256 experts for each of the last two layers. The experimental `Q4H_RETAIN_EXPERT_TAIL` setting retains one or both buffers through verification instead of copying selected weights into the cache. It skips the associated demand and speculative reads. Build A binds the full buffers. Build B also supports `Q4H_RETAIN_EXPERT_VIEWS=1` to expose only the gate, up and down projections of the experts selected by the real router. Allocation still covers the complete layers. The ordinary cache remains the default.

The [eight launches](DUO_RETAINED_EXPERTS.csv) used the 17,847-token retrieval task, 4,160 MiB cache, MTP11, NAX verification and the one-layer wide predictor at cap eight. All produced the same 48 tokens, hash `32d08002dd963729`, with 42 of 46 proposals accepted. Trials 1 and 5 followed installation. Compare each later trial with the control on the same build. Both installations passed verification of all 15 h19p manifests, 216 entry points and 864 mode-2 fields.

First MB includes the draft and speculative reads in pass one. Trunk MB covers the entire response, excluding draft weights. Minimum free memory is sampled at verification boundaries before releasing the retained buffers. Raw task counters are scaled by 10⁻⁹.

| Trial | Build | Binding | Full layers | Thermal | Prefill tok/s | Cold tok/s | First MB | Trunk MB | First ms | Trunk read ms | Before GPU ms | Min free MiB | Raw decode | Raw total |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | A | full | 2 | nominal/fair/fair | 713.02 | 10.75 | 512.1 | 1171.8 | 567.2 | 616.9 | 2682.1 | 834.0 | 2.593 | 11.996 |
| 2 | A | cache | 0 | fair/fair/fair | 718.66 | 23.83 | 586.0 | 1339.3 | 404.4 | 439.4 | 744.4 | 1171.4 | 2.159 | 11.150 |
| 3 | A | full | 2 | fair/fair/fair | 697.28 | 15.73 | 512.5 | 1177.2 | 374.4 | 546.1 | 1521.2 | 835.8 | 2.046 | 10.951 |
| 4 | A | full | 1 | fair/serious/serious | 620.38 | 32.32 | 543.8 | 1237.2 | 412.1 | 356.5 | 175.0 | 1013.6 | 1.789 | 10.396 |
| 5 | B | views | 2 | fair/serious/serious | 604.11 | 7.95 | 515.4 | 1185.7 | 2685.8 | 543.3 | 4287.6 | 833.7 | 3.100 | 11.784 |
| 6 | B | cache | 0 | fair/serious/serious | 645.98 | 26.43 | 585.7 | 1335.2 | 412.4 | 406.5 | 591.8 | 1173.2 | 2.015 | 11.037 |
| 7 | B | views | 2 | fair/fair/serious | 670.17 | 13.36 | 517.1 | 1174.3 | 425.6 | 570.1 | 1948.4 | 829.0 | 2.297 | 11.225 |
| 8 | B | views | 1 | fair/fair/serious | 682.81 | 18.93 | 548.3 | 1233.9 | 420.3 | 481.3 | 1152.0 | 1004.4 | 2.183 | 10.961 |

Retaining both layers saved 162.2 MB on A and 160.9 MB on B. The combined seeded and retained expert buffers grew from 3,243.2 to 3,671.1 MiB. On B, free memory at the end of verification fell by 344 MiB and time waiting before GPU execution increased by 1,357 ms. Restricting the projections visible to Metal did not recover the cost. The raw decode counter rose 14.0% on B. The one-layer option saved about 102 MB on both builds but beat its control in only one of the two trials. Timing variation and thermal differences limit any inference about the cause.

To reproduce from `research/qwen4/expert_prefetch`, keep the control settings fixed and use separate logs. The full-buffer mode omits `--projection-views`. The verifier checks the actual retained layers and view counts.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
python3 benchmark.py wide local/base.log --mtp 11 --distance 1 --read-cap 8 --nax-verify --device "$DEVICE"
python3 benchmark.py wide local/full.log --mtp 11 --distance 1 --read-cap 8 --nax-verify --retain-tail 1 --device "$DEVICE"
python3 benchmark.py wide local/views.log --mtp 11 --distance 1 --read-cap 8 --nax-verify --retain-tail 2 --projection-views --device "$DEVICE"
```

## Overlapping demand reads with prediction

When the actual router selects an uncached expert, the control submits the shared expert and cache hits to Metal before resolving predictions and reading the remaining weights. The experimental reader starts this work as soon as the router pins its slots. While a worker checks the previous forecasts and fills the missing slots, the host prepares both GPU slices and ranks the next forecast. The host waits for the worker before submitting any GPU work that needs the new weights or reusing the prediction buffers.

Both paths use the same one-layer predictor at 0.55, up to eight reads and direct placement in vacant slots. The signed Release build uses a 32K context, 17,847 input tokens, ANE and NAX prefill with the Accelerate tail, eleven proposals, NAX verification, one ANE recurrent layer and GPU shared experts during decode. The Accelerate calls are observable. Their physical AMX execution is unconfirmed.

**Trunk ms** includes resolving earlier predictions, reading missing experts and copying staged weights. The concurrent reader includes queue delay and overlaps CPU work. **Exposed ms** is the synchronous trunk time for the control and the host wait plus any drain on all-hit layers for the concurrent reader. **Ready** means all three projections were complete at demand. The concurrent path measures that deadline earlier, just before enqueueing the worker. **Before GPU** counts blocking time before GPU execution in sampled waits. It does not identify the cause. Raw task counters are scaled by 10⁻⁹. See the [launch records](DUO_PARALLEL_DEMAND.csv) for the byte counts, verification passes and memory counters.

| Trial | Seed | Reader | Thermal | Entry page-ins | Prefill tok/s | Cold tok/s | Ready / useful / issued | Trunk ms | Exposed ms | Before GPU ms | CPU ms/token | Raw decode | Raw total |
| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 96 | Concurrent | nominal/fair/fair | 112,080 | 669.17 | 13.14 | 392/419/480 | 753.67 | 690.65 | 1811.82 | 25.419 | 2.221 | 11.468 |
| 2 | 96 | Control | fair/fair/fair | 112,167 | 717.42 | 16.66 | 382/418/480 | 536.44 | 536.44 | 1409.89 | 18.315 | 2.169 | 11.038 |
| 3 | 96 | Concurrent | fair/fair/fair | 1,837 | 648.06 | 17.35 | 383/415/480 | 517.82 | 477.88 | 1327.07 | 18.010 | 2.153 | 10.997 |
| 4 | 96 | Concurrent | fair/serious/serious | 1,865 | 659.41 | 26.79 | 408/417/481 | 428.66 | 377.07 | 381.89 | 25.439 | 1.393 | 9.984 |
| 5 | 96 | Control | fair/fair/serious | 113,559 | 659.46 | 27.37 | 377/418/484 | 398.75 | 398.75 | 544.79 | 16.678 | 1.995 | 10.555 |
| 6 | 72 | Control | fair/serious/serious | 2,105 | 634.00 | 36.96 | 471/498/566 | 387.85 | 387.85 | 46.52 | 16.338 | 1.819 | 9.692 |
| 7 | 72 | Concurrent | fair/fair/fair | 2,110 | 663.84 | 39.28 | 473/510/579 | 380.91 | 348.44 | 33.07 | 15.505 | 1.826 | 9.903 |
| 8 | 72 | Concurrent | fair/serious/serious | 752 | 632.55 | 8.44 | 486/508/578 | 557.28 | 492.80 | 3841.27 | 35.260 | 2.539 | 10.350 |
| 9 | 72 | Control | fair/serious/serious | 36,004 | 648.72 | 38.72 | 472/501/572 | 374.55 | 374.55 | 27.30 | 15.250 | 1.822 | 9.904 |

Trial 1 was the first launch after installation. Within each seed limit the next four launches ran control, concurrent, concurrent, control. All nine reproduced the same 48-token hash `32d08002dd963729`. Prefill produced token one. Each decode accepted 42 of 46 proposals, committing 12, 12, 8, 6 and 9 tokens in five passes. Each run used 4,500 prefill ANE calls, ten verification ANE calls and 996 NAX dense verification calls.

At seed 96, concurrent reads reduced exposed time by 58.57 and 21.68 ms. Pooled cold decode changed from 20.71 to 21.06 tok/s. Trial 3 finished decode 112.3 ms sooner than trial 2. In reverse order trial 4 took 37.7 ms longer than trial 5. The concurrent runs averaged 637 ms for the first pass, versus 409 ms for controls. Both controls had over 112,000 page-ins at prefill entry. Both concurrent runs had fewer than 2,000. The raw decode counter fell 14.85% on average, largely in trial 4, which also recorded zero idle wakeups during decode and spent more CPU time per token. This sample cannot establish an energy saving.

At seed 72, lowering the initial fill freed about 549 MiB before decode while keeping the full cache capacity available. The first pair improved from 36.96 to 39.28 tok/s. The identical concurrent configuration then fell to 8.44 tok/s. Between trials 7 and 8, useful reads changed from 510 to 508 and trunk MB rose 0.22%. Time blocked before GPU execution grew by 3,808 ms, accounting for 87% of the 4,372 ms increase in decode time. Decode decompressions rose from 181,240 to 247,692. Thermal state changed as well. These counters cannot separate the effects of VM activity, scheduling and device temperature.

The final control reached 38.72 tok/s. Including the slow repeat, pooled cold decode at seed 72 was 37.82 tok/s for the controls and 13.89 for the concurrent runs. The raw decode counter rose 19.90% and the combined counter rose 3.35%. Across both seed limits the four control launches averaged 424.40 ms of exposed reads and the four concurrent launches averaged 424.05 ms. The lower limit cost 265 MB more trunk reads per reply on average. Seed limits ran in separate blocks, so the change in device conditions also affects that comparison. Both options remain experimental. The fastest decode took 1,196.6 ms for 47 tokens. The 80 tok/s target allows 587.5 ms.

To reproduce from `research/qwen4/expert_prefetch`, run the following pair and repeat in reverse order with new log names. Then add `--seed-limit 72` to both commands for the lower fill. Keep the first launch after installation separate. To check a saved log, omit `--device` and keep the other flags. The verifier checks the seed limit, actual and reused bytes, read deadlines, Metal submissions, worker time and output hash.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
python3 benchmark.py wide local/serial.log --mtp 11 --distance 1 --read-cap 8 --nax-verify --vacant --device "$DEVICE"
python3 benchmark.py wide local/overlap.log --mtp 11 --distance 1 --read-cap 8 --nax-verify --vacant --parallel-demand --device "$DEVICE"
```

## One normalization per NAX attention tile

The [attention kernel](../m6_ane/q4_dense_kernels.metal) already calculates 64 scores at once. The control normalizes 32 at a time, updates the running maximum and sum twice, and multiplies both sets of probabilities by their respective values. The experimental path gives each SIMD lane two scores, masks both positions independently and shares one maximum, sum and rescaling step across the tile. The probability and value multiplication now reduces 64 keys at once. The query layout, the number of partitions and the final sigmoid gate are the same. No keys are skipped. Rounding can change because the path converts probabilities to half precision on a different scale.

### Paired Metal tests

The [Mac timings](DUO_NAX_NORM_MAC.csv) use identical synthetic inputs on each path. The test warms both pipelines and alternates their order six times. The table shows median GPU milliseconds per attention call. Verification includes the reduction of partial results. The new kernel ran faster in all 12 prefill pairs and 58 of 60 verification pairs. At ten rows the median times were 0.476 and 0.508 ms, respectively. The CSV includes every tested width from three to twelve.

| Stage | Prior tokens | Rows | 32-key ms | 64-key ms | Time saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill | 0 | 8,960 | 75.602 | 67.541 | 10.7% |
| Prefill | 8,960 | 8,887 | 202.954 | 186.941 | 7.9% |
| Verify | 17,847 | 7 | 0.517 | 0.381 | 26.3% |
| Verify | 17,847 | 9 | 0.669 | 0.475 | 29.0% |
| Verify | 17,847 | 11 | 0.733 | 0.528 | 28.0% |
| Verify | 17,847 | 12 | 0.540 | 0.491 | 9.1% |

Across the two full prefill passes, relative L2 error against the original kernel was 0.0000624 and 0.0000237. In 50 verification cases the largest absolute error for the new kernel was 0.0000183 against the serial Metal or double-precision reference. Tests include a large future logit, poisoned padding, output guards and partial tiles. Separate builds of each stage in the shader test reproduced the corresponding combined and control outputs bit for bit. These tests check the individual attention operation. Later model layers may amplify small differences.

To repeat on a Mac with NAX, run from `research/qwen4/m6_ane`. The executable compiles the embedded shader with the Metal runtime.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
xcrun clang++ -std=c++17 -O2 -fobjc-arc -framework Foundation -framework Metal test_qsa_split.mm -o /tmp/forge-attention
Q4H_TEST_NORM64_TIMING=1 /tmp/forge-attention
```

### Duo attention trials

The [individual launches](DUO_NAX_NORM.csv) used a single signed 0.1.3 build with 17,847 input tokens, a 32,768-token context and a 4,160 MiB expert cache. Each launch generated the first token during prefill and decoded 47 more from a cold expert cache seeded by prefill. The wide D1 scorer could request three reads per layer. Drafting used up to eleven proposals. Verification used NAX for wide dense projections, one ANE layer and GPU shared experts. The Accelerate KV tail ran 20 times for 550 token-layers. The counters do not identify the execution unit used by Accelerate.

The stage column names the part that used 64-key normalization. All other attention stages kept 32-key steps. Thermal states are samples at launch, after prefill and at exit. Entry page-ins are cumulative at prefill entry. GPU trunk time includes all prefill trunk kernels. The combined task energy counter is in billions of raw units for prefill and decode. It cannot establish a change in battery consumption.

| Trial | 64-key stage | Thermal | Entry page-ins | Prefill tok/s | GPU trunk ms | Cold tok/s | Commits per pass | Total counter (10⁹) |
| ---: | --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| 1 | Both | nominal/fair/fair | 112,084 | 663.62 | 12,283 | 14.20 | 12 12 8 6 3 6 | 11.664 |
| 2 | Neither | fair/fair/fair | 36,090 | 717.67 | 12,380 | 26.13 | 12 12 8 6 9 | 10.821 |
| 3 | Decode | fair/serious/serious | 17,128 | 592.79 | 15,335 | 11.74 | 12 12 8 6 9 | 10.988 |
| 4 | Prefill | fair/fair/fair | 752 | 735.47 | 11,971 | 41.70 | 12 12 8 6 9 | 10.420 |
| 5 | Both | fair/fair/fair | 700 | 744.44 | 11,867 | 38.41 | 12 12 8 7 8 | 10.323 |
| 6 | Neither | fair/fair/fair | 666 | 728.31 | 12,320 | 45.59 | 12 12 8 6 9 | 10.242 |
| 7 | Decode | fair/fair/fair | 2,045 | 737.03 | 12,174 | 45.59 | 12 12 8 6 9 | 10.318 |

Trial 1 was the first launch after installation. Trial 3 reached serious thermal state. Even with the same settings, trials 2 and 6 spent 583 and 25 ms respectively waiting before GPU execution during decode. Compare trials 4–7 as a group because they cover all four settings at fair thermal state with fewer entry page-ins. There is only one launch per setting in that group, and prefill changed in a fixed order.

- **Prefill.** Trials 4 and 5 averaged 11,919 ms of trunk GPU time versus 12,247 ms in trials 6 and 7. Pooled prefill speed rose from 732.64 to 739.93 tok/s. The raw prefill counter rose 1.12%. The wall-time difference is comparable to the variation between runs using identical prefill settings.
- **Decode.** Trials 6 and 7 had the same verified widths, commits and 1,030.9 ms of decode time. The 64-key kernel reduced measured GPU trunk time per pass from 27.72 to 23.97 ms. Across the reply, trunk reads took 9.65 ms longer and waits before GPU execution took 9.82 ms longer. The raw decode counter fell 1.62% while the combined counter rose 0.74%. These small changes in one pair do not establish an energy benefit. Trial 5 changed the last two verification batches relative to trial 4.
- **Output.** The 48-token hash was `32d08002dd963729` throughout. Prefill changed the score of token 760 from 22.4812 to 22.9399 and token 27775 from 17.7458 to 18.5892. The seeded cache changed from 3,243.2 to 3,258.4 MiB. A matching answer on one prompt leaves quality on other tasks open. Keep the new kernel opt-in and the attention mode fixed when [training expert predictors](../expert_prefetch/TRAINING.md#keep-cache-and-scheduling-changes-separate).

To repeat, run from `research/qwen4/expert_prefetch`. Set `MASK` to 0 for the control, 1 for prefill, 2 for verification or 3 for both. Use a fresh log for each launch. Let the phone cool between launches and reverse the order for a second set. Omit `--device` to validate an existing log. The validator checks the requested stage against the number of calls and rows processed.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
MASK=1
python3 benchmark.py wide "local/attention-${MASK}-a.log" --mtp 11 --nax-verify --distance 1 --read-cap 3 --norm64 "$MASK" --device "$DEVICE"
```

## Choosing draft experts by router weight

A [fixed read limit](#limiting-draft-expert-reads) can exclude a highly ranked expert when several strong candidates are missing. The alternative sets a limit on the **fraction of the original top-eight router weight** that the draft model can replace on each neural proposal.

The [draft router](../m6_ane/q4_metal4_full.inc.mm) keeps the winner and all cache hits. It considers uncached experts from lowest weight up, stopping before their cumulative weight would exceed the limit or there would be too few distinct cached replacements. It fills the empty positions with the highest-scoring cached experts outside the original eight and recomputes the softmax over the chosen eight. An unchanged selection keeps the original GPU weights. The first cold proposal loads all eight. Only the draft layer uses substitutions. All 40 verifier layers keep their ordinary routing and the target scores the full vocabulary.

The limit bounds the omitted weight in one proposal. It gives no guarantee about changes to hidden states, later draft predictions or acceptance. A skipped expert can be requested again on the next token. The `cold` counter counts misses against the cache at that step, so `cold - fetched` counts substitutions. Compare actual reads across launches to calculate traffic saved.

The [native test](../m6_ane/test_mtp_experts.mm) exercises all 256 hit patterns for eight original experts at each integer limit from 1% to 50%, including exact threshold ties. It checks the winner, hits, strongest remaining misses, distinct replacements, normalized weights, cold fill and invalid inputs. Another 2,048 successive decisions check the selected experts against an evicting cache with 128 slots.

### Measuring draft weight limits on Duo

The [launch records](DUO_DRAFT_MASS.csv) use one signed 0.1.3 build with the 17,847-token retrieval prompt, 32K context, 4,160 MiB expert cache and the ordinary 96-slot prefill limit. Prefill used 30 ANE GDN layers, ANE shared experts, NAX and 20 Accelerate projections over 550 token-layers. Decode used a single ANE recurrent layer, GPU shared experts, MTP11, dense NAX above eight rows and the wide D1 predictor with three early reads per layer. All attention used the original 32-key normalization. All h19p manifests used bonded mode 2.

Full uses the original draft router. The limit applies separately to each neural draft. History copies skip the draft model. Draft reads count whole experts, each with three projections totaling 1,769,472 bytes. Before GPU counts host time waiting before GPU execution in timed-out buffers. Thermal samples are taken at launch, after prefill and after decode. Raw counters are in billions of task counter units. Trial 1 was the first launch after installation.

| Trial | Limit | Thermal | Prefill tok/s | Cold tok/s | Draft reads | Draft MB | Draft ms | Passes | Before GPU ms | Raw decode | Raw total |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 15% | nominal/fair/fair | 654.15 | 16.43 | 104 | 184.0 | 167.52 | 5 | 1256.56 | 1.952 | 11.612 |
| 2 | Full | fair/fair/fair | 711.70 | 26.75 | 128 | 226.5 | 174.98 | 5 | 524.52 | 2.010 | 10.833 |
| 3 | 25% | fair/fair/fair | 721.53 | 30.30 | 83 | 146.9 | 142.33 | 5 | 429.68 | 2.016 | 10.340 |
| 4 | 35% | fair/fair/fair | 703.62 | 39.50 | 73 | 129.2 | 151.75 | 5 | 45.46 | 1.801 | 10.283 |
| 5 | Full | fair/fair/fair | 726.05 | 34.66 | 128 | 226.5 | 173.23 | 5 | 201.54 | 1.929 | 10.367 |
| 6 | 35% | fair/fair/fair | 699.06 | 39.18 | 73 | 129.2 | 152.41 | 5 | 43.81 | 1.805 | 10.150 |
| 7 | Full | fair/fair/fair | 725.82 | 38.14 | 128 | 226.5 | 166.59 | 5 | 148.82 | 2.039 | 10.701 |
| 8 | 25% | fair/fair/fair | 729.56 | 40.82 | 83 | 146.9 | 136.8 | 5 | 124.63 | 2.016 | 10.845 |

All eight launches matched the 48-token reference hash `32d08002dd963729` and committed 47 timed decode tokens in five passes. The controls and the 15% trial committed 12, 12, 8, 6 and 9. The 25% and 35% trials committed 12, 12, 8, 7 and 8. Both retained 42 of 45 proposals including six history copies. The controls retained 42 of 46. One fewer neural call accounts for part of the time saved.

**25% limit.** Compare 2 with 3 and 7 with 8. Both pairs ran in control-first order. The router made 76 substitutions in each experimental launch. Actual draft reads fell by 45 experts, from 128 to 83. Draft time fell by 32.65 and 29.79 ms. Trunk traffic rose by 14.5 MB on average, leaving a 4.2% reduction in total logical decode traffic. Pooled cold speed rose from 31.45 to 34.78 tok/s. The second pair reached 38.14 and 40.82 tok/s. Waits before GPU execution also fell by 94.84 and 24.19 ms. These runs cannot isolate the cause of the entire speed difference. The combined task counter fell in the first pair and rose 1.34% in the second.

**35% limit.** Trials 4 and 6 each loaded 73 draft experts. Compared with controls 5 and 7, draft bytes fell 43.0% and total logical decode bytes fell 5.1%. Average drafting time fell 17.83 ms. Pooled cold decode rose from 36.32 to 39.34 tok/s, while time blocked before GPU execution fell 131 ms, more than the 99 ms saved on the reply's decode. CPU time per token rose 16.1%. The raw decode counter fell 9.1% and the combined counter fell 3.0%. Prefill took 863 ms longer on average, although the draft router does not run until decode. The complete response took 763 ms longer on average. These counters cannot establish battery savings.

**Why keep the nine-row NAX threshold?** The 25% and 35% runs ended with an eight-row verification batch. In a separate Mac test with synthetic Q5_K weights for all 248,320 vocabulary rows, forcing the 16-row NAX tile took 3.71 ms at eight queries versus 3.12 ms with the standard MMA path. At nine queries it took 3.72 versus 5.86 ms. The [projection test](../m6_ane/test_verify_dense.mm) was temporarily extended to force the kernel on smaller batches. This was a Mac measurement. On Duo the 35% trials already spent 9.35 and 9.63 ms on the second 12-row head, compared with 7.42 and 7.09 ms in their controls. The final batch width cannot explain those earlier differences.

**Next comparison.** Keep 25% experimental. Repeat in reversed order on independent prompts and check how often a changed proposal adds a verification pass. Trial 8 took 1,151.5 ms to decode. The 80 tok/s target allows 587.5 ms. Even eliminating all 136.8 ms of draft work would leave 427.2 ms to recover from the rest of this run, assuming identical verification work.

From `research/qwen4/expert_prefetch`, run each command separately on a cool phone with verified bonded mode 2 assets. Use fresh filenames for repeats. Omit `--device` to verify an existing log. The optional `--draft-drop-pct` sets `Q4H_MTP_DROP_PCT` from 1 to 50. It requires an unseeded draft cache and excludes the fixed miss cap and resident draft weights. The checker reconciles original cold routes, substitutions, actual reads, peak and cumulative omitted mass, history copies and proposal counts.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
python3 benchmark.py wide local/full-a.log --mtp 11 --nax-verify --distance 1 --read-cap 3 --device "$DEVICE"
python3 benchmark.py wide local/weight25-a.log --mtp 11 --nax-verify --distance 1 --read-cap 3 --draft-drop-pct 25 --device "$DEVICE"
```

## Redistributing cache slots across layers

Layers 0, 14 and 39 touched the most distinct experts on the six training prompts. Across the first 48 verification rows available per trace, including rejected drafts, their means were 121.2, 107.2 and 100.2 experts. The original allocator already gave these layers the three largest weights. Their capacities were 137, 127 and 129. Initial admission was still limited to 96 per layer.

The experimental layout sets a common capacity for these three layers and takes slots from the other layers in turns. Every layer retains at least 96 slots to pin twelve rows of eight experts. The allocator returns smaller slots when they fit and rounds the complete slab up to 16 KiB. The byte budget stays at 4,160 MiB. Initial admission on the three selected layers can now use every candidate ranked in the top 16 over the final 40 prompt rows, up to capacity. The matching passage can rerank candidates on layer 0. The ordinary seed limit applies to the remaining 37 layers. The experiment changes both allocation and admission.

The [eight launches](DUO_DIVERSE_CACHE.csv) used the same signed 0.1.3 build, 17,847-token retrieval, 32K context, draft weight limit of 25%, MTP11, three wide D1 reads, standard attention and dense NAX for verification batches above eight rows. Prefill used 30 ANE recurrent layers, ANE shared experts, NAX and 20 Accelerate tail projections over 550 token-layers. Decode used one ANE recurrent layer and GPU shared experts. The 15 installed h19p manifests covered 216 entry points with bonded mode 2. The Accelerate counters record API calls and cannot identify the physical execution unit.

Base uses the original layout. The second number is the ordinary seed limit. Trunk MB includes unused predictions. Read ms measures foreground trunk reads. Before GPU measures host wait before execution in timed-out buffers. Raw task counters are in billions of counter units. Thermal samples cover launch, end of prefill and end of decode. Trial 1 was the first launch after installation.

| Trial | Slots / seed | Thermal | Seed MiB | Prefill tok/s | Cold tok/s | Misses | Trunk MB | Read ms | Before GPU ms | Raw decode | Raw total |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 160 / 84 | nominal/fair/fair | 3235.2 | 678.12 | 16.28 | 1301 | 1299.3 | 735.53 | 1275.76 | 2.225 | 11.341 |
| 2 | Base / 96 | fair/fair/fair | 3243.2 | 718.44 | 37.85 | 1348 | 1342.6 | 414.23 | 164.40 | 2.019 | 10.652 |
| 3 | 160 / 96 | fair/fair/fair | 3353.2 | 714.69 | 45.19 | 1271 | 1276.9 | 339.85 | 45.85 | 1.966 | 10.328 |
| 4 | 160 / 84 | fair/fair/fair | 3235.2 | 701.71 | 29.21 | 1304 | 1299.5 | 466.24 | 415.85 | 1.931 | 10.711 |
| 5 | 192 / 96 | fair/fair/fair | 3352.4 | 673.76 | 21.22 | 1277 | 1294.8 | 578.17 | 731.94 | 1.624 | 10.588 |
| 6 | 160 / 96 | fair/fair/fair | 3353.2 | 723.93 | 47.69 | 1266 | 1273.5 | 335.27 | 38.09 | 1.983 | 10.751 |
| 7 | Base / 96 | nominal/fair/fair | 3243.2 | 644.51 | 14.01 | 1344 | 1343.8 | 892.06 | 1393.93 | 2.069 | 11.287 |
| 8 | Base / 96 | fair/fair/fair | 3243.2 | 713.79 | 21.62 | 1339 | 1333.2 | 583.97 | 787.93 | 2.118 | 10.896 |

All eight runs returned the reference hash `32d08002dd963729`. They evaluated batches of 12, 12, 11, 7 and 8 rows and committed 12, 12, 8, 7 and 8 tokens. Each fetched 83 draft experts (146.87 MB). The first token came from prefill.

**At 160 slots with a seed limit of 96**, layers 0, 14 and 39 admitted 160, 160 and 155 experts. Initial fill grew by 110 MiB at the same cache capacity. Compare trials 2 and 8 against 3 and 6, all sampled at fair throughout. Misses fell from 1,343.5 to 1,268.5 per reply. Average trunk reads fell 62.7 MB (4.69%), including 60.0 MB less demand traffic. First-pass reads fell 27.6 MB. The number of useful predictions stayed close, with 305 and 308 in the controls versus 305 and 306 in the experiments. This improvement came from changing the cache with a fixed predictor.

**Timing and energy.** Trials 3 and 6 decoded at a pooled 46.41 tok/s. The fair-state controls reached 37.85 and 21.62. Trial 7, a reverse-order control that started nominal, reached 14.01 with 1,394 ms waiting before GPU execution. Trial 8 repeated the control. Even among fair launches, the average wait before GPU execution fell by 434 ms out of 695 ms saved on decode. The comparison cannot establish how much of the speed difference will persist. Relative to trials 2 and 8, CPU time per decoded token fell 10.8%, the raw decode counter fell 4.5% and the combined counter fell 2.2%. These are task counters. Battery savings remain unverified.

**Other layouts.** Lowering the ordinary limit to 84 brought the initial fill within 8 MiB of the control and still reduced trunk reads. Both launches saw longer GPU waits. Raising the capacity to 192 admitted only 181, 169 and 155 experts, deferred a tail fill and produced more trunk reads than 160. Keep this experiment opt-in. Repeat 160 on fresh prompts, with warm turns and a lower-wait control. Trial 6 took 985.5 ms, still 398.0 ms over the 587.5 ms allowance for 47 timed tokens at 80 tok/s.

From `research/qwen4/expert_prefetch`, run separately on a cool phone with verified mode 2 assets. Use fresh log names and omit `--device` for offline verification. The checker verifies the layout, initial fills, output, drafts and launch settings. Use `--require-target` to check both throughput goals.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
python3 benchmark.py wide local/base-a.log --mtp 11 --nax-verify --distance 1 --read-cap 3 --draft-drop-pct 25 --diverse-slots 0 --seed-limit 96 --device "$DEVICE"
python3 benchmark.py wide local/diverse160-a.log --mtp 11 --nax-verify --distance 1 --read-cap 3 --draft-drop-pct 25 --diverse-slots 160 --seed-limit 96 --device "$DEVICE"
```

## Repeating the 160-slot experiment

Three [additional launches](DUO_DIVERSE_READS.csv) used the same installed Release binary and 160-slot configuration as trials 3 and 6 above. All reproduced the same reference hash, 42 accepted drafts and five passes. The first two enabled concurrent demand reads and direct placement into vacant slots together. To reproduce, add `--parallel-demand --vacant` to the 160-slot command and select the listed `--read-cap`. The last launch repeated the original command. All three ended at fair thermal pressure.

| Trial | Reader | Cap | Ready / useful / issued | Avoided copies MB | Demand MB | Exposed read ms | Before GPU ms | Prefill tok/s | Cold tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Concurrent and vacant | 8 | 371 / 412 / 481 | 248.9 | 831.6 | 539.93 | 945.77 | 697.96 | 19.84 |
| 2 | Concurrent and vacant | 3 | 302 / 308 / 358 | 178.3 | 929.4 | 485.98 | 2,497.97 | 697.38 | 12.18 |
| 3 | Original | 3 | 295 / 301 / 352 | 0 | 928.6 | 549.86 | 785.34 | 725.97 | 22.29 |

The higher cap saved 97.8 MB of demand reads against trial 2, while unused prediction traffic rose from 48.2 to 67.4 MB. Exposed time counts worker waits and drains for the concurrent path and synchronous trunk read time for the original. Both concurrent trials had longer waits before GPU execution. With one trial per setting the timings cannot separate scheduler effects from run variability. Keep these options experimental.

**Why the repeat matters.** The same settings produced 985.5 ms of decode in the earlier trial 6 and 2,108.9 ms in the new trial 3. Pre-GPU waits rose 747.25 ms and foreground trunk read time rose 214.59 ms. The new run requested 1.54 MB fewer foreground bytes and recorded 2,498 fewer decompressions. Neither the requested volume nor the decompression count explains the slowdown. The wait samples do not identify the system component responsible.

**Distance to 80 tok/s.** Run `python3 summarize_duo_progress.py` from this directory to check [the launch tables](summarize_duo_progress.py). The December 12 snapshot contains 75 distinct five-pass MTP11 launches with a single ANE recurrent layer, dense NAX verification, GPU shared experts, per-pass timing and the reference hash. These include different builds and experiments. Of 44 launches at fair throughout, 34 reached 700 prefill tok/s. None reached 80 cold tok/s.

The fastest decode needs to fall from 985.5 to 587.5 ms. Subtracting all 335.27 ms of foreground trunk reads and 38.09 ms of measured pre-GPU waits would still leave 612.14 ms. Across all 75 launches, the smallest such remainder was 594.08 ms. This calculation holds the other intervals fixed. It describes a timing budget, with no guarantee that either interval can be removed. The next optimization also needs to reduce drafting or verification work.

## Combining GPU submissions during wide verification

The [new launches](DUO_WIDE_CHAIN.csv) test whether reducing Metal submissions shortens the wait before GPU execution. The 75-launch snapshot above predates these tests. Run `python3 summarize_duo_progress.py` for totals including them.

Each verification pass runs one recurrent layer on ANE and the remaining 39 layers on GPU. With `--gpu-chain`, the final expert work of layers 1 through 38 shares a command buffer with the next layer. Layer 0 finishes at the ANE boundary and layer 39 finishes before the output head. The five passes combine 190 submissions. Cache misses still require a separate buffer for work that can start immediately. GPU timing now includes the combined work under the following layer, so compare total time across schedules.

With `--parallel-demand`, a worker reads missing experts. With both options enabled, the host encodes the next layer before joining the worker. It consumes the current prediction before reusing the forecast buffer. The next layer runs only after the reads finish and the host commits the buffer. Encoding time measures how long the host spent preparing work. Only part of that time may overlap reads.

All five runs on the same 0.1.3 build stayed at fair thermal pressure at each sample. Trial 1 was the first launch after installation. Each used the same 17,847-token input, 32K context, 4,160 MiB cache, 160-slot layout, ordinary seed limit of 96, three D1 reads and 25% draft weight limit. Each returned `32d08002dd963729`, accepting 42 of 45 draft tokens. Read wait counts synchronous trunk reads or worker waits and drains. Raw decode counters are in billions of task counter units.

| Trial | Submissions | Reads | Buffers | Layers prepared early | Read wait ms | Before GPU ms | Prefill tok/s | Cold tok/s | Raw decode |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Combined | Concurrent | 407 | 177 | 403.15 | 417.70 | 457.92 | 27.29 | 1.827 |
| 2 | Separate | Synchronous | 597 | 0 | 507.43 | 1,134.82 | 714.01 | 19.46 | 2.189 |
| 3 | Combined | Synchronous | 408 | 0 | 499.04 | 1,505.33 | 670.23 | 16.29 | 2.261 |
| 4 | Combined | Concurrent | 409 | 179 | 307.73 | 36.21 | 719.54 | 46.57 | 1.950 |
| 5 | Separate | Concurrent | 597 | 0 | 386.90 | 573.17 | 710.33 | 26.94 | 1.989 |

**Keep the change experimental.** Combining submissions was slower in the synchronous pair and faster in the concurrent pair. In trials 4 and 5, 537 ms of the 735 ms difference appeared before GPU execution. Encoding 179 layers early took 3.57 ms in total. Trial 4 still took 23.7 ms longer than the earlier [160-slot trial 6](DUO_DIVERSE_CACHE.csv) with a similar wait before GPU execution (38.09 ms). Neither speed nor energy gains are established.

**Updated totals.** Across 80 five-pass launches, 37 of the 49 that stayed at fair reached 700 prefill tok/s. None reached 80 cold. The 27 launches with under 50 ms of sampled waits before GPU execution had a median 44.26 cold tok/s. The 35 with at least 500 ms had a median 19.46. Median trunk misses were 1,331 and 1,327, decompressions were 215,432 and 217,191, and head times were 45 and 42 ms. The wait contributes directly to elapsed time. Grouping by that interval cannot identify its cause.

From `research/qwen4/expert_prefetch`, use the installed Release build and verified mode 2 assets. Omit either or both final scheduling flags to reproduce the controls. Use a fresh log for each launch.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
python3 benchmark.py wide local/chain-a.log --mtp 11 --nax-verify --distance 1 --read-cap 3 --draft-drop-pct 25 --diverse-slots 160 --seed-limit 96 --gpu-chain --parallel-demand --device "$DEVICE"
```

## Warming predicted cache hits on CPU

The [Duo trials](DUO_SEED_LOOKAHEAD.csv) test whether the host can help Metal by reading a byte on each page of a likely cache hit. The existing one-layer prediction provides scores for all experts, including the ones already in the cache. For each unused prefill expert, take its largest margin over the eighth score in any row. Select up to the configured limit with margin at least 0.125. Two workers split the selected slots. The host waits for them before the next layer can evict any slot. A wrong prediction costs CPU time and memory traffic. It leaves expert weights and cache membership unchanged.

The new counter records useful predictions and how many finished before the real router returned. It measures the total size of the slots covered. Only a byte per page is explicitly read. A slot can span many pages and some may already be resident. Worker time measures elapsed time until both workers finish each batch. It overlaps current-layer work, including demand reads. CPU time per token measures process time across all threads.

The first five runs use a 32,768-row draft prefix, a 160-slot layout, 96 ordinary seed slots, three D1 read predictions per layer, concurrent demand reads, separate Metal submissions, MTP11, dense NAX verification and a 25% draft weight limit. The five passes committed 12, 12, 8, 7 and 8 tokens after the first token from prefill. All passed the full answer hash on the same Release binary. The 15 installed h19p manifests covered 216 entry points and 864 bonded mode 2 fields.

| Trial | Cap | Ready / useful / predicted | Warm join ms | Before GPU ms | Final compressed MiB | CPU ms/token | Prefill tok/s | Cold tok/s | Raw decode × 10⁻⁹ |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 12 | 938 / 970 / 1,033 | 91.855 | 865.49 | 2,200.7 | 32.953 | 690.41 | 17.14 | 2.461 |
| 2 | 0 | — | 0 | 40.17 | 3,092.8 | 14.300 | 721.57 | 47.61 | 2.019 |
| 3 | 4 | 516 / 516 / 542 | 0.012 | 44.90 | 2,634.6 | 19.968 | 725.84 | 46.70 | 2.094 |
| 4 | 12 | 976 / 976 / 1,042 | 0.007 | 71.18 | 2,155.4 | 26.964 | 722.58 | 42.74 | 2.081 |
| 5 | 0 | — | 0 | 60.98 | 3,098.1 | 17.253 | 646.36 | 40.55 | 1.769 |

**Decision.** Keep page warming off. Trials 2–4 stayed at fair thermal pressure. Compared with trial 2, CPU time per decoded token increased by 39.6% and 88.6% at caps 4 and 12. Both had a higher raw decode energy counter. The combined counters fell by 1.3% and 2.5% due to lower prefill readings. Warming starts after prefill and cannot explain those reductions. Battery savings remain unverified.

**Memory and timing.** Trial 4 ended with 937.4 MiB less compressed memory than trial 2 but recorded 224,779 decode decompressions against 223,752. Warming shifts when and where pages are accessed. Worker wait for demand reads fell from 301.60 to 202.78 ms, while total time for those reads rose from 337.36 to 353.82 ms. More work overlapped those reads, yet the answer took 112.4 ms longer. Trial 1 followed installation, starting nominal and ending fair. The final control started fair and ended serious. The two controls span 40.55 to 47.61 tok/s, so these data cannot isolate a small throughput effect.

To reproduce, run the following from `research/qwen4/expert_prefetch` with verified mode 2 assets. The cap defaults to zero. Use a new log per launch and omit `--device` to verify an existing log.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
python3 benchmark.py wide local/warm4.log --mtp 11 --nax-verify --distance 1 --read-cap 3 --draft-drop-pct 25 --diverse-slots 160 --seed-limit 96 --parallel-demand --seed-lookahead 4 --device "$DEVICE"
```

## Keeping word spacing and punctuation in a smaller draft head

The [same series of launches](DUO_SEED_LOOKAHEAD.csv) also compares draft vocabularies with page warming off. The 16,384-row prefix alone lost two accepted drafts relative to the 32,768-row prefix. It took seven passes to verify the answer, including two that each emitted only one token. The 73,728-row prefix kept the five passes but took an additional 25.68 ms to draft in trial 7 compared with trial 2.

Inspecting a prior trace of the same retrieval task identified two gaps. A piece at the start of a word in the prompt appeared after markup in the answer, losing its leading space. A merged Markdown delimiter fell outside the 2,048 punctuation rows. These observations informed the experiment. The code does not use a known answer, fixed token IDs or prompt-specific substitutions.

With `Q4H_DRAFT_FORMS=1` and a 16,384-row prefix, the host gathers the exact prompt pieces first. It looks up alternate forms with or without a leading space for up to 256 more entries within the existing 2,048 prompt slots. Short punctuation may use the remaining slots in the shared 4,096-row budget. The extra rows still come from the original Q5_K matrix. Their maximum size stays at 5.5 MiB. The compact head proposes tokens and the target checks the full vocabulary of 248,320 rows. A Metal test checked the token ID and the alternate row's logit against the original matrix.

**Duo trials.** A and B are successive signed 0.1.3 (1) builds. B adds the alternate forms option. Each launch reproduced all 48 tokens with hash `32d08002dd963729`, including the first token produced by prefill. Trials 5 and 8 ended at serious thermal pressure. Trial 8 was the first after installing B. Trial 11 reached serious pressure during prefill. The other rows below stayed at fair pressure throughout.

| Trial | Build | Prefix | Alternate forms | MiB/proposal | Accepted | Passes | Draft ms | Prefill tok/s | Cold tok/s | Before GPU ms | Raw decode × 10⁻⁹ |
| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | A | 32,768 | No | 38.396 | 42/45 | 5 | 136.75 | 721.57 | 47.61 | 40.17 | 2.019 |
| 5 | A | 32,768 | No | 38.396 | 42/45 | 5 | 152.97 | 646.36 | 40.55 | 60.98 | 1.769 |
| 6 | A | 16,384 | No | 20.816 | 40/45 | 7 | 141.75 | 723.68 | 42.22 | 43.29 | 2.115 |
| 7 | A | 73,728 | No | 81.849 | 42/45 | 5 | 162.43 | 723.54 | 43.07 | 42.56 | 1.874 |
| 8 | B | 16,384 | Yes | 21.189 | 42/45 | 5 | 137.83 | 670.15 | 26.83 | 462.22 | 2.022 |
| 9 | B | 16,384 | Yes | 21.189 | 42/45 | 5 | 129.10 | 715.72 | 46.61 | 40.78 | 1.940 |
| 10 | B | 32,768 | No | 38.396 | 42/45 | 5 | 142.74 | 721.40 | 43.75 | 42.73 | 1.830 |
| 11 | B | 32,768 | No | 38.396 | 42/45 | 5 | 154.67 | 663.73 | 40.05 | 60.91 | 1.766 |
| 12 | B | 16,384 | Yes | 21.189 | 42/45 | 5 | 148.23 | 678.21 | 39.05 | 73.01 | 1.505 |

**Matched runs on B.** Trials 9–12 compared the smaller head, the standard head twice, then the smaller head again. Each used 39 neural proposals and six history matches. The smaller head used 16,384 prefix rows, 49 exact prompt tokens, 53 alternate forms and 2,273 punctuation tokens. All five proposals from the extra rows passed verification. The projection spans 21.189 instead of 38.396 MiB, a 44.8% reduction or about 671 MiB less weight data scored across 39 proposals. This measures matrix sizes. Logical expert reads remained around 30.4 MB per decoded token.

**Timing.** In the fair pair, trial 9 saved 13.64 ms of drafting and 50.76 ms of Metal waits versus trial 10. Cold decode reached 46.61 versus 43.75 tok/s. In reverse order, trial 12 saved 6.44 ms of drafting but added 31.68 ms of Metal waits versus trial 11. Cold decode fell from 40.05 to 39.05 tok/s. Pooling 94 timed tokens per setting gives 41.82 tok/s for the standard head and 42.50 for the smaller one. The mean saving of 10.04 ms in drafting is small compared with the 398 ms gap to 80 tok/s on the fastest prior launch.

**Decision.** Keep the smaller head opt-in. The mean raw decode energy counter fell 4.22% across the two pairs, but it rose 5.97% in the fair pair. The combined counter rose 0.32% on average and CPU time per decoded token rose 3.48%. This comparison on one development prompt does not establish a battery benefit or reliable speedup on other prompts.

From `research/qwen4/expert_prefetch`, run one test at a time on a cool phone with verified mode 2 assets. For the ordinary controls remove `--draft-forms` and choose the prefix. For offline checking omit `--device`.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
python3 benchmark.py wide local/forms-a.log --mtp 11 --nax-verify --distance 1 --read-cap 3 --draft-drop-pct 25 --diverse-slots 160 --seed-limit 96 --parallel-demand --draft-prefix 16384 --draft-forms --device "$DEVICE"
```

## FP16 lookup tables for routed experts

The Metal shaders normally look up unsigned magnitudes in small byte tables, convert them to half precision and apply the signs from the weight block. With `Q4H_MOE_FP_GRID=1` the shader compiler converts the tables once. The five tables contain 17 KiB of magnitudes in bytes or 34 KiB in FP16. The original quantized weights, file reads per expert, scales, activation math and cache layout stay the same. The expanded tables apply to IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S, covering 108 of the 123 gate, up and down projections across the 40 main layers and the draft layer.

**Correctness checks.** The M6 tested each of the 2,560 table entries against all 256 sign patterns. Grouped decode at six, eight and twelve rows matched the independent eight-route kernel with byte tables. Packed prefill matched the original NAX path for six lengths from 2,048 through 8,193 rows. From `research/qwen4/m6_ane`, run the following on a Metal 4 Mac.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
work=$(mktemp -d)
for t in test_moe_decode test_moe_packed; do
    xcrun clang++ -std=c++17 -O2 -fobjc-arc -framework Foundation -framework Metal -framework Accelerate "$t.mm" -o "$work/$t" || exit 1
    TEST_MOE_FP_GRID=1 "$work/$t" || exit 1
done
TEST_MOE_FP_GRID=1 TEST_EIGHT_ROWS=1 "$work/test_moe_decode"
TEST_MOE_FP_GRID=1 TEST_TWELVE_ROWS=1 "$work/test_moe_decode"
```

**Duo measurements.** The [six launches](DUO_IQ_GRID.csv) used 17,847 prompt tokens and checked the complete 48-token output hash `32d08002dd963729`. Each accepted 42 of 45 proposals and committed 12, 12, 8, 7 and 8 timed tokens. The 15 h19p manifests on each installation covered 216 entry points in bonded mode 2. Trials 1 and 2 were the first launch after installing each signed 0.1.3 (1) build. A covered only IQ2_S and the two IQ3 formats. B also supports IQ2_XXS and IQ2_XS. A zero count means the byte tables were active. Thermal samples cover launch, end of prefill and end of decode.

| Trial | Build | FP16 projections | Thermal | Prefill tok/s | Cold tok/s | Prefill expert GPU ms | Decode expert GPU ms | Before GPU ms | CPU ms/token | Raw decode × 10⁻⁹ |
| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | A | 47 | nominal/fair/fair | 666.40 | 9.25 | 10345 | 314.10 | 3288.26 | 27.803 | 2.631 |
| 2 | B | 0 | fair/fair/fair | 708.59 | 28.16 | 10336 | 175.70 | 534.34 | 15.694 | 2.043 |
| 3 | B | 108 | fair/fair/fair | 714.32 | 42.94 | 10247 | 172.95 | 44.12 | 15.732 | 1.790 |
| 4 | B | 0 | fair/fair/fair | 718.49 | 35.79 | 10228 | 189.75 | 176.22 | 16.535 | 1.789 |
| 5 | B | 0 | fair/fair/fair | 671.54 | 42.70 | 10764 | 190.70 | 47.46 | 15.885 | 1.804 |
| 6 | B | 108 | fair/fair/fair | 706.94 | 37.75 | 10271 | 220.75 | 75.41 | 18.175 | 1.820 |

**Comparison.** Trials 3–6 used the same binary and reversed the order in the second pair. With FP16 tables the first pair saved 218.6 ms of decode. The sampled waits before GPU execution fell by 132.10 ms and foreground read waits by 59.84 ms. The second pair took 144.2 ms longer. Decode expert GPU time fell 8.85% in the first pair and rose 15.76% in the second. This timer includes shared experts and both routed submissions. During prefill the corresponding routed GPU time averaged 10,496 ms in the controls and 10,259 ms with FP16. The other prefill GPU work also ran 1.77% faster on average.

**Decision.** Keep this opt-in. Pooling tokens over elapsed time gives 694.22 versus 710.61 tok/s prefill and 38.94 versus 40.18 tok/s cold decode. With the expanded tables CPU time per decoded token rose 4.59%. The mean raw decode energy counter rose 0.48% and the combined counter rose 0.82%. Neither pair demonstrates battery savings. Both FP16 runs passed the prefill target and missed 80 tok/s cold decode.

Run from `research/qwen4/expert_prefetch` with verified mode 2 assets. Omit `--fp-grid` for the control and use a fresh log for each launch. Omit `--device` to verify a saved log. The explicit FP16 check rejects the earlier partial build.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
python3 benchmark.py wide local/grid-a.log --mtp 11 --nax-verify --distance 1 --read-cap 3 --draft-drop-pct 25 --diverse-slots 160 --seed-limit 96 --parallel-demand --fp-grid --device "$DEVICE"
```

## Adapting speculative reads to the time before demand

**Question.** With eight possible reads one layer ahead, can we avoid reading experts too late to help? The control keeps the wide predictor's original 0.55 cutoff and a fixed cap of eight. Window 55 reduces the cap using feedback. Window 40 also admits lower-scoring candidates down to 0.40. The real router determines which experts run. Predictions never replace weights or change the router.

**How the cap works.** The engine times the interval from issuing a prediction to the next demand, starting at 1.35 ms for recurrent layers and 2.00 ms for attention. It gives each new observation 25% weight after bounding it to 0.5–2.5 ms. Successful batches of at least 2 MB update the bandwidth estimate from issue to last completion, starting at 3.6 GB/s with 12.5% weight on new observations bounded to 1–4.5 GB/s. The reader uses 85% of the resulting byte budget, rounded down to whole experts. It always keeps the highest-ranked candidate of a nonempty group for feedback.

**Measurements.** The [seven cold launches](DUO_READ_WINDOW.csv) on one Duo used the same signed 0.1.3 (1) build and 17,847-token prompt with a 32K context. All 15 h19p manifests passed bonded mode 2 checks for 216 entry points. The 4,160 MiB cache used 160 slots in three high-demand layers and a regular fill limit of 96. All trials used concurrent demand reads, GPU shared experts for decode, MTP11 with the experimental 25% draft weight limit and NAX verification. Each run accepted 42 of 45 proposals, committed 12, 12, 8, 7 and 8 timed tokens and produced the complete 48-token hash `32d08002dd963729`.

The table separates predictions ready before demand, useful predictions including late arrivals, and all predictions issued. Trimmed candidates never issued. Join measures time waiting for predictions, while demand wait includes the foreground wait and drain of the demand worker. These timings can overlap. The final column measures sampled waiting before GPU execution. Thermal states were recorded at launch and after each phase.

| Trial | Window | Thermal | Prefill tok/s | Cold tok/s | Ready/useful/issued | Trimmed | Late | Join ms | Demand MB | Waste MB | Demand wait ms | Before GPU ms |
| ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 40 | nominal/fair/fair | 646.12 | 16.95 | 411/428/537 | 115 | 17 | 3.426 | 836.0 | 104.5 | 593.85 | 1225.80 |
| 2 | 55 | fair/fair/fair | 684.12 | 29.02 | 359/367/432 | 54 | 8 | 1.856 | 884.0 | 63.9 | 434.89 | 354.12 |
| 3 | 0 | fair/serious/serious | 650.69 | 40.44 | 395/421/493 | 0 | 26 | 7.256 | 820.1 | 71.0 | 267.76 | 71.06 |
| 4 | 40 | fair/serious/serious | 617.27 | 40.44 | 431/436/556 | 94 | 5 | 0.844 | 807.1 | 116.9 | 264.96 | 70.69 |
| 5 | 40 | fair/serious/serious | 614.86 | 36.32 | 445/448/568 | 78 | 3 | 0.285 | 797.6 | 115.9 | 244.47 | 133.95 |
| 6 | 0 | fair/serious/serious | 582.39 | 39.33 | 399/419/489 | 0 | 20 | 5.755 | 821.5 | 68.9 | 273.98 | 80.42 |
| 7 | 55 | fair/serious/serious | 582.35 | 39.34 | 364/367/432 | 59 | 3 | 0.334 | 871.9 | 63.5 | 281.15 | 77.18 |

**Matched runs.** Trial 1 was the first launch after installation. Trials 2–7 ran in reverse order in the second half. Each launch started only after a nominal or fair thermal probe. The prefill rate varied substantially even though the reader is only active during decode. The two fixed controls fell from 650.69 to 582.39 tok/s prefill. The four central trials all reached serious by the end of prefill.

Comparing trials 3 and 6 with 4 and 5, Window 40 raised on-time hits from 397 to 438 per reply. Late hits fell from 23 to 4, and joining predictions took 0.56 ms instead of 6.51 ms. Foreground demand fell 18.46 MB, but wasted traffic rose 46.46 MB. Total main-model expert traffic rose 3.22%. The 16.16 ms saved on demand waits was smaller than the 26.58 ms increase in sampled waits before GPU execution.

Cold speed tied at 40.44 tok/s in the first pair. In reverse order Window 40 decoded at 36.32 versus 39.33 tok/s for the control. Pooling tokens over time gives 38.27 versus 39.88 tok/s. CPU time per decoded token rose 9.21%. Mean raw energy counters fell 9.29% for decode and 4.19% overall. The raw decode counter changed less than 0.2% in the first pair, so the drop mainly reflects trial 5. These small, thermally variable samples cannot establish a battery saving.

**Original cutoff.** Window 55 trimmed 56.5 forecasts on average. It saved 6.25 MB of wasted reads but needed 57.14 MB more on demand. Pooled cold throughput was 33.40 tok/s, with a 354.12 ms wait before GPU execution in trial 2. In trials 6 and 7, where prefill rates and GPU waits were close, cold speed barely changed at 39.33 and 39.34 tok/s. The raw decode counter rose 0.96% and the combined counter fell 0.50% across the two pairs. Both adaptive settings remain disabled in chat.

Run in `research/qwen4/expert_prefetch` with verified mode 2 assets. Set `--read-window` to 0, 55 or 40, using a new log for each launch. Omit `--device` to verify an existing log.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
python3 benchmark.py wide local/window-a.log --mtp 11 --nax-verify --distance 1 --read-cap 8 --draft-drop-pct 25 --diverse-slots 160 --seed-limit 96 --parallel-demand --read-window 55 --device "$DEVICE"
```

## Host waits across five verification passes

Across **104 launches** with a matching 48-token answer, 48 reached 700 prefill tok/s and none reached 80 cold decode tok/s. The medians were 695.43 and 36.64 respectively. The 62 launches with all three thermal samples fair had medians of 718.06 and 38.38. These launches span different experiments. A single configuration can have different medians.

For each pass, group the sampled time before GPU execution that remains after accounting for the overlap with earlier GPU work and the command buffer's reported kernel interval. The split is at 50 ms of this remaining time (`other_ms`). The layer is where the host recorded its single longest wait in the pass, which can include queued work. Counts are per pass, with 104 observations in each row. Page-ins and decompressions are medians of the changes between verification start and end. Each pair shows the ≤50 ms group first and the >50 ms group second.

| Pass | Above 50 ms | Most frequent layer above 50 ms | Longest host wait medians, ms | Page-ins | Decompressions |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 11 | L1 (5) | 9.89 / 170.01 | 194 / 262 | 127,143 / 131,096 |
| 2 | 31 | L1 (18) | 9.54 / 135.17 | 193 / 193 | 40,781 / 40,716 |
| 3 | 45 | L2 (24) | 9.67 / 37.07 | 169 / 170 | 23,927 / 24,063 |
| 4 | 31 | L7 (10) | 8.51 / 49.02 | 113 / 114 | 13,548 / 13,975 |
| 5 | 36 | L11 (13), L15 (10) | 9.93 / 33.02 | 138 / 138 | 11,206 / 11,483 |

The output head (L40) had the longest host wait in 314 of 366 passes at or below the threshold and zero of 154 above it. The page counts for passes 2–5 hardly changed between groups. Counts alone cannot tell us how long faults took or whether the host was descheduled. The largest waits in passes 2 and 3 make L1 and L2 useful places to measure submission, execution and resumption separately.

Run `python3 summarize_duo_progress.py` for the CSV summary. Add `--wait-layers "$LOG_DIR"` to match local logs by the pair of raw task energy counters, cross-check the output hash and sampled waits, and reproduce the per-pass comparison. The tool reports the number of matched launches.

## Submitting chained GPU work before expert reads finish

**Method.** On a cache miss the GPU runs the shared expert and cached experts, while a worker fills pinned slots. In the control, the CPU waits for the worker and then submits the remaining experts and next layer in a single command buffer. With `Q4H_DEMAND_FENCE=1`, the CPU submits that buffer as soon as it finishes encoding. A Metal shared event at the start of the buffer waits for a value that the worker publishes after all weight reads and copies. The ordinary completion event stays separate. The host joins the worker before reusing its read buffers. Neither scheduling path changes a router decision.

The switch applies only to GPU-to-GPU transitions with concurrent demand reads. It leaves the first ANE layer and final handoff to the output head alone. An all-hit layer needs no worker or wait event. On Mac, chained hot, mixed and cold routes matched the separate expert outputs. A separate blit test published 32 values on a single timeline, alternating publication before and after submission.

**Duo comparison.** The [individual launches and per-pass timings](DUO_DEMAND_FENCE.csv) share one signed Release build of 0.1.3 (1). They used 17,847 prompt tokens at 32K, one recurrent layer on ANE during decode, GPU shared experts, wide one-layer prediction capped at three reads, concurrent demand reads, a 4,160 MiB cache, the 160-slot layout with a regular fill limit of 96, 25% draft weight limit and MTP11 with NAX verification. The installed assets passed all 216 h19p entry points in bonded mode 2. Each launch returned the 48-token hash `32d08002dd963729` in five passes, including 42 accepted proposals. The first token came from prefill. All 47 timed decode tokens count.

Trial 1 followed installation. In the next four trials the order reversed for the second pair. Early counts commits that returned before weights were ready out of all eligible buffers. Lead sums how long before readiness they returned. This interval overlaps worker waits. The column before prior GPU work is part of the Metal wait, as explained below.

| Trial | Event | Thermal | Prefill tok/s | Cold tok/s | Early/eligible | Lead ms | Demand wait ms | Metal wait ms | Before prior GPU work ms | CPU ms/tok | Raw decode × 10⁻⁹ |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | nominal/fair/fair | 615.58 | 13.57 | 166/177 | 608.9 | 669.4 | 2388.4 | 1294.4 | 29.269 | 2.022 |
| 2 | 0 | fair/serious/serious | 620.14 | 18.11 | 0/178 | 0.0 | 561.5 | 1723.3 | 851.7 | 20.877 | 2.031 |
| 3 | 1 | fair/serious/serious | 524.53 | 11.24 | 170/177 | 474.7 | 519.5 | 3364.5 | 2266.4 | 22.608 | 2.525 |
| 4 | 1 | fair/serious/serious | 591.04 | 38.96 | 169/178 | 280.5 | 304.4 | 607.3 | 24.0 | 19.195 | 1.251 |
| 5 | 0 | fair/serious/serious | 560.98 | 29.14 | 0/178 | 0.0 | 411.5 | 896.2 | 210.1 | 18.915 | 1.794 |

**Result.** Keep this switch off in chat. In trials 3 and 4, 339 of 355 combined buffers returned from submission before the weights were ready. Publishing all event values took an average of 0.46 ms per answer. The demand worker elapsed time fell 75.91 ms against the controls, close to the 74.58 ms reduction in host waits for that worker. This comparison cannot credit the scheduling change with the saving. Metal waits increased by an average of 676.10 ms.

The first pair dropped from 18.11 to 11.24 cold tok/s with the event. The reverse pair reached 38.96 with the event and 29.14 without it. The table calculates rates from the logged durations, which can differ from the app's rate by 0.01 tok/s after rounding. Across both pairs the pooled rate fell from 22.34 to 17.44 tok/s. CPU time per decoded token rose 5.05%. The raw decode task energy counter fell 1.29% while the combined counter rose 0.35%. These measurements cannot establish battery savings. The event only runs during decode, yet the four prefill measurements ranged from 524.53 to 620.14 tok/s. All four launches started fair and reached serious by the end of prefill.

**Where the waits occur.** Across the four comparison launches, 3,352 of 3,358 ms of previously unexplained wait time preceded the earliest GPU interval of a pending expert buffer. Both controls were above 99% by this measure. Trial 3 spent 1,219 ms in this category in pass one alone, compared with 23 ms in trial 4 at the same settings. The next useful measurements are kernel submission timestamps for the pending hit buffer and the residency of its exact slots at routing time. The event gates the later miss buffer.

**Timing boundaries.** For each host wait that timed out and then blocked until completion, we intersect its interval before GPU start with the GPU intervals of earlier pending expert buffers and the current buffer's kernel interval. The remaining time is `other_ms`. We split it into time before the earliest available prior GPU start, time between two disjoint prior GPU intervals and everything left over. If no valid prior timestamp exists, the entire residual stays in the last category. In a chain, the pending buffer is usually the shared expert and cache hits. Layer 0 and the head boundary can also have a separate expert tail. The timestamps locate the delay relative to GPU work. They cannot distinguish a scheduling delay from the time needed to prepare a buffer's resources.

Run from `research/qwen4/expert_prefetch`. Omit `--demand-fence` for the control and use a fresh log for each trial. Omit `--device` to inspect an existing log. The pass table includes the peak layer and gap for each verification pass.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
python3 benchmark.py wide local/fence-a.log --mtp 11 --nax-verify --distance 1 --read-cap 3 --draft-drop-pct 25 --diverse-slots 160 --seed-limit 96 --parallel-demand --gpu-chain --demand-fence --passes --device "$DEVICE"
```

## Measuring pages in pinned expert hits

A cache hit means the router found a slot for an expert. The OS can still have some of its pages out of RAM. These tests check the selected slots after routing, when the cache has protected them from replacement for this batch. They cover layers with demand reads, including those with no hits during grouped verification. They skip partly shared boundary pages to avoid neighboring slots that may still be filling.

| Mode | What the CPU checks with `mincore` | What runs after the check |
| ---: | --- | --- |
| 0 | Nothing | Usual split between cached and missing experts |
| 1 | All interior pages of each hit | Usual split |
| 2 | All interior pages of each hit | Touch the absent pages and defer those experts |
| 3 | One center page per hit | Usual split |
| 4 | One center page per hit | If absent, touch all interior pages of that expert and defer it |

Modes 2 and 4 read one byte per page using up to two CPU workers while the GPU processes shared and remaining cached experts. The regular demand worker reads missing weights. After waiting for both jobs the host submits deferred experts alongside actual misses. This changes the schedule while preserving the slots and router choices. A center sample can miss partial eviction. Each observation counts one distinct selected slot per layer and pass. Repeated uses count again.

**Measurements.** The [seven trials](DUO_HIT_PAGES.csv) use the same 17,847-token prompt, 32K context and MTP11 settings as the [demand fence study](#submitting-chained-gpu-work-before-expert-reads-finish), with the fence off. Trials 1–2 used the full-scan build. Trials 3–7 used the build with center sampling added. Trials 1 and 3 immediately followed installation. Each build used 15 verified h19p bonded mode 2 bundles. All launches produced the same 48-token hash `32d08002dd963729` with 42 of 45 proposals accepted. The timed 47 tokens arrived in batches of 12, 12, 8, 7 and 8.

Scan includes worker dispatch. Join counts the extra wait for CPU page touches after the demand worker returned. Prior wait covers the residual wait before the first pending expert buffer began GPU execution. Inside measures the portion that overlapped the kernel interval reported by Metal for the pending hit buffer. These intervals overlap other activity. The [layer records](DUO_HIT_LAYERS.csv) give timings in ms. A value of −1 in `to_gpu` or `kernel` means no valid timestamp. Blank counts on a control mean the probe was off.

| Trial | Mode | Thermal | Prefill tok/s | Cold tok/s | Flagged/hits | Scan ms | Join ms | Prior wait ms | Inside ms | CPU ms/tok | Raw decode × 10⁻⁹ |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | fair/serious/serious | 591.94 | 19.27 | 2526/6315 | 310.8 | 0.0 | 809.2 | 798.0 | 19.539 | 2.268 |
| 2 | 2 | fair/serious/serious | 597.69 | 25.54 | 2514/6381 | 327.3 | 425.9 | 0.0 | 0.0 | 32.196 | 2.512 |
| 3 | 3 | fair/serious/serious | 543.01 | 23.91 | 2524/6345 | 38.0 | 0.0 | 457.9 | 450.1 | 20.631 | 1.852 |
| 4 | 0 | fair/serious/serious | 572.47 | 18.78 | — | 0.0 | 0.0 | 829.9 | — | 20.962 | 1.925 |
| 5 | 4 | fair/serious/serious | 541.38 | 34.39 | 2531/6350 | 39.3 | 110.2 | 0.0 | 0.0 | 37.136 | 2.064 |
| 6 | 4 | fair/serious/serious | 463.57 | 23.82 | 2528/6353 | 38.7 | 453.6 | 0.0 | 0.0 | 44.101 | 2.037 |
| 7 | 0 | fair/serious/serious | 445.06 | 18.31 | — | 0.0 | 0.0 | 1175.6 | — | 18.635 | 2.248 |

**What changed under thermal pressure.** In the same-build comparison, the order was control, warming, warming, control. Both pairs favored warming for cold decode. Across 94 tokens per setting, throughput rose from 18.54 to 28.14 tok/s. Average elapsed decode fell 864.9 ms, including the costs of sampling and joining the workers. Sampled waits before GPU execution fell from 1,159.6 to 33.5 ms. Elapsed time for the whole prompt and answer fell only 2.0%. All seven trials started fair and reached serious during prefill. Prefill fell from 572.47 to 445.06 tok/s over the four comparison trials even though the switch only runs during decode. The results describe two pairs under pressure. They cannot establish how much this would help a faster, cooler run.

CPU time per decoded token rose from 19.80 to 40.62 ms. The raw decode task energy counter rose 7.2% in the first pair and fell 9.4% in the second. Its mean fell 1.74%, and the combined prefill and decode counter fell 2.30%. Most of the absolute combined change came during prefill. These counters do not establish battery savings. Warming remains off in chat.

**Cost of probing.** Sampling a center page took 38.0 ms in trial 3, down from 310.8 ms for the full scan in trial 1. Both flagged about 40% of observed hits. The launches used different builds, so this comparison cannot measure the accuracy of center sampling on individual hits. Trials 4 and 5 reported 222,547 and 222,546 decode decompressions, respectively, while their decode times differed by 1,136.4 ms.

**Where to look next.** In trial 1, 148,379 of 372,265 observed interior pages were absent. Every absent page carried the paged-out flag. The first pass had 84,583 absent pages and only 30.69 ms of the measured wait inside the earlier kernel interval. Pass three had 14,721 absent pages and 392.33 ms of that wait. On layer 0 alone, 3,082 missing pages in pass one coincided with a 5.88 ms kernel interval, while 736 in pass three coincided with 135.17 ms. Counting pages cannot predict the size of a stall.

In the two observation runs, layers 0–17 in passes 3–5 accounted for 94.3% and 95.0% of the wait inside the earlier kernel interval, with about 9.5% of flagged hits. We selected that range after seeing the data. Across 109 earlier launches, 155 of 167 passes with over 50 ms of unexplained wait had their longest host wait on layers 0–17. That includes 44 cases in passes one and two. The layer is where the host waited and can follow work queued by an earlier layer. In trials 5 and 6 that subset represented only 8.4% of the page touches. Even so, in trial 6 the last two passes alone accounted for 302.75 ms of CPU join time. The expensive work could move from the GPU path to a worker. Selective warming still needs a separate speed and energy test.

For reproduction, run from `research/qwen4/expert_prefetch`. Set `--hit-pages 0` for the control. Choose a fresh log per launch and omit `--device` to verify a saved log. Run `python3 summarize_duo_progress.py --wait-layers "$LOG_DIR"` from the iOS directory to compare the earlier logs with the recorded layer totals.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
python3 benchmark.py wide local/pages-a.log --mtp 11 --nax-verify --distance 1 --read-cap 3 --draft-drop-pct 25 --diverse-slots 160 --seed-limit 96 --parallel-demand --gpu-chain --hit-pages 4 --passes --device "$DEVICE"
```

## Selective warming of cached experts

**Question.** Two earlier [observation runs](#measuring-pages-in-pinned-expert-hits) concentrated most of the delay in the first 18 layers during passes three through five. Would warming just those slots on the CPU cost less than warming every split layer? And could a runtime signal identify a slow pass without relying on its position?

Both schedules use the same single-page check as mode 4. If the center page is absent, two workers share the interior pages of the selected slots and touch one byte on each page. The GPU handles these experts alongside those that required storage reads. The regular cache membership, weights, router decisions and final reduction stay unchanged.

- **Control (0)** runs the ordinary chained GPU schedule, with no page probe.
- **Fixed (5)** checks layers 0–17 from verification pass three onward.
- **Adaptive (6)** starts with checks off. Once 5 ms or more of a single layer’s measured host delay falls inside the prior hit buffer’s kernel interval, it checks subsequent layers in the 0–17 range for the rest of the pass and the next one. Without another such delay it turns off again. No check can affect the wait that triggered it.

**Device and workload.** One signed 0.1.3 (1) Release build on Duo used the same 32K, 4,160 MiB, 160-slot retrieval configuration as the full warming study. The 17,847-token prompt ran with ANE recurrent and shared experts, NAX attention and an Accelerate tail. Verification used one ANE recurrent layer, GPU shared experts, MTP11, dense NAX, wide D1 at three reads, parallel demand reads and the 25% draft weight limit. The 15 installed h19p manifests passed 216 entry points with 864 bonded mode 2 fields.

The [launch records](DUO_SELECTIVE_WARM.csv) list trial 1 after installation separately. The next six launches used both orders on the same binary. Each started after a 150-second cooling interval and a thermal check. Each verified the reference 48-token hash `32d08002dd963729`, including the token produced by prefill. All accepted 42 of 45 proposals. The first two passes delivered 24 timed tokens, and the last three delivered 23. Cold decode counts all 47.

**Reading the table.** Scan includes dispatch. Join counts time waiting for the page workers after the storage worker finished. Prior wait is the remaining host delay before the earliest pending expert buffer started GPU execution. [Layer samples](DUO_SELECTIVE_LAYERS.csv) give join time in nanoseconds. Slots include every hit in a split layer. Pages count actual probes, so a skipped layer can have many hits and zero probes. Touches are page accesses, including repeated uses. The energy column scales the raw iOS task counter by 10⁻⁹.

| Trial | Mode | Thermal | Prefill tok/s | Cold tok/s | Touches | Scan ms | Join ms | Prior wait ms | Passes 1–2 ms | Passes 3–5 ms | CPU ms/tok | Raw decode |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6 | fair/serious/serious | 608.31 | 15.82 | 27278 | 10.6 | 1120.6 | 279.4 | 1559.9 | 1411.2 | 20.393 | 2.298 |
| 2 | 0 | fair/serious/serious | 625.17 | 26.99 | — | 0.0 | 0.0 | 316.9 | 676.55 | 1064.95 | 17.980 | 1.864 |
| 3 | 5 | fair/serious/serious | 636.97 | 39.50 | 12666 | 9.9 | 4.7 | 8.2 | 657.66 | 532.14 | 19.029 | 1.793 |
| 4 | 6 | fair/serious/serious | 600.79 | 24.35 | 27141 | 10.0 | 409.2 | 232.1 | 1164.82 | 765.48 | 18.870 | 2.092 |
| 5 | 6 | fair/serious/serious | 611.12 | 21.97 | 27161 | 10.5 | 525.3 | 251.6 | 1127.85 | 1011.65 | 20.301 | 2.039 |
| 6 | 5 | fair/serious/serious | 643.98 | 38.05 | 12538 | 10.6 | 5.2 | 8.0 | 682.23 | 552.87 | 19.770 | 1.801 |
| 7 | 0 | fair/serious/serious | 625.32 | 26.05 | — | 0.0 | 0.0 | 257.5 | 820.55 | 983.45 | 23.768 | 1.588 |

**Fixed schedule.** Pooled cold decode rose from 26.51 to **38.76 tok/s** (+46.2%). Comparing trials 2 and 3 in the first order and 7 and 6 in reverse, the last three passes fell from 1,065 to 532 ms and from 983 to 553 ms. Across both pairs those passes averaged 481.7 ms less, or 47.0%. In the controls, the measured residual delay before earlier GPU work began was 307.46 ms over these passes in trial 2 and 213.29 ms in trial 7. It rounded to zero in both fixed runs. On average the CPU spent 10.27 ms scanning and 4.93 ms waiting for the page workers. They touched 12,602 pages per reply, compared with 148,881 in the previous all-layer test on another build.

The full cold comparison saved 560.3 ms per answer. Of that, 78.6 ms came in the first two passes before the fixed policy checked any slot. The phone also spent 150.3 ms less on average waiting for foreground reads across the entire answer, with only 1.3% fewer bytes fetched on demand. These differences limit how much of the gain we can attribute to warming. The switch was inactive during prefill, which averaged 640.45 tok/s for the fixed trials and 625.24 for the controls. Every launch moved from fair to serious thermal pressure during prefill. A repeat that stays fair is needed to establish whether the faster runs benefit.

**Adaptive schedule.** Trials 4 and 5 recorded delays of 213.78 and 229.02 ms on layer 0 of the second pass before any slot was checked. In both, that delay triggered warming for the rest of the early layers and carried over into pass three. A second trigger came on layer 0 of pass four. The two runs touched an average of 27,151 pages. Joins alone averaged 467.25 ms, and pooled cold decode fell to 23.10 tok/s. The timing establishes when the first delay happened. It cannot tell us how the same run would have progressed without intervention.

**Energy and decision.** Mean CPU time per decoded token fell 7.1% with the fixed schedule, but it rose in the first pair. The raw decode task energy counter fell 3.8% in the first pair and rose 13.4% in the reverse pair. Its mean rose 4.11% and the combined counter fell 0.42%. With adaptive warming the mean raw decode and combined counters rose 19.63% and 6.25%. These differences do not establish battery savings. Both schedules stay off in chat. The fixed schedule is the stronger candidate for further tests with cooler starts and new prompts.

**Reproduction.** Use the [previous command](#measuring-pages-in-pinned-expert-hits) with a fresh log and `--hit-pages 0`, `5` or `6`. The verifier reconstructs eligibility from preceding layer timings and checks every measured join against the pass totals. Use `--passes` to see probe counts, triggering layers and the largest join in each pass. Run `python3 summarize_duo_progress.py` here to reproduce the pooled rates. The native tests in `test_moe_decode.mm` cover both sides of the layer and pass boundaries, skipped probes, resetting the trigger, and matching outputs on hot, mixed and cold expert batches.

## NAX verification tile width

The [dense projection kernel](../m6_ane/q4_dense_kernels.metal) now supports a second tile shape. Both shapes use 128 threads, 4 KiB of scratch space and a 16-row result for 9–12 verification tokens. The control computes 64 output channels per threadgroup in steps of 32 input weights. The experiment computes 16 channels in steps of 128. That exposes four times as many independent threadgroups and cuts the number of loop iterations per output by four. The experimental path requires K divisible by 128. Shorter batches, prefill and unsupported shapes retain their previous dispatch.

**Mac validation.** The [native test](../m6_ane/test_verify_dense.mm) compares both NAX variants against SIMD-group MMA on seven formats. The two NAX outputs matched bitwise in every test, including an output width of 67. A separate check uses K = 96 on supported formats to verify fallback. The test guards the unused output and exercises the original six- and eight-row path. Relative L2 error against MMA stayed below 0.001.

On an M6, the [84 measured cases](DUO_VERIFY_TILES_MAC.csv) cover three launches, seven formats and four verification widths. Each entry is the median GPU time per projection across six measured command buffers after warmup, rotating the three implementations. K was 2,048. Each command buffer repeated the projection three times for Q5_K or 18 for other formats. The table gives the median of the three launch medians at 12 rows with synthetic weights and inputs.

| Format | Outputs | 64 columns µs | 16 columns µs | GPU time change |
| --- | ---: | ---: | ---: | ---: |
| Q5_K | 65,536 | 1025.26 | 830.65 | -19.0% |
| BF16 | 512 | 39.31 | 25.09 | -36.2% |
| Q4_K | 4,096 | 116.73 | 88.11 | -24.5% |
| Q8_0 | 4,096 | 72.79 | 74.24 | +2.0% |
| Q6_K | 4,096 | 180.69 | 124.11 | -31.3% |
| IQ4_XS | 4,096 | 116.51 | 85.67 | -26.5% |
| F16 | 4,096 | 140.55 | 138.00 | -1.8% |

**Cold retrieval on Duo.** The [five signed Release launches](DUO_VERIFY_TILES.csv) used 17,847 prompt tokens, 32K context, MTP11, 4,160 MiB of expert capacity and 160 slots on layers 0, 14 and 39. Both variants used the original D1 predictor with three reads, a 25% draft weight limit, chained GPU submissions, parallel demand and selective warming from pass three. The h19p readback covered 15 manifests with 216 entry points and 864 mode fields all set to 2.

The first trial followed installation. The next four used both orders with a 183-second cooldown and a thermal probe before each run. The table reports thermal samples at launch, after prefill and after decode. Trunk GPU time includes work chained from the previous layer. Head wall time includes waiting on the host. Demand is the exposed wait for foreground expert reads. Before GPU counts sampled waits before GPU execution. The intervals can overlap.

| Trial | Columns | Thermal | Prefill tok/s | Cold tok/s | Trunk GPU ms | Head wall ms | Demand ms | Before GPU ms | Worker join ms | CPU ms/tok | Raw decode × 10⁻⁹ |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | nominal/fair/serious | 642.35 | 8.98 | 499.6 | 78.0 | 721.7 | 2383.0 | 908.7 | 33.542 | 2.613 |
| 2 | 64 | fair/fair/serious | 670.89 | 28.04 | 304.9 | 50.5 | 412.0 | 90.5 | 301.2 | 20.021 | 1.994 |
| 3 | 16 | fair/serious/serious | 566.20 | 23.48 | 329.4 | 49.0 | 425.0 | 149.2 | 482.2 | 24.572 | 1.818 |
| 4 | 16 | fair/serious/serious | 639.70 | 33.50 | 284.9 | 47.5 | 336.7 | 61.0 | 130.4 | 20.648 | 1.824 |
| 5 | 64 | fair/fair/fair | 676.15 | 41.53 | 235.6 | 49.5 | 268.3 | 47.7 | 4.8 | 18.300 | 1.829 |

All launches returned `32d08002dd963729` and accepted 42 of 45 proposals. The verifier checked 12, 12, 11, 7 and 8 rows, with 12, 12, 8, 7 and 8 tokens committed. The first three passes dispatched 747 NAX dense projections, including three full output heads. Trials 1, 3 and 4 confirmed all 747 used the new kernel. Each launch recorded 4,500 ANE calls at prefill and ten during decode, plus 20 Accelerate K/V projections across 550 token-layers. Accelerate did not identify the matrix unit.

**What moved.** On each measured launch after installation, the output head had the largest sampled GPU interval on all three wide passes. Those three intervals summed to 26.853 and 24.798 ms for 64 columns, and 22.342 and 21.965 ms for 16 columns. The mean fell by 3.67 ms (14.2%). Across all five passes, including the unchanged seven- and eight-row paths, head wall time averaged 50.00 versus 48.25 ms.

**What limited the comparison.** Pooled cold throughput fell from 33.47 to 27.61 tok/s. Both narrow runs had reached serious thermal pressure by the end of prefill, before the new verification kernel ran. Both controls were still fair at that point. The prefill rates differed by 10.8% even though the change is confined to decode. The mean demand volume changed by less than 1 MB, while the mean foreground wait grew 40.7 ms. The average wait for selective page warming rose from 153.0 to 306.3 ms. In trial 3 alone, 374.2 ms of that wait occurred on pass four, where both settings used the same seven-row kernel. That variability prevents a causal estimate of the effect on token throughput.

**Energy.** Mean CPU time per token rose 18.0%. The raw task counter averaged 4.7% lower during decode and 1.1% higher over prefill plus decode. The reverse pair differed by less than 0.3% in the decode counter. These trials do not establish a battery saving.

### Isolated dense projections on Duo

The [diagnostic](../m6_ane/test_verify_device.inc.mm) uses the production encoder and the mapped model weights with deterministic synthetic activations. It times a command buffer with 248 dense projections and a separate buffer with the full 248,320-output head. The projections cover the embedding key, 29 GPU recurrent layers, ten attention layers and 40 shared experts. It skips the embedding value projection handled by Accelerate. Separate output regions allow every value to be compared. These independent products omit inference dependencies, expert I/O and the routed experts.

The [two diagnostic launches](DUO_VERIFY_TILES_GPU.csv) stayed at fair thermal pressure. Each retained a warmup pair and six measured pairs for each width. The first launch started with 64 columns. A second diagnostic build added a switch to reverse the order and started with 16. Each launch alternated order after every pair. The CPU checked every warmup result for finite values. All 56 pairs, including warmups, returned bitwise-identical results over 534,863,616 floats. The table excludes warmups. All entries are medians in milliseconds across 12 paired comparisons per batch size. The sum is the median of each pair's two command buffer times.

| Rows | Dense 64 | Dense 16 | Head 64 | Head 16 | Sum 64 | Sum 16 | Change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9 | 22.717 | 18.087 | 6.407 | 5.223 | 29.121 | 23.313 | −19.9% |
| 10 | 22.892 | 18.186 | 6.417 | 5.243 | 29.307 | 23.428 | −20.1% |
| 11 | 22.933 | 18.313 | 6.433 | 5.258 | 29.369 | 23.570 | −19.7% |
| 12 | 23.216 | 18.524 | 6.432 | 5.268 | 29.649 | 23.800 | −19.7% |

The narrower tile won 44 of 48 measured pairs and all 48 head comparisons. In each width, whichever shape went first after the CPU scan spent longer than usual in its first dense buffer. This accounts for the four reversals in the first launch. Excluding trial 1 symmetrically from both launches still gives a median reduction of 19.7–20.0%.

**Decision.** Keep 64 columns by default. At two 12-row passes and one 11-row pass, the isolated median differences sum to about 17.5 ms. That scale is small compared with the 398 ms gap to 80 tok/s in the fastest cold run.

### Reproducing the tile tests

Use the ordinary signed build for end-to-end timing. Verify the installed h19p manifests first. From `expert_prefetch`, use a fresh log at each width. Set `--verify-cols 64` for the control. The verifier rejects partial coverage, the wrong tile width and any run that executed the isolated diagnostic.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
python3 benchmark.py wide local/cols16.log --mtp 11 --nax-verify --verify-cols 16 \
  --distance 1 --read-cap 3 --draft-drop-pct 25 --diverse-slots 160 --seed-limit 96 \
  --parallel-demand --gpu-chain --hit-pages 5 --passes --device "$DEVICE"
```

For the Mac comparison run these commands from `m6_ane`.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
xcrun clang++ -std=c++17 -O2 -fobjc-arc -framework Foundation -framework Metal \
  -framework Accelerate test_verify_dense.mm -o "$DD/test_verify_dense"
"$DD/test_verify_dense"
```

For isolated phone timings start in `ios_qwen4_verify`. Keep the regular build and diagnostic in different directories. The diagnostic requires a compile flag and a launch variable. It runs once during engine initialization, before the short prompt. Verify the mode 2 bundles after installation. Restore the regular build after testing.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
TEST_DD="$(mktemp -d)"
xcrun xcodebuild -project AnemllForge.xcodeproj -scheme AnemllForge \
    -configuration Release -destination generic/platform=iOS \
    'OTHER_CPLUSPLUSFLAGS=$(inherited) -DQ4H_TEST_VERIFY_TILES=1' \
    -derivedDataPath "$TEST_DD" DEVELOPMENT_TEAM="$TEAM_ID" -quiet build
xcrun devicectl device install app --device "$DEVICE" \
    "$TEST_DD/Build/Products/Release-iphoneos/AnemllForge.app"
```

After verifying the installed manifests, run the paired diagnostic. Repeat with the launch variable `Q4H_TEST_VERIFY_TILES` set to `"2"` for the reverse order and a separate log file. Supply both logs by repeating `--tile-log` to pool both orders.

```sh
xcrun devicectl device process launch --device "$DEVICE" --terminate-existing --console \
    --environment-variables '{"MPSGRAPH_ANE_BONDED_COMPILE_MODE":"2","Q4H_NAX_VERIFY":"1","Q4H_NAX_VERIFY_COLS":"16","Q4H_TEST_VERIFY_TILES":"1","Q4H_VERIFY_ROWS":"12"}' \
    --timeout 160 com.anemll.forge -- -hybrid_full -max_ctx 32768 -moe_cache_mib 4160 \
    -prompt tetris -n_gen 4 -runs 1 -long_prefill duoRetrieval -ane_shexp 0 \
    -ane_mask 0x1 -mtp 11 -autoexit >"$TEST_DD/tiles.log" 2>&1
python3 summarize_duo_progress.py --tile-log "$TEST_DD/tiles.log"
```

## Verification without page warming

The [last five signed launches](DUO_VERIFY_NO_WARM.csv) repeat the width comparison with CPU warming of pinned expert hits disabled. The binary, weights and prompt stayed fixed. Each launch passed the same 48-token hash, accepted 42 of 45 drafts, used 4,500 prefill and ten decode ANE calls, and ran 20 Accelerate K/V products. The first three verification passes used the selected NAX width for 747 projections. The final two passes used the same smaller-batch kernels across all trials.

| Trial | Columns | Thermal at launch / prefill end / decode end | Prefill tok/s | Cold tok/s | Demand wait ms | Before GPU ms | Metal wait ms |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1, after install | 16 | fair / serious / serious | 664.81 | 32.90 | 376.94 | 245.93 | 760.37 |
| 2 | 64 | fair / fair / fair | 714.96 | 47.50 | 302.87 | 36.45 | 430.39 |
| 3 | 16 | fair / fair / fair | 726.29 | 28.43 | 375.72 | 555.35 | 998.48 |
| 4 | 16 | nominal / fair / fair | 656.02 | 20.06 | 594.39 | 834.32 | 1,418.62 |
| 5 | 64 | fair / fair / fair | 720.67 | 47.47 | 294.67 | 40.39 | 436.92 |

The pooled rates exclude trial 1. Across the two runs per width, 64 columns produced **717.80 prefill and 47.48 cold decode tok/s**. At 16 columns these rates were 689.37 and 23.52. Both widths requested about 1,285 MB of main-model experts per answer. The mean measured wait before GPU execution grew from 38.42 to 694.84 ms. This interval is already part of Metal wait. In trial 4, 789.45 ms of it landed in the last two passes, where the width setting has no effect on the kernel. Mean CPU time per decoded token rose 24.8% at 16 columns. The raw decode task counter fell 4.1%, while the combined counter differed by less than 0.1%. These observations cannot isolate a causal slowdown or establish a battery benefit.

Keep the 64-column default. From `expert_prefetch`, reproduce the final control with the following command. For the alternate width use the explicit flags under [Reproducing the tile tests](#reproducing-the-tile-tests) with `--hit-pages 0` and a new log. The fixed reference without the two extra flags uses separate submissions and the original reader.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
python3 benchmark.py @duo013.args local/final.log --parallel-demand --gpu-chain --passes --device "$DEVICE"
```
