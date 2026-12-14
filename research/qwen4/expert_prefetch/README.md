# Predicting expert reads on iPhone Duo

For the [0.1.3 cold decode reference](../ios_qwen4_verify/README.md#reproduce-the-fastest-cold-decode-configuration), use [duo013.args](duo013.args). The original one-layer `wide` scorer makes up to three reads per layer. The four verified launches had median prefill of 719.31 tok/s and cold decode of 33.74 tok/s, peaking at 47.69 cold. This profile also changes the cache layout and draft policy, so the rates cannot isolate the predictor's contribution. Interactive chat keeps speculative reads off.

**Pause D2 prompt expansion.** In the [aligned 18 versus 54 study](TRAINING.md#should-we-train-on-more-prompts), the small networks found 4,075 and 4,070 useful experts at 5,643 matched reads on six Duo traces. The largest networks found 4,087 and 4,084. The [Colab results by seed](duo_d2_v3_colab.csv) and [phone replay by prompt](duo_d2_v3_replay.csv) separate training effects from cutoff changes. The next step is a CPU comparison using the collected one-layer features.

At the same 5,643 reads on six phone traces, the original scorer found 4,063 useful experts. The A100 models found 4,047 with 17 features and 4,076 with 25. The [individual results](duo_d2_replay.csv) separate read volume from ranking quality.

The [signed Duo comparison](TRAINING.md#signed-duo-timing) measured 37.85 tok/s with the original weights and 37.80 with the dedicated D2 model. All useful reads finished before demand. The [device logs summarized by launch](../ios_qwen4_verify/DUO_D2_TRANSFER.csv) separate the first launch after installation.

The [D2 miss breakdown](TRAINING.md#how-much-can-better-ranking-recover) shows why the read allocation matters. Even a perfect ranking of 12 candidates at the original read counts could achieve at most 86.00% precision on the six traces. A replay with 64 candidates and unchanged weights found two fewer useful reads. Keep 12 candidates for the training comparison.

**Can the app cover more missing experts with the same number of speculative reads?** On one held-out 17,847-token retrieval example, our 305-parameter history model made 208 useful reads in 215 attempts. The original margin rule made 187 in 215. Unused traffic fell from 25.8 to 6.6 MB. Total speculative traffic rose slightly from 209.3 to 211.8 MB because expert sizes differ. Most missing experts still needed an ordinary read. These are predictions from a trace. [Device results](#live-device-results) measure actual inference separately.

## Start here

Open [DuoExpertPrefetch.ipynb](DuoExpertPrefetch.ipynb). The notebook works on a CPU and has no dependency on model weights. The [local study kit](#collect-new-activations-locally) includes `duo_features.zip` containing nine derived feature tables. For offline use, put the archive beside the notebook. In a Colab runtime, running the input cell lets you select the archive. That transfers its contents to Colab. Keep activation traces private. The capture tool uses only fixed benchmark prompts and performs no network upload.

[Offline results](offline.csv) and [the fitted weights](predictors.json) are available without running the notebook. The local feature archive is excluded from source control. A fresh checkout can reproduce the data with the collection instructions below. Retraining with different library versions may change the fitted classifier.

## Training with up to twelve verification rows

For the M4 or a separate Colab session, unpack the [twelve-row kit](#reproduce-the-wider-trace-study) into its own directory. Open [DuoExpertPrefetch12.ipynb](DuoExpertPrefetch12.ipynb) and run all cells with CPU execution. The inputs are nine numeric feature tables in `duo_features12.zip`. A local notebook finds the archive beside it. Colab prompts for that one file, uploading its contents to the selected runtime. The local kit contains no raw hidden states, prompt strings, token IDs, phone logs or model weights.

The notebook exports **`duo_predictors12.zip`**. This includes the fitted JSON, the native header, calibration and evaluation results, and a provenance file identifying the feature archive, NumPy and scikit-learn versions. The first six-row run and this run have separate input, output and archive names. The original notebook remains usable. Sections 6 and 7 plot earlier phone measurements with the six-row predictor. Retraining has no effect on those plots or on the installed app.

Use the validation split first when evaluating a returned archive. From the repository's `expert_prefetch` directory, with the extracted kit as the working data directory, use the following commands. The comparison reads JSON, never executes the supplied C++ header, and evaluates the two scorers on identical candidate sets. The matched row uses the baseline's exact number of reads **in each layer and batch**. The test prompt is reserved for the frozen comparison.

```sh
python3 compare_predictors.py "$KIT/duo_features12" "$KIT/duo_predictors12.zip"
python3 compare_predictors.py "$KIT/duo_features12" "$KIT/duo_predictors12.zip" --test
```

### Which predictions improved?

Use the [interactive comparison](../ios_qwen4_verify/DUO_EXPERT_PREDICTION.html#fit) to change the read limit and see both networks on the same recorded decisions.

On the [Duo in reversed pairs](../ios_qwen4_verify/DUO_BENCHMARK.md#training-for-wider-verification), the fraction of misses ready on time rose from 29.3% to 36.2%. The new model nearly doubled unused traffic. Pooled cold decode fell from 39.61 to 36.01 tok/s. The raw decode energy counter rose 5.4%. GPU wait times and thermal pressure varied, and neither model is enabled in normal chat.

The training corpus contains **105,768 candidate examples** from 1,085 token rows in 226 verification batches. Just 41 batches exceeded six rows and ten reached twelve. Validation used 32,292 examples in 69 batches on the code and prose prompts. The twelve-row scorer uses the same architecture as the original. We recalibrated thresholds on validation with a limit of eight predictions per layer. We froze the parameters and thresholds before collecting this run's long retrieval trace. Earlier development had already used that prompt.

The two runs of data collection used identical prompts. Only two of the eight shorter prompts had matching output hashes across verification widths. The wider verifier also used NAX on larger batches. The new tables preserve their own labels and history. All rows below use **one fixed 17,847-token trace** with 1,327 misses, 195 forecasts and the reference output hash. The recorded widths were 12, 12, 11, 7 and 9. [Validation and test results](offline12.csv) include useful bytes and total missed experts. The [fitted parameters](predictors12.json) are separate from the original model.

| Training and policy | Useful / issued | Precision | Coverage | Unused MB |
| --- | ---: | ---: | ---: | ---: |
| Six rows, conservative | 204 / 211 | 96.7% | 15.4% | 6.66 |
| Twelve rows, conservative | 244 / 253 | 96.4% | 18.4% | 8.56 |
| Twelve rows, matched to conservative | 204 / 211 | 96.7% | 15.4% | 6.66 |
| Six rows, wider | 418 / 485 | 86.2% | 31.5% | 67.28 |
| Twelve rows, wider | 518 / 647 | 80.1% | 39.0% | 127.48 |
| Twelve rows, matched to wider | 413 / 485 | 85.2% | 31.1% | 72.32 |

The wider predictor found 100 more useful reads by issuing 162 additional requests. On the same read allocation it found five fewer. On the validation set the matched models both achieved 2,423 useful reads in 2,951 attempts. The new scorer therefore shows a different tradeoff between traffic and coverage. These data provide little evidence of a better ranking. With the conservative cutoff of 0.91 on both scorers, 40 of the 42 additional reads were useful on this prompt. One example cannot establish how well those cutoffs transfer.

In a separate one-layer replay, [calibrate_routes.py](calibrate_routes.py) fits a slope and intercept per layer and expert on the six training prompts. It applies half the fitted correction before candidate selection and keeps the original scorer frozen. At equal reads, validation improved from 2,423 to 2,440 of 2,951 and retrieval from 418 to 422 of 485. The first retrieval pass improved from 137 to 141. With the original cutoff and free read counts, retrieval made 415 useful reads in 464 attempts. Reproduce with `python3 calibrate_routes.py local/traces12`, then add `--test` for retrieval. This offline change is separate from D2.

### Where another predictor could help

**A better ranking alone can recover at most 51 more of the original 1,327 misses if each forecast keeps its read count.** This is a hindsight calculation for the frozen six-row scorer on the twelve-row trace. It gives every useful read unlimited time to finish. In the [interactive replay](../ios_qwen4_verify/DUO_EXPERT_PREDICTION.html#limits), choose a verification pass and change the candidate list. The [miss breakdown](limits12.csv) records counts and decimal MB for each configuration. The first row for each configuration is the total. The validation rows cover the two shorter prompts.

| Category on the retrieval trace | Six-row fit | Twelve-row fit |
| --- | ---: | ---: |
| Missing experts correctly predicted | 418 | 518 |
| Additional correct reads with perfect ranking at the same per-forecast count | 51 | 93 |
| Further correct reads if each forecast could issue up to eight | 316 | 174 |
| Candidates beyond the eight-read cap, even with perfect ranking | 48 | 48 |
| Missing experts outside the 12 candidates | 417 | 417 |
| First layer, where no earlier layer can make a prediction | 77 | 77 |
| All missing experts | 1,327 | 1,327 |

For each forecast, count how many candidates the true router needed. The smaller of that count and the number of issued reads bounds useful predictions at fixed cost. Subtract actual useful reads to get the ranking opportunity. Replacing the issued count with eight gives the next bound. Both bounds ignore deadlines, and any additional reads cost bandwidth. Coverage across layers cannot exceed 785 of 1,327 misses with this pool and cap. A read predicted correctly still has to arrive on time.

**Widening the candidate list alone barely helped.** Increasing it from 12 to 64 on the same local activations brought 368 more real misses into consideration. At unchanged read counts in every layer and batch the original model moved from 418 to 419 correct and the newer one from 518 to 514. On validation they gained one and three correct reads respectively. These networks were trained on the original pool. Enlarging it in this replay changes only the inputs at inference. No app or training setting changed.

For a new training run, measure how well the model allocates reads between layers and passes as well as how it ranks each list. Track unused MB and completion before demand. The first verification pass alone accounted for 478 misses, including 194 outside the candidate set. There is no previous verification history in that pass. Improving it may require features from prefill or the draft model.

From the repository, use the extracted tables and a returned notebook export. Start with validation. Add `--test` only after freezing the model and thresholds. The optional wider replay requires local diagnostic files that are absent from the training kit. It checks the original 12 candidates against the supplied tables before scoring the extra candidates.

```sh
python3 read_limits.py "$KIT/duo_features12" "$KIT/duo_predictors12.zip"
python3 read_limits.py "$KIT/duo_features12" predictors.json --test --by-pass
python3 read_limits.py "$KIT/duo_features12" predictors.json --test --pool 64 --match --traces local/traces12
```

### Reproduce the wider trace study

The diagnostic app recognizes `-route_capture_wide` only together with the fixed benchmark capture switches. The `Q4ROUTE2` records allow one to twelve rows. Byte layout and end marker are unchanged. Legacy `Q4ROUTE1` captures keep their six-row bound. Both store one-layer forecasts. For two-layer data use the separate [D2 procedure](TRAINING.md#reproduce-the-d2-replay-in-the-ios-repository). The native replay harness also has a synthetic test format that the training loader rejects.

Follow the [collector setup](#collect-new-activations-locally), including bonded mode 2 at compile and run time and manifest verification. Use new output directories. The default capture command still uses up to six rows. The following commands use the optional twelve-row path and generate a separate kit.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
python3 capture.py --wide --device "$DEVICE" --out local/traces12 \
  trace_math trace_travel trace_data trace_story trace_science trace_sql code prose
python3 routes.py local/traces12/*.bin --out local/features12
python3 train.py --data local/features12 --out local/frozen12 --read-cap 8
python3 capture.py --wide --device "$DEVICE" --out local/traces12 prefill18k
python3 routes.py local/traces12/prefill18k.bin --out local/features12
python3 train.py --data local/features12 --out local/eval12 --read-cap 8 --test
cmp local/frozen12/predictors.json local/eval12/predictors.json
python3 make_notebook.py --wide
python3 pack_lab.py --wide local/features12 local
```

For deployment tests, `export_header.py --fit12` writes a separate C++ namespace. The [twelve-row weights](../m6_ane/q4_predict_weights12.h) are selected only by `history12` or `wide12`. Use the header corresponding to the JSON being checked. Both versions matched the Python choices across 11,700 forecasts at both cutoffs and read caps 3 and 8, plus 507 synthetic forecasts spanning all widths. These tests use native replay on Mac. Real storage deadlines and timing require the phone.

```sh
xcrun clang++ -O3 -DNDEBUG -std=c++17 -framework Accelerate replay.cpp -o local/replay
python3 check_native.py --fit12 local/replay predictors12.json local/features12 local/traces12/*.bin
python3 check_native.py --fit12 local/replay predictors12.json --synthetic
```

## Why this approach

- [MoE-Infinity](https://arxiv.org/abs/2401.14361) uses expert activation patterns to manage a sparse cache on personal hardware. Here we use the cache contents to exclude hits before scoring potential reads.
- [SeqMoE](https://arxiv.org/abs/2609.12978) combines sequence prediction with transfer deadlines. The main open question on the phone is how much time a correct prediction gives the storage system before the next layer needs the weight.
- [SpecPrefetch](https://arxiv.org/abs/2607.24787) separates the transfer prediction from the model's own routing. We preserve that boundary. A wrong guess consumes I/O but cannot admit a weight into the live cache.
- [Speculating Experts Accelerates Inference for Mixture-of-Experts](https://arxiv.org/abs/2603.19289) explores early residual representations and corrections. We reuse the next layer's own mixing, normalization and gate on the current post-attention state. The state will still change before the real gate runs.
- [ProMoE](https://arxiv.org/abs/2410.22134) uses intermediate results to plan transfers. Here the storage boundary is iPhone flash to a shared Metal cache, and shared experts run separately. We measure only cold routed weights.
- [ST-MoE](https://arxiv.org/abs/2606.15453) studies correlations across layers and consecutive tokens. This experiment uses both sources of information through a next-layer prediction and a rolling history of earlier prediction errors. The iPhone uses its existing storage and GPU paths.
- [How Predictable Is Expert Routing in MoE Models?](https://arxiv.org/abs/2612.13265) examines longer prediction horizons. Its next-token measurements address a different forecast from our one-layer lookahead within a known verification batch. We never transfer a reported accuracy or speedup to this device.
- [PACER](https://arxiv.org/abs/2612.02987) motivates budgeting flash and memory resources. The notebook lets you change the available bandwidth and time window. Its byte cap is an optimistic scenario. The iOS experiment caps the number of reads and applies a confidence cutoff.

## What we trained

The frozen target model selects eight of 256 routed experts per token. In the original study, each training batch contains up to six verification rows. A row represents one token being verified. For layer L+1 we start when layer L's actual router finishes. The feature generator sees the current 2,048-dimensional normalized router input, an early estimate of L+1 logits, the next layer's current cache membership and up to 16 prior completed rows for the same layer pair. No prompt or future verification output is available to the scorer.

1. Subtract the eighth-highest early score from each logit. Rank uncached experts by their largest margin over the batch and retain twelve. A distinct missing expert counts once per batch regardless of how many rows need it.
2. L2-normalize each source activation. A softmax over eight times the cosine similarity to previous activations weights the differences between actual and forecast logits of **earlier** batches. Subtract the per-row mean error before saving those differences. Correct the current estimated logits with that weighted average.
3. Score each candidate using the 17 statistics in [routes.py](routes.py). They include raw and corrected margins, the number of supporting rows, the distance between eighth and ninth place, history similarity, the previous error, layer position, attention type, row count and cache fill. A 16-unit ReLU hidden layer and sigmoid output share parameters across layers and experts.
4. Read up to three candidates passing the selected cutoff in the original study. The newer deadline experiment allows up to eight. A decision only stages data. The full router still determines exactly which weights execute. The app matches the layer and expert, retries incomplete reads and discards unused ones.
5. After observing the next layer's router, update that pair's history. Rejected speculative tokens also ran the router, so their past errors are available. Reset history on each new prompt. No weights are updated online.

The exported neural model uses 305 FP32 coefficients. The rolling 40-layer state and error history occupy about 5.6 MiB in FP32. The original three-read policy allocates 6 MiB of staging. The new engine reserves 2 MiB per configured read per layer of lookahead, up to 32 MiB. At the measured rates, saving a few MB of wasted reads can easily be outweighed by the extra projections, CPU work or storage contention.

## Offline results

The six synthetic training prompts span math, travel, tabular data, fiction, science in Spanish and SQL. Their 982 verification rows produced 8,970 layer forecasts and 107,640 candidate examples. Code and database prose were reserved for validation. The long retrieval prompt was excluded from training and cutoff selection. The model file was frozen before collecting that test trace and the post-test rerun reproduced it byte for byte. The app team had used this same task when developing the original prefetch heuristic. A broader independent prompt set is still needed.

The 351 held-out forecasts covered nine verification batches. The label is a cold expert needed by at least one row in the target layer. Coverage counts all 1,273 trunk misses, including layer zero and experts outside the shortlist. Only 928 were even in the candidate pool. Additional limits come from the three-read cap and confidence threshold.

| Held-out policy | Useful / issued | Precision | Miss coverage | Wasted MB | Batches covering every miss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing margin ≥ 0.3125 | 187 / 215 | 87.0% | 14.7% | 25.8 | 11 |
| History, exactly the same count per batch | 195 / 215 | 90.7% | 15.3% | 18.7 | 11 |
| Neural network without history, budget | 210 / 229 | 91.7% | 16.5% | 17.8 | 9 |
| Logistic regression with history, budget | 209 / 216 | 96.8% | 16.4% | 6.5 | 11 |
| History, budget ≥ 0.91 | 208 / 215 | 96.7% | 16.3% | 6.6 | 12 |
| History, wider ≥ 0.55 | 409 / 511 | 80.0% | 32.1% | 100.2 | 35 |

Budget mode selects a threshold on validation with both read count and wasted bytes bounded by the existing rule. The limits are calibration criteria, with no guarantee that unseen data will obey them. The history network and the original rule happened to issue 215 reads each on the test. Matching the count within each individual batch isolates ranking gains. The extra improvement from 195 to 208 comes from reallocating the read opportunities across batches. The wider policy maximizes useful bytes at a minimum validation precision of 80%. At the same validation criterion, tuning the original margin yielded 269 useful reads out of 345 on the test, with 69.3 MB wasted.

The logistic scorer was competitive. Most of the runtime and memory costs of the learned model come from early projections and computing the history features, which the logistic scorer also needs.

**What limits coverage?** Even with the answers in advance, three reads per layer and batch could cover only **666 of 1,273 misses (52.3%)** from the shortlist. Allowing all 256 expert IDs raises this ceiling to 733 (57.6%). Layer zero alone accounts for 71 misses. Under a fixed total of 215 reads, perfect choices would add at most seven hits over the trained budget policy. Increasing the time available to read weights and finding more useful opportunities are higher priorities than improving precision at this budget.

## Live device results

The signed iOS app has an experimental opt-in path for the [native scorer](../m6_ane/q4_predict.h). It uses the original local staging area, matches the requested expert and layer before reuse and leaves normal chat unchanged. There is no prediction model in the ANE compilation step.

This table uses five drafts. A [separate study of seven drafts](../ios_qwen4_verify/DUO_BENCHMARK.md#seven-drafts-with-the-six-row-ane-model) batches up to eight verification rows on Metal and uses two calls to the existing six-row ANE function when needed. The scorer can run on those larger batches, beyond the six-row maximum in its training traces.

**Batch size changed the result.** [Trials 7B and 8B](../ios_qwen4_verify/DUO_SPLIT_VERIFY.csv) used the same build, wide scorer and no English tense hint. Going from five to seven drafts raised precision from 79.4% to 85.6% but reduced coverage from 31.4% to 27.1%. Fewer batches meant fewer opportunities to read ahead. The phone finished 94.4 ms sooner. Metal wait time fell 92.0 ms and recorded expert read time fell only 0.45 ms. The change in throughput in this pair is stronger evidence for batching than for better predictions.

**Prediction on and off at seven drafts.** On build B, trials 7B and 11B with the wide predictor hit 682 of 800 reads, reaching 44.46 and 15.36 tok/s. The same settings without prediction reached 31.00 and 31.40 in 9B and 10B. Pooling 94 tokens per policy gives 22.84 versus 31.20 tok/s. The raw decode counter rose 9.01% with prediction. The very slow trial 11B spent 1,399 ms waiting before GPU execution. The observed spread makes it difficult to isolate the predictor's effect. The app keeps the feature off by default.

**Prediction on and off at eleven drafts.** In the [off, wide, wide, off comparison](../ios_qwen4_verify/DUO_BENCHMARK.md#reversing-the-order), 6B and 9B pooled 44.43 cold tok/s without prediction. Trials 7B and 8B pooled 46.07 with it. The predictor saved 86.69 ms of recorded expert read time on average. Decode finished 37.60 ms sooner. CPU time per token rose 13.56% and the raw decode energy counter rose 5.04%. All four launches used the same signed build and NAX dense kernels. The counter lacks joule calibration. These four launches on one prompt support further tests, and prediction remains off by default.

**Are we running out of time to read?** [Trials 3–6 in the deadline study](../ios_qwen4_verify/DUO_BENCHMARK.md#how-early-do-speculative-reads-finish) used the same 0.55 cutoff and an eight-read cap. At distance one, 746 of 837 useful reads were ready by demand. That covered 28.1% of all misses on time. At distance two, all 632 useful reads were ready, but they covered just 23.7%. Unused traffic increased from 63.3 to 118.3 MB per reply. In the first pair with similar GPU waits, one layer reached 46.07 cold tok/s and two layers reached 44.89. The extra time did not compensate for the loss of precision with these weights.

**How much could better predictions buy at eleven drafts?** In [7B and 8B of the 12-row study](../ios_qwen4_verify/DUO_TWO_BLOCKS.csv) the frozen predictor anticipated 604 of 2,657 trunk misses with 697 reads. That gives 86.7% precision and 22.7% coverage. Even perfect choices at the same read count would reach at most 26.2% coverage. Issuing three reads at every possible opportunity gives a loose upper bound of 1,170 reads across the two responses (2 × 5 passes × 39 layers × 3). Some layers have fewer than three misses. More useful lead time, cheaper predictions and smarter allocation of the read budget could matter more than classifier accuracy alone.

Section 6 in the notebook shows cold decode time and the raw task energy counter. Switch between the seven- and eleven-draft studies, filter by build or exclude the optional English hint. Trial identifiers restart in each study. The chart embeds measured data from the verification runs. Retraining the scoring model does not update those device results. The study kit includes both trial tables under `source/ios_qwen4_verify/`.

Use the [retrieval benchmark](../ios_qwen4_verify/DUO_BENCHMARK.md#retrieval-drafts-in-the-app) with one ANE recurrent decode layer (`-ane_mask 0x1`), GPU shared experts, the same 32K context, 4,160 MiB cache and 17,847-token input. This profile runs all 30 recurrent layers with the shared p3072 bundle on ANE at prefill, attention on NAX and the final partial K/V block on Accelerate. Within each comparison, keep the signed 0.1.3 (1) binary, asset files, context, prompts and logging settings fixed. Use the full output hash and ANE call counts before inspecting speed.

| Policy | Environment in addition to bonded mode 2 and diagnostics | Extra verification options |
| --- | --- | --- |
| No read-ahead | Neither prediction variable set | Verify no next-read record |
| Existing margin | `Q4H_NEXT_MISSES=3` | `--next-misses 3` |
| Learned budget | `Q4H_NEXT_MISSES=3 Q4H_NEXT_MODEL=history` | `--next-misses 3 --next-model history` |
| Wider budget | `Q4H_NEXT_MISSES=3 Q4H_NEXT_MODEL=wide` | `--next-misses 3 --next-model wide` |

For a one-layer forecast the verifier checks 39 predictions and 39 observations per cycle, the number that have earlier history, the GPU shared path, one ANE recurrent layer and the existing accounting for staged reads. The ordinary threshold remains active when the learned path is ineligible. An explicit verifier flag rejects such a fallback.

[Per-launch counters](device.csv) include physical-device timing, logical traffic, task energy counters and thermal states. Planning includes selecting candidates and submitting the reads, plus updating the history. It excludes the GPU lookahead projection and copying matching weights. The “before GPU” interval is measured only for waits that timed out. A task energy count does not measure joules or battery consumption.

| Trial and path | Prefill tok/s | Cold decode tok/s | Useful / issued | Wasted MB | Planning ms | Before GPU ms | CPU ms/token | Raw decode counter × 10⁻⁹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. scalar · history | 651.38 | 11.63 | 210 / 217 | 6.6109 | 43.90 | 2148.22 | 23.906 | 2.464 |
| 2. scalar · none | 720.05 | 23.27 | — | 0 | 0.00 | 616.23 | 14.851 | 2.059 |
| 3. scalar · history | 717.18 | 34.88 | 209 / 216 | 6.6109 | 40.17 | 92.57 | 15.203 | 2.143 |
| 4. scalar · none | 730.51 | 39.95 | — | 0 | 0.00 | 18.70 | 12.362 | 1.935 |
| 5. Accelerate · history | 723.79 | 24.83 | 212 / 219 | 6.6109 | 14.96 | 489.99 | 15.749 | 2.050 |
| 6. Accelerate · none | 725.64 | 22.91 | — | 0 | 0.00 | 627.97 | 14.614 | 2.015 |
| 7. Accelerate · history | 726.22 | 40.73 | 214 / 221 | 6.4307 | 14.78 | 17.08 | 13.881 | 2.053 |
| 8. Accelerate · none | 733.77 | 29.94 | — | 0 | 0.00 | 273.10 | 13.331 | 1.950 |
| 9. Accelerate · wide | 732.57 | 41.72 | 405 / 512 | 104.9805 | 20.34 | 19.94 | 15.197 | 2.084 |
| 10. Accelerate · margin | 729.54 | 40.86 | 191 / 219 | 25.8048 | 7.17 | 17.49 | 13.442 | 1.992 |

**Same-build comparison.** Trials 7, 9 and 10 spent 17–20 ms waiting before GPU work began. The conservative network cut unused reads by 75% against the original margin rule (6.4 versus 25.8 MB), yet their decode speeds were nearly identical (40.73 versus 40.86 tok/s). At an illustrative 3 GB/s, 19.4 MB takes 6.5 ms to transfer. The extra 7.6 ms spent planning and updating history is of similar magnitude. The two costs can overlap. The wider network reached 41.72 tok/s, 2.1% above the original rule, while its raw decode counter was 4.6% higher. One run per policy with similarly short GPU delays is insufficient to establish a speedup.

All ten trials returned the same token hash `32d08002dd963729`, with 38 of 38 accepted draft tokens across nine verification cycles. The experiment timed the 47 output tokens after prefill. Each trial had 4,500 prefill ANE calls and nine decode ANE calls. Cache membership varied slightly between independent launches, so counts differ from the fixed-trace table.

**Scoring cost.** Trials 1–4 used scalar similarity and error correction. Trials 5 onward use Accelerate to batch those two products. On Mac, the median time to score 351 forecasts fell from 24.27 to 5.88 ms over nine replays. On the phone, planning plus observation fell from 40–44 to about 15 ms in the history runs. Accelerate calls alone cannot establish AMX utilization. In all learned runs, 312 predictions had prior observations and the first 39 predictions used only the current state.

**Timing and energy.** Trials 1 and 5 were the first launch after installing each build. Heavy stalls varied even between subsequent launches at the same thermal state. In trials 7 and 8, both with 1,270 trunk misses, the learned policy used 214 of 221 guesses and reached 40.73 tok/s versus 29.94 with prediction off. Those runs spent 17 and 273 ms waiting before GPU execution in timed-out buffers. That alone represents 256 ms of a 416 ms wall-time difference. We cannot attribute the timing gap to read-ahead.

Trials 4 and 7 had similar waits before GPU execution but used different builds. Trial 7 was 2% faster than trial 4, while the raw decode energy counter was 6% higher. Across the four history and control pairs, the raw decode counter was always higher with the history predictor. In the two Accelerate pairs the raw decode counter rose 1.75% and 5.24%. The combined prefill and decode counter changed by −0.60% and +1.80%. The small sample and launch order leave speed and battery savings unproven. Speculative reads stay off by default.

**Wider policy.** Trial 9 used 405 of 512 reads and covered 31.8% of the 1,272 trunk misses. Against trial 7, measured expert read time fell 50.86 ms, Metal waits grew 16.54 ms and the full 47-token decode finished 27.3 ms sooner. Both runs spent about 20 ms waiting before GPU execution. Unused reads rose from 6.4 to 105.0 MB. The raw decode counter rose 1.5% and CPU time per token rose 9.5%. Logical GB/s divides all expert bytes by the time reported for reads, which can overlap other work. It cannot establish physical flash throughput.

**Distance to 80 tokens/s.** Trial 9 took 1,126.6 ms. Reaching 587.5 ms requires saving 539.1 ms. Even subtracting the entire 400.45 ms reported for expert reads would leave 726.15 ms, or about 64.7 tokens/s if all other costs stayed fixed. This is an accounting exercise, not a hardware ceiling. Further gains must also reduce other costs, such as the number of verification passes or the time each pass waits for GPU results.

## Reproduce the study

### Local training

For the notebook, unpack `local/Duo-Expert-Prefetch.zip` and keep the notebook next to `duo_features.zip`. For the command-line workflow, run inside the repository’s `expert_prefetch` folder with Python 3.11, NumPy, scikit-learn and Matplotlib. The supplied feature archive contains only per-candidate features, labels, expert IDs and aggregate cache misses and byte counts. Its prompts come from a benchmark build of 0.1.3 (1). The captured phone ran h19p in bonded mode 2. Exact versions for this run were NumPy 2.4.6 and scikit-learn 1.9.1.

```sh
python3 -m zipfile -e local/duo_features.zip local/features
python3 -m unittest test_predict
python3 train.py --data local/features --out local/fitted --test
python3 export_header.py local/fitted/predictors.json local/fitted/q4_predict_weights.h
```

The outer ZIP also includes scripts in `source/expert_prefetch` and native prediction headers in `source/m6_ane`. The kit includes the benchmark verifier. The full app and collector are in the repository. To use the scripts in the unpacked kit, point the first command at `../../duo_features.zip` from `source/expert_prefetch`. The notebook includes the same training functions. Run `python3 make_notebook.py` after modifying them. The fitted network in the app comes from [q4_predict_weights.h](../m6_ane/q4_predict_weights.h) and the feature implementation is in [q4_predict.h](../m6_ane/q4_predict.h).

### Collect new activations locally

Use a development device with the existing verified h19p bonded-mode-2 assets. The [app build instructions](../ios_qwen4_verify/DUO_BENCHMARK.md) cover the Xcode scheme and deployment. Set `MPSGRAPH_ANE_BONDED_COMPILE_MODE=2` before compilation and at runtime. Verify every installed manifest using [the repository verifier](../verify_ane_manifest.py) after building. Reject any non-2 entry or stale bundle. There is no new CoreAI model in this study.

For a data collection build only, pass `GCC_PREPROCESSOR_DEFINITIONS=Q4H_ROUTE_TRACE=1` and `SWIFT_ACTIVE_COMPILATION_CONDITIONS=Q4H_ROUTE_TRACE` to the Release xcodebuild command. Both flags are required for the extra prompt definitions and the [collector](../m6_ane/q4_route_trace.inc.mm). The script below launches and terminates the benchmark app, sets bonded mode 2, and copies each diagnostic trace from its temporary directory. An ordinary Release build excludes the collector. Return to that build before measuring speed.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
python3 capture.py --device "$DEVICE" --out local/traces \
  trace_math trace_travel trace_data trace_story trace_science trace_sql code prose
python3 routes.py local/traces/*.bin --out local/features
python3 train.py --data local/features --out local/fitted
# Freeze the validation model and cutoffs before the independent prompt.
python3 capture.py --device "$DEVICE" --out local/traces prefill18k
python3 routes.py local/traces/prefill18k.bin --out local/features
python3 train.py --data local/features --out local/evaluation --test
cmp local/fitted/predictors.json local/evaluation/predictors.json
```

To rebuild this kit from the original data, run `python3 pack_lab.py local/features local` in the repository. The packer bundles the checked-in results and notebook with derived tables. A new experiment needs its own results and matching predictor header.

Trace version `Q4ROUTE1` stores one record per layer per verification cycle in little-endian order. A record has three uint32 fields for layer, rows and expert weight bytes, then 256 uint8 cache flags, eight int32 experts per row, 256 FP32 true logits per row, 256 FP32 provisional next-layer logits per row except at layer 39, and 2,048 FP16 source values per row. The marker `Q4END001` ends a complete stream. Conversion checks top-eight scores, record ordering, batch counts and total cold misses against the paired device log. Raw captures can reveal prompt information. Keep them local.

### On-device benchmark

Run the fixed 0.1.3 profile from this directory after checking the installed mode 2 bundles. The first command launches the app and checks the result. The second replays the checks offline. Use the full set of manual flags below for comparisons.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
python3 benchmark.py @duo013.args local/reference.log --device "$DEVICE" --passes
python3 benchmark.py @duo013.args local/reference.log
```

Use a signed Release build without route tracing. After validating the bonded mode 2 assets, run one policy at a time on a cool phone and keep each log. The optional `--device` terminates an existing app instance and runs one benchmark. Without it the script checks an existing local log. It rejects a profile mismatch or a fallback to a different policy. Use `--require-target` to additionally require 700 prefill and 80 cold decode tokens/s.

```sh
python3 benchmark.py history local/history.log --device "$DEVICE"
python3 benchmark.py history local/history.log
```

Use fresh log names for `none`, `margin`, `history` and `wide`. Alternate order on follow-up trials. Separate first launches after installation, keep the same context and cache, and check the thermal state, memory counters and GPU waits before attributing a speed change to prediction.

To compare verification widths, append `--mtp 7` to both commands and use a new log. Use `--verb-hint` only for the separate English tie-break experiment. Its verification flag requires a substitution. The main read-prediction study uses neither option.

For the [two-block study](../ios_qwen4_verify/DUO_BENCHMARK.md#two-full-ane-blocks-per-verification-pass), use `--mtp 11` for up to 12 verification rows. Add `--nax-verify` to send wide dense projections to the 16-row NAX tile. A matched control uses `--mtp 7 --match-slots` so both runs reserve enough slots for 96 experts per layer. The benchmark verifier checks that the requested slot floor and projection counters match. These modes keep the six-row predictor weights unless a twelve-row predictor is requested.

Use `python3 benchmark.py wide local/nax-wide.log --mtp 11 --nax-verify --passes` to check an existing log and print VM and wait samples for each pass. The estimated start is the sum of earlier cycle durations and the current draft duration. Decompression counts start at decode entry. The unexplained interval is the part of a timed-out wait before GPU execution that overlaps neither earlier measured GPU work nor the measured kernel interval.

For a [verification tile comparison](../ios_qwen4_verify/DUO_BENCHMARK.md#nax-verification-tile-width), append `--verify-cols 16` or `--verify-cols 64` to a run with `--nax-verify`. Both variants project up to 12 tokens together. The 16-column kernel processes 128 weights per output at each step, compared with 32 weights for the original 64-column kernel. The verifier checks dispatch counts for all wide projections, including the output head. The ordinary setting remains 64 columns. Separate diagnostic runs with synthetic activations are excluded.

Additional launch options isolate the cost of moving weights. These leave the trained scorer and chat settings unchanged.

- Use `--vacant` with one-layer lookahead to read predicted experts into unused slots in the destination layer. Only the real router admits weights. Unused predictions do not evict live experts. Check the number of in-place reads and the MB of CPU copies avoided. A useful prediction can still need a copy when there are too few unused slots.
- Use `--parallel-demand` with a learned predictor to start outstanding expert reads while the host prepares GPU work. Report the worker wait plus any drain time. The worker's elapsed time includes concurrent GPU preparation.
- With a learned one-layer predictor, `--seed-lookahead 4` asks two CPU workers to touch pages of up to four likely cache hits per layer. Only unused experts retained at prefill qualify. This uses the same forecast as the storage reads and never changes cache membership. The [Duo trials](../ios_qwen4_verify/DUO_SEED_LOOKAHEAD.csv) count these predictions separately from storage requests. Keep this off for predictor training comparisons.
- For a separate draft study, `--draft-prefix` selects 16,384, 32,768 (default) or 73,728 cached rows. With `--draft-prefix 16384 --draft-forms`, up to 256 alternate word spacings fit within the prompt allowance and short punctuation can use the remaining space in the 4,096 extra rows. The full target head verifies every proposal. See the [Duo comparison](../ios_qwen4_verify/DUO_BENCHMARK.md#keeping-word-spacing-and-punctuation-in-a-smaller-draft-head) and the [individual launches](../ios_qwen4_verify/DUO_SEED_LOOKAHEAD.csv). Filter on `warm_cap=0` to exclude CPU page warming.
- `--fp-grid` expands the IQ2 and IQ3 magnitude tables to half precision when compiling the Metal kernels. It keeps the weights, router and cache sizes unchanged. The [Duo measurements](../ios_qwen4_verify/DUO_IQ_GRID.csv) report coverage in `grid_n`. Use 108 for the full option and 0 for the control. Exclude `first_install=1` for comparisons. The preliminary 47-projection build fails the full option check.
- `--read-window 55` limits the number of next-layer predictions using measured time to demand and read bandwidth. `--read-window 40` also lowers the prediction threshold from 0.55 to 0.40. For a fixed cap use `--read-window 0`. Run with `wide --mtp 11 --nax-verify --distance 1 --read-cap 8 --parallel-demand`. In the [Duo trials](../ios_qwen4_verify/DUO_READ_WINDOW.csv), `trimmed` counts predictions removed before issue and `extra_ready` counts useful predictions below 0.55 that arrived on time. Compare total reads and elapsed time alongside these counts.
- Use `--gpu-chain` to submit the final expert work and the next GPU layer together. With `--parallel-demand`, the host also encodes that next layer while waiting for missing experts. The [Duo measurements](../ios_qwen4_verify/DUO_WIDE_CHAIN.csv) report the number of combined submissions in `folded`, the number of layers encoded early in `prepared_trunks` and their CPU-side encoding time in `encode_ms`. This last interval does not measure GPU execution or time saved.
- Add `--demand-fence` to `--gpu-chain --parallel-demand` to submit the combined buffer while the worker fills missing weights. A separate shared event holds GPU execution until the worker signals completion. In the [Duo comparison](../ios_qwen4_verify/DUO_DEMAND_FENCE.csv), `early` counts commits that returned before the worker finished filling weights. `lead_ms` sums how far ahead those commits returned. The host still joins the worker before using its counters or reusing its storage. Compare full decode times because this lead overlaps the host wait.
- To check whether selected experts are resident in RAM, combine `--gpu-chain --parallel-demand` with `--hit-pages 1` for all interior pages or `--hit-pages 3` for one center page per hit. Modes 2 and 4 also move the affected experts to the later GPU batch and warm their pages on CPU. Use 0 for the control. Leave the demand fence, seed lookahead, vacant slots and retained layers off. Add `--passes` for counts and wait times by verification pass. The [launches](../ios_qwen4_verify/DUO_HIT_PAGES.csv) and [per-layer observations](../ios_qwen4_verify/DUO_HIT_LAYERS.csv) count repeated uses separately. Only compare page counts at the same sampling depth.
- Modes 5 and 6 restrict mode 4 to layers 0–17. Mode 5 starts on pass three. Mode 6 starts after at least 5 ms of previously unexplained waiting inside the earlier hit buffer’s reported kernel interval on a single layer. It applies to the rest of that pass and the following pass. The [selective warming trials](../ios_qwen4_verify/DUO_SELECTIVE_WARM.csv) and [layer samples](../ios_qwen4_verify/DUO_SELECTIVE_LAYERS.csv) record all split layers. When `pages` is zero, no slots were probed. Use `cold / pages` for the fraction flagged, since `slots` includes skipped hits. Per-layer `join_ns` is the time spent waiting after the demand reads. The pass report shows the largest such wait in milliseconds.
- Use `--seed-limit 72` to lower the initial cache fill from 96 slots per layer while keeping the same 4,160 MiB capacity. This changes which experts qualify as misses. [Keep both settings fixed during training comparisons](TRAINING.md#keep-cache-and-scheduling-changes-separate).
- With MTP11, `--diverse-slots 160` redistributes the same byte budget to [layers 0, 14 and 39](../ios_qwen4_verify/DUO_BENCHMARK.md#redistributing-cache-slots-across-layers). Those layers can fill up to their new capacity from ranked routes. The other 37 still use `--seed-limit`. Choose 144, 160 or 192 slots for the experiment. Keep the default of 0 when comparing predictor weights.
- Keep [attention normalization](../ios_qwen4_verify/DUO_BENCHMARK.md#one-normalization-per-nax-attention-tile) fixed across model comparisons. Use `--norm64 1` for prefill, `--norm64 2` for verification or `--norm64 3` for both. Omit the option for the original 32-key steps. Changes in rounding can alter router choices and the number of verification passes even when output tokens match.
- Use `--resident-draft` to preload all 432 MiB of draft experts. Include prefill in timing and read totals. This is incompatible with a draft miss limit. See the [resident draft trials](../ios_qwen4_verify/DUO_BENCHMARK.md#resident-draft-weights-with-eleven-proposals).
- For [draft routing by weight](../ios_qwen4_verify/DUO_BENCHMARK.md#choosing-draft-experts-by-router-weight), use `--draft-drop-pct 15` to permit replacing missing draft experts representing at most 15% of the original top-eight weight. This requires a cached draft layer and excludes `--draft-miss-cap`. Omit both options for the original router. Keep the same draft policy across predictor comparisons because different proposals can change the target's router labels.
- Use `--retain-tail 1` or `--retain-tail 2` to reuse the complete final one or two expert layers in their original prefill buffers. Each uses about 330 MiB. Only the remaining layers get ordinary cache seeds. Add `--projection-views` to declare just the active projections to Metal. The verifier checks retained layers and buffer sizes, row counts and per-pass bindings. Look at memory **during** verification. The buffers are released before the final decode memory sample.

For each command, use a new log and omit the respective option for the control. Match the read limit within each comparison.

```sh
python3 benchmark.py wide local/vacant.log --mtp 11 --nax-verify --distance 1 --read-cap 8 --vacant --device "$DEVICE"
python3 benchmark.py wide local/resident.log --mtp 11 --nax-verify --distance 1 --read-cap 3 --resident-draft --device "$DEVICE"
python3 benchmark.py wide local/last.log --mtp 11 --nax-verify --distance 1 --read-cap 8 --retain-tail 1 --projection-views --device "$DEVICE"
```

### Measure when predicted reads finish

Use `--distance 1` or `--distance 2` with `--read-cap 1` through `--read-cap 8` and an active read policy. The latest app prints one deadline summary covering all useful predictions. Set a distance explicitly to reject older logs that lack the counters. The optional `--poll-lead-us` flag delays the first check for a newly submitted GPU operation with a timing hint. It verifies that the initial sleep actually ran.

```sh
python3 benchmark.py wide local/near.log --mtp 11 --nax-verify --distance 1 --read-cap 8 --device "$DEVICE"
python3 benchmark.py wide local/far.log --mtp 11 --nax-verify --distance 2 --read-cap 8 --device "$DEVICE"
```

At distance two the current activation is projected through the router of L+2, before the intermediate layer executes. Two independent staging banks keep successive requests in flight. The next forecast cannot consume the true scores of a pending target. Only when the actual target executes does the scorer append its error to the matching layer history. With this distance there are 38 eligible targets per pass. The original `wide` experiment uses weights fitted to one-layer traces. Use `wide_d2` or `history_d2` with `--distance 2` for the dedicated [17-feature network](predictors_d2.json). The new `Q4DIST02` captures record the matching two-layer forecasts. These policies are command-line options only.

Section 7 in the notebook shows which requests matched a later miss, whether all their projections arrived by the time the ordinary reader needed them and how long the phone took to finish. See the [device table](../ios_qwen4_verify/DUO_PREFETCH_DEADLINES.csv) and [experiment notes](../ios_qwen4_verify/DUO_BENCHMARK.md#how-early-do-speculative-reads-finish) for individual measurements. The table ships in the local kit under `source/ios_qwen4_verify/`.

### Native parity

Build the test against the same exported header that produced the supplied predictor JSON. Each input needs its corresponding feature table. The native scorer reads the trace in order and emits only uncached IDs.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
xcrun clang++ -O3 -std=c++17 replay.cpp -framework Accelerate -o local/replay
python3 check_native.py local/replay predictors.json --synthetic
python3 check_native.py local/replay predictors.json local/features local/traces/*.bin
```

At the three- and eight-read limits, both score thresholds matched Python on all 12,012 layer forecasts in the original nine traces. The standalone `--synthetic` check needs no phone traces. It exercises every width from one through twelve, including the sequence observed in the eleven-draft study. All 507 synthetic forecasts matched Python at both thresholds. This checks implementation parity only. Synthetic records have their own header and the training parser rejects them. A separately retrained model can change selections. Compare its own JSON and compiled header together.

### Preemptible chunked I/O and adaptive chat prefetch (v0.1.5)

Two later additions address speculative I/O contention during foreground demand misses and overhead on high-cache-hit chat turns. Both stay opt-in in chat (`Engine Settings → Speculative expert prefetch`, default `Off`) and leave router decisions and cache admission untouched.

#### 1. Early preemption and chunked speculative I/O (`Q4H_NEXT_PREEMPT`)

In [q4_metal4_full.inc.mm](../m6_ane/q4_metal4_full.inc.mm), `M4NextReads` adds a lock-free per-plane state machine (`0=PENDING, 1=RUNNING, 2=DONE_OK, 3=CANCELLED, 4=IO_ERROR`), targeted false-positive cancellation (`preempt_router`), immediate demand launch without waiting on `join()` (`load_preempt`, with a 2 ms bounded wait fallback on slow staging planes), chunked speculative `pread` (`Q4H_NEXT_CHUNK_KB`, default 128 KiB), and D2 cross-bank pause-and-resume (`demand_active`) so speculative reads on bank `L+2` yield while demand misses on bank `L` execute.

Launch controls in [benchmark.py](benchmark.py):

- `--preempt 1` enables targeted false-positive cancel, immediate demand launch and D2 cross-bank pause/resume (`Q4H_NEXT_PREEMPT=1`).
- `--chunk-kb 128` sets speculative `pread` granularity (`0` = whole plane; `Q4H_NEXT_CHUNK_KB`).
- `--prefetch-workers N` bounds the speculative worker pool (`1..8`; `Q4H_NEXT_WORKERS`).
- `--prefetch-iopol 0|1|2` selects worker QoS/I/O priority (`0=USER_INTERACTIVE`, `1=USER_INITIATED`, `2=UTILITY+IOPOL_UTILITY`; `Q4H_NEXT_IOPOL`). Interactive chat always uses `iopol=1` to avoid XNU priority inversion under tight memory (`< 900 MiB` free).
- `--prob-pct P` overrides the predictor probability cutoff (`50..99`; `Q4H_NEXT_PROB`).

On **Duo (`iPhone19,4`, h19p, Mode 2)** in reversed `A/B/B/A` `prefill18k` MTP11 trials (`wide_d2`, `--distance 2 --read-cap 8 --preempt 1 --chunk-kb 128 --prefetch-workers 6 --prefetch-iopol 2`), preemptible D2 reached **38.78 tok/s pooled (44.78 tok/s peak)** versus **31.48 tok/s** for non-preemptive `d2_ctrl` and **37.21 tok/s** for `none`, reducing trunk I/O from **88.6 → 71.4 ms/cyc (−19.4%)** with 15/15 bitwise token parity (`token_hash=32d08002dd963729`).

#### 2. Adaptive chat prefetch paired with GPU shared experts and chained trunks

With `v0.1.5` switching dual-ANE A20 Pro (`h19p`) chat to **GPU shared experts** by default (faster than 40L ANE shared experts at nominal, fair and serious thermal states, −135 MB RAM, and unlocks `chain_gpu_trunk` across all 32 contiguous GPU layer transitions) and `Q4H_SPIN_US=1500` restored, initial interactive prefetch runs showed a regression on warm 5.5 GB (`4,544 MiB`) Tetris (`55.3 → 39.3 tok/s`). Profiling isolated four causes:

1. **Unconditional `dispatch_group_wait` on zero-ahead layers:** dispatching demand misses through `demand_group` even when `ahead->count == 0` slept the main decode thread ~2,400 times/reply, triggering XNU CLPC E-core demotion (`ANE GDN 13.1 → 20.3 ms/c`).
2. **Syscall and worker contention on high-precision D1:** `D1 Precision` (`history12`, cap 6) already hits ~94–95%, so 99.5% of planes never cancel; `8` workers with `128 KiB` chunks tripled `pread` syscalls and added `+6.0 ms/tok` CPU and `+3.4 ms/c` GDN wait.
3. **Unconditional next-route GPU + SGEMM work at 94% SLRU:** when warm hit rate exceeds ~92%, only ~1–2 misses/layer occur and are already hidden behind `GPU ShExp + HIT MoE`, making unconditional `m4_encode_next_route` + two `cblas_sgemm` calls per layer pure tax (`~230 ms` `plan_ms`).
4. **Chained GPU trunks + `MTLSharedEvent` demand fencing** were previously only wired inside the `>64`-token long-prefill path, leaving short interactive turns unchained.

`v0.1.5` fixes all four in [q4_metal4_full.inc.mm](../m6_ane/q4_metal4_full.inc.mm) and [q4_predict.h](../m6_ane/q4_predict.h):
- **`has_ahead` direct-fetch fast-path:** only routes demand misses through `demand_group` + `load_preempt` when `ahead->count > 0`; otherwise executes direct main-thread `fetch()` (preserving P-core residency).
- **Whole-plane `chunk=0` + `workers=4` for `D1 Precision`** (`D2 Wide` retains `128 KiB` chunks + `workers=4`).
- **Adaptive miss-rate gate (`Q4H_NEXT_ADAPTIVE=1` default in chat):** tracks rolling per-layer `n_misses` EMA (initialized to `4.0` so cold turns engage immediately); pauses `m4_encode_next_route` + planning when `ema < 1.75` (`SLRU ≥ 92%`), and re-engages immediately when `ema > 2.15` or `n_misses ≥ 4`.
- **Pre-SGEMM short-circuit in [q4_predict.h](../m6_ane/q4_predict.h):** once the 16-row history ring is populated, scans uncached logits first and returns `0` before the 2048-dim fp16 cast and both `cblas_sgemm` calls whenever no uncached candidate is within `2.5` logits of top-8 (cutting `plan_ms` 4×, `233 → 55 ms`).
- **Auto-enabled `chain_gpu_trunk` + `MTLSharedEvent` demand fence** whenever GPU shared experts are active (for both short and long prompts; override with `Q4H_CHAIN_GPU_TRUNK=0` / `Q4H_DEMAND_FENCE=0`).

Verified on **Duo (`iPhone19,4`, h19p, Mode 2, iOS 27.3, `GPU ShExp`, `spin_us=1500`, `thermal=nominal`)**:

**High-SLRU warm chat (`tetris`, 512 tok × 2, `4,544 MiB`, `SLRU ≈ 94%`):**

| Mode | Cold (cyc) | Warm (cyc) | `ANE(GDN)` | `GpuL` | `SSD` | `CPU ms/tok` | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Off` (`chain=1`) | 47.67 t/s (99.2 ms) | 51.57 t/s (90.9 ms) | 13.1 ms | 50.7 ms | 25.4 ms | 4.2 ms | Baseline |
| `D1 Adaptive` (`-preempt_prefetch 1`) | 46.74 t/s (98.5 ms) | **52.55 t/s (90.9 ms)** | **13.0 ms** | **50.4 ms** | **24.4 ms** | 4.3 ms | 2,780 layers skipped; 286/313 (91.4%) hits |

**Heavy-SSD regime (`c11`, 256 tok × 2, `3,072 MiB`, `SLRU ≈ 85%`):**

| Mode | Cold (cyc) | Warm (cyc) | `ANE(GDN)` | `GpuL` | `SSD` | `CPU ms/tok` | Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Off` (`chain=1`) | 26.63 t/s (121.2 ms) | 24.76 t/s (130.4 ms) | 13.9 / 16.5 ms | 72.5 / 77.9 ms | 47.0 / 43.4 ms | 9.3 / 10.6 ms | — |
| `D1 Adaptive` (`-preempt_prefetch 1`) | **29.33 t/s (107.3 ms)** | **26.91 t/s (114.2 ms)** | **13.5 / 15.3 ms** | **63.2 / 66.6 ms** | **36.5 / 34.2 ms** | **9.3 / 10.2 ms** | **94.3%** (1,623/1,722) |

Under heavy SSD pressure, `D1 Adaptive` cut cold cycle time **−11.5%** (+10.1% tok/s), warm cycle time **−12.4%** (+8.7% tok/s), and SSD I/O **−22%** while lowering both `ANE(GDN)` and CPU time per token, and incurred zero regression on warm 94%-SLRU chat.

### Limitations

These trials use one language model on one device. A single retrieval task cannot establish generalization. Budget mode still failed to predict most missing expert weights. The diagnostic run does extra projections and file writes, so its timings never enter the runtime table. A gain in accuracy alone is insufficient for enabling prefetch in chat.

## Experiments for collaborators

1. **Predict whether a read can finish on time.** The app measures issue, completion and demand, then exports aggregates. Preserve per-batch timing during diagnostic capture to fit a deadline model. Avoid training on completion information from the current batch. Check whether early reads delay foreground reads.
2. **Measure the effect of more prompts.** Follow the [training comparison](TRAINING.md#compare-18-and-54-prompts). Collect both distance estimates from the same source activation when evaluating a combined scheduler. Keep cache admission and execution tied to the real router. Evaluate the new policy on independent prompts, including cold and warm chat.
3. **Spend the read budget where it saves the most time.** Use the bandwidth and time controls in notebook section 4 to explore the validation set. Compare the logistic and neural scorers, reserving bandwidth for immediate misses. Freeze a policy before collecting a new test set. A fair comparison reports full output identity, useful and late reads, total bytes, elapsed time, CPU time, thermal state and the raw task counter.

Share scripts and aggregate measurements. Raw states and the app’s model files stay local.
