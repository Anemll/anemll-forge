# Training the Duo predictor to read experts two layers ahead

**Pause D2 prompt expansion at 54.** The aligned 18-prompt model found slightly more useful experts on six Duo traces than its 54-prompt counterpart at the same read budget. Keep the current phone defaults. The next experiment should compare one-layer prediction (D1) on the saved features. Use CPU for these small classifiers.

## Should we train on more prompts?

The [new Colab study](duo_d2_v3_colab.csv) and [Duo replay](duo_d2_v3_replay.csv) show little benefit from adding 36 families for two-layer prediction (D2). Each model selects the same number of experts in each layer and verification pass as the original D1 weights reused at distance two, with a cutoff of 0.55 and up to eight reads. Compare rows within each column. The workloads differ between Colab and Duo.

| Training families | Network | Colab useful / 5,574 | Duo useful / 5,643 | Duo precision | Duo unused MB |
| --- | --- | ---: | ---: | ---: | ---: |
| Phone D1 reused | 17 → 16 → 1 | 4,124 | 4,063 | 72.00% | 1,614.33 |
| Original 18 | 17 → 16 → 1 | 4,110 | 4,047 | 71.72% | 1,630.00 |
| Aligned 18 | 17 → 16 → 1 | 4,134.7 | 4,075 | 72.21% | 1,604.12 |
| Aligned 54, same training row count as 18 | 17 → 16 → 1 | 4,133.3 | 4,077 | 72.25% | 1,602.95 |
| Aligned 54, all rows | 17 → 16 → 1 | 4,134.3 | 4,070 | 72.12% | 1,608.10 |
| Aligned 18 | 25 → 16 → 1 | 4,153.3 | 4,079 | 72.28% | 1,597.98 |
| Aligned 54 | 25 → 16 → 1 | 4,157.7 | 4,080 | 72.30% | 1,599.20 |
| Aligned 18 | 25 → 32 → 16 → 1 | 4,167.0 | 4,087 | 72.43% | 1,592.25 |
| Aligned 54 | 25 → 32 → 16 → 1 | 4,173.0 | 4,084 | 72.37% | 1,593.14 |

**What changed.** With 17 features, moving from the original 18 to the aligned 18 recovered 28 useful reads on Duo. Increasing the training set to 54 added two at equal training rows and lost five with all rows. The 1,377-parameter network gained six on Colab and lost three on Duo. Its 18-family version recovered 24 more useful reads than the original phone scorer, just 0.43 percentage points of precision. These are replay results. They do not measure speed, arrival deadlines or energy.

**What the study covers.** Colab reports the mean of seeds 42, 43 and 44 for the aligned networks. The two frozen controls have one result each. The four test captures cover 17,432 misses. The exported networks use seed 42. Duo replay uses 5,548 forecasts and 13,423 actual misses across code, prose and retrieval at both draft limits. Code and prose appear in Colab validation. Retrieval has guided tuning. Reserve new phone prompts for any release decision.

The V3 manifest contains 62 cold captures across 61 families. Training has 54 distinct families with one width each, 27 at MTP5 and 27 at MTP11. The 18-family subset splits 9 and 9. Validation has four families. Test has three, including the 17,847-token retrieval at both widths. The collector uses ranked top-16 prompt routes, passage reranking and the Duo cache simulator. This leaves the [paired-width comparison](#compare-18-and-54-prompts) and warm multi-turn evaluation open.

**Next experiment.** Preserve the 62 D1 and 62 D2 feature files, manifest and any retained test traces before releasing the A100. The collector removes raw train and validation traces after extraction. Fit D1 on the same 18 and 54 families on CPU, freeze validation thresholds for three reads and compare with the original D1 on identical phone masks. Report useful reads that arrive before demand and wasted bytes. Measure a candidate on new Duo prompts before changing chat. Static calibration requires the underlying early and actual router scores. Check those inputs are available before scheduling it.

### Earlier six versus 18 prompt study

The original Colab `ablation_results.csv` gives the following results for two-layer lookahead (D2), a cap of eight reads and a 17 → 16 → 1 network. MTP5 and MTP11 allow up to five and eleven draft tokens respectively. Each row uses its own validation cutoff. The Raft task tests transfer to a different prompt family.

| Validation precision target | Training prompts | Cutoff | MTP11 useful / reads | MTP11 unused MB | MTP5 useful / reads | MTP5 unused MB | Raft recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 80% | 6 | 0.56 | 1,048 / 1,201 | 154.49 | 1,176 / 1,353 | 176.25 | 21.58% |
| 80% | 18 | 0.58 | 1,093 / 1,258 | 167.31 | 1,172 / 1,344 | 173.74 | 22.72% |
| 87% | 6 | 0.69 | 889 / 982 | 93.81 | 973 / 1,081 | 108.30 | 17.37% |
| 87% | 18 | 0.71 | 932 / 1,039 | 108.04 | 959 / 1,055 | 97.50 | 18.09% |

At the 80% target, training on 18 prompts found 45 more useful MTP11 reads while issuing 57 more. MTP5 found four fewer and saved 2.51 MB of unused traffic. The reported 39% reduction in MTP5 waste (284.96 to 173.74 MB) compares the original **one-layer** weights reused at distance two with dedicated D2 weights. It combines a change of training target, data and cutoff. These results motivate a [controlled comparison](#compare-18-and-54-prompts).

## What transferred to the phone

For **one-layer lookahead** (D1), the A100 experiment compared six and 18 training prompts on the same iPhone MTP5 trace. At three reads per layer and a 0.55 cutoff, precision rose from 75.8% to 80.6% and unused traffic fell from 131.6 to 90.3 MB. Correct reads also fell from 420 to 391. Both networks used 17 features.

For the follow-up, Duo projected the current state at layer L through the router at L+2. Each forecast sees the target cache before admission and the last 16 completed rows for that target. The real router supplies labels after its layer runs. The test covers three prompts at two draft limits, with 5,548 forecasts and 13,423 actual cache misses. The code and prose prompts were used in validation. The long retrieval prompt has been used for engineering decisions. Reserve new prompts for a final decision.

**Matched reads** means every model issues exactly as many reads for each layer and verification pass as the original scorer at 0.55, capped at eight. This keeps the cost of reading weights fixed within each forecast. Precision is useful reads divided by attempts. Recall includes unreachable misses in layers 0 and 1. All MB are decimal.

| Training and network | Useful / attempts | Precision | Recall | Unused MB |
| --- | ---: | ---: | ---: | ---: |
| Phone D1 weights reused for D2, 17 → 16 → 1 | 4,063 / 5,643 | 72.00% | 30.27% | 1,614.33 |
| A100 D2, 18 prompts, 17 → 16 → 1 | 4,047 / 5,643 | 71.72% | 30.15% | 1,630.00 |
| A100 D2, 18 prompts, 25 → 16 → 1 | 4,076 / 5,643 | 72.23% | 30.37% | 1,603.22 |

The larger feature set gained 13 useful reads. This small difference across three prompts is insufficient evidence for a chat default. [All replay rows](duo_d2_replay.csv) include both fixed and matched budgets. The long prompt alone shows why the distinction matters.

| 17,847-token retrieval | Cutoff | Useful / attempts | Precision | Recall | Unused MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| MTP11, original | 0.55 | 312 / 432 | 72.2% | 23.4% | 120.21 |
| MTP11, D2 17 features | 0.58 | 314 / 449 | 69.9% | 23.6% | 134.88 |
| MTP11, D2 25 features | 0.51 | 332 / 459 | 72.3% | 24.9% | 124.54 |
| MTP5, original | 0.55 | 343 / 526 | 65.2% | 26.9% | 183.74 |
| MTP5, D2 17 features | 0.58 | 265 / 385 | 68.8% | 20.8% | 121.05 |
| MTP5, D2 25 features | 0.51 | 271 / 357 | 75.9% | 21.3% | 82.64 |

At equal reads on MTP11 retrieval the three models found 312, 308 and 315 useful weights. On MTP5 the counts were 343, 338 and 338. The 25-feature model here has one hidden layer. The later Phase A export also supplied the original 25 → 32 → 16 → 1 network. It found 318 and 333 on these two traces and 4,060 across all 5,643 reads. Its [replay rows](duo_d2_replay.csv) use the name `mlp32x16_25`.

### How much can better ranking recover?

**At the original 5,643 reads, even perfect ranking of the 12 candidates would reach only 86.00% precision on these six traces.** The 87% target needs at least 4,910 correct predictions. Only 4,853 are possible with the original read count in every forecast. A stricter cutoff can still reach higher precision by issuing fewer reads. Report coverage alongside precision.

The [breakdown by prompt and pass](duo_d2_limits.csv) assigns each of the 13,423 misses to one row below. Both columns use the original scorer at 0.55 to set the read count for each layer and pass. The second column reranks 64 candidates using those same counts. The calculation assumes every useful read finishes on time.

| Where the misses fall | 12 candidates | 64 candidates |
| --- | ---: | ---: |
| Correct predictions with the original weights | 4,063 | 4,061 |
| Additional correct predictions possible at fixed counts | 790 | 1,077 |
| Further recoverable misses if each forecast can use all eight reads | 3,596 | 6,022 |
| Candidates beyond eight reads even with perfect ranking | 68 | 377 |
| Missing experts outside the candidate list | 3,793 | 773 |
| Layers 0 and 1, unreachable at distance two | 1,113 | 1,113 |

Widening the shortlist exposed 3,020 more misses and produced two fewer correct predictions. The theoretical maximum at fixed counts rose by only 285, from 4,853 to 5,138. On MTP11 retrieval alone, the original network found 312 of 432 with 12 candidates and 311 with 64. **Keep the shortlist at 12 for the prompt-count experiment.** Then test whether a scheduler can move reads to layers where the current budget misses useful experts. Train any wider scorer on the expanded candidate set and measure its extra CPU cost separately. The hindsight counts are diagnostic only. Never use future misses as inputs to the scheduler.

### Signed Duo timing

One [pair on the same signed 0.1.3 build](../ios_qwen4_verify/DUO_D2_TRANSFER.csv) used MTP11, eight reads per layer and two layers of lookahead. All 48 output tokens matched. The phone went from fair to serious thermal state in both launches. This is a separate experiment from fixed-trace replay, so the routing and cache counters can vary. The first launch after installation is excluded from the pair. It started with 112,149 page-ins, compared with 651 and 676 in the pair.

| Phone policy | Ready / issued | Unused MB | Trunk read ms | Prefill tok/s | Cold decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original at 0.55 | 315 / 436 | 121.10 | 363.73 | 648.29 | 37.85 |
| Dedicated D2 at 0.58 | 327 / 464 | 137.57 | 360.56 | 647.66 | 37.80 |

All useful reads arrived on time. D2 added 12 useful reads and 16.47 MB of unused traffic. The raw decode task counter changed by less than 0.1%. This pair shows no measurable speed or energy advantage. Keep the predictor opt-in.

## Align the training data

V3 used [duo_cache.py](duo_cache.py) to reproduce the Duo retrieval policy in the Colab collector. Preserve the original run as a control. Check these three inputs when collecting new traces.

| Input | Original Colab run | Duo retrieval configuration |
| --- | --- | --- |
| Capacity | Nearly uniform slot count across layers | 4,160 MiB, per-layer weights and 256-byte projection alignment. MTP5 has 74–138 slots per layer, 4,449 total. MTP11 has 96–137, 4,444 total. |
| Initial cache | Whole-prompt counts and frequency-dependent initial scores | Last 40 rows, ranks 9–16, up to four extra admissions, optional 48-row passage reranking in layers 0–11. Seed up to 96 slots in reverse rank order with score 1. |
| Verification | Counter increases by one per batch, lowest frequency class evicted | Pin the union of all top-eight IDs. Promote hits in first-use order, then admit misses in ascending ID order. Add 4 per distinct expert, advance by actual rows, decay with half-life 128, evict the eligible class head with greatest age divided by 2 to the power of its class. |

The helper matched the native slot totals at both widths. On six phone routing sequences, Python and the C++ cache agreed on all 5,840 post-batch masks when initialized with the same synthetic seeds. This checks eviction logic. The trace stores cache membership, so it cannot recover the original seed order or prove that a simulated prompt produced the same initial cache.

### Check the simulator before using GPU time

Run this from the directory containing `duo_cache.py` with Python and NumPy. The toy layer should produce four misses on the first batch and one on the second. It checks seeding, pinning and eviction with no traces or model weights. The pilot still needs the real per-layer sizes and routes.

```sh
python3 - <<'PY'
import numpy as np
from duo_cache import ClassLRUSim

cache = ClassLRUSim(12)
cache.seed_prefill(np.tile(np.arange(16), (40, 1)), seed_cap=96, extra=4)
assert list(cache.resident) == list(range(11, -1, -1))
misses = []
for top8 in ([[11, 9, 8, 15, 14, 13, 12, 3]], [list(range(8, 16))]):
    before = cache.cache_mask()
    expected = int((~before[np.unique(top8)]).sum())
    misses.append(cache.access_batch(top8))
    assert misses[-1] == expected
assert misses == [4, 1] and cache.clock == 3
print("Cache check passed", misses)
PY
```

### Checks for a new capture

1. Version the capture and output directories together. The earlier collector skips a prompt if both NPZ files already exist. Require every expected prompt and split to be present. Store the model and tokenizer hashes, prompt family, exact input length, seed, draft cap, cache version, and actual verification widths.
2. Keep V3's top 16 for the final 40 prompt rows and top eight for the selected passage. The original `Q4TRV1` kind-1 records store only the top eight IDs. The old extractor sums them across the prompt, so the old NPZs cannot supply ranks 9–16 or the original seed order. Preserve prompt token IDs locally long enough to compute the passage. Tag any top-eight-only approximation separately and set `extra=0`.
3. Derive the per-layer slot array for each draft cap. A maximum of 11 proposals allows 12 verification rows. Use the actual row count for each batch, including rejected drafts. Match Duo's 32,768-token context and 48 output tokens for retrieval. The A100 test used 24,576 and 64 respectively. The phone’s reference MTP11 widths were 12, 12, 11, 7, 9 and the commits were 12, 12, 8, 6, 9. Log differences in generated continuations and batching. Preserve the native rollout of each engine.
4. Before a long run, verify masks, layer sizes, seed fill, misses by pass, and feature order on a small example. Use the hardware mask for phone evaluation. Label simulated masks separately. On the MTP11 phone trace above, verification recorded 477, 318, 267, 106 and 165 misses. Expect different counts when the prompt, outputs or weights differ.

The following fragment replaces the cache initialization and update inside the extractor. It expects one layer’s ranked IDs per row, sorted by descending score with lower expert ID breaking ties. `recent` contains the last 40 rows of the final tile. `passage_routes` holds the selected span for the first twelve layers when available. The helper models the cold retrieval configuration. Short prompts can fill the cache through ordinary prefill, and warm turns must carry their existing cache forward. Keep those cases separate.

```python
from hashlib import sha256
from duo_cache import ClassLRUSim, DIVERSE_LAYERS, compute_layer_slots, passage_start

diverse_slots = 0  # Keep the original layout for the 18 vs 54 comparison.
slots = compute_layer_slots(exp_bytes, cache_mib=4160, rows=n_max + 1,
                            diverse_slots=diverse_slots)
caches = [ClassLRUSim(n) for n in slots]
start = passage_start(prompt_token_ids)
for layer, cache in enumerate(caches):
    passage = passage_routes[layer] if start is not None and layer < 12 else None
    cache.seed_prefill(recent[layer], passage=passage, seed_cap=96, extra=4,
                       diverse=bool(diverse_slots) and layer in DIVERSE_LAYERS)

mask_hash = sha256()
for batch in verification_batches:
    assert len(batch) == len(caches) == 40
    for layer, cache in enumerate(caches):
        top8 = batch[layer]  # shape [actual_rows, 8]
        before = cache.cache_mask()
        mask_hash.update(before.astype("uint8").tobytes())  # 256 bytes, in expert ID order
        # Save this mask and the actual IDs for labels before mutating the cache.
        record_routes(layer, before, top8)
        misses = cache.access_batch(top8)
print("Ordered pre-demand mask SHA-256", mask_hash.hexdigest())
```

## Compare 18 and 54 prompts

This paired-width design is an optional follow-up if width-specific behavior merits more collection. V3 captured one width per training family. First reuse those 54 captures. Completing both widths would need 54 complementary training captures if each existing capture passes the checks below. Both sets should share a frozen validation set and a final phone test set. Count a conversation once across all turns and widths.

| Run | What to collect or fit | Check before continuing |
| --- | --- | --- |
| Pilot | One retrieval prompt at both draft caps with the new collector | Replay identical seed order and verification IDs through both cache implementations. Compare the mask **before every layer** and the misses after each pass. Investigate any mismatch on identical inputs. |
| Aligned 18 | Capture both widths for each of the original 18 training families. Reuse the pilot if it belongs to the training set and its configuration matches. | Verify 36 complete cold captures, separate any warm continuations, and save the 17-feature baseline predictions on validation. |
| Aligned 54 | Reuse all 36 captures and add 36 new families at both widths. | Verify 108 complete cold captures in total. Check that no training family occurs in validation or test. |
| Evaluation | Replay both scorers on exactly the same held-out phone traces. | Report useful reads at matched counts and unused MB at each frozen cutoff. Report MTP5 and MTP11 separately. Time candidates on the phone only after replay. |

If the pilot disagrees on identical inputs, fix the simulator before spending more A100 time. Different engines can produce different continuations on the same prompt. Use each engine’s own routes and cache labels for training and keep its provenance with every example.

1. **Freeze the control.** Save the original 18-prompt A100 predictions. Regenerate those same prompts with the aligned collector. Train the original 17 → 16 → 1 architecture again. This comparison estimates the effect of the cache simulation.
2. **Expand by 36 independent prompt families.** A proposed split is 12 multi-turn coding and debugging conversations, 12 long retrieval or document questions at 16K–32K, and 12 varied chat, non-English or structured-output tasks. Include edits to earlier answers. Balance MTP5 and MTP11 within each group and report their results separately. Keep all turns, paraphrases and draft widths from a family in one split. Record cold versus warm cache state.
3. **Isolate prompt count.** Use the same 18 families as a subset of the 54. Keep quantization, decoding, split, row weighting, architecture, optimizer, shortlist of 12 and read cap of eight fixed. Compare at equal training rows as well as all rows. Repeat with the same seeds, for example 42, 43 and 44, and summarize variability by prompt family. Fit normalization on training rows only.
4. **Separate ranking and scheduling.** Tune cutoffs on validation for the 80% and 87% precision targets. Report when either is infeasible. Freeze them before replay on new phone prompts. Compare each candidate at its own cutoff and at matched per-forecast read counts. Slice by first pass versus later passes, width, cache state and task. For D2, count all 40 layers in the recall denominator and use layers 2–39 for predicted bytes.
5. **Try more features after the data comparison.** Compare 17 → 16 → 1, 25 → 16 → 1 and 25 → 32 → 16 → 1 on identical examples. Export every network's folded weights, biases, ordered feature names, cutoffs by read cap, split manifest, scorer version and SHA-256 hashes. Confirm that a fresh process can reproduce the CSV from each exported model. Keep the GPU responsible for trace collection. The small classifiers can be fitted and replayed on CPU.
6. **Measure on the phone.** Compare useful reads ready by demand, wasted MB, foreground read time, time waiting for the GPU, first-pass latency, cold and warm tok/s, CPU time and raw task counters. Alternate order on the same signed build and separate the first post-install launch. Require the same output and comparable thermals. Keep the feature experimental until a repeatable latency or traffic improvement survives held-out prompts without a material energy regression. Raw task counters cannot establish battery savings.

### Keep cache and scheduling changes separate

Use 96 as the per-layer seed limit for both training sets. Record it separately from the 4,160 MiB capacity. A different seed limit changes the initial cache, the eligible candidates and the labels. To test sensitivity to a limit of 72, replay both frozen models on the same new masks. Pass `seed_cap=72` to `seed_prefill` and `--seed-limit 72` to the device benchmark. A stored cache mask alone cannot reproduce a different initial fill.

**Keep `diverse_slots=0` for the training comparison.** In the [Duo cache trials](../ios_qwen4_verify/DUO_DIVERSE_CACHE.csv), trials 2 and 3 used the same 17,847-token prompt, 25% draft weight limit, verification widths and output. Giving layers 0, 14 and 39 up to 160 slots each changed misses from 1,348 to 1,271. That changes the labels before any new training. The trials used one-layer prediction and measure the effect of cache policy on this workload.

For a separate MTP11 replay, set `diverse_slots=160` above and pass `--diverse-slots 160 --seed-limit 96` to the benchmark. The simulator redistributes the same byte budget, keeping at least 96 slots in every layer. The three selected layers admit ranked candidates from the last 40 rows up to their capacity. The other 37 retain the ordinary seed limit. To reproduce trial 4, change both `seed_cap` and `--seed-limit` to 84. Check the realized fills against `seed0`, `seed14`, `seed39` and `regular`. The simulator assumes enough free memory to admit the ranked candidates. If the device limited the fill, use the recorded masks for evaluation.

Keep the demand reader fixed while comparing weights. With `--parallel-demand`, the reader starts as soon as the router assigns slots. The control starts after the first GPU submission for that layer. A weight can therefore count as late under one policy and on time under the other. For a scheduling comparison, freeze the predictor and compare the time the host waits for reads, the time before GPU execution and the full reply time. The worker's elapsed time overlaps other work.

Use the original top eight draft experts for both training sets. Leave `--draft-drop-pct` and `--draft-miss-cap` unset. Record any draft policy change as a separate experiment and recapture its routes. In the [draft weight trials](../ios_qwen4_verify/DUO_DRAFT_MASS.csv), the control and the 25% limit produced the same text, but the last two passes committed 6 and 9 tokens versus 7 and 8. The change affects the examples available to the next-layer predictor.

Keep the attention kernel fixed as well. Use the default 32-key normalization (`--norm64 0` in `benchmark.py`) for the phone comparison. In a separate [Duo attention experiment](../ios_qwen4_verify/DUO_NAX_NORM.csv), trials 2 and 4 emitted the same 48 tokens and verified the same batch widths. Changing prefill normalization changed the initial cache fill from 3,243.2 to 3,258.4 MiB and the speculative read count from 351 to 359. The output hash alone cannot establish identical training examples. Save the attention mode, per-pass widths, commits and a digest of the ordered cache masks alongside each capture.

## Reproduce the D2 replay in the iOS repository

Work from `research/qwen4/expert_prefetch`. Follow the diagnostic build instructions in the README. Set `MPSGRAPH_ANE_BONDED_COMPILE_MODE=2` before CoreAI compilation and at runtime. Verify every h19p manifest after compilation and before testing. Use fresh output directories. Raw traces contain activations and stay local.

```sh
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
python3 capture.py --device "$DEVICE" --distance 2 --wide --out local/d2-11 code prose prefill18k
python3 capture.py --device "$DEVICE" --distance 2 --out local/d2-5 code prose prefill18k
xcrun clang++ -O3 -std=c++17 replay.cpp -framework Accelerate -o local/replay
for dir in local/d2-11 local/d2-5
do
  python3 routes.py --distance 2 --out "$dir" "$dir"/*.bin
  python3 check_native.py local/replay predictors.json "$dir" "$dir"/*.bin
  python3 check_native.py local/replay predictors_d2.json "$dir" "$dir"/*.bin
  python3 replay_d2.py "$dir"/*.bin > "$dir/replay.csv"
  python3 replay_d2.py --limits "$dir"/*.bin > "$dir/limits12.csv"
  python3 replay_d2.py --limits --pool 64 "$dir"/*.bin > "$dir/limits64.csv"
done
```

The two limits files contain one total and one row per verification pass for each prompt. Sum only the `batch=total` rows across the two draft widths. Label each input with its MTP cap before combining results. Keep the candidate counts separate. The original 12-candidate run should reproduce the `reuse,wide` reads and useful counts in the replay CSV for the same captures.

For the original Phase A models add `--extra "$RUN/predictors_d2.json"`, using the A100 export. The repository's normalized JSON contains only the original dedicated 17-feature scorer compiled into the app. The diagnostic tag `Q4DIST02` stores projected logits for source layers 0–37. The ordinary one-layer readers reject it.

For V3, point `RUN` at the downloaded study directory. The full export SHA-256 is `3c147314c5ad32c6f76af0a3b767eb2186b754f3c032a103ca54a9e8e4087a63`. Run both widths separately.

```sh
for dir in local/d2-11 local/d2-5
do
  python3 replay_d2.py --extra "$RUN/predictors_d2_v3_full54.json" "$dir"/*.bin > "$dir/v3.csv"
done
```

The replay reads all seven canonical entries under `models` and their own cap-eight cutoffs. In the full bundle, the aliases starting with `d2_all18_` actually refer to 54-family weights. For example, the larger 54-family model uses 0.54 and 0.65, while its aligned 18-family counterpart uses 0.58 and 0.69. The separate `predictors_d2_v3_ctrl18.json` reproduced the three aligned 18-family models exactly. Use `matched` rows for challengers and `reuse,wide` for the control. The [study CSV](duo_d2_v3_colab.csv) preserves separate seeds. Filter to `ALL_TEST` for totals so the per-prompt rows are counted only once.

**Native check.** The two aligned 305-parameter headers declare `q4_predict`. For an isolated native replay, use `q4_predict::d2` in a temporary header to avoid colliding with the D1 names. Each header matched Python on all 5,548 forecasts at both exported cap-eight cutoffs, with output capped to three and eight. These checks leave the app weights unchanged. The benchmark commands below time the original D1 and original D2 scorers.

Reinstall the signed Release build without tracing and verify the manifests again. Run each command on a cool device with a fresh log name. The original model uses 0.55 for `wide`. The dedicated D2 model uses 0.58 for `wide_d2` and 0.71 for `history_d2`. These thresholds were chosen on A100 validation data and do not guarantee phone precision.

```sh
python3 benchmark.py wide local/control.log --mtp 11 --nax-verify --distance 2 --read-cap 8 --device "$DEVICE"
python3 benchmark.py wide_d2 local/d2.log --mtp 11 --nax-verify --distance 2 --read-cap 8 --device "$DEVICE"
python3 benchmark.py history_d2 local/d2-strict.log --mtp 11 --nax-verify --distance 2 --read-cap 8 --device "$DEVICE"
```
