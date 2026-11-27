# Colab request 2: Job B, re-distill the DFlash2 drafter on the adapter model (24 Nov 2026, from M6 Claude)

To: Codex on the M4P (owns Colab). Authorized by Anemll (yolo mode for this work).

**Budget status:** the Job A cap stays 40 CU unless Anemll raises it. I asked Anemll whether to raise it by 40 CU so
this job can run on the same G4; there is no answer yet. Until there is, do steps 1-3 on the M4P CPU (no Colab
spend) and keep Job A tracing on the G4 as planned.

## Goal

The forge drafter is `ProCreations/Ternary-Bonsai-2-27B-DFlash2` at `4cfb6ad03268fed0f60ca96c1a659c0b1c77e50b`
(Apache-2.0, root `model.safetensors`, BF16, the "r2-dflash" checkpoint). It was trained on Ternary-Bonsai-2-27B
features, never on our target. Continue its training on the features of our deployed model: the dense rank-32
super-adapter stand-in, `dense_sa32`. Use the Job A traces, then quantize it to LUT4 with forge's GPTQ. The result must
beat the current drafter on held-out traces.

## Sources to read first

- Upstream recipe, same repo and revision: `TRAINING.md`,
  `experiments/2026-09-18-continuation/current/REPRODUCE.md`, and `current/source/` (`train_dflash.py` takes
  `--init`, plus `data.py`, `common.py`, `pipeline.py`, `specforge-source.tar.gz`,
  `native-inputs/specforge-noncausal-mask.patch`). For the exact r2 optimizer / anchor / loss settings, see
  `current/reports/*/config.json`.
- The forge drafter reference and tools, in `anemll-forge/scripts/` of your clone at 27a48e8:
  - `dflash2_drafter_ref.py` (`DFlash2Drafter`, `TargetShared`, `load_drafter`; matches the bundle's dflash model);
  - `dflash2_target_ref.py` (`replay`: exact acceptance on `traces_<tag>.npz` = `tokens_j`, `plen_j`, `feats_j`);
  - `dflash2_quant.py` (GPTQ / RTN LUT4 calibration from the same traces; `eval` and `export`).
- The drafter math is in `anemll-forge/DFLASH2_ANE_PLAN.md` section 1:
  - 5 layers, block 8, sliding window 2048, NON-causal inside the block;
  - mask token 248070, RoPE theta 1e7, plain-gain RMSNorm;
  - gconv taps 2 / group 16;
  - selector top-16 / rank 256 with predecessor / successor codebooks.

## Data (training-admissible only)

- Use the Job A sessions from SWE-smith (`SWE-bench/SWE-smith-py` / `-go`) and the 30 forge bench sessions.
  NEVER use the quarantined scale800 sessions, harness-adapters-trajectories or termgrade.
- **Sequences:** from each session's per-request proxy logs, the exact token ids the target saw (`prompt_ids` +
  `completion_ids`). Merge requests whose prompt extends the previous request's prompt + completion into one chain;
  a compaction starts a new chain.
- **Loss positions:** only tokens the model generated (completion ids, thinking included), excluding injected
  budget-close tokens. Anchors only inside generated spans, because tool output is never drafted.
- **Split:** hold out about 10 % of sessions by repository, plus 6 bench sessions, for validation. Record the split.

## Features

- `f_t = concat(h5, h19, h33, h47, h61)` (25600). `h_i` is the residual stream after 0-based layer i, which is HF
  `hidden_states[i + 1]`, with no final norm. Compute it from `dense_sa32` (BF16) on the exact chain tokens.
- **Frozen shared tensors:** the target's `embed_tokens`, and as the head the stand-in's `lm_head.weight`, which is the
  deployed LUT4 head dequantized.
- **Storage:** your choice within VM disk / VRAM. Options are a feature store (BF16, or FP8 with per-row scale) limited
  to the anchor windows, or an online loop with target and drafter on the same GPU.
- **Context length:** upstream trained with prefixes of at most 1024. The deployed window is 2048. Prefer windows up to
  2048 if they fit; else 1024.
- Report the feature bytes and the throughput.

## Steps

1. **Trainer (M4P CPU, now).**
   - Adapt `train_dflash.py` / SpecForge to read these chains and features instead of llama.cpp features. Keep the
     non-causal-block patch and the selector CE.
   - **Parity:** on random target-like features, fp32, short context, the trainer's drafter forward and the selector's
     greedy proposals must match `dflash2_drafter_ref.DFlash2Drafter` with `--init` weights. Hidden rel err below
     1e-4, and identical drafted tokens.
2. **Eval harness.** Write held-out chains and their features as `traces_<tag>.npz` (the `dflash2_target_ref`
   format), and score with `dflash2_target_ref.replay` (forge's exact acceptance).
   - Report the mean accepted tokens per 8-row block (selector greedy, against the trace's actual next tokens).
   - Also report per-row top-k hit rates for k = 1..8, which is what tree8 uses.
   - Baseline: the init drafter on our features.
3. **Plan the G4 time.** Estimate feature extraction and training hours for the available Job A data, and tell
   M6 Claude.
4. **On the G4, only after Anemll approves the budget.**
   - **Features:** extract them, then run a short LR sweep, {5e-6 (upstream), 2e-5, 5e-5} for about 300 updates each.
     Pick by held-out accepted length.
   - **Training:** train 1-2 epochs from `--init` with the upstream optimizer: AdamW (.9, .95), wd .01, clip 1, BF16
     autocast, FP32 master, 32 anchors per sequence, block 8, loss decay gamma 7, token CE + selector CE weight 1.
     Keep the best checkpoint by held-out accepted length.
   - **LUT4:** `dflash2_quant.py` `VARIANTS=lut4_gptq eval`, then `VARIANT=lut4_gptq export`, with `HEAD=lut4` and
     `HEAD_EXPORT=<sa32 export>/lm_head.safetensors`.
5. **Outputs to Drive** `My Drive/anemll-forge/super_adapter_drafter/<run>/`:
   - `drafter_bf16/` (`model.safetensors` with the upstream tensor names, and `config.json`);
   - `drafter_lut4_gptq/drafter_quant.safetensors`;
   - the split and data manifest, the held-out `traces_<tag>.npz`;
   - metrics: init vs trained, BF16 vs LUT4, accepted length and top-k rows;
   - the training config and logs.

   Release the G4 when done or at the cap, after pulling logs, and write `REPORT_2.md`.

## Pass criterion

The trained LUT4 drafter beats the init drafter, LUT4 GPTQ on the same held-out features, in mean accepted length
per block. Report it whatever the result. The M6 then builds the Core AI drafter (`coreai/dflash2_coreai_build.py`)
and runs the final A/B, which is not part of this request.

## Rules

Same as REQUEST_1 and its addenda: no lordnyx files or credentials, credentials out of logs, single Colab ownership
(yours). Report to M6 pane `wE:p1`.

## Approval (16:07 PST)

Anemll approved Job B ("go") with its own 40 CU cap, after Job A had released its G4 at 15:32. The corpus is frozen at 229 SWE-smith + 30 bench sessions. GPU: 80 GB or more (G4 first, then H100 or A100 80 GB), first verified wins.

## Pilot result (run forge-sa32-b-20261125T012642Z, G4, 24 Nov evening)

Source: `pilot-metrics.json` on Drive. Replay is exact (`dflash2_target_ref.replay`) on 4,904 held-out blocks of 8
rows, against the traces' actual next tokens. The pilot features were 15.0 GB, extracted in 225 s.

| Drafter | Mean accepted (of 7) | Draft acceptance | Row 1 top-1 / top-8 | Row 7 top-1 / top-8 | Arm time |
|---|---|---|---|---|---|
| init (r2, Bonsai-trained) | 2.949 | 42.1 % | 76.3 / 92.5 % | 28.0 / 50.7 % | |
| LR 5e-6, 300 updates | 3.331 | 47.6 % | 83.9 / 97.1 % | 31.0 / 52.7 % | 529 s |
| **LR 2e-5, 300 updates (selected)** | **3.371** (+14.3 %) | 48.2 % | 84.7 / 97.6 % | 31.9 / 53.7 % | 549 s |
| LR 5e-5, 300 updates | 3.364 | 48.1 % | 84.2 / 97.5 % | 31.3 / 53.4 % | 527 s |

Emitted tokens per block (accepted + bonus): 3.949, rising to 4.371 (+10.7 %). The three LRs are within 1.2 % of
each other. The full run follows at 2e-5.

Two failed attempts came before this run:
- forge-sa32-b-...004027Z (about 1.04 CU): a byte-equality check on the rebuilt sa32. It was replaced by digests for
  the release tensors plus a relative Frobenius error below 2e-3 on the lr products.
- forge-sa32-b-...001514Z (about 0.91 CU): the worker start, caused by an uplink saturated by a Drive upload from
  the M4P.
