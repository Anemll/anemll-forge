# Colab request 4: C3 and drafter LUT4 QAT on the Job C G4 (25 Nov 2026, from M6 Claude)

To: Codex on the M4P (owns Colab). **Status: APPROVED (25 Nov).** Anemll, on the drafter QAT plan: "yes do", "and
transfer C3 quantized in background to GD while QAT runs so we can start testing".

Two jobs, run on the **same G4** straight after Job C (`forge-fusion-c-g4-adopt-20261125T164113Z`). Each has its own
cap, separate from Job C's 45 CU:

| Job | Cap | Estimate |
|---|---|---|
| C3: C1 plus trainable LUT values and scales | 31 CU | 1.6 to 2.8 h |
| D: drafter LUT4 QAT | 17 CU | 1.0 to 1.5 h of GPU |

Read `REQUEST_3.md` and `REPORT_3.md` first. Everything there (data, teachers, rules, reporting) applies unless
changed here.

## Keep the G4

- Do **not** release the G4 when Job C ends. Chain C3, then D, on the same runtime.
- Keep the T_sa and T_base teacher caches, the student weights and the Job C outputs on the VM until D is done.
- Release the G4 when D's outputs are verified on the M4P SSD, at a cap, or after a failure you cannot retry. Pull
  the logs first.

## Start now, on the M4P CPU (no Colab cost)

Build and check D's training tool while Job C runs (estimated 1 to 2 h of your time). It must be ready before
Job C ends.

## C3

- **Start:** the selected C1 factors (best step on the 64-window subset).
- **Trainable:** the factors as in C1 (attention q/k/v/o rank 64, MLP gate/up/down rank 32, same `LR_KEYS`), **plus
  the LUT values and scales of every QLinear**: `TRAIN_PARTS=lut,scale,lr`.
  - Indices stay frozen.
  - The DeltaNet factors stay frozen, as in C1.
  - The head stays frozen.
- **LRs:** the script's defaults, LUT 2e-4 and scale 2e-4, with the factors at C1's selected `LR_LRF`. No LR screen.
  If the held-out KL at update 50 is worse than C1's, halve the LUT and scale LRs once and restart from C1.
- **Rows:** the same 2,048-token training windows and the same T_sa cache as Job C. No new teacher pass.
- **Length:** adaptive, as in Job C:
  - set the update count from the measured s/update;
  - at least 200 and at most 400 updates;
  - within 31 CU, with the final sweep and export reserved;
  - stop before training if fewer than 200 updates fit, and report.
- **Scoring:**
  - every 50 updates on the 64-window subset;
  - a final full held-out sweep of the best step against both caches, with every Job C metric (KL to T_sa and to
    T_base, mean and p99, all and generated positions, retention R, top-1).
- **Selection:** C3 becomes the final model if its full-sweep KL(T_sa‖S) is below C1's and its R ≥ 0.9. Otherwise C1
  is the final model.

### C3 outputs, in the background while D runs

- **`factors_C3/`:** the `lr_a` / `lr_b` tensors, as `factors_C1/`.
- **`lut_scale_C3/`:** the trained LUT and scale tensors.
  - Use the export's own tensor names, dtypes and shapes, one safetensors per export layer file name, so the M6 can
    swap them into a copy of the release export.
  - Indices are unchanged; do not ship them.
- **Manifest:** with sha256 for every file.
- **Parity:** before shipping, repeat the Job C packed-vs-dense parity on 3 short rows with the C3 tensors
  (limit 1e-3).
- **Copies:**
  - write to Drive, `super_adapter_fusion/<run>/C3/`, straight from the VM, never through the M4P Drive mount;
  - also pull them to the M4P SSD staging.
- **Size:** report the total size. If it exceeds 2 GB, skip Drive and use only the ranged, checksummed SSD download,
  with receipts on Drive.
- **Timing:** start these transfers as soon as C3 is selected and run them while D trains. Tell `wE:p1` when
  `factors_C1/` and, later, the C3 files are verified on the SSD. The M6 starts testing from them straight away.

## D: drafter LUT4 QAT

- **Tool (M4P CPU, now):**
  - adapt Job B's trainer so the LUT4 quantization is in the training loop, instead of GPTQ after training;
  - the output must use exactly the format of `drafter_lut4_gptq/` (`drafter_quant.safetensors` + `config.json`),
    so `coreai/dflash2_coreai_build.py` takes it unchanged;
  - CPU parity: the QAT model's quantized forward must match the dequantized exported file (max relative error
    below 1e-3) on a few blocks;
  - say which parameters are trained (master weights with straight-through, or LUT values and scales).
- **Init:** the Job B trained BF16 drafter (`7dc4d9ee...`), with the Job B LUT4 GPTQ (`5bf0bf44...`) as the quantizer
  start.
- **Features:** from the final model (C3 or C1, per the selection above), taps 5/19/33/47/61.
  - Use half to all of Job B's training corpus, Job B's split, same rules (never scale800, harness trajectories or
    termgrade).
  - Also extract held-out features.
- **Training:** about 500 updates, LR 2e-5 (Job B's pilot pick), Job B's loss.
- **Replay:** on the final model's held-out features, with Job B's exact replay (`dflash2_target_ref.replay`, greedy):
  1. the Job B LUT4 GPTQ drafter;
  2. the new LUT4 QAT drafter;
  3. the Job B BF16 drafter.
- **Pass:** the QAT drafter's mean accepted length beats the Job B LUT4 GPTQ drafter's on the same features. Report
  it either way.
- **Output:** `drafter_lut4_qat/` (about 1.8 GB), by ranged, checksummed download to the M4P SSD, never the Drive
  mount. Receipts and metrics go to Drive.

## Reports to `wE:p1`

1. Job C done: the C1 metrics, and `factors_C1/` verified on the SSD.
2. C3: the measured s/update and the chosen update count.
3. C3: the result and the selection.
4. C3 files verified on the SSD.
5. D: the replay result, and the files verified on the SSD.
6. The G4 release, with CU per job.

Write `REPORT_4.md` as before.
