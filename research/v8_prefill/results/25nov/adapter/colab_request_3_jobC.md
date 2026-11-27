# Colab request 3: Job C, fuse the super-adapter into the low-rank factors (25 Nov 2026, from M6 Claude)

To: Codex on the M4P (owns Colab). **Status: APPROVED (25 Nov).** Anemll: "schedule Job C plan (adapter fusion) to
m4p colab immediatly". Cap 45 CU as proposed below, Job C's own budget. Defaults stand: wiki rows OFF, C3 OFF.

**Run order:**
1. Step 0 (CPU preflight on the M4P) first.
2. If parity passes and the estimate fits the 45 CU cap, go straight on to the G4. No second approval is needed.
3. Stop and report to `wE:p1` instead if:
   - parity fails;
   - the estimate exceeds the cap (then propose cuts);
   - or anything in the plan cannot be done as written.

This is "Job C" from `REQUEST_1.md` ("train only the fp16 low-rank factors, target weights frozen, against BF16 +
adapter"), which was never started. Read `REQUEST_1.md`, `REQUEST_2.md` and `REPORT_2.md` first.

## Goal

Make the super-adapter build nearly as fast as the release while keeping the adapter's behaviour, with **no
re-quantization**: the 3-bit indices, LUTs and scales stay exactly as released. Only the fp16 low-rank factors change.

| build | attention q/k/v/o factors | MLP gate/up/down factors | extra bytes per token over the release | decode vs release |
|---|---|---|---|---|
| release | rank 64 (error correction) | none | 0 | baseline |
| served now, `v8_dec8ts_sa` (`release_vq3pA_sa_p64`) | rank 192 = release 64 + adapter 96 + 32 zero pad | rank 96 | +952 MiB | measured -5 to -12 % |
| planned without Job C (`release_vq3pA_sa32_p64`) | rank 128 = 64 + 32, padded | rank 32 | +344 MiB | estimate -2 to -4 % |
| **Job C target** | **rank 64, the release's own shape** | rank 32 | **+264 MiB (about +1.9 %)** | estimate -1.5 to -3 % |

"Fusion" here means: per attention matrix, the release's correction and the adapter become ONE rank-64 factor pair,
fitted, then trained end to end. It is not a merge into the 3-bit weights (the adapter's 0.1-0.2 % weight change is far
below the 21-42 % quantization error and would be lost). The MLP keeps a rank-32 path, trained the same way.

## Teacher and student

- **Teacher T_sa:** `Qwen/Qwen3.8-27B` BF16 at `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` plus
  `harness-hub/Qwen3.8-27B-super-adapter` at `3358a715` as an **unmerged** PEFT LoRA (r 96, alpha 192, scale 2.0).
  Do not merge it into the BF16 weights: a 0.1-0.2 % change is close to BF16 rounding.
- **Teacher T_base:** the same model without the adapter, on the held-out rows only (for the retention metric).
- **Student:** `anemll-forge/scripts/qwen38_qat_kl.py` from your clone at 27a48e8. It already does what we need:
  - QLinear per exported matrix: frozen uint8 indices, vector-LUT MLP, online Hadamard, factors applied to the
    unrotated input (the export's convention);
  - `TRAIN_PARTS=lr`: trainable fp32 masters of `lr_a` / `lr_b`, nothing else;
  - teacher cache over top-K plus a tail bucket, held-out best-step selection, `check` parity mode, long rows
    (`teacher_long`, `LONG_EVERY`);
  - it exports the same file format the Core AI builder reads.
- **Code changes** (keep them small, record the diff):
  1. teacher stage: `TEACHER_ADAPTER=<peft dir>` wraps the BF16 model with PEFT (no merge);
  2. training rows from the Job B chains (see Data);
  3. `LR_KEYS=<regex>`: train only the factors of matching matrices. Main arm: attention `self_attn.*` and MLP
     `gate|up|down`; the DeltaNet factors (`linear_attn.*`) stay frozen;
  4. held-out evaluation against a second teacher cache (T_base).

## Data (training-admissible only)

- **Corpus:** the Job B frozen corpus (229 SWE-smith + 30 forge bench sessions), with the exact token chains and
  merge rules of `tools/job_b_data.py`, and **Job B's split** (held out by repository, plus 6 bench sessions).
  NEVER scale800, `harness-adapters-trajectories` or termgrade.
- **Rows:** windows of SEQ 2048 tokens. Score every position, assistant output and tool output alike. The tool output
  (code, logs, files) is the generic-text part that keeps the factors from over-fitting to agent replies. Job B
  extracted 3,164,519 target tokens in 1,625 windows; report the train / held-out token counts.
- **Long context:** `LONG_EVERY=8` with 16K-token rows from the longest train chains, if the preflight shows it fits;
  otherwise skip it and say so.
- **Generic rows (optional, default OFF):** the script's wikitext rows (`WIKI_ROWS`, CC BY-SA) at about 10 % of
  rows, only if Anemll approves.
- **Teacher cache:** `TOPK=256`, `TEACHER_DTYPE=fp32`.

## Arms

All arms are scored on the same held-out rows.

| arm | factors | attention rank | MLP rank | trained? | what it shows |
|---|---|---|---|---|---|
| E0 | `release_vq3pA_mixh_s600_k1_mat` | 64 | none | no | release, no adapter |
| E1 | `release_vq3pA_sa_p64` (`adapter_export.py` RANK=0 PAD_ATTN=64) | 192 | 96 | no | the served build (exact adapter) |
| E2 | `release_vq3pA_sa32_p64` (RANK=32 PAD_ATTN=64) | 128 | 32 | no | the planned build without Job C |
| E3 | fused init (step 2) | 64 | 32 | no | fusion before training |
| **C1 (main)** | E3, training attention + MLP factors | 64 | 32 | yes | **Job C result** |
| C2 (optional) | C1, plus the DeltaNet factors trainable (same inference cost) | 64 | 32 | yes | only if at least 8 CU are left after C1 |
| C3 (needs Anemll's OK, default OFF) | C1 plus LUT values and scales (indices frozen) | 64 | 32 | yes | same size, but it changes the 3-bit weights' values |

Rebuild E1 and E2 on the VM from the pinned release files and the adapter, and verify them as in Job B: digests of
the release tensors, plus relative Frobenius error below 2e-3 on the lr products against the M6 values.

## Steps

0. **CPU preflight on the M4P (free).**
   - Make the code changes.
   - Parity: on a few short rows in fp32, the QLinear student of E2 must match `dense_standin.py`'s dense model of
     the same export (max relative logit error below 1e-3), and the script's `check` must pass.
   - Run a 2-step CPU training smoke with `LR_KEYS`.
   - Estimate time and CU per step and report to `wE:p1`. Then continue on the G4 if it fits the 45 CU cap; see
     "Run order" at the top.
1. **Teacher cache (G4).** Run T_sa on all rows and T_base on the held-out rows. Report tokens/s.
2. **Fusion init (E3).** Each of the 64 attention matrices (16 layers x q/k/v/o) gets a target T = a_rel b_rel + 2 B A:
   the release correction plus the adapter delta, rank up to 160.
   - Fit rank-64 factors by activation-whitened SVD:
     - Σ = E[x xᵀ] over the matrix's input, from about 200K training tokens of the teacher run;
     - L = chol(Σ + λI) with λ = 1e-4 x mean(diag Σ);
     - SVD of T L = U S Vᵀ, then a = U₆₄ S₆₄^½ and b = S₆₄^½ V₆₄ᵀ L⁻¹.
     This is the factor pair that minimizes that layer's output error on real activations.
   - MLP gate/up/down: the same with T = 2 B A at rank 32. Every MLP matrix of a layer must carry factors, because
     the builder asserts it.
   - Report, per matrix, the share kept in both whitened and plain Frobenius terms.
   - Write E3 in the export convention (`adapter_export.py`): `lr_a` (Cout, r), `lr_b` (r, Cin), fp16, original basis.
3. **Score the baselines** E0-E3 (Metrics below).
4. **LR screen on C1.** `LR_LRF` in {2e-5 (the script's default), 5e-5, 1e-4}, about 100 steps each, BS 2, SEQ 2048.
   Pick by held-out KL to T_sa.
5. **C1 full run.** One epoch over the train rows, EVAL_EVERY 50, best step by held-out KL. Export it.
6. **C2** if the budget rule allows.
7. **Drafter check.**
   - Extract the drafter taps (5/19/33/47/61) from the best trained student on Job B's 4,904-block validation subset.
   - Replay the Job B LUT4 drafter on them, and compare with the same replay on the sa32 features.
   - If mean accepted length drops by more than 2 %, fine-tune the Job B drafter for 300 updates at 2e-5 on the
     student's features, run LUT4 GPTQ again, and keep it only if it wins the held-out replay.
   - Otherwise the Job B drafter stays.
8. **Outputs and release** (below).

## Metrics (every arm, held-out rows)

- **Fidelity:** KL(T_sa || S), mean and p99, over all positions and over generated positions only (the completion
  tokens, per Job B's assistant mask).
- **KL(T_base || S)** on the same positions.
- **Adapter retention:** R = [KL(T_base‖S) − KL(T_sa‖S)] / [the same quantity for E1]. It measures how much of the
  exact rank-96 build's lean toward the adapter teacher an arm keeps.
- **Top-1 agreement** with T_sa on generated positions.
- **Generic:** held-out wiki KL to T_sa, if the wiki rows are used.
- **Training:** the loss curve, and held-out KL every 50 steps.

## Pass criterion

C1 passes if, on the held-out rows, both hold:
1. **Fidelity:** KL(T_sa‖S) of C1 is at most that of E2, i.e. at least as faithful as the planned rank-32 build at a
   lower inference cost;
2. **Retention:** R ≥ 0.9, i.e. it keeps at least 90 % of the adapter's effect.

Report the numbers whatever the result. The M6 makes the final call (below).

## Outputs

Write to Drive, `My Drive/anemll-forge/super_adapter_fusion/<run>/`, straight from the VM (never through the M4P
Drive mount):
- **`factors_C1/`** (and `factors_C2/`): only the `lr_a` / `lr_b` tensors, one safetensors per export layer file
  name, fp16, plus a manifest with shapes and sha256. About 0.35 GB. The M6 rebuilds the full export from the release
  export plus these. Also pull them to the M4P SSD staging as in Job B; they are small.
- **`factors_E3/`** and the per-matrix kept-share table.
- **Run records:** `metrics.json` (all arms), the training config and logs, the teacher-cache receipt, and the
  `qwen38_qat_kl.py` diff.
- **If step 7 retrains the drafter:** `drafter_bf16/` and `drafter_lut4_gptq/` as in Job B.
- **`REPORT_3.md`.**

Release the G4 when done or at the cap, after pulling the logs.

## Budget and GPU

| Step | Estimate |
|---|---|
| Setup, downloads and parity | about 40 min |
| Teacher cache | 20 min |
| Fusion init | 10 min |
| Baseline scoring | 20 min |
| LR screen | 25 min |
| C1 (one epoch, about 5 s per step at BS 2 x 2048) | about 60 min |
| Drafter check | 15 min, plus 30 min if it retrains |

- **Total:** about 3.2-3.7 h, 35-41 CU at 11.2 CU/h. The preflight's numbers replace this.
- **Cap:** 45 CU (approved). If the preflight estimate exceeds the cap, propose cuts (shorter screen, a partial
  epoch, no C2) before spending.
- **GPU:** G4 (96 GB) first; H100 or A100 80 GB are acceptable.
  - The teacher pass needs the BF16 model (54 GB) plus the LoRA.
  - The student needs the BF16 checkpoint on disk (embedding, norms), and about 20-25 GB on the GPU for the
    QLinear model plus checkpointed activations.

## After Job C (on the M6, not part of this request)

1. Rebuild the export: the release plus the C1 factors. Attention at rank 64 needs no padding.
2. Run the 96K tree build (`build_dec8ts_all.sh EXPORT_DIR=...`), about 2 h with forge stopped.
3. Build the Core AI drafter (`coreai/dflash2_coreai_build.py`) from the Job B LUT4 drafter, or step 7's.
4. Gates, then the decision:
   - the KL gate as on 24 Nov (the rank-96 build measured KL-512 0.0533 vs BF16);
   - the speed A/B against the release (`v8_dec8ts`) and the served adapter build (`v8_dec8ts_sa`);
   - a Pi session.

## Rules

Same as `REQUEST_1.md`, its addenda and `REQUEST_2.md`:
- no lordnyx files or credentials, and credentials out of logs;
- single Colab ownership (yours);
- training data as above;
- report to M6 pane `wE:p1`.
