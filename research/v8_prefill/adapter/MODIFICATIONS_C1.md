## Forge C1: super-adapter fused into the low-rank factors (anemll/anemll-forge-qwen3.8-27B-96K-C1, 25-30 Nov 2026)

Everything above applies unchanged; this repository carries the release 0.2 weights with the harness-hub
super-adapter (`harness-hub/Qwen3.8-27B-super-adapter`, Apache-2.0; revision in `c1/C1_SOURCE.json`) fused into the
fp16 low-rank correction factors:

- **Weights.** The release 0.2 quantized weights (indices, LUTs, row scales, INT8 k / v, the head) are byte-identical.
  Only fp16 low-rank factors (`lr_a` Cout x r, `lr_b` r x Cin, original basis) changed:
  - attention q / k / v / o of the 16 attention layers: one rank-64 pair per matrix, the release's own shape,
    replacing the release correction (initialised by an activation-whitened SVD of release correction + adapter delta);
  - gate / up / down of the 64 MLPs: a new rank-32 pair per matrix (whitened SVD of the adapter delta);
  - the Gated DeltaNet projections keep the release's rank-64 corrections (the adapter has none there).
  The factors were then trained by distillation (Job C, arm C1; Colab, 25-26 Nov 2026): BF16 Qwen3.8-27B plus the
  unmerged PEFT adapter as teacher, top-256 logits, everything else frozen. Held-out KL to that teacher: 0.3604.
  Export `release_vq3pA_c1` (130 files; digest in `c1/C1_SOURCE.json`).
- **Build.** `coreai/m6-96k-dec8ts-c1` (27 Nov): `v8/build_dec8ts_all.sh` with `EXPORT_DIR` set to that export, the
  same entry set, numerics and compile settings as `m6-96k-dec8ts`; GPU tables `gpu/w_dec8ts_c1` from the same export.
  The server manifest's `export` field names the C1 export (the 27 Nov build's copy still carried the release's name).
- **Drafter.** `drafter/c1_jobB_gptq`: the DFlash2 drafter re-distilled on the adapted target's features (Job B, agent
  traces, mostly SWE-smith tasks), LUT4 with GPTQ, body only (drafts through the target's head). Upstream drafter
  LICENSE, NOTICE and source record as for `drafter/all3`.
- **Runtimes.** Hybrid: this branch's V8 server and engines unchanged (the GPU low-rank kernel reads its rank from the
  tables). ANE only: the main branch's runtime runs the same packages (two logical 4-layer chunks per 8-layer package
  through the manifest's `alias`, segmented KV history); `forge.py compile --ctx` derives a copy with only the
  ANE-only entries up to the cap.
