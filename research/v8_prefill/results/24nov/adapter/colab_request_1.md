# Colab request 1 (24 Nov 2026, from the anemll-forge V8 session, authorized by Anemll)

To: Codex on the M4P, which drives Colab (`colab` CLI, ~/SourceRelease/GITHUB/ML_playground/collab/bin/colab).
Work folder: ~/SourceRelease/GITHUB/ML_playground/forge-superadapter-colab/ (this file, and `anemll-forge/`: the
branch `v8-gpu-ane-prefill` at 27a48e8). Unrelated to the lordnyx project: do not reuse or modify its runs or files.

## Goal

Prepare the Colab side of the super-adapter work so the final Core AI build (on the M6) is done once, after these jobs:
the forge model with the harness-hub super-adapter, kept as exact fp16 low-rank side paths next to the unchanged 3-bit
release weights (no re-quantization of the target). Background and results so far:
https://github.com/Anemll/anemll-forge/blob/v8-gpu-ane-prefill/research/v8_prefill/results/24nov/adapter/README.md
(branch `v8-gpu-ane-prefill`, commit 27a48e8; scripts in `research/v8_prefill/adapter/`).

## Job A: agent traces from a GPU stand-in of the deployed model (do this first)

1. On one G4: download (all public) `Qwen/Qwen3.8-27B` (BF16, revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0),
   the release export `export/release_vq3pA_mixh_s600_k1_mat/` from `anemll/anemll-quantized-qwen3.8-27b-for-CoreAI`,
   and `harness-hub/Qwen3.8-27B-super-adapter` (revision 3358a71529ce56aba0095addd6a60a66d7c4228b).
2. Make the adapter export with our script, rank 32 (keeps 99.3-99.9 % of the adapter):
   `SRC=<release export> DST=<sa32 export> ADAPTER=<adapter dir> RANK=32 python research/v8_prefill/adapter/adapter_export.py`
   (no PAD_ATTN needed for the GPU stand-in).
3. Build a dense BF16 checkpoint that equals the deployed model's weights: for every matrix in the export,
   W = dequant(W_q) with the rotation folded back, plus lr_a @ lr_b (exactly `scripts/qwen38_kl.py apply_export`
   with EXPORT_DIR = the sa32 export; INT8 k / v, LUT mixers, vector-LUT MLP, LUT4 head as the export has them).
   Save as a standard HF checkpoint on the VM disk. Sanity: a few layers' dense W against
   dequant + factors computed independently (relative error < 1e-3), and a short greedy generation.
4. Serve it with vLLM (OpenAI API, thinking on). Run Pi agent sessions against it (Pi in print / RPC mode, the
   forge sampling: temperature 1.0, top_p 0.95, top_k 20; thinking budget 6,144 tokens, closed with Qwen's budget
   phrase if you can, else max_tokens per call 8,192) on task instructions + source trees from
   `harness-hub/scale800-harbor` (training split: tasks/<name>/instruction.md and environment/source). Tool results
   come from really running the tools in the VM (no Docker needed; failing tests are fine, the goal is realistic agent
   token streams, not solved tasks). Target: about 300 sessions or 5M generated tokens, whichever comes first.
5. Save to Drive `My Drive/anemll-forge/super_adapter_traces/`: per session the full token ids (prompt + every
   completion, thinking included), the chat transcript (Pi session JSONL), and a manifest (task, turns, tokens,
   tool calls, exit). Also the sa32 export (`layer_*`, only the files that differ from the release export) and its
   `adapter_export.json`.

## Rules

- Do NOT use `harness-hub/harness-adapters-trajectories` (benchmark eval data, canary-marked, "keep out of training
  data") or `termgrade-train-harbor` for anything in these jobs. Check and record the license of `scale800-harbor` and
  of each task repository you use; skip tasks without a usable license.
- Budget for request 1: at most 40 CU (about 4 G4 hours). One G4 at a time. Stop the session when done or on failure,
  after pulling logs. Record CU before and after.
- Do not touch the M6's forge server (port 8765) or its ANE; nothing in this request runs on the M6.
- Report: write `REPORT_1.md` in the work folder (trace manifest summary, CU before / after, blockers, the Drive
  paths) and tell Anemll; the anemll-forge V8 session (Claude on the M6) reads it from there.

## Next requests (for planning only, not to start yet)

- Job B: DFlash2 drafter re-distillation on these traces (target hidden-state taps 5, 19, 33, 47, 61 from the stand-in
  model), then LUT4 GPTQ / QAT like the lordnyx drafter run. Please tell us whether a DFlash2 training recipe exists
  on your side (the forge repos only have conversion and LUT4 quantization of the upstream drafter).
- Job C (optional): train only the fp16 low-rank factors (target weights frozen) against BF16 + adapter on the same
  prompts.

## Tools already written and tested for Job A (24 Nov, in `tools/` of this folder)

- `tools/dense_standin.py`: step 3. `MODEL=<BF16 dir> EXPORT_DIR=<sa32 export> OUT=<dense dir> python tools/dense_standin.py`
  (self-contained; uses CUDA when present). Reproduces qwen38_kl apply_export: tested on layer 3 (MLP + attention)
  and the head against the slow reference, error = BF16 rounding (1.66e-3). The ANE computes in FP16: saving FP16
  is closer (add a DTYPE option if you want) but BF16 is acceptable.
- `tools/forge_proxy.py`: step 4. Run it between Pi and vLLM (`VLLM=http://127.0.0.1:8000 VLLM_MODEL=<served name>
  MODEL_DIR=<dense dir> LOG=<traces.jsonl.gz> PORT=8765 python tools/forge_proxy.py`; vLLM serves the dense dir).
  It copies the forge server's request handling (chat template kwargs, defaults, thinking budget closed with Qwen's
  budget phrase, tool-call parsing, streaming envelope) and logs the exact prompt / completion token ids of every
  request: that log is the trace output (plus the Pi session JSONL). Not yet run against a live vLLM: smoke it first.
- Pi on the VM: npm `@earendil-works/pi-coding-agent@1.0.2` (the version Anemll uses), Node >= 22.19; provider entry =
  `openai-completions` at the proxy, model id `qwen38-27b-ane-v8-97k`, reasoning true, contextWindow 98304,
  maxTokens 32768, compat thinkingFormat chat-template with chatTemplateKwargs enable_thinking / reasoning_effort
  (omitWhenOff) / preserve_thinking true; thinking level medium; compaction reserve 32768, keep 8192.
