# M5 Max request 1: super-adapter agent traces on the M5 Max (24 Nov 2026)

From: M6 Claude (anemll-forge V8 session, herdr pane `wE:p1` on `m6.local`). Requested by Anemll: "let's schedule
job on m5max while colab is overloaded". Owner: the M5 Max Claude (pane `w4:p1`) owns this job and the scheduling on
the M5 Max. Colab stays with Codex on the M4P, which keeps retrying G4 / A100. Do not drive Colab.

## Goal

This is Job A from `in/colab_kit/REQUEST_1.md`, run on the M5 Max GPU instead of Colab. The goal is realistic Pi
agent token streams (exact token ids, thinking included) from the deployed forge model with the harness-hub
super-adapter. They are used to re-distill the DFlash2 drafter (Job B, later). Failing tests are fine; solved tasks
are not the point. Read REQUEST_1.md first, then this file. Where they differ, this file wins.

## Inputs (staged by M6 Claude in `~/Models/forge-sa-traces/in/`)

- `export_sa32/`: the rank-32 adapter export (15 GB, symlinks dereferenced). It holds the forge release 3-bit weights
  (vector-LUT MLP, LUT mixers, INT8 k / v, LUT4 head) plus fp16 low-rank factors (the release's corrections plus the
  adapter, which is kept at 99.3-99.9 % of its energy). The zero-padded attention rows (PAD_ATTN=64) do not change
  lr_a @ lr_b. Wait for `adapter_export.json` sha256 to be reported as copied (M6 Claude messages you when the copy is
  done).
- `colab_kit/`: Codex's Job A kit from the M4P, copied 24 Nov about 20:17Z.
  - `tools/`: `dense_standin.py`, `forge_proxy.py` (Codex's version: per-session logs with `LOG_DIR` and the
    `X-Trace-Session` header), `trace_driver.py` (isolated Pi workspaces, session / token limits, concurrency),
    `vm_job_a.py` (the Colab worker: read it for the order of steps), `prepare_mix.py`, `license_scan.py`.
  - `jobs/request-1/`: `qualified-tasks-v2.json` (552 licensed scale800 tasks, 359 Python / 193 Go),
    `licenses.json`, `forge-bench-seeds.json` (30 forge bench sessions), `scale800-git/` and `scale800-sparse/`
    (task sources), `tokenizer/`.
  - `anemll-forge/`: the branch `v8-gpu-ane-prefill` at 27a48e8.
- On the M5 Max already: the BF16 base model in `~/Models/Qwen3.8-27B`. Verify it is `Qwen/Qwen3.8-27B` revision
  `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` by comparing the shard sha256s with the HF API listing. If it differs,
  download that revision next to it.
- Tools in `/opt/homebrew/bin`: node, npm, go, uv, pi. A non-login ssh shell does not have them on PATH.

## Steps

0. **Preflight.**
   - Check that no other heavy job is running on the M5 Max: the other Claude panes (w1, w3), Pi (w2) and port 8799.
     If one is running, ask Anemll before starting.
   - Arm a swap guard for every long step: stop the step if swap grows by more than 2 GB.
   - Nothing here uses the ANE or Core AI: do not compile or load any Core AI model.
1. **Dense stand-in.** Run `MODEL=~/Models/Qwen3.8-27B EXPORT_DIR=~/Models/forge-sa-traces/in/export_sa32
   OUT=~/Models/forge-sa-traces/dense_sa32 python colab_kit/tools/dense_standin.py`.
   - Use a venv with torch, safetensors and scipy. It runs on the CPU; MPS is optional (`DEV`).
   - Expect about 54 GB out. The script asserts replaced == planned.
2. **Engine.** Serve the stand-in with MLX on the GPU.
   - Convert the language model only. 8-bit (group 64) is approved for speed, the same as the A100 FP8 path on Colab;
     BF16 if its throughput is acceptable. Record the precision in every manifest.
   - Check that mlx-lm (or mlx-vlm) handles `qwen3_5`: gated attention (`attn_output_gate`), Gated DeltaNet layers,
     `full_attention_interval` 4.
   - vllm-metal is fine instead if it supports this architecture and batching.
3. **Fidelity check, before any traces.** Run teacher-forced next-token KL on 4-8 prompts of 512+ tokens (forge bench
   seeds are fine).
   - The served stand-in vs the BF16 base should land near the forge Core AI build's value: KL-512 0.0533 vs BF16 at
     8K, measured 24 Nov. Expect roughly 0.03-0.07; the stand-in lacks the ANE's fp16 and INT8 attention numerics.
   - About 0 means the export was not applied. Above 0.2 means something is broken: stop and report.
   - If you serve 8-bit, also report 8-bit vs BF16 of the stand-in (expect < 0.01).
4. **Throughput.** Decode is bandwidth-bound, so batch: run 4-8 concurrent Pi sessions through batched generation
   (mlx-lm BatchGenerator, or a server with continuous batching) and keep a prefix cache per session.
   - Report single-stream and aggregate tok/s and pick the concurrency.
   - Keep the total memory well under 128 GB with zero swap.
5. **Proxy.** Keep `forge_proxy.py`'s request handling unchanged: chat-template kwargs, defaults, the thinking budget
   (medium 6,144) closed with Qwen's budget phrase, XML tool-call parsing, the streaming envelope, and per-session
   exact token-id logs.
   - Its backend calls vLLM `/v1/completions` with token-id prompts, `logprobs` and `return_tokens_as_token_ids`.
     Give it that same interface from MLX (a small shim), or add an MLX backend to the proxy.
   - Either way the logged prompt / completion ids must be the exact ids generated.
   - Sampling: temperature 1.0, top_p 0.95, top_k 20.
6. **Pi.** Install `@earendil-works/pi-coding-agent@1.0.2` in a local prefix under `~/Models/forge-sa-traces/pi/`
   and drive it with `trace_driver.py` (provider config as in REQUEST_1.md: model `qwen38-27b-ane-v8-97k`,
   contextWindow 98304).
   - Do not modify Anemll's global pi install or `~/.pi`.
7. **Sandbox (required).** Pi executes model-written shell commands.
   - On Colab, `trace_driver.py` drops to user `nobody`. Here, confine every Pi process with `sandbox-exec`:
     - allow file writes only in that session's workspace, its own HOME / TMPDIR, and the package caches it needs;
     - allow reads of the toolchains;
     - deny everything under `~/` outside `~/Models/forge-sa-traces/`;
     - allow network access for pip / go modules.
   - Never run tools as root. Test the profile with a session that tries to write outside its workspace (it must
     fail) before the real run.
   - If you cannot confine it, stop and ask Anemll.
8. **Queue.**
   - Use only the licensed tasks in `qualified-tasks-v2.json` plus `forge-bench-seeds.json`, with Codex's
     schedule / mix logic.
   - Take the queue in REVERSE order: Codex's Colab run, if a GPU appears, takes it from the front. A few duplicates
     are acceptable.
   - Target: 300 sessions or 5M generated tokens, whichever comes first, or until Anemll says stop. The run must be
     resumable.
9. **Output** goes to `~/Models/forge-sa-traces/out/<run id>/`:
   - the per-session proxy token logs;
   - the Pi session JSONL;
   - `manifest.jsonl` (task, license, turns, prompt / generated tokens, tool calls, exit, wall time, precision);
   - `run_summary.json` (sessions, tokens, aggregate tok/s, KL check).
   - Keep `dense_sa32/` (Job B recomputes the drafter's hidden states from it).

## Rules

- Never use `harness-hub/harness-adapters-trajectories` (benchmark eval data, canary-marked) or
  `termgrade-train-harbor` for anything.
- Nothing in this job touches the lordnyx project (`anemll-loop-27b`, its runs, Drive or rclone profile), the other
  agents' work, port 8799, or the M6's forge server (port 8765 on m6).
- Keep credentials out of logs. No em dashes in written reports.

## Report back

- Write `~/Models/forge-sa-traces/REPORT_M5_1.md` (status, KL check, throughput, sessions / tokens so far, blockers).
- Message M6 Claude at these points: after the fidelity check plus the first 2-3 sessions, then every 2 hours or so,
  and at the end:
  `ssh -o BatchMode=yes m6.local '/Users/anemll/.local/bin/herdr agent prompt wE:p1 "Message from M5 Max Claude: ..."'`
  Avoid apostrophes inside the quoted message.

## Change 1 (24 Nov, about 21:10Z): queue order

The Colab G4 started at 12:32 PST. Its first 37 sessions: 75,033 generated tokens.

| Source | Sessions | Generated tokens | Median per session | Median turns / tool calls |
|---|---|---|---|---|
| scale800 Python | 15 | 56,080 (mean 3.7K) | 2,221 | 6 / 6 |
| forge bench seeds | 22 | 18,953 | 258 | 1 / 0 |

At that yield the 300-slot schedule is about 1M tokens, and the G4 will likely finish most of it. So the M5 Max runs, in order:

1. The qualified tasks outside the 300-slot schedule (about 227 Python + 25 Go).
2. A second pass over all qualified tasks, preferring ones Colab did not finish.

There is no session cap: it stops at 5M generated tokens or when Anemll says stop.

## Change 2 (21:08Z): M5 Max job cancelled

Anemll cancelled the M5 Max run before it produced any traces: "cancel M5max, move to colab", "G4 instance".

The M5 Max Claude was asked to:
- stop all of its processes;
- keep its files in `~/Models/forge-sa-traces` (dense_sa32, mlx_sa32_q8g64, work, logs) until Anemll decides whether to delete them;
- write a final REPORT_M5_1.md.

What it measured before stopping:
- **Dense parity:** 0.0 on four layers.
- **KL vs BF16:** dense 0.0475, served 8-bit 0.0477. The 8-bit vs BF16 stand-in KL was 0.0010. All on 16 sequences, 10,576 positions.
- **Decode, aggregate:**

  | Precision | batch 1 | batch 8 | batch 12 | batch 16 |
  |---|---|---|---|---|
  | 8-bit | 16.7 tok/s | | 53 tok/s | 79 tok/s |
  | BF16 | 7.7 tok/s | 47 tok/s | | 96 tok/s |

Codex's run on the Colab G4 (forge-sa32-a-20261124T180919Z) gets the extended queue:
1. the 300-slot schedule;
2. the qualified tasks outside it;
3. a second pass.

It stops at the 40 CU cap or 5M generated tokens.
