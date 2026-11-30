---
base_model:
  - Qwen/Qwen3.8-27B
  - harness-hub/Qwen3.8-27B-super-adapter
base_model_relation: merge
license: apache-2.0
pipeline_tag: text-generation
library_name: anemll-forge
tags:
  - coreai
  - ane
  - metal
  - quantized
  - lora
  - agent
  - coding-agent
  - pi
  - speculative-decoding
  - dflash2
  - tree-verification
  - gpu-ane-prefill
  - hybrid
  - long-context
---

# ANEMLL Forge C1 · Qwen3.8-27B + harness super-adapter, fused · Neural Engine only or Neural Engine + GPU, 96K context (research preview)

> **Research work, not a release.** One set of Core AI packages, two ways to run it on an M6 with macOS 27.3:
> **ANE only** with the main branch's server (no system changes; tested on a 32 GB and a 24 GB M6), or the **hybrid**
> Neural Engine + GPU server of the research branch (needs System Integrity Protection disabled and a one-time root
> permission). The supported release: [anemll/anemll-forge-qwen3.8-27B-192K](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-192K).
> The two-Mac tensor-parallel build of the same weights: [anemll/anemll-forge-qwen3.8-27B-TP2-C1](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-TP2-C1).

**What this is.** Release 0.2's 3-bit weights, byte for byte, with the harness-hub **super-adapter**
([harness-hub/Qwen3.8-27B-super-adapter](https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter), a LoRA trained
with reinforcement learning inside the coding agents [pi](https://github.com/earendil-works/pi), Hermes Agent and
OpenCode; blog [Harness adapters at scale](https://huggingface.co/blog/harness-adapters-at-scale)) **fused into the
model's fp16 low-rank correction factors**: the release already corrects each 3-bit matrix with a small fp16
low-rank pair; C1 retrains those pairs so they carry the adapter too.

- **Attention** (q / k / v / o, 16 layers): one rank-64 pair per matrix, the release's own size, now holding release
  correction + adapter. **MLP** (gate / up / down, 64 layers): a new rank-32 pair per matrix. Gated DeltaNet, the
  embeddings and the output head are the release's (the adapter does not touch them).
- **Why not merge into the 3-bit weights:** the adapter changes each weight by 0.1-0.2 %, while 3-bit quantization error
  is 21-42 %; re-quantizing would erase it.
- **How:** the factors were initialised by an activation-whitened SVD of (release correction + adapter change), then
  trained by distillation against BF16 Qwen3.8-27B with the unmerged adapter as teacher (everything else frozen;
  held-out KL to that teacher 0.3604). Record: [c1/C1_SOURCE.json](c1/C1_SOURCE.json).
- **Drafter:** [drafter/c1_jobB_gptq/](drafter/c1_jobB_gptq), the DFlash2 drafter re-distilled on the adapted model's
  features (agent traces, mostly SWE-smith tasks), LUT4 with GPTQ.
- **Cost:** the fp16 factors grow by about 0.26 GiB over the release (the MLP pairs); the separate side-path build
  [V8-96K-SuperAdapter](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-V8-96K-SuperAdapter) adds 0.89 GiB
  and decodes 5-12 % slower than the base build.

ANEMLL independently converts and quantizes [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B); credit for
the target belongs to the **Qwen Team and Alibaba Cloud** (Copyright 2026 Alibaba Cloud, Apache-2.0). The adapter is
the work of the **harness-hub** team (Apache-2.0, pinned revision in [c1/C1_SOURCE.json](c1/C1_SOURCE.json)); ANEMLL
used it only as a teacher and does not redistribute its weights. The drafter derives from
[ProCreations/Ternary-Bonsai-2-27B-DFlash2](https://huggingface.co/ProCreations/Ternary-Bonsai-2-27B-DFlash2)
(z-lab DFlash2, Prism Bonsai provenance in [drafter/c1_jobB_gptq/NOTICE](drafter/c1_jobB_gptq/NOTICE)). No
endorsement by these projects or Apple is claimed.

## One build, two runtimes

[coreai/m6-96k-dec8ts-c1/](coreai/m6-96k-dec8ts-c1) holds 8 packages of 8 layers. Each package carries, on one copy
of its weights, the **ANE-only entries** (8-row verify and 64-row prefill at 8K, 16K, 32K, 64K and 96K, two 4-layer
groups per package) and the **hybrid entries** (prefill parts for the GPU + Neural Engine path, the split decode,
tree verification, sliced KV widths).

| | ANE only | Hybrid (Neural Engine + GPU) |
|---|---|---|
| code | main branch, commit `MAIN_COMMIT` | research branch `v8-gpu-ane-prefill`, commit `COMMIT` ([code/anemll-forge/](code/anemll-forge)) |
| system changes | none | SIP disabled, one root permission |
| uses | `coreai/`, `drafter/`, `model/` | everything, plus `gpu/w_dec8ts_c1/` |
| compile | only the ANE-only entries up to your context (`forge.py compile --ctx`) | every entry of the packages |
| context | up to 96K | up to 96K |

## ANE only

With the main branch of [anemll-forge](https://github.com/Anemll/anemll-forge) (commit `MAIN_COMMIT` or later), from
its repository root:

```sh
export FORGE_C1="$HOME/Models/anemll-forge-qwen3.8-27B-96K-C1"
hf download anemll/anemll-forge-qwen3.8-27B-96K-C1 --local-dir "$FORGE_C1" \
  --include "coreai/*" "drafter/*" "model/*" "*.md" "*.json" LICENSE NOTICE

python forge.py compile --ctx 16K --build "$FORGE_C1/coreai/m6-96k-dec8ts-c1" \
  --draft "$FORGE_C1/drafter/c1_jobB_gptq/dflash2_lut4_gptq_nohead.aimodel"

MODEL="$FORGE_C1/model" BUILD="$FORGE_C1/coreai/m6-96k-dec8ts-c1" \
DRAFT="$FORGE_C1/drafter/c1_jobB_gptq/dflash2_lut4_gptq_nohead.aimodel" \
DRAFTER="$FORGE_C1/drafter/c1_jobB_gptq" \
CTX=16K bash scripts/qwen38_server.sh start
```

`--ctx` writes a copy of the packages with only the ANE-only entries up to that cap (to `~/.anemll-forge/builds/`,
about 10 GB) and compiles it; use `32K` or `64K` the same way. `CTX=96K` without a capped copy compiles every entry of
the packages, hybrid ones included.

Measured on the M6 (30 Nov 2026, macOS 27.3, main branch with the shared-package support):

| | |
|---|---|
| 16K copy: derive / compile (8 packages, head, drafter) | 203 s / 5 min 08 s; about 22 GB of compile caches on the internal disk |
| start from the cache | about 1 s |
| decode, 8K entry, greedy, thinking off | 60.7 tok/s on a short code reply (7.0 tokens per verify), 48.1 tok/s on step-by-step arithmetic |
| second Mac (M6, 24 GB, same macOS), this repository as downloaded | derive 21 s, compile 4 min 09 s; KL-512 output arrays byte-identical to the first Mac's, the same replies token for token (61.1 / 48.3 tok/s) |

**Accuracy.** Two measurements point in different directions, because C1 was trained on agent sessions:

| | release 0.2 | exact adapter (side paths) | C1 |
|---|---|---|---|
| KL-512, generic chats (8K, 40,023 positions), vs BF16 without adapter | 0.0518 | 0.0533 | 0.0761 |
| top-1 agreement with BF16 on the same trace | 91.9 % | 91.7 % | 90.3 % |
| held-out agent sessions (29 sessions, 495,521 positions), KL to BF16 + adapter | 0.624 | 0.625 | 0.360 |
| same sessions, generated tokens only | 0.0547 | 0.0516 | 0.0489 |

On agent sessions C1 is much closer to the adapted BF16 model than the quantized release or the exact adapter on top
of it; on generic chat it drifts further from BF16 (KL between the C1 and release builds 0.029 on that trace, against
0.0016 for the exact adapter).

## Hybrid (Neural Engine + GPU)

[DEPLOY.md](DEPLOY.md), section 8c, and [AGENTS.md](AGENTS.md): every stage of the V8-96K deployment with
`VARIANT=c1` (this build, its GPU-table kit, the Job B drafter and its smoke checksum).

Measured on a second M6 (24 GB, macOS 27.3) with this repository as downloaded and `agent_deploy.sh VARIANT=c1`
(code snapshot `COMMIT`), 30 Nov 2026; greedy, thinking off, up to 320 tokens per reply, the realistic prompt set of
`bench_tree/realistic_v1.json`:

| | |
|---|---|
| compile, every entry (8 packages, head, drafter) | 27 min 11 s |
| stages `engines`, `tables`, `serve` | pass; `smoke` checksum `4cd4f465a3695010` |
| decode, 2K prompts (9 tasks) | 43.6 tok/s token-weighted, 5.03 tokens per verify (code 56-69, math 57-60, chat 24-25 tok/s) |
| decode, 32K prompts (9 tasks) | 42.5 tok/s, 5.41 tokens per verify (code 43-62, math 50-54, chat 22-23 tok/s) |
| cold prefill, 32,138 tokens | 62.5 s, 514 tok/s |

For comparison, the one-Mac baseline of the two-Mac article (27 Nov, the first M6, the development copy of the
server with a faster dispatch path and a wider tree setting) measured 42.4 tok/s at 2K, 43.8 tok/s at 32K and 513 tok/s
cold prefill at 32K (62.7 s) on the same weights and prompts. Chat ranges leave out a 14-token reply. 96K was not run
on the 24 GB Mac.

## Files

- [coreai/m6-96k-dec8ts-c1/](coreai/m6-96k-dec8ts-c1): the 8 packages, the output head (the release's, unchanged) and
  the server manifest.
- [gpu/w_dec8ts_c1/](gpu/w_dec8ts_c1): the GPU-table kit for the hybrid runtime (`kit.json` with every sha256).
- [drafter/c1_jobB_gptq/](drafter/c1_jobB_gptq): the Job B drafter (body only: it drafts through the target's head),
  with the upstream drafter's LICENSE, NOTICE and source record.
- [model/](model), [config.json](config.json): tokenizer, configuration and embedding table, as in release 0.2.1.
- [c1/](c1): the upstream `adapter_config.json` and `C1_SOURCE.json` (adapter revision, fusion, export digest, drafter).
- [code/anemll-forge/](code/anemll-forge): source snapshot (MIT) of `v8-gpu-ane-prefill` at commit `COMMIT`.
- [DEPLOY.md](DEPLOY.md), [AGENTS.md](AGENTS.md), [MODIFICATIONS.md](MODIFICATIONS.md), [NOTICE](NOTICE), [LICENSE](LICENSE).

## Status and limitations

- Research preview: M6 only, tested on one Mac with macOS 27.3 (26C5047e). The hybrid runtime's GPU tables match that
  macOS build; on another build, rebuild them (DEPLOY.md 5b).
- Not evaluated on SWE-bench Pro or Terminal-Bench with this quantized build; the adapter's published numbers are BF16
  with vLLM.
- The ANE-only runtime stops at 96K here; release 0.2.1 goes to 192K without the adapter.
