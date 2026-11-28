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
  - apple-silicon
  - quantized
  - tensor-parallel
  - multi-node
  - rdma
  - thunderbolt
  - speculative-decoding
  - dflash2
  - tree-verification
  - long-context
---

# ANEMLL Forge · Qwen3.8-27B Forge C1 · two-Mac tensor-parallel (TP2) build, 96K context (research preview)

> **Research work, not a release.**
> - **Code:** branch [`RDMA-tp2`](https://github.com/Anemll/anemll-forge/tree/RDMA-tp2) of ANEMLL Forge. This package was built and served from commit `f89439b`; later commits on the branch add documentation only. The branch README's [two-Mac section](https://github.com/Anemll/anemll-forge/tree/RDMA-tp2#two-mac-tensor-parallel-tp2-branch-rdma-tp2) covers requirements, workflow, testing and known gaps.
> - **Research article:** [Two-Mac TP2 Inference on M6](https://github.com/Anemll/anemll-forge/blob/RDMA-tp2/docs/papers/tp2-two-mac/paper.md): architecture, every optimization step with its measured effect, limitations, and appendices with the exact launch commands and per-file checksums.
> - **Hardware:** two Apple M6 Macs on macOS 27.3 (build 26C5047e), joined by one Thunderbolt 4 cable. Tested only on the pair that produced it (32 GB host, 24 GB second Mac).
> - **Networking:** RDMA over Thunderbolt 4 through [Anemll/tb4-rdma-enabler](https://github.com/Anemll/tb4-rdma-enabler), our fork of [zhaofengli/tb4-rdma-enabler](https://github.com/zhaofengli/tb4-rdma-enabler). It side-loads kernel extensions and weakens system security; Apple supports RDMA over Thunderbolt only on Thunderbolt 5 Macs.

Every one of the model's 64 layers is split in half across the two Macs (tensor parallelism). Inside each Mac the work is split by unit:
- **GPU:** runs the attention and DeltaNet layers, the decode feed-forward, and half of the speculative draft model.
- **Neural Engine (ANE):** runs the prefill feed-forward and half of each 248K-row vocabulary scoring.

The two halves meet twice per layer over RDMA; during decode each exchange is 80 KiB in each direction and takes 19-23 µs. A separate helper process on each Mac owns all networking.

On the same weights, draft model and prompts, the pair against one M6:
- **Prefill:** 2.00-2.28x faster from 8K to 96K.
- **Decode:** 1.81-2.21x faster token-weighted from 2K to 64K; at 96K, 1.69x token-weighted and 1.96x per task.
- **Fastest task:** HumanEval 1 at 8K, 117.6 tok/s on two Macs against 55.8 on one.

## Results

The reference run was on 27 Nov 2026. It compared one M6 running the single-node GPU+ANE hybrid build of the same C1 weights against both Macs on the 27 Nov two-Mac build, with the same benchmark prompts and the same draft model on both. That run used the earlier 8,192 / 9,216 split of the draft model; this package ships the balanced 8,704 / 8,704 split described below. The article's Appendix F gives both launch commands and checksums.

**Cold prefill**

| Prompt | One M6 | Two Macs | Speedup |
| --- | ---: | ---: | ---: |
| 8K (7,562 tokens) | 575 tok/s | 1,166 tok/s | 2.03x |
| 32K (32,138 tokens) | 513 tok/s | 1,027 tok/s | 2.00x |
| 64K (64,906 tokens) | 429 tok/s | 880 tok/s | 2.05x |
| 96K (97,674 tokens) | 354 tok/s | 807 tok/s | 2.28x |

An earlier two-Mac build measured with the desktop idle reached 1,138 tok/s at 32K and 866 at 96K. In an A/B on one build, desktop activity on the host cost about 5%.

**Decode** (token-weighted over the tasks of each rung)

| Rung | One M6 | Two Macs | Speedup |
| --- | ---: | ---: | ---: |
| 2K, thinking off (9 tasks) | 42.44 tok/s | 76.75 tok/s | 1.81x |
| 8K, thinking off | 45.06 | 81.91 | 1.82x |
| 32K, thinking off | 43.83 | 79.59 | 1.82x |
| 64K, thinking off | 34.85 | 76.93 | 2.21x |
| 96K, thinking off | 35.18 | 59.36 | 1.69x * |
| 2K, thinking on (3 tasks) | 41.10 | 75.01 | 1.83x |
| 8K, thinking on | 36.37 | 65.16 | 1.79x |
| 32K, thinking on | 31.38 | 69.07 | 2.20x |

\* One 96K task stopped after 30 tokens on one Mac, which skews the weighted mean. Per task, the two Macs win by 1.72-2.13x (geometric mean 1.96x).

**This exact build** adds two draft-model changes to the reference build: a faster INT8 GPU kernel and an even 8,704 / 8,704 feed-forward split. On a live 2K A/B (tasks 0, 3, 6, temperature 0):
- the draft step went from 8.2 to 7.8 ms;
- weighted decode went from 90.66 to 91.58 tok/s;
- the outputs are byte-identical (combined checksum `825f064856827aba`).

**Live coding-agent sessions (Pi)**
- **Decode, voxel-scene task:** 53.2 tok/s on this build, against 38.7 on the first two-Mac build (TP2 verify with single-Mac prefill).
- **Decode, file writes:** reached 86.0 tok/s.
- **Prefill:** a cold 5.9K system prompt runs at about 1,064 tok/s.
- **Sampled reasoning:** about 40 tok/s, because the drafter averages only about 3 accepted tokens per verify. That is the main remaining gap.

## Files

| Path | Contents | Goes on |
| --- | --- | --- |
| `rank0/` | Rank 0 of the target. `gpu/`: 64 layers of Metal weights (VQ2x16 mixers in layers 0-23, LUT4 in 24-63, INT8 attention K/V, VQ2x64 FFN columns 0-8,191). `ane/`: 8 Core AI prefill-FFN packages and `head_tp0_half.aimodel` (vocab rows 0-124,159). Plus `chunk_*.json` and `manifest.json`. | m6 (host) |
| `rank1/` | Rank 1 of the target, the same layout (FFN columns 8,192-17,407, vocab rows 124,160-248,319). | m6b |
| `drafter_tp2/rank0`, `drafter_tp2/rank1` | The two GPU halves of the 5-layer DFlash2 drafter, FFN 8,704 each. | m6, m6b |
| `host/head_T8.aimodel` | LM head package the server loads. | m6 |
| `host/drafter_c1_jobB_gptq/` | Job B drafter: Core AI package (`dflash2_lut4_gptq_nohead.aimodel`), selector, config. | m6 |
| `host/manifest.json` | Host manifest for `--model-dir`. Its `chunks` list describes the single-Mac build, which is not included and not needed in TP2 mode. | m6 |
| `tp2.yaml` | Two-node deployment: both nodes, every command, all environment flags, start order, expected results. | both |

**Not included: the tokenizer, config and `embed_tokens_fp16.npy` (2.4 GB).** Use `model/` from [anemll/anemll-forge-qwen3.8-27B-192K](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-192K), and link the embedding into `rank0/` and `rank1/`.

The `.aimodel` packages carry no compiled ANE program. Each Mac compiles its own on first load, which takes about 135 s; later starts take a few seconds.

## How to run

1. **Enable RDMA** on both Macs with the fork's `rdma-setup.sh`, and check the link with `ibv_uc_pingpong`.
2. **Build the code** from branch [`RDMA-tp2`](https://github.com/Anemll/anemll-forge/tree/RDMA-tp2): build `tp2_worker`, `tp2_rdma_helper` and `libtp2_fast_dispatch.dylib` straight to their final names, as in [`CONVERT_C1_TP2.md`](https://github.com/Anemll/anemll-forge/blob/RDMA-tp2/research/v8_prefill/pipe/tp2/CONVERT_C1_TP2.md), step 4.
3. **Download on each Mac.**
   - On the host: everything except `rank1/` and `drafter_tp2/rank1`.
   - On the second Mac: `rank1/` and `drafter_tp2/rank1`, e.g. `hf download anemll/anemll-forge-qwen3.8-27B-TP2-C1 --include "rank1/*" "drafter_tp2/rank1/*"`.
   - Keep rank 0's files on an internal APFS disk.
4. **Link the embedding.** Symlink `embed_tokens_fp16.npy` from the 192K checkpoint into each rank directory.
5. **Start the stack in order** (`tp2.yaml` and the branch's [benchmark playbook](https://github.com/Anemll/anemll-forge/blob/RDMA-tp2/docs/TP2_BENCHMARK_PLAYBOOK.md), section 4, list every command and flag):
   1. rank 1's helper and worker;
   2. rank 0's helper and worker;
   3. the server (`start_tp2_c1.sh`, `TP2_ONLY=1`).
6. **Check it.** Rerun the 2K A/B from `tp2.yaml` and compare the checksum. For the full benchmark (9 tasks at 2K-96K, 3 thinking tasks at 2K-32K), the parity gate and the profiler, see the branch README's testing section.

## How it is built

- **Split per layer.** The Gated DeltaNet and attention heads and the 17,408 FFN columns are split 8,192 / 9,216, on 1,024-wide Hadamard blocks. Each rank keeps its own recurrent state and INT8 KV cache.
- **Per-layer flow.** Each layer does:
  1. GPU half mixer;
  2. all-reduce 1;
  3. CPU residual add and RMS;
  4. FFN half: GPU at decode, ANE at prefill;
  5. all-reduce 2.
- **Exchange cost.** Each Mac waits 3.05-5.95 ms per verify on its 128 exchanges, counted from posting each exchange until the other Mac's data arrives.
- **Overlap at the vocabulary scoring.** While the ANEs score the vocabulary, the GPU prepares the draft model's keys and values, and later commits the verified state.
- **Prefill.** Up to 4,096 tokens per call: the GPU runs mixers on 512-token tiles while the ANE runs 512-token FFN calls from zero-copy buffers. Only token IDs cross the link.
- **Decode.** Speculative, with an 8- or 16-token tree verify chosen per cycle.
- **Network process.** Networking lives in a separate helper process. Any Thunderbolt socket inside the process that calls the ANE slowed every ANE call by about 1.7x; the cause is not understood.

## Provenance and credit

- **Target:** [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) by the Qwen Team, Copyright 2026 Alibaba Cloud, Apache-2.0. ANEMLL converts and quantizes it independently; these are the 3-bit release 0.2 weights (`vq3pA`).
- **Forge C1:** the release 0.2 weights with the [harness-hub/Qwen3.8-27B-super-adapter](https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter) fused into the fp16 low-rank correction factors: rank 64 for attention, rank 32 for the MLP. The 3-bit codes, LUTs and scales are unchanged.
- **RDMA drivers:** the kext and method are Zhaofeng Li's [tb4-rdma-enabler](https://github.com/zhaofengli/tb4-rdma-enabler); our [fork](https://github.com/Anemll/tb4-rdma-enabler) (commit `be00b1a206da`) adds an installer, tested configurations and benchmarks, with the kext unchanged.
- **Drafter:** DFlash2, from [ProCreations/Ternary-Bonsai-2-27B-DFlash2](https://huggingface.co/ProCreations/Ternary-Bonsai-2-27B-DFlash2), whose notice preserves the z-lab DFlash2 and Prism Bonsai provenance. It was re-distilled against the super-adapter target on agent traces, mostly SWE-smith tasks (Job B), and quantized to LUT4 with GPTQ.
- **No endorsement** by Qwen, harness-hub, ProCreations, z-lab, Prism, Zhaofeng Li or Apple is claimed. See `LICENSE`, `NOTICE` and `QWEN_SOURCE.json`.

## Limitations

- **No automatic fallback.** If either worker stops, requests fail until a manual restart.
- **Hardware coverage.** Measured only on one M6 pair, with a 32 GB host and a 24 GB second node.
- **Drivers and macOS.** With the side-loaded RDMA drivers, Neural Engine calls hung on macOS 27.2, 27.2.1 and a 27.3 beta. All results here come from macOS 27.3 build 26C5047e; run something on the ANE after every OS update.
- **Memory at a 96K context, counting wired ANE programs and memory-mapped weights.**
  - Host: about 15.3-15.9 GiB, including the server.
  - Second Mac: about 13.1 GiB.
  - 24 GB per Mac is the practical minimum. We estimate two 24 GB M6 Macs are enough for this two-node build: the 24 GB second node runs with about 8.6 GiB free, and the host on 24 GB would keep an estimated 5.4-6.9 GiB free (not yet tested).
  - Two 16 GB Macs are too tight at 96K unless the context limit is reduced.
- **Short prompts.** At 2K, prefill is slower than the authors' pipeline-parallel prototype (880 against 951 tok/s). Short tool-result feeds cost a fixed 155-230 ms each.
- **Exactness.** The two-Mac path does not reproduce one Mac exactly: 248 of 253 top-1 tokens agree (98.02%), against 247 (97.63%) for a second one-Mac build.
- **Launcher.** The served launch scripts are not committed to the branch yet; `tp2.yaml` and the playbook give the full launch settings.
- **Energy.** Energy per token has not been measured.
