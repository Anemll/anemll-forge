# Release 0.3: the Super Adapter (Forge C1), ANE + GPU and two-Mac TP2

30 November 2026. Model files: [anemll/anemll-forge-qwen3.8-27B-96K-C1](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-96K-C1)
(one Mac: ANE only and hybrid) and [anemll/anemll-forge-qwen3.8-27B-TP2-C1](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-TP2-C1)
(two Macs).

Release 0.3 adds the harness-hub [Super Adapter](https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter) to the
release 0.2 weights as **Forge C1**, and runs it three ways on the M6: on the Neural Engine alone (this branch), as a
Neural Engine + GPU hybrid on one Mac, and split across two Macs over Thunderbolt 4 (TP2). The hybrid and TP2 are
research builds that need macOS security changes.

## The Super Adapter, fused (Forge C1)

The Super Adapter is a LoRA (rank 96 on the attention and MLP projections) trained with reinforcement learning inside
the coding agents pi, Hermes Agent and OpenCode ([Harness adapters at scale](https://huggingface.co/blog/harness-adapters-at-scale)).
Its change to each weight is 0.1-0.2 %, while the 3-bit quantization error is 21-42 %, so merging it into the weights
and re-quantizing would erase it. Release 0.2 already corrects each 3-bit matrix with a small fp16 low-rank pair; C1
retrains those pairs to carry the adapter as well:

- **Attention** (q, k, v, o of the 16 attention layers): one rank-64 pair per matrix, the release's own size.
- **MLP** (gate, up, down of all 64 layers): a new rank-32 pair per matrix, about 0.26 GiB.
- **Gated DeltaNet, embeddings, output head, the 3-bit codes, lookup tables and scales:** unchanged.
- **Training:** initialised by an activation-whitened SVD of the release correction plus the adapter's change, then
  distilled against BF16 Qwen3.8-27B with the unmerged adapter as teacher, on agent sessions (mostly SWE-smith tasks),
  everything else frozen.
- **Drafter:** the DFlash2 drafter re-distilled on the adapted model's features, LUT4 with GPTQ.

**Accuracy.** C1 moves toward the adapted model on agent work and away from BF16 on generic chat:

| | release 0.2 | exact adapter on release 0.2 | C1 |
|---|---|---|---|
| held-out agent sessions (29 sessions, 495,521 positions), KL to BF16 + adapter | 0.624 | 0.625 | 0.360 |
| same sessions, generated tokens only | 0.0547 | 0.0516 | 0.0489 |
| generic chats, KL-512 to BF16 without adapter (8K entry, 40,023 positions) | 0.0518 | 0.0533 | 0.0761 |
| top-1 agreement with BF16 on the generic chats | 91.9 % | 91.7 % | 90.3 % |

Not evaluated on SWE-bench Pro or Terminal-Bench with the quantized build; the adapter's published results are BF16.

## Three ways to run it

| | Code | Model | macOS security changes |
|---|---|---|---|
| ANE only, one M6 | this branch | 96K-C1 | none |
| Hybrid ANE + GPU, one M6 | [`v8-gpu-ane-prefill`](https://github.com/Anemll/anemll-forge/tree/v8-gpu-ane-prefill) | 96K-C1 (`VARIANT=c1`) | `csrutil enable --without fs`, one read grant on the ANE compile cache |
| Two-Mac TP2, two M6 + Thunderbolt 4 | [`RDMA-tp2`](https://github.com/Anemll/anemll-forge/tree/RDMA-tp2) | TP2-C1 | Reduced Security with user-managed kexts, `csrutil enable --without kext --without fs`, `rdma_ctl enable`, the same read grant |

One set of Core AI packages serves the first two: each 8-layer package holds the ANE-only entries (8-row verify and
64-row prefill at 8K, 16K, 32K, 64K and 96K) next to the hybrid ones, on one copy of the weights. The steps for each
are in the [README](../README.md#release-03-three-ways-to-run-it).

## Measured

**ANE only** (this branch, greedy, thinking off):

| | M6 32 GB | M6 24 GB (the repository as downloaded) |
|---|---|---|
| `forge.py compile --ctx 16K`: derive / compile | 203 s / 5 min 08 s | 21 s / 4 min 09 s |
| decode, 8K entry: code reply / step-by-step arithmetic | 60.7 / 48.1 tok/s | 61.1 / 48.3 tok/s |
| KL-512 output arrays | | byte-identical to the 32 GB Mac's |

**Hybrid ANE + GPU** (branch `v8-gpu-ane-prefill`, M6 24 GB, `agent_deploy.sh VARIANT=c1`, realistic prompt set):

| | |
|---|---|
| compile, every entry | 27 min 11 s |
| decode, 2K / 32K prompts (9 tasks each, token-weighted) | 43.6 / 42.5 tok/s |
| cold prefill, 32,138 tokens | 514 tok/s (62.5 s) |

**Two-Mac TP2** against one Mac running the hybrid (27 November, the same weights, drafter and prompts;
[the article](https://github.com/Anemll/anemll-forge/blob/RDMA-tp2/docs/papers/tp2-two-mac/paper.md)):

| context | prefill, one Mac / two Macs | decode, one Mac / two Macs |
|---|---|---|
| 8K | 575 / 1,166 tok/s | 45.1 / 81.9 tok/s |
| 32K | 513 / 1,027 tok/s | 43.8 / 79.6 tok/s |
| 96K | 354 / 807 tok/s | 35.2 / 59.4 tok/s |

## Source changes on this branch

- Segmented KV history (`KV_SEG`): the cache grows by binding more segments, nothing is copied.
- Release-server host-side speedups (ideas from Greg Martin's anemll-forge-speedup).
- Shared-package builds: the runtime reads the manifest's `alias` (two logical 4-layer chunks per 8-layer package) and
  loads each package once; `forge.py compile` lists each package once; `forge.py compile --ctx` keeps only the
  ANE-only entries up to the cap.

## Requirements and limits

- M6 only, macOS 27.3. The packages use the M6's 8-bit attention (INT8 scores, FP8 softmax and P.V) and carry no M5
  function set, unlike the release 0.2 bundle; M5 support for C1 is planned after this release. ANE only was tested on a 32 GB and a 24 GB M6; the hybrid with C1 on a 32 GB M6 (27 November,
  up to 96K, the development copy of the server) and a 24 GB M6 (up to 32K, this release's branch code).
- C1 goes to 96K; the 192K packages of release 0.2.1 remain for longer contexts without the adapter.
- The hybrid and TP2 lower the security of the whole Mac; use dedicated research machines. Apple supports RDMA over
  Thunderbolt only on Thunderbolt 5 Macs; TP2 on Thunderbolt 4 uses the side-loaded drivers of
  [Anemll/tb4-rdma-enabler](https://github.com/Anemll/tb4-rdma-enabler) and was tested on macOS 27.3 build 26C5047e
  only (Neural Engine calls hung on 27.2, 27.2.1 and a 27.3 beta with the drivers loaded).

## Credits

The target is [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) by the Qwen Team and Alibaba Cloud. The Super
Adapter is the work of the harness-hub team. The drafter derives from
[ProCreations/Ternary-Bonsai-2-27B-DFlash2](https://huggingface.co/ProCreations/Ternary-Bonsai-2-27B-DFlash2) (z-lab
DFlash2, Prism Bonsai provenance). The Thunderbolt RDMA driver is Zhaofeng Li's
[tb4-rdma-enabler](https://github.com/zhaofengli/tb4-rdma-enabler). No endorsement by these projects or Apple is
claimed.
