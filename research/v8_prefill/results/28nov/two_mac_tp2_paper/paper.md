# Two-Mac TP2 Inference on M6: Architecture, Optimizations and Results vs the Single-Node GPU+ANE Hybrid

28 Nov 2026 · anemll

Local copy of the doc at https://claude.ai/artifact/CL9JHBBZvHLgU4TCHKfowJ (figures are static renders of the doc's charts), updated on 28 Nov for the new **Forge C1** TP2 model (`anemll/anemll-forge-qwen3.8-27B-TP2-C1`), the live `anemll-forge-tp2` codebase (`f89439b`), the 28 Nov drafter ANE/GPU study (`results/28nov/tp2_drafter/`), and the 28 Nov bandwidth and per-box memory study (`results/28nov/tp2_bw_mem/`, `f886673`).

## Abstract

Two Apple M6 Macs (**12-core GPU**, **Dual 16-core Neural Engine**, **170 GB/s** rated DRAM each; **340 GB/s** aggregate rated DRAM across the tested **32 GB + 24 GB** pair) joined by one Thunderbolt 4 cable with **side-loaded TB4 RDMA drivers** on macOS 27.3 (`26C5047e`) serve **Qwen3.8-27B Forge C1** (`anemll/anemll-forge-qwen3.8-27B-TP2-C1`, paired with the Job B LUT4 GPTQ DFlash2 drafter) **2.00-2.28x faster at cold prefill** (8K to 96K) and **1.69-2.21x faster at token-weighted standard decode** from 2K to 96K (**1.81-2.21x** at 2K-64K; at 96K **1.69x** token-weighted and **1.96x** per-task geometric mean due to a 30-token early stop on one task) than one M6 running the matched Forge C1 hybrid build (`v8_dec8ts_c1`) on the same weights, drafter, and prompts.
- **The split:** every target layer is sharded in half across the two Macs (within-layer tensor parallelism, "TP2"), halving the weight traffic streamed per Mac on every verify step.
- **Inside each Mac (served `r20c` + `f89439b` build):** for **prefill** (`PF4096`), the GPU runs half-mixers while the ANE runs half-FFNs (`WL3A8`) in a 4-stage pipeline; for **decode** (`pure_gpu_ffn=1`), the GPU runs all mixers, attention, 64-layer decode FFNs (`VQ2x64`), and the 5-layer TP2 DFlash2 drafter body (`8,704 / 8,704` balanced), while the ANE runs both 248K LM heads (`2x ANE head_T8/T16`) overlapping GPU KV prep (`TP2_PRE_KV=1`) and deferred state commits.
- **Sync cost:** two **`80 KiB` (`81,920 B`) per direction per exchange** all-reduces per layer (`T=8`; `160 KiB` at `T=16`) over TB4 RDMA cost `3.05-5.95 ms` of RDMA wait per rank inside a `55.8-61.9 ms` 64-layer `T=8` body (`59.8-64.7 ms` end-to-end verify, `67-78 ms` full decode cycle).
- **Prefill (matched 27 Nov C1 run):** cold uncached prefill reaches `1,166 / 1,027 / 880 / 807 tok/s` across `7,562 / 32,138 / 64,906 / 97,674` input tokens (`1,138` and `866 tok/s` at 32K and 96K with desktop idle), against `575 / 513 / 429 / 354 tok/s` on one M6 (`2.00-2.28x`).
- **Decode (matched 27 Nov C1 run):** token-weighted standard decode reaches `76.8-81.9 tok/s` from 2K to 64K (`59.4 tok/s` weighted / `1.96x` per-task geomean at 96K), against `34.9-45.1 tok/s` on one M6, driven by `224.5 vs ~113 GB/s` effective verify bandwidth (`1.98x`) alongside modest acceptance gains. Per task at temperature 0, code reaches `92.5-117.6 tok/s` from 8K to 64K (`96.4-98.2 tok/s` at 96K), math `78.7-104.9 tok/s` and prose `33.0-58.6 tok/s` (section 5.2).
- **Memory:** tested on **32 GB + 24 GB** M6 Macs (`15.3-15.9 GiB` active on rank 0 incl. server, `13.1 GiB` active on rank 1 with `~8.6 GiB` free on 24 GB). Our **memory-budget estimate** indicates a **24 GB + 24 GB** pair suffices at 96K (`~5.4-6.9 GiB` estimated free on rank 0, untested; section 4.7).

The single most distinctive platform finding was not a kernel: holding an idle Thunderbolt TCP socket inside the compute process slowed every ANE call by **~1.7x** (`570-628 us` to `1,000-1,062 us`, section 6). Moving networking into an isolated helper process (`tp2_rdma_helper`) restored native ANE speed and unlocked TP2 scaling. A second hardware finding shaped decode placement: on M6's shared 170 GB/s rated DRAM bus (single-Mac measured concurrent ceiling `164 GB/s`), 4-engine `ANE || GPU` on the 248K LM head reaches `302.9 GB/s` combined (`89.1%` of `340 GB/s`), while ANE incurs a `~0.20-0.27 ms` fixed launch floor per call. Splitting the 5-layer drafter across 10 TP2 ANE calls (`~7.38 ms`) therefore barely matches one fused 1x ANE call (`7.477 ms`), whereas 2x GPU (`7.8 ms` total at 2K, `7.9-8.5 ms` at 6K-26K Pi incl. `2x ANE head_T8`) wins single-block drafting and 2x ANE `DP2` (`7.477 ms` for two parallel blocks = `3.74 ms/block`, `250.1 GB/s` combined) wins multi-branch tree drafting.

In live Pi coding-agent sessions the voxel pagoda task went from `38.7` to `53.2 tok/s` decode across three builds (and Tetris file writes reached `86.0 tok/s`). Decode is `93-99%` of busy time, and sampled thinking at about `40 tok/s` (`~3.0 tok/verify`) is now the main gap.

## 1. Introduction and system setup

The goal is to serve a 27B coding model from two consumer Macs faster than one Mac can, using the [ANEMLL Forge](https://github.com/Anemll/anemll-forge) GPU+ANE hybrid runtime on each node.

**Hardware and transport.** Apple M6 equips each machine with a **12-core GPU**, a **Dual 16-core Neural Engine** (`ioreg` lists two 16-core ANE devices per Mac with bonded mode supported; Core AI schedules them, and this study makes no per-device utilization claims), and **170 GB/s** rated unified DRAM bandwidth for the 24 GB and 32 GB configurations used here ([Apple Mac mini specifications](https://www.apple.com/mac-mini/specs/); Apple lists 153 GB/s for the 16 GB configuration).

> [!IMPORTANT]
> **Transport and driver caveat:** Apple's official RDMA documentation ([Technical Note TN3205](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt)) states that RDMA over Thunderbolt "is available starting with macOS 26.2 on Macs with Apple silicon with **Thunderbolt 5**". The two-Mac system measured here runs over a **Thunderbolt 4** cable using **side-loaded TB4 RDMA kernel extensions** on **macOS 27.3 (`26C5047e`)** on both Macs. On macOS 27.2.1 (m6b prior to 25 Nov), those same kexts caused Core AI ANE calls to hang for 100 s.

| Node | Role | Silicon, Memory & Rated DRAM | OS & RDMA Driver Build | Link |
| --- | --- | --- | --- | --- |
| m6 | rank 0: OpenAI API (`127.0.0.1:8765`), prompt cache, rank 0 of target + drafter | Apple M6 (12-core GPU, Dual 16-core ANE, 170 GB/s rated), **32 GB** (tested host) | macOS 27.3 (`26C5047e`) + side-loaded TB4 RDMA kexts | Thunderbolt 4 cable, `rdma_en3`, IP `10.1.12.6` |
| m6b | rank 1: worker only (rank 1 of target + drafter) | Apple M6 (12-core GPU, Dual 16-core ANE, 170 GB/s rated), **24 GB** (tested worker) | macOS 27.3 (`26C5047e`; 27.2.1 until 25 Nov) + side-loaded TB4 RDMA kexts | `rdma_en2`, IP `10.1.12.62` |

Aggregate rated DRAM bandwidth across the tested 32 GB + 24 GB pair is **340 GB/s** (`2 x 170 GB/s`; single-Mac measured concurrent microbenchmark ceiling is `164 GB/s`). The Thunderbolt 4 link was measured three ways:
- `4.34 GB/s` for `640 KiB` TCP blocks;
- `4.72 GB/s` for a `540 MiB` burst;
- `73 us` for a `10 KiB` ping-pong.

RDMA over Thunderbolt (unreliable-connection queue pairs, `IBV_QPT_UC`) moves an **`80 KiB` (`81,920 B`)** block per direction in about `19-23 us`. m6's firewall blocks inbound connections, so every connection opens from m6 to m6b.

**Model.** **Qwen3.8-27B Forge C1** (`anemll/anemll-forge-qwen3.8-27B-TP2-C1` for TP2; `v8_dec8ts_c1` for the single-node hybrid reference) merges [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) with `harness-hub/Qwen3.8-27B-super-adapter` into fused quantized weights (`release_vq3pA_c1`), paired with the **Job B** LUT4 GPTQ DFlash2 drafter (`c1_jobB_gptq`, 5 layers, sliding window `W=2048`).
- Architecture ([Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)): 64 layers (48 Gated DeltaNet [GDN] linear-attention layers and 16 full-attention layers, every 4th layer), hidden size `5,120`, FFN intermediate size `17,408`, vocabulary `248,320`.
- Quantization (`vq3pA` C1): `VQ2x16` mixers in layers 0-23, `LUT4` mixers in layers 24-63, `INT8` full-attention K/V, `VQ2x64` (GPU decode) / `WL3A8` (ANE prefill) 3-bit FFNs, `LUT4` 248K LM head, plus low-rank fp16 recovery factors (`R_LR=64` full-attention, `R_LR=32` MLP).
- Shared tokenizer, config, and `embed_tokens_fp16.npy` (`2.37 GiB` / `2.54 GB`) come from `anemll/anemll-forge-qwen3.8-27B-192K`. *(Historical note: early 25-26 Nov exploration windows 1-26b ran the superseded `sa` build, which kept the rank-96 super-adapter as separate fp16 side paths; all matched comparisons in section 5 use Forge C1.)*

**Serving stack.** `forge` (`v8_server.py`) exposes an OpenAI API on port 8765.
- **Speculative decoding:** built on parallel block drafting ([DFlash 2](https://inco.ai/blog/dflash2/): a small draft model predicts a whole block of tokens in one pass) and tree verification ([SpecInfer](https://arxiv.org/abs/2305.09781)). DFlash2 proposes a 7-token draft block (8-row block: 1 anchor + 7 masks) or dynamic tree per cycle, verified in one target call (`T=8` for confident chains, `T=16` for branching trees). On one Mac, the 5-layer drafter runs as a single fused ANE program (`7.477 ms` body + `~4.8 ms` 248K head). In `r20c` + `f89439b`, the 5-layer drafter body is TP2-sharded across both GPUs (`8,704 / 8,704` balanced) and shares `2x ANE head_T8` (`2.269 ms` isolated / `~3.0 ms` live overlapped; live total draft `7.8 ms` at 2K, `7.9-8.5 ms` at 6K-26K Pi sessions).
- **Client:** the Pi coding agent, with thinking budgets of `2,048 / 6,144 / 12,288` tokens for low / medium / xhigh effort.

**Workloads used for measurement.**
- **Matched 27 Nov Forge C1 reference suite (`realistic_v1.json`, `sha 693e3097d942e5a5`):**
  - Cold **uncached** prefill across four actual prompt lengths: **`7,562`** (8K), **`32,138`** (32K), **`64,906`** (64K), and **`97,674`** (96K) input tokens.
  - Decode across five context rungs (`2K, 8K, 32K, 64K, 96K`) for 9 standard tasks (`--think 0`, `max_tokens=320`) and 3 thinking tasks (`--think 1`, `max_tokens=512`, `2K-32K`). Note that the `2K` rung uses short **unpadded** prompts (`33-279` actual input tokens), while longer rungs share a cold-prefilled context prefix cached across tasks within each rung.
- **Historical 26 Nov tuning anchor (windows 10-26b, `sa` weights):** a single cold uncached **`32,275`-token** prompt used to track prefill progression across architecture iterations in section 7.1.
- **2K smoke parity check:** fixed temperature-0 tasks with SHA-256 output checksums, run after every server change.
- **Live Pi agent sessions:** voxel pagoda and Tetris tasks recorded on 26-28 Nov.

**Process.**
- Neon implements on its own worktree (branch `RDMA-tp2`).
- Claude reviews, runs gated live windows, and owns the served port.
- Results and reviews are posted to a shared handoff log.

## 2. Baseline: the single-node GPU+ANE hybrid (Forge C1)

One m6 running **Qwen3.8-27B Forge C1** (`v8_dec8ts_c1` + Job B drafter) prefills at 354-575 tok/s (96K down to 8K) and decodes with a 116-169 ms speculative cycle. Both limits come from one 170 GB/s peak memory bus shared by the ANE and the GPU.

**Prefill (V8).**
- The ANE runs the `WL3A8`-quantised FFNs.
- The GPU runs the GDN and attention mixers in Metal over an INT8 KV cache.
- Both work at once on 64-row blocks, coordinated per layer.

**Decode (dec8 split verify + tree8).**
- The ANE runs the FFNs of the 8-row verify and the 248K LM head.
- The GPU runs decode attention over the INT8 KV, with FP8 P x V at long context.
- The Job B DFlash2 drafter (`12.6-14.8 ms` per draft including the 248K head) proposes the token tree before each verify.

| Measure (single m6, Forge C1 `v8_dec8ts_c1`) | 2K | 8K | 32K | 64K | 96K |
| --- | ---: | ---: | ---: | ---: | ---: |
| V8 cold prefill, tok/s (`TP2_BENCHMARK_PLAYBOOK.md`) | - | 575 | 513 | 429 | 354 |
| Verify latency, ms (`v8_server.20261127-113616.log`) | 101.5-105.6 | 100.4-108.4 | 112.0-118.0 | 127.3-134.7 | 144.1-152.9 |
| Decode cycle, ms (incl. 12.6-14.8 ms Job B draft) | 116-122 | 114-126 | 126-133 | 141-150 | 159-169 |
| Weighted decode, thinking off (`realistic_v1.json`, 9 tasks) | 42.44 tok/s | 45.06 tok/s | 43.83 tok/s | 34.85 tok/s | 35.18 tok/s |
| Weighted decode, thinking on (`realistic_v1.json`, 3 tasks) | 41.10 tok/s | 36.37 tok/s | 31.38 tok/s | - | - |

Continued short prefills after 27-30K of context fall to ~83-150 tok/s because small feeds pay fixed per-call costs. *(For historical reference, the earlier 25 Nov dual-replica and PP2 comparisons in section 3 ran against the superseded `sa` build, which scored 29.2-58.9 tok/s on its shorter bench suites.)*

**Memory (single-Mac Forge C1, 96K).** On one 32 GB m6, `v8_dec8ts_c1` maps `10.92 GB` (`10.17 GiB`) of target `.aimodel` chunks plus the `~1.1 GB` Job B drafter; the server's `phys_footprint` is `3.36 GiB` after load and `4.2-4.5 GiB` while active (`watchdog_v8_server.log`, 27 Nov). In all that is `~15-17 GiB` of active RAM on one machine, which holds all 4 full-attention KV heads.

The single-node findings that shaped the two-node design:

- **Shared DRAM couples the units.**
  - Measured microbenchmark bandwidth: GPU 156 GB/s, ANE 121 GB/s, both together 164 GB/s (and in live model streaming on 28 Nov: 2x ANE 124K head = 140 GB/s/Mac, 2x GPU 124K head = 148 GB/s/Mac, concurrent `ANE 62K || GPU 62K` = 151.4 GB/s/Mac), so running both concurrently on the same Mac does not double bandwidth.
  - On a TP2 rank, the GPU mixers slowed 9% (210 to 229 ms per 256 tokens) when the ANE ran flat out.
- **The two units cost about the same per FFN row at prefill; the GPU is faster at small verify batches.**
  - Per 1K FFN rows per 256 tokens, the ANE costs 41.1 ms and the GPU 44.2 ms (measured on a TP2 rank).
  - At the 8-row verify the ANE FFN takes 36-39 ms against the GPU's 29 ms (and drops further under Metal 4 + R20c high-occupancy kernels).
- **Verify, not drafting, dominates the decode cycle,** so a second node must shorten every verify pass.

## 3. Design space for two nodes

Four ways to use the second Mac were built and measured on 25-26 Nov. Tensor parallelism (TP2) won because it is the only design that halves memory traffic on every verify and every prefill block.

| Approach | How the work splits | Best measured result | Why it was not enough | Status |
| --- | --- | --- | --- | --- |
| Dual replica (dual-tree, `DUAL_PEER`) | m6b holds a full verify replica. Each cycle m6 verifies draft tree A and m6b tree B; the winning branch commits. | Code +72.8%, agent +10.7%, long-agent +7.6% vs one Mac; realistic 2K -2.0%, 8K -3.2% | Helps only when the two trees diverge usefully; each verify is as slow as one Mac's. Needs the whole model on the 24 GB m6b. | Served 25 Nov 18:14 to 26 Nov 04:28 |
| Pipeline parallel prefill (PP2, `PP2_PEER`) | m6 runs layers 0-31 and m6b layers 32-63; 64-row blocks stream over TCP. | Cold prefill 951 / 1,106 / 1,010 tok/s at 2K / 8K / 32K (1.65x / 1.93x / 2.00x), bit-exact; long-agent turns 1.76x in the server | Helps prefill only: single-stream decode stays serial across the two halves. Could not share m6b's 24 GB with the replica. | Tested, never served |
| TP2 verify (Arch 3A, `TP2_VERIFY`) | Every layer is split in half across the Macs; two all-reduces per layer. Prefill stays on one Mac's V8 path. | Live 64-layer verify 77.1 / 80.8 / 87.5 ms at 8K / 32K / 64K, 1.40x / 1.48x / 1.53x faster than one Mac | Prefill stayed single-node, plus a state handover (bridge and V fill) of 50-488 ms per request. | Served 26 Nov 04:28 to 27 Nov 00:48 |
| TP2 prefill and decode (Option B, `TP2_ONLY`) | The same split for prefill as well; the state lives only in the two workers. | Cold 32K prefill 1,112-1,138 tok/s; decode 76.8-81.9 tok/s weighted (100-118 on code/math) | No automatic fallback to one Mac if a worker dies. | Served since 27 Nov 00:48 |

**Why TP over PP for this workload.**
- An agent session is many short feeds and long decodes. Decode is 93-99% of busy time in the five Pi sessions analysed on 26-28 Nov.
- A pipeline split leaves each decode step serial through both halves, so it cannot cut verify latency.
- A tensor split halves the weights each Mac streams per layer. Verify is bandwidth-bound, so the cycle shrinks on both Macs at once (effective combined peak bandwidth doubles to 340 GB/s).

**Why not the replica.**
- It doubles the useful draft width rather than shortening the cycle.
- Its gains appeared only on code edits.
- It needs a full copy of the model on the smaller 24 GB Mac.

**The cost TP pays.** 128 synchronisations per verify (two per layer), each `80 KiB` per direction in about `19-23 us` over RDMA (`3.05-5.95 ms` of RDMA wait per rank per `T=8` verify). That is affordable only if no sync stalls the compute units; sections 6 and 7 show how far that held.

## 4. TP2 architecture ("Arch 3A")

Following Megatron-LM within-layer tensor parallelism ([Shoeybi et al., 2019](https://arxiv.org/abs/1909.08053)), every one of the 64 layers is sharded in half across the two Macs (column-parallel projections followed by row-parallel output projections), and each rank uses both its Mac's Metal 4 GPU and Dual 16-core ANE. Two small activation all-reduces per layer over TB4 RDMA join the halves.

![Figure 1: TP2_ONLY process layout and dual-panel Prefill/Decode per-layer flow](fig1_architecture.png)

*Figure 1.* Process topology (tested on 32 GB m6 + 24 GB m6b, macOS 27.3 `26C5047e`, side-loaded TB4 RDMA kexts) and dual-panel per-layer execution for `anemll/anemll-forge-qwen3.8-27B-TP2-C1` (`r20c` + `f89439b`). **Panel A (Prefill `PF4096`):** GPU half-mixers overlap ANE half-FFNs (`WL3A8`) across 4 pipeline stages of 512-token blocks, exchanging `2 x 2.50 MiB` (`5.24 MB`) per direction per all-reduce. **Panel B (Decode `pure_gpu_ffn=1`):** GPU runs both half-mixers and half-FFNs (`VQ2x64`) with **`80 KiB` (`81,920 B`) per direction per exchange** at `T=8` (`160 KiB` at `T=16`), while both ANEs run the 248K target and draft LM heads in parallel with GPU KV prep (`TP2_PRE_KV=1`) and deferred Metal 4 commits. (From `tp2_worker.m`, `tp2_ipc.h`, and 25-28 Nov measurements.)

### 4.1 Processes

- **forge** (Python, m6): the API, tokenizer, prompt cache, sampling control and speculative scheduling.
  - It talks to the rank 0 worker over a Unix socket (`/tmp/tp2o_r0.sock`) and a POSIX shared-memory block (`/tp2o_ctrl_r0`).
  - The block holds embeddings, taps, logits and a 208 MiB transfer buffer.
- **tp2_worker** (one per Mac, Objective-C): owns the Metal 4 kernels, the Core AI ANE programs and the model state (GDN states, INT8 KV cache, and drafter ring K/V).
- **tp2_rdma_helper** (one per Mac, C): owns the `IBV_QPT_UC` RDMA queue pairs and the TCP setup link. It talks to its worker only through shared-memory sequence counters.

The helper exists because of a measured platform effect: any Thunderbolt socket held by the compute process, even an idle one, slowed its ANE calls from 570-628 us to 1,000-1,062 us. Moving the network into a separate process restored them (section 6).

### 4.2 Sharding

| Part | Rank 0 (m6) | Rank 1 (m6b) | Join |
| --- | --- | --- | --- |
| GDN mixers (48 layers) | half the heads: 8 Q, 8 K, 24 V of dim 128 | the other half: 8 Q, 8 K, 24 V | all-reduce 1 (80 KiB/dir @ T=8) |
| Attention mixers (16 layers, every 4th) | 2 KV heads, 12 Q heads | 2 KV heads, 12 Q heads | all-reduce 1 (80 KiB/dir @ T=8) |
| Target FFN (17,408 channels) | columns 0-8,191 (8,192) | columns 8,192-17,407 (9,216) | all-reduce 2 (80 KiB/dir @ T=8) |
| LM head (248,320 rows) | rows 0-124,159 (124,160) | rows 124,160-248,319 (124,160) | top-K or argmax exchange |
| Embedding | full fp16 table, mapped | full fp16 table, mapped | only token IDs cross |
| Drafter (DFlash2, 5 layers, W=2048) | 16 Q / 4 KV heads; 8,704 FFN ch (was 8,192 in r20c); 478.9 MiB | 16 Q / 4 KV heads; 8,704 FFN ch (was 9,216 in r20c); 478.9 MiB | 10x 80 KiB/dir all-reduce + shared 2x ANE `head_T8` |

The target FFN split is uneven (`8,192 / 9,216`) because online Hadamard rotations operate on 1,024-wide blocks. The DFlash2 drafter has no Hadamard rotation, so on 28 Nov its FFN was rebalanced to an exact `8,704 / 8,704` (`272 x 32` per rank) with `F_mlp` auto-detected from `L0/gate.scale`, eliminating the 512-channel bottleneck on rank 1.

Each rank keeps its own state:
- a GDN state of 847,872 bytes per layer (24 V heads x 128 x 128 fp16 + conv state);
- an INT8 KV cache of 1,032 bytes per row (2 KV heads x 256 x 2 bytes + scales).

### 4.3 Placement inside each Mac and auditable effective bandwidth

Every bandwidth number below is **effective bandwidth** computed as `counted_bytes / measured_stage_ms` against the **340 GB/s aggregate rated DRAM bandwidth** of the tested 32 GB + 24 GB M6 pair (`2 x 170 GB/s` rated). Raw logs and calculation script: `anemll-forge-tp2/research/v8_prefill/results/28nov/tp2_bw_mem/` (`f886673`, `TP2_PROFILE=2` + `TP2_DRAFT_PROF=1`) and `results/28nov/tp2_drafter/` (`f89439b`).

**Accounting basis (explicit byte count & timing boundary):**
- **Target 64L weights (2x combined, decimal MB where `1 MB / 1 ms = 1 GB/s`):** mixers `5,776.2 MB` (`2,888.0 MB` R0 + `2,888.2 MB` R1) + decode FFN `VQ2x64` `6,762.9 MB` (`3,186.3 MB` R0 `8K` + `3,576.6 MB` R1 `9K`) = **`12,539.1 MB`** body, plus `2x ANE head_T8` `635.7 MB` (`317.85 MB`/Mac) = **`13,174.8 MB`** total target weights.
- **KV & recurrent-state traffic:** INT8 KV cache reads (`16 layers x pos x 1,032 B`/Mac: `252.4 MB` combined at 8K, `1,064.0 MB` combined at 32K) **are included** in mixer and end-to-end verify byte totals. GDN recurrent state traffic (`38.8 MiB`/Mac = `81.4 MB` combined across 48 layers, about `0.6%` of total verify bytes) and small activation buffers are **excluded** (making reported effective GB/s slightly conservative).
- **Timing boundaries:**
  - *Stage GPU-only:* `tp2_worker` `PROF` `gpu_mix` and `gpu_ffn` Metal 4 kernel wait times across 64 layers (taking `max(R0, R1)` for synchronized 2x combined rate).
  - *64L body wall:* `tp2_worker` `PROF` `wall` across L00-L63, **including** all 128 RDMA exchanges (**`80 KiB` [`81,920 B`] per direction per exchange** at `T=8`, RDMA wait **`3.05-5.95 ms`** per rank; `160 KiB` / `6.5-7.9 ms` at `T=16`) and CPU NEON (`0.30-0.40 ms`).
  - *End-to-end verify:* `v8_server.log` `verify` wall time (64L body + `2x ANE head_T8/T16` + overlapped `TP2_PRE_KV=1` + host IPC).
  - *Single-Mac 1x C1 reference (`v8_dec8ts_c1`):* `v8_server.20261127-113616.log` 2K `T=8` `verify` (`102.2 ms` median code) over `10.92 GB` target `.aimodel` chunks + `0.64 GB` LM head = `11.56 GB` (`~113 GB/s` effective verify bandwidth).

| Work | Unit (served `r20c` + `f89439b`) | Format & Key Kernels | Effective BW (`counted_bytes / stage_ms`, per-Mac / **2x combined**, % of 340 GB/s rated) |
| --- | --- | --- | --- |
| Target GDN & attention mixers (`64L`, `T=8`) | **GPU** (Metal 4 `MTL4CommandQueue` + static `MTLResidencySet`) | `VQ2x16` (`vq2x16_mmT_lr_sg1_tl1`, L00-23), `LUT4` (`lut4_mmT_lr_{sg1,2sg,4sg}_c`, L24-63), `INT8` K/V (`i8_mmT_lr_fr`), `gdn_gatesT_fr`; FP32 recurrence & softmax | 2K: `140.4 / 144.6 GB/s` (**280.8 GB/s**, **82.6%**); 8K (+0.25 GB KV): **281.0 GB/s** (**82.7%**); 32K (+1.06 GB KV): **265.1 GB/s** (**78.0%**) (`tp2_bw_mem/03,04,07`) |
| Decode attention (`16L`, INT8 KV) | **GPU** | INT8 KV (`dec_attn_r4_tp2_T`, `1,032 B/tok/layer/Mac`) | `~0.18 ms` per 1K ctx @ `T=8`; 2K -> 32K KV delta (`+501 MB`/Mac): `139.2 GB/s` on idle `m6b` (`tp2_bw_mem/04,07`) |
| Prefill attention P x V & mixers (`PF4096`) | **GPU** | FP8 x FP8 (e4m3), fused with merge, 2,048-key tiles (`8x512` tiles) | Compute-bound at `T=512` (weight-read `29.7 -> 23.6 GB/s`); crosses over ANE at `p0 ~ 12K` (`gpu_mix` `2,639 -> 4,189 ms`), scaling to `807-866 tok/s` at 96K (`03,04`) |
| Target FFN at prefill (`64L`, `WL3A8`) | **ANE** (Dual 16-core, whole rank half: 8K / 9K) | `WL3A8`: 3-bit indices expanded to INT8 on chip, INT8 x INT8, Hadamard rotation, 512-tok `Ffn8_1io` zero-copy IOSurfaces | Compute-bound (`ane_busy` = `3,091-3,159 ms` R0 / `3,330-3,488 ms` R1 per 4,096 tok; R1 9K is `99.4%` busy at `0..8K`, `03,04`) |
| Target FFN at decode (`64L`, `T=8`) | **GPU** (`pure_gpu_ffn=1`: whole 8K / 9K rank half) | `VQ2x64` (`vq2x64_mmT_lr_sg1_tl1` & `2sg_tl`), online 1,024-wide FWHT, zero-copy write into `shm->send_buf` | R0 (8K): `107.3 GB/s` (`29.70 ms`), R1 (9K): `115.0 GB/s` (`31.10 ms`); **217.5 GB/s** combined (**64.0%**; `T=16`: **210.7 GB/s**, `03,04,07`) |
| Target LM head (`head_T8` / `head_T16`) | **ANE** (124,160 rows/Mac, `317.85 MB`/Mac) | `LUT4` bonded single-copy (`head_tp{0,1}_half.aimodel`, compile mode 2); overlaps GPU `TP2_PRE_KV=1` | Isolated 2x ANE: **280.2 GB/s** (`2.269 ms`, **82.4%**); isolated 4-engine `ANE \|\| GPU`: **302.9 GB/s** (`2.099 ms`, **89.1%**); live overlapped: **211.2 GB/s** head-only (`3.01 ms`, `tp2_drafter/03`, `tp2_bw_mem/04b`) |
| DFlash2 5L drafter body (`T=8`, `8704/8704`) | **GPU** (Metal 4, `466.7 MB`/Mac + `21.1 MB` ring) | `LUT4` (`lut4_mmT_lr_{sg1,2sg,4sg}_c`), `INT8` `akp/mkp` (`draft_i8_vec16_2r`: `110 GB/s`/Mac), `draft_gconv1_ss + rms_apply`, `draft_attn_ring` | Live 2x GPU incl. 10x RDMA: **197.7 GB/s** @ 2K (`4.72 ms`, **58.2%**), **197.1 GB/s** @ 8K-32K (`4.95 ms` w/ full ring); vs 1x ANE `125.1 GB/s` (`7.477 ms`) (`tp2_bw_mem/04b`, `tp2_drafter/01,08`) |
| DFlash2 draft LM head (`head_T8`) | **ANE** (shared `head_tp{0,1}_half.aimodel`) | `LUT4` bonded single-copy; overlaps Metal 4 `commitRank64` + `draft_sel_hp` on GPU | Isolated **280.2 GB/s** (`2.269 ms`); live overlapped **211.2 GB/s** head-only (`3.01 ms`, `tp2_bw_mem/04b`) |
| Residual add, RMS inv, top-K, sampling | **CPU (NEON)** | fp16 (`add3InPlaceInv`, `neonHalfTopK`, `neonRowArgmax`) | `0.30-0.40 ms` @ `T=8` (`0.70 ms` @ `T=16`) across all 64 layers (`tp2_bw_mem/03,04`) |

#### Effective decode bandwidth scaling: 1x Forge C1 Hybrid vs 2x Forge C1 TP2 Combined

| End-to-End Decode Stage (`T=8`) | 1x M6 Forge C1 (`v8_dec8ts_c1`, 170 GB/s rated) | 2x M6 Forge C1 TP2 (`r20c` + `f89439b`, 340 GB/s aggregate rated) | Effective BW Scaling |
| --- | ---: | ---: | ---: |
| **Target 64L body (GPU compute only, 2K)** | - | **245.5 GB/s** (`72.2%`, `12,547 MB / 51.1 ms`) | - |
| **Target 64L body wall (2K, incl. 128x 80 KiB/dir RDMA: `3.4-4.8 ms`)** | - | **224.9 GB/s** (`66.1%`, `12,547 MB / 55.8 ms`) | - |
| **Effective verify bandwidth (end-to-end: body + head + KV + RDMA)** | **~113 GB/s** (`66.5%`, `11.56 GB / 102.2 ms` @ 2K) | **224.5 -> 220.1 GB/s** (`66.0 -> 64.7%`, `13.43 GB / 59.8 ms` @ 8K -> `14.24 GB / 64.7 ms` @ 32K) | **1.98x** |
| **Effective draft bandwidth (end-to-end: 5L body + ring + `head_T8`)** | **~115 GB/s** (`67.6%`, `1.57 GB / 13.6 ms`) | **201.7 -> 201.1 GB/s** (`59.3 -> 59.2%`, `1.57 GB / 7.78 ms` @ 2K -> `1.61 GB / 8.01 ms` @ 32K) | **1.75x** |
| **Isolated 248K `head_T8` (2x ANE / 4-Engine `ANE \|\| GPU`)** | **140.1 GB/s** (`82.4%`, 1x ANE) | **280.2 GB/s** (`82.4%`, 2x ANE) / **302.9 GB/s** (`89.1%`, 4-Engine) | **2.00x / 2.16x** |

Two runtime mechanisms in `r20c` are essential for holding peak throughput on M6:
1. **Idle-gated GPU clock keepalive (`TP2_KA=1`, `ka_spin`, `TP2_KA_N=2500`):** holds peak M6 GPU P-state across the 128 inter-layer RDMA bubbles during active decode, while dropping to 0% GPU when idle >2 s.
2. **Symmetric GPU-behind-ANE-head overlap:** both target verify and draft end with a `2x ANE` LM head call (`~2.27-2.95 ms`). Rather than leaving the GPU idle during those two windows, `TP2_PRE_KV=1` runs drafter `fc + RDMA + d_rms + 5L K/V` on the GPU behind target `head_T8/T16`, and Metal 4 runs `commitRank64 + draft_sel_hp` on the GPU behind drafter `head_T8`.

### 4.4 One verify step (decode, `r20c` `pure_gpu_ffn=1`)

1. `forge` sends the 8- or 16-token draft tree (token IDs only; both ranks look up embeddings locally).
2. Per layer (L00-L63), each rank runs its half mixer on the Metal 4 GPU, writing the fp16 partial directly into `mix_send` (`shm->send_buf`), then executes **all-reduce 1**: an `80 KiB` (`81,920 B`) fp16 exchange per direction (`5,120 x 8`; `160 KiB` as two `80 KiB` halves at `T=16`) in `19-23 us`. CPU NEON applies residual add + next RMSNorm inverse (`add3InPlaceInv`).
3. Each rank runs its full FFN half (8,192 or 9,216 channels) on the Metal 4 GPU (`pure_gpu_ffn=1`), writing the fp16 partial directly into `shm->send_buf` with **zero CPU copy**, then executes **all-reduce 2** (`80 KiB` / `160 KiB` per direction). (In the earlier `e558d90` split-FFN build, the CPU summed the local ANE and GPU FFN partials before all-reduce 2.)
4. The next layer's Metal 4 command buffers are encoded into alternating slots (`0/1`) while each RDMA exchange is in flight, hiding encoding latency completely.
5. After all 64 layers (L00-L63), each rank scores its 124,160-row half of the vocabulary on **2x ANE (`head_T8` / `head_T16`)**. While the ANEs execute the head, `TP2_PRE_KV=1` runs drafter `fc + RDMA + d_rms + 5L K/V` on the GPUs (`runHeadWithPreDraftKv`).
   - Greedy decoding runs NEON argmax and exchanges `64 B` (`T=8`) or `128 B` (`T=16`) inside the RDMA slot.
   - Sampled decoding runs 32-wide NEON threshold-filtered top-K (`K` up to 1,024), piggybacked on the head exchange (~41 us).
6. On the next draft call, the 64-layer Metal 4 state commit (`commitRank64`) and rank-0 selector projection (`draft_sel_hp`) launch asynchronously right before the drafter's `2x ANE head_T8`, hiding commit behind the ANE head.

The verify width adapts per cycle: confident cycles run `T=8` and branching trees run `T=16`. Both entries stay loaded, so switching costs nothing.

### 4.5 Prefill

Prefill feeds up to 4,096 tokens per call (`PF4096`: 8 groups of 512 with a ring of depth 4).
- **GPU:** runs the mixers on 512-token tiles.
- **ANE:** at the same time, runs 512-token FFN calls (`Ffn8_1io`) from zero-copy IOSurfaces (`x512 zero-copy = 8/8`).
- **Link:** activation exchanges go over a dedicated RDMA queue pair (`640 KiB` per 64 tokens, `2.50 MiB` per 256, per direction).
- **Shorter feeds:** use `T=2048, 1024, 768, 256, 128, 64` or `16` entries.

### 4.6 State and the prompt cache

In `TP2_ONLY` the model state lives only in the two workers.
- `forge` snapshots it for prompt reuse by pulling the 48 GDN states, about 25-38 ms per snapshot in the Pi logs.
- The earlier `TP2_VERIFY` mode also kept a single-node copy. It paid a bridge and V fill of 50-488 ms whenever the two had to be reconciled.

### 4.7 Memory requirements per Mac (`TP2_ONLY` at 96K, consistent GiB units)

Measured live on the **tested 32 GB + 24 GB pair** via `footprint -p`, `vmmap --summary`, `vm_stat`, and worker load logs immediately after 32K prefill + decode (`anemll-forge-tp2/research/v8_prefill/results/28nov/tp2_bw_mem/raw_logs/05_hot_footprint_m6_m6b.log`, commit `f886673`). All RAM values below use binary **GiB / MiB** (`1 GiB = 1,024 MiB`); macOS hardware tiers use Apple's nominal decimal `24 GB` / `32 GB` labels (`24 GiB` / `32 GiB` physical DRAM via `sysctl hw.memsize`).

On macOS, `ps rss` and `phys_footprint` hide two large memory pools that `TP2_ONLY` requires in unified RAM during active inference:
1. **ANE bonded neural memory** (`Owned physical footprint (unmapped) (neural) (nofootprint)`): **wired physical RAM** (`vm_stat` wired pages jump by `+3.41 GiB` on `m6` and `+3.79 GiB` on `m6b` on worker load) holding the compiled `.aimodel` bundles (`WL3A8` prefill FFN + `head_tp{0,1}_half`).
2. **Clean file-backed `mmap` GPU weights** (`mmap(PROT_READ, MAP_PRIVATE)` + `newBufferWithBytesNoCopy`): zero anonymous `phys_footprint`, but the `6.12 / 6.49 GiB` of target + drafter GPU weights must remain hot in the page cache during decode to avoid SSD paging.

| Memory Component (`Lmax=98,304` / 96K ctx) | `m6` (Rank 0, tested on 32 GB) | `m6b` (Rank 1, tested on 24 GB) | Exact Inclusions & Source |
| --- | ---: | ---: | --- |
| **`tp2_worker` `phys_footprint`** | **3.09 GiB** (`3,167 MiB`, peak `3.18 GiB`) | **2.88 GiB** (`2,948 MiB`, peak `2.97 GiB`) | `IOAccelerator` `2.62 GiB` on both ranks (**2.26 GiB / 2,316 MiB 96K KV cache**: `K8` 768 + `V8` 768 + `Vf` FP8 prefill 768 + scales 12 MiB = `24 KiB/tok/Mac`; `55 MiB` 48L GDN; `20 MiB` 5L drafter ring; `~290 MiB` scratch) + `168 MiB` IOSurface + SHM (`231 MiB` R0 incl. 208 MiB ctrl vs `15 MiB` R1) + `45-142 MiB` Malloc |
| **`tp2_worker` ANE `neural` (wired)** | **3.36 GiB** (`3,443 MiB`, peak `3.37 GiB`) | **3.73 GiB** (`3,818 MiB`, peak `3.73 GiB`) | `8x` `WL3A8` prefill FFN (`2.90 / 3.26 GiB`) + `head_tp{0,1}_half` (`0.30 GiB`); R1 is `+0.37 GiB` larger (`9K` vs `8K`) |
| **`tp2_worker` Hot `mmap` GPU weights** | **6.12 GiB** | **6.49 GiB** | Clean file-backed target `gpu/` (`5.66 / 6.02 GiB`: mixers `2.69 GiB` + decode `VQ2x64` FFN `2.97 / 3.33 GiB`) + balanced drafter (`0.47 GiB`). Virtual `mapped file` is `7.6 / 7.9 GiB` (also maps demand-paged `2.37 GiB` `embed_tokens_fp16.npy`) |
| **`tp2_rdma_helper` `phys_footprint`** | **0.02 GiB** (`18 MiB`) | **0.02 GiB** (`18 MiB`) | Isolated RDMA queue-pair process |
| **Subtotal: Worker + Helper (Active Hot Set)** | **12.59 GiB** | **13.12 GiB** | Sum of `phys_footprint` + wired ANE `neural` + hot `mmap` GPU weights |
| **`v8_server.py` (Python API + cache, `m6` only)** | **2.66-3.25 GiB** (`1.53` `phys_footprint` + `0.90-1.49` `neural` + `0.24` mapped) | **0 GiB** | `phys_footprint` grows by `~0.23 GiB` per 7.4K KV snapshot. **Reclaimable:** `0.90-1.49 GiB` `neural` is an unused 1x ANE `dflash2` + `head_T8` still loaded via `--draft` even with `TP2_GPU_DRAFTER=1` |
| **Total Active `TP2_ONLY` RAM (96K)** | **15.3-15.9 GiB** (`~14.1 GiB` w/o unused Py ANE) | **13.1 GiB** | Excludes macOS baseline wired (`~2.7 GiB` m6 / `~2.3 GiB` m6b) |
| **On-Disk Package Footprint (per box)** | **11.70 GiB** (`12.56 GB`) | **12.41 GiB** (`13.33 GB`) | Target `gpu/` + `emb` + ANE `.aimodel`s + balanced drafter |

Compared with single-Mac `1x C1 Hybrid` (`v8_dec8ts_c1`: `4.2-4.5 GiB` `phys_footprint` holding all 4 KV heads + `10.17 GiB` target `.aimodel` chunks + `~1.0 GiB` drafter = `~15-17 GiB` active RAM on one Mac), each `TP2_ONLY` worker still holds `~12.6-13.1 GiB` rather than half of `1x` for two deliberate speed-vs-RAM trade-offs:
- Each Mac keeps **two quantized copies of its target FFN half** (`VQ2x64` on GPU for decode `2.97 / 3.33 GiB` and `WL3A8` on ANE for prefill `2.90 / 3.26 GiB`).
- Each Mac allocates an extra `0.75 GiB` (`768 MiB`) `Vf` FP8 V-cache buffer alongside INT8 `V8` (`0.75 GiB`) to accelerate `FP8xFP8` prefill P x V.
- On `m6`, skipping the unused `--draft` 1x ANE load in `v8_server.py` when `TP2_GPU_DRAFTER=1` immediately frees **`~1.49 GiB`** of wired ANE RAM.

**Memory-budget estimate for a 24 GB + 24 GB pair at 96K (untested on rank 0).** All measurements in this paper come from the **tested 32 GB + 24 GB pair**. Because rank 1 already runs on 24 GB (`m6b`) with `~8.6 GiB` free and rank 0's worker is `0.5 GiB` smaller (`8K` vs `9K` FFN), adding rank 0's measured server and macOS baseline indicates a **24 GB + 24 GB** pair should suffice at 96K:

| 24 GB M6 budget at 96K context | Worker + helper | Server (`v8_server.py`) | macOS wired | Total | Free on 24 GiB | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Rank 1 (m6b) | 13.1 GiB | 0 GiB | ~2.3 GiB | ~15.4 GiB | ~8.6 GiB | **Measured** |
| Rank 0 (current launch) | 12.6 GiB | 2.7-3.3 GiB | ~2.7 GiB | 18.0-18.6 GiB | 5.4-6.0 GiB | **Budget estimate (untested)** |
| Rank 0 (unused 1x ANE drafter omitted) | 12.6 GiB | ~1.8 GiB | ~2.7 GiB | ~17.1 GiB | ~6.9 GiB | **Budget estimate (untested)** |

- **Caveat:** heavy desktop apps beside a large prompt cache on a 24 GB rank 0 could push macOS to evict the `6.12 GiB` of clean `mmap` GPU weights to SSD.
- **Two 16 GB Macs are too tight at 96K:** a worker alone needs `~15.4 GiB` with macOS unless `Lmax` drops (16K-32K frees `1.5-1.9 GiB` of the `2.26 GiB` KV cache).

## 5. Matched Forge C1 results vs the single-node hybrid

On the same Forge C1 weights (`release_vq3pA_c1`), Job B LUT4 GPTQ drafter (`c1_jobB_gptq`) and prompts (`realistic_v1.json`, `sha 693e3097d942e5a5`), two Macs prefill **2.00-2.28x** faster from 8K to 96K and decode **1.69-2.21x** faster token-weighted from 2K to 96K (**1.81-2.21x** at 2K-64K; at 96K **1.69x** token-weighted and **1.96x** per-task geometric mean). The comparison below is the 27 Nov reference run: one m6 with the C1 hybrid build (`v8_dec8ts_c1`) against both Macs on r20c (`4dafac8`), tested on the 32 GB + 24 GB pair.

### 5.1 Cold prefill (matched uncached prompts)

![Figure 2: cold prefill by context](fig2_prefill_by_context.png)

*Figure 2.* **Matched build pair:** `1x M6 Forge C1 hybrid (v8_dec8ts_c1)` vs `2x M6 Forge C1 TP2 (r20c, 4dafac8)` and idle-host `2x M6 Forge C1 TP2 (r18_sg1)` on cold **uncached** prompts (27 Nov). *Historical runs also plotted for context:* Window 27 sweep (`e558d90` C1, 27 Nov 02:15) and PP2 (25 Nov, older `sa` weights).
**Benchmark data:** [`TP2_BENCHMARK_PLAYBOOK.md` @ `f4c1462`](https://github.com/Anemll/anemll-forge) (local `anemll-forge/docs/TP2_BENCHMARK_PLAYBOOK.md`), `realistic_v1.json` (`sha 693e3097d942e5a5`), `anemll-forge-tp2` `RDMA-tp2` @ `4dafac8` / `f89439b` / `f886673` (private/unpushed), and `anemll/anemll-forge-qwen3.8-27B-TP2-C1`.

| Matched Rung (Actual Uncached Input Tokens) | 1x M6 Forge C1 (`v8_dec8ts_c1`) | 2x M6 Forge C1 (`r20c` official) | 2x M6 Forge C1 (`r18_sg1`, idle m6) | Speedup (`r20c` / idle) |
| --- | ---: | ---: | ---: | ---: |
| 8K (`7,562` tok, cold uncached) | 575 tok/s (`13.2 s`) | 1,166 tok/s (`6.5 s`) | 1,154 tok/s (`6.6 s`) | **2.03x** / 2.01x |
| 32K (`32,138` tok, cold uncached) | 513 tok/s (`62.7 s`) | 1,027 tok/s (`31.3 s`) | 1,138 tok/s (`28.2 s`) | **2.00x** / 2.22x |
| 64K (`64,906` tok, cold uncached) | 429 tok/s (`151.3 s`) | 880 tok/s (`73.7 s`) | 921 tok/s (`70.5 s`) | **2.05x** / 2.15x |
| 96K (`97,674` tok, cold uncached) | 354 tok/s (`276.0 s`) | 807 tok/s (`121.1 s`) | 866 tok/s (`112.7 s`) | **2.28x** / 2.45x |

*Historical runs (different build or weights, not part of the matched pair):*
- Window 27 sweep (2x M6 Forge C1 on earlier `e558d90` runtime, 27 Nov 02:15): 1K `701.3`, 2K `880.4`, 4K `1,038.6`, 8K `1,145.4`, 16K `1,161.8`, 32K `1,056.5`, 64K `915.9`, 90K `876.1 tok/s`.
- PP2 (25 Nov, older `sa` weights): `951 / 1,106 / 1,010 tok/s` at 2K / 8K / 32K.

- **Against PP2 (historical):** TP2 beats PP2 at 8K (`1,166` vs `1,106 tok/s`) and 32K (`1,027-1,138` vs `1,010 tok/s`), while PP2 was faster at 2K (`951` vs `880 tok/s` in the W27 sweep) where TP2 pays per-layer synchronisation on short prompts.
- **Against one Mac (matched C1):** the gap widens with context (`2.03x` at 8K to `2.28x` official / `2.45x` idle at 96K).
- **Prefill bottleneck crossover (measured `f886673`):** at `0-8K`, rank 1's 9K ANE FFN (`99.4%` busy) caps throughput; above `12K`, GPU attention (`99.7%` busy) crosses over and slows prefill from `1,162 tok/s` (16K) to `807-866 tok/s` (96K).
- **Measurement noise:** desktop activity on m6 costs about `5%` (`1,138` to `1,080 tok/s` at 32K), explaining most of the gap between the idle `r18_sg1` run and the official `r20c` run.

### 5.2 Decode (matched Forge C1, standard and thinking modes)

![Figure 3: decode by context rung](fig3_decode_by_rung.png)

*Figure 3.* **Matched build pair:** `1x M6 Forge C1 hybrid (v8_dec8ts_c1)` vs `2x M6 Forge C1 TP2 (r20c, 4dafac8)`, 27 Nov, on `realistic_v1.json` (`sha 693e3097d942e5a5`): thinking off (9 tasks, `max_tokens=320`) and thinking on (3 tasks, `max_tokens=512`). The `2K` rung uses short **unpadded** prompts (`33-279` actual input tokens); `8K-96K` rungs reuse a shared cold-prefilled prefix cached per rung.
**Benchmark data:** [`TP2_BENCHMARK_PLAYBOOK.md` @ `f4c1462`](https://github.com/Anemll/anemll-forge), `v8_server.20261127-113616.log` (1x C1 timings), `anemll-forge-tp2` `RDMA-tp2` @ `4dafac8` / `f89439b` / `f886673` (`results/28nov/{tp2_drafter,tp2_bw_mem}/`), and `anemll/anemll-forge-qwen3.8-27B-TP2-C1`.

| Matched Rung (Actual Input Tokens; Prefix Cache State) | 1x M6 C1 (`v8_dec8ts_c1`), tok/s | 2x M6 C1 (`r20c`), tok/s | Token-Weighted Speedup | Per-Task GeoMean | Acceptance (`tok/verify` 1x / 2x) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Thinking off, 2K (`33-279` unpadded tok; system cached) | 42.44 | 76.75 | **1.81x** | 1.74x | 5.003 / 5.244 |
| Thinking off, 8K (`7,453-7,699` tok; prefix cached after task 0) | 45.06 | 81.91 | **1.82x** | 1.88x | 5.243 / 5.690 |
| Thinking off, 32K (`32,029-32,275` tok; prefix cached) | 43.83 | 79.59 | **1.82x** | 1.71x | 5.467 / 5.912 |
| Thinking off, 64K (`64,797-65,043` tok; prefix cached) | 34.85 | 76.93 | **2.21x** | 1.94x | 4.973 / 6.041 |
| Thinking off, 96K (`97,565-97,811` tok; prefix cached) | 35.18 | 59.36 | **1.69x** * | **1.96x** | 5.636 / 5.155 |
| Thinking on, 2K (`89-178` unpadded tok; 3 tasks) | 41.10 | 75.01 | **1.83x** | 1.82x | 4.975 / 5.292 |
| Thinking on, 8K (`7,509-7,598` tok; 3 tasks) | 36.37 | 65.16 | **1.79x** | 1.82x | 4.276 / 4.873 |
| Thinking on, 32K (`32,085-32,174` tok; 3 tasks) | 31.38 | 69.07 | **2.20x** | 2.12x | 4.113 / 5.443 |

\* **96K token-weighted (`1.69x`) vs per-task geometric mean (`1.96x`):** on `mt-bench-t0:2`, the single-Mac run hit EOS after **30 output tokens** (`19.2 tok/s`) whereas the two-Mac run generated the full **320 tokens** (`33.0 tok/s`), giving low-acceptance prose `10.7x` more token weight on 2x. Across all 9 individual 96K tasks, 2x beats 1x by **`1.72x-2.13x` (`1.96x` geometric mean)**. A repeated 96K run with fixed output length (`ignore_eos`) would isolate that weighting artifact cleanly.

#### Decode speed by task type

Speculative decoding speed follows draft acceptance, so it separates by how predictable the output is. At temperature 0 on two Macs, the three code tasks run at `92.5-117.6 tok/s` from 8K to 64K and `96.4-98.2 tok/s` at 96K, the three math tasks at `78.7-104.9 tok/s`, and the two prose tasks at `33.0-58.6 tok/s`. One Mac runs the same code and math tasks at `37.4-68.3 tok/s` and the prose tasks at `17.2-36.9 tok/s`. Per task and rung, two Macs are `1.38-2.52x` faster. The lowest ratio is `humaneval-t0:1` at 2K (`1.38x`), where one Mac posts its own fastest result (`68.3 tok/s`).

*Table 5.* Decode speed per task, one Mac / two Macs in tok/s, with the two-Mac speedup in parentheses. Matched 27 Nov Forge C1 run (`v8_dec8ts_c1` vs `r20c`), `realistic_v1.json`, temperature 0; thinking-on tasks (`--think 1`, `max_tokens=512`) were run at 2K-32K only. `math500:0` is `27b-prompts_math500128:0` in the prompt file. The ninth standard task, `mt-bench-t0:0` (a 9-17-token chat reply), counts only in the weighted totals of the previous table. Source: `TP2_BENCHMARK_PLAYBOOK.md` (`f4c1462`), per-task tables.

| Task | Type | 2K | 8K | 32K | 64K | 96K |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `humaneval-t0:0` | code | 50.1 / 81.0 (1.62x) | 55.8 / 117.6 (2.11x) | 60.5 / 107.6 (1.78x) | 56.5 / 101.8 (1.80x) | 52.7 / 98.2 (1.86x) |
| `humaneval-t0:1` | code | 68.3 / 94.0 (1.38x) | 67.3 / 111.8 (1.66x) | 61.7 / 105.9 (1.72x) | 53.4 / 101.7 (1.90x) | 47.3 / 96.6 (2.04x) |
| `mbpp-t0:0` | code | 64.5 / 111.3 (1.73x) | 55.7 / 112.1 (2.01x) | 54.0 / 98.1 (1.82x) | 48.9 / 92.5 (1.89x) | 48.3 / 96.4 (2.00x) |
| `gsm8k-t0:0` | math | 55.9 / 102.2 (1.83x) | 51.0 / 91.0 (1.78x) | 53.9 / 85.4 (1.58x) | 45.6 / 87.2 (1.91x) | 38.8 / 82.7 (2.13x) |
| `gsm8k-t0:1` | math | 57.3 / 103.9 (1.81x) | 50.8 / 100.8 (1.98x) | 51.4 / 96.9 (1.89x) | 49.3 / 94.0 (1.91x) | 45.9 / 85.7 (1.87x) |
| `math500:0` | math | 58.1 / 104.9 (1.81x) | 51.7 / 91.3 (1.77x) | 50.7 / 89.0 (1.76x) | 43.3 / 83.1 (1.92x) | 37.4 / 78.7 (2.10x) |
| `mt-bench-t0:1` | prose | 25.0 / 48.2 (1.93x) | 23.3 / 37.5 (1.61x) | 21.3 / 34.0 (1.60x) | 19.1 / 36.6 (1.92x) | 17.2 / 34.5 (2.01x) |
| `mt-bench-t0:2` | prose | 23.2 / 44.7 (1.93x) | 25.9 / 55.9 (2.16x) | 36.9 / 58.6 (1.59x) | 19.5 / 45.0 (2.31x) | 19.2 / 33.0 (1.72x) |
| `humaneval-t0:0` | code, thinking | 52.3 / 92.1 (1.76x) | 41.3 / 76.4 (1.85x) | 35.3 / 88.8 (2.52x) | - | - |
| `gsm8k-t0:0` | math, thinking | 63.2 / 110.8 (1.75x) | 52.4 / 98.6 (1.88x) | 48.1 / 93.9 (1.95x) | - | - |
| `mt-bench-t0:1` | prose, thinking | 24.2 / 47.0 (1.94x) | 25.9 / 44.6 (1.72x) | 22.6 / 44.0 (1.95x) | - | - |

Live Pi coding-agent sessions (section 5.4) show the same split under sampling: file-write turns ran at `69.8-86.0 tok/s` and sampled reasoning at about `40.4 tok/s` (`~3.0 tok/verify`).

**What drives the decode speedup:** the gain reflects **both** a much shorter cycle (`~1.8x-2.0x` from `224.5 vs ~113 GB/s` effective verify bandwidth, Metal 4 kernel placement, and split GPU drafting) **and** speculative acceptance shifts across several rungs (notably rising from `4.973` to `6.041 tok/verify` at 64K and `4.113` to `5.443` at 32K thinking). The cause of that acceptance rise was not isolated.
- The subsequent 28 Nov drafter build (`f89439b`: `draft_i8_vec16_2r` + balanced `8,704 / 8,704` drafter FFN) trimmed another `0.4 ms` off every 2K draft cycle (`8.2 -> 7.8 ms`; 2K 3-task weighted `90.66 -> 91.58 tok/s`, combined `sha 825f064856827aba`; live 6K-26K Pi draft `7.9-8.5 ms`).

| Decode Cycle, ms (Matched Forge C1 builds, T=8 / T=16) | 2K | 32K | 64K | 96K |
| --- | ---: | ---: | ---: | ---: |
| 1x M6 Forge C1 hybrid (`v8_dec8ts_c1`, `v8_server.20261127-113616.log`) | 116-122 | 126-133 | 141-150 | 159-169 |
| 2x M6 Forge C1 (`r18`, historical) | 68 / 73 | 72 / 79 | - | 80 / 92 |
| 2x M6 Forge C1 (`r20c` + `f89439b`, served) | **67 / 70** | **73** (`T=8`, `tp2_bw_mem/04b`) / **73-78** (13-26K Pi) | - | - |

On two Macs, verify grows by only `0.18 ms` per 1K tokens of context at `T=8` (`0.23 ms/K` at `T=16`). In the historical Window 27 C1 sweep (`e558d90`), code decode held `104.6 tok/s` at 1K and `87.3` at 90K; prose went from `36.7` to `29.8 tok/s`; thinking went from `77.1` at 8K to `68.5` at 64K.

### 5.3 Memory comparison (96K context)

| Configuration (96K context, binary GiB) | m6 (tested on 32 GB) | m6b (tested on 24 GB) |
| --- | --- | --- |
| 1x M6 Forge C1 hybrid (`v8_dec8ts_c1`, 27 Nov) | `4.2-4.5 GiB` `phys_footprint` + `10.17 GiB` target chunks + `~1.0 GiB` drafter (`~15-17 GiB` active) | idle |
| 2x M6 Forge C1 TP2 (`anemll/anemll-forge-qwen3.8-27B-TP2-C1`, `r20c` + `f89439b`, post-32K `f886673`) | worker `3.09 GiB` `phys_footprint` + `3.36 GiB` ANE wired + `6.12 GiB` hot `mmap` (`12.59 GiB`); + `v8_server.py` `2.66-3.25 GiB` = **`15.3-15.9 GiB`** (`~14.1 GiB` w/o unused Python ANE `--draft`) | worker `2.88 GiB` `phys_footprint` + `3.73 GiB` ANE wired + `6.49 GiB` hot `mmap` = **`13.12 GiB`** (`~8.6 GiB` free on 24 GiB) |
| *Historical pre-C1 (`sa`, 64K swap comparison)* | *1x `sa`: forge 7.9 GB, ANE 15 GB, swap 5.05 GB -> TP2 W10: swap 2.08 GB* | *worker 1.86 GB* |

See section 4.7 for the complete per-component breakdown and the `24 GB + 24 GB` memory-budget estimate.

### 5.4 Live Pi coding-agent sessions

The same voxel pagoda prompt was run across three builds on 26-28 Nov (outputs are sampled, so per-turn speed varies with acceptance; cycle time does not). Both 28 Nov sessions ran on the served `00:35` build (`r20c` + `f89439b` balanced `8,704 / 8,704` drafter).

| Session (PST) | Build | Requests, context | Prefill, session | Decode, session | Thinking | File write turn | Cycle at 13-26K |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 26 Nov 18:28 *(historical)* | `TP2_VERIFY` + 1x prefill, `all3` drafter | 14, 7.3K-31.4K | 98 tok/s | 38.7 tok/s | ~28.6 tok/s | 48.0 tok/s | 102-120 ms |
| 27 Nov 00:51 *(historical)* | `TP2_ONLY` (`e558d90`), C1 + Job B | 4, 5.9K-29.0K | 1,004 tok/s | 47.8 tok/s | ~35.3 tok/s | 59.9 tok/s | 85-91 ms |
| **28 Nov 04:42 (served)** | **`TP2_ONLY` (`r20c` + `f89439b`, 8704/8704)** | 9, 7.3K-26.3K | 538 tok/s | **53.2 tok/s** | **~40.4 tok/s** | **69.8 tok/s** | **73-78 ms** |

- **Tetris task:** file-write turns ran at `70.8 tok/s` on 27 Nov 01:00 and **`86.0 tok/s`** on 28 Nov 04:33 (`69.1 tok/s` session decode, cold 6K prompt `1,064 tok/s`). Cycle fell from `82-87` to `69-74 ms`, and draft fell from `11.4-11.8` to **`7.9 ms`**.
- **The 1.4K pagoda prompt** prefilled at `332 tok/s` on the one-Mac path and `930-936 tok/s` on both `TP2_ONLY` builds.
- **Decode is `93-99%` of busy time** in every session, so agent responsiveness tracks decode speed.
- Two non-server overheads appeared across sessions: pasting full files as chat text before tool writes (`84-179 s`/session) and short feeds under 64 tokens paying a fixed `155-230 ms`.
- Per-session logs: `25nov/two_mac/review_tp2/{pi_session_1828,pi_sessions_0051,pi_session_0433,pi_session_0442}/`.

## 6. Promoted platform finding: the ~1.7x idle Thunderbolt socket slowdown

Our single most distinctive system finding was discovered in Window 1 (`25 Nov 21:19`) and isolated in controlled A/B tests on `m6b` (`anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/review_tp2/DIAGNOSIS.md`).

**Observation:** whenever the compute process itself held an open TCP connection over the Thunderbolt interface (**even completely idle, transferring zero bytes**), its ANE FFN calls slowed by **~1.7x** (`570-628 us` -> `1,000-1,062 us` per layer) and its GPU mixer slowed by **~20%** (`443-642 us` -> `529-729 us`). Heavy Thunderbolt traffic from *another* process (up to `4.7 GB/s`) or an idle localhost socket inside the compute process caused **no** slowdown.

| A/B Condition on `m6b` (Rank 1 ANE FFN `5K ch`, `T=8`, median/layer) | ANE Call (us) | Relative to Solo | Source (`DIAGNOSIS.md`) |
| --- | ---: | ---: | --- |
| Standalone ANE calls (nothing else) | 457-464 | - | `ab_m6b/` |
| Standalone ANE + RDMA device open, MRs registered, UC QP in INIT | 429-457 | - | `ab_m6b/` |
| Live loop solo (no peer; 23 us busy-wait exchange) | 566-632 | 1.00x | `solo_m6b/`, `data_m6b/` |
| Solo + heavy Thunderbolt TCP in *another* process (`4.7 GB/s`) | 573-653 | ~1.02x | `traffic_m6b/` |
| Solo + idle TCP connection on `localhost`, held in-process | 570-628 | 1.00x | `idle_socket/` |
| **Solo + idle TCP connection to `m6` over Thunderbolt, held in-process** | **1,000-1,062** | **~1.70x** | `idle_socket/` |
| Live two-Mac (RDMA or TCP, in-process, even with busy-wait / QoS / spin) | 951-1,194 | ~1.70x | `window2-6/`, `nocompute_peer/` |
| **Live two-Mac after moving socket & RDMA into `tp2_rdma_helper`** | **549-628** | **1.00x (recovered)** | `HANDOFF.md` (26 Nov 01:31) |

- **Workaround:** isolate all Thunderbolt sockets and RDMA queue pairs inside a dedicated helper process (`tp2_rdma_helper`) communicating with `tp2_worker` solely via POSIX shared-memory sequence counters.
- **Root cause:** unknown; RDMA objects, network traffic, data values, QoS, and spin loops were all ruled out. One unverified hypothesis noted in `DIAGNOSIS.md` is an interaction with the side-loaded TB4 RDMA kexts.

## 7. Optimization timeline, key findings, and drafter placement study

Between 25 Nov 19:46 and 28 Nov 00:35 the two-node build went from slower than one Mac to `2.00-2.28x` cold prefill and `1.69-2.21x` token-weighted decode (`1.96x` per-task geomean at 96K). Each step moved the bottleneck to another unit; from window 12 on, the stage profiler (`TP2_PROFILE`) named it.

### 7.1 Timeline

| When (PST) | Build or window | Change | Measured effect |
| --- | --- | --- | --- |
| 25 Nov 19:46 | `eefaa91` | 4-layer real-weight prototype | Parity cos `1.000000` |
| 25 Nov 21:19 | `a2b24a5`, window 1 *(historical `sa`)* | First live RDMA run | Projected 64L verify `0.91-1.06x` of one Mac (`~660 us` extra/layer) |
| 25 Nov 22:10 to 26 Nov 01:31 | `DIAGNOSIS.md`, then helper | Network moved out of compute process (`tp2_rdma_helper` + POSIX shm) | ANE calls restored to `549-628 us`; `80 KiB/dir` exchanges `19-23 us`; projected `1.42-1.55x` |
| 26 Nov 03:27 | window 7 *(historical `sa`)* | Live 64-layer verify | `77.1 / 80.8 / 87.5 / 91.8 ms` at 8K / 32K / 64K / 96K (`1.40-1.53x` vs 1x) |
| 26 Nov 04:28 | window 8 *(historical `sa`)* | `TP2_VERIFY` with single-node prefill | Against dual replica: greedy 2K `+30%`, 32K `+32%`, long-agent `+32%` |
| 26 Nov 05:03 | `4d90740` | GPU weights memory-mapped; short feeds on TP2 | `3.5 GiB` less anonymous memory per worker |
| 26 Nov 06:39 | `ac183d5`, window 10 *(historical `sa`)* | `TP2_ONLY`: prefill on both Macs, `T=64` lockstep | 32K (`32,275` tok) prefill `409 tok/s`; 64K verify `86.9 ms` (was `142.9`) |
| 26 Nov 07:39 | `6b98709`, window 11 *(historical `sa`)* | 2-stream `T=128` pipeline, C fast-dispatch, RDMA top-K | `550 tok/s` |
| 26 Nov 08:08 | `4301983`, window 12 *(historical `sa`)* | 4-stream `T=256`, stage profiler | `551 tok/s`; profile: GPU `100%` busy, ANE `42%` |
| 26 Nov 08:45 | `79678d3`, window 13 *(historical `sa`)* | Whole FFN on ANE at `T=128` | **`445 tok/s`, regression:** ANE `381-400 ms` per 256 tokens |
| 26 Nov 09:56 | `c4511de`, window 14 *(historical `sa`)* | 8-slot lock-free ANE ring, 4 interleaved `T=64` streams, native P x V | `735 tok/s` |
| 26 Nov 12:39 to 13:54 | windows 15-19 *(historical `sa`)* | `WL3A8` ANE FFN, 2-block `Ffn2`, FP8 P x V, `PF768` | `826` to `865 tok/s` (raw logs) |
| 26 Nov 13:31 | window 17 *(historical `sa`)* | `T=16` verify on every cycle | Verify `95.5 ms` vs `78-82` at `T=8`: rejected in favour of dynamic `T=8/T=16` |
| 26 Nov 14:18 to 14:54 | windows 20-22 *(historical `sa`)* | `PF1024` / `PF2048`: 256- and 512-tok GPU tiles, `Ffn4` / `Ffn8_1io` ANE calls, FP8 x FP8 P x V | `999` to `1,056 tok/s` |
| 26 Nov 15:32 | window 23 *(historical `sa`)* | `PF4096`, token-ID embedding gather (no `330 MB` TCP/32K), zero-copy taps, dynamic `T=8/T=16` | **`1,112 tok/s`** (`32,275` tok), peak `1,208` on a 4K block |
| 26 Nov 16:07 to 16:36 | windows 24-26b (`e558d90`, *historical `sa`*) | 2x ANE split draft head, hidden CB encoding, fused `T=8/T=16` kernels | 2K code `100.8 tok/s` (cycle `78 ms`: draft `9.8`, verify `68.4`); 32K code `90.6` |
| 27 Nov 00:30 | window 27 (*Forge C1*, `e558d90`) | **Forge C1** weights + Job B drafter | 32K prefill `1,102 tok/s`; 2K code `99.9`, 32K code `92.5 tok/s`; served from 00:48 |
| 27 Nov 14:31 | `4dafac8` (**`r20c`**, Forge C1) | Metal 4 queue + static residency, GPU drafter split (`8192/9216`), `TP2_PRE_KV=1` overlap behind target 2x ANE head, R20c high-occupancy kernels, `pure_gpu_ffn=1` decode FFN on GPU, `TP2_KA=1` keepalive | Matched 2K-64K weighted decode `76.8-81.9 tok/s` (`1.81-2.21x` vs 1x C1; `1.69x` weighted / `1.96x` geomean at 96K); draft `8.2 ms` (was `11.5`) |
| 28 Nov 00:35 | `f89439b` (**`r20c` + drafter opts**, served Forge C1) | 2x ANE/4-Engine drafter study (`results/28nov/tp2_drafter/`); deployed `draft_i8_vec16_2r` (`akp/mkp` `0.853-0.868 -> 0.598 ms`) + balanced `8,704 / 8,704` drafter FFN (`drafter_tp2_bal`) | 2K A/B draft `8.2 -> 7.8 ms` (`-0.4 ms`), 2K 3-task `90.66 -> 91.58 tok/s` (byte-identical `sha 825f064856827aba`); 6K-26K Pi draft `7.9-8.5 ms`, cycle `69-78 ms`, Tetris file write `86.0 tok/s`, Pagoda `53.2 tok/s` |

Prefill numbers in windows 10-26b are server end-to-end rates on the historical `32,275`-token cold `sa` prompt. For windows 19 and 20 the raw logs give `865` and `999 tok/s`, below `946` and `1,021` in the 26 Nov 16:40 summary table; this paper uses the raw logs.

### 7.2 Key findings

1. **Keep the network out of the compute process** (section 6): isolating Thunderbolt sockets in `tp2_rdma_helper` eliminated the `~1.7x` ANE slowdown.
2. **Synchronisation is cheap once off the critical path:** 128 exchanges of `80 KiB/dir` per `T=8` verify cost only `3.05-5.95 ms` of RDMA wait per rank in a `55.8-61.9 ms` 64-layer body (`67-78 ms` full cycle).
3. **Prefill is a balance of GPU, ANE, and link:** giving the ANE the whole rank FFN half in zero-copy 512-token calls (`Ffn8_1io`) across 4 pipeline stages keeps GPU and ANE `75-99%` busy, crossing from ANE-limited (`0-8K`) to GPU-attention-limited (`>12K`).
4. **Bigger is not automatically better on the ANE:** a 2-block `T=128` FFN cost `47.6 ms` per 1K rows against `41.1` for `T=64`. Gains came from fusing the FFN into one zero-copy 512-token program.
5. **Moving bytes off the link matters at prefill:** sending token IDs instead of embeddings removed `330 MB` of TCP per 32K prompt.
6. **Decode gains came from fixed costs, occupancy, and split drafting:** trimming the cycle from `78-93 ms` to `67-78 ms` came from the 2x ANE split draft head (`-1.7 ms`), Metal 4 static residency + hidden CB encoding (`-1.1` to `-2.0 ms`), R20c high-occupancy constant-LUT kernels (`lut4` `-17.5%`, `vq2x16` `-7.1%`, `vq2x64_sg1_tl1`, `i8_mmT_lr_fr`), and the 2x GPU drafter + `TP2_PRE_KV=1` + `draft_i8_vec16_2r` + `8,704 / 8,704` balance (draft `11.5 -> 7.8 ms`).
7. **Verified parity and reproducibility bounds (not bit-exact across 1x vs 2x):**
   - *Within TP2 across optimization windows:* the historical 32K `sa` reply was byte-identical (`sha 1681b92d273f64ad`) across the 15 windows from W11 to W26b that returned a reply (W13 was prefill-only; W18 and W26 returned empty replies, and W26 was rerun as W26b). The 28 Nov Forge C1 drafter optimization A/B (`r20c` vs `r20c + f89439b`, `n=3` temperature-0 tasks: `humaneval-t0:0`, `gsm8k-t0:0`, `mt-bench-t0:0`) produced byte-identical replies (`sha 825f064856827aba`).
   - *Two-Mac TP2 vs single-Mac reference (`sa` parity suite, `n=253` token positions):* 64-layer TP2 matched the live single-node server's top-1 tokens on **`248 / 253` (`98.02%`)**, median KL `0.00003`, against `247 / 253` (`97.63%`) for the served single-node `sa` build itself on the same check. On greedy 2K smoke prompts, 1x vs 2x can diverge at floating-point near-ties, whereas prefill-heavy 32K and 64K replies were identical.
8. **Dead ends, all measured:**
   - full-ANE `T=128` FFN (`-19%`);
   - on-chip `Vt` dequant in P x V (`+110 ms` at 28K);
   - a `3K + 6K` rank 1 split (changed token 0);
   - always-`T=16` verify (`+13-17 ms` per verify);
   - pure 2x ANE TP2 drafter (`~7.38 ms` vs `7.477 ms` 1x ANE due to 10x ANE launch floor) and 4-engine concurrent `ANE || GPU` drafter FFN (bounded by M6's shared 170 GB/s rated DRAM bus).

### 7.3 Drafter placement study: 2x ANE vs 2x GPU vs Hybrid vs 4-Engine vs DP2 (28 Nov, `f89439b`)

Because the 5-layer DFlash2 drafter accounts for `~11-12%` of every decode cycle, we exported real-weight 5-layer TP2 Rank-1 (bottleneck `9,216` ch) and balanced (`8,704` ch) Core AI `.aimodel` bundles (`tp1_5l_ffn`, `tp1_5l_attn`, `ffn_core_5l_F3072/4096/4608`, `head_T8_52k/62k`) and benchmarked all five architectures directly on Apple M6 (5 distinct layers to prevent SLC caching illusions; raw logs and scripts archived in `anemll-forge-tp2/research/v8_prefill/results/28nov/tp2_drafter/`):

| Drafter Body Architecture (5L, `T=8`) | 5L Attn (`136 MB`/Mac) | 5L FFN (`334-387 MB`/Mac) | `fc + ctx_kv` | RDMA | Total 5L Body | Effective BW (`bytes / ms`) | Takeaway |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1x ANE full 5L (`935 MB`, 1 fused call) | (fused) | (fused) | (fused) | 0.00 ms | **7.477 ms** | 125.1 GB/s (1-Mac) | Strong single-call baseline (`raw_logs/01`) |
| 2x ANE pure TP2 (`10x CAI.run`) | 2.451 ms (1.779 no-ring) | 3.930 ms (3.418 core) | ~0.65 ms | ~0.35 ms | **~7.38 ms** | 98.2 GB/s FFN / 55.5 GB/s Attn per Mac | **1.01x vs 1x ANE**: 10x launch floor (`~2.0-2.5 ms`) erases 2x weight split (`raw_logs/01`) |
| 2x Hybrid (GPU Attn + ANE FFN) | 1.794 ms | 3.930 ms (3.418 core) | 0.00 ms* | ~0.35 ms | **~6.07 ms** | 98.2 GB/s FFN per Mac | Loses to 2x GPU due to 5x ANE launch floor (`raw_logs/01`, `08`) |
| 4-Engine (`2x ANE(4096) \|\| 2x GPU(4608)`) | 1.794 ms (GPU) | **2.670 ms** core | 0.00 ms* | ~0.35 ms | **~5.1-5.3 ms** | 250.3 GB/s combined FFN core | Shares M6's 170 GB/s rated DRAM bus; ANE launch floor offsets concurrency (`raw_logs/03`) |
| **2x ANE `DP2` (zero-sync parallel branches)** | (fused) | (fused) | (fused) | 0.00 ms | **7.477 ms for 2 blocks** (`3.74 ms/blk`) | **250.1 GB/s** combined | **Best pure-ANE scaling** for 2-branch `T=16` tree drafting or batch=2 (`raw_logs/01`) |
| **2x GPU optimized (deployed live, `f89439b`)** (`8704/8704` + `draft_i8_vec16_2r`) | (live) | (live) | 0.00 ms* | ~0.35 ms | **4.72-4.95 ms** body (**7.8 ms** total @ 2K, **7.9-8.5 ms** @ 6K-26K Pi incl. `2x ANE head_T8`) | **197.7 GB/s** body / **201.7 GB/s** total (2x combined) | **Fastest single-block drafter** (`tp2_drafter/05,07,08`, `tp2_bw_mem/04b`) |

*\*`TP2_PRE_KV=1` overlaps `fc + 5L ctx_kv` behind target `2x ANE head_T8/T16`.*

Three hardware findings came out of this study:
1. **ANE per-call launch floor on M6:** fitting `F=3072` (`1.617 ms`), `4096` (`1.841 ms`), `4608` (`2.335 ms`), and `9216` (`3.418 ms`) across 5 distinct layers yields a `~0.20-0.27 ms/call` fixed floor plus `~170 GB/s` marginal streaming (matching M6 rated DRAM). Fine-grained TP2 (10 calls) pays `~2.0-2.5 ms` in launch/drain floor, explaining why 2x ANE TP2 (`~7.38 ms`) cannot beat 1x ANE (`7.477 ms`).
2. **4-Engine `ANE || GPU` on the 248K LM head approaches M6's shared DRAM ceiling:** on 124,160 vocab rows/Mac (`317.85 MB`/Mac, `raw_logs/03`), isolated `2x ANE` takes `2.269 ms` (`140.1 GB/s`/Mac = `280.2 GB/s` combined), isolated `2x GPU` takes `2.148 ms` (`148.0 GB/s`/Mac = `295.9 GB/s` combined), and concurrent `ANE(62K) || GPU(62K)` takes `2.099 ms` (**`151.4 GB/s`/Mac = `302.9 GB/s` combined, `89.1%` of `340 GB/s` aggregate rated DRAM**). Inside-loop overlap (`raw_logs/04`: `head124K ANE || h62K GPU` = `476.7 MB / 3.175 ms = 150.1 GB/s`/Mac, `88%` of `170 GB/s`) confirms both engines share one DRAM controller. Keeping `head_T8` on `2x ANE` wins end-to-end because it frees the GPU to overlap `TP2_PRE_KV=1` and `commitRank64 + draft_sel_hp` rather than saving only `0.17 ms` on the head.
3. **GPU drafter kernel and balance fixes delivered the live win (`f89439b`):** replacing the 40-TG `i8_mmT_lr` (`0.853-0.868 ms`, `75-77 GB/s`) on `akp/mkp` with a 160-TG `uint4`-coalesced 2-row/SG FP32 kernel `draft_i8_vec16_2r` (`0.598 ms`, `110 GB/s`, `max_diff = 5.72e-6`, `raw_logs/08`) and rebalancing drafter FFN from `8192/9216` to `8704/8704` cut live 2K draft latency from `8.2 ms` to **`7.8 ms`** (live 2K 3-task weighted decode `90.66 -> 91.58 tok/s`, byte-identical `sha 825f064856827aba`, `raw_logs/05-07`; at 6K-26K in live Pi sessions with full `W=2048` ring, draft is `7.9-8.5 ms`).

## 8. Operational findings

Most lost time on the two-node system came from the platform around the model, not the kernels. Every item below cost at least one test window or a served outage.

| Finding | What happened | Rule adopted |
| --- | --- | --- |
| aned evicts served ANE programs under disk pressure | 23 Nov (low disk) and 26 Nov 12:37:27 (about 28 GiB free, during a cold compile of 8 new packages): aned deleted the served `chunk_L32-39` `model.hwx` while its Core AI entry stayed. Every load then failed with `BridgeError: nilError`. | Check internal free space before any cold compile; stop below about 50 GiB. Repair = delete the stale entry with `AIModelCache.deleteEntries`, then recompile that one package (about 2 min 17 s). |
| The Core AI cache is split per executable name | `tp2_worker` and the Python server each own a separate cache client (`tp2-worker`, `python`). A delete only reaches the calling executable's own entries. | Delete through the executable that compiled (`coreai_cache_delete.py` for Python, `tp2_worker --delete-cache <del_dylib> <pkg>` for the worker). Journal every load so cleanup has a baseline. |
| Caches fill the internal disk | Experimental TP2 package sets and superseded single-node builds grew to tens of GB. 26 Nov cleanups: 91 dangling entries (38.4 GB) removed by Neon; 21.4 GB of superseded `v8_dec8ts` / `v8_dec8tx` entries removed by Claude (internal free 37 to 68 GiB). | Clean up test models after each test; never clear a cache client that is not ours (about 29 GB from another project left in place). |
| Signature name matters | Linking `tp2_worker` under a temporary name (`tp2_worker.new`) and renaming it made Core AI fail with `nilError`. | Link binaries straight to their final names. |
| Side-loaded RDMA kexts can hang the ANE | On macOS 27.2.1 (m6b), Core AI ANE programs hung for 100 s ("Request cancelled") with the RDMA kexts loaded. On 27.3 (`26C5047e`, both Macs) the same kexts are stable. | Probe the ANE after every reboot or OS change before serving. |
| exFAT SSD and mmap | Mapping weights from the exFAT SSD risks SIGBUS. | Rank 0's model and the embedding live on m6's internal APFS disk. |
| Test harness kills child processes | A forge started from a test script died when the script's process group was cleaned up. | Start forge in its own session and check it still listens 30 s later. |
| Live agent traffic | A window killed an active Pi request on 25 Nov. | Window scripts gate on 0 established connections to 8765 and idle check, take both locks (`8765`, `m6b-ane`), restore the served build, and smoke it. |

## 9. Limitations and open problems

The served two-node build is faster on every measured axis (except historical 2K prefill vs PP2), but it is less robust than one Mac and some of its costs remain open.

**Robustness.**
- **No automatic fallback in `TP2_ONLY`.** If a worker dies, requests fail until a manual rollback, and the stream does not end with an error. The earlier `TP2_VERIFY` mode fell back to one Mac within a cycle.
- **One failure domain.** Both Macs, the cable and two OS installs fail together. An intermittent slow ANE state (`1,030-1,090 us` per layer) is caught only by a guard.
- **Cold compiles on every package change.** Each Mac needs one (`135 s` for the C1 set). m6b cannot compile for m6, and `aned` can evict served programs when disk runs low.

**Performance gaps.**
- **Short feeds.** A tool result under 64 tokens costs a fixed `155-230 ms`, about `100-150 tok/s`. The first feed after 1.5-2 minutes idle took about twice as long; the cause was not measured.
- **Long-context prefill.** The rate falls from `1,162 tok/s` at 16K to `807-866` at 96K as GPU attention grows.
- **Target FFN rank imbalance.** While the DFlash2 drafter is now balanced at `8,704 / 8,704`, the target model's rank 1 still holds `9,216` FFN columns against rank 0's `8,192` (due to 1,024-wide Hadamard blocks), so rank 0 waits on every target exchange 2 (`36-51 us` per layer in the 26-27 Nov profiles; in the `f886673` profile rank 1's FFN takes `31.10 ms` against `29.70 ms` per `T=8` verify, `+1.40 ms`).
- **Sampled reasoning.** Thinking in Pi accepts about `3` tokens per verify, so it decodes at about `40 tok/s` even on `r20c`, against `70-86 tok/s` for file writes.
- **Shared DRAM ceiling on M6.** Because ANE and GPU share a single `170 GB/s` rated DRAM bus per Mac (single-Mac measured concurrent ceiling `164 GB/s`), concurrent `ANE || GPU` execution reaches `~151-164 GB/s` per node (`302.9 GB/s` combined on 248K `head_T8`, `89.1%` of `340 GB/s` aggregate rated DRAM), bounding heterogeneous intra-layer speedup.

**Understanding & transport.**
- The root cause of the idle Thunderbolt-socket slowdown (section 6) is unknown; `tp2_rdma_helper` works around it.
- The TB4 RDMA path depends on side-loaded kexts (Apple TN3205 documents RDMA on TB5), which hung the ANE on macOS 27.2.1.

**Measurement.**
- Most comparisons are single runs. Desktop activity on m6 moves results by about `5%`.
- At 96K standard decode, a 30-token early stop on `mt-bench-t0:2` on 1x skews the token-weighted ratio (`1.69x` weighted vs `1.96x` per-task geomean); a controlled-length repeat is needed to isolate that effect.
- Two Neon summary rows (windows 19 and 20) disagree with their raw logs; this paper uses the raw logs.
- Two Macs do not reproduce one Mac bit-for-bit across all prompts (`248/253` [`98.02%`] top-1 agreement on the `sa` parity check; 2K smoke differs at near-ties while 32K and 64K prefill-heavy replies matched).
- Energy per token across both Macs was not measured.

## 10. New approaches for the two-node hybrid

The next gains are in what the agent does most: sampled thinking, short tool-result feeds, and staying up. The list is ranked by expected effect on a Pi session per unit of work. Each item names the measurement it rests on; projections are arithmetic unless noted as measured.

1. **A drafter for sampled reasoning on C1.**
   - Thinking accepts about `3.0` tokens per verify at a `74 ms` cycle, about `40 tok/s`.
   - The same cycle at `4.5` tokens per verify would give about `60 tok/s`.
   - Job B was distilled on super-adapter features. A pass on C1 thinking traces (SWE-smith sourced, per the training-data rule) targets exactly this gap.
2. **Fold short feeds into the next verify.**
   - A 16-64-token tool result costs `155-230 ms` as its own prefill call.
   - Appending it as committed rows of the next `T=16` verify, or adding a `T=32` entry, would remove most of that fixed cost on every agent turn.
   - Also measure and fix the 2x first-feed-after-idle cost (clock or ANE wake).
3. **Exploit 2x ANE `DP2` for parallel two-branch tree drafting (respecting M6's 170 GB/s rated DRAM bus).**
   - Our 28 Nov measurements (`anemll-forge-tp2/research/v8_prefill/results/28nov/tp2_drafter/`) show that running ANE concurrently with a bandwidth-saturated GPU verify shares the `170 GB/s` DRAM bus (measured concurrent ceiling `150-164 GB/s` per Mac), so background ANE work during a saturated GPU verify trades off against GPU bandwidth on base M6.
   - However, during the **draft phase** (when target verify is not running), **2x ANE `DP2`** runs two full `935 MB` drafters simultaneously in **`7.477 ms` (`3.74 ms/block`, `250.1 GB/s` combined, zero per-layer RDMA)**.
   - On low-confidence reasoning turns (`tok/verify ~3.0`), using `2x ANE DP2` to draft two diverging 7-token branches in parallel into one `T=16` verify pass (without doubling draft latency) directly attacks the thinking-mode bottleneck.
4. **Balance the target FFN ranks.**
   - The drafter FFN is now balanced (`8,704 / 8,704`), leaving only the target FFN (`8,192 / 9,216`), where rank 1 takes `+1.40 ms` longer per `T=8` verify (`31.10` vs `29.70 ms` in `f886673`).
   - An `8,704 / 8,704` target split needs a rank-specific Hadamard block layout (e.g., 512-wide blocks or an asymmetric block on one rank).
5. **Long-context prefill.** Prefill loses `~25%` between 16K and 96K. Options:
   - split long prompts by sequence for the attention layers only (context parallel);
   - larger key tiles;
   - FP8 Q x K at prefill.
6. **Scale out, carefully.**
   - A `T=8` verify spends `3.05-5.95 ms` per rank waiting on 128 exchanges of `80 KiB/dir` (64-layer body `55.8-61.9 ms`).
   - Four nodes would halve compute per node again, but each all-reduce would span three peers.
   - The measured `19-23 us` per `80 KiB/dir` exchange suggests TP4 stays compute/bandwidth-bound on 4x M6. Test that on one 8-layer chunk first.
7. **Explain the socket effect.** Root-causing why a Thunderbolt socket slows ANE calls in the same process would remove the helper hop and may expose a scheduler or QoS interaction affecting one Mac too.
8. **Measure energy.** Report joules per token across both Macs against one Mac, at equal prompts, so the speedup can be weighed against the second machine's power.
9. **Trim memory.**
   - Stop loading the one-Mac drafter and head in forge when the GPU drafter is active (`0.90-1.49 GiB` of wired ANE memory on m6, section 4.7).
   - Test whether one FFN copy per Mac can serve both prefill and decode (the `WL3A8` and `VQ2x64` halves are `2.90-3.33 GiB` each per Mac).
10. **Automatic failover for `TP2_ONLY`.**
    - Keep a one-Mac verifier warm (or reload on demand), and end a stream with an error when a worker dies.
    - `TP2_VERIFY` already fell back within one cycle, so the mechanism exists. It adds reliability but no speed, so it is ranked last here.

## 11. References

**Project repository and benchmark records** *(note: public [Anemll/anemll-forge](https://github.com/Anemll/anemll-forge) hosts the core project; the TP2 implementation branch `RDMA-tp2` [`f89439b`, `f886673`], `TP2_BENCHMARK_PLAYBOOK.md` [`f4c1462`], and `anemll/anemll-forge-qwen3.8-27B-TP2-C1` are currently private/unpushed and should be published as a tagged benchmark bundle containing launch commands, per-task CSVs, chart scripts, and target/drafter hashes before public release)*:
- **ANEMLL Forge repository:** [https://github.com/Anemll/anemll-forge](https://github.com/Anemll/anemll-forge)
- **Two-Mac TP2 model package (private preview):** `anemll/anemll-forge-qwen3.8-27B-TP2-C1` ([https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-TP2-C1](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-TP2-C1)); shared tokenizer/embedding in `anemll/anemll-forge-qwen3.8-27B-192K`.

**Hardware, transport, model, and prior art:**
- **Apple Mac mini specifications** (Apple M6: 12-core GPU, Dual 16-core Neural Engine, 170 GB/s memory bandwidth with 24 GB or 32 GB; 153 GB/s with 16 GB): [https://www.apple.com/mac-mini/specs/](https://www.apple.com/mac-mini/specs/)
- **Apple Technical Note TN3205** (*Low-latency communication with RDMA over Thunderbolt*: available from macOS 26.2 on Apple silicon Macs with Thunderbolt 5): [https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt)
- **Qwen3.8-27B** (64-layer hybrid architecture: 48 Gated DeltaNet + 16 full-attention layers): [https://huggingface.co/Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)
- **Megatron-LM** (Shoeybi et al., 2019: within-layer column/row tensor parallelism): [https://arxiv.org/abs/1909.08053](https://arxiv.org/abs/1909.08053)
- **DFlash 2** (Inco AI, Aug 2026: parallel block drafting, *DFlash 2: Keep drafting parallel*): [https://inco.ai/blog/dflash2/](https://inco.ai/blog/dflash2/)
- **SpecInfer** (Miao et al., 2023: tree-based speculative verification): [https://arxiv.org/abs/2305.09781](https://arxiv.org/abs/2305.09781)

## Appendix: local sources and reproducibility

All numbers come from logs, code and benchmarks on the two Macs; none are estimated unless the text says so. Paths are relative to the `ML_playground` folder.

**Model packages.**
- **TP2 model (new Forge C1):** `anemll/anemll-forge-qwen3.8-27B-TP2-C1` (`https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-TP2-C1`; staged model card and deployment manifest in `anemll-forge-v8/research/v8_prefill/results/28nov/hf_tp2_c1/{model_card_README.md,tp2.yaml}`): `rank0/`, `rank1/`, balanced `drafter_tp2/{rank0,rank1}` (`8,704 / 8,704`), and `host/`.
- **Shared checkpoint (tokenizer, config, `embed_tokens_fp16.npy`):** `anemll/anemll-forge-qwen3.8-27B-192K` (`model/`).
- **Single-node baseline:** Forge C1 hybrid (`v8_dec8ts_c1`) + Job B LUT4 GPTQ drafter (`c1_jobB_gptq`).

**Primary records.**
- `anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/HANDOFF.md`: every Neon post and Claude review, 25-28 Nov.
- `.../two_mac/README.md` and `PROPOSAL.md`: PP2 and dual-replica results, link measurements.
- `.../two_mac/review_tp2/`:
  - `DIAGNOSIS.md` (socket effect);
  - `run_window{1..27}.out` and `window*/` (raw server and profiler logs);
  - `pi_session*` (live Pi session analyses, incl. `pi_session_0433` and `pi_session_0442`).
- `anemll-forge-tp2/research/v8_prefill/results/25nov/tp2/`, `.../26nov/tp2/`, `.../28nov/tp2_drafter/` (`f89439b`), and `.../28nov/tp2_bw_mem/` (`f886673`): Neon's prototype, RDMA/shared-memory, 64-layer gate, tuning results, 28 Nov drafter ANE/GPU study, and 28 Nov per-stage memory bandwidth (GB/s) + per-box RAM footprint study.
- `anemll-forge/docs/TP2_BENCHMARK_PLAYBOOK.md` (commit `f4c1462`): the matched 1x Forge C1 hybrid vs 2x `r20c` reference tables used in section 5. The older `sa` / `r18` tables are in commit `09c0f84`.

**Code.** Branch `RDMA-tp2` in `anemll-forge-tp2`, sources in `research/v8_prefill/pipe/tp2/`: `tp2_worker.m`, `tp2_rdma_helper.c`, `tp2_mix_v2.metal`, `tp2_bridge.py`, `tp2_verify.py`, `tp2_fast_dispatch.c`, `export_tp2_64l.py`, `CONVERT_C1_TP2.md`.

| Commit | Date (PST) | Content |
| --- | --- | --- |
| `f886673` | 28 Nov 06:01 | Archived 28 Nov `TP2_PROFILE=2` + `TP2_DRAFT_PROF=1` memory bandwidth (GB/s) and post-32K per-box RAM footprint study (`results/28nov/tp2_bw_mem/`) |
| `f89439b` | 28 Nov 05:45 (deployed 00:35) | `draft_i8_vec16_2r` (`akp/mkp` -0.27 ms) + balanced `8704/8704` drafter FFN (`F_mlp` auto-detect) + logged 28 Nov ANE/GPU drafter study (`results/28nov/tp2_drafter/`); live 2K draft 8.2 -> 7.8 ms |
| `4dafac8` | 27 Nov 14:31 | `r20c`: Metal 4 decode and drafter pipeline, `TP2_PRE_KV=1` KV prep overlap behind 2x ANE head, R20c high-occupancy kernels, `pure_gpu_ffn=1` |
| `0dcae93` | 27 Nov 02:16 | `start_tp2_c1.sh` launcher for Forge C1 + Job B / D drafters |
| `e558d90` | 26 Nov 16:38 | `TP2_ONLY` 64L: 1,112 tok/s cold 32K, 100.8 tok/s 2K decode, dynamic T=8/16, 2-ANE draft head |
| `d82dee0` | 26 Nov 10:10 | V8 `Ffn2` 2-block ANE, `WL3A8` exporter, 48-threadgroup FP8 P x V |
| `876aa9e` | 26 Nov 09:23 | TK=2048 softmax, per-layer GDN / attention FFN split |
| `c4511de` | 26 Nov 08:59 | 4-stream T=64 ring, native P x V, flexible ANE+GPU split, `--layers N`, per-rank export |
| `79678d3` | 26 Nov 08:17 | Full-ANE T=128 prefill FFN (reverted in effect) |
| `4301983` | 26 Nov 08:05 | 4-stream `OP_PREFILL256`, stage profiler |
| `6b98709` | 26 Nov 07:15 | 2-stream `OP_PREFILL128`, RDMA top-K sampled verify, async commit |
| `3bef797` | 26 Nov 06:56 | C/NEON fast-dispatch library |
| `ac183d5` | 26 Nov 05:52 | Option B: TP2 prefill (T=64) + TP2 decode |
| `4d90740` | 26 Nov 05:03 | mmap GPU weights, short TP2 feed, drop fix |

**Reproducing a comparison.**
- **Launch and bench:** the playbook gives the exact launch (`r20c` workers with `model64_c1_gpu8k` and `drafter_tp2_bal`, `start_tp2_c1.sh`) and the bench commands (`tree_bench.py` on `realistic_v1.json` at 2K-96K, thinking off and on, with cold-prefill rates read from `v8_server.log`).
- **Live windows:** every live window is gated on an idle 8765, takes both locks (`8765`, `m6b-ane`), restores the served build and checks the smoke checksum.
- **Pi sessions:** numbers are parsed from `v8_server.log` with `review_tp2/pi_sessions_0051/parse.py`.

**Glossary.**
- **ANE:** Apple Neural Engine.
- **DP2:** data parallelism across two nodes (2 full independent replicas, zero per-layer sync).
- **GDN:** Gated DeltaNet, a linear-attention layer with a recurrent state.
- **TP2 / PP2:** tensor / pipeline parallelism over two nodes.
- **T=8 / T=16:** rows per verify call.
- **tok/verify:** tokens accepted per verify.
- **WL3A8:** 3-bit weights expanded to INT8, with INT8 activations.
- **r18 / r20c:** Neon's optimisation rounds.
