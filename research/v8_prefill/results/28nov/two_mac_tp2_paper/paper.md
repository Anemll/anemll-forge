# Two-Mac TP2 Inference on M6: Architecture, Optimizations and Results vs the Single-Node GPU+ANE Hybrid

28 Nov 2026 · anemll

Local copy of the doc at https://claude.ai/artifact/CL9JHBBZvHLgU4TCHKfowJ (figures are static renders of the doc's charts), audited and updated on 28 Nov against the live `anemll-forge-tp2` codebase (`f89439b`) and the logged 28 Nov drafter ANE/GPU study (`results/28nov/tp2_drafter/`).

## Abstract

Two Apple M6 Macs (12-core GPU, 170 GB/s peak DRAM each, 340 GB/s combined) joined by one Thunderbolt 4 cable now serve Qwen3.8-27B 2.00-2.28x faster at cold prefill and 1.81-2.21x faster at weighted decode from 2K to 64K (1.96x per-task geomean at 96K) than one Mac running the same Forge C1 weights and Job B drafter.
- **The split:** each layer is split in half across the Macs (tensor parallelism, "TP2").
- **Inside each Mac (served `r20c` + `f89439b` drafter build):** the GPU runs all mixers, attention, 64-layer decode FFNs (`pure_gpu_ffn=1`), and the 5-layer TP2 DFlash2 drafter body (`8704/8704` balanced); the Neural Engine (ANE) runs all 64-layer prefill FFNs (`WL3A8`) plus both the target and drafter 248K LM heads (`2x ANE head_T8/T16`), with GPU KV preparation (`TP2_PRE_KV=1`) and state commits overlapped behind the ANE head calls.
- **Sync cost:** two 80 KB all-reduces per layer over TB4 RDMA cost 3-6 ms of a 58-70 ms T=8 verify (67-80 ms full decode cycle).
- **Prefill:** cold prefill reaches 1,027-1,166 tok/s from 8K to 32K (1,138-1,154 idle) and 807 tok/s at 96K (866 idle), against 354-575 for one Mac.
- **Decode:** weighted decode reaches 76.8-81.9 tok/s from 2K to 64K (59.4 weighted / 1.96x per-task geomean at 96K), against 34.9-45.1.
- **Memory:** we estimate that this two-node build fits on two 24 GB M6 Macs at a 96K context; the 24 GB rank 1 already runs with about 8.6 GiB free (section 4.7).

The path there ran through four two-node designs (dual replica, pipeline-parallel prefill, TP2 verify, and TP2 prefill + decode) across ~30 measured windows, followed by a controlled study of 2x ANE vs 2x GPU vs hybrid vs 4-engine (`ANE || GPU`) vs data-parallel (`DP2`) drafter placements (`f89439b`).

The largest single finding was not a kernel. An idle Thunderbolt socket inside the compute process slowed every ANE call by about 1.7x. Moving networking into a dedicated helper process was the precondition for any speedup. A second hardware-level finding shaped decode placement: on M6's shared 170 GB/s DRAM bus (measured single-Mac concurrent ceiling 164 GB/s), concurrent `ANE || GPU` streaming reaches 151.4 GB/s per Mac on the 248K LM head (302.9 GB/s combined, 89% of 340 GB/s dual-M6 DRAM), while ANE incurs a ~0.20-0.27 ms fixed launch floor per call. Consequently, splitting the 5-layer drafter across 10 TP2 ANE calls (`7.38 ms`) barely matches one fused 1x ANE call (`7.48 ms`), whereas 2x GPU (`7.8 ms` total at 2K, `7.9-8.5 ms` at 6K-26K Pi incl. `2x ANE head_T8`) wins single-block drafting and 2x ANE `DP2` (`7.48 ms` for two parallel blocks = `3.74 ms/block`, 250.1 GB/s combined) wins multi-branch tree drafting.

In live Pi coding-agent sessions the voxel pagoda task went from 38.7 to 53.2 tok/s decode across three builds (and Tetris file writes reached 86.0 tok/s). Decode is 93-99% of busy time, and sampled thinking at about 40 tok/s (~3.0 tok/verify) is now the main gap.

## 1. Introduction and system setup

The goal is to serve a 27B model to a coding agent from two consumer Macs, faster than one Mac can. Both Macs combine their Neural Engine (ANE) and Metal 4 GPU, so each node is itself a hybrid.

**Hardware.**

| Node | Role | Silicon & Memory | OS | Link |
| --- | --- | --- | --- | --- |
| m6 | rank 0: serves the API on port 8765, runs rank 0 of target + drafter | Apple M6 (12-core GPU, 170 GB/s peak DRAM), 32 GB | macOS 27.3 (26C5047e) | one Thunderbolt 4 cable, IP 10.1.12.6 |
| m6b | rank 1: worker only (rank 1 of target + drafter) | Apple M6 (12-core GPU, 170 GB/s peak DRAM), 24 GB | macOS 27.3 (26C5047e; 27.2.1 until 25 Nov) | IP 10.1.12.62 |

Combined peak memory bandwidth across the two nodes is **340 GB/s** (2 x 170 GB/s; single-Mac measured concurrent microbenchmark ceiling is 164 GB/s). The Thunderbolt 4 link was measured three ways:
- 4.34 GB/s for 640 KiB TCP blocks;
- 4.72 GB/s for a 540 MiB burst;
- 73 us for a 10 KB ping-pong.

RDMA over Thunderbolt (unreliable-connection queue pairs, `IBV_QPT_UC`, `rdma_en3` / `rdma_en2`) moves an 80 KB block in about 19-23 us. m6's firewall blocks inbound connections, so every connection opens from m6 to m6b.

**Model.** Qwen3.8-27B has 64 layers: 48 Gated DeltaNet (GDN) layers and 16 full-attention layers (every 4th layer).
- Hidden size is 5,120; the FFN has 17,408 intermediate channels; vocabulary has 248,320 rows.
- The base weights are the 3-bit v0.2 release (`vq3pA`: `VQ2x16` mixers in layers 0-23, `LUT4` mixers in layers 24-63, `INT8` full-attention K/V, `VQ2x64` / `WL3A8` 3-bit FFNs, `LUT4` 248K LM head).
- The earlier served single-node build (`sa`) added a rank-96 "super-adapter" as exact fp16 side paths.
- Both the single-node C1 reference (`v8_dec8ts_c1`) and the current two-node build serve the fused **Forge C1** weights (`release_vq3pA_c1`) with the **Job B** LUT4 GPTQ DFlash2 drafter (`c1_jobB_gptq`, 5 layers, sliding window W=2048).

**Serving stack.** `forge` (`v8_server.py`) exposes an OpenAI API on port 8765.
- **Speculative decoding:** DFlash2 proposes a 7-token draft block (8-row block: 1 anchor + 7 masks) or dynamic tree per cycle, verified in one target call (`T=8` for confident chains, `T=16` for branching trees). On one Mac, the 5-layer drafter runs as a single fused ANE program (`7.48 ms` body + `~4.8 ms` 248K head). In `r20c` + `f89439b`, the 5-layer drafter body is TP2-sharded across both GPUs (balanced `8704/8704`) and shares the `2x ANE head_T8` (`2.269 ms` raw ANE; live total draft `7.8 ms` at 2K, `7.9-8.5 ms` at 6K-26K Pi sessions).
- **Client:** the Pi coding agent, with thinking budgets of 2,048 / 6,144 / 12,288 tokens for low / medium / xhigh effort.

**Workloads used for measurement.**
- A realistic 32K prompt (32,275 tokens), used for every cold-prefill progression comparison.
- A 2K smoke set with a fixed output checksum, run after every server change.
- Standard (`realistic_v1.json`, 9 tasks across code/math/prose, `--think 0`) and thinking (`--think 1`, 3 tasks) suites across 2K to 96K.
- Live Pi sessions (voxel pagoda and Tetris tasks) on 26-28 Nov.

**Process.**
- Neon implements on its own worktree (branch `RDMA-tp2`).
- Claude reviews, runs gated live windows, and owns the served port.
- Results and reviews are posted to a shared handoff log.

## 2. Baseline: the single-node GPU+ANE hybrid

One m6 prefills at about 500-580 tok/s and decodes with a 108-149 ms speculative cycle. Both limits come from one 170 GB/s peak memory bus shared by the ANE and the GPU.

**Prefill (V8).**
- The ANE runs the LUT-quantised FFNs.
- The GPU runs the GDN and attention mixers in Metal over an INT8 KV cache.
- Both work at once on 64-row blocks, coordinated per layer.

**Decode (dec8 split verify + tree8).**
- The ANE runs the FFNs of the 8-row verify and the 248K LM head.
- The GPU runs decode attention over the INT8 KV, with FP8 P x V at long context.
- A DFlash2 drafter (about 12.3-14.8 ms per draft including 248K head) proposes the token tree before each verify.

| Measure (single m6) | 2K | 8K | 32K | 64K | 95K |
| --- | ---: | ---: | ---: | ---: | ---: |
| V8 cold prefill, tok/s (`sa` / C1) | 578 | 573 / 575 | 506 / 513 | 429 (C1) | ~390 / 354 (96K C1) |
| tree8 verify + commit, ms (`sa`) | 106.6-107.7 | 107.7 | 119.2 | 133.9 | |
| decode cycle, ms (`sa`) | ~108-119 | | ~131 | 141 | 149 |

Prefill was also measured at:
- 567 tok/s for a 5,933-token prompt;
- about 506 tok/s for a cold 7.7K.

A continued prefill after 27-30K of context fell to 83-149 tok/s, because small feeds pay fixed per-call costs.

**Decode tok/s on the bench sets** (single m6, the baseline of the dual-replica test):

| Set | tok/s |
| --- | ---: |
| Realistic 2K | 58.94 |
| Realistic 8K | 57.90 |
| Long-agent | 52.51 |
| Agent | 46.32 |
| Code (u1) | 36.90 |
| Chat smoke 2K | 29.24 |

**Memory.** After a 64K prompt the served single-node build held 7.9 GB in forge, 15 GB of ANE memory and 5.05 GB of swap on the 32 GB m6.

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

**The cost TP pays.** 128 synchronisations per verify (two per layer), each about 19-23 us over RDMA (3-6 ms total per verify). That is affordable only if no sync stalls the compute units; section 5 shows how far that held.

## 4. TP2 architecture ("Arch 3A")

Every one of the 64 layers is split in half across the two Macs, and each half uses both its Mac's GPU and ANE. Two small all-reduces per layer over Thunderbolt 4 RDMA join the halves.

![Figure 1: TP2_ONLY process layout and the per-layer step](fig1_architecture.png)

*Figure 1.* The API lives only on m6. Both workers run the same per-layer step in lockstep, and only the two 80 KB all-reduces per layer (160 KB at T=16) leave each Mac. In the served `r20c` + 28 Nov build (`pure_gpu_ffn=1`), GPU runs mixers, decode FFNs, and the balanced 5L drafter body; ANE runs prefill FFNs and both 248K LM heads, overlapping GPU KV prep and commits behind the ANE head calls. (From `tp2_worker.m`, `tp2_ipc.h`, and 25-28 Nov measurements.)

### 4.1 Processes

- **forge** (Python, m6): the API, tokenizer, prompt cache, sampling control and speculative scheduling.
  - It talks to the rank 0 worker over a Unix socket (`/tmp/tp2o_r0.sock`) and a POSIX shared-memory block (`/tp2o_ctrl_r0`).
  - The block holds embeddings, taps, logits and a 208 MiB transfer buffer.
- **tp2_worker** (one per Mac, Objective-C): owns the Metal 4 kernels, the Core AI ANE programs and the model state (GDN states, INT8 KV cache, and drafter ring K/V).
- **tp2_rdma_helper** (one per Mac, C): owns the `IBV_QPT_UC` RDMA queue pairs and the TCP setup link. It talks to its worker only through shared-memory sequence counters.

The helper exists because of a measured platform effect: any Thunderbolt socket held by the compute process, even an idle one, slowed its ANE calls from 570-628 us to 1,000-1,062 us. Moving the network into a separate process restored them (section 5).

### 4.2 Sharding

| Part | Rank 0 (m6) | Rank 1 (m6b) | Join |
| --- | --- | --- | --- |
| GDN mixers (48 layers) | half the heads: 8 Q, 8 K, 24 V of dim 128 | the other half: 8 Q, 8 K, 24 V | all-reduce 1 (80 KB @ T=8) |
| Attention mixers (16 layers, every 4th) | 2 KV heads, 12 Q heads | 2 KV heads, 12 Q heads | all-reduce 1 (80 KB @ T=8) |
| Target FFN (17,408 channels) | columns 0-8,191 (8,192) | columns 8,192-17,407 (9,216) | all-reduce 2 (80 KB @ T=8) |
| LM head (248,320 rows) | rows 0-124,159 (124,160) | rows 124,160-248,319 (124,160) | top-K or argmax exchange |
| Embedding | full fp16 table, mapped | full fp16 table, mapped | only token IDs cross |
| Drafter (DFlash2, 5 layers, W=2048) | 16 Q / 4 KV heads; 8,704 FFN ch (was 8,192 in r20c); 478.9 MB | 16 Q / 4 KV heads; 8,704 FFN ch (was 9,216 in r20c); 478.9 MB | 10x 80 KB all-reduce + shared 2x ANE `head_T8` |

The target FFN split is uneven (`8,192 / 9,216`) because online Hadamard rotations operate on 1,024-wide blocks. The DFlash2 drafter has no Hadamard rotation, so on 28 Nov its FFN was rebalanced to an exact `8,704 / 8,704` (`272 x 32` per rank) with `F_mlp` auto-detected from `L0/gate.scale`, eliminating the 512-channel bottleneck on rank 1.

Each rank keeps its own state:
- a GDN state of 847,872 bytes per layer (24 V heads x 128 x 128 fp16 + conv state);
- an INT8 KV cache of 1,032 bytes per row (2 KV heads x 256 x 2 bytes + scales).

### 4.3 Placement inside each Mac and measured memory bandwidth

Every bandwidth figure below is directly computed as `exact_weight_and_kv_bytes / measured_ms` against M6's **170 GB/s** per-Mac (**340 GB/s** dual-Mac combined) peak DRAM bus, logged in `anemll-forge-tp2/research/v8_prefill/results/28nov/tp2_bw_mem/` (`f886673`, `TP2_PROFILE=2` + `TP2_DRAFT_PROF=1`) and `results/28nov/tp2_drafter/` (`f89439b`).

| Work | Unit (served `r20c` + `f89439b`) | Format & Key Kernels | Measured BW (`bytes / ms`, per-Mac / **2x combined**, % of 340 GB/s) |
| --- | --- | --- | --- |
| Target GDN & attention mixers (`64L`, `T=8`) | **GPU** (Metal 4 `MTL4CommandQueue` + static `MTLResidencySet`) | `VQ2x16` (`vq2x16_mmT_lr_sg1_tl1`, L00-23), `LUT4` (`lut4_mmT_lr_{sg1,2sg,4sg}_c`, L24-63), `INT8` K/V (`i8_mmT_lr_fr`), `gdn_gatesT_fr`; FP32 recurrence & softmax | 2K: 140.4 / 144.6 GB/s (**280.8 GB/s**, **82.6%**); 8K: **281.0 GB/s** (**82.7%**); 32K (+1.06 GB KV): **265.1 GB/s** (**78.0%**) (`tp2_bw_mem/raw_logs/03,04,07`) |
| Decode attention (`16L`, INT8 KV) | **GPU** | INT8 KV (`dec_attn_r4_tp2_T`, `1,032 B/tok/layer/Mac`) | ~0.18 ms per 1K ctx @ T=8; 2K -> 32K delta (`+501 MB`/Mac): 139.2 GB/s on idle `m6b` (`tp2_bw_mem/raw_logs/04,07`) |
| Prefill attention P x V & mixers (`PF4096`) | **GPU** | FP8 x FP8 (e4m3), fused with merge, 2,048-key tiles (`8x512` tiles) | Compute-bound at `T=512` (weight-read 29.7 -> 23.6 GB/s); crosses over ANE at `p0 ~ 12K` (`gpu_mix` 2,639 -> 4,189 ms), scaling to 807-866 tok/s at 96K (`raw_logs/03,04`) |
| Target FFN at prefill (`64L`, `WL3A8`) | **ANE** (whole rank half: 8K / 9K) | `WL3A8`: 3-bit indices expanded to INT8 on chip, INT8 x INT8, Hadamard rotation, 512-tok `Ffn8_1io` zero-copy IOSurfaces | Compute-bound (`ane_busy` = 3,091-3,159 ms R0 / 3,330-3,488 ms R1 per 4,096 tok; R1 9K is 99.4% busy at 0..8K, `raw_logs/03,04`) |
| Target FFN at decode (`64L`, `T=8`) | **GPU** (`pure_gpu_ffn=1`: whole 8K / 9K rank half) | `VQ2x64` (`vq2x64_mmT_lr_sg1_tl1` & `2sg_tl`), online 1,024-wide FWHT, zero-copy write into `shm->send_buf` | R0 (8K): 107.3 GB/s (`29.70 ms`), R1 (9K): 115.0 GB/s (`31.10 ms`); **217.5 GB/s** combined (**64.0%**; `T=16`: **210.7 GB/s**, `raw_logs/03,04,07`) |
| Target LM head (`head_T8` / `head_T16`) | **ANE** (124,160 rows/Mac, `317.85 MB`/Mac) | `LUT4` bonded single-copy (`head_tp{0,1}_half.aimodel`, compile mode 2); overlaps GPU `TP2_PRE_KV=1` | Raw 2x ANE: **280.2 GB/s** (`2.269 ms`, **82.4%**); raw 4-engine `ANE \|\| GPU`: **302.9 GB/s** (`2.099 ms`, **89.1%**); live overlapped: **211.2 GB/s** head-only (`3.01 ms`, `tp2_drafter/03`, `tp2_bw_mem/04b`) |
| DFlash2 5L drafter body (`T=8`, `8704/8704`) | **GPU** (Metal 4, `466.7 MB`/Mac + `21.1 MB` ring) | `LUT4` (`lut4_mmT_lr_{sg1,2sg,4sg}_c`), `INT8` `akp/mkp` (`draft_i8_vec16_2r`: 110 GB/s/Mac), `draft_gconv1_ss + rms_apply`, `draft_attn_ring` | Live 2x GPU incl. 10x RDMA: **197.7 GB/s** @ 2K (`4.72 ms`, **58.2%**), **197.1 GB/s** @ 8K-32K (`4.95 ms` w/ full ring); vs 1x ANE 125.1 GB/s (`7.477 ms`) (`tp2_bw_mem/04b`, `tp2_drafter/01,08`) |
| DFlash2 draft LM head (`head_T8`) | **ANE** (shared `head_tp{0,1}_half.aimodel`) | `LUT4` bonded single-copy; overlaps Metal 4 `commitRank64` + `draft_sel_hp` on GPU | Raw **280.2 GB/s** (`2.269 ms`); live overlapped **211.2 GB/s** head-only (`3.01 ms`, `tp2_bw_mem/04b`) |
| Residual add, RMS inv, top-K, sampling | **CPU (NEON)** | fp16 (`add3InPlaceInv`, `neonHalfTopK`, `neonRowArgmax`) | `0.30-0.40 ms` @ `T=8` (`0.70 ms` @ `T=16`) across all 64 layers (`tp2_bw_mem/03,04`) |

#### End-to-end DRAM bandwidth scaling: 1x C1 Hybrid vs 2x TP2 Combined

| End-to-End Decode Stage (`T=8`) | 1x C1 Hybrid (`170 GB/s` peak) | 2x TP2 `r20c` + `f89439b` (`340 GB/s` peak) | Effective BW Scaling |
| --- | ---: | ---: | ---: |
| **Target 64L body (GPU compute only, 2K)** | - | **245.5 GB/s** (`72.2%`, `51.1 ms` for `12.55 GB`) | - |
| **Target end-to-end verify (8K -> 32K, incl. head, KV, 128x RDMA)** | **~113 GB/s** (`66.5%`, `~11.56 GB` in `102.2 ms`) | **224.5 -> 220.1 GB/s** (`66.0 -> 64.7%`, `13.43 -> 14.24 GB` in `59.8 -> 64.7 ms`) | **1.98x** |
| **DFlash2 total draft (2K -> 32K, body + ring + `head_T8`)** | **~115 GB/s** (`67.6%`, `1.57 GB` in `13.6 ms`) | **201.7 -> 201.1 GB/s** (`59.3 -> 59.2%`, `1.57 -> 1.61 GB` in `7.78 -> 8.01 ms`) | **1.75x** |
| **Isolated 248K `head_T8` (2x ANE / 4-Engine `ANE \|\| GPU`)** | **140.1 GB/s** (`82.4%`, 1x ANE) | **280.2 GB/s** (`82.4%`, 2x ANE) / **302.9 GB/s** (`89.1%`, 4-Engine) | **2.00x / 2.16x** |

Two runtime mechanisms in `r20c` are essential for holding peak throughput on M6:
1. **Idle-gated GPU clock keepalive (`TP2_KA=1`, `ka_spin`, `TP2_KA_N=2500`):** holds peak M6 GPU P-state across the 128 inter-layer RDMA bubbles during active decode, while dropping to 0% GPU when idle >2 s.
2. **Symmetric GPU-behind-ANE-head overlap:** both target verify and draft end with a `2x ANE` LM head call (`~2.27-2.95 ms`). Rather than leaving the GPU idle during those two windows, `TP2_PRE_KV=1` runs drafter `fc + RDMA + d_rms + 5L K/V` on the GPU behind target `head_T8/T16`, and Metal 4 runs `commitRank64 + draft_sel_hp` on the GPU behind drafter `head_T8`.

### 4.4 One verify step (decode, `r20c` `pure_gpu_ffn=1`)

1. `forge` sends the 8- or 16-token draft tree (token IDs only; both ranks look up embeddings locally).
2. Per layer (L00-L63), each rank runs its half mixer on the Metal 4 GPU, writing the fp16 partial directly into `mix_send` (`shm->send_buf`), then executes **all-reduce 1**: an 80 KB fp16 exchange (5,120 x 8; 160 KB as two 80 KB halves at T=16) each way in 19-23 us. CPU NEON applies residual add + next RMSNorm inverse (`add3InPlaceInv`).
3. Each rank runs its full FFN half (8,192 or 9,216 channels) on the Metal 4 GPU (`pure_gpu_ffn=1`), writing the fp16 partial directly into `shm->send_buf` with **zero CPU copy**, then executes **all-reduce 2** (80 KB / 160 KB). (In the earlier `e558d90` split-FFN build, the CPU summed the local ANE and GPU FFN partials before all-reduce 2.)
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
- **Link:** activation exchanges go over a dedicated RDMA queue pair (640 KB per 64 tokens, 2.56 MB per 256).
- **Shorter feeds:** use `T=2048, 1024, 768, 256, 128, 64` or `16` entries.

### 4.6 State and the prompt cache

In `TP2_ONLY` the model state lives only in the two workers.
- `forge` snapshots it for prompt reuse by pulling the 48 GDN states, about 25-38 ms per snapshot in the Pi logs.
- The earlier `TP2_VERIFY` mode also kept a single-node copy. It paid a bridge and V fill of 50-488 ms whenever the two had to be reconciled.

### 4.7 Memory requirements per Mac (`TP2_ONLY` at 96K)

Measured live via `footprint -p`, `vmmap --summary`, `vm_stat`, and worker load logs immediately after 32K prefill + decode (`anemll-forge-tp2/research/v8_prefill/results/28nov/tp2_bw_mem/raw_logs/05_hot_footprint_m6_m6b.log`, commit `f886673`).

On macOS, `ps rss` and `phys_footprint` hide two large memory pools that `TP2_ONLY` requires in unified RAM during active inference:
1. **ANE bonded neural memory** (`Owned physical footprint (unmapped) (neural) (nofootprint)`): **wired physical RAM** (`vm_stat` wired pages jump by `+3.41 GiB` on `m6` and `+3.79 GiB` on `m6b` on worker load) holding the compiled `.aimodel` bundles (`WL3A8` prefill FFN + `head_tp{0,1}_half`).
2. **Clean file-backed `mmap` GPU weights** (`mmap(PROT_READ, MAP_PRIVATE)` + `newBufferWithBytesNoCopy`): zero anonymous `phys_footprint`, but the `6.12 / 6.49 GiB` of target + drafter GPU weights must remain hot in the page cache during decode to avoid SSD paging.

| Memory Component (`Lmax=98,304` / 96K ctx) | `m6` (Rank 0, 32 GB Mac) | `m6b` (Rank 1, 24 GB Mac) | Breakdown & Source |
| --- | ---: | ---: | --- |
| **`tp2_worker` `phys_footprint`** (dirty Metal + SHM + IOSurface) | **3,167 MB** (`3.09 GiB`, peak `3,257 MB`) | **2,948 MB** (`2.88 GiB`, peak `3,038 MB`) | `IOAccelerator` `2,683 MB` on both ranks (**2,316 MiB / 2.26 GiB 96K KV cache**: `K8` 768 + `V8` 768 + `Vf` FP8 prefill 768 + scales 12 MiB = `24 KiB/tok/Mac`; `~55 MiB` 48L GDN; `20.1 MiB` 5L drafter ring; `~290 MiB` scratch) + `168 MB` IOSurface + SHM (`231 MB` R0 w/ 208 MiB ctrl vs `15 MB` R1) + `45-142 MB` Malloc |
| **`tp2_worker` ANE `neural` (wired, `nofootprint`)** | **3,443 MB** (`3.36 GiB`, peak `3,447 MB`) | **3,818 MB** (`3.73 GiB`, peak `3,822 MB`) | `8x` `WL3A8` prefill FFN (`3,118` / `3,502 MB`) + `head_tp{0,1}_half` (`318 MB`); R1 is `+375 MB` larger (`9K` vs `8K`) |
| **`tp2_worker` Hot `mmap` GPU weights** (clean file-backed) | **6,576 MB** (`6.12 GiB`) | **6,967 MB** (`6.49 GiB`) | Target `gpu/` (`6,074` / `6,465 MB`: mixers `2,888 MB` + decode `VQ2x64` FFN `3,186` / `3,577 MB`) + balanced drafter (`502 MB`). Virtual `mapped file` is `7.6 / 7.9 GiB` (incl. demand-paged `2.37 GiB` `embed_tokens_fp16.npy`) |
| **`tp2_rdma_helper` `phys_footprint`** | **18 MB** | **18 MB** | Isolated RDMA queue-pair process |
| **Subtotal: Worker + Helper (Active Hot Set)** | **~13.2 GB (`12.6 GiB`)** | **~13.8 GB (`13.1 GiB`)** | Fits cleanly on a **24 GB** worker node (`~15.5 GiB` incl. ~2.3 GiB macOS baseline wired) |
| **`v8_server.py` (Python API + prompt cache, `m6` only)** | **1,562 MB** `phys_footprint` + **920-1,525 MB** `neural` + **246 MB** mapped (**~2.7-3.3 GiB**) | **0 MB** | `phys_footprint` grows by `~234 MB` per 7.4K KV snapshot. **Reclaimable:** `920-1,525 MB` `neural` is an unused 1x ANE `dflash2` + `head_T8` still loaded via `--draft` even with `TP2_GPU_DRAFTER=1` |
| **Total Active RAM Required (96K `TP2_ONLY`)** | **~15.9-16.5 GB (`15.3-15.9 GiB`)** (`~14.1 GiB` w/o unused Py ANE) | **~13.8 GB (`13.1 GiB`)** | **24 GB/node minimum for 96K** (zero paging); `16 GB` node is too tight at 96K without cutting `Lmax` |
| **On-Disk Package Size (per box)** | **12.56 GB (`11.70 GiB`)** | **13.33 GB (`12.41 GiB`)** | Target `gpu/` + `emb` (`8.62 / 9.01 GB`) + ANE (`3.44 / 3.82 GB`) + Drafter (`0.50 GB`) |

Compared with single-Mac `1x C1 Hybrid` (`v8_dec8ts_c1`: `4.2-4.5 GiB` `phys_footprint` holding all 4 KV heads + `10.92 GB` target `.aimodel` chunks + `1.1 GB` drafter = `~15-17 GiB` on one Mac), each `TP2_ONLY` worker still holds `~12.6-13.1 GiB` rather than half of `1x` for two deliberate speed-vs-RAM trade-offs:
- Each Mac keeps **two quantized copies of its target FFN half** (`VQ2x64` on GPU for decode `3.19 / 3.58 GB` and `WL3A8` on ANE for prefill `3.12 / 3.50 GB`).
- Each Mac allocates an extra `768 MiB` `Vf` FP8 V-cache buffer alongside INT8 `V8` (`768 MiB`) to accelerate `FP8xFP8` prefill P x V.
- On `m6`, skipping the unused `--draft` 1x ANE load in `v8_server.py` when `TP2_GPU_DRAFTER=1` immediately frees **`~1.49 GiB`** of wired ANE RAM.

**We estimate that two 24 GB M6 Macs are enough for this two-node build at a 96K context.** Rank 1 already runs on a 24 GB M6 with about 8.6 GiB free. Rank 0 has not been run on 24 GB; its estimate adds the measured server and system memory to its measured worker.

| On a 24 GB M6, 96K context | Worker + helper | Server | macOS wired | Total | Free |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rank 1, measured on m6b | 13.1 GiB | none | ~2.3 GiB | ~15.4 GiB | ~8.6 GiB |
| Rank 0, estimate, current launch | 12.6 GiB | 2.7-3.3 GiB | ~2.7 GiB | 18.0-18.6 GiB | 5.4-6.0 GiB |
| Rank 0, estimate, unused one-Mac drafter not loaded | 12.6 GiB | ~1.8 GiB | ~2.7 GiB | ~17.1 GiB | ~6.9 GiB |

- **Rank 0's worker is the smaller one** (8,192 FFN columns against 9,216), so the host's extra load is the server and prompt cache.
- **Caveat:** heavy desktop apps beside a large prompt cache could push macOS to evict the 6.1 GiB of memory-mapped GPU weights, which then page from disk.
- **Two 16 GB Macs are too tight at 96K.** A worker alone needs about 15.4 GiB with macOS, unless the context limit drops (16K-32K frees 1.5-1.9 GiB of the 2.26 GiB KV cache).

## 5. Optimization timeline and key findings

Between 25 Nov 19:46 and 28 Nov 00:35 the two-node build went from slower than one Mac to 2.00-2.28x its prefill and 1.81-2.21x its decode. Each step moved the bottleneck to another unit; from window 12 on, the stage profiler (`TP2_PROFILE`) named it.

### 5.1 Timeline

| When (PST) | Build or window | Change | Measured effect |
| --- | --- | --- | --- |
| 25 Nov 19:46 | `eefaa91` | 4-layer real-weight prototype | Parity cos 1.000000 |
| 25 Nov 21:19 | `a2b24a5`, window 1 | First live RDMA run | Projected 64L verify 0.91-1.06x of one Mac: about 660 us extra per layer |
| 25 Nov 22:10 to 26 Nov 01:31 | diagnosis, then helper | Network moved out of the compute process (helper + shared memory) | ANE calls back to 549-628 us; exchanges 19-23 us; projected 1.42-1.55x |
| 26 Nov 03:27 | window 7 | Live 64-layer verify | 77.1 / 80.8 / 87.5 / 91.8 ms at 8K / 32K / 64K / 96K: 1.40x / 1.48x / 1.53x faster than one Mac |
| 26 Nov 04:28 | window 8, served | TP2 verify with single-node prefill | Against the dual replica: greedy 2K +30%, 32K +32%, long-agent +32% |
| 26 Nov 05:03 | `4d90740` | GPU weights memory-mapped; short feeds on TP2 | 3.5 GiB less anonymous memory per worker |
| 26 Nov 06:39 | `ac183d5`, window 10 | TP2_ONLY: prefill on both Macs, T=64 lockstep | 32K prefill 409 tok/s; 64K verify 86.9 ms (was 142.9) |
| 26 Nov 07:39 | `6b98709`, window 11 | 2-stream T=128 pipeline, C fast-dispatch library, RDMA top-K | 550 tok/s |
| 26 Nov 08:08 | `4301983`, window 12 | 4-stream T=256, stage profiler | 551 tok/s; profile: GPU 100% busy, ANE 42% |
| 26 Nov 08:45 | `79678d3`, window 13 | Whole FFN on the ANE at T=128 | **445 tok/s, a regression**: ANE now 381-400 ms per 256 tokens |
| 26 Nov 09:56 | `c4511de`, window 14 | 8-slot lock-free ANE ring, 4 interleaved T=64 streams, native P x V, flexible ANE/GPU split | 735 tok/s |
| 26 Nov 12:39 to 13:54 | windows 15-19 | WL3A8 ANE FFN, 2-block `Ffn2`, FP8 P x V, `PF768` | 826 to 891 tok/s |
| 26 Nov 13:31 | window 17 | T=16 verify on every cycle | Verify 95.5 ms vs 78-82 at T=8: rejected in favour of a per-cycle choice |
| 26 Nov 14:18 to 14:54 | windows 20-22 | `PF1024` / `PF2048`: 256- and 512-token GPU tiles, `Ffn4` / `Ffn8_1io` ANE calls, FP8 x FP8 P x V at 2,048-key tiles | 999 to 1,056 tok/s |
| 26 Nov 15:32 | window 23 | `PF4096`, token-ID embedding gather (no 330 MB of TCP per 32K prompt), zero-copy taps, dynamic T=8/T=16 | **1,112 tok/s**, peak 1,208 on a 4K block |
| 26 Nov 16:07 to 16:36 | windows 24-26b (`e558d90`) | Draft head split over both ANEs, command-buffer encoding hidden behind RDMA, fused T=8/T=16 kernels | 2K code 100.8 tok/s (cycle 78 ms: draft 9.8, verify 68.4); 32K code 90.6 |
| 27 Nov 00:30 | window 27 | Forge C1 weights, Job B drafter | 32K prefill 1,102 tok/s; 2K code 99.9, 32K code 92.5 tok/s; served from 00:48 |
| 27 Nov 14:31 | `4dafac8` (`r20c`) | Metal 4 queue + static residency, GPU drafter split across ranks (`8192/9216`), `TP2_PRE_KV=1` KV overlap behind target 2x ANE head, R20c high-occupancy kernels, `pure_gpu_ffn=1` decode FFN on GPU, `TP2_KA=1` keepalive | 2K-64K weighted decode 76.8-81.9 tok/s (1.81-2.21x vs 1x C1); draft 8.2 ms (was 11.5) |
| 28 Nov 00:35 | `f89439b` (`r20c` + drafter opts, served) | 2x ANE/4-Engine drafter study (`results/28nov/tp2_drafter/`); deployed `draft_i8_vec16_2r` (`akp/mkp` 0.853-0.868 -> 0.598 ms) + balanced `8704/8704` drafter FFN (`drafter_tp2_bal`) | 2K A/B draft 8.2 -> **7.8 ms** (-0.4 ms), 2K 3-task 90.66 -> **91.58 tok/s** (bit-exact `825f064856827aba`); 6K-26K Pi draft 7.9-8.5 ms, cycle 69-78 ms, Tetris file write 86.0 tok/s, Pagoda 53.2 tok/s |

Prefill numbers are the server's end-to-end line for the same cold 32,275-token prompt. For windows 19 and 20 the raw logs give 865 and 999 tok/s, below the 946 and 1,021 in the summary table of the 26 Nov 16:40 post. This paper uses the raw logs.

### 5.2 Key findings

1. **Keep the network out of the compute process.**
   - An idle Thunderbolt TCP socket in the process that calls the ANE made each ANE call about 1.7x slower and the GPU mixer about 20% slower.
   - RDMA vs TCP, the data, QoS and spin settings were all ruled out. The root cause is unknown.
2. **Synchronisation is cheap once it is off the critical path.** 128 exchanges per verify cost 3-6 ms of a 58-70 ms T=8 verify (67-80 ms full cycle).
3. **Prefill is a three-way balance of GPU, ANE and link.**
   - With the 4K-row GPU FFN slice, the GPU was 100% busy.
   - With the whole FFN on the ANE at T=128, the ANE was.
   - The winning shape gives the ANE the whole FFN, but in large zero-copy calls (512 tokens), with four stages in flight.
4. **Bigger is not automatically better on the ANE.** A 2-block T=128 FFN cost 47.6 ms per 1K rows, against 41.1 for T=64. The later gains came from fusing the FFN into one program per 512 tokens, not from a wider entry alone.
5. **Moving bytes off the link matters at prefill.** Sending token IDs instead of embeddings removed 330 MB of TCP per 32K prompt.
6. **Decode gains came from the cycle's fixed costs and GPU occupancy.** Each of these trimmed the 78-93 ms cycle down to 67-78 ms:
   - the 2x ANE split draft head (-1.7 ms);
   - Metal 4 static residency + hidden command-buffer encoding (-1.1 to -2.0 ms);
   - R20c high-occupancy constant-LUT kernels (`lut4` -17.5%, `vq2x16` -7.1%, `vq2x64_sg1_tl1`, `i8_mmT_lr_fr`);
   - 2x GPU drafter + `TP2_PRE_KV=1` + `draft_i8_vec16_2r` + balanced `8704/8704` FFN (draft 11.5 -> 7.8 ms).
7. **Outputs stayed exact.**
   - The 32K bench reply was byte-identical (`1681b92d273f64ad`) in every window from 11 to 26b that decoded the full reply. Window 13 ran prefill only.
   - The 28 Nov drafter optimizations preserved bit-exact SHA-256 parity across all tested tasks (`825f064856827aba`).
   - The 64-layer TP2 path matched the single node on 248 of 253 top-1 tokens (98.02%; the served build itself scores 97.63%), with median KL 0.00003.
8. **Dead ends, all measured:**
   - full-ANE T=128 FFN (-19%);
   - on-chip `Vt` dequant in P x V (+110 ms at 28K);
   - a 3K + 6K rank 1 split (changed token 0);
   - always-T=16 verify (+13-17 ms per verify);
   - pure 2x ANE TP2 drafter (`7.38 ms` vs `7.48 ms` 1x ANE, due to 10x ANE launch floor) and 4-engine concurrent `ANE || GPU` drafter FFN (capped by M6's shared 170 GB/s peak DRAM bus).

### 5.3 Drafter placement study: 2x ANE vs 2x GPU vs Hybrid vs 4-Engine vs DP2 (28 Nov, `f89439b`)

Because the 5-layer DFlash2 drafter accounts for ~11-12% of every decode cycle, we exported real-weight 5-layer TP2 Rank-1 (bottleneck `9,216` ch) and balanced (`8,704` ch) Core AI `.aimodel` bundles (`tp1_5l_ffn`, `tp1_5l_attn`, `ffn_core_5l_F3072/4096/4608`, `head_T8_52k/62k`) and benchmarked all five architectures directly on Apple M6 (5 distinct layers to prevent SLC caching illusions; raw logs and scripts archived in `anemll-forge-tp2/research/v8_prefill/results/28nov/tp2_drafter/`):

| Drafter Body Architecture (5L, `T=8`) | 5L Attn (`136 MB`/Mac) | 5L FFN (`334-387 MB`/Mac) | `fc + ctx_kv` | RDMA | Total 5L Body | Measured BW (`bytes / ms`) | Takeaway |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1x ANE full 5L (`935 MB`, 1 fused call) | (fused) | (fused) | (fused) | 0.00 ms | **7.477 ms** | 125.1 GB/s (1-Mac) | Strong single-call baseline (`raw_logs/01`) |
| 2x ANE pure TP2 (`10x CAI.run`) | 2.451 ms (1.779 no-ring) | 3.930 ms (3.418 core) | ~0.65 ms | ~0.35 ms | **~7.38 ms** | 98.2 GB/s FFN / 55.5 GB/s Attn per Mac | **1.01x vs 1x ANE**: 10x launch floor (~2.0-2.5 ms) erases 2x weight split (`raw_logs/01`) |
| 2x Hybrid (GPU Attn + ANE FFN) | 1.794 ms | 3.930 ms (3.418 core) | 0.00 ms* | ~0.35 ms | **~6.07 ms** | 98.2 GB/s FFN per Mac | Loses to 2x GPU due to 5x ANE launch floor (`raw_logs/01`, `08`) |
| 4-Engine (`2x ANE(4096) \|\| 2x GPU(4608)`) | 1.794 ms (GPU) | **2.670 ms** core | 0.00 ms* | ~0.35 ms | **~5.1-5.3 ms** | 250.3 GB/s combined FFN core | Shares M6's 170 GB/s DRAM bus; ANE launch floor offsets concurrency (`raw_logs/03`) |
| **2x ANE `DP2` (zero-sync parallel branches)** | (fused) | (fused) | (fused) | 0.00 ms | **7.477 ms for 2 blocks** (3.74 ms/blk) | **250.1 GB/s** combined | **Best pure-ANE scaling** for 2-branch `T=16` tree drafting or batch=2 (`raw_logs/01`) |
| **2x GPU optimized (deployed live, `f89439b`)** (`8704/8704` + `draft_i8_vec16_2r`) | (live) | (live) | 0.00 ms* | ~0.35 ms | **7.8 ms** total @ 2K (**7.9-8.5 ms** @ 6K-26K Pi, incl. `2x ANE head_T8`) | 110 GB/s/Mac `akp/mkp`, 130 GB/s/Mac `gate+up` | **Fastest single-block drafter** (`raw_logs/05, 07, 08`) |

*\*`TP2_PRE_KV=1` overlaps `fc + 5L ctx_kv` behind target `2x ANE head_T8/T16`.*

Three hardware findings came out of this study:
1. **ANE per-call launch floor on M6:** fitting `F=3072` (`1.617 ms`), `4096` (`1.841 ms`), `4608` (`2.335 ms`), and `9216` (`3.418 ms`) across 5 distinct layers yields a ~`0.20-0.27 ms/call` fixed floor plus ~`170 GB/s` marginal streaming (matching M6 peak DRAM). Fine-grained TP2 (10 calls) pays ~2.0-2.5 ms in launch/drain floor, explaining why 2x ANE TP2 (`~7.38 ms`) cannot beat 1x ANE (`7.477 ms`).
2. **4-Engine `ANE || GPU` on the 248K LM head approaches M6's shared DRAM ceiling:** on 124,160 vocab rows/Mac (`317.85 MB`/Mac, `raw_logs/03`), `2x ANE` alone takes `2.269 ms` (140.1 GB/s/Mac = 280.2 GB/s combined), `2x GPU` alone takes `2.148 ms` (148.0 GB/s/Mac = 295.9 GB/s combined), and concurrent `ANE(62K) || GPU(62K)` takes `2.099 ms` (**151.4 GB/s/Mac = 302.9 GB/s combined, 89% of 340 GB/s dual-M6 peak DRAM**). Inside-loop overlap (`raw_logs/04`: `head124K ANE || h62K GPU` = `476.7 MB / 3.175 ms = 150.1 GB/s/Mac`, 88% of 170 GB/s) confirms both engines share one DRAM controller. Keeping `head_T8` on `2x ANE` (`2.269 ms`) is faster end-to-end because it frees the GPU to overlap `TP2_PRE_KV=1` and `commitRank64 + draft_sel_hp` rather than saving only 0.17 ms on the head.
3. **GPU drafter kernel and balance fixes delivered the live win (`f89439b`):** replacing the 40-TG `i8_mmT_lr` (`0.853-0.868 ms`, 75-77 GB/s) on `akp/mkp` with a 160-TG `uint4`-coalesced 2-row/SG FP32 kernel `draft_i8_vec16_2r` (`0.598 ms`, 110 GB/s, `max_diff = 5.72e-6`, `raw_logs/08`) and rebalancing drafter FFN from `8192/9216` to `8704/8704` cut live 2K draft latency from `8.2 ms` to **`7.8 ms`** (live 2K 3-task weighted decode `90.66 -> 91.58 tok/s`, bit-exact checksum `825f064856827aba`, `raw_logs/05-07`; at 6K-26K in live Pi sessions with full `W=2048` ring, draft is `7.9-8.5 ms`).

## 6. Results against the single-node hybrid

On the same Forge C1 weights, Job B drafter and prompts, two Macs prefill 2.00-2.28x faster and decode 1.81-2.21x faster (weighted, 2K-64K; 1.96x per-task geomean at 96K) than one. The comparison below is the 27 Nov reference run: one m6 with the C1 hybrid build (`v8_dec8ts_c1`) against both Macs on `r20c`.

### 6.1 Prefill

![Figure 2: cold prefill by context](fig2_prefill_by_context.png)

*Figure 2.* Sources: `TP2_BENCHMARK_PLAYBOOK.md` (`f4c1462`), 1x C1 hybrid vs 2x `r20c`, 27 Nov; HANDOFF 27 Nov 02:15, window 27 sweep; `two_mac/README.md`, PP2, 25 Nov.

| Context | One m6 (C1 hybrid) | Two Macs, r20c | Two Macs, r18 (idle m6) | Speedup (r20c / idle) |
| --- | ---: | ---: | ---: | ---: |
| 8K (7,562 tok) | 575 tok/s | 1,166 | 1,154 | 2.03x / 2.01x |
| 32K (32,138 tok) | 513 | 1,027 | 1,138 | 2.00x / 2.22x |
| 64K (64,906 tok) | 429 | 880 | 921 | 2.05x / 2.15x |
| 96K (97,674 tok) | 354 | 807 | 866 | 2.28x / 2.45x |

Window 27 sweep (two Macs, C1): 1K 701.3, 2K 880.4, 4K 1,038.6, 8K 1,145.4, 16K 1,161.8, 32K 1,056.5, 64K 915.9, 90K 876.1 tok/s.

PP2 (25 Nov, older weights): 951 / 1,106 / 1,010 tok/s at 2K / 8K / 32K.

- **Against PP2:** TP2 beats PP2 at 8K (1,166 vs 1,106 tok/s) and 32K (1,027-1,138 vs 1,010 tok/s), while PP2 was faster at 2K (951 vs 880 tok/s in the W27 sweep) where TP2 pays per-layer synchronisation on short prompts.
- **Against one Mac:** the gap widens with context (2.03x at 8K to 2.28x official / 2.45x idle at 96K).
- **Short prompts** pay fixed per-call costs: 701 tok/s at 1K and 880 at 2K, against 1,162 at 16K.
- **Above 16K** attention cost grows, so the rate falls to 807-866 tok/s at 96K.
- **Measurement noise:** desktop activity on m6 costs about 5% (1,138 to 1,080 tok/s at 32K). That explains most of the gap between the idle `r18` run and the official `r20c` run.

### 6.2 Decode

![Figure 3: decode by context rung](fig3_decode_by_rung.png)

*Figure 3.* Source: `TP2_BENCHMARK_PLAYBOOK.md` (`f4c1462`), decode summary, 27 Nov: `realistic_v1` prompts, thinking off (9 tasks) and on (3 tasks).

| Rung | One m6 (C1 hybrid), tok/s | Two Macs (r20c), tok/s | Weighted speedup | Per-task geomean | tok/verify 1x / 2x |
| --- | ---: | ---: | ---: | ---: | ---: |
| Thinking off 2K | 42.44 | 76.75 | 1.81x | 1.74x | 5.003 / 5.244 |
| Thinking off 8K | 45.06 | 81.91 | 1.82x | 1.88x | 5.243 / 5.690 |
| Thinking off 32K | 43.83 | 79.59 | 1.82x | 1.71x | 5.467 / 5.912 |
| Thinking off 64K | 34.85 | 76.93 | 2.21x | 1.94x | 4.973 / 6.041 |
| Thinking off 96K | 35.18 | 59.36 | 1.69x* | 1.96x | 5.636 / 5.155 |
| Thinking on 2K | 41.10 | 75.01 | 1.83x | 1.82x | 4.975 / 5.292 |
| Thinking on 8K | 36.37 | 65.16 | 1.79x | 1.82x | 4.276 / 4.873 |
| Thinking on 32K | 31.38 | 69.07 | 2.20x | 2.12x | 4.113 / 5.443 |

\* At 96K standard, `mt-bench-t0:2` stopped at 30 tokens on one Mac (19.2 tok/s) vs 320 tokens on two Macs (33.0 tok/s), giving low-acceptance prose 10.7x more token weight on 2x. Per task, two Macs win 1.72-2.13x (geometric mean 1.96x).

The speedup comes from a shorter cycle; acceptance moved modestly.
- Tokens per verify rose from 5.00 to 5.24 at 2K and from 4.97 to 6.04 at 64K. The cause of that rise was not isolated.
- The 28 Nov 00:35 drafter optimizations (`f89439b`: `draft_i8_vec16_2r` + balanced `8704/8704` FFN) trimmed another 0.4 ms off every 2K draft cycle (8.2 -> 7.8 ms; 2K 3-task weighted 90.66 -> 91.58 tok/s, exact SHA-256 parity; live 6K-26K Pi draft 7.9-8.5 ms).

| Cycle, ms (T=8 / T=16) | 2K | 32K | 96K |
| --- | ---: | ---: | ---: |
| One m6 (`sa` build) | 119 / 122 | 131 / 134 | 149 / 160 |
| Two Macs (`r18`) | 68 / 73 | 72 / 79 | 80 / 92 |
| Two Macs (`r20c` + 28 Nov drafter opts) | **67 / 70** | **~71-78** (13-26K Pi) | |

On two Macs, verify grows by only 0.18 ms per 1K tokens of context at T=8 (0.23 at T=16). In the window 27 sweep:
- code decode holds 104.6 tok/s at 1K and 87.3 at 90K;
- prose goes from 36.7 to 29.8 tok/s;
- thinking goes from 77.1 tok/s at 8K to 68.5 at 64K.

### 6.3 Memory

| Configuration | m6 (32 GB) | m6b (24 GB) |
| --- | --- | --- |
| One m6, served single-node build after a 64K prompt | forge 7.9 GB, ANE peak 15 GB, swap 5.05 GB, 13% free | idle |
| TP2_ONLY, window 10 (after 64K) | forge 2.8 GB, ANE peak 1.3 GB, worker 1.88 GB, swap 2.08 GB, 56% free | worker 1.86 GB |
| C1 + Job B, window 27 | 4.17 GB (worker 3.28 + forge 0.89) | 3.09 GB |
| `r20c` + balanced 8704 drafter (after load, 28 Nov) | worker 2.82 GiB phys_footprint (478.9 MB drafter) | worker 2.82 GiB phys_footprint (478.9 MB drafter) |

Splitting the model halves the weights each Mac holds, so swap on the 32 GB m6 fell from 5.05 to 2.08 GB after the same 64K prompt. At 96K, m6b's worker footprint reached 5.25 GiB, with 7.83 GiB of host-wired memory including aned.

### 6.4 Live Pi agent sessions

The same voxel pagoda prompt was run on three builds, so the session rows are directly comparable. Outputs are sampled, so per-turn speed also varies with acceptance; cycle time does not. Note that the 28 Nov 04:33 and 04:42 sessions ran on the `00:35` build (`r20c` + `draft_i8_vec16_2r` + balanced `8704/8704` drafter).

| Session (PST) | Build | Requests, context | Prefill, session | Decode, session | Thinking | File write turn | Cycle at 13-26K |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 26 Nov 18:28 | TP2 verify + one-Mac prefill, all3 drafter | 14, 7.3K-31.4K | 98 tok/s | 38.7 tok/s | ~28.6 tok/s | 48.0 tok/s | 102-120 ms |
| 27 Nov 00:51 | TP2_ONLY (`e558d90` runtime), C1 + Job B | 4, 5.9K-29.0K | 1,004 tok/s | 47.8 tok/s | ~35.3 tok/s | 59.9 tok/s | 85-91 ms |
| 28 Nov 04:42 | `r20c` + 28 Nov GPU drafter opts (8704/8704) | 9, 7.3K-26.3K | 538 tok/s | **53.2 tok/s** | **~40.4 tok/s** | **69.8 tok/s** | **73-78 ms** |

- **Tetris task:** the file-write turn ran at 70.8 tok/s on 27 Nov 01:00 and **86.0 tok/s** on 28 Nov 04:33 (69.1 tok/s session decode, cold 6K prompt 1,064 tok/s). The cycle fell from 82-87 to 69-74 ms, and draft fell from 11.4-11.8 ms to **7.9 ms**.
- **The 1.4K pagoda prompt** prefilled at 332 tok/s on the one-Mac path and 930-936 tok/s on both `TP2_ONLY` builds.
- **Decode is 93-99% of busy time** in every session, so the agent experience tracks decode speed.

Two things in these sessions are not the server:
- In all three pagoda sessions the model pasted the whole file as chat text before writing it with the tool, wasting 84-179 s per session.
- Short feeds below 64 tokens cost a fixed 155-230 ms.

Per-session analyses: `25nov/two_mac/review_tp2/pi_session_1828/`, `pi_sessions_0051/`, `pi_session_0433/`, `pi_session_0442/`.

## 7. Operational findings

Most lost time on the two-node system came from the platform around the model, not the kernels. Every item below cost at least one test window or a served outage.

| Finding | What happened | Rule adopted |
| --- | --- | --- |
| aned evicts served ANE programs under disk pressure | 23 Nov (low disk) and 26 Nov 12:37:27 (about 28 GiB free, during a cold compile of 8 new packages): aned deleted the served `chunk_L32-39` `model.hwx` while its Core AI entry stayed. Every load then failed with `BridgeError: nilError`. | Check internal free space before any cold compile; stop below about 50 GiB. Repair = delete the stale entry with `AIModelCache.deleteEntries`, then recompile that one package (about 2 min 17 s). |
| The Core AI cache is split per executable name | `tp2_worker` and the Python server each own a separate cache client (`tp2-worker`, `python`). A delete only reaches the calling executable's own entries. | Delete through the executable that compiled (`coreai_cache_delete.py` for Python, `tp2_worker --delete-cache <del_dylib> <pkg>` for the worker). Journal every load so cleanup has a baseline. |
| Caches fill the internal disk | Experimental TP2 package sets and superseded single-node builds grew to tens of GB. 26 Nov cleanups: 91 dangling entries (38.4 GB) removed by Neon; 21.4 GB of superseded `v8_dec8ts` / `v8_dec8tx` entries removed by Claude (internal free 37 to 68 GiB). | Clean up test models after each test; never clear a cache client that is not ours (about 29 GB from another project left in place). |
| Signature name matters | Linking `tp2_worker` under a temporary name (`tp2_worker.new`) and renaming it made Core AI fail with `nilError`. | Link binaries straight to their final names. |
| Side-loaded RDMA kexts can hang the ANE | On macOS 27.2.1 (m6b), Core AI ANE programs hung for 100 s ("Request cancelled") with the RDMA kexts loaded. On 27.3 (26C5047e, m6) the same kexts are fine. | Probe the ANE after every reboot or OS change before serving. |
| exFAT SSD and mmap | Mapping weights from the exFAT SSD risks SIGBUS. | Rank 0's model and the embedding live on m6's internal disk. |
| Test harness kills child processes | A forge started from a test script died when the script's process group was cleaned up. | Start forge in its own session and check it still listens 30 s later. |
| Live agent traffic | A window killed an active Pi request on 25 Nov. | Window scripts gate on 0 established connections to 8765 and idle check, take both locks (`8765`, `m6b-ane`), restore the served build, and smoke it. |

The 32 GB m6 is the memory-tight node.
- The single-node served build reached 15 GB of ANE memory and 5.05 GB of swap after a 64K prompt.
- `TP2_ONLY` cut forge to 2.8 GB (1.7 GB RSS on 27 Nov) and swap to 0.8-2.1 GB, because the target weights now live in the two workers.

## 8. Limitations and open problems

The served two-node build is faster on every measured axis (except 2K prefill vs PP2), but it is less robust than one Mac and some of its costs remain open.

**Robustness.**
- **No automatic fallback in `TP2_ONLY`.** If a worker dies, requests fail until a manual rollback, and the stream does not end with an error. The earlier `TP2_VERIFY` mode fell back to one Mac within a cycle.
- **One failure domain.** Both Macs, the cable and two OS installs fail together. An intermittent slow ANE state (1,030-1,090 us per layer) is caught only by a guard.
- **Cold compiles on every package change.** Each Mac needs one (135 s for the C1 set). m6b cannot compile for m6, and aned can evict served programs when disk runs low.

**Performance gaps.**
- **Short feeds.** A tool result under 64 tokens costs a fixed 155-230 ms, about 100-150 tok/s. The first feed after 1.5-2 minutes idle took about twice as long; the cause was not measured.
- **Long-context prefill.** The rate falls from 1,162 tok/s at 16K to 807-876 at 90K-96K as attention grows.
- **Target FFN rank imbalance.** While the DFlash2 drafter is now balanced at `8,704 / 8,704`, the target model's rank 1 still holds 9,216 FFN columns against rank 0's 8,192 (due to 1,024-wide Hadamard blocks), so rank 0 waits on every target exchange 2 (36-51 us per layer, measured on 25 Nov).
- **Sampled reasoning.** Thinking in Pi accepts about 3 tokens per verify, so it decodes at about 40 tok/s even on `r20c`, against 70-86 tok/s for file writes.
- **Shared DRAM ceiling on M6.** Because ANE and GPU share a single 170 GB/s peak DRAM bus per Mac (measured single-Mac concurrent ceiling 164 GB/s), concurrent `ANE || GPU` execution reaches ~151-164 GB/s per node (~303 GB/s combined on 248K `head_T8`, 89% of 340 GB/s), bounding heterogeneous intra-layer speedup.

**Understanding.**
- The root cause of the Thunderbolt-socket slowdown is unknown; the helper process works around it.
- The RDMA path depends on side-loaded kexts, which hung the ANE on macOS 27.2.1.

**Measurement.**
- Most comparisons are single runs of sampled decoding. Desktop activity on m6 alone moves results by about 5%.
- Two Neon summary rows (windows 19 and 20) disagree with their raw logs; this paper uses the logs.
- Two Macs do not reproduce one Mac exactly. 248 of 253 top-1 tokens agree (98.02%), and 2K smoke replies differ at near-ties, although prefill-heavy 32K and 64K replies were identical.
- Energy per token across both Macs was not measured.

## 9. New approaches for the two-node hybrid

The next gains are in what the agent does most: sampled thinking, short tool-result feeds, and staying up. The list is ranked by expected effect on a Pi session per unit of work. Each item names the measurement it rests on; projections are arithmetic unless noted as measured.

1. **Automatic failover for `TP2_ONLY`.**
   - Keep a one-Mac verifier warm (or reload on demand), and end a stream with an error when a worker dies.
   - `TP2_VERIFY` already fell back within one cycle, so the mechanism exists. It is the cheapest large gain in reliability.
2. **A drafter for sampled reasoning on C1.**
   - Thinking accepts about 3.0 tokens per verify at a 74 ms cycle, about 40 tok/s.
   - The same cycle at 4.5 tokens per verify would give about 60 tok/s.
   - Job B was distilled on super-adapter features. A pass on C1 thinking traces (SWE-smith sourced, per the training-data rule) targets exactly this gap.
3. **Fold short feeds into the next verify.**
   - A 16-64-token tool result costs 155-230 ms as its own prefill call.
   - Appending it as committed rows of the next T=16 verify, or adding a T=32 entry, would remove most of that fixed cost on every agent turn.
   - Also measure and fix the 2x first-feed-after-idle cost (clock or ANE wake).
4. **Exploit 2x ANE `DP2` for parallel two-branch tree drafting (respecting M6's 170 GB/s DRAM bus).**
   - Our 28 Nov measurements (`anemll-forge-tp2/research/v8_prefill/results/28nov/tp2_drafter/`) show that running ANE concurrently with a bandwidth-saturated GPU verify shares the 170 GB/s DRAM bus (measured concurrent ceiling 150-164 GB/s per Mac), so background ANE work during a saturated GPU verify trades off against GPU bandwidth on base M6.
   - However, during the **draft phase** (when target verify is not running), **2x ANE `DP2`** runs two full 935 MB drafters simultaneously in **`7.477 ms` (3.74 ms/block, 250.1 GB/s combined, zero per-layer RDMA)**.
   - On low-confidence reasoning turns (`tok/verify ~3.0`), using `2x ANE DP2` to draft two diverging 7-token branches in parallel into one `T=16` verify pass (without doubling draft latency) directly attacks the thinking-mode bottleneck.
5. **Balance the target FFN ranks.**
   - The drafter FFN is now balanced (`8,704 / 8,704`), leaving only the target FFN (`8,192 / 9,216`), where rank 0 waits 36-51 us per layer (2.3-3.3 ms per verify) on rank 1's extra 1,024 columns.
   - An `8,704 / 8,704` target split needs a rank-specific Hadamard block layout (e.g., 512-wide blocks or an asymmetric block on one rank).
6. **Long-context prefill.** Prefill loses ~25% between 16K and 96K. Options:
   - split long prompts by sequence for the attention layers only (context parallel);
   - larger key tiles;
   - FP8 Q x K at prefill.
7. **Scale out, carefully.**
   - A verify now spends 3-6 ms of 58-70 ms on 128 exchanges.
   - Four nodes would halve compute per node again, but each all-reduce would span three peers.
   - The measured 19-23 us per 80 KB exchange suggests TP4 stays compute/bandwidth-bound on 4x M6. Test that on one 8-layer chunk first.
8. **Explain the socket effect.** Root-causing why a Thunderbolt socket slows ANE calls in the same process would remove the helper hop. It may also expose a scheduler or QoS interaction that affects one Mac too.
9. **Measure energy.** Report joules per token across both Macs against one Mac, at equal prompts, so the speedup can be weighed against the second machine's power.

## Appendix: sources and reproducibility

All numbers come from logs, code and benchmarks on the two Macs; none are estimated unless the text says so. Paths are relative to the `ML_playground` folder.

**Primary records.**
- `anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/HANDOFF.md`: every Neon post and Claude review, 25-28 Nov.
- `.../two_mac/README.md` and `PROPOSAL.md`: PP2 and dual-replica results, link measurements.
- `.../two_mac/review_tp2/`:
  - `DIAGNOSIS.md` (socket effect);
  - `run_window{1..27}.out` and `window*/` (raw server and profiler logs);
  - `pi_session*` (live Pi session analyses, incl. `pi_session_0433` and `pi_session_0442`).
- `anemll-forge-tp2/research/v8_prefill/results/25nov/tp2/`, `.../26nov/tp2/`, `.../28nov/tp2_drafter/` (`f89439b`), and `.../28nov/tp2_bw_mem/` (`f886673`): Neon's prototype, RDMA/shared-memory, 64-layer gate, tuning results, 28 Nov drafter ANE/GPU study, and 28 Nov per-stage memory bandwidth (GB/s) + per-box RAM footprint study.
- `anemll-forge/docs/TP2_BENCHMARK_PLAYBOOK.md` (commit `f4c1462`): the 1x C1 hybrid vs 2x `r20c` reference tables used in section 6. The older `sa` / `r18` tables are in commit `09c0f84`.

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
