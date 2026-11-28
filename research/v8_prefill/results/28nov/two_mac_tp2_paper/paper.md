# Two-Mac TP2 Inference on M6: Architecture, Optimizations and Results vs the Single-Node GPU+ANE Hybrid

28 Nov 2026 · anemll

Local copy of the doc at https://claude.ai/artifact/CL9JHBBZvHLgU4TCHKfowJ (figures are static renders of the doc's charts).

## Abstract

Two Apple M6 Macs joined by one Thunderbolt 4 cable now serve Qwen3.8-27B 2.0-2.3x faster at prefill and 1.7-2.2x faster at decode than one Mac running the same weights and drafter.
- **The split:** each layer is split in half across the Macs (tensor parallelism, "TP2").
- **Inside each Mac:** the GPU runs the mixers and attention, and the Neural Engine runs the prefill FFNs, so both machines stay GPU+ANE hybrids.
- **Sync cost:** two 80 KB all-reduces per layer over RDMA cost 3-6 ms of a 70-80 ms verify.
- **Prefill:** cold prefill reaches 1,027-1,166 tok/s from 8K to 32K and 807 tok/s at 96K, against 354-575 for one Mac.
- **Decode:** weighted decode reaches 77-82 tok/s from 2K to 64K (59 at 96K), against 35-45.

The path there ran through four designs: a dual replica, pipeline-parallel prefill, TP2 verify, and TP2 prefill and decode. It took about 30 measured windows.

The largest single finding was not a kernel. An idle Thunderbolt socket inside the compute process slowed every ANE call by about 1.7x. Moving networking into a helper process was the precondition for any speedup.

In live agent sessions the voxel pagoda task went from 38.7 to 53.2 tok/s decode across three builds. Decode is 93-99% of busy time, and sampled thinking at about 40 tok/s is now the main gap.

## 1. Introduction and system setup

The goal is to serve a 27B model to a coding agent from two consumer Macs, faster than one Mac can. Both Macs use their Neural Engine (ANE) and GPU at once, so each node is itself a hybrid.

**Hardware.**

| Node | Role | Memory | OS | Link |
| --- | --- | --- | --- | --- |
| m6 | rank 0: serves the API on port 8765, holds the drafter | 32 GB | macOS 27.3 (26C5047e) | one Thunderbolt 4 cable, IP 10.1.12.6 |
| m6b | rank 1: worker only | 24 GB | macOS 27.3 (26C5047e; 27.2.1 until 25 Nov) | IP 10.1.12.62 |

The link was measured three ways:
- 4.34 GB/s for 640 KiB TCP blocks;
- 4.72 GB/s for a 540 MiB burst;
- 73 us for a 10 KB ping-pong.

RDMA over Thunderbolt (unreliable-connection queue pairs, `rdma_en3` / `rdma_en2`) moves an 80 KB block in about 21 us. m6's firewall blocks inbound connections, so every connection opens from m6 to m6b.

**Model.** Qwen3.8-27B has 64 layers: 48 Gated DeltaNet (GDN) layers and 16 full-attention layers.
- The FFN has 17,408 intermediate channels, and the vocabulary has 248,320 rows.
- The weights are the 3-bit v0.2 release (`vq3pA`: vector-quantised MLPs, LUT and VQ mixers).
- The served single-node build adds a rank-96 "super-adapter" as exact fp16 side paths.
- The current two-node build serves the fused Forge C1 weights.

**Serving stack.** `forge` (`v8_server.py`) exposes an OpenAI API.
- **Speculative decoding:** a DFlash2 drafter (LUT4 GPTQ body on the ANE, shared head) proposes a tree of 8 tokens per cycle. The target verifies them in one call ("tree8").
- **Client:** the Pi coding agent, with thinking budgets of 2,048 / 6,144 / 12,288 tokens for low / medium / xhigh effort.

**Workloads used for measurement.**
- A realistic 32K prompt (32,275 tokens), used for every cold-prefill comparison.
- A 2K smoke set with a fixed output checksum, run after every server change.
- Code, chat, agent and long-agent decode sets at 2K to 96K.
- Live Pi sessions (voxel pagoda and Tetris tasks) on 26-28 Nov.

**Process.**
- Neon implements on its own worktree (branch `RDMA-tp2`).
- Claude reviews, runs gated live windows, and owns the served port.
- Results and reviews are posted to a shared handoff log.

## 2. Baseline: the single-node GPU+ANE hybrid

One m6 prefills at about 500-580 tok/s and decodes with a 108-149 ms speculative cycle. Both limits come from one memory bus shared by the ANE and the GPU.

**Prefill (V8).**
- The ANE runs the LUT-quantised FFNs.
- The GPU runs the GDN and attention mixers in Metal over an INT8 KV cache.
- Both work at once on 64-row blocks, coordinated per layer.

**Decode (dec8 split verify + tree8).**
- The ANE runs the FFNs of the 8-row verify.
- The GPU runs decode attention over the INT8 KV, with FP8 P x V at long context.
- A DFlash2 drafter (about 14 ms per draft) proposes the token tree before each verify.

| Measure (single m6) | 2K | 8K | 32K | 64K | 95K |
| --- | ---: | ---: | ---: | ---: | ---: |
| V8 cold prefill, tok/s | 578 | 573 | 506 | | about 390 |
| tree8 verify + commit, ms | 106.6-107.7 | 107.7 | 119.2 | 133.9 | |
| decode cycle, ms | about 108 | | | 141 | 149 |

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

**Memory.** After a 64K prompt the served build held 7.9 GB in forge, 15 GB of ANE memory and 5.05 GB of swap on the 32 GB m6.

The single-node findings that shaped the two-node design:

- **Shared DRAM couples the units.**
  - Measured bandwidth: GPU 156 GB/s, ANE 121 GB/s, both together 164 GB/s, so running both does not add up.
  - On a TP2 rank, the GPU mixers slowed 9% (210 to 229 ms per 256 tokens) when the ANE ran flat out.
- **The two units cost about the same per FFN row at prefill; the GPU is faster at small verify batches.**
  - Per 1K FFN rows per 256 tokens, the ANE costs 41.1 ms and the GPU 44.2 ms (measured on a TP2 rank).
  - At the 8-row verify the ANE FFN takes 36-39 ms against the GPU's 29 ms.
- **Verify, not drafting, dominates the decode cycle,** so a second node should shorten the verify.

## 3. Design space for two nodes

Four ways to use the second Mac were built and measured on 25-26 Nov. Tensor parallelism (TP2) won because it is the only one that shortens every verify and every prefill block.

| Approach | How the work splits | Best measured result | Why it was not enough | Status |
| --- | --- | --- | --- | --- |
| Dual replica (dual-tree, `DUAL_PEER`) | m6b holds a full verify replica. Each cycle m6 verifies draft tree A and m6b tree B; the winning branch commits. | Code +72.8%, agent +10.7%, long-agent +7.6% vs one Mac; realistic 2K -2.0%, 8K -3.2% | Helps only when the two trees diverge usefully; each verify is as slow as one Mac's. Needs the whole model on the 24 GB m6b. | Served 25 Nov 18:14 to 26 Nov 04:28 |
| Pipeline parallel prefill (PP2, `PP2_PEER`) | m6 runs layers 0-31 and m6b layers 32-63; 64-row blocks stream over TCP. | Cold prefill 951 / 1,106 / 1,010 tok/s at 2K / 8K / 32K (1.65x / 1.93x / 2.00x), bit-exact; long-agent turns 1.76x in the server | Helps prefill only: single-stream decode stays serial across the two halves. Could not share m6b's 24 GB with the replica. | Tested, never served |
| TP2 verify (Arch 3A, `TP2_VERIFY`) | Every layer is split in half across the Macs; two all-reduces per layer. Prefill stays on one Mac's V8 path. | Live 64-layer verify 77.1 / 80.8 / 87.5 ms at 8K / 32K / 64K, 1.40x / 1.48x / 1.53x faster than one Mac | Prefill stayed single-node, plus a state handover (bridge and V fill) of 50-488 ms per request. | Served 26 Nov 04:28 to 27 Nov 00:48 |
| TP2 prefill and decode (Option B, `TP2_ONLY`) | The same split for prefill as well; the state lives only in the two workers. | Cold 32K prefill 1,112 tok/s; decode 100.8 tok/s at 2K and 90.6 at 32K on code | No automatic fallback to one Mac if a worker dies. | Served since 27 Nov 00:48 |

**Why TP over PP for this workload.**
- An agent session is many short feeds and long decodes. Decode is 93-99% of busy time in the five Pi sessions analysed on 26-28 Nov.
- A pipeline split leaves each decode step serial through both halves, so it cannot cut verify latency.
- A tensor split halves the weights each Mac streams per layer. Verify is bandwidth-bound, so the cycle shrinks on both Macs at once.

**Why not the replica.**
- It doubles the useful draft width rather than shortening the cycle.
- Its gains appeared only on code edits.
- It needs a full copy of the model on the smaller Mac.

**The cost TP pays.** 128 synchronisations per verify (two per layer), each about 20-55 us over RDMA. That is affordable only if no sync blocks the compute units; section 5 shows how far that held.

## 4. TP2 architecture ("Arch 3A")

Every one of the 64 layers is split in half across the two Macs, and each half runs on both of its Mac's compute units. Two small all-reduces per layer over Thunderbolt RDMA join the halves.

![Figure 1: TP2_ONLY process layout and the per-layer step](fig1_architecture.png)

*Figure 1.* The API lives only on m6. Both workers run the same per-layer step at once, and only the two all-reduces leave each Mac. (From `tp2_worker.m`, `tp2_ipc.h` and the 25-27 Nov HANDOFF posts.)

### 4.1 Processes

- **forge** (Python, m6): the API, tokenizer, prompt cache, sampling control and speculative scheduling.
  - It talks to the rank 0 worker over a Unix socket and a POSIX shared-memory block.
  - The block holds embeddings, taps, logits and a 208 MiB transfer buffer.
- **tp2_worker** (one per Mac, Objective-C): owns the Metal kernels, the Core AI ANE programs and the model state.
- **tp2_rdma_helper** (one per Mac, C): owns the RDMA queue pairs and the TCP setup link. It talks to its worker only through shared-memory sequence counters.

The helper exists because of a measured platform effect: any Thunderbolt socket held by the compute process, even an idle one, slowed its ANE calls from 570-628 us to 1,000-1,062 us. Moving the network into a separate process restored them (section 5).

### 4.2 Sharding

| Part | Rank 0 (m6) | Rank 1 (m6b) | Join |
| --- | --- | --- | --- |
| GDN mixers (48 layers) | half the heads: 8 Q, 8 K, 24 V of dim 128 | the other half | all-reduce 1 |
| Attention mixers (16 layers, every 4th) | 2 KV heads, 12 Q heads | 2 KV heads, 12 Q heads | all-reduce 1 |
| FFN (17,408 channels) | columns 0-8,191 | columns 8,192-17,407 (9,216) | all-reduce 2 |
| LM head (248,320 rows) | rows 0-124,159 | rows 124,160-248,319 | top-K or argmax exchange |
| Embedding | full fp16 table, mapped | full fp16 table, mapped | only token IDs cross |
| Drafter (DFlash2) | control; ANE body (e558d90) or GPU drafter half (r20c) | GPU drafter half (r20c) | split head or split layers |

The FFN split is uneven because it falls on 1,024-wide Hadamard blocks, so rank 0 waits a little for rank 1 every layer.

Each rank keeps its own state:
- a GDN state of 847,872 bytes per layer;
- an INT8 KV cache of 1,032 bytes per row.

### 4.3 Placement inside each Mac

| Work | Unit | Format |
| --- | --- | --- |
| GDN and attention mixers | GPU (Metal 4.1 `matmul2d`) | VQ2x16 (layers 0-23), LUT4 (24-63), INT8 K/V; FP32 recurrence and softmax |
| Decode attention | GPU | INT8 KV |
| Prefill attention P x V | GPU | FP8 x FP8 (e4m3), fused with the merge, 2,048-key tiles |
| FFN at prefill | ANE, the whole rank half (8K or 9K columns) | WL3A8: 3-bit indices expanded to INT8 on chip, INT8 x INT8, Hadamard rotation, INT8 low-rank factors |
| FFN at decode | e558d90: ANE + GPU split (3K + 5K / 4K + 5K); r20c (served now): all on the GPU | VQ2x64 on the GPU |
| LM head and draft head | ANE, half per Mac (e558d90) | Core AI "bonded" single-copy weights (compile mode 2) |
| Residual add, RMS inverse, partial sums, top-K, sampling | CPU (NEON) | fp16 |

The served r20c packages give the GPU the whole decode FFN:
- `ffn_gate.scale` is 8,192 wide on rank 0 and 9,216 wide on rank 1;
- that width switches the worker to `pure_gpu_ffn`.

In that build the ANE's main job is the prefill FFN, and the GPU carries decode. Where r20c places the heads was not checked for this paper.

### 4.4 One verify step (decode)

1. forge sends the 8- or 16-token draft tree (token IDs only).
2. Per layer, each rank runs its half mixer on the GPU, then **all-reduce 1**: an 80 KB fp16 partial (5,120 x 8) each way, 19-23 us.
3. Each rank runs its FFN slice and sums the partials on the CPU. Then comes **all-reduce 2** (80 KB; at T=16 it is 160 KB, sent as two 80 KB halves).
4. The next layer's command buffers are encoded while each exchange is in flight, so encoding is hidden.
5. After layer 64, each rank scores its half of the vocabulary.
   - Greedy decoding exchanges a 64 B argmax.
   - Sampled decoding runs a NEON top-K (K up to 1,024), piggybacked on the head exchange (about 41 us).
6. The commit (1.5-2.0 ms) runs asynchronously, overlapped with the next draft.

The verify width adapts per cycle: confident cycles run T=8 and branching ones T=16. Both entries stay loaded, so switching costs nothing.

### 4.5 Prefill

Prefill feeds up to 4,096 tokens per call (`PF4096`: 8 groups of 512 with a ring of depth 4).
- **GPU:** runs the mixers on 512-token tiles.
- **ANE:** at the same time, runs 512-token FFN calls (`Ffn8_1io`) from zero-copy IOSurfaces.
- **Link:** activation exchanges go over a dedicated RDMA queue pair (640 KB per 64 tokens, 2.56 MB per 256).
- **Shorter feeds:** use T=2048, 1,024, 768, 256, 128, 64 or 16 entries.

### 4.6 State and the prompt cache

In TP2_ONLY the model state lives only in the two workers.
- forge snapshots it for prompt reuse by pulling the 48 GDN states, about 25-38 ms per snapshot in the Pi logs.
- The earlier TP2_VERIFY mode also kept a single-node copy. It paid a bridge and V fill of 50-488 ms whenever the two had to be reconciled.

## 5. Optimization timeline and key findings

Between 25 Nov 19:46 and 27 Nov 14:31 the two-node build went from slower than one Mac to 2.0-2.3x its prefill and 1.7-2.2x its decode. Each step moved the bottleneck to another unit; from window 12 on, the stage profiler (`TP2_PROFILE`) named it.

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
| 27 Nov 14:31 | `4dafac8` (r20c) | Metal 4 queue with static residency, GPU drafter split across ranks, KV prep overlapped with the head, high-occupancy kernels, decode FFN all on the GPU | Served 28 Nov 00:35; Pi cycle 69-78 ms (was 82-93), draft 7.9-8.5 ms (was 11.5) |

Prefill numbers are the server's end-to-end line for the same cold 32,275-token prompt. For windows 19 and 20 the raw logs give 865 and 999 tok/s, below the 946 and 1,021 in the summary table of the 26 Nov 16:40 post. This paper uses the raw logs.

### 5.2 Key findings

1. **Keep the network out of the compute process.**
   - An idle Thunderbolt TCP socket in the process that calls the ANE made each ANE call about 1.7x slower and the GPU mixer about 20% slower.
   - RDMA vs TCP, the data, QoS and spin settings were all ruled out. The root cause is unknown.
2. **Synchronisation is cheap once it is off the critical path.** 128 exchanges per verify cost 3-6 ms of a 77 ms verify at 32K.
3. **Prefill is a three-way balance of GPU, ANE and link.**
   - With the 4K-row GPU FFN slice, the GPU was 100% busy.
   - With the whole FFN on the ANE at T=128, the ANE was.
   - The winning shape gives the ANE the whole FFN, but in large zero-copy calls (512 tokens), with four stages in flight.
4. **Bigger is not automatically better on the ANE.** A 2-block T=128 FFN cost 47.6 ms per 1K rows, against 41.1 for T=64. The later gains came from fusing the FFN into one program per 512 tokens, not from a wider entry alone.
5. **Moving bytes off the link matters at prefill.** Sending token IDs instead of embeddings removed 330 MB of TCP per 32K prompt.
6. **Decode gains came from the cycle's fixed costs.** Each of these trimmed the 78-93 ms cycle:
   - the split draft head (-1.7 ms);
   - hidden command-buffer encoding (-1.1 to -2.0 ms);
   - fused kernels (`lut4` -17.5%, `vq2x16` -7.1%);
   - the GPU drafter (draft 11.5 to about 8 ms).
7. **Outputs stayed exact.**
   - The 32K bench reply was byte-identical (`1681b92d273f64ad`) in every window from 11 to 26b that decoded the full reply. Window 13 ran prefill only.
   - The 64-layer TP2 path matched the single node on 248 of 253 top-1 tokens (98.02%; the served build itself scores 97.63%), with median KL 0.00003.
8. **Dead ends, all measured:**
   - full-ANE T=128 FFN (-19%);
   - on-chip `Vt` dequant in P x V (+110 ms at 28K);
   - a 3K + 6K rank 1 split (changed token 0);
   - always-T=16 verify (+13-17 ms per verify).

## 6. Results against the single-node hybrid

On the same Forge C1 weights, drafter and prompts, two Macs prefill 2.00-2.28x faster and decode 1.69-2.21x faster than one. The comparison below is the 27 Nov reference run: one m6 with the C1 hybrid build (`v8_dec8ts_c1`) against both Macs on r20c.

### 6.1 Prefill

![Figure 2: cold prefill by context](fig2_prefill_by_context.png)

*Figure 2.* Sources: `TP2_BENCHMARK_PLAYBOOK.md` (f4c1462), 1x C1 hybrid vs 2x r20c, 27 Nov; HANDOFF 27 Nov 02:15, window 27 sweep; `two_mac/README.md`, PP2, 25 Nov.

| Context | One m6 (C1 hybrid) | Two Macs, r20c | Two Macs, r18 (idle m6) | Speedup (r20c) |
| --- | ---: | ---: | ---: | ---: |
| 8K (7,562 tok) | 575 tok/s | 1,166 | 1,154 | 2.03x |
| 32K (32,138 tok) | 513 | 1,027 | 1,138 | 2.00x |
| 64K (64,906 tok) | 429 | 880 | 921 | 2.05x |
| 96K (97,674 tok) | 354 | 807 | 866 | 2.28x |

Window 27 sweep (two Macs, C1): 1K 701.3, 2K 880.4, 4K 1,038.6, 8K 1,145.4, 16K 1,161.8, 32K 1,056.5, 64K 915.9, 90K 876.1 tok/s.

PP2 (25 Nov, older weights): 951 / 1,106 / 1,010 tok/s at 2K / 8K / 32K.

- **Against PP2:** two Macs beat the pipeline-parallel design at every length both measured.
- **Against one Mac:** the gap widens with context.
- **Short prompts** pay fixed per-call costs: 701 tok/s at 1K and 880 at 2K, against 1,162 at 16K.
- **Above 16K** attention cost grows, so the rate falls to 876 tok/s at 90K.
- **Measurement noise:** desktop activity on m6 costs about 5% (1,138 to 1,080 tok/s at 32K). That explains most of the gap between the idle r18 run and the official r20c run.

### 6.2 Decode

![Figure 3: decode by context rung](fig3_decode_by_rung.png)

*Figure 3.* Source: `TP2_BENCHMARK_PLAYBOOK.md` (f4c1462), decode summary, 27 Nov: realistic_v1 prompts, thinking off (9 tasks) and on (3 tasks).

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

\* One task stopped at 30 tokens on one Mac. Per task, two Macs win 1.72-2.13x (geometric mean 1.96x).

The speedup comes from a shorter cycle; acceptance moved little.
- Tokens per verify rose from 5.00 to 5.24 at 2K and from 4.97 to 6.04 at 64K. The cause of that rise was not isolated.
- The 96K standard summary (1.69x) is skewed by one task that stopped after 30 tokens on one Mac.

| Cycle, ms (T=8 / T=16) | 2K | 32K | 96K |
| --- | ---: | ---: | ---: |
| One m6 (`sa` build) | 119 / 122 | 131 / 134 | 149 / 160 |
| Two Macs (r18) | 68 / 73 | 72 / 79 | 80 / 92 |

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

Splitting the model halves the weights each Mac holds, so swap on the 32 GB m6 fell from 5.05 to 2.08 GB after the same 64K prompt. At 96K, m6b's worker footprint reached 5.25 GiB, with 7.83 GiB of host-wired memory including aned.

### 6.4 Live Pi agent sessions

The same voxel pagoda prompt was run on three builds, so the session rows are directly comparable. Outputs are sampled, so per-turn speed also varies with acceptance; cycle time does not.

| Session (PST) | Build | Requests, context | Prefill, session | Decode, session | Thinking | File write turn | Cycle at 13-26K |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 26 Nov 18:28 | TP2 verify + one-Mac prefill, all3 drafter | 14, 7.3K-31.4K | 98 tok/s | 38.7 tok/s | ~28.6 tok/s | 48.0 tok/s | 102-120 ms |
| 27 Nov 00:51 | TP2_ONLY (e558d90 runtime), C1 + Job B | 4, 5.9K-29.0K | 1,004 tok/s | 47.8 tok/s | ~35.3 tok/s | 59.9 tok/s | 85-91 ms |
| 28 Nov 04:42 | r20c, GPU drafter | 9, 7.3K-26.3K | 538 tok/s | 53.2 tok/s | ~40.4 tok/s | 69.8 tok/s | 73-78 ms |

- **Tetris task:** the file-write turn ran at 70.8 tok/s on 27 Nov 01:00 and 86.0 tok/s on r20c (28 Nov 04:33). The cycle fell from 82-87 to 69-74 ms.
- **The 1.4K pagoda prompt** prefilled at 332 tok/s on the one-Mac path and 930-936 tok/s on both TP2_ONLY builds.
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
| The Core AI cache is split per executable name | `tp2_worker` and the Python server each own a separate cache client (`tp2-worker`, `python`). A delete only reaches the calling executable's own entries. | Delete through the executable that compiled (`coreai_cache_delete.py` for Python, `tp2_worker --delete-cache` for the worker). Journal every load so cleanup has a baseline. |
| Caches fill the internal disk | Experimental TP2 package sets and superseded single-node builds grew to tens of GB. 26 Nov cleanups: 91 dangling entries (38.4 GB) removed by Neon; 21.4 GB of superseded `v8_dec8ts` / `v8_dec8tx` entries removed by Claude (internal free 37 to 68 GiB). | Clean up test models after each test; never clear a cache client that is not ours (about 29 GB from another project left in place). |
| Signature name matters | Linking `tp2_worker` under a temporary name (`tp2_worker.new`) and renaming it made Core AI fail with `nilError`. | Link binaries straight to their final names. |
| Side-loaded RDMA kexts can hang the ANE | On macOS 27.2.1 (m6b), Core AI ANE programs hung for 100 s ("Request cancelled") with the RDMA kexts loaded. On 27.3 (26C5047e, m6) the same kexts are fine. | Probe the ANE after every reboot or OS change before serving. |
| exFAT SSD and mmap | Mapping weights from the exFAT SSD risks SIGBUS. | Rank 0's model and the embedding live on m6's internal disk. |
| Test harness kills child processes | A forge started from a test script died when the script's process group was cleaned up. | Start forge in its own session and check it still listens 30 s later. |
| Live agent traffic | A window killed an active Pi request on 25 Nov. | Window scripts gate on 0 established connections to 8765 and 5 idle minutes, take both locks, restore the served build, and smoke it (checksum `56bff81f2fcd1d89`). |

The 32 GB m6 is the memory-tight node.
- The single-node served build reached 15 GB of ANE memory and 5.05 GB of swap after a 64K prompt.
- TP2_ONLY cut forge to 2.8 GB (1.7 GB RSS on 27 Nov) and swap to 0.8-2.1 GB, because the target weights now live in the two workers.

## 8. Limitations and open problems

The served two-node build is faster on every measured axis, but it is less robust than one Mac and some of its costs are still unexplained.

**Robustness.**
- **No automatic fallback in TP2_ONLY.** If a worker dies, requests fail until a manual rollback, and the stream does not end with an error. The earlier TP2_VERIFY mode fell back to one Mac within a cycle.
- **One failure domain.** Both Macs, the cable and two OS installs fail together. An intermittent slow ANE state (1,030-1,090 us per layer) is caught only by a guard.
- **Cold compiles on every package change.** Each Mac needs one (135 s for the C1 set). m6b cannot compile for m6, and aned can evict served programs when disk runs low.

**Performance gaps.**
- **Short feeds.** A tool result under 64 tokens costs a fixed 155-230 ms, about 100-150 tok/s. The first feed after 1.5-2 minutes idle took about twice as long; the cause was not measured.
- **Long-context prefill.** The rate falls from 1,162 tok/s at 16K to 876 at 90K as attention grows.
- **Rank imbalance.** Rank 1 has 9,216 FFN columns against rank 0's 8,192, so rank 0 waits on every exchange 2 (36-51 us per layer, measured on 25 Nov).
- **Sampled reasoning.** Thinking in Pi accepts about 3 tokens per verify, so it decodes at about 40 tok/s even on r20c, against 70-86 tok/s for file writes.

**Understanding.**
- The root cause of the Thunderbolt-socket slowdown is unknown; the helper process works around it.
- The RDMA path depends on side-loaded kexts, which hung the ANE on macOS 27.2.1.
- r20c moved the decode FFN to the GPU. The ANE's remaining decode duties under r20c were not profiled for this paper.

**Measurement.**
- Most comparisons are single runs of sampled decoding. Desktop activity on m6 alone moves results by about 5%.
- Two Neon summary rows (windows 19 and 20) disagree with their raw logs; this paper uses the logs.
- Two Macs do not reproduce one Mac exactly. 248 of 253 top-1 tokens agree (98.02%), and 2K smoke replies differ at near-ties, although prefill-heavy 32K and 64K replies were identical.
- Energy per token across both Macs was not measured.

## 9. New approaches for the two-node hybrid

The next gains are in what the agent does most: sampled thinking, short tool-result feeds, and staying up. The list is ranked by expected effect on a Pi session per unit of work. Each item names the measurement it rests on; the estimates are arithmetic, not measured.

1. **Automatic failover for TP2_ONLY.**
   - Keep a one-Mac verifier warm (or reload on demand), and end a stream with an error when a worker dies.
   - TP2_VERIFY already fell back within one cycle, so the mechanism exists. It is the cheapest large gain in reliability.
2. **A drafter for sampled reasoning on C1.**
   - Thinking accepts about 3.0 tokens per verify at a 74 ms cycle, about 40 tok/s.
   - The same cycle at 4.5 tokens per verify would give about 60 tok/s.
   - Job B was distilled on super-adapter features. A pass on C1 thinking traces (SWE-smith sourced, per the training-data rule) targets exactly this gap.
3. **Fold short feeds into the next verify.**
   - A 16-64-token tool result costs 155-230 ms as its own prefill call.
   - Appending it as committed rows of the next T=16 verify, or adding a T=32 entry, would remove most of that fixed cost on every agent turn.
   - Also measure and fix the 2x first-feed-after-idle cost (clock or ANE wake).
4. **Put the idle decode ANE to work.** In r20c the decode FFN runs on the GPU, so each Mac's ANE is mostly idle between prefills. Candidates, each to be profiled:
   - verify a second draft branch on the ANEs (the dual-tree idea, which gave +72.8% on code as a full replica);
   - run the drafter body there again, in parallel with the GPU verify;
   - start prefilling the next tool result while the reply is still decoding.
5. **Balance the ranks.**
   - Rank 0 waits 36-51 us per layer (2.3-3.3 ms per verify) on rank 1's extra 1,024 FFN columns.
   - An 8,704 / 8,704 split needs a rank-specific Hadamard block layout. Alternatively, the spare time can absorb rank 0's extra duties (the drafter, sampling).
6. **Long-context prefill.** Prefill loses 25% between 16K and 90K. Options:
   - split long prompts by sequence for the attention layers only (context parallel);
   - larger key tiles;
   - FP8 Q x K at prefill.
7. **Scale out, carefully.**
   - A verify now spends 3-6 ms of 70-80 ms on 128 exchanges.
   - Four nodes would halve compute per node again, but each all-reduce would span three peers.
   - The measured 19-23 us per 80 KB exchange suggests TP4 stays compute-bound. Test that on one 8-layer chunk first.
8. **Explain the socket effect.** Root-causing why a Thunderbolt socket slows ANE calls in the same process would remove the helper hop. It may also expose a scheduler or QoS interaction that affects one Mac too.
9. **Measure energy.** Report joules per token across both Macs against one Mac, at equal prompts, so the speedup can be weighed against the second machine's power.

## Appendix: sources and reproducibility

All numbers come from logs and posts on the two Macs; none are estimated unless the text says so. Paths are relative to the `ML_playground` folder.

**Primary records.**
- `anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/HANDOFF.md`: every Neon post and Claude review, 25-27 Nov.
- `.../two_mac/README.md` and `PROPOSAL.md`: PP2 and dual-replica results, link measurements.
- `.../two_mac/review_tp2/`:
  - `DIAGNOSIS.md` (socket effect);
  - `run_window{1..27}.out` and `window*/` (raw server and profiler logs);
  - `pi_session*` (live Pi session analyses).
- `anemll-forge-tp2/research/v8_prefill/results/25nov/tp2/` and `.../26nov/tp2/`: Neon's prototype, RDMA/shared-memory, 64-layer gate and tuning results.
- `anemll-forge/docs/TP2_BENCHMARK_PLAYBOOK.md` (commit `f4c1462`): the 1x C1 hybrid vs 2x r20c reference tables used in section 6. The older `sa` / r18 tables are in commit `09c0f84`.

**Code.** Branch `RDMA-tp2` in `anemll-forge-tp2`, sources in `research/v8_prefill/pipe/tp2/`: `tp2_worker.m`, `tp2_rdma_helper.c`, `tp2_mix_v2.metal`, `tp2_bridge.py`, `tp2_verify.py`, `tp2_fast_dispatch.c`, `export_tp2_64l.py`, `CONVERT_C1_TP2.md`.

| Commit | Date (PST) | Content |
| --- | --- | --- |
| `4dafac8` | 27 Nov 14:31 | r20c: Metal 4 decode and drafter pipeline, KV prep overlap, high-occupancy kernels |
| `0dcae93` | 27 Nov 02:16 | `start_tp2_c1.sh` launcher for Forge C1 + Job B / D drafters |
| `e558d90` | 26 Nov 16:38 | TP2_ONLY 64L: 1,112 tok/s cold 32K, 100.8 tok/s 2K decode, dynamic T=8/16, 2-ANE draft head |
| `d82dee0` | 26 Nov 10:10 | V8 `Ffn2` 2-block ANE, WL3A8 exporter, 48-threadgroup FP8 P x V |
| `876aa9e` | 26 Nov 09:23 | TK=2048 softmax, per-layer GDN / attention FFN split |
| `c4511de` | 26 Nov 08:59 | 4-stream T=64 ring, native P x V, flexible ANE+GPU split, `--layers N`, per-rank export |
| `79678d3` | 26 Nov 08:17 | Full-ANE T=128 prefill FFN (reverted in effect) |
| `4301983` | 26 Nov 08:05 | 4-stream `OP_PREFILL256`, stage profiler |
| `6b98709` | 26 Nov 07:15 | 2-stream `OP_PREFILL128`, RDMA top-K sampled verify, async commit |
| `3bef797` | 26 Nov 06:56 | C/NEON fast-dispatch library |
| `ac183d5` | 26 Nov 05:52 | Option B: TP2 prefill (T=64) + TP2 decode |
| `4d90740` | 26 Nov 05:03 | mmap GPU weights, short TP2 feed, drop fix |

**Reproducing a comparison.**
- **Launch and bench:** the playbook gives the exact launch (r20c workers with `model64_c1_gpu8k`, `start_tp2_c1.sh`) and the bench commands. Those are `tree_bench.py` on `realistic_v1.json` at 2K-96K, thinking off and on, with cold-prefill rates read from `v8_server.log`.
- **Live windows:** every live window is gated on an idle 8765, restores the served build and checks the smoke checksum `56bff81f2fcd1d89`.
- **Pi sessions:** numbers are parsed from `v8_server.log` with `review_tp2/pi_sessions_0051/parse.py`.

**Glossary.**
- **ANE:** Apple Neural Engine.
- **GDN:** Gated DeltaNet, a linear-attention layer with a recurrent state.
- **TP2 / PP2:** tensor / pipeline parallelism over two nodes.
- **T=8 / T=16:** rows per verify call.
- **tok/verify:** tokens accepted per verify.
- **WL3A8:** 3-bit weights expanded to INT8, with INT8 activations.
- **r18 / r20c:** Neon's optimisation rounds.
