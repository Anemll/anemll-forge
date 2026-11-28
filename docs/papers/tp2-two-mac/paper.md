# Two-Mac TP2 Inference on M6: Architecture, Optimizations and Results vs the Single-Node GPU+ANE Hybrid

28 Nov 2026 · anemll

Local copy of the doc at https://claude.ai/artifact/CL9JHBBZvHLgU4TCHKfowJ; figures are renders of the doc's figures. Build names, commits, file paths, kernel names and checksums are collected in the appendices.

## Abstract

We split a 27-billion-parameter coding model (Qwen3.8-27B, in our quantized Forge C1 build) across two Apple M6 Mac minis joined by one Thunderbolt 4 cable, and compare it with the same model running on one Mac. Each Mac has a 12-core GPU, a dual 16-core Neural Engine (ANE) and 170 GB/s of memory bandwidth. Each Mac holds a shard of every layer of the model (tensor parallelism, "TP2"): half of the attention heads and 47% or 53% of the feed-forward channels, so each Mac reads roughly half of the layer weights on every step; the embedding table is copied on both. The two shards meet twice per layer; for an 8-token verify each meeting is an 80 KiB exchange in each direction over RDMA, taking about 20 microseconds.

Inside each Mac the GPU and the ANE share the work. While reading a prompt (prefill), the GPU runs the attention part of each layer as the ANE runs the feed-forward part, in a pipeline. While generating (decode), the GPU runs the layers and a small draft model that proposes several tokens at a time, and the ANE computes the scores over the 248K-token vocabulary.

With the same weights, draft model and prompts, two Macs read prompts 2.0-2.3x faster than one (807-1,166 against 354-575 tokens per second, from 8K to 96K tokens of context) and generate 1.8-2.2x faster from 2K to 64K (77-82 against 35-45 tokens per second). At 96K the decode gain is 1.69x token-weighted and 1.96x per task; the two differ because one prose task stopped after 30 tokens on one Mac. The fastest task, HumanEval 1 at 8K, generates 117.6 tokens per second on two Macs against 55.8 on one. Each Mac uses 13-16 GiB of memory at 96K of context, and we estimate that two 24 GB Macs are enough.

Two platform findings shaped the design. An idle network connection over Thunderbolt, held by the process that runs the model, slowed every ANE call by about 1.7x; moving all networking into a separate helper process removed the slowdown. And because the GPU and the ANE share one memory bus, running both at once does not double the bandwidth, so each task goes to the unit that finishes it soonest. In live coding-agent sessions, turns that write files reach 70-86 tokens per second, while sampled reasoning, at about 40 tokens per second, is now the main gap.

## 1. Introduction and system setup

The goal is to serve a 27B coding model from two consumer Macs faster than one Mac can, using the [ANEMLL Forge](https://github.com/Anemll/anemll-forge) GPU+ANE hybrid runtime on each Mac.

**Hardware.** Two Apple M6 Mac minis: Mac 1 has 32 GB of memory and also runs the API server; Mac 2 has 24 GB and runs only a worker. Each M6 has a 12-core GPU, a dual 16-core Neural Engine (two 16-core ANE devices, scheduled by Core AI; we make no claims about how work is spread across them) and 170 GB/s of rated memory bandwidth in these memory configurations ([Apple Mac mini specifications](https://www.apple.com/mac-mini/specs/)). The pair has 340 GB/s of rated bandwidth in total. The most we measured on one Mac, with the GPU and ANE streaming together, was 164 GB/s. Both Macs run macOS 27.3.

**Link.** One Thunderbolt 4 cable joins the Macs. It carries 4.3-4.7 GB/s over TCP and completes a 10 KiB round trip in 73 µs. Over RDMA, an 80 KiB block crosses in each direction in 19-23 µs.

> **Transport caveat.** Apple documents RDMA over Thunderbolt only for Macs with Thunderbolt 5, from macOS 26.2 onward ([TN3205](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt)). Our Macs use Thunderbolt 4 with side-loaded RDMA drivers from our public fork of Zhaofeng Li's tb4-rdma-enabler ([tested revision](https://github.com/Anemll/tb4-rdma-enabler/tree/be00b1a206daf846893e8f00d252b82a99a16baf), Appendix A). Installing them lowers macOS system protections: Reduced Security with user-managed kernel extensions, and System Integrity Protection with kext signing and filesystem protections turned off; the fork's README lists every step. With them loaded, Neural Engine calls hung for 100 s on macOS 27.2, 27.2.1 and a 27.3 beta build. All benchmarks reported here ran on macOS 27.3 build 26C5047e, where no hang occurred during the 25-28 Nov tests.

**Model.** [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) has 64 layers: 48 Gated DeltaNet layers (a linear-attention layer with a recurrent state) and 16 full-attention layers, one in every four. Its hidden size is 5,120, its feed-forward size 17,408 and its vocabulary 248,320 tokens. We serve our Forge C1 build: the base model merged with a coding adapter and quantized, with 3-bit feed-forward layers and an 8-bit attention cache (formats in Appendix A). A 5-layer draft model proposes tokens for speculative decoding. The one-Mac and two-Mac setups use the same weights, draft model and tokenizer. The two-Mac model package is public on [Hugging Face](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-TP2-C1).

**Serving.** An API server exposes an OpenAI-compatible endpoint. Decoding is speculative: the draft model proposes a block of 7 tokens, or a small tree of candidates, in one pass ([DFlash 2](https://inco.ai/blog/dflash2/)), and the full model checks all of them in one verify call of 8 or 16 tokens ([SpecInfer](https://arxiv.org/abs/2305.09781)). The client in live tests is the Pi coding agent.

**Workloads.**
- **Benchmark set** (Appendix B): cold prefill of 7,562-, 32,138-, 64,906- and 97,674-token prompts, and decode at five context lengths (2K, 8K, 32K, 64K, 96K) on 9 tasks with thinking off (320 output tokens) and 3 tasks with thinking on (512 tokens, 2K-32K). The 2K rung uses short prompts (33-279 tokens); longer rungs share a cached context prefix.
- **Tuning prompt:** one cold 32,275-token prompt, used to track prefill across the 26 Nov iterations (section 7.1) on an earlier build of the weights.
- **Smoke test:** short temperature-0 tasks with output checksums, run after every server change.
- **Live sessions:** Pi coding-agent sessions on 26-28 Nov.

## 2. Baseline: one Mac with GPU and ANE

On one Mac the same model prefills at 354-575 tokens per second (tok/s; 96K down to 8K of context) and decodes with a 116-169 ms speculative cycle. Both limits come from one 170 GB/s memory bus shared by the ANE and the GPU.

- **Prefill:** the ANE runs the feed-forward layers while the GPU runs the attention and DeltaNet layers over the 8-bit cache; both work at once on 64-token blocks.
- **Decode:** the ANE runs the feed-forward layers of each 8-token verify and the vocabulary scoring; the GPU runs attention over the cache. The draft model takes 12.6-14.8 ms per draft, including its own vocabulary scoring.

*Table 1.* One-Mac baseline, 27 Nov. Decode speeds are token-weighted over the task set.

| Measure | 2K | 8K | 32K | 64K | 96K |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold prefill, tok/s | - | 575 | 513 | 429 | 354 |
| Verify, ms | 101.5-105.6 | 100.4-108.4 | 112.0-118.0 | 127.3-134.7 | 144.1-152.9 |
| Decode cycle, ms | 116-122 | 114-126 | 126-133 | 141-150 | 159-169 |
| Decode, thinking off, tok/s | 42.44 | 45.06 | 43.83 | 34.85 | 35.18 |
| Decode, thinking on, tok/s | 41.10 | 36.37 | 31.38 | - | - |

Short follow-up prompts after 27-30K of context reach only about 83-150 tok/s, because small feeds pay fixed per-call costs. At 96K the one-Mac setup uses about 15-17 GiB on the 32 GB Mac: 10.17 GiB of model files, about 1.0 GiB of draft model, and a server process of 3.36 GiB after load and 4.2-4.5 GiB while active. The whole attention cache sits on one machine.

Three single-Mac findings shaped the two-Mac design:
- **The shared memory bus couples the units.** On one Mac we measured 156 GB/s for the GPU alone, 121 GB/s for the ANE alone and 164 GB/s for both at once; streaming real model weights, 148, 140 and 151 GB/s. Running both units together does not double bandwidth. On a two-Mac worker, GPU attention slowed 9% (210 to 229 ms per 256 tokens) while the ANE ran flat out.
- **Per feed-forward row the units cost about the same at prefill** (ANE 41.1 ms, GPU 44.2 ms per 1K rows per 256 tokens), **but the GPU is faster at an 8-token verify** (29 ms against 36-39 ms on the ANE), and faster still after later kernel work.
- **Verify, not drafting, dominates the decode cycle,** so a second Mac must shorten every verify.

## 3. Design space for two Macs

We built and measured four ways to use the second Mac on 25-26 Nov. Tensor parallelism won because it is the only design that halves memory traffic on every verify and every prefill block.

*Table 2.* Two-Mac designs. Names map to builds in Appendix A.

| Design | How the work splits | Best measured result | Limitation | Status |
| --- | --- | --- | --- | --- |
| Dual replica | Each Mac holds the whole model and verifies a different draft tree; the better branch commits. | Code +72.8%, agent +10.7%, long agent +7.6% vs one Mac; realistic benchmark -2.0% at 2K and -3.2% at 8K | Each verify is as slow as one Mac's; helps only when the trees diverge usefully; needs the whole model on the 24 GB Mac | Served 25 Nov 18:14 to 26 Nov 04:28 |
| Pipeline split | Mac 1 runs layers 0-31 and Mac 2 layers 32-63; blocks stream over TCP. | Cold prefill 951 / 1,106 / 1,010 tok/s at 2K / 8K / 32K (1.65 / 1.93 / 2.00x), bit-exact | Decode stays serial through both halves | Tested, never served |
| Tensor split, decode only | Every layer is split in half across the Macs; prefill stays on one Mac. | Verify 77.1 / 80.8 / 87.5 ms at 8K / 32K / 64K (1.40 / 1.48 / 1.53x faster) | One-Mac prefill, plus a 50-488 ms state handover per request | Served 26 Nov 04:28 to 27 Nov 00:48 |
| Tensor split, prefill and decode | The same split for prefill too; the state lives only on the two workers. | Cold 32K prefill 1,112-1,138 tok/s; decode 76.8-81.9 tok/s, up to 118 on code | No automatic fallback to one Mac | Served since 27 Nov 00:48 |

**Why a tensor split rather than a pipeline split.** An agent session is many short feeds and long generations; decode was 93-99% of busy time in the five Pi sessions we analysed. A pipeline split leaves each decode step serial through both halves, so it cannot cut verify time. A tensor split halves the weights each Mac reads per layer, and since verify is bound by memory bandwidth, the cycle shrinks on both Macs at once.

**Why not the replica.** It doubles the useful draft width rather than shortening the cycle, its gains appeared only on code edits, and it needs a full copy of the model on the smaller Mac.

**The cost of the tensor split.** Every verify needs 128 synchronizations (two per layer), each an 80 KiB exchange in each direction taking 19-23 µs. In the served build, each Mac spends 3.05-5.95 ms per verify waiting on them in total (Appendix C defines the timer). That is affordable only if no exchange stalls the compute units; sections 6 and 7 show how far that held.

## 4. Architecture

Following Megatron-LM ([Shoeybi et al., 2019](https://arxiv.org/abs/1909.08053)), every one of the 64 layers is split in half across the two Macs: the input projections are split by columns and the output projections by rows, so each Mac computes a partial result that one all-reduce completes. Each Mac uses both its GPU and its ANE. Two all-reduces per layer join the halves.

![Figure 1: process layout and one layer at prefill and at decode](fig1_architecture.png)

*Figure 1.* Process layout and one layer at prefill and at decode, as served on 28 Nov. At prefill (upper row), the GPU's attention halves overlap the ANE's feed-forward halves across a 4-stage pipeline of 512-token tiles, and each all-reduce moves 2 x 2.5 MiB in each direction. At decode (lower row), the GPU runs both halves of each layer, and each all-reduce moves 80 KiB in each direction for an 8-token verify (160 KiB for 16 tokens). After the last layer both ANEs score the vocabulary while the GPUs prepare the draft model's inputs.

### 4.1 Processes

- **API server** (Python, Mac 1): the API, tokenizer, prompt cache, sampling and speculation control. It reaches the local worker through a Unix socket and a shared-memory block that holds embeddings, logits and a 208 MiB transfer buffer.
- **Model worker** (one per Mac, Objective-C): runs the Metal 4 GPU kernels and the Core AI ANE programs, and holds the model state (DeltaNet states, the 8-bit attention cache and the draft model's cache).
- **Network helper** (one per Mac, C): owns the RDMA connections and the TCP setup link, and talks to its worker only through shared-memory counters.

The helper exists because of a measured platform effect: any Thunderbolt socket held by the compute process, even an idle one, slowed its ANE calls by about 1.7x (section 6).

### 4.2 How the model is split

*Table 3.* Split of each part of the model.

| Part | Mac 1 | Mac 2 | Joined by |
| --- | --- | --- | --- |
| DeltaNet layers (48) | half the heads: 8 query, 8 key, 24 value | the other half | all-reduce 1 |
| Full-attention layers (16) | 2 key-value heads, 12 query heads | 2 key-value heads, 12 query heads | all-reduce 1 |
| Feed-forward (17,408 channels) | 8,192 channels | 9,216 channels | all-reduce 2 |
| Vocabulary scoring (248,320 rows) | 124,160 rows | 124,160 rows | exchange of top candidates |
| Embedding | full table | full table | only token IDs cross |
| Draft model (5 layers) | 16 query / 4 key-value heads; 8,704 channels on each Mac (8,192 / 9,216 before 28 Nov) | the same | 10 all-reduces; scoring on both ANEs |

The target feed-forward split is uneven because its online Hadamard rotation works on 1,024-wide blocks. The draft model has no rotation, so on 28 Nov its feed-forward was rebalanced to 8,704 channels on each Mac. Each Mac keeps its own state: 847,872 bytes of DeltaNet state per layer and 1,032 bytes of 8-bit attention cache per token per attention layer.

### 4.3 Work placement and effective bandwidth

We report effective bandwidth: bytes read divided by the measured time of a stage, compared with the pair's 340 GB/s rated total. Byte counts, timing boundaries and kernel names are in Appendix C.

*Table 4.* Where each part of the work runs in the served build, for an 8-token verify unless noted.

| Work | Unit | Weight format | Effective bandwidth, both Macs (% of 340 GB/s) |
| --- | --- | --- | --- |
| Attention and DeltaNet layers | GPU | vector-quantized and 4-bit lookup-table weights, 8-bit cache | 280.8 GB/s at 2K (82.6%), 265.1 GB/s at 32K (78.0%) |
| Decode attention over the cache | GPU | 8-bit cache | adds 0.18 ms per 1K tokens of context |
| Prefill attention | GPU | 8-bit floating-point products | compute-bound; sets the pace above about 12K |
| Feed-forward, prefill | ANE | 3-bit weights expanded to 8-bit on chip | compute-bound; Mac 2 is 99.4% busy up to 8K |
| Feed-forward, decode | GPU | 3-bit vector-quantized | 217.5 GB/s (64.0%) |
| Vocabulary scoring | ANE | 4-bit lookup table | 280.2 GB/s alone (82.4%), 211.2 GB/s live |
| Draft model | GPU | 4-bit lookup table and 8-bit | 197.7 GB/s (58.2%) at 2K, counting weights only |
| Residual add, normalization, top candidates | CPU | 16-bit | 0.30-0.40 ms per verify |

*Table 5.* Effective decode bandwidth, one Mac against two. The verify rows compare the same 8K prompt (mean over that request's 8-token verifies). The bandwidth ratio (1.93x) exceeds the time ratio (1.70x) because the two setups store their weights differently and read different totals per verify: 11.81 GB on one Mac, 13.43 GB across two Macs (Appendix C). Draft bytes are weights and scoring at 2K, plus the 42 MB draft cache at 32K.

| Stage | One Mac | Two Macs | Ratio |
| --- | ---: | ---: | ---: |
| Verify time at 8K | 101.8 ms | 59.8 ms | 1.70x faster |
| Full verify (weights, cache, exchanges, scoring) | about 116 GB/s at 8K (101.8 ms) | 224.5 GB/s at 8K, 220.1 GB/s at 32K (59.8 / 64.7 ms) | 1.93x at 8K |
| Full draft (model, cache, scoring) | about 115 GB/s (13.6 ms) | 201.7 GB/s at 2K, 201.1 GB/s at 32K (7.78 / 8.01 ms) | 1.75x |
| Vocabulary scoring alone | 140.1 GB/s (one ANE) | 280.2 GB/s (two ANEs); 302.9 GB/s (ANE and GPU on each Mac) | 2.00x / 2.16x |
| 64-layer pass, 2K | - | 245.5 GB/s counting GPU time only; 224.9 GB/s including exchanges (51.1 / 55.8 ms) | - |

Two runtime mechanisms hold these rates:
1. **GPU clock keep-alive.** A tiny GPU job keeps the GPU at full clock through the 128 short pauses for exchanges during decode, and stops after 2 s of idle.
2. **GPU work behind ANE scoring.** Both the verify and the draft end with a 2.3-3.0 ms vocabulary scoring on both ANEs. Behind the verify's scoring, the GPU prepares the draft model's inputs and caches; behind the draft's scoring, the GPU commits the verified state.

### 4.4 One decode step

1. The API server sends the 8- or 16-token draft as token IDs; each Mac looks up the embeddings itself.
2. For each layer, each Mac runs its attention half on the GPU, writes the result straight into the send buffer, and runs all-reduce 1 (80 KiB in each direction, 19-23 µs). The CPU then adds the residual and computes the next normalization.
3. Each Mac runs its feed-forward half on the GPU, writes straight into the send buffer and runs all-reduce 2.
4. The next layer's GPU commands are encoded while each exchange is in flight, so encoding costs no time.
5. After layer 63, each Mac's ANEs score its half of the vocabulary while its GPU prepares the draft model's keys and values. Greedy decoding exchanges 64-128 bytes of best tokens; sampled decoding exchanges up to 1,024 top candidates in about 41 µs.
6. At the next draft, the commit of the 64-layer state runs on the GPU behind the draft model's own vocabulary scoring.

The verify width adapts per cycle: 8 tokens for confident chains, 16 for branching trees. Both sizes stay loaded, so switching costs nothing.

### 4.5 Prefill

Prefill feeds up to 4,096 tokens per call, as eight 512-token tiles in a ring four deep. The GPU runs the attention layers on one tile while the ANE runs the feed-forward layers on another, reading from shared memory without copies. Exchanges use their own RDMA connection and carry 640 KiB per 64 tokens in each direction (2.5 MiB per 256). Shorter feeds use 16- to 2,048-token entries.

### 4.6 State and the prompt cache

The model state lives only on the two workers. For prompt reuse, the API server snapshots it by pulling the 48 DeltaNet states, which took 25-38 ms per snapshot in the Pi sessions. The earlier decode-only design also kept a one-Mac copy and paid 50-488 ms whenever the two had to be reconciled.

### 4.7 Memory per Mac

We measured memory at 96K of context on the tested 32 GB + 24 GB pair, right after a 32K prefill and decode (per-component detail and tools in Appendix D). Two large pools do not show up in a process's own size: model weights held by the ANE, which are wired in memory, and GPU weights mapped from files, which must stay in the page cache to avoid reading them from disk during decode.

*Table 6.* Memory per Mac at 96K of context.

| Component | Mac 1 (32 GB) | Mac 2 (24 GB) |
| --- | ---: | ---: |
| Worker process (2.26 GiB attention cache, scratch, buffers) | 3.09 GiB | 2.88 GiB |
| ANE weights (prefill feed-forward, vocabulary scoring) | 3.36 GiB | 3.73 GiB |
| GPU weights in the page cache (layers, draft model) | 6.12 GiB | 6.49 GiB |
| Network helper | 0.02 GiB | 0.02 GiB |
| API server | 2.66-3.25 GiB | - |
| **Total** | **15.3-15.9 GiB** | **13.1 GiB** |
| Model files on disk | 11.70 GiB | 12.41 GiB |

Totals exclude macOS's own wired memory (about 2.7 GiB on Mac 1 and 2.3 GiB on Mac 2). Each Mac holds more than half of the one-Mac total for three reasons:
- it keeps two copies of its feed-forward half, one for GPU decode and one for ANE prefill (2.9-3.3 GiB each);
- it keeps an extra 0.75 GiB value cache in 8-bit floating point, which speeds up prefill;
- on Mac 1, the API server still loads the unused one-Mac draft model (0.90-1.49 GiB), which can be removed.

**Estimate for two 24 GB Macs at 96K (not tested on Mac 1).** Mac 2 already runs on 24 GB with about 8.6 GiB free. Mac 1's worker is 0.5 GiB smaller than Mac 2's, so adding its measured API server and macOS baseline gives:

*Table 7.* Memory budget for a 24 GB Mac at 96K of context, GiB.

| Mac | Worker + helper | API server | macOS | Total | Free of 24 | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Mac 2 | 13.1 | 0 | about 2.3 | about 15.4 | about 8.6 | Measured |
| Mac 1, as launched | 12.6 | 2.7-3.3 | about 2.7 | 18.0-18.6 | 5.4-6.0 | Estimate |
| Mac 1, unused draft model removed | 12.6 | about 1.8 | about 2.7 | about 17.1 | about 6.9 | Estimate |

Heavy desktop apps next to a large prompt cache could still push macOS to evict the 6.1 GiB of mapped GPU weights. Two 16 GB Macs are too tight at 96K: a worker alone needs about 15.4 GiB with macOS, unless the maximum context drops (16K-32K frees 1.5-1.9 GiB of the 2.26 GiB cache).

## 5. Results against one Mac

With the same weights, draft model and prompts, two Macs prefill 2.00-2.28x faster from 8K to 96K and decode 1.69-2.21x faster token-weighted from 2K to 96K (1.81-2.21x at 2K-64K; at 96K 1.69x token-weighted and 1.96x per-task geometric mean). The comparison below is the 27 Nov reference run: one m6 running the one-Mac hybrid against both Macs on the 27 Nov two-Mac build, on the 32 GB + 24 GB pair (build identifiers in Appendix A). That run used the earlier 8,192 / 9,216 split of the draft model; the served 28 Nov build balances it. Appendix F gives both launches and checksums.

### 5.1 Cold prefill

![Figure 2: cold prefill by prompt length](fig2_prefill_by_context.png)

*Figure 2.* Cold prefill speed by prompt length. Solid lines: the matched 27 Nov run on one Mac and on two Macs. Dashed line: the first sweep on these weights with an earlier two-Mac build (27 Nov 02:15). Circles: the pipeline split on older weights (25 Nov). Only the matched run, at 8K-96K, is a like-for-like comparison; the points below 8K come from the earlier runs. Data: [CSV files](https://github.com/Anemll/anemll-forge/tree/RDMA-tp2/docs/papers/tp2-two-mac/data); [benchmark runner](https://github.com/Anemll/anemll-forge/blob/RDMA/research/v8_prefill/bench_tree/tree_bench.py) and [prompt set](https://github.com/Anemll/anemll-forge/blob/RDMA/research/v8_prefill/bench_tree/realistic_v1.json).

*Table 8.* Cold prefill, matched run. The last column is an earlier 27 Nov two-Mac build measured with the desktop idle.

| Prompt, tokens | One Mac | Two Macs | Two Macs, desktop idle | Speedup (idle) |
| --- | ---: | ---: | ---: | ---: |
| 7,562 | 575 tok/s (13.2 s) | 1,166 tok/s (6.5 s) | 1,154 tok/s (6.6 s) | **2.03x** (2.01x) |
| 32,138 | 513 tok/s (62.7 s) | 1,027 tok/s (31.3 s) | 1,138 tok/s (28.2 s) | **2.00x** (2.22x) |
| 64,906 | 429 tok/s (151.3 s) | 880 tok/s (73.7 s) | 921 tok/s (70.5 s) | **2.05x** (2.15x) |
| 97,674 | 354 tok/s (276.0 s) | 807 tok/s (121.1 s) | 866 tok/s (112.7 s) | **2.28x** (2.45x) |

- **Against one Mac,** the gap widens with context, from 2.03x at 8K to 2.28x at 96K (2.45x for the earlier build measured with the desktop idle).
- **Against the pipeline split** (older weights), the tensor split is faster at 8K (1,166 against 1,106 tok/s) and 32K (1,027-1,138 against 1,010), while the pipeline split was faster at 2K (951 against 880 in the first sweep), where the tensor split pays a synchronization per layer on a short prompt.
- **Bottleneck:** up to 8K, Mac 2's ANE feed-forward (99.4% busy) sets the pace. Above about 12K, GPU attention (99.7% busy) takes over and prefill slows with context: 31% from 8K to 96K in the matched run (1,166 to 807 tok/s), and 25% from 16K to 90K in the first sweep (1,162 to 876 tok/s).
- **Noise:** in an A/B on one build, desktop activity on Mac 1 cost about 5% (1,138 to 1,080 tok/s at 32K). The idle column of Table 8 is also a different build, so its gap to the matched run has more than one possible cause.

Earlier runs, not part of the matched pair: the first sweep on these weights gave 701 / 880 / 1,039 / 1,145 / 1,162 / 1,057 / 916 / 876 tok/s at 1K / 2K / 4K / 8K / 16K / 32K / 64K / 90K.

### 5.2 Decode

![Figure 3: decode by context length](fig3_decode_by_rung.png)

*Figure 3.* Token-weighted decode speed in the matched 27 Nov run: 9 tasks with thinking off (320 output tokens) and 3 with thinking on (512). The 2K rung uses short prompts (33-279 tokens); longer rungs reuse a cached shared prefix. Data: [per-task CSV files](https://github.com/Anemll/anemll-forge/tree/RDMA-tp2/docs/papers/tp2-two-mac/data); [benchmark runner](https://github.com/Anemll/anemll-forge/blob/RDMA/research/v8_prefill/bench_tree/tree_bench.py) and [prompt set](https://github.com/Anemll/anemll-forge/blob/RDMA/research/v8_prefill/bench_tree/realistic_v1.json).

*Table 9.* Decode, matched run.

| Mode, context (prompt tokens) | One Mac, tok/s | Two Macs, tok/s | Speedup, token-weighted | Speedup, per-task geometric mean | Tokens accepted per verify, one / two |
| --- | ---: | ---: | ---: | ---: | ---: |
| Thinking off, 2K (33-279) | 42.44 | 76.75 | **1.81x** | 1.74x | 5.003 / 5.244 |
| Thinking off, 8K (7,453-7,699) | 45.06 | 81.91 | **1.82x** | 1.88x | 5.243 / 5.690 |
| Thinking off, 32K (32,029-32,275) | 43.83 | 79.59 | **1.82x** | 1.71x | 5.467 / 5.912 |
| Thinking off, 64K (64,797-65,043) | 34.85 | 76.93 | **2.21x** | 1.94x | 4.973 / 6.041 |
| Thinking off, 96K (97,565-97,811) | 35.18 | 59.36 | **1.69x** * | **1.96x** | 5.636 / 5.155 |
| Thinking on, 2K (89-178) | 41.10 | 75.01 | **1.83x** | 1.82x | 4.975 / 5.292 |
| Thinking on, 8K (7,509-7,598) | 36.37 | 65.16 | **1.79x** | 1.82x | 4.276 / 4.873 |
| Thinking on, 32K (32,085-32,174) | 31.38 | 69.07 | **2.20x** | 2.12x | 4.113 / 5.443 |

\* At 96K one prose task (MT-Bench 3) stopped after 30 output tokens on one Mac (19.2 tok/s) but ran the full 320 tokens on two Macs (33.0 tok/s), so slow prose carries 10.7x more weight in the two-Mac total. Task by task, two Macs win by 1.72-2.13x at 96K (geometric mean 1.96x). A repeat with a fixed output length would remove this effect.

**What drives the decode speedup.** Two things: a much shorter cycle (an 8K verify takes 59.8 ms on two Macs against 101.8 ms on one, 1.70x faster, from more effective bandwidth, GPU kernel work and the draft model split across both GPUs) and, on several rungs, more tokens accepted per verify (4.973 to 6.041 at 64K, and 4.113 to 5.443 at 32K with thinking on). We did not isolate the cause of the acceptance rise. The 28 Nov draft-model improvements (a faster 8-bit kernel and the balanced split) then cut 0.4 ms from each 2K draft (8.2 to 7.8 ms) and raised three-task 2K decode from 90.66 to 91.58 tok/s, with identical outputs.

*Table 10.* Decode cycle, ms, for 8-token / 16-token verifies.

| Setup | 2K | 32K | 64K | 96K |
| --- | ---: | ---: | ---: | ---: |
| One Mac | 116-122 | 126-133 | 141-150 | 159-169 |
| Two Macs, earlier 27 Nov build | 68 / 73 | 72 / 79 | - | 80 / 92 |
| Two Macs, served 28 Nov build | **67 / 70** | **73** (73-78 in 13-26K agent sessions) | - | - |

On two Macs, verify grows by only 0.18 ms per 1K tokens of context for an 8-token verify (0.23 ms for 16). In the first sweep on these weights, code decode held 104.6 tok/s at 1K and 87.3 at 90K, prose went from 36.7 to 29.8 tok/s, and thinking from 77.1 at 8K to 68.5 at 64K.

#### Decode speed by task type

Speculative decoding speed follows draft acceptance, so it separates by how predictable the output is. At temperature 0 on two Macs, the three code tasks run at 92.5-117.6 tok/s from 8K to 64K and 96.4-98.2 tok/s at 96K, the three math tasks at 78.7-104.9 tok/s, and the two prose tasks at 33.0-58.6 tok/s. One Mac runs the same code and math tasks at 37.4-68.3 tok/s and the prose tasks at 17.2-36.9 tok/s. Per task and context length, two Macs are 1.38-2.52x faster. The lowest ratio is HumanEval 2 at 2K (1.38x), where one Mac posts its own fastest result (68.3 tok/s).

*Table 11.* Decode speed per task: one Mac / two Macs in tok/s, with the two-Mac speedup in parentheses. Matched 27 Nov run, temperature 0. Thinking-on tasks were run at 2K-32K only. Task names map to benchmark IDs in Appendix B; the ninth standard task, a 9-17-token chat reply, counts only in the totals of Table 9.

| Task | Type | 2K | 8K | 32K | 64K | 96K |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| HumanEval 1 | code | 50.1 / 81.0 (1.62x) | 55.8 / 117.6 (2.11x) | 60.5 / 107.6 (1.78x) | 56.5 / 101.8 (1.80x) | 52.7 / 98.2 (1.86x) |
| HumanEval 2 | code | 68.3 / 94.0 (1.38x) | 67.3 / 111.8 (1.66x) | 61.7 / 105.9 (1.72x) | 53.4 / 101.7 (1.90x) | 47.3 / 96.6 (2.04x) |
| MBPP | code | 64.5 / 111.3 (1.73x) | 55.7 / 112.1 (2.01x) | 54.0 / 98.1 (1.82x) | 48.9 / 92.5 (1.89x) | 48.3 / 96.4 (2.00x) |
| GSM8K 1 | math | 55.9 / 102.2 (1.83x) | 51.0 / 91.0 (1.78x) | 53.9 / 85.4 (1.58x) | 45.6 / 87.2 (1.91x) | 38.8 / 82.7 (2.13x) |
| GSM8K 2 | math | 57.3 / 103.9 (1.81x) | 50.8 / 100.8 (1.98x) | 51.4 / 96.9 (1.89x) | 49.3 / 94.0 (1.91x) | 45.9 / 85.7 (1.87x) |
| MATH-500 | math | 58.1 / 104.9 (1.81x) | 51.7 / 91.3 (1.77x) | 50.7 / 89.0 (1.76x) | 43.3 / 83.1 (1.92x) | 37.4 / 78.7 (2.10x) |
| MT-Bench 2 | prose | 25.0 / 48.2 (1.93x) | 23.3 / 37.5 (1.61x) | 21.3 / 34.0 (1.60x) | 19.1 / 36.6 (1.92x) | 17.2 / 34.5 (2.01x) |
| MT-Bench 3 | prose | 23.2 / 44.7 (1.93x) | 25.9 / 55.9 (2.16x) | 36.9 / 58.6 (1.59x) | 19.5 / 45.0 (2.31x) | 19.2 / 33.0 (1.72x) |
| HumanEval 1 | code, thinking | 52.3 / 92.1 (1.76x) | 41.3 / 76.4 (1.85x) | 35.3 / 88.8 (2.52x) | - | - |
| GSM8K 1 | math, thinking | 63.2 / 110.8 (1.75x) | 52.4 / 98.6 (1.88x) | 48.1 / 93.9 (1.95x) | - | - |
| MT-Bench 2 | prose, thinking | 24.2 / 47.0 (1.94x) | 25.9 / 44.6 (1.72x) | 22.6 / 44.0 (1.95x) | - | - |

Live Pi sessions (section 5.4) show the same split under sampling: turns that write files ran at 69.8-86.0 tok/s and sampled reasoning at about 40.4 tok/s (about 3.0 tokens accepted per verify).

### 5.3 Memory against one Mac

*Table 12.* Memory at 96K of context.

| Setup | Mac 1 (32 GB) | Mac 2 (24 GB) |
| --- | --- | --- |
| One Mac | about 15-17 GiB: server 4.2-4.5, model files 10.17, draft model about 1.0 | idle |
| Two Macs | 15.3-15.9 GiB: worker 12.59, API server 2.66-3.25 | 13.1 GiB (about 8.6 GiB free) |
| Earlier adapter build, 64K (historical) | one Mac used 5.05 GB of swap; the first prefill-and-decode split cut it to 2.08 GB | worker 1.86 GB |

Section 4.7 gives the per-component breakdown and the two-24-GB estimate.

### 5.4 Live coding-agent sessions

The same voxel-pagoda prompt was run on three builds on 26-28 Nov. Outputs are sampled, so per-turn speed varies with acceptance; the cycle time does not. Both 28 Nov sessions ran on the served 28 Nov build.

*Table 13.* Pi coding-agent sessions (times PST).

| Session | Build | Requests, context | Prefill | Decode | Thinking | File-write turn | Cycle at 13-26K |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 26 Nov 18:28 (historical) | Decode-only split, one-Mac prefill, older draft model | 14, 7.3K-31.4K | 98 tok/s | 38.7 tok/s | about 28.6 tok/s | 48.0 tok/s | 102-120 ms |
| 27 Nov 00:51 (historical) | First prefill-and-decode split on Forge C1 | 4, 5.9K-29.0K | 1,004 tok/s | 47.8 tok/s | about 35.3 tok/s | 59.9 tok/s | 85-91 ms |
| **28 Nov 04:42** | **Served 28 Nov build** | 9, 7.3K-26.3K | 538 tok/s | **53.2 tok/s** | **about 40.4 tok/s** | **69.8 tok/s** | **73-78 ms** |

- **Tetris task:** file-write turns ran at 70.8 tok/s on 27 Nov 01:00 and **86.0 tok/s** on 28 Nov 04:33 (69.1 tok/s for the session; its cold 6K prompt prefilled at 1,064 tok/s). The cycle fell from 82-87 to 69-74 ms, and the draft from 11.4-11.8 to 7.9 ms.
- **The 1.4K pagoda prompt** prefilled at 332 tok/s on the one-Mac path and 930-936 tok/s on both prefill-and-decode builds.
- **Decode is 93-99% of busy time** in every session, so agent responsiveness tracks decode speed.
- Two overheads outside the server: the agent pasting whole files as chat text before writing them (84-179 s per session), and feeds under 64 tokens paying a fixed 155-230 ms.

## 6. The idle Thunderbolt socket slowdown

This was the most distinctive platform finding. It appeared in the first live two-Mac run (25 Nov 21:19) and was isolated in controlled tests on Mac 2 (records in Appendix E).

Whenever the compute process itself held an open TCP connection over Thunderbolt, even an idle one that moved no data, its ANE feed-forward calls slowed by about 1.7x (570-628 µs to 1,000-1,062 µs per layer) and its GPU attention by about 20% (443-642 µs to 529-729 µs). Heavy Thunderbolt traffic from another process (up to 4.7 GB/s), or an idle localhost socket in the compute process, caused no slowdown.

*Table 14.* ANE feed-forward call time on Mac 2 (5K-channel half, 8 tokens, median per layer).

| Condition | ANE call, µs | Relative to solo |
| --- | ---: | ---: |
| ANE calls alone | 457-464 | - |
| ANE calls with the RDMA device opened and memory registered | 429-457 | - |
| Live loop, solo (no peer; exchanges replaced by a 23 µs wait) | 566-632 | 1.00x |
| Solo, with heavy Thunderbolt TCP traffic in another process (4.7 GB/s) | 573-653 | about 1.02x |
| Solo, with an idle localhost TCP connection held in-process | 570-628 | 1.00x |
| **Solo, with an idle Thunderbolt TCP connection to Mac 1 held in-process** | **1,000-1,062** | **about 1.70x** |
| Live two-Mac, RDMA or TCP in-process (also with busy-wait, priority or spin changes) | 951-1,194 | about 1.70x |
| **Live two-Mac, all sockets and RDMA moved to the network helper** | **549-628** | **1.00x (recovered)** |

- **Workaround:** keep every Thunderbolt socket and RDMA connection in a separate helper process that talks to the worker only through shared-memory counters.
- **Root cause:** unknown. RDMA objects, network traffic, data values, thread priority and spin loops were all ruled out. One unverified hypothesis is an interaction with the side-loaded Thunderbolt 4 RDMA drivers.

## 7. Optimization timeline, key findings, and draft-model placement

Between 25 Nov 19:46 and 28 Nov 00:35 the two-Mac system went from slower than one Mac to 2.00-2.28x faster prefill and 1.69-2.21x faster decode. Each step moved the bottleneck to another unit; from 26 Nov 08:08 on, a stage profiler named it.

### 7.1 Timeline

*Table 15.* Steps and their measured effect. Build and commit for each step: Appendix A.

| When (PST) | Change | Measured effect |
| --- | --- | --- |
| 25 Nov 19:46 | 4-layer prototype with real weights | Output matches one Mac (cosine 1.000000) |
| 25 Nov 21:19 | First live RDMA run | Projected 64-layer verify 0.91-1.06x of one Mac (about 660 µs extra per layer) |
| 25 Nov 22:10 to 26 Nov 01:31 | Networking moved out of the compute process | ANE calls back to 549-628 µs; 80 KiB exchanges 19-23 µs; projected 1.42-1.55x |
| 26 Nov 03:27 | Live 64-layer verify | 77.1 / 80.8 / 87.5 / 91.8 ms at 8K / 32K / 64K / 96K (1.40-1.53x) |
| 26 Nov 04:28 | Decode-only split served, prefill on one Mac | Against the dual replica: greedy 2K +30%, 32K +32%, long agent +32% |
| 26 Nov 05:03 | GPU weights memory-mapped; short feeds on both Macs | 3.5 GiB less memory per worker |
| 26 Nov 06:39 | Prefill on both Macs, 64-token lockstep | 32K prefill 409 tok/s; 64K verify 86.9 ms (was 142.9) |
| 26 Nov 07:39 | Two-stream 128-token pipeline, C dispatch, top candidates over RDMA | 550 tok/s |
| 26 Nov 08:08 | Four-stream 256-token pipeline, stage profiler | 551 tok/s; GPU 100% busy, ANE 42% |
| 26 Nov 08:45 | Whole feed-forward on the ANE at 128 tokens | 445 tok/s (regression) |
| 26 Nov 09:56 | Lock-free 8-slot ANE ring, four interleaved 64-token streams | 735 tok/s |
| 26 Nov 12:39 to 13:54 | 3-bit-to-8-bit ANE feed-forward, 2-block ANE calls, 8-bit floating-point attention, 768-token feeds | 826 to 865 tok/s |
| 26 Nov 13:31 | 16-token verify on every cycle | Verify 95.5 ms against 78-82 ms at 8 tokens; rejected for adaptive 8/16 |
| 26 Nov 14:18 to 14:54 | 256- and 512-token GPU tiles, larger zero-copy ANE calls | 999 to 1,056 tok/s |
| 26 Nov 15:32 | 4,096-token feeds, token IDs instead of embeddings over the link, adaptive 8/16-token verify | **1,112 tok/s** (peak 1,208 on a 4K block) |
| 26 Nov 16:07 to 16:36 | Vocabulary scoring split over both ANEs, hidden command encoding, fused kernels | 2K code 100.8 tok/s (cycle 78 ms: draft 9.8, verify 68.4); 32K code 90.6 |
| 27 Nov 00:30 | Forge C1 weights and the current draft model | 32K prefill 1,102 tok/s; 2K code 99.9, 32K code 92.5 tok/s; served from 00:48 |
| 27 Nov 14:31 | 27 Nov build: Metal 4 queue and resident memory, draft model split over both GPUs, GPU work behind ANE scoring, faster kernels, decode feed-forward on the GPU, GPU keep-alive | Matched decode 76.8-81.9 tok/s at 2K-64K (1.81-2.21x; 1.69x token-weighted and 1.96x per task at 96K); draft 8.2 ms (was 11.5) |
| 28 Nov 00:35 | Served 28 Nov build: faster 8-bit draft kernel, balanced draft split | Draft 8.2 to 7.8 ms; 2K decode 90.66 to 91.58 tok/s with identical outputs; agent sessions: draft 7.9-8.5 ms, cycle 69-78 ms |

Prefill rates before 27 Nov were measured on the earlier adapter build with the 32,275-token tuning prompt. For two steps (26 Nov 13:54 and 14:18) the raw logs give 865 and 999 tok/s, below the 946 and 1,021 in a same-day summary; we use the raw logs.

### 7.2 Key findings

1. **Keep the network out of the compute process** (section 6). A separate helper removed the 1.7x ANE slowdown.
2. **Synchronization costs 3.05-5.95 ms per verify.** Each Mac waits that long in total on the 128 exchanges of 80 KiB in a 55.8-61.9 ms 64-layer pass (67-78 ms full cycle). The timer runs from posting each exchange until the other Mac's half arrives, so it also counts waiting for the slower Mac.
3. **Prefill is a balance of GPU, ANE and link.** Giving the ANE each Mac's whole feed-forward half in 512-token calls without copies, across a 4-stage pipeline, keeps both units 75-99% busy; prefill is ANE-limited up to 8K and GPU-attention-limited above 12K.
4. **Bigger is not automatically better on the ANE.** A 2-block 128-token feed-forward cost 47.6 ms per 1K rows against 41.1 ms at 64 tokens. The gain came from fusing the feed-forward into one 512-token program.
5. **Moving bytes off the link matters at prefill.** Sending token IDs instead of embeddings removed 330 MB of traffic per 32K prompt.
6. **Decode gains came from fixed costs, GPU occupancy and split drafting.** The cycle fell from 78-93 ms to 67-78 ms through vocabulary scoring split over both ANEs (-1.7 ms), resident GPU memory and hidden command encoding (-1.1 to -2.0 ms), faster lookup-table kernels (-17.5% and -7.1% on two kernel families), and the draft model on both GPUs with work overlapped behind ANE scoring (draft 11.5 to 7.8 ms).
7. **Outputs stay consistent, within measured bounds.** Within the two-Mac system, the 32K reply was byte-identical across 15 test runs on 26 Nov, and the 28 Nov draft-model change left the outputs of three temperature-0 tasks byte-identical. Against one Mac, two Macs matched the live one-Mac server's top token at 248 of 253 positions (98.02%, median KL divergence 0.00003), where a second one-Mac build matched at 247 (97.63%). Short 2K replies can differ between one and two Macs at floating-point near-ties; 32K and 64K replies matched. Checksums are in Appendix B.
8. **Dead ends, all measured:**
   - the whole feed-forward on the ANE at 128 tokens (-19%);
   - unpacking the value cache on chip during prefill attention (+110 ms at 28K);
   - splitting Mac 2's feed-forward 3K + 6K across its units (changed the first token);
   - a 16-token verify on every cycle (+13-17 ms per verify);
   - the draft model split across both ANEs (about 7.38 ms against 7.477 ms on one ANE), and the ANE and GPU sharing the draft feed-forward (bounded by the shared memory bus).

### 7.3 Draft-model placement study

The draft model takes about 11-12% of each decode cycle. On 28 Nov we built real-weight versions of five placements and timed each on M6 over 5 distinct layers, so that no layer could be served from cache (raw logs in Appendix F).

*Table 16.* Draft-model placements, 5 layers, 8 tokens.

| Placement | Attention | Feed-forward | Input prep | Exchanges | Total | Effective bandwidth | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| One ANE, one fused call (one Mac) | fused | fused | fused | 0 | **7.477 ms** | 125.1 GB/s | Baseline |
| Split over both ANEs (10 calls) | 2.451 ms | 3.930 ms | about 0.65 ms | about 0.35 ms | **about 7.38 ms** | 98.2 / 55.5 GB/s per Mac | 1.01x: per-call start-up (2.0-2.5 ms in all) cancels the halved weights |
| GPU attention, ANE feed-forward, split | 1.794 ms | 3.930 ms | hidden | about 0.35 ms | **about 6.07 ms** | 98.2 GB/s per Mac | Loses to the GPU: five ANE start-ups |
| ANE and GPU sharing the feed-forward on each Mac | 1.794 ms | 2.670 ms | hidden | about 0.35 ms | **about 5.1-5.3 ms** | 250.3 GB/s combined | Bounded by the shared memory bus |
| Two independent draft models, one per Mac's ANE | fused | fused | fused | 0 | **7.477 ms for two blocks** (3.74 per block) | 250.1 GB/s combined | Best for two-branch drafting |
| **Split over both GPUs (served)** | - | - | hidden | about 0.35 ms | **4.72-4.95 ms** (7.8 ms with scoring at 2K) | 197.7 GB/s (201.7 with scoring) | **Fastest for one block** |

"Hidden" means the work runs on the GPU behind the previous verify's ANE scoring.

Three hardware findings came out of this study:
1. **The ANE has a fixed start-up cost per call.** Timing four feed-forward widths gives about 0.20-0.27 ms per call plus streaming at about 170 GB/s, the M6's rated bandwidth. Ten calls cost 2.0-2.5 ms in start-up alone, which is why splitting the draft model over both ANEs cannot beat one ANE.
2. **ANE and GPU together approach the shared memory limit.** Scoring 124,160 vocabulary rows per Mac takes 2.269 ms on the ANE (140.1 GB/s per Mac), 2.148 ms on the GPU (148.0 GB/s) and 2.099 ms split between both (151.4 GB/s per Mac, 302.9 GB/s for the pair, 89% of rated). Both units share one memory controller. Keeping the scoring on the ANE still wins end to end, because it frees the GPU for overlapped work rather than saving only 0.17 ms.
3. **The served gain came from a GPU kernel and the balanced split.** A rewritten 8-bit GPU kernel for two draft-model matrices (0.853-0.868 ms to 0.598 ms, 75-77 to 110 GB/s, maximum error 5.7e-6), plus the 8,704 / 8,704 split, cut the 2K draft from 8.2 to 7.8 ms with byte-identical outputs. In live sessions with a full draft cache the draft takes 7.9-8.5 ms.

## 8. Operational findings

Most lost time came from the platform around the model, not the kernels. Each item below cost at least one test window or a served outage.

*Table 17.* Operational findings.

| Finding | What happened | Rule adopted |
| --- | --- | --- |
| The ANE compiler service evicts served programs under disk pressure | On 23 Nov (low disk) and 26 Nov 12:37 (about 28 GiB free, during a cold compile of 8 new packages), it deleted a served compiled program while the cache still listed it; every load then failed. | Check free space before any cold compile and stop below about 50 GiB. Repair: delete the stale cache entry, then recompile that one package (about 2 min 17 s). |
| The Core AI cache is split per program name | The worker and the Python server each own a separate cache, and a delete reaches only the caller's own entries. | Delete through the program that compiled. Journal every load so cleanup has a baseline. |
| Caches fill the internal disk | Experimental two-Mac packages and old one-Mac builds grew to tens of GB. On 26 Nov, cleanups removed 38.4 GB of dangling entries and 21.4 GB of old builds (free space 37 to 68 GiB). | Clean up test models after each test; never clear another project's cache (about 29 GB left in place). |
| The program name is part of the signature | Linking the worker under a temporary name and renaming it made Core AI loads fail. | Link binaries straight to their final names. |
| Side-loaded RDMA drivers can hang the ANE | With the drivers loaded, Core AI ANE programs hung for 100 s on macOS 27.2, 27.2.1 and a 27.3 beta build. No hang occurred on 27.3 build 26C5047e, where all reported benchmarks ran. | Probe the ANE after every reboot or OS change before serving. |
| External exFAT disk and memory mapping | Mapping weights from the exFAT SSD risks crashes. | Mac 1's model and embedding live on its internal APFS disk. |
| Test harness kills child processes | A server started from a test script died when the script's process group was cleaned up. | Start the server in its own session and check it still listens 30 s later. |
| Live agent traffic | A test window killed an active Pi request on 25 Nov. | Test windows start only with no open connections and no recent request, take both locks, restore the served build and run the smoke test. |

## 9. Limitations and open problems

The served two-Mac build is faster on every measured axis except 2K prefill against the older pipeline split, but it is less robust than one Mac and some costs remain open.

**Robustness.**
- **No automatic fallback.** If a worker dies, requests fail until a manual rollback, and the stream does not end with an error. The earlier decode-only design fell back to one Mac within a cycle.
- **One failure domain.** Both Macs, the cable and two OS installs fail together. An intermittent slow ANE state (1,030-1,090 µs per layer) is caught only by a guard.
- **Cold compiles on every package change.** Each Mac needs one (135 s for the current set). Mac 2 cannot compile for Mac 1, and the ANE compiler service can evict served programs when the disk runs low.

**Performance gaps.**
- **Short feeds.** A tool result under 64 tokens costs a fixed 155-230 ms (about 100-150 tok/s). The first feed after 1.5-2 minutes of idle took about twice as long; we did not measure why.
- **Long-context prefill** slows as GPU attention grows: 31% from 8K to 96K in the matched run, and 25% from 16K to 90K in the first sweep.
- **Uneven feed-forward split.** Mac 2 holds 9,216 feed-forward channels against Mac 1's 8,192, so Mac 1 waits at every second exchange: 36-51 µs per layer in the 26-27 Nov profiles, and 1.40 ms per verify (31.10 against 29.70 ms) in the 28 Nov profile.
- **Sampled reasoning** accepts about 3 tokens per verify in Pi, so it runs at about 40 tok/s against 70-86 tok/s for file writes.
- **Shared memory bus.** The ANE and GPU on each Mac share one 170 GB/s bus (164 GB/s measured), so running both at once reaches only about 151-164 GB/s per Mac, which bounds what splitting one layer across both units can gain.

**Understanding and transport.**
- The cause of the socket slowdown (section 6) is unknown; the helper process works around it.
- The Thunderbolt 4 RDMA path depends on side-loaded drivers outside Apple's documented Thunderbolt 5 support, and those drivers hung the ANE on earlier macOS builds (section 1).

**Measurement.**
- Most comparisons are single runs. Desktop activity on Mac 1 moves results by about 5%.
- At 96K, one early-stopping prose task skews the token-weighted decode ratio (1.69x against 1.96x per task); a fixed-length repeat is needed.
- Two summary values for the 26 Nov prefill steps disagree with their raw logs; we use the raw logs.
- Two Macs do not reproduce one Mac bit for bit on every prompt (98.02% top-token agreement; short replies can differ at near-ties).
- We did not measure energy per token.

## 10. New approaches for the two-Mac hybrid

The next gains are in what the agent does most: sampled thinking, short tool-result feeds, and staying up. The list is ranked by expected effect on a Pi session per unit of work. Projections are arithmetic unless marked as measured.

1. **A draft model for sampled reasoning.** Thinking accepts about 3.0 tokens per verify at a 74 ms cycle (about 40 tok/s); 4.5 tokens per verify on the same cycle would give about 60 tok/s. The current draft model was trained on the earlier adapter build; training it on traces from the current weights targets exactly this gap.
2. **Fold short feeds into the next verify.** A 16-64-token tool result costs 155-230 ms as its own prefill call. Appending it to the next 16-token verify, or adding a 32-token entry, would remove most of that fixed cost on every agent turn. The doubled cost of the first feed after idle (clock or ANE wake-up) also needs a fix.
3. **Two independent draft models for two-branch drafting.** While a verify saturates the GPU, extra ANE work competes for the same memory bus (150-164 GB/s measured per Mac). During drafting, though, one full draft model per Mac's ANE drafts two blocks in 7.477 ms together (3.74 ms per block, 250.1 GB/s combined, no exchanges). On low-confidence reasoning turns, two diverging branches could feed one 16-token verify without doubling draft time.
4. **Balance the feed-forward split.** Mac 2 takes 1.40 ms longer per verify (31.10 against 29.70 ms). An even 8,704 / 8,704 split needs a different Hadamard block layout on each Mac (for example 512-wide blocks).
5. **Long-context prefill.** Prefill slows 31% from 8K to 96K in the matched run (25% from 16K to 90K in the first sweep). Options: split long prompts by sequence for the attention layers only (context parallelism), larger key tiles, or 8-bit query-key products at prefill.
6. **Scale out, carefully.** A verify waits 3.05-5.95 ms per Mac on its 128 exchanges, inside a 55.8-61.9 ms pass. Four Macs would halve compute per Mac again, but each all-reduce would span three peers. The measured 19-23 µs per exchange suggests a four-way split stays bound by compute and memory bandwidth; test it on one 8-layer slice first.
7. **Explain the socket effect.** Finding why a Thunderbolt socket slows ANE calls in the same process would remove the helper hop and may expose a scheduling effect that also affects one Mac.
8. **Measure energy.** Report joules per token across both Macs against one Mac, at equal prompts, so the speedup can be weighed against the second machine's power.
9. **Trim memory.** Stop loading the unused one-Mac draft model on Mac 1 (0.90-1.49 GiB), and test whether one feed-forward copy per Mac can serve both prefill and decode (2.9-3.3 GiB each).
10. **Automatic failover.** Keep a one-Mac verifier warm, or reload one on demand, and end a stream with an error when a worker dies. The decode-only design already fell back within one cycle, so the mechanism exists. It adds reliability but no speed, so it is ranked last.

## 11. References

- **ANEMLL Forge** (GPU+ANE hybrid runtime): [https://github.com/Anemll/anemll-forge](https://github.com/Anemll/anemll-forge). The two-Mac code and the benchmark playbook are not yet public; Appendix A lists their identifiers, and they should be published as a tagged bundle (launch commands, per-task results, chart scripts) before public release.
- **Two-Mac model package** (public; per-file checksums in its LFS metadata): [https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-TP2-C1](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-TP2-C1)
- **Apple Mac mini specifications** (M6: 12-core GPU, Dual 16-core Neural Engine, 170 GB/s memory bandwidth with 24 GB or 32 GB, 153 GB/s with 16 GB): [https://www.apple.com/mac-mini/specs/](https://www.apple.com/mac-mini/specs/)
- **Apple Technical Note TN3205**, *Low-latency communication with RDMA over Thunderbolt* (macOS 26.2 or later, Apple silicon Macs with Thunderbolt 5): [https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt)
- **Qwen3.8-27B** (48 Gated DeltaNet + 16 full-attention layers): [https://huggingface.co/Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)
- **Megatron-LM** (Shoeybi et al., 2019; tensor parallelism within a layer): [https://arxiv.org/abs/1909.08053](https://arxiv.org/abs/1909.08053)
- **DFlash 2** (Inco AI, Aug 2026; *DFlash 2: Keep drafting parallel*): [https://inco.ai/blog/dflash2/](https://inco.ai/blog/dflash2/)
- **SpecInfer** (Miao et al., 2023; tree-based speculative verification): [https://arxiv.org/abs/2305.09781](https://arxiv.org/abs/2305.09781)
- **TB4 RDMA enabler** (our fork of Zhaofeng Li's tb4-rdma-enabler, which enables RDMA on Thunderbolt 4 Macs; adds an installer, tested configurations and RDMA benchmarks on M6): [https://github.com/Anemll/tb4-rdma-enabler](https://github.com/Anemll/tb4-rdma-enabler); upstream [https://github.com/zhaofengli/tb4-rdma-enabler](https://github.com/zhaofengli/tb4-rdma-enabler)

## Appendix A. Builds, names and identifiers

*Table A1.* Names used in the text and what they refer to.

| Name in text | Identifier | Notes |
| --- | --- | --- |
| Forge C1 weights | `release_vq3pA_c1` | Qwen/Qwen3.8-27B merged with `harness-hub/Qwen3.8-27B-super-adapter`. Formats (`vq3pA`): `VQ2x16` mixers in layers 0-23, `LUT4` mixers in layers 24-63, `INT8` full-attention K/V, `VQ2x64` 3-bit decode FFN (GPU), `WL3A8` 3-bit-to-INT8 prefill FFN (ANE), `LUT4` LM head, low-rank fp16 recovery (`R_LR=64` attention, `R_LR=32` MLP). |
| Earlier adapter build | `sa` | Rank-96 super-adapter kept as separate fp16 side paths; used in windows 1-26b on 25-26 Nov. |
| Draft model | Job B, `c1_jobB_gptq` | LUT4 GPTQ DFlash2 drafter, 5 layers, sliding window `W=2048`; two-Mac split `drafter_tp2_bal` (8,704 / 8,704). |
| One-Mac hybrid | `v8_dec8ts_c1` | V8 prefill (ANE `WL3A8` FFN + GPU mixers) and `dec8` split verify with `tree8`. |
| 27 Nov two-Mac build | `r20c`, commit `4dafac8` | The matched benchmark build, with the 8,192 / 9,216 draft-model split (`drafter_tp2`). The run (27 Nov 13:01-13:08) predates the commit (14:31): its worker was built from the uncommitted working tree, and the server log shows the features the commit introduced (`gpu_draft=1`, an 8.5 ms draft). That binary was replaced by the 28 Nov rebuild (00:34) and not archived, so no binary hash exists. |
| Earlier 27 Nov build, desktop idle | `r18_sg1` (decode cycles: `r18`) | Idle-desktop prefill column of Table 8. |
| Served 28 Nov build | `r20c` + commit `f89439b` | Adds `draft_i8_vec16_2r` and the balanced draft split; served from 28 Nov 00:35. |
| First sweep on Forge C1 weights | window 27, commit `e558d90` | 27 Nov 02:15. |
| Dual replica | `DUAL_PEER` | Dual-tree decode. |
| Pipeline split | PP2, `PP2_PEER` | |
| Tensor split, decode only | `TP2_VERIFY` | |
| Tensor split, prefill and decode | `TP2_ONLY` (Arch 3A, Option B) | |
| API server | `forge` (`v8_server.py`), port 8765 | Talks to the worker over `/tmp/tp2o_r0.sock` and shared memory `/tp2o_ctrl_r0`. |
| Model worker | `tp2_worker` | |
| Network helper | `tp2_rdma_helper` | `IBV_QPT_UC` queue pairs; Mac 1 `rdma_en3` (10.1.12.6), Mac 2 `rdma_en2` (10.1.12.62); Mac 1's firewall blocks inbound connections, so every connection opens from Mac 1. |
| Two-Mac model package | `anemll/anemll-forge-qwen3.8-27B-TP2-C1` | `rank0/`, `rank1/`, `drafter_tp2/{rank0,rank1}`, `host/`; tokenizer, config and `embed_tokens_fp16.npy` (2.37 GiB) from `anemll/anemll-forge-qwen3.8-27B-192K`. |
| Mac 1, Mac 2 | m6 (rank 0), m6b (rank 1) | Both macOS 27.3 (`26C5047e`); m6b ran 27.2.1 until 25 Nov. |
| RDMA drivers | [`Anemll/tb4-rdma-enabler` @ `be00b1a206da`](https://github.com/Anemll/tb4-rdma-enabler/tree/be00b1a206daf846893e8f00d252b82a99a16baf) | Fork of `zhaofengli/tb4-rdma-enabler`. The kext (`RDMAEnabler.cpp`, bundle `li.zhaofeng.RDMAEnabler`) is unchanged from upstream `6d39f5bc5daf`; the fork adds the installer `rdma-setup.sh`, docs and `bench/`. Loaded with Apple's `AppleThunderboltRDMA` and `IORDMAFamily` from a Kernel Debug Kit. The fork's README reports 5.41 µs at 128 B and 37.4 Gbit/s at 4 MB between these Macs; the 80 KiB exchange time in this paper comes from the two-Mac worker's own logs (Appendix F). |

*Table A2.* Runtime switches and entries named in the text.

| Plain description | Switch or entry |
| --- | --- |
| Decode feed-forward on the GPU | `pure_gpu_ffn=1` |
| GPU prepares draft inputs behind the ANE scoring | `TP2_PRE_KV=1` (`runHeadWithPreDraftKv`) |
| State commit behind the draft model's scoring | `commitRank64` + `draft_sel_hp` |
| GPU clock keep-alive | `TP2_KA=1`, `ka_spin`, `TP2_KA_N=2500` |
| Stage profiler | `TP2_PROFILE=1/2`, `TP2_DRAFT_PROF=1` |
| 4,096-token prefill feeds | `PF4096` (also `PF768`, `PF1024`, `PF2048`) |
| 8- and 16-token verify | `T=8`, `T=16` entries |
| Vocabulary scoring on both ANEs | `head_T8` / `head_T16`, `head_tp{0,1}_half.aimodel` |
| 512-token zero-copy ANE feed-forward | `Ffn8_1io` (earlier `Ffn2`, `Ffn4`) |
| Two independent draft models | DP2 |

*Table A3.* Commits on branch `RDMA-tp2` (repository `anemll-forge-tp2`, private and not yet pushed) and the test windows of Table 15.

| Commit | Date (PST) | Window | Content |
| --- | --- | --- | --- |
| `f886673` | 28 Nov 06:01 | - | Bandwidth and per-Mac memory study (`results/28nov/tp2_bw_mem/`) |
| `f89439b` | 28 Nov 05:45 (deployed 00:35) | - | `draft_i8_vec16_2r`, balanced draft split, draft-model placement study (`results/28nov/tp2_drafter/`) |
| `4dafac8` | 27 Nov 14:31 | - | `r20c`: Metal 4 decode and draft pipeline, `TP2_PRE_KV=1`, high-occupancy kernels, `pure_gpu_ffn=1` |
| `0dcae93` | 27 Nov 02:16 | - | `start_tp2_c1.sh` launcher |
| `e558d90` | 26 Nov 16:38 | 24-27 | `TP2_ONLY` 64 layers, adaptive 8/16 verify, split vocabulary scoring |
| `d82dee0` | 26 Nov 10:10 | - | `Ffn2` 2-block ANE, `WL3A8` exporter, FP8 P x V |
| `876aa9e` | 26 Nov 09:23 | - | 2,048-key softmax, per-layer FFN split |
| `c4511de` | 26 Nov 08:59 | 14 | 4-stream 64-token ring, native P x V, per-rank export |
| `79678d3` | 26 Nov 08:17 | 13 | Whole-FFN ANE at 128 tokens (reverted in effect) |
| `4301983` | 26 Nov 08:05 | 12 | 4-stream 256-token prefill, stage profiler |
| `6b98709` | 26 Nov 07:15 | 11 | 2-stream 128-token prefill, RDMA top-K, async commit |
| `3bef797` | 26 Nov 06:56 | - | C/NEON fast-dispatch library |
| `ac183d5` | 26 Nov 05:52 | 10 | Prefill and decode on both Macs (64-token) |
| `4d90740` | 26 Nov 05:03 | - | Memory-mapped GPU weights, short feeds |
| `a2b24a5` | 25 Nov | 1 | First live RDMA run |
| `eefaa91` | 25 Nov 19:46 | - | 4-layer real-weight prototype |

Windows 7 and 8 (26 Nov 03:27 and 04:28) ran the 64-layer verify and the decode-only split; windows 20-23 (26 Nov 14:18-15:32) added `PF1024`, `PF2048`, `PF4096`, token-ID embedding gather and dynamic `T=8/T=16`.

## Appendix B. Benchmark set and output checks

**Prompt set:** [`realistic_v1.json`](https://github.com/Anemll/anemll-forge/blob/RDMA/research/v8_prefill/bench_tree/realistic_v1.json) (sha `693e3097d942e5a5`), run with [`tree_bench.py`](https://github.com/Anemll/anemll-forge/blob/RDMA/research/v8_prefill/bench_tree/tree_bench.py); both on branch `RDMA` of the ANEMLL Forge repository (`research/v8_prefill/bench_tree/`). Per-task results: [`data/`](https://github.com/Anemll/anemll-forge/tree/RDMA-tp2/docs/papers/tp2-two-mac/data) next to this article.

*Table B1.* Tasks and the names used in Table 11.

| Index | Category | Task ID | Name in Table 11 |
| ---: | --- | --- | --- |
| 0 | code | `humaneval-t0:0` | HumanEval 1 (also the cold-prefill anchor) |
| 1 | code | `humaneval-t0:1` | HumanEval 2 |
| 2 | code | `mbpp-t0:0` | MBPP |
| 3 | math | `gsm8k-t0:0` | GSM8K 1 |
| 4 | math | `gsm8k-t0:1` | GSM8K 2 |
| 5 | math | `27b-prompts_math500128:0` | MATH-500 |
| 6 | chat | `mt-bench-t0:0` | MT-Bench 1 (9-17-token reply; totals only) |
| 7 | chat | `mt-bench-t0:1` | MT-Bench 2 |
| 8 | chat | `mt-bench-t0:2` | MT-Bench 3 |

Thinking-on runs use tasks 0, 3 and 7 with `--think 1` and `max_tokens=512`; thinking-off runs use `--think 0` and `max_tokens=320`.

**Output checks (section 7.2, item 7).**
- 32K reply on the earlier adapter build: sha `1681b92d273f64ad` in the 15 windows from 11 to 26b that returned a reply (window 13 was prefill-only; windows 18 and 26 returned empty replies, and 26 was rerun as 26b).
- 28 Nov draft-model change, `r20c` against `r20c` + `f89439b`, tasks `humaneval-t0:0`, `gsm8k-t0:0`, `mt-bench-t0:0` at temperature 0: combined sha `825f064856827aba` on both.
- Top-token agreement: two-Mac 64 layers against live 8765 reference generation, 248 / 253 (98.02%); served `build_sa` against the same, 247 / 253 (97.63%). KL(served ‖ two-Mac) median 0.00003, mean 0.00875, p99 0.19498.

## Appendix C. Bandwidth accounting and kernels

**Bytes counted** (decimal MB, so 1 MB / 1 ms = 1 GB/s):
- Target 64-layer weights for both Macs: mixers 5,776.2 MB (2,888.0 + 2,888.2) and decode FFN `VQ2x64` 6,762.9 MB (3,186.3 on Mac 1, 3,576.6 on Mac 2), for 12,539.1 MB, plus the vocabulary scoring `head_T8` 635.7 MB (317.85 per Mac): 13,174.8 MB.
- 8-bit attention cache reads (16 layers x position x 1,032 B per Mac): 252.4 MB combined at 8K and 1,064.0 MB at 32K, included.
- DeltaNet recurrent state (38.8 MiB per Mac, 81.4 MB combined, about 0.6% of verify bytes) and small activation buffers, excluded, so the reported rates are slightly conservative.
- Draft model: 933.3 MB of weights for both Macs (466.7 per Mac). The 2K figures count weights only (933.3 MB; 1,569.0 MB with scoring); the 8K-32K figures add the full draft cache, 21.1 MB per Mac (975.4 MB; 1,611.1 MB with scoring).

**Timing boundaries:**
- GPU-only stage time: worker `PROF` `gpu_mix` and `gpu_ffn` kernel waits over 64 layers, taking the slower Mac.
- 64-layer pass: worker `PROF` `wall` over layers 0-63, including all 128 exchanges and the CPU work (0.30-0.40 ms). RDMA wait per Mac (the worker's `rdma` timer: from posting each exchange until the other Mac's data arrives, summed over the 128 exchanges; it includes waiting for the slower Mac and the next layer's command encoding, which runs inside that window) at 8 tokens: 4.80 / 3.40 ms at 2K, 5.20 / 3.05 ms at 8K, 4.20 / 5.95 ms at 32K; at 16 tokens 6.50 / 7.90 ms at 2K.
- Full verify: the server log's `verify` time (64-layer pass, vocabulary scoring, overlapped draft prep and host IPC).
- One-Mac reference: `v8_server.20261127-113616.log`, weights read per verify are 10.92 GB of model chunks plus 0.64 GB of vocabulary scoring (11.56 GB); at 8K add 0.25 GB of 8-bit cache (16 layers x 7,640 positions x 2,064 B), 11.81 GB. On the same 7,562-token prompt as the two-Mac 8K figure (HumanEval 1, 27 Nov 11:21), one Mac's 8-token verifies averaged 101.8 ms (23 verifies), about 116 GB/s. The earlier 2K figure, 102.2 ms median, gives about 113 GB/s.

*Table C1.* Placement detail with kernel names (served build, `T=8`).

| Work | Unit | Kernels and formats | Effective bandwidth |
| --- | --- | --- | --- |
| Mixers, 64 layers | GPU, `MTL4CommandQueue` + static `MTLResidencySet` | `vq2x16_mmT_lr_sg1_tl1` (layers 0-23), `lut4_mmT_lr_{sg1,2sg,4sg}_c` (24-63), `i8_mmT_lr_fr` (INT8 K/V), `gdn_gatesT_fr`; FP32 recurrence and softmax | 2K: 140.4 / 144.6 GB/s per Mac (280.8 combined, 82.6%); 8K: 281.0 (82.7%); 32K: 265.1 (78.0%) |
| Decode attention, 16 layers | GPU | `dec_attn_r4_tp2_T`, INT8 KV, 1,032 B per token per layer per Mac | 0.18 ms per 1K context; 2K to 32K cache growth (+501 MB per Mac) streams at 139.2 GB/s on Mac 2 |
| Prefill attention and mixers | GPU | FP8 x FP8 (e4m3) P x V fused with the merge, 2,048-key tiles (8 x 512) | compute-bound at 512 tokens (weight reads 29.7 to 23.6 GB/s); `gpu_mix` 2,639 to 4,189 ms per 4,096 tokens past about 12K |
| Prefill FFN | ANE | `WL3A8`: 3-bit indices expanded to INT8 on chip, INT8 x INT8, Hadamard rotation, `Ffn8_1io` zero-copy IOSurfaces | `ane_busy` 3,091-3,159 ms (Mac 1) and 3,330-3,488 ms (Mac 2) per 4,096 tokens |
| Decode FFN | GPU (`pure_gpu_ffn=1`) | `vq2x64_mmT_lr_sg1_tl1`, `2sg_tl`, online 1,024-wide FWHT, zero-copy write into `shm->send_buf` | Mac 1: 107.3 GB/s (29.70 ms); Mac 2: 115.0 GB/s (31.10 ms); 217.5 combined (64.0%); 210.7 at `T=16` |
| Vocabulary scoring | ANE | `LUT4` bonded single copy, `head_tp{0,1}_half.aimodel`, compile mode 2 | 2.269 ms alone (280.2 GB/s); 2.099 ms with ANE and GPU (302.9); 3.01 ms live (211.2) |
| Draft model | GPU | `lut4_mmT_lr_*_c`, `draft_i8_vec16_2r` (110 GB/s per Mac), `draft_gconv1_ss` + `rms_apply`, `draft_attn_ring`; 466.7 MB per Mac + 21.1 MB cache | 4.72 ms at 2K (197.7 GB/s); 4.95 ms with a full cache (197.1) |
| Residual, normalization, top-K | CPU NEON | `add3InPlaceInv`, `neonHalfTopK`, `neonRowArgmax` | 0.30-0.40 ms at `T=8`, 0.70 ms at `T=16` |

## Appendix D. Memory detail

Measured with `footprint -p`, `vmmap --summary`, `vm_stat` and the worker load logs right after a 32K prefill and decode (`anemll-forge-tp2/research/v8_prefill/results/28nov/tp2_bw_mem/raw_logs/05_hot_footprint_m6_m6b.log`). Units are GiB / MiB; Apple's 24 GB and 32 GB labels are 24 GiB and 32 GiB of physical memory (`sysctl hw.memsize`). Context limit `Lmax=98,304`.

- **Worker `phys_footprint`:** Mac 1 3.09 GiB (3,167 MiB, peak 3.18); Mac 2 2.88 GiB (2,948 MiB, peak 2.97). `IOAccelerator` 2.62 GiB on both: 2.26 GiB (2,316 MiB) attention cache (`K8` 768 + `V8` 768 + `Vf` FP8 768 + scales 12 MiB = 24 KiB per token per Mac), 55 MiB DeltaNet state, 20 MiB draft cache, about 290 MiB scratch. Plus 168 MiB IOSurface, shared memory (231 MiB on Mac 1 including the 208 MiB control block, 15 MiB on Mac 2) and 45-142 MiB malloc.
- **ANE weights (wired, `Owned physical footprint (unmapped) (neural)`):** Mac 1 3.36 GiB (3,443 MiB), Mac 2 3.73 GiB (3,818 MiB): eight `WL3A8` prefill FFN packages (2.90 / 3.26 GiB) plus `head_tp{0,1}_half` (0.30 GiB). Wired pages rose by 3.41 / 3.79 GiB when the workers loaded.
- **GPU weights in the page cache** (`mmap(PROT_READ, MAP_PRIVATE)` + `newBufferWithBytesNoCopy`): Mac 1 6.12 GiB, Mac 2 6.49 GiB: target `gpu/` 5.66 / 6.02 GiB (mixers 2.69, decode FFN 2.97 / 3.33) plus the draft model 0.47 GiB. Mapped files total 7.6 / 7.9 GiB, including the demand-paged 2.37 GiB embedding.
- **Network helper:** 18 MiB each.
- **API server (Mac 1):** 2.66-3.25 GiB: 1.53 `phys_footprint`, 0.90-1.49 ANE (the unused one-Mac `dflash2` and `head_T8`, loaded via `--draft` even with `TP2_GPU_DRAFTER=1`), 0.24 mapped. It grows by about 0.23 GiB per 7.4K-token cache snapshot.
- **On disk:** Mac 1 11.70 GiB (12.56 GB), Mac 2 12.41 GiB (13.33 GB).

## Appendix E. Socket-slowdown test records

All in `anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/review_tp2/DIAGNOSIS.md` and the folders it names: ANE alone and with the RDMA device open (`ab_m6b/`); live loop solo (`solo_m6b/`, `data_m6b/`); traffic from another process (`traffic_m6b/`); idle localhost and Thunderbolt sockets (`idle_socket/`); live two-Mac runs (`window2-6/`, `nocompute_peer/`); recovery with the helper (`HANDOFF.md`, 26 Nov 01:31).

## Appendix F. Sources, logs and reproduction

Paths are relative to the `ML_playground` folder.

**Records.**
- `anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/HANDOFF.md`: every implementation post and review, 25-28 Nov.
- `.../two_mac/README.md` and `PROPOSAL.md`: pipeline-split and dual-replica results, link measurements.
- `.../two_mac/review_tp2/`: `DIAGNOSIS.md`, `run_window{1..27}.out` and `window*/` (raw server and profiler logs), and the Pi session analyses `pi_session_1828`, `pi_sessions_0051`, `pi_session_0433`, `pi_session_0442`.
- `anemll-forge-tp2/research/v8_prefill/results/25nov/tp2/`, `.../26nov/tp2/`, `.../28nov/tp2_drafter/` (draft-model placement study, `raw_logs/01-08`) and `.../28nov/tp2_bw_mem/` (bandwidth and memory study, `raw_logs/03, 04, 04b, 05, 07`).
- `anemll-forge/docs/TP2_BENCHMARK_PLAYBOOK.md` (commit `f4c1462`): the matched one-Mac and two-Mac tables of section 5 and Appendix B; older tables in commit `09c0f84`.
- One-Mac timings: `v8_server.20261127-113616.log`; server log `/Volumes/SSD4TB/anemll-forge-research/coreai_seg_logs/v8_server.log`; one-Mac memory: `watchdog_v8_server.log` (27 Nov).
- Model card and deployment manifest: `anemll-forge-v8/research/v8_prefill/results/28nov/hf_tp2_c1/{model_card_README.md,tp2.yaml}`.

**Code.** Branch `RDMA-tp2` in `anemll-forge-tp2`, `research/v8_prefill/pipe/tp2/`: `tp2_worker.m`, `tp2_rdma_helper.c`, `tp2_mix_v2.metal`, `tp2_bridge.py`, `tp2_verify.py`, `tp2_fast_dispatch.c`, `export_tp2_64l.py`, `CONVERT_C1_TP2.md`.

**Reproducing a comparison.**
- **27 Nov matched run** (two Macs 13:01-13:08, one Mac 11:19-11:36): the playbook's launch section (`TP2_BENCHMARK_PLAYBOOK.md` @ `f4c1462`, section 4), run before the balanced draft model existed, so the workers loaded the 8,192 / 9,216 split. Explicitly: `TP2O_T=16 TP2O_M6_MODEL=/Users/anemll/tp2deploy/model64_c1_gpu8k/tp0 TP2O_M6B_MODEL=/Users/anemll/tp2/model64_c1_gpu8k/tp1 TP2O_M6_DRAFTER=/Users/anemll/tp2deploy/drafter_tp2/tp0 TP2O_M6B_DRAFTER=/Users/anemll/tp2/drafter_tp2/tp1 TP2_KA=1 TP2_KA_N=2500 TP2_DRAFT_SG=1 TP2_R20=1 TP2_PRE_KV=1 TP2_PROFILE=0 tp2/start_workers.sh`, then `start_tp2_c1.sh` with `TP2_GPU_DRAFTER=1 TP2_DYN_MIN_DEPTH=6 TP2_TOPC=6 TP2_TAU=1.2 TP2_EXTEND16=0 TP2_DRAFT_PROF=0`. The server banner shows `gpu_draft=1 draft_head=1`, and the logged draft took 8.5 ms. One Mac: model folder `v8_dec8ts_c1` with draft package `c1_jobB_gptq/dflash2_lut4_gptq_nohead.aimodel` (server log header, `v8_server.20261127-113616.log`); two Macs: `v8_server.20261128-003450.log`.
- **28 Nov served build:** the same launch with `drafter_tp2_bal/{tp0,tp1}`, the `start_workers.sh` default since 28 Nov 00:36.
- **Checksums** (`checksums/` next to this file, per-file SHA-256; list digest = SHA-256 of the sorted list): target halves as uploaded to Hugging Face at commit `0db72ffd889f` (LFS SHA-256, git blob IDs for small files; files unchanged since 27 Nov 11:45, before both runs), list digests `04c81aedcc4a626e` (rank 0) and `9d76761fbf1914cf` (rank 1); 27 Nov draft model `8a46e7434e9cfb49` / `5080eba667144c3d`; 28 Nov draft model `34b42eb3cc31c773` / `e64ae71a0348432b`, file for file identical to the Hugging Face copy. One Mac: model folder `v8_dec8ts_c1` (34 files, 10 GB) list digest `6fe4639d3b493200`; draft package `c1_jobB_gptq` (used by both runs) `69e4ec14843ab569`. No hash exists for the 27 Nov two-Mac worker binary (Appendix A).
- **Bench commands:** `tree_bench.py` on `realistic_v1.json` at 2K-96K, thinking off and on; cold-prefill rates from the server log's `prefill:` lines.
- **Results data:** [`data/`](https://github.com/Anemll/anemll-forge/tree/RDMA-tp2/docs/papers/tp2-two-mac/data) holds the prefill, decode-summary and per-task tables as CSV, parsed from the playbook's reference tables. The raw `tree_bench.py` outputs of the 27 Nov run went to `/tmp` and were not archived; `tree_bench.py` measures decode on the client, so the server logs' per-request rates differ slightly.
- Every live test window gates on an idle port 8765, takes both locks (`8765`, `m6b-ane`), restores the served build and checks the smoke checksum.
- Pi session numbers are parsed from `v8_server.log` with `review_tp2/pi_sessions_0051/parse.py`.

**Process.** Neon implemented the two-Mac system in its own worktree (branch `RDMA-tp2`); Claude reviewed each step, ran the gated live windows and owned the served port; results and reviews went to `HANDOFF.md`.

## Appendix G. Glossary

- **ANE:** Apple Neural Engine.
- **All-reduce:** an exchange in which both Macs send their partial results and each ends with the sum.
- **Cold prefill:** reading a prompt with nothing cached.
- **Gated DeltaNet:** a linear-attention layer that keeps a recurrent state instead of a growing cache.
- **Speculative decoding:** a small draft model proposes several tokens and the full model checks them in one verify call.
- **Tensor / pipeline parallelism (TP2 / PP2):** splitting every layer across two machines, or splitting the stack of layers between them.
- **Token-weighted speed:** total tokens generated divided by total time over a task set.
- **Tokens accepted per verify:** how many draft tokens one verify call keeps, on average.
