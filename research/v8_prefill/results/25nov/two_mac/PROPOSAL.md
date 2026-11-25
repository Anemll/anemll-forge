# Two M6 Macs (32 + 24 GB) for forge V8: analysis of TP2_RESULTS and proposals (25 Nov 2026)

Input: `tb4-rdma-enabler/bench/tp2/TP2_RESULTS.md` (25 Nov, the tb4-rdma-enabler session), read against forge's own
measured costs. All projections below are estimates from those numbers, not measurements, unless marked measured.

## 1. What TP2_RESULTS shows, and what it does not

- **Measured there:** one Qwen-size VQ3 MLP (100 MB) split across the two Macs gives 1.56-1.58x at T=1 and 1.50x at
  T=8. The network is cheap: an 8-row exchange is 21 us bare, 32 us with the scalar pack and sum.
- **The limit is per ANE call, not the link.** Each call pays a fixed cost: about 196 us through Core AI, about 176 us
  on the private direct path, about 140 us non-bonded. The dispatch floor is 75 us, so about 95 us is program start
  and first weight fetch.
- **Why 1.56x overstates the gain for forge.** forge does not run one MLP per call. The served 8-row verify at 2K-16K
  is 16 ANE calls of 4 layers each (about 85 ms, about 9.9 GB streamed; `DECODE_GPU_ATTENTION.md`). Tensor
  parallelism needs a sync after every mixer and every MLP, so 128 calls per verify instead of 16. Each extra call
  boundary costs about 0.2-0.25 ms (the peer's fixed cost; forge's own `dvba` fusion saved 0.25 ms per boundary).

## 2. forge baseline (served V8, single M6)

| Path | Measured | Bound by |
|---|---|---|
| Decode verify, 8 rows, 2K-16K | ~85 ms (16 calls) | ANE weight stream, ~100-120 GB/s |
| Decode cycle, 2K | ~108 ms (verify + draft ~13 ms + host) | as above |
| Decode cycle, 64K / 95K | 141 / 149 ms | ANE stream + GPU attention |
| Prefill, 2K / 32K / 95K | ~700-750 / 520 / ~390 tok/s | ANE FFN at 2K, GPU attention from 32K |

Prefill runs 128-row calls with the ANE (FFN) and GPU (mixers) working concurrently. Per 128 rows: ANE 64 x 2.88 ms,
GPU 48 x 2.57 ms DeltaNet + 16 x (2.95 + 0.255 ms per 1K keys) attention (`prefill_model.py`).

Byte split per layer (from `chunk_L00-03` = 567 MB): MLP 100 MB (70%), mixer about 42 MB (30%).

## 3. Options

### A. Pipeline parallel prefill (PP2). Recommended first.

- **Layout.** m6 runs layers 0-31, m6b runs 32-63 (each half has 24 DeltaNet and 8 attention layers, so the stages
  balance at every context).
- **Flow.** Chunk c goes through m6, its 128-row hidden state (1.3 MB) goes over RDMA, and m6b runs chunk c while m6
  starts chunk c+1. Attention KV and DeltaNet state stay local to the Mac that owns the layer.
- **Decode stays on m6, unchanged.** m6b streams its KV rows back as each chunk finishes (8 attention layers, about
  16 KB per token: 0.5 GB for a 32K prompt, about 0.13 s at 4.3 GB/s, overlapped), plus the DeltaNet and conv states
  at the end (about 40 MB, about 10 ms) and taps 33/47/61 for the drafter.
- **Projection.** N chunks through 2 stages: speedup 2N / (N + 1). 2K (16 chunks): about 1.8x. 32K and 95K: about
  1.9x. Link cost 0.3 ms per chunk against a ~90 ms stage. Each ANE also runs half as long, so less heat throttling
  on long prompts.
- **Cost.** Runtime only. m6b loads the existing `chunk_L32-39` .. `chunk_L56-63` packages and the matching GPU tables
  (about 6 GB of 24 GB); no new export. Same programs, same inputs, so prefill logits should match the single-Mac
  checksum bit for bit, which makes validation easy.

### B. FFN-only tensor parallel decode (mixers replicated). DROPPED after review, see section 6.

- Each Mac runs every mixer in full and half of every MLP: one sync per layer (64 per verify). One ANE call per layer:
  add the two MLP partials, mixer, residual, norm, half MLP. KV, DeltaNet state and GPU attention stay replicated, so
  the tree and state logic is unchanged.
- Bytes per Mac: 30% + 70% x 0.53 = 67% (0.53 because the 17-block mid Hadamard splits 9 / 8).
- Projection at 2K (verify = streaming x 0.67 + 64 x (f + 0.021 ms) + ~1 ms jitter):

  | Per-sync cost f | Verify | Cycle | Decode tok/s |
  |---|---|---|---|
  | 0.25 ms (Core AI today) | ~73 ms | ~96 ms | +13% |
  | 0.20 ms | ~70 ms | ~93 ms | +16% |
  | 0.10 ms | ~63 ms | ~86 ms | +25% |
  | 0.05 ms | ~60 ms | ~83 ms | +30% |

- No gain from the GPU attention at 64K+ (it is replicated).

### C. Full tensor parallel decode (Megatron: heads and channels)

- 128 syncs per verify. DeltaNet split by heads (q/k 8 of 16, v 24 of 48), attention by KV heads (2 of 4) with its
  KV, MLP by channels. Bytes per Mac about 52%; per-Mac KV and GPU attention halve.
- Projection at 2K: f = 0.20 ms gives a verify of ~72 ms and +13%; f = 0.10 ms ~60 ms and +31%; f = 0.05 ms ~53 ms and
  +42%. It beats B only when f is below about 0.16 ms at short context; at 64K+ it also halves the GPU attention
  (about 24 ms per verify step at 64K), so its edge grows with context.
- Cost: new sharded exports for all 64 layers on both Macs, sharded GPU attention tables, a lockstep runtime, sharded
  state for the tree and the snapshots. The largest build of the options.
- Add-on for B or C: split the verify head and the drafter head by vocabulary (merge top-k only), about 2-3 ms per
  cycle.

### D. Two independent servers (data parallel)

- m6b runs its own forge copy (about 11 GB build + 1.2 GB GPU tables + 1.8 GB drafter + KV: fits 24 GB to roughly
  64K). 2x aggregate for two Pi sessions or subagents, 1x for one stream. No model work.

### E. Parallel speculation on a replica

- m6 verifies the drafter's tree8 while m6b verifies a prompt-lookup chain (or a second tree) on the same prefix; keep
  whichever accepts more. Unlike the single-Mac lookup gates, lookup no longer displaces the tree, so it costs no
  cycle time.
- State sync when one side wins: its accepted rows' pending tape, conv rows and KV (about 13 MB, about 3 ms), hidden
  behind the 13 ms draft phase.
- Gain is workload-dependent: on one Mac the gated lookup already gave code +27% (sampled) to +92% (greedy) and agent
  +5-11%, but about 0 on long Pi sessions. It can be estimated offline from existing `LOOKUP_OBSERVE=1` logs before
  any build.

### Low value or rejected

- **TP prefill:** at 128 rows each sync moves 1.3 MB (about 0.3 ms), 128 per chunk, about 40 ms against a ~90 ms half
  chunk: about 1.3-1.4x, below PP2's ~1.9x.
- **PP2 decode for one stream:** the halves run one after the other, 1.0x. Only worth it for memory (KV split for
  192K+) or two streams in flight.
- **Drafter on m6b:** the draft needs the verify's taps, so it cannot overlap; forge measured that no drafter placement
  reaches 1%.
- **Split-K GPU attention across Macs:** only past 64K, about 8% of the cycle; part of C anyway.

## 4. The gate for decode: the per-sync cost f in a dependent chain

The whole decode case (B, C) hangs on f. Cheap tests on the existing rig, forge stopped on m6:

1. **G1, chain cost.** K = 4 dependent half-MLP calls with an exchange between each, against one call holding 4 full
   MLPs. Gives f directly, including the CPU wake on the RDMA completion. If f stays at 0.2 ms or more, decode TP is
   +13-16% and goes behind A.
2. **G2, ANE chaining.** The peer's untried `_ANEChainingRequest` / `kANEFEnableFWToFWSignal` path (prepare once,
   signal buffers). If it brings f under about 0.1 ms, B becomes +25% and C +31% or more.
3. **G3, no CPU sum.** The next call takes both partials as inputs and adds them on the ANE; the ANE output IOSurface is
   the RDMA buffer. The 8-row sync becomes the 21 us exchange alone.

## 5. Recommended order

1. **A (PP2 prefill) prototype**, offline in a forge-stopped window: 2K / 8K / 32K tok/s and a logit checksum equal
   to single-Mac prefill. Largest certain gain, no new export.
2. **G1-G3** on the tb4-rdma-enabler rig, in parallel (needs an m6 ANE window too).
3. **Decode:** B if f is about 0.1-0.2 ms (simpler, same gain as C there); C if chaining brings f below about 0.1 ms or
   long-context decode is the priority. E for code-edit workloads after the offline estimate.
4. **Memory:** A, B and C all reduce what m6 holds alone. With C or PP2-style KV split, 192K fits across 32 + 24 GB.

## 6. Revision after an outside review (25 Nov, evening)

An outside review checked this proposal against the V8 code, the U2 timing split, `tp2_mlp.c` and the 27.3 private
ANE header dump. Checked against the cited sources:

- **B is overstated by about 2x. Accepted, B dropped.** Sections 3B and 3C used byte shares (MLP 70%). The measured
  4-layer group at 8 rows (`results/20nov/README.md`, U2) is 4 FFNs 2.998 ms, 3 DeltaNet mixers 1.758 ms, attention
  0.958 ms at 8K / 1.729 ms at 32K: the mixers take about 48% of the time at 8K. Redone: B is about +7-9% at
  f = 0.20-0.25 ms and fades with context. Full TP2 now wins over B at any f up to about 0.24 ms (8K) or 0.34 ms
  (32K+). If sharded exports are ever built, build full TP2, and only if f reaches about 0.10 ms (+26-27%).
- **G2 needs MIL. Accepted.** Core AI programs cannot be loaded through `_ANEClient` (`precompiledModelChecksDisabled`
  is 0), so any private dispatch path needs CoreML-compiled MIL. First test (G2a): Qwen-size VQ3 2x64 + pcs as MIL,
  T=8 speed against Core AI. Then (G2b): pre-queued `_ANERequest`s across distinct layer programs with
  `_ANESharedWaitEvent` / `_ANESharedSignalEvent` (IOSurfaceSharedEvent, in the dump), against loopback chaining.
  Caution: forge serves Core AI packages, so the shared-event path, including its possible use for the 0.65 ms
  ANE-to-GPU round trip, would mean moving forge's ANE dispatch to the private API.
- **PP2 gotchas. Accepted.**
  1. A 128-row hidden state is 1.25 MiB; four posted receives (5 MiB) hit librdma's 4 MiB limit. Send 64-row blocks
     (640 KiB) and add credit flow control (UC drops a message if no receive is posted).
  2. Warm follow-ups: decode on m6 changes every layer, so before a PP2 continuation m6 pushes L32-63 DeltaNet and
     conv states (about 38 MB, about 9 ms) and the KV rows written since m6b's last prefill. Keep prefills under
     512 tokens on m6 alone.
  3. For PP2 alone, m6b loads only the prefill FFN entries (`coreai/strip_functions.py`), about 8 GB in all at 96K.
  4. m6b sends back the final hidden state; the head runs on m6 (bit-identical logits).
- **E upgraded to a dual-branch tree. Accepted as the zero-export decode path, with two corrections.**
  - **The idea:** m6 verifies tree A (top-7), m6b verifies tree B (further branches from the same drafter pass, a
    tree spec under 200 B over RDMA), both on the served 8-row entries. On a lookup match m6b runs lookup instead.
    Sampled acceptance stays lossless over the union tree (the served `walk_sampled`).
  - **Correction 1:** the cited A3 gain (+8.6% realistic / +10.2% long session, `results/22nov/PAPER_SWEEP.md`) is
    the best 7 nodes picked in hindsight from the target's own distribution, not the gain of verifying 14 nodes.
    The better evidence is the width sweep (`TREE_VERIFY.md` 5.1): widths 9-16 netted at most +1.6% over tree8 at
    8K after an 8-10% verify cost, so 16 rows hold roughly +10% gross tok/verify. A second Mac removes that cost.
  - **Correction 2:** each tree must hold the ancestors of its nodes. Tree B repeats some of tree A's spine, so the
    union is fewer than 14 unique nodes. The offline E0 replay must enforce this.
  - **Correction 3 (role conflict):** the dual tree needs a full 64-layer decode replica on m6b, while stripped PP2
    keeps only the L32-63 FFNs. Doing both means full packages on m6b: one longer compile, still inside 24 GB.
- **Revised order:**
  1. E0, offline, on `treelog_s21` / `treelog_lgo21`: CPU only, no forge window.
  2. PP2 prefill prototype, in forge-stopped windows.
  3. G1-G3 on the tb4-rdma-enabler rig, after Anemll approves the handoff.
  4. Full TP2 only if G2 reaches f of about 0.10 ms or less.

## 7. Update from the peer's measured launch cost (TP2_RESULTS.md, 25 Nov 14:12 PST)

- **f measured:** one ANE call costs a ~62 us launch, +53 us if bonded, +17 us for the first weight layer and +15-20 us
  for Core AI's runtime: about 135-150 us per Core AI call, about 80 us per private non-bonded call. Layers inside a
  call add only their weight bytes. The earlier 170-195 us was an overestimate (2 x half - full).
- **Effect on full TP2 decode (section 6 table):** with a C driver, Core AI f of about 0.14 ms lands between the
  0.10 and 0.20 rows, roughly +20% at 8K and +29% at 64K. Private non-bonded (f about 0.08 ms) is roughly +29% at
  8K and +37% at 64K. forge's measured 0.25 ms per boundary includes its Python orchestration, so the runtime would
  have to be C to reach these.
- **MIL weight copies (Anemll's question):** checked in this M6's aned cache (44 HWX files from today):

  | Compile path | Compiler flags in the HWX | HWX size vs weights |
  |---|---|---|
  | Core AI, mode 2 | bonded only | 1.0x |
  | CoreML `.mlmodelc` (MLModel) | non-bonded only | 1.0x |
  | Private `_ANEInMemoryModel`, default options | bonded + non-bonded in one HWX | 1.67x |
  | Private, `kANEFDisableBondedNetworksKey` | non-bonded only | 1.0x |

  The peer measured the same sizes (280 vs 168 MiB) and no speed loss for non-bonded. So the MIL path should compile
  with `kANEFDisableBondedNetworksKey`: one weight copy. Whether the ANE wires both variants of a default build was
  not measured; with non-bonded only it cannot.
- **Chaining is blocked:** `prepareChainingWithModel:` fails (code 15) until the `enableChaining` load flag is found.
  G2b (shared-event pre-queuing) stays the open way to cut f below 0.08 ms.
- **PP2 transport (measured 25 Nov, `raw/net_bench_tcp.txt`):** TCP over the TB IP link moves 640 KiB blocks at
  4.34 GB/s (0.15 ms each), a 540 MiB burst at 4.72 GB/s, and a 10 KB ping-pong in 73 us. PP2 uses TCP; RDMA is
  only needed for decode syncs.

## 8. E0 result: dual-branch tree, offline (25 Nov, `e0/`)

Replay of 4,529 logged sampled cycles (`treelog_s21`, `treelog_lgo21`), CPU only. The served baseline reproduced
exactly (4.0832 / 4.0750 tok/verify), and Monte Carlo runs of `walk_sampled` agree with the scoring formula within
one standard error. Each Mac verifies at most 8 rows, ancestors included. LB = lower bound (nodes below a node only
Mac B verifies count 0); HY = unbiased estimate scored against the realized output.

| Tree B on the second Mac | s21 (2K-32K) | lgo21 (code / agent / math / chat) |
|---|---|---|
| a: greedy from drafter scores (LB / HY) | +4.11 / +6.12% | +4.01 / +5.95% |
| d: lookup chain when a proposal exists, else a (LB / HY) | no lookup data | +6.65 / +18.29% |
| d on lgo21 code prompts (LB / HY) | | +12.44 / +42.47% |
| d on lgo21 agent prompts (LB / HY) | | +4.34 / +10.60% |
| oracle bound (hindsight) | +11.50% | +12.44% |

- Tree B spends 4.4-4.6 of its 8 rows on copies of tree A's ancestors, so the union holds about 11.5 unique nodes.
- These are tokens per verify. The state copy from the winning Mac (KV rows, DeltaNet tape, conv rows, drafter
  features) is not modeled; it is meant to hide inside the ~13 ms draft phase.
- Reading: without lookup the dual tree is a modest +4-6% for zero new exports. With lookup on Mac B it is +10-42%
  on agent and code work, the case where single-Mac lookup gates failed because lookup displaced the tree.
