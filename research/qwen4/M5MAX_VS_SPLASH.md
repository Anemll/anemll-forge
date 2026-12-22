# Qwen4-35B-A3B on the M5 Max: forge vs Splash (18 Dec 2026, updated 21 Dec 2026)

> **`v0.2.4` Update (21 Dec 2026 — `c-optimize` NAX INT8 Prefill + 1-Bit Head + Verify Kernels):**
> Porting `Q4H_I8_PREFILL=15`, `Q4H_HEAD1B=1`, `Q4H_QSA_SORTED=1`, `Q4H_SPLIT_COMMIT=1`, `Q4H_VROW=1`, `Q4H_HC_VROW=1`, and `Q4H_EH_Q8=1` onto `nax_resident_opt` pushed M5 Max well past the original `+10%` prefill-over-Splash goal (matched single-binary A/B on the same M5 Max 128 GB, FP16 KV, `PASSKEY 2/2 PASS`):
>
> | Benchmark | `v0.2.3` Stock | **`v0.2.4` (`c-optimize`)** | Gain vs `v0.2.3` | vs Splash (`Q8_0`) |
> |---|---:|---:|---:|---:|
> | **4K Prefill** | 5,044 tok/s | **5,798.5 tok/s** | **+15.0%** | **+16.8%** (vs 4,964) |
> | **16K Prefill** | 4,646 tok/s | **5,613.5 tok/s** | **+20.8%** | **+18.6%** (vs 4,733) |
> | **Decode (`tetris`)** | 346.9 tok/s (16.7 ms) | **397.5 tok/s** (15.1 ms) | **+14.6%** | **+33.4%** (vs 298) |
> | **Decode (`c11`)** | 209.4 tok/s (15.6 ms) | **235.3 tok/s** (13.5 ms) | **+12.3%** | **+30.0%** (vs 181) |
> | **Post-4K Decode** | 309.9 tok/s | **363.1 tok/s** | **+17.2%** | — |
>
> See [`M6_C_OPTIMIZE.md`](M6_C_OPTIMIZE.md) for the full env-var matrix, quality/KL ablations, and kernel notes. The sections below preserve the original 18 Dec 2026 `m5max-35B` (`v0.2.3`) study.

Branch `m5max-35B` (worktree `anemll-forge-35b-m5max`, from `qwen4-35B` at b80873b). Goal: forge 10 % faster than
Splash on the M5 Max (h17c, 40-core NAX, 128 GB), decode and prefill. Status: decode goal met; prefill went from
24-33 % behind Splash to parity or slightly ahead at every size, the 10 % prefill margin is not reached.

## Setup

- forge: `AnemllForgeMac -hybrid_full -autoexit -ane_layers 0 -mtp 7 -moe_cache_mib 24000 -max_ctx 65536`,
  resident, FP16 KV, IQ2_S GGUF + engram, warm runs (run 2+), `build_m5max/bench.sh`.
- Splash: checkout `ML_playground/splash` at 847c53d8 (3 Dec), `ggml-org/Qwen4-35B-A3B-GGUF:Q8_0` + Dflash2
  drafter, the server on port 8815; same prompt texts over HTTP (`build_m5max/splash_bench.py`), Splash's own
  `prompt_per_second` / `predicted_per_second`, a unique system line per prefill run so nothing is cached.
- The two engines run different quantizations of the same model (forge IQ2_S, Splash Q8_0).
- Thermal and power decide the numbers on this machine:
  - sustained back-to-back runs drop both engines by up to 35 % while `thermal=nominal` is still reported; rest
    45-90 s between runs (`COOL=`), at most 3 runs per launch;
  - kernels shorter than about 1 ms measured cold run at a lower GPU clock (a micro-benchmark needs 30+ repeats);
  - on a 30 W charger the battery drained and macOS power-limited everything; use 100 W or more.
- Token hashes are not a reliable check here: decode hashes vary from launch to launch even with every change of
  this branch switched off, and prefill answers sit on a near-tie token at 4K. `build_m5max/check.sh TAG` checks
  the answer text instead (passkey, rate and section number).

## Results (tok/s)

Prefill, back to back per size in the same thermal state (18 Dec, 3 runs each, 75 s rests; forge = warm runs):

| prefill | forge at branch start | forge now | Splash | forge now vs Splash |
|---|---|---|---|---|
| 4K (4,067 tok) | 3,570 | 5,032 | 4,964 (best 4,990) | +1 % |
| 8K | 3,380 | 4,973 | 4,922 (best 4,947) | +1 % |
| 16K | 2,940 | 4,737 - 4,897 | 4,733 (best 4,755) | 0 to +3 % |
| 32K | 2,555 | 4,451 - 4,548 | 4,466 (best 4,601) | about even |
| 64K | 2,055 | 4,221 - 4,322 | 4,177 (best 4,310) | about even |

Answers correct in all 15 forge runs. Decode:

| decode | forge | Splash |
|---|---|---|
| tetris (511 tok) | 310 - 365 | 298 |
| c11 (511 tok) | 207 - 228 | 181 |
| right after the prefill prompts | 214 - 334 | 157 - 251 |

The forge decode ranges are run-to-run thermal spread, not a code change (the decode path is unchanged except for
sparse QSA at long context, 132 -> about 210 tok/s after the 64K prompt).

## What changed on this branch (all default on the M5 Max resident configuration)

| change | switch | effect |
|---|---|---|
| Top-512 sparse QSA on NAX, from 2,048-token prompts | `Q4H_NAX_QSA_SPARSE`, `_PROMPT` | prefill no longer slows with context; decode after 64K 132 -> ~210 |
| Tensor sparse prefill attend (`qsa_attend_sparse_prefill_nax`) | `Q4H_NAX_QSA_TENSOR` | 32K 3,975 -> 4,488; attend 1,312 -> 595 ms |
| M3U pipelined-12 GDN recurrence for chunks of T >= 256 | `Q4H_NAX_GDN` | 4.25 -> 2.35 ms per layer at 4K |
| Packed 64-route MoE tile on the resident path (was iOS only) | `Q4H_MOE_PACKED` | 4K MoE 360 -> 264 ms, +9.6 % |
| Dense projections through MPS FP16 GEMM, FP16 weight cache | `Q4H_NAX_MPS`, `_WCACHE_MB` | +7.5 % and +0.8 % at 4K |
| FP16 normalized streams in the mHC mix | `Q4H_NAX_HC_F16` | +2 % at 4K |
| mHC down / up through MPS with FP16 gate logits | `Q4H_NAX_HC_MPS` | +3.3 % at 4K |
| Prefill scratch arena kept between prompts | `Q4H_NAX_KEEP_SCRATCH` | -30 ms per prompt |

Two things worth knowing about the port:

- The sparse path needed one real fix: `qsa_prep_q_kernel` packs NAX prefill queries as `[kvh, T_pad8, 8, 256]`,
  the M3U kernel read `[T, 16, 256]`. Without it answers degrade from 8K on while a substring passkey check passes.
- The block selector (`qsa_index_select_batch_m3u_t`) emits through an atomic counter and fills with arbitrary
  zero-score blocks, so sparse prefill is not bit-reproducible (Splash's answers also vary at 64K).

## Kernel comparison at 4K (GPU ms)

Splash: `decode-profile build/splash.metallib <model> --prompt-tokens 4096`. forge: `Q4H_PROFILE_PF=1` stages and
the repeat hooks (`Q4H_MOE_REP`, `Q4H_HC_REP`, `Q4H_QSA_REP` dispatch one stage 5 times; the difference / 4 is its
cost and the data stays valid, which skipping a stage does not give).

| stage | forge start | forge now | Splash |
|---|---|---|---|
| routed MoE + shared expert | 380 | 250 | 238 |
| dense projections | 306 | ~165 | 273 (includes its mix projections) |
| hyper-connection mix | ~195 | ~140 | 98 + part of the 273 |
| GDN recurrence | 141 | ~82 | 88 |
| QSA attention | 73 | ~60 | 55 |
| total GPU | 1,086 | 768 | 768 |

Wall time per 4K prefill is 808 ms for forge: layers 778, head 8, MTP catch-up 21.

## Where the ceiling is

- MPS FP16 GEMM reaches 32 TMAC/s on this GPU (2048 -> 12288, T = 4,067: 3.17 ms). forge's NAX dense tile did 22,
  Splash's 26. Dense projections are now at that ceiling.
- A tensor tile that stages (dequantizes) its weights in threadgroup memory tops out at 23-24 TMAC/s whatever
  its shape (tokens 64-256, rows 16-128, K step 32-128, 4 or 8 simdgroups); with both operands in device memory
  27-28. The packed MoE gate / up runs at about 22 with IQ2 dequant and an 89 % tile fill, so it is at its ceiling;
  MPS speed would need the expert weights resident as FP16 (about 64 GB).
- What is left is memory traffic: sparse-attention key / value gathers (about 1 MB per token per layer with FP16
  KV; Splash's INT8 KV halves it), the FP32 residual streams read and written by every mix, FP32 projection
  outputs, and the MoE pack / reduce passes.

## What did not help

- Every pre-existing prefill knob at 4K (`QSA_KEYS`, `HC_FUSE`, `MHC_T8_VEC`, `HC_SK2`, `MM64X64`, `MOE_GU_F16`,
  `MOE_GU_NR`, `MOE_DN_FP`, `FUSED_RTG`, `MMA_HALF_B`, `QSA_NORM64`): within +-1 %. `HC_WIDE=1` is 16 % slower,
  the wide down or the direct up alone change nothing.
- The MPS mix with FP32 gates (`Q4H_NAX_HC_MPS=2`): no gain; the FP16-gate version is the one that pays.
- Splash's INT8-activation projection is not where its speed came from: its own benchmark on this Mac shows
  -4 % for Q8_0 weights.
- Sharing the attention gather across 8 tokens by merging two query blocks' lists: the lists differ per query
  block, so the QK / PV work per token grows by the non-overlap; not tried.

## Decode (18 Dec)

Cycle at short context (tetris, MTP7): 16.3-16.7 ms = verify 12.2-12.5 (8 rows through 40 layers and the head) +
drafter 3.5 (7 steps of 483 us) + 0.6 other; 5.7-5.8 tokens committed per cycle, 77-78 % of drafts accepted.

Verify by stage, forge `Q4H_PROFILE_40L=1` (T = 8) against Splash's `decode-profile` B1 cycle (ms per cycle):

| stage | forge | Splash |
|---|---|---|
| routed MoE gate / up + down | 4.48 + 2.49 | 5.03 + 2.48 |
| dense projections (GDN, QSA, shared expert) | 2.36 + 0.90 + 1.07 | 7.1 |
| hyper-connection mix | 2.18 | ~1.5 |
| GDN recurrence | 0.70 | 0.98 |
| router | 0.56 | 0.54 |
| drafter | 3.5 (7 sequential MTP steps) | ~0.5 (one DFlash2 pass) |
| whole cycle | 16.3-16.7 | 19.3 |
| tokens per cycle | 5.7-5.8 | 3.2 |

- The prefill changes do not carry over to the verifier: they are throughput paths gated at T >= 256 / 2048, and
  the 8-row verify is bound by weight dequant and dispatch latency (the cycle takes 10.5 ms with 4 rows, 12.7 with
  8). `Q4H_NAX_MPS=6` (verify projections through MPS): cycle unchanged at 16.7 ms.
- The long-context growth was the drafter, not the verifier: blk.40's attention was dense over the whole context
  on the Max (12 us per draft step at short context, 95 at 16K, 388 at 64K). The indexed (top-512) drafter
  attention already existed for the M3 Ultra and the iPhone duo preset; it is now on for the wide resident NAX
  configuration (`Q4H_MTP_SPARSE=0` disables): after the 64K prompt draft_attn 359 -> 130 us, drafter 7.2 -> 5.5 ms
  per cycle, cycle 22.0 -> 20.9 ms, answers correct. Verify attention was already sparse (1.13 ms per cycle, flat).
- Largest remaining decode stages: MoE gate / up + down in the verify (7.0 ms, dequant-bound: 64 routes hit about
  60 distinct experts, each weight is dequantized for one or two rows), the drafter head (`head+q40+am`, 200 us per
  step = 1.4 ms per cycle, 42 % of the drafter), the mix (2.2 ms against Splash's 1.5).

## K8 / KV8 (18 Dec)

The sparse paths (tensor prefill attend, verify-decode attend, drafter) take `-kv_fmt k8 | kv8`
(`qsa_attend_sparse_prefill_nax_k8/_kv8`, `qsa_gate_split_indexed_batch_k8/_kv8`). INT8 keys are staged as INT8,
64 per step in the 16 KiB an FP16 step needs for 32: half the QK and softmax steps per query block. KV8 stages its
values the same way; K8 passes its FP16 values through the same 16 KiB in two halves (two PV per step). The byte
count of the gather was not the bottleneck (K8 with FP16 staging ran at FP16 speed), the step count was.

Prefill tok/s (FP16 and Splash from the earlier back-to-back run of the day, KV8 measured later; not re-measured
alongside):

| prefill | forge KV8 | forge FP16 | Splash (INT8 KV) | KV8 vs Splash |
|---|---|---|---|---|
| 4K | 5,127 - 5,151 | 4,786 - 4,847 | 4,849 - 4,942 | +4 % |
| 8K | 4,877 - 5,074 | 4,827 - 4,849 | 4,793 - 4,811 | +4 % |
| 16K | 4,993 - 5,062 | 4,783 - 4,903 | 4,634 - 4,718 | +7 % |
| 32K | 4,657 - 4,780 | 4,522 - 4,666 | 4,390 - 4,507 | +6 % |
| 64K | 4,519 - 4,566 | 4,377 - 4,423 | 4,253 - 4,433 | +5 % |

32K in one session: KV8 4,657 - 4,782, K8 4,614 - 4,734, FP16 4,541 - 4,661. Decode cycle after the 64K prompt
under KV8: 38 ms before sparse KV8, 20.0 - 20.2 ms now. A shader compile error in the tensor library is silent
(one `Metal 4 NAX dense compile failed` WARN line, then about 960 tok/s at every size): grep the log for it.

## Decode by content type (18 Dec, 511 tokens, tok/s)

`-prompt math|travel|data|story|spanish|sql|python|json` (`hybridContentPrompts`), the same texts in
`build_m5max/splash_bench.py`. Percentages use the midpoint of each range.

| content | forge FP16 | forge KV8 | Splash | FP16 vs Splash | KV8 vs Splash |
|---|---|---|---|---|---|
| tetris | 354 | 336 | 291 - 299 | +20 % | +14 % |
| JSON | 329 | 267 - 295 | 235 - 266 | +31 % | +12 % |
| math | 267 | 225 - 288 | 233 - 252 | +10 % | +6 % |
| SQL | 242 - 257 | 229 - 236 | 196 - 218 | +21 % | +12 % |
| CSV data | 247 | 232 - 234 | 204 - 211 | +19 % | +12 % |
| C11 | 226 | 228 - 229 | 176 - 191 | +23 % | +25 % |
| prose | 204 | 183 - 193 | 173 - 181 | +15 % | +6 % |
| Spanish | 162 | 155 | 149 - 156 | +6 % | +2 % |
| travel | 142 - 146 | 128 - 144 | 113 - 117 | +25 % | +18 % |
| story | 123 - 130 | 127 - 130 | 122 - 132 | 0 % | +1 % |

KV8 decode is slower than FP16 on most content at short context (fewer drafts accepted on the KV8 token stream;
the JSON cycle also rose to 18.9 - 19.5 ms, not investigated).

## Next (each 1-4 %, the 10 % margin needs several)

1. Done: INT8 KV for the sparse attend (section K8 / KV8).
2. FP16 projection outputs into the GDN / QSA kernels (halves the 200 MB qkv write and its reads per layer).
3. Fuse the MoE reduce into the next layer's combine; write MoE down outputs straight from the cooperative tensor.
4. Router logits + top-k (0.55 ms per layer, Splash 0.13).
5. Decode at long context: the sparse decode scorer.
