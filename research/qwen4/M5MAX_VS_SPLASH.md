# Qwen4-35B-A3B on the M5 Max: forge vs Splash (18 Dec 2026)

Branch `m5max-35B` (worktree `anemll-forge-35b-m5max`, from `qwen4-35B` at b80873b). Goal: forge 10 % faster than
Splash on the M5 Max (h17c, 40-core NAX, 128 GB), decode and prefill. Status: decode goal met at short context;
prefill not met (see the table). Work in progress.

## Setup

- forge: `AnemllForgeMac -hybrid_full -autoexit -ane_layers 0 -mtp 7 -moe_cache_mib 24000 -max_ctx 65536`,
  resident, FP16 KV, IQ2_S GGUF + engram, warm runs (run 2+), `build_m5max/bench.sh`.
- Splash: checkout `ML_playground/splash` at 847c53d8 (3 Dec), `ggml-org/Qwen4-35B-A3B-GGUF:Q8_0` + Dflash2
  drafter, the server on port 8815; same prompt texts over HTTP (`build_m5max/splash_bench.py`), Splash's own
  `prompt_per_second` / `predicted_per_second`, a unique system line per prefill run so nothing is cached.
- The two engines run different quantizations of the same model (forge IQ2_S, Splash Q8_0).
- Thermal and power matter: back-to-back sets drift to `thermal=fair` (3-10 % slower), and on 18 Dec the battery
  drained to 6 % on AC under sustained load, after which macOS power-limited every number. Cool between runs
  (`COOL=30`) and check `pmset -g batt` before trusting a set.

## Results (tok/s)

| | forge baseline | forge now | Splash | forge now vs Splash |
|---|---|---|---|---|
| prefill 4K (4,067 tok) | 3,570 | 3,744 | 4,940 | -24 % |
| prefill 8K | 3,380 | 3,600 | 4,870 | -26 % |
| prefill 16K | 2,940 | ~3,200 | 4,530 | -29 % |
| prefill 32K | 2,555 | 2,907 (before the GDN change) | 4,340 | -33 % |
| prefill 64K | 2,055 | 2,866 (before the GDN change) | 4,200 | -32 % |
| decode, tetris (511 tok) | 355 | 355 | 298 | +19 % |
| decode, c11 (511 tok) | 226 | 226 | 181 | +25 % |
| decode after the 64K prompt | 132 | 207 | ~215 | -4 % |

"forge now" = commits bae3d57, a6de67a, 65dac60. 32K / 64K with both changes together still need a clean run
(the battery cut the last set short).

## What changed on this branch

1. **Top-512 sparse QSA on NAX** (the M3U path, default for prompts >= 16K tokens). On NAX the prefill attention
   kernel attended densely over every prior key, so prefill and decode both slowed with context; Splash and the
   M3 Ultra path use the model's block indexer. Porting it needed one real fix: `qsa_prep_q_kernel` packs NAX
   prefill queries as `[kvh, T_pad8, 8, 256]`, the M3U sparse kernel read `[T, 16, 256]`. Without the fix answers
   degrade from 8K on (wrong sections, "garbled text") while the substring PASSKEY check still passes.
   `Q4H_NAX_QSA_SPARSE=0` disables; debug modes 2 / 4 / 8 = prefill only / decode only / index only.
2. **M3U pipelined-12 GDN recurrence on NAX** for prefill chunks of T >= 256: 4.25 -> 2.37 ms per layer at 4K,
   token hashes at 4K / 8K / 16K identical to the previous kernel. `Q4H_NAX_GDN=0` disables.

## What did not help

- Every existing prefill knob, one at a time at 4K, cooled, hashes identical: `Q4H_QSA_KEYS=128`, `HC_FUSE`,
  `MHC_T8_VEC`, `HC_SK2`, `MM64X64=0`, `MOE_GU_F16=0`, `MOE_GU_NR=1/3`, `MOE_DN_FP=0`, `FUSED_RTG=0`,
  `MMA_HALF_B`, `QSA_NORM64`: all within +-1 % of baseline. `HC_WIDE=1` is 16 % slower.
- Sparse QSA below 16K: the block index costs ~3 % at 4K and the sparse (non-tensor) kernel loses to the NAX dense
  kernel at short context, hence the prompt-length threshold.
- The sparse block selector (`qsa_index_select_batch_m3u_t`) emits through an atomic counter and fills with
  arbitrary zero-score blocks when fewer than 512 score above zero: output is not bit-reproducible from run to run
  once sparse prefill is active (Splash's answers also vary run to run at 64K).

## Compare notes: where Splash's 4K prefill time goes vs forge

Splash, `decode-profile build/splash.metallib <model> --prompt-tokens 4096` on this Mac: 768 ms fused GPU time.
forge: GPU busy 1,086 ms for 4,067 tokens (trunk 712 + MoE 351 + head / MTP catch-up), stages from
`Q4H_PROFILE_PF=1` (layer 0 and layer 3, scaled by layer counts).

| stage | forge ms | Splash ms | gap | Splash kernels |
|---|---|---|---|---|
| routed MoE | 351 | 238 | +113 | moe_expert_gguf_m32_gate_up 138, _down 68, combine 16, gather 11, routes 5 |
| hyper-connection mixing | ~197 (estimate) | 98 | ~+99 | hyper_connection_norm 42, combine 33, mix 23 |
| GDN recurrence | 141 -> ~85 with change 2 | 88 | +53 -> ~0 | prefill_gdn_scan 74, prepare 9, gate 6 |
| dense projections | 306 | 273 | +33 | gguf_prefill_q80_a 227, bf16 37, float 9 |
| QSA attention | 73 | 54 | +19 | attention_q8_sparse 45, reduce 6, qkv 4 |

- The forge hyper-connection figure is an estimate: the profiler lists only the FFN-side mix (2.43 ms per layer);
  the trunk command buffers take about 2.5 ms per layer more than the listed stages add up to.
- Splash's dense and MoE prefill run int8 activations against the weight codes (`gguf_prefill_int8.metal`,
  `moe_int8.metal`). Its own `gguf-projection-benchmark` on this Mac, 2048 -> 12288, 128-row chunk: Q8_0 float tile
  0.130 ms, int8 0.125 ms (-4 %); affine 8-bit 0.136 -> 0.103 (-24 %); affine 4-bit 0.125 -> 0.076 (-39 %). For the
  Q8_0 model Splash serves, int8 is not where its lead comes from: forge's same-shape projection is 4.64 ms per
  4K against Splash's ~4.0 ms.
- To beat Splash by 10 % at 4K forge needs about 690 ms of GPU time: the MoE and hyper-connection gaps have to
  close and then some.

## Next

1. Clean rerun of the full set with both changes (after the battery recovers), then 32K / 64K numbers.
2. Routed MoE prefill (+113 ms): compare forge's NAX MoE passes with Splash's m32 gate_up / down tiles.
3. Hyper-connection mixing: profile all four mixes per layer on forge first (the estimate above), then the kernels.
4. Decode at long context is now within 4 % of Splash; the sparse decode scorer is the place to look.
