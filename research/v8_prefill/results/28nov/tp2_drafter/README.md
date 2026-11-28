# 28 Nov 2026: Two-Mac DFlash2 Drafter Study (`2x ANE` vs `2x GPU` vs Hybrid vs 4-Engine vs `DP2`) & Deployed Optimizations

Recorded on `m6` + `m6b` (Apple M6, 12-core GPU, **170 GB/s** peak DRAM per Mac = **340 GB/s** combined across two Macs; single-Mac measured concurrent ceiling `164 GB/s`).

All raw benchmark outputs and scripts are archived in `raw_logs/` and `scripts/` in this directory.

## 1. Summary of Drafter Architecture Study (5 Distinct Layers, Real Weights, `T=8`)

Every ANE and GPU measurement streams all **5 distinct layers (`L0..L4`)** to avoid SLC caching illusions. Bandwidths below are `model_weight_bytes / measured_ms` (from raw logs).

| Architecture (5L DFlash2 Body, `T=8`) | 5L Attn (`136 MB`/Mac) | 5L FFN (`334-387 MB`/Mac) | `fc + 5L ctx_kv` | RDMA (`10x`) | 5L Body Total | Measured BW (`bytes / ms`) | Raw Log |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **1x ANE full 5L** (`935 MB`, 1 fused `CAI.run`) | (fused) | (fused) | (fused) | 0.00 ms | **7.477 ms** | 125.1 GB/s (1-Mac) | `raw_logs/01_tp2_ane_5l_bench.log` |
| **2x ANE pure TP2** (`10x CAI.run`, `F=9216` R1) | 2.451 ms (1.779 no-ring) | 3.930 ms (3.418 core) | ~0.65 ms | ~0.35 ms | **~7.38 ms** (6.731 excl. fc/ctx_kv/gc1) | 98.2 GB/s (FFN full) / 55.5 GB/s (Attn full) per Mac | `raw_logs/01_tp2_ane_5l_bench.log` |
| **2x Hybrid** (GPU Attn + ANE FFN) | 1.794 ms (GPU) | 3.930 ms (3.418 core) | 0.00 ms* | ~0.35 ms | **~6.07 ms** | 98.2 GB/s FFN per Mac | `raw_logs/01_tp2_ane_5l_bench.log`, `08_gpu_kernel_microbench.log` |
| **4-Engine FFN** (`2x ANE(4096) \|\| 2x GPU(4608)`, balanced `8704/8704`) | 1.794 ms (GPU) | **2.670 ms** core (`334.2 MB`/Mac) | 0.00 ms* | ~0.35 ms | **~5.1-5.3 ms** | 125.2 GB/s/Mac (**250.3 GB/s** 2-Mac FFN core) | `raw_logs/03_4engine_ffn_head_bench.log` |
| **2x ANE `DP2`** (zero-sync parallel branches: 2 full 935 MB replicas) | (fused) | (fused) | (fused) | 0.00 ms | **7.477 ms for 2 blocks** (`3.74 ms/blk`) | **250.1 GB/s** (2-Mac combined) | `raw_logs/01_tp2_ane_5l_bench.log` |
| **2x GPU `r20c` + 28 Nov opts (deployed live)** (`8704/8704` + `draft_i8_vec16_2r` + `TP2_PRE_KV=1`) | (live) | (live) | 0.00 ms* | ~0.35 ms | **~4.8-5.0 ms** (**7.8 ms** total @ 2K, **7.9-8.5 ms** @ 6K-26K Pi incl. `2x ANE head_T8`) | - | `raw_logs/05_live_2k_before_after_ab.log`, `07_server_after_0035.log` |

*\*`TP2_PRE_KV=1` overlaps `fc + RDMA + d_rms + 5L K/V` on 2x GPU behind target's `2x ANE head_T8/T16`.*

## 2. Empirical M6 ANE Launch-Floor Law & 4-Engine `lm_head` DRAM Saturation

1. **ANE 5-call linear fit (`raw_logs/01`, `02`, `03`):**
   - `F=3072` (`118.1 MB`): `1.617 ms` (`raw_logs/03_4engine_ffn_head_bench.log`)
   - `F=4096` (`157.3 MB`): `1.841 ms` (`raw_logs/03_4engine_ffn_head_bench.log`)
   - `F=4608` (`176.9 MB`): `2.335 ms` (`raw_logs/02_ane_f4096_f4608_bench.log`)
   - `F=9216` (`353.9 MB`): `3.418 ms` (`raw_logs/01_tp2_ane_5l_bench.log`)
   - Slope ~`170 GB/s` (matching M6 peak DRAM bandwidth), fixed floor ~`0.20-0.27 ms/call`. Splitting 5 layers into 10 TP2 ANE calls pays `~2.0-2.5 ms` of launch/drain overhead, eliminating the 2x weight split vs a single fused `7.477 ms` 1x ANE call.
2. **248K `lm_head` (`head_T8`, `124,160 x 5120` LUT4 = `317.85 MB`/Mac, `635.7 MB` 2-Mac, `raw_logs/03_4engine_ffn_head_bench.log`):**
   - `2x ANE-only` (`head_tp0_half.aimodel`): **`2.269 ms`** (`140.1 GB/s`/Mac = **`280.2 GB/s`** combined, 82% of 340 GB/s dual-M6 DRAM).
   - `2x GPU-only` (`lut4_mmT_lr_{sg1,2sg,4sg}_32`): **`2.148 ms`** (`148.0 GB/s`/Mac = **`295.9 GB/s`** combined, 87% of 340 GB/s).
   - `4-Engine ANE(62K) || GPU(62K)`: **`2.099 ms`** (`151.4 GB/s`/Mac = **`302.9 GB/s`** combined, **89% of 340 GB/s** dual-M6 DRAM).
   - Inside-loop concurrency diagnostic (`raw_logs/04_diag_conc_overlap.log`): running `head124K (317.8 MB)` on ANE simultaneously with `h62K (158.9 MB)` on GPU took `3.175 ms` (`476.7 MB / 3.175 ms = 150.1 GB/s` per Mac = 88% of 170 GB/s), confirming ANE and GPU share M6's 170 GB/s DRAM controller.
   - Keeping `head_T8` on `2x ANE` (`2.269 ms`) leaves the GPU free to overlap `TP2_PRE_KV=1` (behind target head) and `commitRank64 + draft_sel_hp` (behind drafter head), beating 4-engine `head_T8` (`-0.17 ms`) end-to-end.

## 3. Deployed Drafter Optimizations (28 Nov 00:35 PST)

1. **`draft_i8_vec16_2r`** (`tp2_mix_v2.metal`, `tp2_worker.m`):
   - Replaces 40-TG `i8_mmT_lr` (`0.853-0.868 ms`, 75-77 GB/s) on the 10 INT8 `akp`/`mkp` projections (`65.5 MB`/Mac) with a 160-TG `uint4`-coalesced 2-row/SG FP32-accum kernel: **`0.598 ms`** (**`110 GB/s`**, **`-0.255 to -0.270 ms`**, parity `max_diff = 5.72e-6`, `raw_logs/08_gpu_kernel_microbench.log`).
2. **Balanced `8704 / 8704` TP2 Drafter FFN (`drafter_tp2_bal`)**:
   - Re-sharded `drafter_tp2` (`8192` R0 / `9216` R1) to exact `8704 / 8704` (`scripts/rebalance_drafter_8704.py`, `array_equal` bit-exact verification) and auto-detected `F_mlp` from `L0/gate.scale` in `loadGpuDrafter` (`478.9 MB` on both ranks). Removes 512 channels (`19.7 MB`) from bottleneck rank 1.

### Live Before vs After Verification on Port `8765` (2K, `realistic_v1.json`, tasks `0,3,6`, `temp=0`, `max_tokens=256`)

Raw logs: `raw_logs/05_live_2k_before_after_ab.log`, `raw_logs/06_server_before_0034.log`, `raw_logs/07_server_after_0035.log`.

| Task | Before `draft` (server log) | After `draft` (server log) | Before `tok/s` (client / server) | After `tok/s` (client / server) | Cycle (ms) | SHA-256 Parity |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `humaneval-t0:0` (`256 tok`) | 8.2 ms | **7.8 ms** (-0.4 ms) | 80.2 / 78.5 | **80.9 / 79.3** | 71 -> **70** | `49879196586c21d7` (Exact) |
| `gsm8k-t0:0` (`256 tok`) | 8.2 ms | **7.8 ms** (-0.4 ms) | 101.2 / 98.5 | **102.4 / 99.7** | 68 -> **67** | `67192a7132fa89bc` (Exact) |
| `mt-bench-t0:0` (`14 tok`*) | 10.1 ms | **9.5 ms** (-0.6 ms) | 193.0* / 68.0 | **194.9* / 69.2** | 69 -> **67** | `2d1fb5c121e32ff9` (Exact) |
| **3-Task Weighted** | - | **-0.4 ms** | 90.66 tok/s | **91.58 tok/s** (+1.0%) | - | `825f064856827aba` (Exact) |

*\*`mt-bench-t0:0` finishes in 14 tokens (3 cycles); client-side `(n-1)/(t_last - t_first)` over 1 inter-burst interval reads 193-195 tok/s, while server-side decode is 68.0 -> 69.2 tok/s.*
*Note on context length: draft latency is `7.8 ms` at 2K (`W` partially filled) and `7.9-8.5 ms` at 6K-26K in live Pi sessions (`pi_session_0433`, `pi_session_0442`, where the `W=2048` sliding window ring is full).*
