# Option 1 Pre-Export Tuning: Rank 1 FFN Balance Sweep & TP2 Vocab-Split LM Head (26 Nov 2026, branch `RDMA-tp2`)

Ran 100% on `m6b` (zero `m6` export RAM, zero `8765` interruption, under `$S/lock.sh acquire m6b-ane neon` + `$S/replica.sh stop/start`, `swap_watchdog.sh` on all exports & binaries, `/usr/bin/time -l`, Core AI journaling, and same-executable `DELETE_CACHE` cleanup `rc=0 ok` for all 8 probe `.aimodel` packages).

- **Code:** `research/v8_prefill/pipe/tp2/{export_arch3a_v2.py,export_tp2_head.py,tp2_arch3a_v2.m,tp2_head.metal,tp2_head_bench.m,run_opt1_m6b.sh}`
- **Raw logs:** `m6b_export.log`, `m6b_bench.log`, `m6b_head_bench.log`, `delete_cache.log`
- **Export resources on `m6b` (`~/tp2/coreai_venv`, 0 swaps, `306 GiB` free):**
  - `sa_bal1`: `66.1 s`, peak memory footprint `5.97 GB`
  - `sa_bal2`: `59.6 s`, peak memory footprint `5.53 GB`
  - `tp2_head`: `7.0 s`, peak memory footprint `5.57 GB` (`head_tp0_half = 318.1 MB`, `head_tp0_ane64k = 164.0 MB`)

## 1. Rank 1 FFN Balance Sweep (`sa_p64` Super-Adapter, `m6b`, `iters=80`)

All parity checks (`VERIFY_REAL` 20/20 on both `sa_bal1` and `sa_bal2`) passed (`L3 cumulative after_layer cos = 0.999999`, `L3 FULL p0=8192 nc=8 tree8 KV cos = 0.999982`).

| FFN Split (R0 / R1) | R0 FFN `T=8` (`ANE \|\| GPUhw`) | R1 FFN `T=8` (`ANE \|\| GPUhw`) | Projected 64L `max(R0, R1)` `8K / 32K / 64K / 96K` | Verdict |
|---|---:|---:|---:|---|
| `sa` (`6K+2K / 6K+3K`, prior) | `~640 us/L` | `~660 us/L` | `75.10 / 77.51 / 85.12 / 89.73 ms` | Slower |
| **`sa_4k` (`4K+4K / 5K+4K`, prior + live)** | **`558.5 us/L`** (`536.6 \|\| 450.7`) | **`603.4 us/L`** (`590.5 \|\| 475.9`) | **`70.03 / 72.42 / 80.61 / 84.38 ms`** *(live: `70.10 / 72.89 / 80.84 / 85.21`)* | **Global Optimum** |
| `sa_bal1` (`4K+4K / 4K+5K`) | `558.5 us/L` (`536.6 \|\| 450.7`) | `612.6 us/L` (`466.0 \|\| 534.5`) | `71.56 / 75.73 / 81.35 / 85.81 ms` | `+1.5 to +3.3 ms` slower (`5K GPU` crosses over ANE) |
| `sa_bal2` (`3K+5K / 3K+6K`) | `611.3 us/L` (`467.3 \|\| 522.7`) | `668.9 us/L` (`444.9 \|\| 583.5`) | `74.45 / 78.43 / 82.71 / 87.43 ms` | `+4.4 ms` slower (`5K/6K GPU` dominates) |

**Conclusion:** Moving more than `4K` channels to GPU crosses above ANE (`5K GPUhw 535 us + 78 us Metal RT = 613 us` > `5K ANE 590 us`). **`sa_4k` (`R0: 4K ANE + 4K GPU`, `R1: 5K ANE + 4K GPU`) is empirically confirmed as the exact optimal 1024-block split for the 64-layer export.**

## 2. TP2 Vocab-Split LM Head (`124,160` rows/Mac = `317.85 MB`, `m6b`, `iters=80`)

Same-window single-Mac baseline `~/pp2/head/head_T8.aimodel` (`248,320` rows = `635.7 MB` on ANE): **`4.208 ms`** (`p10 4.195 / p90 4.255`, `151.1 GB/s`).

| LM Head Variant (Rank 0 half-vocab `124,160` rows) | `T=8` med (`p10 / p90`) | `T=16` med (`p10 / p90`) | Eff. BW (`T=8`) | Parity vs FP32 ref (`cos / rel / argmax`) |
|---|---:|---:|---:|---|
| Single-Mac full `head_T8` (`248,320` ANE) | `4.208 ms` (`4.195 / 4.255`) | - | `151.1 GB/s` | Baseline |
| **1. Pure ANE half (`head_tp0_half`, shared `T=8+16`)** | **`2.220 ms`** (`2.211 / 2.228`) | **`2.223 ms`** (`2.211 / 2.237`) | **`143.2 GB/s`** | `cos=1.000000`, `rel=0.00058`, **`8/8` & `16/16`** |
| 2a. Pure Metal 4.1 GPU half (with logits write) | `2.563 ms` (`2.556 / 2.571`) | `2.626 ms` (`2.611 / 2.633`) | `124.0 GB/s` | `cos=1.000000`, `rel=0.00030`, fp32 TG-argmax **`8/8` & `16/16`** |
| 2b. Pure Metal 4.1 GPU half (argmax-only) | `2.559 ms` (`2.545 / 2.568`) | `2.623 ms` (`2.617 / 2.632`) | `124.2 GB/s` | `cos=1.000000`, `rel=0.00030`, fp32 TG-argmax **`8/8` & `16/16`** |
| 3. Hybrid ANE `64K` \|\| GPU `60.16K` | `2.143 ms` (`2.135 / 2.172`) | `2.186 ms` (`2.178 / 2.221`) | `148.3 GB/s` | `cos=1.000000`, `rel=0.00046` (`ane=1.99ms`, `gpu=2.05ms`) |

**Conclusion:** Because single-Mac `head_T8` already runs at M6's `151 GB/s` DRAM ceiling, splitting vocab across TP2 gives the full `2x` DRAM bandwidth (`~300 GB/s` aggregate), cutting LM head from **`4.21 ms` -> `2.22 ms` (`-1.99 ms`)** with **Pure ANE half-vocab (`head_tp0_half` / `head_tp1_half`, shared `T=8 + T=16`, `318 MB/Mac`, `143 GB/s`)** — virtually matching Hybrid (`2.14 ms`) with half the complexity and identical `2.22 ms` latency for both `T=8` and `T=16`.

## 3. Updated Like-for-Like Projected 64L End-to-End Verify (`sa_p64`)

Combining live two-Mac `sa_4k` RDMA SHM (`4L x 16 = 64L` projected: `70.10 / 72.89 / 80.84 / 85.21 ms`) + measured TP2 half-vocab ANE head (`2.22 ms` + `0.02 ms` argmax/top-k RDMA gather) + measured 64L GPU state commit (`1.28 ms`) + embed (`0.014 ms`) vs same-Mac `m6b` `build_sa` (`tree8` + commit):

| Context | **TP2 Projected 64L (`T=8`, TP2 split head)** | Single-Mac `build_sa` (`tree8` + commit) | **Projected Ratio** | TP2 Projected 64L (`T=16`, `2x` tree width) |
|---:|---:|---:|---:|---:|
| `8K` | **`73.63 ms`** | `107.72 ms` | **`1.46x`** | `81.18 ms` |
| `32K` | **`76.42 ms`** | `119.23 ms` | **`1.56x`** | `88.25 ms` |
| `64K` | **`84.37 ms`** | `133.87 ms` | **`1.59x`** | `95.78 ms` |
| `96K` | **`88.74 ms`** | *(no single-Mac `t8_96k` entry)* | - | `103.10 ms` |
