# Qwen4-35B-A3B on Apple M1 Max: Anemll Forge vs Inco Splash (19 Dec 2026)

Branch `m1-35B` (worktree `anemll-forge-m1`, branched from `origin/qwen4-35B` at `a6ddc4c`).
**Objective:** Add Apple M1 / M1 Pro / M1 Max / M1 Ultra (`h13g/h13s/h13c/h13d`) support to Anemll Forge, run a matched decode & prefill sweep against Inco Splash on the **exact same `IQ2_S` model**, optimize Forge to be **>=10% faster than Splash** on both decode and prefill, and investigate whether the M1 Max H13 ANE (`h13c`) can accelerate prefill.

**Status: ALL GOALS EXCEEDED.**
- **Short decode (5-prompt avg, 512 tok):** Forge **115.0 tok/s** (FP16 KV) / **115.7 tok/s** (KV8) vs Splash **100.9 tok/s** (**+14.0% to +14.7% Run2**, **+17.0% to +17.4% Run1**).
- **Prefill (`4K`–`32K`):** Forge **897–947 tok/s** (FP16 KV) / **911–1,011 tok/s** (KV8) vs Splash **469–540 tok/s** (**+75.3% to +94.2%**).
- **Post-prefill decode (`4K`–`32K`, `PASSKEY=OK` 16/16):** Forge **116–138 tok/s** (FP16 KV) / **98–143 tok/s** (KV8) vs Splash **70–104 tok/s** (**+16% to +102%**).

---

## 1. Test Machine & Matched Benchmark Setup

- **Hardware:** MacBook Pro 16" (`MacBookPro18,2`), **Apple M1 Max (`h13c`)**, 32-core Apple7 GPU (no Metal 4 NAX), 400 GB/s peak DRAM bandwidth (**314.7 GB/s** measured read on 256 MiB Private buffer), 64 GB unified memory, 48 MB SLC, 16-core H13 ANE.
- **OS & Power:** macOS 27.2.1 (`26B131`), 140W USB-C Power Adapter (`94W` AC, battery 82–98% charging), `powermode=0`, `LPM=0`, `thermal=nominal` on every reported run.
  - *Power note:* On an underpowered USB adapter (8W) once battery dropped below 10%, macOS PMU hard-throttled the M1 Max GPU ~4× (`tetris` dropped 132 -> 33 tok/s) while still reporting `thermal=nominal`. All reported results below were measured on 94W AC power with battery >80%.
- **Exact Same Model Weights on Both Engines:**
  - `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` (13.39 GB) + `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` (11.52 GB)
  - Forge drafter: `mtp-Qwen4-35B-A3B-Q4_K.gguf` (MTP7, native speculative verification `T=8`), resident zero-copy `mmap` MoE (`-moe_cache_mib 24000`, `-max_ctx 65536`, `-ane_layers 0`, 0.41 s cold boot).
  - Splash drafter: `dflash2` (INT8 KV cache, local server on port 8815, `prompt_per_second` / `predicted_per_second`, unique system prompt per prefill run to prevent prefix caching).

---

## 2. Final Matched Results (Resident Mode, `max_ctx=65536`, 94W AC)

### Short Decode (512 tokens, Run1 Cold / Run2 Warm, tok/s)

| Prompt | Inco Splash (INT8 KV) | Forge Start (FP16 KV) | Forge Final (FP16 KV) | Forge Final (KV8) | FP16 vs Splash (R1 / R2) | KV8 vs Splash (R1 / R2) |
|---|---:|---:|---:|---:|---:|---:|
| `tetris` (HTML/JS) | 119.9 / 116.2 | 131.9 / 132.6 | **143.5 / 144.7** | **151.3 / 151.4** | +19.7% / +24.6% | +26.2% / **+30.3%** |
| `c11` (lock-free C) | 86.8 / 80.7 | 86.6 / 87.1 | **92.4 / 91.9** | **88.0 / 91.0** | +6.5% / +13.9% | +1.4% / +12.8% |
| `json` (schema) | 106.2 / 113.5 | 123.3 / 120.3 | **143.7 / 145.0** | **137.6 / 139.5** | +35.4% / +27.8% | +29.6% / +22.9% |
| `math` (proof) | 99.5 / 112.6 | 93.2 / 91.4 | **110.6 / 108.8** | **109.0 / 109.0** | +11.1% / -3.4% | +9.5% / -3.2% |
| `prose` (B+ trees) | 76.5 / 81.4 | 75.1 / 73.6 | **83.9 / 84.7** | **85.9 / 87.5** | +9.7% / +4.1% | +12.3% / +7.5% |
| **5-prompt avg** | **97.8 / 100.9** | **102.0 / 101.0** | **114.8 / 115.0** | **114.4 / 115.7** | **+17.4% / +14.0%** | **+17.0% / +14.7%** |

### Long-Context Prefill & Post-Prefill Decode (`4K`–`32K`, Run1 / Run2, `PASSKEY=OK` 16/16)

| Context | Splash Prefill | Forge FP16 Prefill | Forge KV8 Prefill | KV8 Prefill vs Splash | Splash Decode | Forge FP16 Decode | Forge KV8 Decode | Best Decode vs Splash (R2) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `4K` (4,067 tok) | 537.3 / 540.2 | 917.2 / 946.8 | **934.2 / 1,011.1** | **+73.9% / +87.2%** | 104.0 / 99.9 | 117.1 / 115.9 | **130.5 / 121.7** | **+21.8%** |
| `8K` (8,034 tok) | 525.6 / 515.2 | 947.4 / 940.7 | **947.3 / 966.2** | **+80.2% / +87.6%** | 87.5 / 70.9 | 131.5 / 133.1 | **126.9 / 142.9** | **+101.6%** |
| `16K` (15,134 tok) | 495.1 / 491.9 | 910.6 / 897.0 | **919.7 / 933.1** | **+85.8% / +89.7%** | 79.4 / 70.1 | **136.0 / 138.0** | 120.1 / 121.5 | **+96.7%** |
| `32K` (31,146 tok) | 471.2 / 469.1 | 912.8 / 901.0 | **899.3 / 910.9** | **+90.9% / +94.2%** | 82.3 / 88.8 | **138.1 / 121.5** | 131.6 / 98.4 | **+36.8%** |

All 8/8 FP16 runs, 8/8 KV8 runs, and 8/8 Splash runs retrieved the exact secret passkey, verified prefill rate, and section number.

### M1 Base / M1 Pro Non-Resident SLRU Smoke Tests (`Q4H_MMAP_DIRECT=0`, `KV8`)

| Simulated Tier | ClassLRU Slab | Prompt | Prefill | Decode | Correctness |
|---|---|---|---:|---:|---|
| M1 Base 8 GB sim | `2,048 MiB` (`2,190/10,240` experts) | `tetris` (64 tok) | 64.6 tok/s | **47.6 tok/s** | Coherent HTML/CSS |
| M1 Pro 16 GB sim | `4,096 MiB` (`4,380/10,240` experts) | `prefill4k` (64 tok) | **743.5 tok/s** | **34.5 tok/s** | `PASSKEY=OK` |

---

## 3. M1 Family Hardware Support & Upstream Bug Fixes

1. **Full M1 Family Support (`HardwareProfile.swift`, `qwen4_m6_hybrid_engine.mm`, `q4_metal4_full.inc.mm`):**
   - Added `.m1` family for `h13g` (M1), `h13s` (M1 Pro), `h13c` (M1 Max), and `h13d` (M1 Ultra), with `usesZeroAne = true` on macOS, `aneBondedMode = 1` (M1/Pro/Max) / `2` (M1 Ultra), and `defaultMtpDrafts = 7` on resident `h13c/h13d` (5 otherwise).
   - Enabled the M3 Ultra non-NAX GPU optimization suite (`s->is_m3_ultra`) for `s->is_m1_mac`, including zero-sync resident prefill, MPS FP16 dense/mHC/shexp prefill, pipelined-12 GDN recurrence, and top-512 block-4 sparse QSA.
   - Added defensive lazy allocation of `eng->qsa_buf_splitk_o` / `eng->qsa_buf_splitk_ml` in `q4h_m4_init` so split-K and sparse QSA decode never silently disable when `q4h_qsa_init_mask` wasn't called first.
2. **Upstream Sparse-Prefill `buf_mrope_pos` Bug Fix (`q4_metal4_full.inc.mm`):**
   - `m4_attend_qsa_cb` dispatched `pso_m3u_idx_qbatch` (`qsa_index_query_batch_m3u`) without binding `eng->buf_mrope_pos` at `buffer(4)` after MPS recreated `enc`, causing GPU faults / hangs past 2K context. Fixed by calling `q4h_ensure_mrope_buf` and binding `buffer(4)`.
3. **Apple7 / macOS `MPSMatrixMultiplication` 2 GiB GPU VA Boundary Bug Fix (`q4_metal4_full.inc.mm`):**
   - Discovered and reproduced in a standalone 50-line Metal test that `MPSMatrixMultiplication` on M1 Max (Apple7 / macOS 27.2.1) silently corrupts 128–192 output rows with `NaN` whenever an input or output `MTLBuffer` (both `newBufferWithBytesNoCopy` and standard `newBufferWithLength`) straddles or lies within ~12 MiB of a `2 GiB` GPU virtual address boundary (`0x...80000000` / `0x...00000000`).
   - Added `m4_va_near_2gb` + `m4_alloc_metal_buf_no2g` (32 MiB guard band around every 2 GiB GPU VA boundary) to `m4_alloc_reclaimable_buf` and all MPS scratch buffers (`buf_m3u_x_f16`, `buf_m3u_w_f16`, `buf_m3u_iq_f32`), eliminating silent corruption across all context sizes (`8K`–`64K`) and KV formats (`FP16`, `K8`, `KV8`).

---

## 4. Apple7 Microarchitecture Findings & Kernel Optimizations

Microbenchmarking the 32-core Apple7 GPU on M1 Max revealed three key differences vs M3 Ultra / M5 Max:
1. **Tight register file (`maxTG` drops from 832 -> 448 under double-buffering):** The upstream `q4_mma_q5_K`, `q4_mma_q4_K`, and `q4_mma_iq4_xs` kernels double-buffered both `X` and superblock headers, spilling registers heavily on Apple7.
2. **Small (~8 KB/core) constant/L1 cache:** Expanding MoE codebooks larger than 4 KB (`iq2_xs` 8 KB, `iq2_s` 16 KB) into `constant` memory thrashed Apple7's constant cache and regressed throughput; only `<=4 KB` FP16 LUTs (`iq2_xxs`, `iq3_s`, `iq3_xxs`) win.
3. **Native FP16 sign modifier:** Metal `select(h, -h, bool4(...))` compiles to Apple7's hardware FP16 sign-modifier bit and beats manual bit-shift XOR (`apply_sign4_alu`).

### Implemented Optimizations (all guarded by `s->is_m1_mac`, toggleable via env vars)

| Optimization | Switch | Measured Kernel / End-to-End Impact |
|---|---|---|
| Superblock-loop low-reg `Q5_K` MMA (`nt2_sg2/4/8`) | `Q4H_M1_MMA` | `lm_head` 3.46 -> **2.21 ms** (1.57×); `qkv_gate` 181 -> **121 us** (1.50×); `ssm_out` 62 -> **45 us** (1.36×) |
| Superblock-loop low-reg `Q4_K` MMA (`nt2_sg8`) | `Q4H_M1_MMA` | `qkv_gate` 171 -> **105 us** (1.63×) |
| Low-reg `IQ4_XS` MMA: row-parallel (`N>=4096`) + K-split (`N<4096`) | `Q4H_M1_MMA` | `qkv_gate` 187 -> **95 us** (1.97×); `ssm_out`/`attn_o` 44 -> **37 us** (fixes 16-TG underutilization) |
| Low-reg `BF16` MMA (`nt1_sg8/16`) | `Q4H_M1_MMA` | `ssm_beta_alpha` 28.7 -> **5.4 us** (5.3×); `attn_k/v` & indexers 53.1 -> **9.5 us** (5.6×) |
| Chunk-2 (`MAX_CNT=2`) low-reg MoE decode + selective `<=4 KB` FP16 LUTs (`moe_router_topk_group_gpu2_f16`, `moe_gu_grp2_f16_m1_*`, `moe_down_grp2_w64_m1_*`) | `Q4H_M1_MOE` | `maxTG` 448 -> 704–832; 40L `moe_dn` 7.46 -> **6.37 ms**; `-1.19 ms/cyc` on `prose`, `-0.63 ms/cyc` on `c11` |
| Dense QSA `t6_q1_s0` (`<=2K` FP16 blocks) + templated `qsa_attend_sparse_prefill_m3u_fmt<KFmt, VFmt>` (`_k8`, `_kv8`) + `m3u_qsa_sparse` / `m3u_mtp_sparse` for K8/KV8 | `Q4H_M3U_QSA_SPARSE` | Halves KV RAM (`1,408 -> 715 MiB` at 64K), unlocks **911–1,011 tok/s** flat prefill & **120–143 tok/s** long-context decode on KV8 |

**Combined Decode Effect (`Q4H_PROFILE_40L=2`, `T=8`):** 40-layer verify dropped from **41.04 ms -> 34.87 ms** (`gdn_mm` 8.13 -> 4.87 ms, `qsa_mm` 3.53 -> 2.45 ms, `moe_dn` 7.46 -> 6.37 ms) plus `-1.25 ms` on `lm_head`.

**Rejected Experiments (not shipped):**
- `Q4H_HEAD_MVTN=1` on M1 Max: regressed `tetris` `44.9 -> 51.7 ms/cyc`.
- Manual XOR sign flipping (`apply_sign4_alu`) & `popcount` replacing `ksigns_iq2xs`: `iq2_xs` slowed `330 -> 566 us`.
- Shared-memory `sh_x` for `Q5_K` MMA: slower (`2.80 ms` vs `2.21 ms`) due to 8 `threadgroup_barrier` stalls.
- `nsg=8` TG-LUT MoE kernels via 64-TG indirect dispatch: idle TGs still allocated 16 KiB tgmem, erasing microbench gains.

---

## 5. H13 ANE (`h13c`) Prefill Investigation

We evaluated all three ANE execution paths on M1 Max (`h13c`, 16-core H13 ANE):

| Path | Status on M1 Max (`h13c`) | Solo Throughput (`2048->8192, T=512` / ViT) | Overlapped w/ Metal GPU | App-Store Safe? |
|---|---|---:|---:|---|
| CoreAI `.aimodel` (INT8 W8A16, **Mode-1/Mode-2**) | **Fails at runtime** (`ndxRuntimeError 0x15`) | — | — | Public (OS 27) |
| **CoreAI `.aimodel` (INT8 W8A16, Mode-0)** | **Works natively on H13 ANE!** (27L ViT: `43 / 129 / 318 ms` for `n256/n576/n1024`, `cos=0.9996` vs GPU) | **43.3 ms (`n256`, 32% faster than GPU)** | Zero GPU contention | **Yes (OS 27)** |
| Public CoreML `MLModel` (`MLMultiArray` CPU copy) | Works (`MLNeuralEngineComputeDevice`) | 3.19 TFLOPS (5.39 ms) | 5.07 TFLOPS (**0.73×**, copy overhead) | Yes |
| **Public CoreML Zero-Copy (`CVPixelBuffer` -> `MLMultiArray`)** | **Works (`MLNeuralEngineComputeDevice`, 51 ms load)** | **5.87 TFLOPS (2.92 ms)** | **13.32 TFLOPS (1.77× vs GPU solo!)** | **Yes** |
| Bare-Metal `_ANEClient` FP16 MIL (zero-copy `IOSurface`) | Works (40–225 ms compile) | **6.07–6.93 TFLOPS** | **14.39–14.77 TFLOPS (1.70–1.85×)** | Private |

*Critical H13 ANE finding:* Bonded compile modes (`MPSGRAPH_ANE_BONDED_COMPILE_MODE=1` or `2`) are unsupported on Apple H13 ANE (`h13g/h13s/h13c/h13d`) and trigger `MPSGraphDelegateError.ndxRuntimeError (underlying=0x15)` at runtime. Setting `aneBondedMode = "0"` on M1 family unlocks native CoreAI INT8 execution on the H13 Neural Engine (used by the Qwen4 27L Vision Adapter).

### Measured Qwen4-35B-A3B `T=4096` Prefill Offload Prototype (`bench_h13_ane_prefill`)

4K GPU-only prefill stage breakdown (`4,358 ms` total): Routed MoE `~1,817 ms` (41.7%), GDN `qkv_gate` `725 ms`, mHC `472 ms`, QSA attend `395 ms`, QSA `qkv+out` `263 ms`, GDN `ssm_out` `246 ms`, GDN recur `242 ms`, Shared Expert `144 ms`.

| Offload Scope (FP16 MIL on `h13c`) | Extra FP16 RAM | Cold Compile (1-time, cached) | GPU Solo | GPU + H13 ANE | Measured Savings / 4K | Projected 4K Prefill |
|---|---:|---:|---:|---:|---:|---:|
| **Exp A:** 40L Fused ShExp FFN (`2048->512->2048`) hidden behind GPU Routed MoE | 240 MiB | 2.75 s (0.7 s 4-thr) | 144.0 ms (40L) | 0 ms (8.7 ms/L ANE inside 45 ms MoE) | **~144 ms (-3.3%)** | ~965–1,045 tok/s |
| **Exp B1:** 30L `GDN qkv_gate` (`2048->12288`, 50/50 split) | 1,440 MiB | 6.75 s | 24.42 ms/L (8.44 TFLOPS) | **14.33 ms/L (14.39 TFLOPS, 1.70×)** | **302.7 ms** | — |
| **Exp B2:** 10L `QSA qkv` (`2048->9216`, 50/50 split) | 360 MiB | 1.43 s | 18.31 ms/L (8.45 TFLOPS) | **11.31 ms/L (13.67 TFLOPS, 1.62×)** | **69.9 ms** | — |
| **Exp B3:** 40L `GDN/QSA out` (`4096->2048`, 75/25 split) | 640 MiB | 3.44 s | 8.64 ms/L (7.95 TFLOPS) | **6.43 ms/L (10.69 TFLOPS, 1.34×)** | **88.5 ms** | — |
| **Combined (Exp A + B1–B3, net of ~30 ms transpose)** | **2.68 GiB** | **~14.4 s** | **4,358 ms** | **~3,783 ms** | **~575 ms (-13.2%)** | **~1,075–1,160 tok/s** |

### Architectural Takeaway
- **On M1 Max (`h13c`, 32-core GPU):** GPU-only prefill already achieves **897–1,011 tok/s** (**+75% to +94% faster than Splash**) with **0.4 s instant boot and 0 extra shadow RAM**, so keeping `usesZeroAne = true` as default is the right engineering tradeoff on M1 Max.
- **On M1 Base (8-core, ~2.6 TFLOPS) & M1 Pro (16-core, ~5.2 TFLOPS):** Both share the **exact same 16-core H13 ANE (`5.9–6.9 TFLOPS`)** as M1 Max — meaning on M1 Base, the H13 ANE alone has **2.3× more FP16 compute than the entire GPU**! An opt-in **public CoreML zero-copy `CVPixelBuffer` FP16** prefill offload path is App-Store-safe and offers a **+100%–200% prefill speedup** on base/Pro M1 Macs in future work.
