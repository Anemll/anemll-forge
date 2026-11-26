# 4-Layer Real-Weight Arch 3A TP2 Prototype (`L0..L3`: 3 GDN + 1 Full Attention)

Measured on `m6b` (Apple M6, 24 GiB RAM, macOS 27.3 `26C5047e`) with `dual_replica` stopped under official `$S/lock.sh acquire m6b-ane neon` and `$S/replica.sh stop neon`, `swap_watchdog.sh` armed, `jrnl.py` logging, and probe Core AI caches deleted via `AIModelCache.default.deleteEntries(for:)` from the same executable.

## Architecture Tested (Real Qwen3.8-27B V8 Weights)

Source checkpoint: `/Volumes/SSD4TB/Qwen3.8-27B` + V8 export `~/Models/vq27b/export/release_vq3pA_mixh_s600_k1_mat` (`L0, L1, L2` = Gated DeltaNet; `L3` = Full Attention).

- **Metal 4.1 GPU Half-Mixers (`tp2_mix.metal`, `MTLLanguageVersion4_1`, `mpp::tensor_ops::matmul2d`):**
  - Exact 50/50 head-parallel TP2 shard (`GDN`: 8 Q/K heads, 24 V/Z/O heads, `cdim=5120`, `3 x 1024` `mix_out` Hadamard blocks; `Full Attn`: 12 Q heads, 2 KV heads, `3 x 1024` `mix_out` Hadamard blocks).
  - Real `vector 2x16 + pcs` (2 bits/weight) + rank-64 low-rank correction (`lr_a`, `lr_b`) + INT8 `k_proj`/`v_proj` + INT8 KV cache (`dec_attn_r4_tp2`, `SUB=256`, register softmax).
  - Load-time tiled `idx4` repacking (`[O/64][K/64][128]` `uint2`), column-major double-buffered `ws[2][64][64]` (`transpose_left = true`), fused low-rank A epilogue, concurrent compute encoder (`MTLDispatchTypeConcurrent`), and 20 us multi-dispatch background GPU clock keep-alive (`dec_gpu_clk.swift` pattern).
  - Total GPU half-mixer weight footprint: `~1.2 GiB` per Mac across all 64 layers (`~21 MB`/layer).
- **Core AI Mode 2 Bonded ANE Half-FFNs (`tp0_ffn_L00-03.aimodel`, `tp1_ffn_L00-03.aimodel`):**
  - `MPSGRAPH_ANE_BONDED_COMPILE_MODE=2` (single-flavor `1.0x` bonded-only HWX), called via `libcoreai_bridge.dylib` C API (`cai_run`).
  - Exact V8 `vector 2x64 + pcs` weights + `ln2` scale-free RMSNorm + `rin` / `rmid` online Hadamard rotations + `tanh` SiLU, split `[0:8192]` (Rank 0, 8 blocks, `203 MB` for 4L) and `[8192:17408]` (Rank 1, 9 blocks, `227 MB` for 4L).
  - Total ANE half-FFN footprint: `~3.1 GiB` per Mac across all 64 layers (total model weights `~4.3 GiB`/Mac).

## Exact Commands

```zsh
zsh /Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-tp2/research/v8_prefill/pipe/tp2/run_arch3a_4l_m6b.sh
```

Raw logs: [`export.log`](./export.log), [`arch3a_4l_run.log`](./arch3a_4l_run.log)

## 1. End-to-End Correctness (TP0 + TP1 vs FP32 `ref_layers.py`)

Every layer ran both TP2 ranks (`GPU_tp0 + GPU_tp1` -> fp16 sum -> `ANE_tp0 + ANE_tp1` -> fp16 sum) chained sequentially `L0 -> L1 -> L2 -> L3` at `T = 8`:

| Layer | Type | `mix_delta` rel / cos | `after_mix` rel / cos | `ffn_delta` rel / cos | `after_layer` rel / cos |
|---|---|---:|---:|---:|---:|
| L0 | GDN | `0.00031` / `1.000000` | `0.00020` / `1.000000` | `0.00122` / `1.000000` | `0.00086` / `1.000000` |
| L1 | GDN | `0.00058` / `1.000000` | `0.00073` / `1.000000` | `0.00297` / `0.999996` | `0.00072` / `1.000000` |
| L2 | GDN | `0.00193` / `0.999999` | `0.00072` / `1.000000` | `0.00237` / `0.999998` | `0.00095` / `1.000000` |
| L3 | Full Attn | `0.00270` / `0.999996` | `0.00087` / `1.000000` | `0.00367` / `0.999993` | `0.00100` / `1.000000` |

**Result: `VERIFY RESULT: PASS`** (cumulative 4-layer relative error `0.00100`, cosine `1.000000`).

## 2. Measured Performance on `m6b` (`iters=100`, Rank 0)

### GPU Stage Hardware Breakdown (KA active)

| Kernel / Stage | Size / Context | Median HW (us) | Effective Rate |
|---|---|---:|---|
| `GDN_L0 qkv+z` (`vq2x16_mm8_lr`) | `11.5 MB` | `153.0` | `75.2 GB/s` |
| `GDN_L0 out` (`vq2x16_mm8_lr`) | `4.6 MB` | `74.8` | `61.5 GB/s` |
| `GDN_L0 gdn_rec8` (24 heads) | `1.5 MB` S | `15.0` | `~100+ GB/s` |
| `ATTN_L3 dec_attn_r4_tp2` (2 KV heads) | `8192` keys | `75.4` | `9.4 us / 1K keys` |
| `ATTN_L3 dec_attn_r4_tp2` (2 KV heads) | `32768` keys | `264.5` | `8.3 us / 1K keys` |
| `ATTN_L3 dec_attn_r4_tp2` (2 KV heads) | `65536` keys | `502.2` | `7.8 us / 1K keys` |
| `ATTN_L3 dec_attn_r4_tp2` (2 KV heads) | `98304` keys | `744.4` | `7.8 us / 1K keys` |

### Standalone Layer Timings

- `ANE_FFN_L0..L3` (`8192` ch Core AI mode 2 bonded): `526.9 - 595.5 us` median (`550 us` avg across rotating 4L loop).
- `GPU_GDN_L0..L2` (KA): `395.0 - 406.4 us` wall (`301.1 - 302.8 us` hw).
- `GPU_ATTN_L3` (KA): `396.5 us` (`ctx=0`), `477.3 us` (`8K`), `689.0 us` (`32K`), `952.6 us` (`64K`), `1215.8 us` (`96K`).

### Full 4-Layer Arch 3A Alternating Loop & 64-Layer Projection

Includes 1-SIMD GPU keep-alive (`20 us` dispatches) + `2 x 23 us` simulated `80 KB` RDMA AllReduce per layer (`184 us` per 4L = `2.94 ms` per 64L):

| Mode / Context | 4L Median (us) | p10 / p90 (us) | GPU4 wall (hw) us | ANE4 (us) | **64L Projected Verify (ms)** | vs 1-Mac Served |
|---|---:|---:|---:|---:|---:|---:|
| `NO_KA_NORDMA` `8K` | `4140.5` | `3997.6 / 4207.8` | `1942.0 (1295.8)` | `2201.2` | `66.25 ms` | `1.41x` |
| **`KA+2x23usRDMA` `8K`** | **`4020.0`** | `3830.2 / 4110.2` | `1645.5 (1303.5)` | `2200.5` | **`64.32 ms`** (`62.84 ms` in v4) | **`1.46-1.49x`** |
| **`KA+2x23usRDMA` `32K`** | **`4220.1`** | `4075.0 / 4275.1` | `1841.6 (1483.8)` | `2204.3` | **`67.52 ms`** | **`1.57x`** |
| **`KA+2x23usRDMA` `64K`** | **`4543.7`** | `4416.6 / 4612.6` | `2126.8 (1767.2)` | `2231.4` | **`72.70 ms`** (`71.56 ms` in v4) | **`1.68-1.70x`** |
| **`KA+2x23usRDMA` `96K`** | **`4981.2`** | `4950.0 / 5025.0` | `2383.0 (2027.7)` | `2411.5` | **`79.70 ms`** | **`1.70x`** |

Note: Rank 1 (`9216` ch FFN, `+12.5%` FFN weights vs Rank 0 `8192` ch) should be measured in the next pass alongside `T=16` tree verify, simultaneous GPU+ANE FFN co-execution, and real two-Mac `m6 + m6b` `ibv_reg_mr` RDMA AllReduce.

## Cleanup and Safety Verification

- `DELETE_CACHE tp0_ffn_L00-03.aimodel -> rc=0 ok`, `DELETE_CACHE tp1_ffn_L00-03.aimodel -> rc=0 ok`.
- `dual_replica` restarted (`replica start: ok`, `load_s: 2.7 s`, listening on `18766`).
- `m6b-ane` lock released; `315 GiB` free on `m6b` (4% used); `m6:8765` untouched.
