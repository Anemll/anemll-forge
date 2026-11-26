# Arch 3A Optimization Suite on m6b (25 Nov 2026, branch `RDMA-tp2`)

Hardware: `m6b.local` (Apple M6, 24 GB, macOS 27.3 `26C5047e`), `dual_replica` paused via `$S/lock.sh` + `$S/replica.sh`, watchdog armed (`+1024 MB` swap limit), all 3 probe Core AI caches deleted from the same executable (`rc=0 ok`), and `dual_replica` verified back on `18766` in `2.9 s` (`315 GiB` disk free, `m6:8765` untouched).

Code: `research/v8_prefill/pipe/tp2/{export_arch3a_opt.py,tp2_mix_t.metal,tp2_arch3a_opt.m,run_arch3a_opt_m6b.sh}`.
Raw logs: `export_opt.log`, `arch3a_opt_run.log`.
Command: `zsh research/v8_prefill/pipe/tp2/run_arch3a_opt_m6b.sh`.

## Key Measured Results

### 1. Multi-Tile INT8 KV Parity (`p0=64`) and `T=16` Parity: PASS
- `L3` Full Attention with 64 history tokens + 8 verify tokens (72 total keys): `rel=0.01128`, `cos=0.999937`, `max_abs=0.1203` vs FP32 unquantized reference (`VERIFY_P64: PASS`).
- `T=16` Metal 4.1 GPU half-mixers `L0..L3` (`TP0 + TP1` vs FP32 reference):
  - `L0 (GDN)`: `rel=0.00070`, `cos=1.000000`, `max_abs=0.0173`
  - `L1 (GDN)`: `rel=0.00023`, `cos=1.000000`, `max_abs=0.0100`
  - `L2 (GDN)`: `rel=0.00048`, `cos=1.000000`, `max_abs=0.0035`
  - `L3 (Attn)`: `rel=0.00236`, `cos=0.999997`, `max_abs=0.0329`

### 2. Core AI Multi-Shape `T=8 + T=16` Weight Sharing + Rank 1 (`9216 ch`) Timing
- `tp0_ffn_L00-03_T8_T16.aimodel` (8 entries: `ffn_L{0..3}_T8` + `ffn_L{0..3}_T16`) is **`202.6 MB`** on disk (exact `1.0x` vs `T=8`-only `202.6 MB`).
- Loading the `T=16` entries after `T=8` entries took **`0 ms`** and **`+0.0 MiB` extra wired RAM**.
- **Rank 1 (`9216 ch`) is slightly faster than Rank 0 (`8192 ch`)**, and **`T=16` is faster than `T=8`** on Core AI mode 2 bonded ANE:

| Core AI Mode 2 Bonded ANE FFN (4 distinct rotating layers, `iters=80`) | Median / layer | p10 / p90 | 64L sum |
|---|---:|---:|---:|
| `Rank0 8192ch T=8` (shared pkg) | `580.6 us` | `544.5 / 669.6 us` | `37.16 ms` |
| **`Rank0 8192ch T=16` (shared pkg)** | **`516.6 us`** | `495.1 / 528.9 us` | **`33.07 ms`** |
| **`Rank1 9216ch T=8`** | **`563.4 us`** | `552.9 / 567.6 us` | **`36.06 ms`** |
| `Rank0 6144ch T=8` | `449.0 us` | `444.7 / 454.2 us` | `28.74 ms` |

### 3. Simultaneous `ANE || GPU` FFN Co-Execution Probe (Free `-7.0 ms` Across 64L)
While ANE executes the FFN (`6144 ch`), the Metal GPU is otherwise completely idle. Running a bandwidth-saturating GPU slice (`11.3 MB` = `2048 ch` VQ3 `2x64` or `22.6 MB` = `4096 ch` VQ3 `2x64`, 4 distinct rotating buffers) simultaneously with ANE `6144 ch` causes near-zero ANE slowdown:

| Co-Execution Configuration (`iters=80`, KA active) | Total wall / layer | ANE time | GPU time | Notes |
|---|---:|---:|---:|---|
| `GPU 11.3 MB (2Kch)` alone | `131.2 us` | - | `131.2 us` (`68.2 us` hw, `165.6 GB/s`) | Standalone GPU slice |
| `ANE 6K (6144 ch)` alone | `449.0 us` | `449.0 us` | - | Standalone ANE 6K |
| **`ANE 6K || GPU 11.3 MB (2Kch)`** | **`454.7 us`** | `437.5 us` | `137.0 us` | **`8192 ch` in `454.7 us` (`-110 to -126 us/L` = `-7.0 ms / 64L` vs ANE 8K!)** |
| `GPU 22.6 MB (4Kch)` alone | `197.5 us` | - | `197.5 us` (`138.4 us` hw, `163.3 GB/s`) | Standalone GPU 4K |
| **`ANE 6K || GPU 22.6 MB (4Kch)`** | **`486.5 us`** | `470.1 us` | `260.2 us` | **`10240 ch` in `486.5 us` (`-77 us/L` faster than Rank 1 9216ch ANE alone!)** |

This both eliminates any Rank 0 / Rank 1 split imbalance (`Rank 0 = 6144 ANE + 2048 GPU`, `Rank 1 = 6144 ANE + 3072 GPU`) and cuts 64-layer FFN latency by ~7 ms.

### 4. Full 4-Layer Real-Weight `T=16` Arch 3A Latency (Metal 4.1 `T=16` + Shared Core AI `T=16`)
Standalone `T=16` GPU half-GDN (`L0..L2`) takes `401.3-405.1 us` wall (`329.3-329.9 us` hw), matching `T=8` (`395-406 us`). Full 4-layer `T=16` loop (`KA + 2 x 26 us` simulated RDMA):

| Context | `T=16` 4L Median (p10 / p90) | `GPU4` (hw) | `ANE4` | `T=16` 64L (`16 x 4L`) | `T=8` 64L (`eefaa91`) | Delta for `2x` tokens |
|---:|---:|---:|---:|---:|---:|---:|
| `8192` | `4205.4 us` (`4059.2 / 4249.7`) | `1781.5 us` (`1429.8`) | `2210.0 us` | **`67.29 ms`** | `64.32 ms` | **`+2.97 ms` (+4.6%)** |
| `32768` | `4395.1 us` (`4288.0 / 4431.7`) | `2108.3 us` (`1748.9`) | `2067.5 us` | **`70.32 ms`** | `67.52 ms` | **`+2.80 ms` (+4.1%)** |
| `65536` | `5148.7 us` (`5126.6 / 5187.3`) | `2518.6 us` (`2157.8`) | `2415.7 us` | **`82.38 ms`** | `72.70 ms` | `+9.68 ms` (+13.3%) |
| `98304` | `5551.9 us` (`5514.2 / 5591.7`) | `2929.8 us` (`2570.1`) | `2410.8 us` | **`88.83 ms`** | `79.70 ms` | `+9.13 ms` (+11.5%) |

Note: Like `eefaa91`, these 4-layer timings use simulated RDMA (`2 x 26 us`) and omit LM head, embedding, final norm, state commit, and super-adapter side paths. Full end-to-end budget, tree verify (`anc`/`ctap`), real-prompt `p0=8K` parity, same-window `m6b` baseline, and real two-Mac RDMA AllReduce are next.
