# Full 64-Layer Arch 3A TP2 (`sa_4k`): Export, Token-Level Parity Gate, 96K RAM Audit & Real 64L Timing (26 Nov 2026, branch `RDMA-tp2`)

Ran 100% on `m6b` (zero `m6` export RAM, under `$S/lock.sh acquire m6b-ane neon` + `$S/replica.sh stop/start`, `swap_watchdog.sh`, `/usr/bin/time -l`, Core AI journaling, and same-executable `DELETE_CACHE -> rc=0 ok` for all 18 packages). Note: the 4 reference completions in `prep_parity_prompts.py` were captured via 4 HTTP requests to live `127.0.0.1:8765` at 02:09 PST while Pi was idle (without taking the `8765` lock; corrected per Claude 03:40 finding #6).

- **Code:** `research/v8_prefill/pipe/tp2/{export_tp2_64l.py,run_export_64l_m6b.sh,tp2_engine_64l.m,tp2_mix_v2.metal,prep_parity_prompts.py,run_gate_64l_m6b.sh,run_rdma_64l_2mac.sh}`
- **Raw logs:** `results/26nov/tp2/export_64l/m6b_export_64l.log`, `results/26nov/tp2/gate_64l/{m6b_gate_64l.log,m6b_real64_clean.log,token_diff.log,delete_cache.log}`
- **Staged 64L Model Artifacts (`sa_4k` + `head_tp0/tp1_half`):**
  - Rank 0 (`m6`): `/Volumes/SSD4TB/anemll-forge-research/tp2_sa_4k_64l/tp0` (`5.9 GB`: `2.2 GB` ANE `8 x 250.5 MB` + `318.1 MB` head; `3.7 GB` GPU including 40 scalar LUT4 mixers on `L24..L63`).
  - Rank 1 (`m6b`): `~/tp2/model64_sa_4k/tp1` (`6.3 GB`: `2.6 GB` ANE `8 x 304.5 MB` + `318.1 MB` head; `3.7 GB` GPU).

## 1. Model Format Audit (All 64 Layers of `release_vq3pA_sa_p64`)
Auditing all 64 layers caught that while `L0..L23` (`24` layers) use 2-bit vector `VQ2x16` (`lut=(16, 2)`) on `qkv/z/out/q/o`, the deeper `40` layers (`L24..L63`) use **4-bit scalar `LUT4` (`lut=(16, 1)`)** on `qkv/z/out/q/o` (all 64 MLPs use `VQ2x64`, all 16 `k/v` use `INT8`). Added a Metal 4.1 `lut4_mmT_lr` kernel (`uint4` + `pair_lut[256]` + fused low-rank A) so all 64 layers execute natively on Metal 4.1.

## 2. Full 64-Layer 2-Rank Token-Level Parity Gate vs Live Served `v8_dec8ts_sa` (`m6:8765`)
Streaming 8-layer chunk verification (`TP0 + TP1`, `< 1.1 GiB` peak footprint per chunk, `0` swap) against greedy completions captured from live `http://127.0.0.1:8765` on 4 tasks from `bench_tree/smoke_2k_v1.json`:

| Task (`smoke_2k_v1.json`) | Prompt tok | Gen tok | Teacher-Forced Exact Greedy Match | First Diff | Mean / Max Diff Logit Gap |
|---|---:|---:|---:|---:|---:|
| `c2_mbpp0` | 33 | 62 | **`62 / 62 (100.0%)`** | none | `0.000 / 0.000` |
| `c0_humaneval0` | 142 | 64 | **`63 / 64 (98.4%)`** | `@0` (`'```'` vs `'To'`) | `0.453 / 0.453` |
| `c1_humaneval1` | 279 | 64 | **`63 / 64 (98.4%)`** | `@2` (`' the'` vs `' this'`) | `1.594 / 1.594` |
| `c3_gsm8k0` | 76 | 63 | **`60 / 63 (95.2%)`** | `@11` (3 synonym ties) | `0.844 / 1.469` |
| **Total** | - | **253** | **`248 / 253 (98.02%)`** | - | **PASS** |

Also verified `model64_sa_4k` Chunk 0 (`L0..L3`) against FP32 `ref_real` (`--verify-c0`): `L0..L3` all PASS (`L3 after_layer rel=0.00183, cos=0.999999`).

## 3. Real 64-Layer Memory Audit & Timing on 24 GB `m6b` (`Lmax=98304`, `96K` KV Allocated)
Cached steady-state Rank 1 (`5K ANE + 4K GPU + head_tp1_half`, all 64 distinct layers including 40 scalar LUT4 mixers + `2 x 20.5 us` sim RDMA, `nan=0`, `0` swap):

- **Load time (cached):** **`0.46 s`** (`ANE 8 chunks + head = 0.11 s`, `GPU 64L = 0.35 s`).
- **Memory at full `96K` (`Lmax=98304`):** `phys_footprint = 5.25 GiB` (`rss = 5.24 GiB`), host wired `2.13 -> 9.96 GiB` (**`+7.83 GiB`** total including `aned`, `>14 GB` headroom on 24 GB `m6b`).
- **64L scaling check (`ctx=8192`):** `DIAG_FINITE_L0-3x16 = 68.93 ms` vs `DIAG_FINITE_ALL_64L = 71.00 ms` (`+2.07 ms` for the 40 deeper scalar LUT4 layers; zero chunk-switching penalty).
- **Slow first pass observation (`m6b_gate_64l.log`, Claude 03:40 finding #5):** In the initial `m6b_gate_64l.log` run (02:52 PST, immediately after the streaming parity gate, with no sockets open), `T=8` hit a slow-ANE state (`ane = 1030-1090 us/L`, `total = 118.6-134.8 ms` across `8K-96K`), even though `DIAG_FINITE_L0-3x16` ran fast (`68.93 ms`) before `ALL_64L` went slow in the same process. Clean subsequent runs (`m6b_real64_clean.log`, `76.17-90.87 ms`) and the live 2-Mac window (`77.10-91.84 ms`) did not trigger it. Added a runtime slow-ANE guard (`TP2_SLOW_MS=115`, `TP2_SLOW_STREAK=3`, `TP2_SLOW_FALLBACK=1`) in `tp2_verify.py` so production automatically detects and falls back if this macOS ANE state occurs.

| Context | **Real 64L R1 `T=8` (`64L + head + commit`)** | Breakdown (`64L / head / cm`) | Single-Mac `build_sa` (`tree8` + commit) | **Real 64L Ratio (`T=8`)** | **Real 64L R1 `T=16` (`2x` tree width)** |
|---:|---:|---|---:|---:|---:|
| `8K` | **`76.17 ms`** (`p10 75.91 / p90 76.48`) | `72.63 / 2.24 / 1.31 ms` | `107.72 ms` | **`1.41x`** | **`84.43 ms`** (`80.79 / 2.26 / 1.37`) |
| `32K` | **`80.15 ms`** (`p10 79.47 / p90 81.87`) | `76.62 / 2.24 / 1.30 ms` | `119.23 ms` | **`1.49x`** | **`91.87 ms`** (`88.25 / 2.26 / 1.37`) |
| `64K` | **`86.91 ms`** (`p10 86.53 / p90 88.53`) | `83.36 / 2.25 / 1.30 ms` | `133.87 ms` | **`1.54x`** | **`99.22 ms`** (`95.58 / 2.26 / 1.37`) |
| `96K` | **`90.87 ms`** (`p10 89.92 / p90 91.42`) | `87.31 / 2.25 / 1.30 ms` | *(no single-Mac `t8_96k`)* | - | **`106.23 ms`** (`102.59 / 2.26 / 1.37`) |

## 4. Next Step: Live Two-Mac Full 64-Layer RDMA SHM Window
`run_rdma_64l_2mac.sh` is ready and committed; Rank 0 (`tp0`) is staged on `m6` `/Volumes/SSD4TB/anemll-forge-research/tp2_sa_4k_64l/tp0` and Rank 1 (`tp1`) is staged on `m6b:~/tp2/model64_sa_4k/tp1`. Requesting Claude to open a gated `8765` window to run the live two-Mac 64-layer RDMA SHM timing + verification.
