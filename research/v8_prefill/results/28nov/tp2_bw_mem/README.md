# 28 Nov 2026: Two-Mac `TP2_ONLY` Memory Bandwidth (GB/s) & Per-Box RAM Footprint Benchmarks

Measured on live `r20c` + `f89439b` (`m6` 32 GB rank 0 + `m6b` 24 GB rank 1; Apple M6, 12-core GPU, **170 GB/s** peak DRAM per Mac = **340 GB/s** combined across two Macs).

All raw logs (`TP2_PROFILE=2` on both workers, `TP2_DRAFT_PROF=1` on server, hot post-32K `footprint` + `vmmap --summary` + `vm_stat`, and production restore smoke `sha 49879196586c21d7`) are archived in `raw_logs/01..07` and reproduced by `scripts/analyze_bw_mem.py`.

---

## 1. Achieved Memory Bandwidth (`bytes / measured_ms`, 1x per Mac vs 2x Combined)

Exact on-disk weight sizes read per decode step (decimal MB, `1 MB / 1 ms = 1 GB/s`):
- **Target 64L mixers (`gpu/`):** `2,888.0 MB` on `m6` (`336.9 MB` GDN L00-23 `VQ2x16` + `1,859.1 MB` GDN L24-63 `LUT4` + `691.9 MB` Attn 16L) + `2,888.2 MB` on `m6b` = **`5,776.2 MB`** combined.
- **Target 64L decode FFN (`gpu/`, `VQ2x64`):** `3,186.3 MB` on `m6` (`8,192` ch) + `3,576.6 MB` on `m6b` (`9,216` ch) = **`6,762.9 MB`** combined.
- **Target 64L prefill FFN (`ane/`, `WL3A8`):** `3,117.7 MB` on `m6` (`8K`) + `3,502.1 MB` on `m6b` (`9K`) = **`6,619.9 MB`** combined.
- **Shared 248K LM head (`head_tp{0,1}_half.aimodel`, 124,160 rows/Mac):** `317.85 MB`/Mac = **`635.7 MB`** combined.
- **DFlash2 5L drafter (`drafter_tp2_bal`, balanced `8704/8704`):** `466.65 MB`/Mac (`93.33 MB x 5`) = **`933.3 MB`** combined (+ `21.05 MB`/Mac = `42.1 MB` combined full `W=2048` FP16 ring K/V; `fc` `32.8 MB` hidden behind target head via `TP2_PRE_KV=1`).
- **INT8 KV cache read per verify:** `16 layers x pos x 1,032 B` per Mac (`126.2 MB`/Mac at 8K, `532.0 MB`/Mac at 32K).

| Stage / Workload (`r20c` + `f89439b`) | Unit | Bytes Read (R0 / R1 / 2x) | Measured Time (R0 / R1 / sync) | Achieved BW per Mac (R0 / R1) | **2x Combined BW** | **% of 340 GB/s** | Raw Log |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Target 64L Mixers (`T=8`, 2K)** | 2x GPU | 2,892 / 2,892 / 5,784 MB | 20.60 / 20.00 / 20.60 ms | 140.4 / 144.6 GB/s | **280.8 GB/s** | **82.6%** | `03`, `04`, `07` |
| **Target 64L Mixers (`T=8`, 8K)** | 2x GPU | 3,014 / 3,014 / 6,029 MB | 21.45 / 21.20 / 21.45 ms | 140.5 / 142.2 GB/s | **281.0 GB/s** | **82.7%** | `03`, `04`, `07` |
| **Target 64L Mixers (`T=8`, 32K, +1.06 GB KV)** | 2x GPU | 3,420 / 3,420 / 6,840 MB | 25.80 / 23.60 / 25.80 ms | 132.6 / 144.9 GB/s | **265.1 GB/s** | **78.0%** | `03`, `04`, `07` |
| **Target 64L Mixers (`T=16`, 2K)** | 2x GPU | 2,891 / 2,891 / 5,783 MB | 22.30 / 20.80 / 22.30 ms | 129.7 / 139.0 GB/s | **259.3 GB/s** | **76.3%** | `03`, `04`, `07` |
| **Target 64L Decode FFN (`T=8`, 2K, `VQ2x64`)** | 2x GPU | 3,186 / 3,577 / 6,763 MB | 29.70 / 31.10 / 31.10 ms | 107.3 / 115.0 GB/s | **217.5 GB/s** | **64.0%** | `03`, `04`, `07` |
| **Target 64L Decode FFN (`T=16`, 2K, `VQ2x64`)** | 2x GPU | 3,186 / 3,577 / 6,763 MB | 32.00 / 32.10 / 32.10 ms | 99.6 / 111.4 GB/s | **210.7 GB/s** | **62.0%** | `03`, `04`, `07` |
| **Target 64L Body GPU-only (`T=8`, 2K)** | 2x GPU | 6,078 / 6,469 / 12,547 MB | 50.30 / 51.10 / 51.10 ms | 120.8 / 126.6 GB/s | **245.5 GB/s** | **72.2%** | `03`, `04`, `07` |
| **Target 64L Body Wall (`T=8`, 2K, incl. 128x RDMA + CPU)** | 2x GPU+RDMA | 6,078 / 6,469 / 12,547 MB | 55.80 / 55.70 / 55.80 ms | 108.9 / 116.1 GB/s | **224.9 GB/s** | **66.1%** | `03`, `04`, `07` |
| **Target 64L Body Wall (`T=16`, 2K, incl. 128x RDMA + CPU)** | 2x GPU+RDMA | 6,078 / 6,468 / 12,546 MB | 61.60 / 62.10 / 62.10 ms | 98.7 / 104.2 GB/s | **202.0 GB/s** | **59.4%** | `03`, `04`, `07` |
| **Target End-to-End Verify (`T=8`, 8K, body+head+KV)** | 2x GPU+ANE | 6,523 / 6,904 / 13,427 MB | 59.8 ms (server wall) | 109.1 / 115.5 GB/s | **224.5 GB/s** | **66.0%** | `04b`, `07` |
| **Target End-to-End Verify (`T=8`, 32K, body+head+KV)** | 2x GPU+ANE | 6,929 / 7,310 / 14,239 MB | 64.7 ms (server wall) | 107.1 / 113.0 GB/s | **220.1 GB/s** | **64.7%** | `04b`, `07` |
| **LM Head `head_T8` (raw isolated)** | 2x ANE | 317.9 / 317.9 / 635.7 MB | 2.269 ms | 140.1 / 140.1 GB/s | **280.2 GB/s** | **82.4%** | `tp2_drafter/03` |
| **LM Head `head_T8` (raw 4-Engine `ANE \|\| GPU`)** | 2x ANE+GPU | 317.9 / 317.9 / 635.7 MB | 2.099 ms | 151.4 / 151.4 GB/s | **302.9 GB/s** | **89.1%** | `tp2_drafter/03` |
| **LM Head `head_T8` (live, overlapping GPU commit/pre-KV)** | 2x ANE \|\| GPU | 317.9 / 317.9 / 635.7 MB* | 3.01 ms (live `GPU_DRAFT_PROF`) | 105.6 / 105.6 GB/s* | **211.2 GB/s*** | **62.1%*** | `04b`, `07` |
| **DFlash2 5L Drafter Body (`T=8`, 2K, incl. 10x RDMA)** | 2x GPU | 466.7 / 466.7 / 933.3 MB | 4.72 ms (`GPU_DRAFT_PROF`) | 98.9 / 98.9 GB/s | **197.7 GB/s** | **58.2%** | `04b`, `07` |
| **DFlash2 5L Drafter Body (`T=8`, 8K-32K, +full `W=2048` ring)** | 2x GPU | 487.7 / 487.7 / 975.4 MB | 4.95 ms (`GPU_DRAFT_PROF`) | 98.5 / 98.5 GB/s | **197.1 GB/s** | **58.0%** | `04b`, `07` |
| **DFlash2 Total Draft (`T=8`, 2K -> 32K, body+head)** | 2x GPU+ANE | 1,569 -> 1,611 MB (2x) | 7.78 -> 8.01 ms | 100.8 / 100.6 GB/s | **201.7 -> 201.1 GB/s** | **59.3 -> 59.2%** | `04b`, `07` |
| **Prefill `PF4096` (`8x512` tiles, 0..4K -> 24K..28K)** | 2x GPU+ANE | 99.2 GB weights / 4096 tok | 3,341 -> 4,201 ms (1,226 -> 975 tok/s) | ~14.9 -> 11.8 GB/s (weight-read) | **29.7 -> 23.6 GB/s** | **Compute-bound** | `03`, `04`, `07` |

*\*Live `head_T8` (`3.01 ms`) also overlaps GPU `commitRank64 + draft_sel_hp` (draft) or `TP2_PRE_KV=1` (`fc` + 5L K/V, ~50 MB/Mac, verify) on the shared DRAM bus; `211.2 GB/s` counts only the `635.7 MB` head weights.*

### Key Bandwidth Findings
1. **Effective 2x DRAM scaling vs 1x C1 Hybrid:** Single-Mac `v8_dec8ts_c1` (`10.92 GB` target chunks + `0.64 GB` head = `~11.56 GB`) verifies 2K `T=8` in `101.5-104.5 ms` (`~113 GB/s`, `66.5%` of 170 GB/s) and drafts in `13.4-14.3 ms` (`~115 GB/s`, `67.6%` of 170 GB/s). Two-Mac `TP2_ONLY` sustains **`224.5 GB/s`** end-to-end verify (**`1.98x`** 1x effective bandwidth, `66.0%` of 340 GB/s) and **`201.7 GB/s`** end-to-end draft (**`1.75x`** 1x effective bandwidth).
2. **Where decode bandwidth goes:** Target 64L mixers saturate **`281 GB/s` (`82.7%` of 340 GB/s)** (`140-145 GB/s`/Mac), while `VQ2x64` decode FFN achieves **`217.5 GB/s` (`64.0%`)** (`107 GB/s` R0 / `115 GB/s` R1) due to 2-bit codebook unpack + online 1,024-wide FWHT Hadamard compute and the `8,192 / 9,216` rank imbalance (`R1` takes `+1.40 ms` longer than `R0` on every `T=8` verify).
3. **Prefill crossover (`PF4096`, `raw_logs/03, 04`):** Weight-read rate is only `29.7 -> 23.6 GB/s` because `T=512` tiles are compute-bound. From `0..8K` context, rank 1's 9K ANE FFN (`ane_busy = 3,330-3,411 ms`, `99.4%` busy) sets wall time (`1,226 -> 1,197 tok/s`). Above **`12K` context**, `R0` GPU attention (`gpu_mix = 3,584 -> 4,189 ms`, `99.7%` busy) crosses over `ane_busy` and becomes the bottleneck.

---

## 2. `TP2_ONLY` Memory Requirements Per Box (`m6` 32 GB vs `m6b` 24 GB, `Lmax=98,304`)

Captured directly via `footprint -p`, `vmmap --summary`, `vm_stat`, and `worker_r{0,1}.log` immediately after running 32K prefill + decode (`raw_logs/05_hot_footprint_m6_m6b.log`).

> **Important macOS accounting note:** Core AI ANE bonded `.aimodel` weights live in **`Owned physical footprint (unmapped) (neural) (nofootprint)`**, which is **wired physical RAM** (`vm_stat` wired pages jump by `+3.41 GiB` on `m6` and `+3.79 GiB` on `m6b` on worker load) but is **excluded from `ps rss` and `phys_footprint`**. Similarly, `tp2_worker` maps target and drafter GPU weights with `mmap(PROT_READ, MAP_PRIVATE)` + `newBufferWithBytesNoCopy`, so they appear as clean file-backed pages (`0` anonymous `phys_footprint`), yet MUST stay resident in unified RAM during active decode to avoid SSD paging.

| Memory Component (`Lmax=98,304` / 96K ctx) | `m6` (Rank 0, 32 GB Mac) | `m6b` (Rank 1, 24 GB Mac) | Notes & Source |
| --- | ---: | ---: | --- |
| **1. `tp2_worker` `phys_footprint` (dirty anonymous + Metal + SHM)** | **3,167 MB** (`3.09 GiB`, peak `3,257 MB`) | **2,948 MB** (`2.88 GiB`, peak `3,038 MB`) | `raw_logs/05` (`footprint -p`) |
| - `IOAccelerator (graphics)` (Metal buffers) | 2,683 MB (`2.62 GiB`) | 2,683 MB (`2.62 GiB`) | Identical on both ranks: **2,316 MiB (`2.26 GiB`) 96K KV cache** (`K8` 768 + `V8` 768 + `Vf` FP8 prefill 768 + `KS/VS` 12 MiB; `24 KiB/tok/Mac`), `~55 MiB` GDN states (`48L`), `20.1 MiB` drafter ring (`5L x W=2056`), `~290 MiB` prefill/decode scratch |
| - POSIX shared memory (`Untagged`) | 231 MB (`208 MiB` ctrl + `16 MiB` RDMA) | 15 MB (`16 MiB` RDMA only) | Rank 1 has no `/tp2o_ctrl_r0` |
| - `IOSurface` (ANE I/O surfaces) | 168 MB | 168 MB | `286-287` IOSurfaces (`x512` zero-copy + head) |
| - `Malloc` / runtime overhead | 45-142 MB | 45-140 MB | Worker heap |
| **2. `tp2_worker` ANE `neural` (wired, `nofootprint`)** | **3,443 MB** (`3.36 GiB`, peak `3,447 MB`) | **3,818 MB** (`3.73 GiB`, peak `3,822 MB`) | `8x` `WL3A8` prefill FFN (`3,118` / `3,502 MB`) + `head_tp{0,1}_half` (`318 MB`). Rank 1 is `+375 MB` larger (`9K` vs `8K` FFN) |
| **3. `tp2_worker` Hot `mmap` GPU Weights (clean file-backed)** | **6,576 MB** (`6.12 GiB`) | **6,967 MB** (`6.49 GiB`) | Target `gpu/` (`6,074` / `6,465 MB`) + balanced drafter (`502 MB` = `478.9 MiB`). Virtual `mapped file` is `7.6 / 7.9 GiB` (also includes demand-paged `2.37 GiB` `embed_tokens_fp16.npy`) |
| **4. `tp2_rdma_helper` `phys_footprint`** | **18 MB** | **18 MB** | Isolated RDMA queue-pair process |
| **Subtotal: `TP2_ONLY` Worker + Helper (Active Hot Set)** | **~13.2 GB (`12.6 GiB`)** | **~13.8 GB (`13.1 GiB`)** | Fits comfortably on a **24 GB** worker node (`~15.5 GiB` incl. macOS `~2.3 GiB` wired) |
| **5. `v8_server.py` (Python API + prompt cache, `m6` only)** | **1,562 MB** `phys_footprint` + **920-1,525 MB** `neural` + **246 MB** mapped (`~2.7-3.3 GiB` total) | **0 MB** (no server) | `phys_footprint` grows by `~234 MB` per 7.4K KV prompt-cache snapshot. **Optimization note:** `920-1,525 MB` `neural` is an unused 1x ANE `dflash2` + `head_T8` still loaded via `--draft` even with `TP2_GPU_DRAFTER=1` |
| **Total Active RAM Required (96K `TP2_ONLY`)** | **~15.9-16.5 GB (`15.3-15.9 GiB`)** (`~14.1 GiB` w/o unused Py ANE) | **~13.8 GB (`13.1 GiB`)** | **24 GB/node minimum recommended for 96K** (zero paging); `16 GB` node is too tight at 96K without reducing `Lmax` |
| **On-Disk Footprint (per box, TP2 packages)** | **12.56 GB (`11.70 GiB`)** | **13.33 GB (`12.41 GiB`)** | Target (`8.62 / 9.01 GB` incl. `2.54 GB` emb) + ANE (`3.44 / 3.82 GB`) + Drafter (`0.50 GB`) |

### Comparison vs Single-Mac `1x C1 Hybrid` (`v8_dec8ts_c1`, 96K)
- **Single-Mac `1x C1 Hybrid` (`v8_server.20261127-113616.log`, `watchdog_v8_server.log`):** `phys_footprint` = `3,361 MB` after load -> **`4,295-4,564 MB` (`4.2-4.5 GiB`)** active (1 Mac holds all 4 KV heads instead of 2), plus `10.92 GB` target `.aimodel` chunks + `~1.1 GB` drafter (`~15-17 GiB` active RAM on one Mac).
- **Why each `TP2_ONLY` worker still uses ~`12.6-13.1 GiB` (not half of 1x):**
  1. Each Mac stores **two quantized copies of its target FFN half**: `VQ2x64` on GPU for decode (`3.19 / 3.58 GB`) AND `WL3A8` on ANE for prefill (`3.12 / 3.50 GB`).
  2. Each Mac stores an extra `768 MiB` `Vf` FP8 V-cache buffer alongside INT8 `V8` (`768 MiB`) to enable `FP8xFP8` prefill P x V.
  3. On `m6`, `v8_server.py` currently retains `~1.49 GiB` of unused 1x ANE drafter/head neural memory (`--draft`), which can be reclaimed cleanly whenever `TP2_GPU_DRAFTER=1` is active.
