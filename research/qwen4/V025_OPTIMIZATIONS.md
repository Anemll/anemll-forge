# Qwen4-35B-A3B `v0.2.5` Optimization Techniques & Empirical Findings

December 23, 2026 · Branch: `qwen4-35B` (`4638e30..04236ba`, 19 commits)

This note documents the GPU, scheduling, memory-residency, and verification techniques introduced or refined in **Anemll Forge `v0.2.5`** for **Qwen4-35B-A3B (56.4B total params w/ Engram)** across Apple Silicon families (`M1–M6`, `A18 Pro`, `A19 Pro`, `A20 Pro`). It extends [`M6_C_OPTIMIZE.md`](M6_C_OPTIMIZE.md) (`v0.2.4`), [`M5MAX_VS_SPLASH.md`](M5MAX_VS_SPLASH.md) (`v0.2.2–0.2.3`), [`M1MAX_VS_SPLASH.md`](M1MAX_VS_SPLASH.md) (`v0.2.3`), and [`OPTIMIZATIONS_SINCE_0.1.2.md`](ios_qwen4_verify/OPTIMIZATIONS_SINCE_0.1.2.md).

---

## 1. Bottleneck Model Behind `v0.2.5`

Community profiles from `#23`–`#38` revealed three distinct hardware regimes that could not be solved by a single global switch:

1. **Wide NAX Resident Macs (40c M5 Max, 64–80c M5 Ultra):** At `9–12 ms/verify cycle`, arithmetic and memory bandwidth are no longer the sole limiters. `--powermetrics` on an 80-core M5 Ultra (`#24`) confirmed the GPU clock stays pinned at peak **`1,620 MHz`** (`55.5 W`) during decode, meaning decode is **dispatch-, barrier-, and CPU-handoff-bound** (including ~290–314 µs verify→accept→draft handoff bubbles, 30 per-layer GDN `conv1d → recur` barriers, and `T=3..4` scalar-vs-MMA mismatches).
2. **Non-NAX Apple9 M4 Macs (`M4 / M4 Pro / M4 Max`):** M4 was omitted from `s->is_m3_ultra`, leaving it on dense `O(N²)` prefill attention (`241.7 tok/s` at 18K on M4 Pro) without sparse `draft_index` (`draft_index=0`). Enabling `m3u_opt` immediately exposed a second cliff on 24 GB machines: wiring a `13.3 GiB` persistent `MTLResidencySet` exceeded comfortable GPU wired headroom and thrashed decode (`95 → 20 tok/s`).
3. **8–16 GB Streaming Macs (`MacBook Neo A18 Pro 8 GB`, `M4 16 GB`):** Resident decode optimizations that assume zero-copy hardwired experts add working-set pressure (`buf_head1b`, `buf_eh_q8`) and double SSD prefill reads on 8 GB RAM (`10.08 → 20.16 GB`), making hardware- and RAM-gated defaults mandatory.

---

## 2. Core Optimization Techniques

### 2.1 GPU-Chained Speculative Decode (`Q4H_GPU_CHAIN=1`)
- **Commits & Code:** `9fa9ee4`, `db1a4c7`, `6172d34`, `f8fe9e2`, `0ae7150`, `58288a5`, `58f93e5` · [`q4_dense_kernels.metal`](m6_ane/q4_dense_kernels.metal), [`q4_metal4_full.inc.mm`](m6_ane/q4_metal4_full.inc.mm), [`HybridEngine.swift`](ios_qwen4_verify/AnemllForge/HybridEngine.swift).
- **Mechanism:**
  - Eliminates the Handoff #1 CPU–GPU synchronization bubble (~290–314 µs idle gap between Verify and Rollback/Catch-up/Draft) by chaining the full speculative cycle on GPU with a single CPU wait at `cb_post` completion.
  - **`q4_verify_accept_chain_kernel` (Wave 0, ~27 µs):** Performs exact speculative accept/reject on GPU, computes dynamic `PleArgs`, `30× GdnArgs`, and `QsaFullArgs`, writes indirect dispatch gates for rollback, 3-bucket exact KV catch-up (`n_acc == 1`, `n_acc == 2`, `n_acc >= 3`), and draft step 0, and builds draft step 0 `eh_in` before catch-up touches `buf_res_hc`.
  - **Overlapped Command Buffers:** Commits `cb_verify` without blocking, encodes `cb_accept → cb_rb ‖ cb_post` while the GPU executes the 8–12 ms verify pass (`cb_rb` overlaps ~96% with `cb_post` because they touch disjoint buffers), and waits once on `cb_post`.
- **Correctness Invariants Solved During Hardening:**
  1. **Sparse `draft_index` continuity past `6,144` (`db1a4c7`):** `M4DraftIndex` tracks `pooled_blocks` + a 128-float Shared `scratch_row`. Catch-up projects `idx.key` directly into `idx.raw[pos0 + 1 ..]`; draft step 0 projects into `idx.scratch_row` and copies to `idx.raw[pos0 + n_keep]` after `cb_post`, and `m4_append_draft_index` pools any pending 4-token blocks when execution seamlessly falls back to unchained sparse draft attention at `pos >= 6,144`.
  2. **Unconditional `pending_h` & multi-turn drain (`6172d34`, `f8fe9e2`):** Dedicated 32 KB Shared `buf_chain_pend_h` saves `res_hc[n_acc]` before early exit (preserving exact `eng->pending_h` on non-EOG cutoffs, `remaining == 1`, and `remaining == 2`), while `unwaited_rb_cb` and `unwaited_cu_cb` are tracked and drained at all 10 CPU-access / lifecycle boundaries so Turn-1 catch-up `eh_proj` can never overwrite Turn-2 prompt embeddings in `buf_res_hc`.
  3. **Safe post-verify fallback (`db1a4c7`):** Pre-checks `(mmap_direct_experts || buf_slru)`; if `gate_bad > 0` ever fires after verify started, finishes that single cycle cleanly on CPU, disables `s_chain_ok`, and never double-verifies on advanced state (verified via fault injection on cycle 5 of M6 `c11`, bit-exact hash).
- **Measured Isolated Impact (`Q4H_GPU_CHAIN=1` vs `0`):**
  - Base M5 (10c): **`+5.74%` `c11` (`93.8 → 99.2`) / `+9.07%` `tetris` (`132.8 → 144.9`)**, bit-exact.
  - M5 Max (40c): **`+2.12%` `c11` (`263.4 → 269.0`) / `+1.75%` `tetris` (`394.7 → 401.6`)**, bit-exact (gaps `< 0.5 ms`: `0.33 → 0.00 ms`, CPU `0.480 → 0.408 ms/tok`).
  - M5 Ultra (80c, `#24`): **`+1.68%` `tetris` (`491.2 tok/s`)**, bit-exact (`c11` deterministic hash diff; see §5).
  - M3 Ultra (60c, `0ae7150`): **`+2.0% to +3.4%`** decode, bit-exact, `12–18%` lower decode CPU, `~45–54%` fewer wakeups.
  - M1 Max (32c, `0ae7150`): **`+0.6% to +1.7%`** decode, bit-exact, `12–18%` lower decode CPU, `~45–54%` fewer wakeups (paired with `1.2 / 2.8` resident stop margins in `e121203`).
  - M6 (12c, `9fa9ee4`): **`+1.0%` `c11` / `+0.8%` `tetris`**, bit-exact, `-21%` CPU.
- **Default Guard:** `s->gpu_chain_default = s->resident_decode_opt && chain_tested_mac` (**M1, M3, M4, M5, M6 ON**; untested **M2** opt-in via `Q4H_GPU_CHAIN=1`).

### 2.2 Batch 2A Fused GDN Conv1D + SiLU + Decode Recurrence (`Q4H_GDN_CONV_FUSE=1`)
- **Commit & Code:** `8e9f0a2` · `gdn_conv_recur_fused_kernel` + `gdn_conv_update_bak_kernel` in [`q4_dense_kernels.metal`](m6_ane/q4_dense_kernels.metal) & [`q4_metal4_full.inc.mm`](m6_ane/q4_metal4_full.inc.mm).
- **Mechanism:**
  - Previously, each of the 30 GDN layers ran `conv1d + SiLU` into `buf_conv_out`, issued a full-GPU `MTLBarrierScopeBuffers`, and then ran decode recurrence.
  - `gdn_conv_recur_fused_kernel` reads `conv_state` read-only and evaluates the 4-tap `conv1d + SiLU` in registers directly from `qkvz_in` inside the recurrence kernel. A lightweight companion `gdn_conv_update_bak_kernel` updates the circular `conv_state` / backup buffer **concurrently** with `gdn_norm_gate_inplace_kernel`.
  - Eliminates **30 full-GPU barriers** and **30 `buf_conv_out` DRAM/SLC round-trips** per verify cycle.
- **Measured Isolated Impact:** M5 Ultra **`+1.09%` `c11` / `+1.13%` `prose`** (`#24`); M5 Max **`+0.46%` `c11` / `+0.43%` `prose`** — 100% bit-exact on both.
- **Default Guard:** ON whenever `s->resident_decode_opt` and `!s->pso_gdn_recur_w8`.

### 2.3 Concurrent Resident Verify (`Q4H_RESIDENT_CONC=1`) Scaling Law & Barrier Fix
- **Commits & Code:** `6172d34` + existing `Q4H_RESIDENT_CONC` (`v0.2.4`) in [`q4_metal4_full.inc.mm`](m6_ane/q4_metal4_full.inc.mm).
- **Correctness Fix (`6172d34`):** Made all five `m4_conc_barrier(enc)` calls in `m4_append_draft_index` and `m4_draft_attention` unconditional (previously gated on `s->m3u_opt`), eliminating a concurrent NAX verify race past `6,144` tokens (jumping M6 crossing-`6,144` clean decode from `174–182` to `191–192 tok/s` with `5/5` bit-exact hashes).
- **Empirical Width-Scaling Law (Isolated `Q4H_RESIDENT_CONC=1` vs `0`):**

| Chip | GPU Cores | `c11` Delta | `prose` Delta | Notes |
| --- | ---: | ---: | ---: | --- |
| **Apple M6** (`h18g`) | 12c NAX | **`+2.34%`** (`122.6 → 125.5`) | **`+2.22%`** (`113.5 → 116.0`) | Small GPU already near saturation on single kernel |
| **Apple M5** (`h17g`) | 10c NAX | **`+6.20%`** (`88.4 → 93.9`) | **`+9.33%`** (`83.9 → 91.7`) | High relative hide of small-op dispatch latency |
| **Apple M5 Max** (`h17c`) | 40c NAX | **`+5.68%`** (`255.0 → 269.5`) | **`+5.79%`** (`229.2 → 242.5`) | Strong overlap across independent dense/MoE/GDN ops |
| **Apple M5 Ultra** (`h17d`, `#24`) | 80c NAX | **`+9.06%`** | **`+9.34%`** | **`-0.75..1.05 ms` saved at every `T=2..8`** — single kernels under-fill 80 cores |

All four chips were 100% bit-exact between `CONC=1` and `CONC=0`.

### 2.4 Wide-GPU / NAX Ultra / M5 Max / M1 Max Kernel & Policy Tuning
- **Wide-GPU Early-Exit MTP Gate (`Q4H_MTP_EARLY=1` + `Q4H_MTP_GATE=1`, `25f273d`):** Extended resident early-exit MTP to wide GPUs including M5 Ultra (`s->resident_decode_opt`). Isolated A/B (`chain=0`) measured **`+12.04%` `c11` / `+14.09%` `prose`** on M5 Ultra (`#24`) and **`+6.94%` `c11` / `+7.87%` `prose`** on M5 Max (bit-exact).
- **Chip-Tuned MTP Stop Margins (`a6d3979`, `e121203`, `HybridEngine.swift`):**
  - M6 resident: `1.4 / 3.0` (`v0.2.4`).
  - **NAX Ultra (`M5 Ultra`) resident:** **`1.4 / 2.8`** (won 5/5 prompts on `#24`: `+1.3–1.9%` `c11`/`prose`/`story`, `+0.6%` `tetris`).
  - **M1 Max resident:** **`1.2 / 2.8`** (steep `+3.3 ms/row` MoE verify cost favors tighter stops on `c11`/`prose`).
  - Other devices: `0.6 / 1.4`.
- **`8K` Resident Prefill Chunks on NAX Ultra (`25f273d`, `34fc84d`):**
  - `m4_avail_memory_bytes()` returns a constant `4 GiB` on macOS, so `34fc84d` switched the gate to `[NSProcessInfo processInfo].physicalMemory >= (64ULL << 30)` on `s->is_ultra && eng->has_nax`.
  - Halves 64K prefill chunks (`16 → 8`), delivering **`+4.2–6.7%`** on 80-core M5 Ultra (`#24`, `#25` `+5.92%`), paired with the `s->buf_i8_moe` scratch fix to push 64K prefill to **`9,883–10,364 tok/s`** and standalone 32K to **`10,081–10,594 tok/s`**.
  - Kept at `4224` on 40-core M5 Max where smaller chunks fit SLC better (`+2.6–4.7%` faster & `-1 GB` RAM).
- **Wide-NAX `HC_VROW` Cap (`Q4H_HC_VROW`, `a6d3979`):** Caps exact-row scalar hyper-connection down-projection at **`T <= 2`** on wide NAX GPUs (`s->is_wide_gpu && eng->has_nax`), avoiding `+0.42 ms` (M5 Max) and `+0.51–0.62 ms` (M5 Ultra) regressions at `T=3..4` where MMA beats scalar dot products.
- **Dense Threadgroup Width & Per-Format Layouts (`a6d3979`, `037c0a9`):**
  - `Q4H_DENSE_NSG=8` default on NAX Ultra (`-0.09 ms/cyc`; `4` on non-Ultra resident Macs; `8` on A18 Mac).
  - `Q4H_M6_LAYOUT=1` promoted to M5 Max (`s->is_wide_gpu && !s->is_ultra`, `-0.15..-0.25 ms/cyc`).
  - Pure-GPU decode Swift fast-path (`037c0a9`, `-52 µs`) and macOS CLI App Nap suppression (`PlatformApp.setIdleTimerDisabled(true)` + `-NSAppSleepDisabled YES`, `0ae7150`).

### 2.5 Apple M3/M4 & A17 Pro Sparse QSA + `m3u_opt`, `< 36 GB` Residency Guard & iOS `v0.2.5` Decode Kernels
- **M4 / M3 Base-Pro-Max Omission & `< 36 GB` Residency Cliff (`58f93e5` + follow-up):** Before `v0.2.5`, `s->is_m3_ultra` checked only `M3 Ultra`, `M1/M2`, and `A18`, excluding **Apple M4**, **M3 Base / M3 Pro / M3 Max**, and **Apple A17 Pro**. Adding `M4` initially boosted 18K prefill `2.5–3.0×` on 24 GB M4 Pro but regressed decode `95 → 20 tok/s` because the `13.3 GiB` persistent `MTLResidencySet` saturated the 24 GB GPU wired-memory ceiling. Gating default `Q4H_M3U_RESIDENCY` to **`physicalMemory >= (36ULL << 30)`** restored full decode (`106–138 tok/s`) while keeping `550–751 tok/s` 18K prefill (`2.3–3.0×` FP16 / `2.4–2.5×` KV8, `4/4 PASSKEY PASS`, bit-identical hashes to M3 Ultra) and made enabling `M3` safe on 16–32 GB M3/M3 Pro Macs as well.
- **Apple A17 Pro (`iPhone 15 Pro / 15 Pro Max`, `h16p`, 6-core Apple9, 8 GB) & iOS `ios_decode_opt` (`a8925ae`):**
  - Extending `s->is_a18_mac` to `A17` unlocked Apple9 `m3u_opt` (`m3u_banked_f16` SLRU MoE prefill, 4-tok/TG KV8 QSA prefill, top-512 sparse QSA, pipelined-12 GDN), `Q4H_A18_AMX=1` CPU AMX prefill offload (`+50%` alone: `120.59 → 180.94 tok/s`), `Q4_MMA_HALF_B=1`, and small-Apple9 dense geometry — jumping `prefill4k` **`106.29 → 224.56 tok/s` (`2.11×` / `+111.3%` at `thermal=nominal`, `18.11 s`, bit-exact `PASSKEY PASS`, `10.08 GB` read)**.
  - Enabling `HEAD1B` (`65.6 MB`) + zero-extra-RAM `v0.2.5` decode kernels (`GDN_CONV_FUSE`, `VROW`, `HC_VROW`, `MTP_GATE`, `MTP_EARLY`, `QSA_SORTED`) at uncompensated `2048 MiB` SLRU hit an 8 GB XNU compressor spike on Run 2 (`fp=2,831 MB`, `comp=1,102 MB`, `max_cyc=3.69 s`). Compensating SLRU by **`-128 MiB`** (`2048 → 1920 MiB` CLI / `2.75 GB` GUI, `EH_Q8=0`, `.kv8` default) eliminated every spike (`fp=2,693 MB`, `comp=372 MB`, `max_cyc=363.6 ms`), slashed `HeadWall` **`6.6×` (`30.2 → 4.6 ms`)**, cut decode CPU `-52%` (`60.1 → 28.9 ms/tok`), and jumped warm `c11` **`6.25 → 14.12 tok/s` (`2.26×` / `+125.9%`)** (`11.95 tok/s` cold, `13.29 tok/s` `tetris`, bit-exact).
  - On **iPhone 17 Pro (`A19 Pro h18p`, 12 GB, `0L ANE GDN`)**, promoting M5/M6 NAX prefill & layout defaults (`s->ios_a19_nax_opt`: `Q4H_NAX_GDN=2`, `Q4H_NAX_QSA_SPARSE=1`, `Q4H_I8_PREFILL=7` @ `T >= 512` with `prefill_end()` scratch release, and `Q4H_M6_LAYOUT=1`) jumped `prefill4k` **`449.6 → 544.8 tok/s` (`+21.2%`; `550.4 tok/s` `I8=15`, bit-exact `PASSKEY PASS`, `comp=19–25 MB`, post-4K decode `9.87 → 12.54 tok/s`)**, `prefill16k` **`395.3 → 517.7 tok/s` (`+31.0%`, `-9.1 s`, `comp=0 MB`, `avail=3.04 GB`, `PASSKEY PASS`)**, and cut `c11` warm `med_cyc` `-11.4%` (`163.7 → 145.0 ms`; **`21.75 tok/s`** with `40L ANE ShExp`).
  - On **iPhone Duo (`A20 Pro h19p`, 12 GB)**, `s->ios_decode_opt` pure defaults boosted cold `c11` **`25.36 → 29.43 tok/s` (`+16.0%`, `med_cyc 103.6 → 95.6 ms`, `CPU -22%`, bit-exact `bea860c0`)**, warm `med_cyc` **`89.1 → 85.5 ms`**, and `745.83 tok/s` `prefill4k` (`nominal`, `PASSKEY PASS`).

### 2.6 Fail-Closed Cache-Safe CLI Guard (`-no_cache_mutations`) & Standardized Harnesses
- **Commits & Code:** `bdbf70e`, `970276e`, `425a74e` · [`App.swift`](ios_qwen4_verify/AnemllForge/App.swift), [`HybridEngine.swift`](ios_qwen4_verify/AnemllForge/HybridEngine.swift), [`ModelDownloader.swift`](ios_qwen4_verify/AnemllForge/ModelDownloader.swift), [`Qwen4VisionEncoder.swift`](ios_qwen4_verify/AnemllForge/Qwen4VisionEncoder.swift), [`profile_mac_gpu.sh`](profile_mac_gpu.sh), [`bench_m5u_session.sh`](bench_m5u_session.sh).
- **Mechanism:** Benchmarking against a user's machine must never silently purge their `AIModelCache` or Metal shader caches on build/bundle mismatches or overwrite saved weights preferences. `-no_cache_mutations` fails closed (`rc=2`) on any prohibited app-level cache purge, CoreAI/Vision compile/audit, `purgeMetalShaderCaches`, ledger/debug-log/prefix-cache/weights-dir/saved-folder-pref mutation, emits a verified `[NO_CACHE_MUTATIONS]` marker, and is enforced on every launch (including `xctrace`) by both benchmark harnesses.
- **Methodology Improvements:**
  - Alternating A/B trials with strict `token_hash` gating: repeat instability within the same configuration = hard **`FAIL` (`rc=1`)**; deterministic on/off text divergence = **`REVIEW REQUIRED` (`rc=3`)** with speed delta suppressed (`delta_pct_raw = null`); disturbed launches set `timing_valid = false` and never pass as clean `PASS`.
  - Standardized `--release` Speed Card (`RELEASE_CARD.md`) covering `c11`/`tetris`/`prose`/`math` + `4K`/`16K`/`32K` (`-max_ctx 40960`) / `64K` (`-max_ctx 65536`) in FP16 & KV8, plus automatic `>=48 GB` / `24–32 GB` / `16 GB` / `8 GB` RAM tiering (`--moe-cache`).

---

## 3. Environment Variable & Hardware-Guard Default Matrix (`v0.2.5`)

| Env Var | M1 (Res) | M2 (Res) | M3 (All) | M4 / M4 Pro | Base M5 | M5 Max | M5 Ultra | M6 | Neo (`A18` 8 GB) | iOS `A17/A18` (8 GB) | iOS `A19/A20` (12 GB) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q4H_GPU_CHAIN` | **1** | 0 *(opt-in)* | **1** *(Res)* | **1** *(Res)* | **1** | **1** | **1** | **1** | 0 | 0 | 0 |
| `Q4H_GDN_CONV_FUSE` | **1** | **1** | **1** *(Res)* | **1** *(Res)* | **1** | **1** | **1** | **1** | 0 | **1** | **1** |
| `Q4H_MTP_EARLY` / `GATE` | **1** | **1** | **1** *(Res)* | **1** *(Res)* | **1** | **1** | **1** | **1** | 0 | **1** | **1** |
| `Q4H_VROW` / `HC_VROW` | **1** (`<=4`) | **1** (`<=4`) | **1** (`<=4`) | **1** (`<=4`) | **1** (`<=4`) | **1** (`HC<=2`) | **1** (`HC<=2`) | **1** (`<=4`) | 0 | **1** (`<=4`) | **1** (`<=4`) |
| `Q4H_RESIDENT_CONC` | **1** | **1** | **1** | **1** | **1** | **1** | **1** | **1** | 1 | 1 | 1 |
| `Q4H_M3U_OPT` / Sparse QSA | **1** | **1** | **1** | **1** | NAX | NAX | NAX | NAX | **1** | **1** | NAX |
| `Q4H_A18_AMX` / `MMA_HALF_B` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **1** | **1** | 0 |
| `Q4H_M3U_RESIDENCY` | `>=36G` | `>=36G` | `>=36G` | `>=36G` *(0 on 24G)* | n/a | n/a | n/a | n/a | 0 | n/a | n/a |
| `Q4H_RESIDENT_PF_CAP` | `4224` | `4224` | `4224` | `4224` | `4224` | `4224` | **`8192`** (`>=64G`) | `4224` | `4224` | SLRU | SLRU |
| `Q4H_I8_PREFILL` (`T>=2K`) | 0 | 0 | 0 | 0 | **7** | **7** | **7** | **7** | 0 | 0 | **7** (`A19`, `T>=512`) / 0 (`A20`) |
| `Q4H_NAX_GDN` / `QSA_SPARSE` | n/a | n/a | n/a | n/a | **2 / 1** | **2 / 1** | **2 / 1** | **2 / 1** | n/a | n/a | **2 / 1** (`A19`) / 0 (`A20`) |
| `Q4H_DENSE_NSG` | `4` | `4` | `4` | `4` | `4` | `4` | **`8`** | `4` | `8` | `8` | `0` (auto) |
| `Q4H_M6_LAYOUT` | 0 | 0 | 0 | 0 | 0 | **1** | 0 | **1** | 0 | 0 | **1** (`A19`) / 0 (`A20`) |
| `Q4H_HEAD1B` | **1** | **1** | **1** *(Res)* | **1** *(Res)* | **1** | **1** | **1** | **1** | 0 | **1** (`1920M`) | **1** (`4416M`) |
| MTP stop margins (`min/hi`) | **`1.2/2.8`** | `0.6/1.4` | `0.6/1.4` | `0.6/1.4` | `0.6/1.4` | `0.6/1.4` | **`1.4/2.8`** | **`1.4/3.0`** | `0.6/1.4` | `0.6/1.4` | `0.6/1.4` |
| `Q4H_GDN_PIPE12_W16` / `REC_W8` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

*(Note: `(Res)` means `all_experts_resident == true`, i.e., `>= 24 GB` resident mode. `Q4H_I8_PREFILL=15` adds the opt-in FP16 NAX router bit `8` on top of default `7` = MoE + dense + mHC mix.)*

---

## 4. Rejected / Negative Experiments (Preserved with Evidence)

Keeping negative results prevents future regressions and documents real architectural boundaries:

| Experiment | Hardware Tested | Observed Outcome | Decision |
| --- | --- | --- | --- |
| **`Q4H_GDN_PIPE12_W16=1`** (512-TG prefill GDN) | M5 Ultra (`#24`), M2 Ultra (`#23`), M5 Max | Measured slower (`-1.5%` to `-2.3%` on M5 Ultra) due to higher threadgroup scheduling overhead | Default **OFF** (`34fc84d`), env opt-in only |
| **`Q4H_GDN_REC_W8=1`** (256-TG decode GDN) | M5 Ultra (`#24`), M5 Max | Measured slower and altered greedy output hash | Default **OFF** (`34fc84d`), env opt-in only |
| **`Q4H_HC_VROW` at `T=3..4`** on wide NAX | M5 Max (40c), M5 Ultra (80c, `#24`) | Scalar exact-row kernel lost to MMA (`+0.42 ms` M5M, `+0.51–0.62 ms` M5U at `T=4`) | Capped at **`T <= 2`** on wide NAX (`a6d3979`) |
| **`Q4H_RESIDENT_PF_CAP=8192`** on M5 Max | M5 Max (40c, 128 GB) | `4224` was **`+2.6–4.7%` faster** and used **`-1 GB`** RAM (better SLC locality) | Scoped `8192` to **NAX Ultra `>= 64 GiB`** only (`34fc84d`) |
| **`Q4H_M3U_RESIDENCY=1`** on 24 GB M4 Pro | M4 Pro (16c, 24 GB) | Wiring `13.3 GiB` hit GPU wired limit and collapsed decode **`95 → 20 tok/s`** | Gated default to **`>= 36 GiB`** Macs (`58f93e5`) |
| **MacBook Neo 8 GB `Combo B`** (`HEAD1B+EH_Q8+GDN_CONV_FUSE+VROW+HC_VROW+QSA_SORTED`, `-moe_cache_mib 1728`) | MacBook Neo (`A18 Pro`, 8 GB, `LPM=0`) | Cut `HeadWall` in half (`30.9 → 16.6 ms`), **but** regressed `c11` (`8.37 → 6.52`), `tetris` (`10.76 → 9.60`), `prefill4k` (`166.3 → 159.6`), doubled `prefill_read_GB` (`10.08 → 20.16 GB`), and caused **`PASSKEY MISSING`** under 8 GB memory pressure | **NO-GO** — kept `resident_decode_opt=false` on Neo |

---

## 5. Open Questions & `v0.2.6` Research Roadmap

1. **Deterministic `chain=1 != chain=0` Near-Tie Rounding:** On M5 Ultra FP16 crossing-`6,144`, `@Li-Lee` observed identical output text even when `chain=1` and `chain=0` differed by 1 draft (`173` vs `172` cycles, `453` vs `452` drafts). On M5 Max (FP16/KV8) and M4 Pro / M3 Ultra (FP16), a 1-draft batch-`T` shift can change FP rounding on a near-tie logit between `vrow` and MMA paths. Next check: re-run crossing-`6,144` with `Q4H_VROW=0 Q4H_HC_VROW=0` to isolate whether exact-row vs MMA accumulation explains 100% of the divergence.
2. **Breaking Past `320–491 tok/s` on `1,620 MHz`-Locked M5 Ultra:** With GPU clocks proven pinned at `1,620 MHz`, the remaining `~9.0 ms/cycle` breaks down into intra-layer verifier dispatch/barrier overhead and serial `T=1` drafter latency. Next targets: deeper intra-layer verifier fusion (reducing barriers per layer) and lower-overhead `T=1` MTP draft steps.
3. **Remaining Hardware Validations:** Validate `Q4H_GPU_CHAIN=1` on Apple M2 resident Macs (M2 Max / M2 Ultra) to remove the M2 opt-in gate. *(Physical iPhone Duo `A20 Pro h19p` `v0.2.5` sanity verification completed with zero regressions: warm `c11` `35.52 tok/s`, warm `tetris` `39.04 tok/s`, `prefill4k` `697.38 tok/s` `PASSKEY PASS`, `16/16` Mode-2 ANE bundles verified.)*
