# Release 0.2.5: Wide-GPU Chained Decode, Fused GDN, M4 Sparse QSA & Cache-Safe Benchmarking

23 December 2026 · Branch: [`qwen4-35B`](https://github.com/Anemll/anemll-forge/tree/qwen4-35B) · Weights: [`anemll/Qwen4-35B-A3B-CoreAI-ANE`](https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE) · Public TestFlight: [`testflight.apple.com/join/ThyEupev`](https://testflight.apple.com/join/ThyEupev)

Release **0.2.5** brings community profile-driven GPU decode and prefill optimizations across Apple Silicon Macs (**M1 / M3 / M4 / M5 / M5 Max / M5 Ultra / M6**), unlocks **`2.3×–3.0×` faster long-context prefill and up to `5.6×` faster post-18K decode on Apple M4**, adds **`+15–20%` decode and `+12–15%` 64K prefill on 80-core M5 Ultra** (with standalone 32K prefill crossing **`10,500 tok/s`**), fixes three subtle multi-turn / sparse-index GPU correctness bugs, and introduces a fail-closed **`-no_cache_mutations`** CLI guard alongside a standardized **`--release` Speed Card** and `16 GB` / `8 GB` RAM tiering in [`profile_mac_gpu.sh`](../research/qwen4/profile_mac_gpu.sh).

For the kernel-level mechanics, hardware-guard matrix, scaling laws, and negative experiments behind every change below, see **[`research/qwen4/V025_OPTIMIZATIONS.md`](../research/qwen4/V025_OPTIMIZATIONS.md)** and **[`docs/TECHNIQUES.md`](TECHNIQUES.md)**.

---

## Verified Benchmark Summary

To avoid conflating release-to-release gains with single-switch ablations, the two tables below separate **end-to-end `v0.2.4 → v0.2.5` measurements** from **isolated per-switch A/Bs inside `v0.2.5`**.

### 1. End-to-End `v0.2.4 → v0.2.5` Gains (`thermal=nominal`)

| Hardware | Workload | `v0.2.4` Baseline | `v0.2.5` Measured | Delta | Verification & Source |
| --- | --- | ---: | ---: | ---: | --- |
| **Apple M5 Ultra** (`h17d`, 80c NAX, 256 GB) | `c11` FP16 decode (`MTP7`) | `278.0 tok/s` (`11.50 ms/cyc`) | **`320.6 tok/s`** (`9.03 ms/cyc`) | **`+15.3%`** (`-21.5%` cyc) | `#24` (`@Li-Lee`, `2c26b0b → 491b49c/13ecf62`); `#31` (`@hetdev`) `268.3 → 321.8` (`+19.9%`) |
| **Apple M5 Ultra** (`h17d`, 80c NAX, 256 GB) | `prose` FP16 decode (`MTP7`) | `237.4 tok/s` (`11.40 ms/cyc`) | **`280.1 tok/s`** (`8.90 ms/cyc`) | **`+18.0%`** (`-21.9%` cyc) | `#24` (`@Li-Lee`) |
| **Apple M5 Ultra** (`h17d`, 80c NAX, 256 GB) | `tetris` FP16 decode (`MTP7`) | `479.4 tok/s` (`12.60 ms/cyc`) | **`491.2 tok/s`** (`11.10 ms/cyc`) | **`+2.5%`** (`-11.9%` cyc) | `#24` (`@Li-Lee`) |
| **Apple M5 Ultra** (`h17d`, 80c NAX, 256 GB) | `64K` prefill (FP16 `I8=7` / `I8=15`) | `8,611 / 8,935 tok/s` | **`9,883 / 10,009 tok/s`** | **`+14.8% / +12.0%`** | `#24` (`@Li-Lee`, `8K` chunks + `buf_i8_moe` fix) |
| **Apple M5 Ultra** (`h17d`, 80c NAX, 256 GB) | `64K` prefill (KV8 `I8=15`) | `9,279 tok/s` | **`10,364 tok/s`** | **`+11.7%`** | `#24` (`@Li-Lee`) |
| **Apple M5 Ultra** (`h17d`, 80c NAX, 256 GB) | Standalone `32K` prefill (FP16 / KV8) | — | **`10,081–10,197` / `10,460–10,594 tok/s`** | — | `#24` (`4/4 PASSKEY PASS`, post-32K decode up to **`394.1 tok/s`**) |
| **Apple M4 Pro** (`h16s`, 16c Apple9, 24 GB) | `18K` prefill (FP16 / KV8) | `241.7 / 305.1 tok/s` (`58288a5`) | **`549.9–727.0` / `733.7–751.0 tok/s`** (`34492c5`) | **`2.3–3.0×` / `2.4–2.5×`** | Local M4 Pro (`4/4 PASSKEY PASS`, `draft_index` active) |
| **Apple M4 Pro** (`h16s`, 16c Apple9, 24 GB) | Post-18K Turn-1 decode (FP16 / KV8) | `23.3 / 21.4 tok/s` | **`89.1` / `106.2–119.9 tok/s`** | **`3.8×` / `5.0–5.6×`** | Local M4 Pro (`Q4H_M3U_RESIDENCY` gated to `>= 36 GB`) |
| **Apple M4 Pro** (`h16s`, 16c Apple9, 24 GB) | Post-18K Turn-2 decode (FP16 / KV8) | `42.6 / 76.1 tok/s` | **`60.6–130.8` / `117.7–137.5 tok/s`** | **`1.4–3.1×` / `1.5–1.8×`** | Local M4 Pro (bit-exact correctness hashes with M3 Ultra) |
| **iPhone 15 Pro Max** (`h16p`, A17 Pro, 8 GB) | `4K` prefill (`kv8`, `1920 MiB` SLRU, cooler) | `106.29 tok/s` (`0.1.6`) | **`224.56 tok/s`** (`18.11 s`, `thermal=nominal`) | **`+111.3%`** (`2.11×`) | Physical iPhone 15 Pro Max (`a8925ae` pure defaults, `PASSKEY PASS`, bit-exact `b8b6b8be`, `Q4H_A18_AMX` alone `+50%`) |
| **iPhone 15 Pro Max** (`h16p`, A17 Pro, 8 GB) | `c11` cold / warm (`kv8`, `1920 MiB` SLRU) | `8.90 / 6.25 tok/s` (`0.1.6`) | **`11.95` / `14.12 tok/s`** (`HeadWall 4.6 ms`) | **`+34.3% / +125.9%`** (`2.26×` warm) | Physical iPhone 15 Pro Max (`a8925ae` pure defaults, `max_cyc=363.6 ms`, `CPU -52%`, bit-exact `70074d7a`; `tetris` `13.29 tok/s`) |
| **iPhone 17 Pro** (`h18p`, A19 Pro, 12 GB) | `4K` / `16K` prefill (`4416 MiB` SLRU, 0L ANE GDN) | `449.6 / 395.3 tok/s` (`a8925ae`) | **`544.8–550.4`** / **`517.7 tok/s`** | **`+21.2–22.4%` / `+31.0%`** (`-9.1 s`!) | Physical iPhone 17 Pro (`NAX_GDN=2 + QSA_SPARSE + I8=7 + M6_LAYOUT`, `comp=0–25 MB`, `PASSKEY PASS`, `c11` `18.62` GPU / `21.75` ANE ShExp) |
| **iPhone Duo** (`h19p`, A20 Pro, 12 GB) | `c11` cold / `4K` prefill (`4416 MiB` SLRU) | `25.36 tok/s` (`med=103.6 ms`) | **`29.43 tok/s`** (`med=95.6 ms`) / **`745.83 tok/s`** (`nominal`) | **`+16.0%`** cold (`-22%` CPU) | Physical iPhone Duo (`a8925ae` pure defaults, bit-exact `bea860c0`, warm `med=85.5 ms`, `PASSKEY PASS`) |

*Note on M3 Ultra (`h15d`, 60c Apple9, 96 GB) & M3 Base/Pro/Max:* M3 Ultra `Q4H_GPU_CHAIN=1` vs `0` measured **`+2.0% to +3.4%`** decode (`-12–18%` decode CPU, `~45–54%` fewer wakeups, bit-exact, `0ae7150`) — see Table 2 below. Its later `425a74e` `--release` + `correctness` check (`16/16` `rc=0`, `8/8` + `4/4 PASSKEY PASS`, bit-identical hashes to M4 Pro) ran in `lowpowermode 1` (`~1,000 tok/s` flat `4K → 64K`), so those LPM speed numbers are intentionally excluded from Table 1. **M3 Base / M3 Pro / M3 Max** newly receive the same Apple9 `m3u_opt` + sparse QSA + `< 36 GB` residency guard path as M4 Pro (`2.3–3.0×` 18K prefill / up to `5.6×` post-18K decode on M4 Pro; direct M3 Base/Pro/Max `--release` cards welcome).

### 2. Isolated Per-Switch A/Bs Inside `v0.2.5` (Alternating Uninstrumented Trials)

Each row toggles **one** environment switch on the exact same `v0.2.5` binary and host (`0` disturbed launches):

| Switch | M5 Ultra (80c, `#24`) | M5 Max (40c, HP) | Base M5 (10c) | M6 (12c, Mode-2) | M3 Ultra (60c, `0ae7150`) | M1 Max (32c, `0ae7150`) | Hash Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`Q4H_MTP_EARLY=1` vs `0`** *(with `chain=0`; new on Ultra in `0.2.5`)* | **`+12.04%`** `c11` / **`+14.09%`** `prose` | **`+6.94%`** `c11` / **`+7.87%`** `prose` | — | — | — | — *(tuned `1.2/2.8` margins in `e121203`)* | Bit-exact |
| **`Q4H_RESIDENT_CONC=1` vs `0`** *(concurrent verify from `0.2.4`)* | **`+9.06%`** `c11` / **`+9.34%`** `prose` (`-0.75..1.05 ms` at `T=2..8`) | **`+5.68%`** `c11` (`255.0→269.5`) / **`+5.79%`** `prose` (`229.2→242.5`) | **`+6.20%`** `c11` (`88.4→93.9`) / **`+9.33%`** `prose` (`83.9→91.7`) | **`+2.34%`** `c11` (`122.6→125.5`) / **`+2.22%`** `prose` (`113.5→116.0`) | — | — | Bit-exact across all 4 chips |
| **`Q4H_GDN_CONV_FUSE=1` vs `0`** *(new Batch 2A)* | **`+1.09%`** `c11` / **`+1.13%`** `prose` | **`+0.46%`** `c11` / **`+0.43%`** `prose` | — | — | — | — | Bit-exact |
| **`Q4H_GPU_CHAIN=1` vs `0`** *(new GPU chain)* | **`+1.68%`** `tetris` (`491.2 tok/s`); `c11` deterministic hash diff | **`+2.12%`** `c11` (`263.4→269.0`) / **`+1.75%`** `tetris` (`394.7→401.6`) | **`+5.74%`** `c11` (`93.8→99.2`) / **`+9.07%`** `tetris` (`132.8→144.9`) | **`+0.8–1.0%`** (`9fa9ee4`, `-21%` CPU) | **`+2.0% to +3.4%`** (`-12–18%` CPU, `-45–54%` wakeups) | **`+0.6% to +1.7%`** (`-12–18%` CPU, `-45–54%` wakeups) | Bit-exact on M1/M3/M5/M5M/M6 & M5U `tetris` |

---

## What Changed in `v0.2.5`

### 1. GPU-Chained Speculative Decode (`Q4H_GPU_CHAIN=1`)
- Chains **verify → accept/reject → rollback ‖ KV catch-up → MTP draft step 0** directly on GPU (`q4_verify_accept_chain_kernel` + `q4_mtp_catchup_eh_kernel`), eliminating the CPU–GPU synchronization bubble between verification and post-verify work (`9fa9ee4`, `db1a4c7`, `0ae7150`, `58288a5`, `58f93e5`).
- Active automatically below `6,144` tokens and falls back seamlessly to unchained sparse draft attention at `>= 6,144`, preserving full sparse `draft_index` continuity across the boundary (`idx.pooled_blocks` + `idx.scratch_row`).
- Enabled by default on tested resident Mac families (**M1, M3, M4, M5, M6**); untested **M2** Macs stay off by default until validated (opt-in via `Q4H_GPU_CHAIN=1`).

### 2. Batch 2A Fused GDN Decode (`Q4H_GDN_CONV_FUSE=1`)
- Adds `gdn_conv_recur_fused_kernel` (computing the 4-tap causal `conv1d + SiLU` in registers directly from `qkvz_in` with read-only `conv_state`) paired with `gdn_conv_update_bak_kernel` overlapped concurrently with `gdn_norm_gate_inplace_kernel` (`8e9f0a2`).
- Removes **30 full-GPU `MTLBarrierScopeBuffers` barriers** and 30 `buf_conv_out` memory round-trips per verify cycle (`+1.09–1.13%` isolated on M5 Ultra, `+0.43–0.46%` on M5 Max, bit-exact).

### 3. Apple M3/M4 & A17 Pro Sparse QSA + `m3u_opt` Prefill, `< 36 GB` Residency Guard & iOS `v0.2.5` Decode Kernels
- Extended `s->is_m3_ultra` to cover **all Apple M3 (`M3 / M3 Pro / M3 Max / M3 Ultra`), Apple M4 (`!has_nax`), and Apple A17 Pro (`iPhone 15 Pro / 15 Pro Max`)** alongside `M1 / M2 / A18`, activating top-512 block-4 sparse QSA (`Q4H_M3U_QSA_SPARSE`), pipelined-12 GDN recurrence, fused split MoE prefill (`m3u_banked_f16` on SLRU devices), and (on macOS) dequant-once MPS FP16 dense prefill; also promoted resident `32+ GB` M3 Max and M4 Macs to `defaultMtp = 7`.
- Gated the `13.3 GiB` persistent `MTLResidencySet` (`Q4H_M3U_RESIDENCY`) default to **`physicalMemory >= 36 GiB`**. On `24 GB` M4 Pro, wiring `13.3 GiB` hit the GPU wired-memory ceiling and thrashed post-18K decode to `20 tok/s`; gating it to `>= 36 GB` restored `106–138 tok/s` while keeping full `2.3–3.0×` 18K prefill acceleration (`550–751 tok/s`).
- Enabled **`Q4H_A18_AMX=1`** CPU AMX prefill offload, **`Q4_MMA_HALF_B=1`**, and small-Apple9 dense geometry on **Apple A17 Pro** (`prefill4k` **`106.29 → 224.56 tok/s`, `2.11×` / `+111.3%`** at `thermal=nominal`, bit-exact `PASSKEY PASS`).
- Enabled **M5/M6 NAX prefill & verify layout kernels on Apple A19 Pro (`iPhone 17 Pro / 17 Pro Max`, `h18p`, 12 GB, `0L ANE GDN`)** (`Q4H_NAX_GDN=2`, `Q4H_NAX_QSA_SPARSE=1`, `Q4H_I8_PREFILL=7` @ `T >= 512` with `prefill_end()` scratch release, and `Q4H_M6_LAYOUT=1`), boosting `prefill4k` **`449.6 → 544.8 tok/s` (`+21.2%`; `550.4 tok/s` `I8=15`, bit-exact `PASSKEY PASS`, `comp=19–25 MB`)**, `prefill16k` **`395.3 → 517.7 tok/s` (`+31.0%`, `-9.1 s`, `comp=0 MB`, `PASSKEY PASS`)**, and `c11` median cycle `-11.4%` (`163.7 → 145.0 ms`; `21.75 tok/s` with `40L ANE ShExp`).
- Enabled the zero-extra-RAM `v0.2.5` decode kernels (`Q4H_GDN_CONV_FUSE`, `Q4H_VROW`, `Q4H_HC_VROW`, `Q4H_MTP_GATE/EARLY`, `Q4H_QSA_SORTED`) + compensated `Q4H_HEAD1B` across **iOS A17/A18 (`8 GB`, `1920 MiB` SLRU / `2.75 GB` GUI / `.kv8` default)** and **12 GB+ iOS NAX (`A19 Pro / A20 Pro`, `4416 MiB` SLRU)**, boosting iPhone 15 Pro Max warm `c11` **`+125.9%` (`2.26×`, `6.25 → 14.12 tok/s`, `HeadWall 30.2 → 4.6 ms`, `CPU -52%`, `max_cyc=363.6 ms`, `tetris` `13.29 tok/s`)** and iPhone Duo cold `c11` **`+16.0%`** (`25.36 → 29.43 tok/s`, `med_cyc 103.6 → 95.6 ms`, `CPU -22%`, warm `med_cyc=85.5 ms`, `745.83 tok/s` `prefill4k`, bit-exact).

### 4. Profile-Driven Wide-GPU, M5 Max & M1 Max Tuning
- **NAX Ultra (`M5 Ultra`) defaults (`25f273d`, `34fc84d`, `a6d3979`):** Enabled `Q4H_MTP_EARLY=1` + wide-GPU MTP gate (`+12.0–14.1%`), `Q4H_RESIDENT_PF_CAP=8192` via `physicalMemory >= 64 GiB` (halving 64K chunks `16 → 8`, `+4.2–6.7%` on M5 Ultra while keeping `4224` on 40-core M5 Max where SLC fit wins `+2.6–4.7%`), `Q4H_DENSE_NSG=8`, and `1.4 / 2.8` Ultra stop margins (`+0.6–1.9%` across 5/5 prompts).
- **Wide-NAX `HC_VROW` cap (`a6d3979`):** Capped `Q4H_HC_VROW` at `T <= 2` on wide NAX GPUs (M5 Max / M5 Ultra), eliminating `+0.42–0.62 ms` scalar regressions against MMA at `T=3..4`.
- **M5 Max per-format dense layout & Swift fast-path (`037c0a9`):** Enabled `Q4H_M6_LAYOUT=1` on M5 Max (`-0.15..-0.25 ms/cyc`), added a pure-GPU decode Swift fast-path (`-52 µs`), and tuned resident M1 Max MTP stop margins to `1.2 / 2.8` (`e121203`).
- **App Nap suppression in CLI runs (`0ae7150`):** Calls `PlatformApp.setIdleTimerDisabled(true)` in macOS CLI `-hybrid_full -autoexit` startup and passes `-NSAppSleepDisabled YES` in `profile_mac_gpu.sh`, fixing long 64K CLI throttling reported in `#23`.

### 5. Correctness, Determinism & Lifecycle Hardening
- **Unconditional NAX sparse `draft_index` barriers (`6172d34`):** Removed `s->m3u_opt` gating on all five `m4_conc_barrier(enc)` calls in `m4_append_draft_index` / `m4_draft_attention`, eliminating a concurrent verify race past `6,144` tokens.
- **Multi-turn & end-of-reply state safety (`f8fe9e2`, `6172d34`):** Tracked both overlapping async decode command buffers (`unwaited_rb_cb` and `unwaited_cu_cb`) and drained them across all 10 CPU-access / lifecycle sites; added dedicated `32 KB` `buf_chain_pend_h` so `eng->pending_h` stays exact across cutoffs and immediate Turn-2 follow-ups (`8/8` bit-identical FP16 & KV8 controls on M6).
- **Safe post-verify fallback (`db1a4c7`):** Never double-verifies on advanced state if a chained gate error occurs; drains cleanly on CPU, disables `s_chain_ok`, and continues bit-identically.
- **Profiler accounting fixes (`34fc84d`, `5508f96`):** Fixed 64K `Q4H_PROFILE_SITES` `gpu_busy` accumulation across all resident prefill chunks, auto-detected sandboxed weights directories, warned on headless SSH, and capped `SUMMARY.md` under GitHub's 65 KB limit.

### 6. Cache-Safe CLI Benchmarking (`-no_cache_mutations`), `--release` Speed Card & 16 GB Tiering
- **Fail-closed `-no_cache_mutations` guard (`bdbf70e`):** Blocks app-level CoreAI/ANE/Vision cache audits, purges, and compiles, `purgeMetalShaderCaches`, and ledger/debug-log/prefix-cache/weights-dir/saved-folder-preference writes. Verified `10/10` negative CLI checks (`rc=2`) and zero `Application Support` diffs across M6, M5, M4 Pro, and M3 Ultra. *(Note: opening the built app normally without `-no_cache_mutations` keeps standard app behavior and shares the real bundle ID; OS framework-managed writes remain outside app control.)*
- **Consolidated Diagnostic Session ([`bench_m5u_session.sh`](../research/qwen4/bench_m5u_session.sh)):** Alternating uninstrumented A/B runs for overlap, fusion, early-stop, and chaining plus standalone 32K, 18K two-turn (`-n_gen 128` on Turn-2 follow-up), and crossing-`6,144` verification with strict `PASS` / `REVIEW REQUIRED` (`rc=3`) / `FAIL` (`rc=1`) gating.
- **Standardized `--release` Speed Card & Tiered RAM Defaults ([`profile_mac_gpu.sh`](../research/qwen4/profile_mac_gpu.sh), `970276e`, `425a74e`):**
  - `--release` runs clean uninstrumented decode (`c11`, `tetris`, `prose`, `math`) + `4K` / `16K` / `32K` (`-max_ctx 40960`) / `64K` (`-max_ctx 65536`) prefill in FP16 & KV8, emits `RELEASE_CARD.md`, and skips Phase 3 kernel profiling.
  - Automatic RAM tiering: `>= 48 GB` (`24000 MiB` / MTP7 / 64K), `24–32 GB` (`16000 MiB` / MTP7 / 32K), **`16 GB`** (`6144 MiB` / KV8 / MTP5 / 16K, addressing `#38`), **`8 GB`** (`1792 MiB` / KV8 / MTP5 / 4K), plus `--moe-cache <MiB>`.

---

## Known Caveats & `v0.2.6` Focus

- **Deterministic `chain=1` vs `chain=0` Near-Tie Divergence (`REVIEW REQUIRED`):** Crossing-`6,144` matched bit-for-bit (`5/5` or `3/3`) on **M5 Ultra** (FP16 & KV8), **Base M5** (FP16 & KV8), **M6** (FP16 & KV8), and **M4 Pro / M3 Ultra** (KV8). On **M5 Max** (FP16 & KV8) and **M4 Pro / M3 Ultra** (FP16 only), `chain=1` repeats are 100% deterministic with each other but diverge from `chain=0` on a single near-tie logit. `@Li-Lee` observed identical text on M5 Ultra with a 1-draft batch-`T` shift (`173` vs `172` cycles), pointing to `vrow`/MMA FP rounding on a near-tie boundary — targeted for investigation in `v0.2.6` (`Q4H_VROW=0 Q4H_HC_VROW=0`).
- **M5 Ultra Clock Proof & Next Bottleneck:** `--powermetrics` on `#24` confirmed M5 Ultra stays pinned at peak **`1,620 MHz`** (`55.5 W`) during decode, proving decode is **not** clock-throttled — remaining latency is per-layer dispatch/barrier overhead and serial `T=1` drafter steps, which is the primary `v0.2.6` focus.
- **Hardware Coverage Notes:**
  - **Apple M2 (`h14*`):** `Q4H_GPU_CHAIN` remains opt-in until tested on M2 hardware.
  - **MacBook Neo (`A18 Pro`, 8 GB):** Verified stock `v0.2.5` (`PASSKEY PASS`, `166.3 tok/s` 4K prefill); resident-decode optimizations stay intentionally disabled (`resident_decode_opt=false`) after 8 GB testing confirmed `Combo B` regressed throughput and memory headroom.
  - **iPhone 15 Pro Max (`A17 Pro h16p`, 8 GB, Mode-1), iPhone 17 Pro (`A19 Pro h18p`, 12 GB, Mode-1) & iPhone Duo / 18 Pro Max (`A20 Pro h19p`, 12 GB, Mode-2):** All verified on physical hardware (`thermal=nominal`, `PASSKEY PASS`, bit-exact): iPhone 15 Pro Max jumped **`106.29 → 224.56 tok/s`** (`2.11×`) `prefill4k` and **`6.25 → 14.12 tok/s`** (`2.26×`) warm `c11` (`HeadWall 4.6 ms`, `max_cyc=363.6 ms`, `1920 MiB` SLRU); iPhone 17 Pro jumped **`449.6 → 544.8–550.4 tok/s`** (`+21–22%`) `prefill4k`, **`395.3 → 517.7 tok/s`** (`+31.0%`, `comp=0 MB`) `prefill16k`, and `18.62` GPU / **`21.75 tok/s`** ANE ShExp `c11`; iPhone Duo & iPhone 18 Pro Max hit **`745.8–754.4 tok/s`** `prefill4k`, **`703.4 tok/s`** `prefill16k`, and cold `c11` **`25.36 → 29.43–30.64 tok/s`** (`+16.0%`, `CPU -22%`, warm `med_cyc=85.5 ms`).

---

## How to Run the Standardized `v0.2.5` Benchmark

```bash
git clone -b qwen4-35B --single-branch https://github.com/Anemll/anemll-forge.git anemll-forge-qwen4-35B
cd anemll-forge-qwen4-35B

# Standardized Release Speed Card (emits RELEASE_CARD.md + profile_results.json, cache-safe):
./research/qwen4/profile_mac_gpu.sh --build --release

# Full kernel-profiling suite (adds isolated Phase 3 GPU stage & by_T breakdowns):
./research/qwen4/profile_mac_gpu.sh --build --qsa-rep
```

See [`research/qwen4/GPU_PROFILING.md`](../research/qwen4/GPU_PROFILING.md) for thermal/power guidelines, `--moe-cache` overrides, and submission instructions.

---

## Community Contributors (`v0.2.5`)

Every major `v0.2.5` improvement came directly from community GPU profiles, hardware traces, and bug reports:

| Contributor | Issue(s) | Hardware | Key Contributions |
| --- | --- | --- | --- |
| **`@Li-Lee`** | [`#24`](https://github.com/Anemll/anemll-forge/issues/24) | M5 Ultra 80c (256 GB) | `pf_active` profiler fix, `8K` chunk-cap & `HC_VROW T=4` diagnosis, `NSG=8` / margin sweeps, `>10K` 32K prefill, `1,620 MHz` clock proof, full overlap/fusion/early/chain A/Bs |
| **`@charlesbine`** | [`#25`](https://github.com/Anemll/anemll-forge/issues/25) | M5 Ultra 80c (512 GB) | 64K chunk-cap `+5.92%` verification, KV8 output-hash audit & `993ab68` profiling |
| **`@hetdev`** | [`#31`](https://github.com/Anemll/anemll-forge/issues/31) | M5 Ultra 80c (256 GB) | Independent `+19.9%` `c11` confirmation (`268.3 → 321.8 tok/s`) & `SPLIT_COMMIT` interval traces |
| **`@beamivalice`** & **`@try-works`** | [`#29`](https://github.com/Anemll/anemll-forge/issues/29), [`#30`](https://github.com/Anemll/anemll-forge/issues/30) | M5 Ultra 64c (256 GB) | 64-core NAX Ultra baseline profiles |
| **`@ajodorowski`** | [`#28`](https://github.com/Anemll/anemll-forge/issues/28) | M3 Ultra 80c (512 GB) | Wide Apple9 Ultra reference profile |
| **`@gboyraz`** | [`#23`](https://github.com/Anemll/anemll-forge/issues/23) | M2 Ultra (192 GB) | Exposed macOS App Nap throttling during long 64K CLI runs & M2 Ultra baseline |
| **`@joshuaswarren`** | [`#26`](https://github.com/Anemll/anemll-forge/issues/26), [`#27`](https://github.com/Anemll/anemll-forge/issues/27) | M2 Max (96 GB), M5 Max (128 GB) | Cross-generation Max comparison profiles |
| **`@sthornington`**, **`@joseruimemory`**, **`@r1tz`**, **`@robbiemu`** | [`#32`](https://github.com/Anemll/anemll-forge/issues/32), [`#34`](https://github.com/Anemll/anemll-forge/issues/34), [`#36`](https://github.com/Anemll/anemll-forge/issues/36), [`#38`](https://github.com/Anemll/anemll-forge/issues/38) | M4 Max 40c (128 GB), M4 Pro 20c (64 GB), M4 Pro (24 GB), M4 10c (16 GB) | Directly drove M4 `m3u_opt` + sparse QSA (`2.3–5.6×`), `< 36 GB` residency guard, and `16 GB` profiler tiering |
| **`@manulaggarwal`** & **`@alfranli123`** | [`#35`](https://github.com/Anemll/anemll-forge/issues/35), [`#37`](https://github.com/Anemll/anemll-forge/issues/37) | M5 Pro (64 GB), M5 Max 40c (128 GB) | Additional M5-family resident GPU profiles |
