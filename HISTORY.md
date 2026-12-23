# Anemll Forge (`qwen4-35B`) — Release History

Release history for the **Qwen4-35B-A3B (56.4B total params w/ Engram)** iOS research preview on Apple A20 Pro (`h19p`, iOS 27+).

- **Branch:** `qwen4-35B` ([github.com/Anemll/anemll-forge/tree/qwen4-35B](https://github.com/Anemll/anemll-forge/tree/qwen4-35B))
- **Weights:** [huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE](https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE)
- **Public TestFlight Beta:** [testflight.apple.com/join/ThyEupev](https://testflight.apple.com/join/ThyEupev)

---

## v0.2.5 (Build 1) — 2026-12-23

December 23, 2026 · [Release Notes (`RELEASE_NOTES_v0.2.5.md`)](docs/RELEASE_NOTES_v0.2.5.md) · [v0.2.5 Optimizations (`V025_OPTIMIZATIONS.md`)](research/qwen4/V025_OPTIMIZATIONS.md) · [Techniques (`TECHNIQUES.md`)](docs/TECHNIQUES.md) · [GPU Profiling Guide (`GPU_PROFILING.md`)](research/qwen4/GPU_PROFILING.md) · [Consolidated Session Harness (`bench_m5u_session.sh`)](research/qwen4/bench_m5u_session.sh)

- **GPU-Chained Speculative Decode (`Q4H_GPU_CHAIN=1`) & Batch 2A Fused GDN Decode (`Q4H_GDN_CONV_FUSE=1`):** Chains verify → accept → rollback/catch-up → MTP draft on GPU below `6,144` tokens (automatic fallback at `>= 6,144`) on tested resident Macs (`M1/M3/M4/M5/M6`, `M2` opt-in via `Q4H_GPU_CHAIN=1`), and fuses GDN `conv1d+SiLU+recur` to eliminate 30 GPU barriers/cycle.
- **Apple M4 Sparse QSA + `m3u_opt` Prefill & `< 36 GB` Residency Guard (`3×–5.6×` Long-Context Speedup on M4 Pro):** Enabled `is_m3_ultra` (`m3u_opt` + `Q4H_M3U_QSA_SPARSE` top-512 block-4 sparse attention + MPS dense prefill + fused split MoE) on Apple M4 (`!has_nax`) and gated the `13.3 GiB` persistent `MTLResidencySet` (`Q4H_M3U_RESIDENCY`) to `>= 36 GB` Macs. On `24 GB` M4 Pro (`h16s`), `18K` prefill jumped **`241.7 → 727.0 tok/s` (`3.01×` FP16) / `305.1 → 733.7 tok/s` (`2.40×` KV8)** and post-18K decode jumped **`23.3 → 89.1 tok/s` (Turn-1 FP16) / `42.6 → 130.8 tok/s` (Turn-2 FP16) / `21.4 → 119.9` & `76.1 → 137.5 tok/s` (KV8)** with `4/4 PASSKEY PASS`.
- **Ultra/Max/M1 Profile-Driven Tuning & Correctness Fixes:** Added `8K` resident prefill chunks, `512`-TG pipe12 GDN, `256`-TG decode GDN, wide-GPU MTP gate, M6 per-format dense layout on M5 Max, `HC_VROW T<=2` on wide NAX, `NSG=8` & tuned resident stop margins, disabled App Nap in CLI runs, and fixed NAX sparse `draft_index` barrier race, async decode CB drain before CPU reads, and chained `pending_h` / `draft_index` continuity (`6172d34`, `f8fe9e2`, `db1a4c7`).
- **Cache-Safe CLI Benchmarking, Standardized `--release` Speed Card & 16 GB Tiering (`-no_cache_mutations`):** Added fail-closed `-no_cache_mutations` CLI guard across Swift & ObjC++ paths (verified `10/10` negative `rc=2` checks and zero `Application Support` diffs across M6, M5, M4 Pro, and M3 Ultra), plus `bench_m5u_session.sh`, standardized `profile_mac_gpu.sh --release` (`c11`/`tetris`/`prose`/`math` + `4K`/`16K`/`32K`/`64K` `-max_ctx 65536` + `RELEASE_CARD.md`), and tiered `16 GB`/`8 GB` RAM defaults (`--moe-cache`).
- **Multi-Mac Verification Summary (`v0.2.4 → v0.2.5` & Isolated Switches):**
  - **M5 Ultra (80c, 256 GB, `#24` `@Li-Lee` & `#31` `@hetdev`):** End-to-end `v0.2.4` (`2c26b0b`) → `v0.2.5` (`491b49c`/`13ecf62`): `c11` **`278.0 → 320.6 tok/s` (`+15.3%`, `-21.5%` cyc)**, `prose` **`237.4 → 280.1 tok/s` (`+18.0%`, `-21.9%` cyc)**, `tetris` **`479.4 → 491.2 tok/s` (`+2.5%`, `-11.9%` cyc)**, `64K` prefill **`+11.7–14.8%`** (`9,883–10,364 tok/s`), standalone `32K` **`10,081–10,594 tok/s`** (`4/4 PASSKEY PASS`, post-32K decode up to `394.1 tok/s`), cross-`6,144` **5/5 bit-exact PASS**, peak **`1,620 MHz`** GPU clock verified (`#31` `c11` `+19.9%` `268.3 → 321.8 tok/s`). Isolated inside `0.2.5`: `EARLY +12.0–14.1%`, `CONC +9.1–9.3%`, `FUSE +1.1%`, `CHAIN tetris +1.7%`.
  - **M4 Pro (16c, 24 GB) & M3 Ultra (60c, 96 GB):** M4 Pro `2.3–3.0×` 18K prefill (`550–751 tok/s`) & `1.8–5.6×` post-18K decode (`61–138 tok/s`), `4/4 PASSKEY PASS`, cross-`6,144` KV8 PASS, bit-for-bit identical correctness hashes to M3 Ultra (`~1,000 tok/s` flat `4K → 64K` even in LPM, `8/8` + `4/4 PASSKEY PASS`).
  - **iPhone 15 Pro Max (A17 Pro, 8 GB, Mode-1), iPhone 17 Pro (A19 Pro, 12 GB, Mode-1) & iPhone Duo / 18 Pro Max (A20 Pro, 12 GB, Mode-2):** Extended Apple9 `m3u_opt`, `Q4H_A18_AMX`, `Q4_MMA_HALF_B` to **A17 Pro** (plus all **M3 Base/Pro/Max** Macs & resident M3 Max/M4 `defaultMtp=7`), enabled M5/M6 NAX prefill + layout defaults (`NAX_GDN=2`, `NAX_QSA_SPARSE=1`, `I8_PREFILL=7` @ `T>=512`, `M6_LAYOUT=1`) on **A19 Pro**, and enabled zero-RAM `v0.2.5` decode kernels + `-128 MiB` compensated `HEAD1B` across iOS (`1920 MiB`/`.kv8` on 8 GB; `4416 MiB` on 12 GB). Verified (`thermal=nominal`, `PASSKEY PASS`): iPhone 15 Pro Max `prefill4k` **`106.3 → 224.6 tok/s` (`2.11×`)**, warm `c11` **`6.25 → 14.12 tok/s` (`2.26×`, `HeadWall 4.6 ms`)**, `tetris` **`13.29 tok/s`**; iPhone 17 Pro `prefill4k` **`449.6 → 544.8–550.4 tok/s` (`+21–22%`, bit-exact)**, `prefill16k` **`395.3 → 517.7 tok/s` (`+31.0%`, `comp=0 MB`)**, `c11` **`18.62` GPU / `21.75 tok/s` ANE ShExp**; iPhone Duo & 18 Pro Max cold `c11` **`25.4 → 29.4–30.6 tok/s` (`+16.0%`, `CPU -22%`, bit-exact)**, `prefill4k` **`745.8–754.4 tok/s`**, `prefill16k` **`703.4 tok/s`**.
  - **M5 (10c, 32 GB), M5 Max (40c, 128 GB), M6 (12c, 32 GB) & MacBook Neo (`A18 Pro` 8 GB):** M5 (`CONC +6.2–9.3%`, `CHAIN +5.7–9.1%`, cross-`6,144` 3/3 bit-exact), M5 Max (`CONC +5.7–5.8%`, `FUSE +0.4%`, `EARLY +6.9–7.9%`, `CHAIN +1.8–2.1%`, `32K` `5,264–5,502 tok/s`, `18K` `4/4 PASSKEY PASS`), M6 (`CONC +2.2–2.3%`, cross-`6,144` 3/3 bit-exact, `18K` `4/4 PASSKEY PASS`), Neo (`PASSKEY PASS`, kept `resident_decode_opt=false`).
- **Community Contributors (`v0.2.5`):** Special thanks to `@Li-Lee` (`#24`), `@charlesbine` (`#25`), `@hetdev` (`#31`), `@beamivalice` (`#29`), `@try-works` (`#30`), `@ajodorowski` (`#28`), `@gboyraz` (`#23`), `@joshuaswarren` (`#26`, `#27`), `@sthornington` (`#32`), `@joseruimemory` (`#34`), `@manulaggarwal` (`#35`), `@r1tz` (`#36`), `@alfranli123` (`#37`), and `@robbiemu` (`#38`) for the hardware profiles, bug catches, and benchmarks that directly drove these `v0.2.5` improvements.

## v0.2.4 (Build 1) — 2026-12-21

December 21, 2026 · [Resident NAX optimization study (`M6_C_OPTIMIZE.md`)](research/qwen4/M6_C_OPTIMIZE.md) · [M5 Max vs Splash (`M5MAX_VS_SPLASH.md`)](research/qwen4/M5MAX_VS_SPLASH.md)

- **Metal 4 NAX INT8 Matrix-Unit Prefill (`Q4H_I8_PREFILL=15`, `q4_i8_prefill.metal`):** Quantizes prefill activations & weights per row and 128-input group to INT8 on NAX `matmul2d` (routed MoE experts, dense projections, hyper-connection mix) plus FP32×FP16 NAX router (`router_pf_nax`), with pre-checked OOM fallback to FP16 packed MoE (`loss 0.9240 → 0.9131`, median `KL 0.0009`, `96.2–96.9%` top-1 match).
- **Two-Stage 1-Bit Hadamard Output Head (`Q4H_HEAD1B=1`):** Builds a `65.6 MB` 1-bit FWHT shortlist at load (`~244 ms`) and rescores top-1,024 candidates against exact `Q5_K` weights (`lm_head` `2.68 → 0.65 ms` verify / `0.62 → 0.16 ms` draft on M6; `2,048/2,048` verify & `1,639/1,640` draft exact match; full logits rebuilt lazily on demand).
- **GPU-Gated Early-Exit MTP, Split Verify Commit & Exact-Row Kernels (`Q4H_MTP_GATE`, `Q4H_EH_Q8`, `Q4H_SPLIT_COMMIT`, `Q4H_VROW`, `Q4H_HC_VROW`, `Q4H_M6_LAYOUT`, `Q4H_MOE_GU_F16`):** Stops low-margin draft steps directly on GPU inside one command buffer, overlaps layer 0 verify with async PLE n-gram gather, replaces 8-row verify/HC-down tiles with exact 2–4 row dot products, and caches `isResidentM6` in `HybridEngine.swift`.
- **Verified Cross-Device Gains:**
  - **Apple M5 Max (40-core NAX, 128 GB, Mode 1):** `4K` prefill **`5,044 → 5,798.5 tok/s` (`+15.0%`)**, `16K` prefill **`4,646 → 5,613.5 tok/s` (`+20.8%`)**, `tetris` **`346.9 → 397.5 tok/s` (`+14.6%`)**, `c11` **`209.4 → 235.3 tok/s` (`+12.3%`)**, post-4K decode **`309.9 → 363.1 tok/s` (`+17.2%`)**.
  - **Apple M6 (12-core NAX, 32 GB Resident, Mode 2, internal NVMe PLE):** `4K` prefill **`1,198–1,231 → 1,782–1,848 tok/s` (`+50%`)**, `16K` prefill **`1,093–1,098 → 1,712–1,729 tok/s` (`+57%`)**, prose **`55.5 → 79.8 tok/s` (`+44%`)**, `c11` **`97.2 → 129–142.6 tok/s` (`+33–47%`)**, `math` **`119.6 → 156.6 tok/s` (`+31%`)**, `tetris` **`195.9 tok/s`**.
  - **iPhone Duo (`A20 Pro h19p`, 12 GB, Mode 2):** Verified zero regressions (`722.8 tok/s` 4K prefill, `33.0 tok/s` warm `c11`, `PASSKEY 2/2 PASS`); Resident-only defaults preserve Duo's dual-ANE schedule and 12 GB SLRU budget while keeping opt-in env-var toggles for iOS NAX testing.
- **Sparse QSA Correctness & Determinism Fixes:** Fixed missing `m4_conc_barrier(enc)` after `idx.q_proj` in `m4_attend_qsa_cb` and added deterministic sorted top-512 block selection (`Q4H_QSA_SORTED`, eliminating run-to-run KL drift `0.001–0.006` past 2K).

## v0.2.3 (Build 1) — 2026-12-20

December 20, 2026 · [M1 Max vs Splash (`M1MAX_VS_SPLASH.md`)](research/qwen4/M1MAX_VS_SPLASH.md) · [M5 Max vs Splash (`M5MAX_VS_SPLASH.md`)](research/qwen4/M5MAX_VS_SPLASH.md)

- **Apple M1 & M2 Family (`h13*` / `h14*`) + Apple Vision Pro (`RealityDevice14,1`) Support:** Added full M1/M1 Pro/M1 Max/M1 Ultra and M2/M2 Pro/M2 Max/M2 Ultra hardware profiles, Apple7/Apple8 decode/prefill/KV8 kernels, native Mode-0 H13 CoreAI ANE Vision on M1, and tuned Vision Pro M2 (`6.44 GB` app ceiling) RAM budgets (`recGB = 5.00 GB`, `maxGB = 5.25 GB`, `defaultPrefetch = 2`) jumping warm Vision Pro decode **`+48%` (`12.43 → 18.39 tok/s`, `114 tok/s` long prefill, `0.32 s` boot)**.
- **M5 Max Resident NAX & KV8 Optimizations:** Added top-512 sparse QSA tensor prefill (`qsa_attend_sparse_prefill_nax`), pipelined-12 GDN recurrence, packed 64-route MoE, MPS FP16 dense/HC GEMM, indexed drafter attention (`Q4H_MTP_SPARSE`), and K8/KV8 sparse attention (`5,032–5,151 tok/s` 4K prefill, `4,221–4,566 tok/s` 64K prefill, `354 tok/s` tetris).
- **One-Time Vision Prompt & Agent Harness Hardening (`v0.2.2 (2)`):** Added one-time Vision Adapter download prompt with skip/dismiss and automatic CoreAI cache compilation on download/startup, plus self-syncing fence scanning and recoverable tool-call abort in `Qwen4AgentKernel.swift`.

## v0.2.2 (Build 1) — 2026-12-18

December 18, 2026

- **Native CoreAI ANE Vision Adapter for Qwen4-35B-A3B (`INT8`, ~450 MB Optional Download):** Exported 3 universal per-channel INT8 `.aimodel` chunks (`vis_blk_00_08`, `vis_blk_09_17`, `vis_blk_18_26_merger` + `vis_pos_embed.f16`) audited 100% `mps.fullyPlacedOnANE` / `mps.noGPUActivity` across `M6 (h18g Mode-2)`, `M4 Pro (h16s Mode-1)`, `A20 Pro (h19p Mode-2)`, and `A19 Pro (h18p Mode-1)`, with interleaved 3D MRoPE + multimodal injection in `qwen4_m6_hybrid_engine` (`mean_cos = 0.99885` vs FP32). Runs in **`14.1 / 43.6 / 111.7 ms`** on M6 (`1.85–3.84×` faster than MPS FP16), **`24.3 / 84.2 / 197.2 ms`** on M4 Pro (`1.42–3.00×` faster & `91–180×` less RAM than M4 Pro 20-core GPU), and **`205.7 ms`** (`n1024`) on iPhone Duo with `0 MB` idle RAM.
- **Vision Host & Pipeline Optimizations (`Qwen4VisionEncoder.swift`):** Added cached `InferenceFunction`s + reusable `MTLBuffer`s + single-`ComputeStream` 3-chunk chaining on macOS (`M4 Pro` `310.5 → 209.1 ms`, `M6` `162.3 → 124.5 ms`), pipelined async chunk preloading on iOS (`1.90×` faster low-RAM streaming, `cos = 1.000000`), and `6.7×` faster CPU preprocessing (`40.7 → 6.1 ms` via EXIF smart-sized decode, FP16 pixel LUT, contiguous parallel `pos_embed` + geometry cache, and parallel FP16→FP32 transpose).
- **Multimodal Paperclip UI, Camera Capture & Visual Browser (iOS + macOS):** Added paperclip image attachment menu (**Take Photo** with explicit `AVCaptureDevice` permission prompt & Settings alert, **Choose Image File...**, **Photo Library** on iOS, and **Paste Image**), optional 1-tap Vision download/removal in Weights, Agent Mode `web(mode="screenshot")` & visual `html_test` inspection loop, and 1-tap Vision snapshot button in the built-in HTML preview toolbar.
- **OpenAI Server Mode Vision & Telemetry:** Added OpenAI `image_url` base64 data URI parsing in `OpenAIServer.swift`, automatic `'input': ['text', 'image']` in Pi quick-connect snippets + `"vision": true` on `/v1/models` when Vision is installed, and wired Vision ANE calls/active ms into the UI ANE counter.
- **Read-Only Gmail OAuth Connector, Periodic Agent Scheduler & Decode Loop Guard:** Added opt-in read-only Gmail OAuth (`gmail.readonly`, Keychain-only tokens, `LocalSecrets.xcconfig` gitignored), `GmailReaderSheet` for opening specific emails, periodic `AgentTaskScheduler`, and a decode repetition loop guard.

## v0.1.5 (Build 1) — 2026-12-14

December 14, 2026 · [Preemptible chunked I/O & adaptive chat prefetch study](research/qwen4/expert_prefetch/README.md#preemptible-chunked-io-and-adaptive-chat-prefetch-v015)

- **Restored `Q4H_SPIN_US=1500` Interactive Default (`52–55 tok/s` on Duo):** Fixed the `v0.1.4` `Q4H_SPIN_US=0` regression where iOS/XNU CLPC demoted low-duty-cycle `waitUntilCompleted()` decode threads onto E-cores during sustained replies (`55.2 → 30.5 tok/s`, `ANE GDN 12.2 → 41.5 ms/c`, PLE GEMM `3×` slower).
- **GPU Shared Experts Default + Auto Chained GPU Trunks on Dual-ANE A20 Pro (`h19p`):** Thermal-controlled `nominal`/`fair`/`serious` `A/B/B/A` benchmarks confirmed GPU shared experts beat 40L ANE shared experts at every thermal state (`+3 to +9 tok/s`, `-135 MB` RAM, `-22%` CPU, `-15%` energy) and unlock `chain_gpu_trunk` across all 32 contiguous GPU transitions (`MoE(L) + Trunk(L+1)` in one CB). Single-ANE A19 Pro (`h18p`) keeps `0L GDN + 40L Mode-1 ANE ShExp` default.
- **Preemptible Chunked I/O & Adaptive Chat Prefetch (`D1 Precision` / `D2 Wide`):** Added lock-free per-plane preemption (`Q4H_NEXT_PREEMPT`, `benchmark.py --preempt`), `MTLSharedEvent` demand fencing, `has_ahead` direct-fetch fast-path, whole-plane `w=4` for `D1`, adaptive miss-rate gating (`Q4H_NEXT_ADAPTIVE`), and pre-SGEMM candidate short-circuiting in `q4_predict.h` (`plan_ms` `233 → 55 ms`). Verified `0%` slowdown on warm 94%-SLRU Tetris (`52.55 vs 51.57 tok/s`) and **`+13.0–14.2%`** normalized speedup (`-22%` SSD I/O, `94.3%` precision) under heavy SSD load (`3,072 MiB`, `85%` SLRU); `prefill18k` MTP11 reached `38.78` pooled / `44.78 tok/s` peak (`-19.4%` trunk I/O).
- **iOS Game Mode (`LSSupportsGameMode = true`) `8.00 GiB` App Memory Limit:** Unlocks `+2.00 GiB` per-process Jetsam headroom (`6.00 → 8.00 GiB`) on iOS `27.2`/`27.3` with live readout in Engine Settings while keeping 12 GB iPhones safely capped at `<= 5.75 GB` (`>= 16 GB` devices unlock up to `7.25 GB`).
- **CoreAI Cache Self-Healing & Blocking Full Rebuild:** Added targeted `deleteEntries` retry for `shexp_all40_t6.aimodel` (fixing `"ANE OFF"` on iPhone 17 Pro after app updates), serialized `StreamChunkCompileGate` + removed mid-stream `deleteAll()` (fixing `chunk 5/10` prefill stalls), and upgraded **Settings → Clear & Rebuild CoreAI ANE Cache** to precompile all installed bundles (`13/13` A20 Pro, `1/1` A19 Pro) with live progress and wait until engine reload completes.
- **SLRU Safeguard, Agent & UI Fixes:** Drained `M4NextReads` + GPU CBs inside `q4h_m4_trim_cold_slru()`, removed proactive `pLvl == 0` `sys_wired_frac` trims from `generateStream`, fixed stale AI Tech News caching (`front_page` + 24h HN + `.reloadIgnoringLocalCacheData`), hardened `extractLastHTMLBlock` against tiny comment snippets overwriting `latest.html`, and restored the simple non-agentic `"Make a game of tetris in HTML"` shortcut.

## v0.1.4 (Build 1) — 2026-12-13

December 13, 2026 · [Expert-cache pinning & zero-spin study](research/qwen4/ios_qwen4_verify/DUO_LOCK_SLAB.md)

- **Universal CoreAI `.aimodel` Bundles & iOS `27.0–27.3+` Compatibility:** Exported and published chip- & OS-independent `.aimodel` packages (`coreai-build package --min-deployment-version 27.0`) to HF `main`, lowered `IPHONEOS_DEPLOYMENT_TARGET` to `27.0`, added automatic purge of incompatible `27.2+` `.aimodelc` + CoreAI/Metal caches on iOS `27.0`/`27.1`, and added a 1-tap universal `.aimodel` upgrade card on iOS `27.2`/`27.3`. Verified **`791.14 tok/s`** 4K prefill on A20 Pro Duo (`iOS 27.3`).
- **Apple A19 Pro (`h18p`, iPhone 17 Pro / 17 Pro Max) Support & Optimal Hardware Split:** Added automatic `Mode-1` (non-bonded) ANE enforcement on `h18p`/`h17*` (`Mode-2` bonded on `h19p`/`h18g`) and profiled `0L–15L` ANE GDN, ANE vs GPU ShExp, and SME2 Accelerate on physical iPhone 17 Pro. Shipped the winning **`0L ANE GDN + 40L Mode-1 ANE ShExp ‖ 40L Metal 4 NAX`** (`Q4H_DECODE_LAYER_VIEWS=1`) default for `h18p`: **`431–456 tok/s`** 4K prefill (`2.4×` less energy), **`395.92 tok/s`** 8K prefill (`-44%` energy), **`33.0–36.7 tok/s`** warm decode (`85.9 ms/cyc`), `+1.5 GB` post-4K RAM, and only `126 MB` ANE download (`~15s` one-time compile, `0s` first-4K compile).
- **Pi-Style Local Agentic Coding & Interactive HTML5 Workflow:** Slimmed the agent system prompt to `464 tok` (General) / `717 tok` (Coding & HTML) with file-driven `AGENTS.md` / `skills/`, per-session `Documents/agent/sessions/<id>/` workspace exposed in iOS **Files** app (opt-out toggle in Settings), `ls`/`read`/`write`/multi-hunk `edit`, **1-tap full-screen local HTML5 runner (`WKWebView`)** + native Share, headless **`html_test()`** JS/layout verification, runaway tool-call circuit breaker, and updated Tetris portrait preset.
- **Auto / 16K Output Tokens & Thinking Guard:** Added `Auto` + `16K` max output token options, per-effort `<think>` char budgets (`low`/`high`/`xhigh`) that cleanly close `</think>` into the answer, mid-artifact auto-continue, and a **Continue** button when hitting token cap.
- **Silky-Smooth 60 Hz Text Streaming & Portrait iPhone UI Polish:** Replaced biased 30 Hz EMA pacer with `StreamTextPacer` (60 Hz unbiased `emaBurstChars / emaInterval` reservoir pacer, `0/431` starved frames on A19 Pro jitter) and fixed `inlineMarkdownCache` tail-line thrashing; redesigned compact portrait header (`Context · ANE · Weights · Reset` + `⚙️`), single-row scrollable telemetry strip with live `Ctx` in K, Settings toggles to hide stats/shortcuts, keyboard-aware chrome hide, and `@ScaledMetric` Dynamic Type.
- **System-Wide Wired-RAM Guard (`vm-pageshortage` Jetsam Fix on 12 GB iOS):** Added `host_statistics64` system wired-RAM monitoring in `q4_metal4_full.inc.mm`, defaulted `pinExpertCache` to `false` (`q4_pin_expert_cache_v2`) to prevent `9.5 GB / 12 GB` wired `vm-pageshortage` kills on 32K Duo sessions, capped opt-in `mlock` at `1,600 MiB` (`<= 56%` system wired), and enabled cold-SLRU trimming whenever system wired exceeds `66%`.
- **3-step targeted CoreAI ANE cache recovery & GPU site profiler:** Retries transient ANE decode-layer setup failures without purging, then recompiles only the failing decode chunk(s) before falling back to full wipe; opt-in `Q4H_PROFILE_SITES=1` reports per-stage prefill GPU busy time (`0` overhead when off).

## v0.1.3 (Build 1) — 2026-12-12

December 12, 2026 · [App settings and reproduction](research/qwen4/ios_qwen4_verify/README.md) · [All optimization studies since 0.1.2](research/qwen4/ios_qwen4_verify/OPTIMIZATIONS_SINCE_0.1.2.md)

- Balanced long prefill across larger passes, batched ANE transfers and added optional p3072 shared experts. Fused routed projections, widened NAX attention and overlapped Accelerate work with ANE and Metal.
- Reduced temporary allocations, reused prefill states for draft K/V, protected the expert cache budget and seeded likely experts for the first reply.
- Added 32K shortcuts for compact and retrieval drafts, independent GPU or ANE shared experts for decode, and lower-overhead chat streaming. Limited committed tokens to the remaining output and context budgets.
- Added a separate MTP11 benchmark, expert prediction and replay tools, memory and timing counters, native numerical tests and strict checks for ANE placement, bonded mode and output identity.
- Duo reached 723.93 prefill and 47.69 cold decode tok/s in one experimental 17,847-token launch. A separate attention experiment reached 744.44 and 38.41. Cold decode varied considerably on repeats. Battery savings and sustained 80 tok/s decode remain unverified.
- **Local Agentic Mode (opt-in `Agent` toggle):** Added a 100% on-device Qwen4-35B-A3B tool-calling kernel (`web` search/news/arXiv papers/weather/GitHub REST smart-fetch, `ios` device/Shortcuts/URLs with inline approval, local `memory`, and `notes`) with invariant `.q4state` prefix caching (`~11–15 ms` restore), fast extractive Auto-Compact at 80% context, guaranteed final synthesis pass, streaming Markdown with clickable source pills via modal `SFSafariViewController`, and persistent chat restore across app backgrounding.
- **Stability & iOS 27.2+ enforcement:** Bumped `IPHONEOS_DEPLOYMENT_TARGET` to `27.2` and added an in-app iOS `27.2+` guard (fixing TestFlight `CoreAICompiler`/`MPSGraph` crashes on iOS `27.0.1`/`27.1`), serialized `AIModel(contentsOf:)` specialization, and added zero-overhead reactive cold-SLRU trimming on iOS memory pressure / backgrounding without lowering the full `5.50 GB` RAM cap.
- **macOS M6 server:** Fixed multi-turn prefix reuse when `enable_thinking=False` and made `m6_ane/build.sh` skip the offline `metal` CLI pre-check gracefully when `MetalToolchain` is not installed.

## v0.1.2 (Build 1) — 2026-12-11

### Highlights
- **Extended Context Window up to 64K (Zero CoreAI ANE Recompile):**
  - Raised default context window from `5K` (`5,120`) to **`16K` (`16,384`)** with **0% decode/prefill speed penalty** and only `+1.6 MB` RAM on short chats thanks to lazy demand-paged `mmap` QSA KV buffers (`22 MiB / 1K` filled tokens).
  - User-selectable **`8K / 16K / 32K / 48K / 64K`** context window in **Engine Settings** (`UserDefaults: q4_ane_max_ctx`).
  - Automatic KV-aware MoE SLRU headroom reservation above `16K` so full `32K / 48K / 64K` runs stay safely below iOS jetsam limits (`1.67–2.27 GB` free headroom even after full 64K prefill + decode).
  - Because all 11 QSA attention layers run on Metal 4 NAX GPU and ANE runs only `O(1)`-state GDN + stateless Shared Experts, changing context size never requires CoreAI ANE recompilation (`0.28–1.62s` warm boot across `5K–64K`).
- **Max Output Tokens Selector:**
  - Selectable **`512 / 1K / 2K / 4K / 8K`** per-turn output cap (`default: 2048`), applying immediately without reloading the engine.
- **Native Qwen4 Thinking Level (`reasoning_effort`):**
  - Selectable **`Off / Low / High / XHigh`** (`default: Off`) matching Qwen4's native GGUF `tokenizer.chat_template` (`Reasoning effort is set to <level>.` + `<think></think>` vs `<think>`).
  - Assistant chat bubbles render `<think>...</think>` reasoning in a dedicated collapsible panel above the final answer.
- **Versioned CoreAI ANE Cache Tracking, Auto-Purge & User Alert:**
  - Added `coreai_cache_stamp.json` tracking `schemaVersion` (`qwen4-35b-ane-m2-v1`), iOS OS build string, `MPSGRAPH_ANE_BONDED_COMPILE_MODE=2`, device arch, and `.aimodelc` bundle fingerprint.
  - Proactively detects iOS updates, schema bumps, compile-mode changes, updated bundles, or legacy unversioned (`v0.1.0`) cache on boot, automatically purges stale entries (`AIModelCache.default.deleteAll()`), and displays a dismissible cyan **CoreAI ANE Cache Recompile** banner explaining why one-time recompilation is running.
  - Added **CoreAI ANE Cache** status and one-tap **Clear & Rebuild** control inside **Engine Settings**.
- **UI & Polish:**
  - Per-message telemetry `statsLine` now renders only at stop/end of turn (no longer shifting during streaming scroll) and begins with live context usage (`Ctx <used>/<limit>`), while live prefill progress displays cleanly in the fixed top HUD.
  - Fixed top-bar context/thinking pill (`16K·Off ▾`) and status line tap targets to open **Engine Settings** reliably alongside `RAM ▾`.
  - Tapping **`Anemll Forge ⓘ`** in the top header opens a new **About** sheet with live version/build, silicon/OS/cache schema info, clickable repo/HF/TestFlight links, full acknowledgments, and MIT / Apache-2.0 licenses.
- **Documentation:**
  - Corrected prefill ping-pong bank buffer accounting in `README.md` (`2 × 330 MiB = 660 MiB` total borrowed from SLRU).

### Verified Benchmarks (Apple A20 Pro `h19p`, iOS 27.3, Mode-2 INT8)
| Test | Tokens | Prefill Speed | Warm / Post-Prefill Decode | Free RAM (`avail`) | Passkey / Verification |
|---|---:|---:|---:|---:|---|
| `5K` baseline (`code`, warm SLRU) | 62 → 128 | — | `41.34 tok/s` (`SLRU 96.1%`) | `0.50 GB` | C11 SPSC ring buffer |
| `16K` default (`code`, warm SLRU) | 62 → 128 | — | **`42.20 tok/s`** (`SLRU 95.7%`) | `0.50 GB` | **0% penalty vs 5K** |
| `4K` prefill @ `16K` ctx | `4,067` | **`689.3 tok/s`** (`5.9s`) | `9.77 tok/s` (cold SLRU) | `1.61 GB` | Exact `FORGE-NAX-4096` (Sec 11) |
| `8K` prefill @ `16K` ctx | `8,034` | **`582.2 tok/s`** (`13.8s`) | `8.89 tok/s` (cold SLRU) | `1.45 GB` | Exact `FORGE-NAX-8192` (Sec 14) |
| `16K` prefill @ `16K` ctx | `15,134` | **`335.6 tok/s`** (`45.1s`) | `7.93 tok/s` (cold SLRU) | `1.44 GB` | Exact `FORGE-NAX-16384` (Sec 23) |
| `32K` prefill @ `32K` ctx | `31,146` | **`326.9 tok/s`** (`95.3s`) | `8.79 tok/s` (cold SLRU) | `1.67 GB` | Exact `FORGE-NAX-32768` (Sec 57) |
| `48K` prefill @ `48K` ctx | `47,239` | **`217.9 tok/s`** (`216.8s`) | `5.92 tok/s` (cold SLRU) | `1.82 GB` | Exact `FORGE-NAX-49152` (Sec 89) |
| `64K` prefill @ `64K` ctx | `63,332` | **`150.9 tok/s`** (`419.7s`) | `2.54 tok/s` (cold SLRU) | `2.27 GB` | Exact `FORGE-NAX-65536` (Sec 123) |
| Thinking (`-think low`, `prose`) | 79 → 128 | — | `25.79 tok/s` (cold SLRU) | `0.51 GB` | Native `<think>` reasoning verified |

### Upgrade Note (`v0.1.0 → v0.1.2`)
- Upgrading from `v0.1.0 (1)` triggers a **one-time** automatic purge of legacy unversioned CoreAI cache entries and stamps `qwen4-35b-ane-m2-v1` (~20s decode + ~90s on first long prefill). Subsequent `0.1.x` updates will skip recompilation unless iOS, compile mode, schema, or `.aimodelc` bundles change.

---

## v0.1.0 (Build 1) — 2026-12-10

- Initial public **Anemll Forge** iOS alpha release for **Qwen4-35B-A3B (56.4B total params w/ Engram)** on Apple A20 Pro (`h19p`, iOS 27+).
- Standalone **CoreAI ANE Mode-2 INT8** (`6/30L` GDN + `40/40L` Shared Expert decode; `30/30L` streamed `p128+p32` GDN prefill) + **Metal 4.0 NAX GPU** + **8-Lane NVMe SSD Streaming** + **ANEMLL Dedup-MoE** + **Adaptive MTP5 Drafter** (`5K` context).
- In-app Hugging Face parallel model downloader (`28.4 GB` bundle set with resumable downloads and A20 hardware gating).
- Self-healing CoreAI cache recovery on stale `AIModelCache` entries, App Store / TestFlight entitlements cleanup, and release Xcode 27.3 submission (`0` compiler warnings).
