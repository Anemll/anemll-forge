# Anemll Forge (`v0.1.x-alpha`) — Qwen4-35B-A3B for iPhone (Apple A20 Pro)

![Anemll Forge v0.1-alpha: 56.4B Qwen4-35B-A3B Hybrid ANE + Metal 4 NAX GPU + NVMe SSD Architecture on iPhone 18 Pro](docs/images/anemll_forge_qwen4_35b_architecture.jpg)

> **Status: Research Preview (`v0.1.x-alpha`, branch `qwen4-35B`).**
> Run **Qwen4-35B-A3B** (35.9B sparse MoE + 20.5B Engram PLE) locally on **iPhone 18 Pro / iPhone 18 Pro Max (Apple A20 Pro, `h19p`)** with **CoreAI ANE (Mode-2 INT8)**, **Metal 4 NAX** and **NVMe streaming**. The original tests reached **50–65 tok/s on selected warm code replies** and **575–753 tok/s at 4K prefill**. See [0.1.3 results](#013-development-build) for cold replies after a long prompt.
>
> **iOS Public TestFlight:** https://testflight.apple.com/join/Z9vasyqk *(Apple Beta App Review approval is currently pending — until approved, follow the 5-step Xcode build guide below. For the earlier Qwen3.8-27B macOS / M6 dense work, see [`main`](https://github.com/Anemll/anemll-forge/tree/main).)*

| Fast On-Device Decode (`50–65 tok/s`) | 4K Prefill in Parallel (`753 tok/s`) |
| :---: | :---: |
| ![Qwen4-35B-A3B Fast On-Device Decode Overview](docs/images/qwen4_decode_simple.jpg) | ![4K Prefill Three Engines in Parallel Overview](docs/images/qwen4_prefill_simple.jpg) |

---

## 0.1.3 development build

The [iOS guide](research/qwen4/ios_qwen4_verify/README.md) covers the new settings, test commands and what is ready for review. See the [optimization log since 0.1.2](research/qwen4/ios_qwen4_verify/OPTIMIZATIONS_SINCE_0.1.2.md) for the full set of experiments. The figures above and the 4K diagrams describe the earlier short workloads.

For a long prompt, open **Engine Settings → 32K presets · 5.50 GB**, select **Compact drafts** for general use or **Document retrieval** for questions about a document, then tap **Apply**. These shortcuts appear on supported devices with enough RAM. They keep your thinking level and output limit. Fresh chat sessions still start at 16K with automatic prefill and ANE shared experts when available.

On iPhone Duo, the 17,847-token retrieval test needed two prefill passes instead of five. Logical expert reads during prefill fell from 50.415 to 20.178 GB. The engine streams all 30 recurrent layers through ANE, batches transfers, runs attention and routed experts on Metal 4 NAX, and can send the last partial K/V block to Accelerate.

| Duo run, 32K capacity | Prefill tok/s | Cold decode tok/s |
| --- | ---: | ---: |
| [Compact drafts, same settings as chat](research/qwen4/ios_qwen4_verify/DUO_BENCHMARK.md#compact-profile-in-the-app), first run and repeat | 719.05 / 727.38 | 25.79 / 32.50 |
| [Document retrieval, same settings as chat](research/qwen4/ios_qwen4_verify/DUO_BENCHMARK.md#retrieval-drafts-in-the-app), first run and repeat | 723.72 / 730.09 | 27.44 / 28.09 |
| [Fastest cold decode, experimental MTP11](research/qwen4/ios_qwen4_verify/DUO_DIVERSE_CACHE.csv), trial 6 | 723.93 | 47.69 |
| [Final 64-column controls, experimental MTP11](research/qwen4/ios_qwen4_verify/DUO_BENCHMARK.md#verification-without-page-warming), trials 2 and 5 | 714.96 / 720.67 | 47.50 / 47.47 |
| [Fastest prefill, experimental attention](research/qwen4/ios_qwen4_verify/DUO_NAX_NORM.csv), trial 5 | 744.44 | 38.41 |

Each row pairs rates from the same launches. These signed Release tests exclude SwiftUI drawing and time all 47 tokens after the first token from prefill. **700 tok/s prefill was reached. The 80 tok/s cold decode target remains open.** The [same MTP11 configuration](research/qwen4/ios_qwen4_verify/DUO_BENCHMARK.md#repeating-the-160-slot-experiment) also measured 22.29 tok/s. Temperature and waits for memory and GPU work varied. The task counters do not measure battery savings.

For warm chat on **iPhone 18 Pro Max**, try **Engine Settings → Decode shared experts → GPU**. This keeps ANE recurrent layers and supported prefill offload. The [36-run comparison](research/qwen4/ios_qwen4_verify/TETRIS_012_VS_013.md) separates the in-app Tetris shortcut from the longer benchmark prompt.

`0.1.3` also adds an optional **Local Agent Mode** (`Agent` button next to the composer) powered by the same on-device Qwen4-35B-A3B engine — with live web/news/arXiv/weather/GitHub fetch tools, inline-approved iOS actions, `~11 ms` `.q4state` system-prefix restore, fast Auto-Compact at 80% context, streaming Markdown with clickable links, reactive cold-SLRU memory-pressure trimming, and an enforced **iOS 27.2+** deployment target and runtime guard.

## Quick Start: Build & Run the iOS App (Before TestFlight Is Live)

### What You Need
- **iPhone:** **iPhone 18 Pro** or **iPhone 18 Pro Max** (**Apple A20 Pro, `h19p`**) on **iOS 27.2+** *(earlier iPhones are intentionally gated in the UI)*.
- **Free Storage on iPhone:** At least **~32 GB free** (~28.4 GB open-source model download + ~1.5 GB on-device CoreAI compile cache).
- **Mac:** Apple Silicon Mac with **Xcode 27.2 (`27B52`) or Xcode 27.3+** (iOS 27 CoreAI SDK).
- **Apple Developer Program Account:** Required to sign the iOS high-memory entitlements (`increased-memory-limit` and `extended-virtual-addressing`) onto your iPhone.

### Step 1 — Clone This Branch
```bash
git clone -b qwen4-35B --single-branch https://github.com/Anemll/anemll-forge.git anemll-forge-qwen4-35B
cd anemll-forge-qwen4-35B
```

### Step 2 — Open the Xcode Project
```bash
open research/qwen4/ios_qwen4_verify/AnemllForge.xcodeproj
```

### Step 3 — Configure Signing & Release Mode in Xcode
1. In the left navigator, click **`AnemllForge`** (blue project icon) → select the **`AnemllForge`** target → **Signing & Capabilities**:
   - Keep **Automatically manage signing** checked.
   - Pick your **Team** from the dropdown (`DEVELOPMENT_TEAM` is left blank in git).
   - Change **Bundle Identifier** from `com.anemll.forge` to your own unique ID (for example `com.<yourname>.anemllforge`) so Xcode can auto-provision it to your team.
   - Verify both high-memory entitlements are present (pre-configured in [`AnemllForge.entitlements`](research/qwen4/ios_qwen4_verify/AnemllForge/AnemllForge.entitlements)):
     - `com.apple.developer.kernel.increased-memory-limit` (`YES`)
     - `com.apple.developer.kernel.extended-virtual-addressing` (`YES`)
2. **Switch Build Configuration to Release** *(important—Debug builds run much slower)*:
   - Menu bar: **Product → Scheme → Edit Scheme… → Run → Info → Build Configuration → `Release`**.
3. Plug in your **iPhone 18 Pro / Pro Max** via USB, select it in Xcode's top device picker, and press **⌘R (Run)**.

### Step 4 — Trust Developer Certificate on iPhone (First Install Only)
- Ensure your iPhone is connected to **Wi-Fi** (iOS requires a quick online check to verify a developer profile).
- Open **Settings → General → VPN & Device Management → Apple Development → Trust**.

### Step 5 — Download Model Weights & First-Run Compile (On Device)
1. Open **Anemll Forge** on your iPhone.
2. Tap **Download Weights** to fetch the ~28.4 GB bundle directly from public Hugging Face repo **[`anemll/Qwen4-35B-A3B-CoreAI-ANE`](https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE)** (no HF account or token needed):
   - Runs **6× parallel workers** for CoreAI ANE bundle files and **6× parallel resumable HTTP `Range` streams** for large GGUFs.
   - Safe to pause or relaunch—downloads automatically resume where they left off.
3. Keep the app open for **~15–30 seconds** after download finishes while CoreAI compiles the Mode-2 INT8 ANE binaries (`chunk_00_03`, `chunk_16_19`, `shexp_all40_t6`). Subsequent app launches load in **`< 3 seconds`**.
4. Wait for the green **`ANE h19p 6L+40Sh`** badge and **`Ready`** status, then tap **C Ring**, **Tetris HTML**, **2K Prefill**, or **4K Prefill**—or type any prompt (**100% offline**, even in Airplane Mode).
   - *Note:* Your very first **2K** or **4K Prefill** compiles the 10 streamed `p128` ANE prefill chunks once (~30–60s); every 2K/4K prefill after that runs at full speed (`575–753 tok/s`).

> **Important — Clean Uninstall (Remove CoreAI Cache Before Deleting the App):**
> Before uninstalling **Anemll Forge** from your iPhone, open **Weights** in the app and tap **`Wipe All Weights & CoreAI Cache (Before Uninstall)`** (or **`Purge CoreAI Cache Only`** if you only want to clear compiled ANE binaries). CoreAI caches ~1–2 GB of compiled ANE binaries in `AIModelCache` keyed to the app's source bookmarks; wiping inside the app first deletes those entries cleanly while the bookmarks are still resolvable so iOS immediately reclaims 100% of storage.

<details>
<summary><strong>Optional: Build & Install via Terminal (xcodebuild + devicectl) & Troubleshooting</strong></summary>

#### Build & Install via CLI
Set `TEAM_ID` and `BUNDLE_ID` to your signing team and app identifier. Set `DEVICE` to the identifier shown by `xcrun devicectl list devices`.

```bash
cd research/qwen4/ios_qwen4_verify
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2

xcodebuild \
  -project AnemllForge.xcodeproj \
  -scheme AnemllForge \
  -configuration Release \
  -sdk iphoneos \
  DEVELOPMENT_TEAM="$TEAM_ID" \
  PRODUCT_BUNDLE_IDENTIFIER="$BUNDLE_ID" \
  -derivedDataPath ./build_ios \
  build

# Find your connected iPhone UDID:
xcrun devicectl list devices

# Install onto iPhone:
xcrun devicectl device install app \
  --device "$DEVICE" \
  ./build_ios/Build/Products/Release-iphoneos/AnemllForge.app
```

#### Common Issues & Fixes
- **"Untrusted Developer" / cert cannot be verified:** Turn **Wi-Fi ON** on the iPhone, then trust the profile in **Settings → General → VPN & Device Management**.
- **2K/4K prefill error after reinstalling or updating iOS:** Anemll Forge automatically purges and rebuilds stale CoreAI cache entries (`AIModelCache`). If an amber **"CoreAI ANE cache needs rebuild"** banner appears, tap **Clear & Rebuild** (takes ~20s, does **not** re-download the 28.4 GB weights).
- **Low decode speed:** Make sure your Xcode Run scheme is set to **Release** (not Debug) and disconnect Xcode's debugger when benchmarking.
- **High-memory entitlement signing error:** Free Personal Teams cannot sign `increased-memory-limit`; use a paid Apple Developer Program team.

</details>

---

## Hybrid ANE + Metal 4 GPU + NVMe SSD Architecture

The diagrams show the original six-layer ANE decode configuration. In 0.1.3 the [shared-expert backend, cache size and prefill schedule](research/qwen4/ios_qwen4_verify/README.md#where-the-work-runs) depend on the session. A cold two-pass prefill can use separate buffers when memory allows. Decode with GPU shared experts still uses ANE for recurrent layers.

Qwen4-35B-A3B has **56.4B total parameters** (`35.9B` sparse MoE backbone + `20.5B` Engram PLE table)—nearly **5× larger** than an iPhone 18 Pro's 12 GB unified memory (`~6.44–6.98 GB` iOS app memory envelope). Anemll Forge splits inference across all three Apple Silicon subsystems simultaneously to avoid both OOM and mobile GPU thermal throttling.

### Block-by-Block Decode & MTP5 Verifier Workflow (ANE vs. Metal 4 GPU)

![Qwen4-35B-A3B Decode and MTP5 Verifier Workflow: Block-by-Block ANE vs Metal 4 GPU Split](docs/images/qwen4_verifier_block_by_block.jpg)

### 4K Long-Context Prefill: 3-Engine Zero-Copy Wavefront (`ANE ‖ GPU ‖ NVMe`)

![4K Long-Context Prefill: 3-Engine Zero-Copy Wavefront ANE + Metal 4 GPU + NVMe](docs/images/qwen4_prefill_wavefront_detailed.jpg)

### Decode (`T <= 6`) vs. Long-Context Prefill (`T >= 1024`) Split

| Pipeline Stage | CoreAI ANE (`Mode-2 INT8`) | Metal 4.0 NAX GPU | NVMe SSD / Memory Strategy |
| --- | --- | --- | --- |
| **Token Embed + 20.5B Engram PLE** | — | `L00` PLE projections, `L01` norm/conv/gate | Clean `MAP_SHARED` `mmap` gather (`11.52 GB` `IQ4_NL`, 0 MB dirty RAM) |
| **30× GDN Linear-Recurrent Mixers** | **Decode:** `6/30L` resident `t6` (`L00–02, L16–18`)<br>**Prefill:** **`30/30L`** streamed `p128+p32` chunks | **Decode:** `24/30L` fused `simdgroup MMA`<br>**Prefill:** `mHC` + zero-copy state handoff | Per-chunk ANE stream load/release in prefill (zero memory spike) |
| **10× QSA Sparse Attention** | — | **`10/10L`** KV cache + NAX `M=16` FlashAttention-2 | Dense projections clean-mapped from GGUF (`MAP_SHARED`) |
| **40× Shared Expert (`ShExp`)** | **Decode:** **`40/40L`** (`shexp_all40_t6`, `127 MB`) **parallel with GPU MoE** | **Prefill:** `40/40L` NAX GEMM fused with MoE | Single compact Mode-2 INT8 bundle covers all 40 layers in decode |
| **40× Routed MoE (`256` experts, top-8)** | — | **`40/40L`** `IQ2_S` (`grp4` decode / 32-tok NAX prefill) | **Decode:** `4,800 MiB` SLRU (`95–97%` hit) + 8-lane `F_NOCACHE` miss `pread`<br>**Prefill:** 8-lane async 2-buffer ping-pong (`10 GB`, `io = 0 ms` stall) |
| **Speculative Drafter (`blk.40` MTP5)** | — | **`100%`** `T=1` adaptive 1–5 tok draft + `73K Q4_0` SoA head (`~0.8 ms`) | Dedicated `216 MiB` (`128`-slot `Q4_K`) SLRU + HIT-expert overlap behind `pread` |
| **Verification LM Head (`248K` vocab)** | — | **`100%`** `Q5_K` (`q4_mma_q5_K`, `6.1 ms/cyc`) + 2-stage argmax | Clean `MAP_SHARED` `mmap` (0 MB dirty RAM) |

---

## NVMe SSD Streaming Architecture & ANEMLL Dedup-MoE Algorithm

Running a **56.4B-parameter** MoE + Engram model inside an iPhone's `~6.44–6.98 GB` app memory limit requires eliminating redundant NVMe reads without starving iOS's memory subsystem. Anemll Forge combines two core techniques developed across our prior Flash-MoE work:

| 4K Prefill: ANEMLL Dedup-MoE (`0 ms` SSD Stall) | Decode: Exact-Slab Cache (`95–97%` Hit) |
| :---: | :---: |
| ![Prefill Load Once Reuse Across Tokens ANEMLL Dedup-MoE](docs/images/qwen4_ssd_prefill_simple.jpg) | ![Decode Keep Experts Hot Exact-Slab Cache Batch-Pinned Dedup](docs/images/qwen4_ssd_decode_simple.jpg) |

![NVMe SSD Streaming and ANEMLL Dedup-MoE Algorithm Detailed Architecture](docs/images/qwen4_ssd_dedup_moe_detailed.jpg)

### 1. ANEMLL Dedup-MoE Algorithm
First introduced and documented in our Flash-MoE fork **[`Anemll/anemll-flash-llama.cpp`](https://github.com/Anemll/anemll-flash-llama.cpp)** ([*Flash-MoE Layer-Major Dedup (SSD-streamed)*](https://github.com/Anemll/anemll-flash-llama.cpp/blob/master/docs/flashmoe-layer-major-dedup-single-sidecar.md), `--moe-prefill-layer-major`, plus resident Dedup-MoE & multi-bank micro-batch work in commits [`c7fcbb3`](https://github.com/Anemll/anemll-flash-llama.cpp/commit/c7fcbb3) and [`eee53e2`](https://github.com/Anemll/anemll-flash-llama.cpp/commit/eee53e2)):

- **Why naive MoE streaming collapses on mobile SSDs:** Processing a 4K prompt in small micro-batches or token-by-token triggers repeated random reads of the same routed experts (`4,067 tokens × 8 experts = 32,536` lookups per layer), multiplying SSD traffic by `5–16×` and stalling GPU compute.
- **Layer-Major Single-Pass Expert Deduplication (Prefill):** Anemll Forge runs long-context prefill (`T >= 1024`, up to `4,224` tokens) **one layer at a time across the entire prompt in a single pass**. For each layer, the Metal 4 router bucket-sorts all `T × 8` token-expert assignments by expert ID, reads each unique routed expert from NVMe **at most once per layer**, and executes grouped 32-token Metal 4 NAX GEMMs (`pso_moe_gu_nax` + `pso_moe_down_nax`) across every token routed to that expert. This collapses `32,536` random lookups/layer into a single sequential `~250 MB/layer` pass (`10.0 GB` total across all 40 layers, matching the `~3.1 s` NVMe sequential floor).
- **Batch-Pinned Deduplication (Decode / MTP5 Verifier, `T <= 6`):** During speculative verification of up to 6 tokens (`48` expert slots/layer), all unique expert IDs in the batch are deduplicated and pinned (`pinned[e] = pin_gen`) before cache lookup, guaranteeing each miss expert is fetched **once** per cycle and can never self-evict another expert needed by the same batch.

### 2. NVMe SSD Streaming & Exact-Slab Memory Architecture (`28.4 GB` Flash → `~5.7 GB` Active RAM)
- **Exact-Slab `4,800 MiB` ClassLRU/SLRU Expert Cache (Decode):** An `O(1)` 8-class frequency-weighted LRU cache (`CRF`, half-life `128` tokens, water-filled `86–159` slots/layer = `5,133` exact 256-byte-aligned slabs with zero padding waste) achieves **`95–97%` warm hit rates** on A20 Pro. Only the `3–5%` cache misses touch NVMe via 8-lane **`F_NOCACHE` `pread`**—bypassing iOS's unified buffer cache to prevent file-cache thrashing and Jetsam kills.
- **Dedicated `blk.40` MTP5 Pool (`216 MiB`):** A separate `128`-slot `Q4_K` ClassLRU pool serves the speculative drafter, overlapping GPU compute for cached HIT experts directly behind NVMe `pread` for rare misses.
- **Zero-Spike Borrowed-SLRU Ping-Pong Staging (Prefill):** Instead of allocating `~1.4 GB` of extra staging RAM for prefill, the engine temporarily borrows two `330 MiB` ping-pong expert banks (`660 MiB` total for `pf_slots[0/1]`) + scratch from the cold tail of the SLRU slab. An 8-lane `F_NOCACHE` thread pool streams layer `il + 1`'s experts into the background bank while CoreAI ANE + Metal 4 NAX compute layer `il` (**`0 ms` SSD I/O stall**), and releases borrowed pages back to iOS immediately via **`MADV_FREE_REUSABLE`** at `prefill_end`.
- **Zero-Dirty-RAM Clean `MAP_SHARED` `mmap`:** The `11.52 GB` `IQ4_NL` 20.5B Engram PLE n-gram table, `410 MB` `248K Q5_K` verification LM head, and `81 MB` `73K Q4_0` MTP draft head are demand-paged via clean `MAP_SHARED` `mmap`, adding **`0 MB` of dirty app footprint**.

---

## Verified Performance (iPhone 18 Pro / Apple A20 Pro `h19p`)

Measured on physical **iPhone 18 Pro (`iPhone19,4`, A20 Pro `h19p`, iOS 27.3)** (`4,800 MiB` SLRU, `6L t6 GDN + 40L ANE ShExp` = `46 ANE calls/cyc`, `COREAI_SYMS=82`, all bundles audited `aneBondedCompileMode=2`):

| Workload | Cold / Warm Speed | Cycle / Telemetry Notes |
| --- | ---: | --- |
| **C11 Code (`n=128`)** | **43.08 / 54.06 tok/s** | `70.6 ms` median cycle, `SLRU=96.5%`, `avail=1,036 MB`, exact tokens |
| **C11 Code (`n=256`)** | **42.96 / 49.52 tok/s** | `76.5 ms` median cycle, `SLRU=95.0%`, `3.84 tok/cyc` MTP5 |
| **Tetris HTML5 (`n=256`)** | **54.52 / 64.64 tok/s** | `77.4 ms/cyc`, `87.7%` MTP5 accept (`5.06 tok/cyc`), exact HTML5 |
| **Technical Prose (`n=128`)** | **34.17 / 42.57 tok/s** | `71.0 ms/cyc`, `SLRU=96.9%`, `HeadWall=6.1 ms` |
| **4K Prefill (`4,067 tok`)** | **752.93 / 683.28 tok/s** | `5.40 s`, `1,050` ANE calls, exact `FORGE-NAX-4096` passkey recall |

*(Also verified on iPhone 18 Pro Max `iPhone19,3` running iOS 27.2: `575.2` cold / `589.1 tok/s` warm 4K prefill, `1,050` ANE calls, `thermal=nominal`, exact `FORGE-NAX-4096`.)*

### Key Project & Research Files
- **Xcode Project:** [`research/qwen4/ios_qwen4_verify/AnemllForge.xcodeproj`](research/qwen4/ios_qwen4_verify/AnemllForge.xcodeproj)
- **SwiftUI App, CoreAI ANE Runner & 6× Parallel Downloader:** [`HybridEngine.swift`](research/qwen4/ios_qwen4_verify/AnemllForge/HybridEngine.swift), [`HybridChatView.swift`](research/qwen4/ios_qwen4_verify/AnemllForge/HybridChatView.swift), [`ModelDownloader.swift`](research/qwen4/ios_qwen4_verify/AnemllForge/ModelDownloader.swift)
- **Standalone Metal 4 NAX + ClassLRU + NVMe Engine:** [`research/qwen4/m6_ane/qwen4_m6_hybrid_engine.mm`](research/qwen4/m6_ane/qwen4_m6_hybrid_engine.mm)
- **Hugging Face Weights Bundle:** [`anemll/Qwen4-35B-A3B-CoreAI-ANE`](https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE)
- **Detailed Research Preview Notes & Audits:** [`README_QWEN4_35B_ALPHA.md`](README_QWEN4_35B_ALPHA.md), [`research/qwen4/PROVENANCE_AND_AUDIT.md`](research/qwen4/PROVENANCE_AND_AUDIT.md), [`research/qwen4/ANE_GPU_SPLIT_ARCHITECTURE.md`](research/qwen4/ANE_GPU_SPLIT_ARCHITECTURE.md)

---

## Known Alpha (`v0.1.x`) Limitations

- **A20 iPhone Gate:** Currently restricted to Apple A20 / A20 Pro (`h19p`) iPhones because the shipped CoreAI ANE bundles are compiled for `h19p` Mode-2 bonded execution (`MPSGRAPH_ANE_BONDED_COMPILE_MODE=2`).
- **Download Footprint (~28.4 GB):** Includes the `11.52 GB` `IQ4_NL` Engram PLE table, `13.39 GB` `IQ2_S` routed MoE backbone, `1.58 GB` `Q4_K` MTP5 drafter, and `1.89 GB` CoreAI ANE + meta weights. Planned `0.2.x` work targets ~20–21 GB by extracting `small_weights` directly from the GGUF and evaluating `IQ2_S` Engram/MTP quantizations.
- **Research Preview Stability:** Thermal throttling under back-to-back 4K prefills and iOS background memory pressure remain active areas of tuning.

---

## Acknowledgements & Upstream Work

Anemll Forge `v0.1.x-alpha` builds on prior ANEMLL research and the open-source projects, models, quantizations, and kernel implementations of the following teams and contributors:

- **GGML / `llama.cpp` — [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp):** Foundational open-source LLM inference ecosystem (MIT). Our original Flash-MoE / SSD-streamed MoE and Layer-Major Dedup work was built and validated on `llama.cpp` (`Anemll/anemll-flash-llama.cpp`), and our standalone Metal 4 runtime relies directly on the GGUF container specification, `IQ2_S` / `IQ4_NL` / `Q4_K` / `Q5_K` / `Q4_0` quantization formats, and Metal dequantization & matrix-kernel design patterns influenced by `llama.cpp` and `ggml`.
- **Prior ANEMLL Projects — [`Anemll/anemll-flash-llama.cpp`](https://github.com/Anemll/anemll-flash-llama.cpp), [`Anemll/anemll`](https://github.com/Anemll/anemll), & [`Anemll/anemll-forge`](https://github.com/Anemll/anemll-forge):** Prior ANEMLL Flash-MoE NVMe SSD streaming, Layer-Major Dedup-MoE, ClassLRU/SLRU expert caching, CoreAI/ANE conversion workflows, and hybrid ANE + GPU execution research.
- **Qwen Team (Alibaba Cloud) — [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B):** Base 56.4B hybrid Gated DeltaNet + QSA Sparse Attention + MoE + Engram PLE + Multi-Token Prediction (MTP) architecture and weights (Apache-2.0).
- **ISTA-DASLab — [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF):** High-accuracy 2.75 bpw GSQ-RCO mixed-precision `IQ2_S` quantization (`Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf`, commit `5ad37d06`) (Apache-2.0).
- **Unsloth — [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF):**
  - `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` (`11.52 GB`, `11,520,258,240` bytes): `IQ4_NL` quantization of the 20.5B Engram (`PLE`) n-gram table, clean-`mmap` streamed on iPhone and Mac.
  - `mtp-Qwen4-35B-A3B-Q4_K.gguf` (`1.58 GB`, `1,578,429,920` bytes, Dec 7 standalone release, commit `252c8a4e`): `blk.40` Multi-Token Prediction (`MTP5`) speculative drafter — used directly for the `Q4_K` Metal 4 drafter MoE pool (`216 MiB` SLRU) and as the precision source for the matched `blk.40` dense/mHC/router/QSA/ShExp weights in `small_weights.bin` (Apache-2.0).
- **Salvatore Sanfilippo (`antirez`) — [`antirez/ds4`](https://github.com/antirez/ds4) & [`antirez/qwen4-35b-a3b-gguf`](https://huggingface.co/antirez/qwen4-35b-a3b-gguf):** Reference Qwen4-35B-A3B model details (`ds4`) and BF16/Q4_K reference checkpoint (`8afcea34`) used for numerical parity verification.
- **Apple CoreAI & Metal 4:** This is an independent ANEMLL research project; no endorsement by Apple, Qwen, Alibaba Cloud, ISTA-DASLab, Unsloth, or any upstream author is claimed.

---

## License & Third-Party License Separation

| Component | License | Notes |
| --- | --- | --- |
| **Anemll Forge source code & documentation** (SwiftUI iOS app, CoreAI ANE bridge/exporters, standalone Metal 4 NAX kernels, C++/ObjC++ hybrid runtime, scripts, and docs in this repository) | **[MIT License](LICENSE)** | Independently authored by ANEMLL contributors. |
| **Qwen4-35B-A3B base model & derived quantized weights** (`Qwen/Qwen4-35B-A3B`, ISTA-DASLab GSQ-RCO `IQ2_S` GGUF, Unsloth `IQ4_NL` Engram PLE & `Q4_K` MTP GGUFs, and CoreAI ANE `.aimodelc` exports derived from Qwen4 weights) | **Apache License 2.0** | Retain upstream Apache-2.0 licenses, notices, and redistribution terms; **not** relicensed under MIT. |
| **GGUF container & quantization format specifications** (`ggml`) | **MIT License** | Retain respective upstream copyright notices. |
