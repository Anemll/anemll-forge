# Anemll Forge (`v0.1.x-alpha`) — Qwen4-35B-A3B on iPhone (Apple A20 Pro)

> **Status: Research Preview (`v0.1.x-alpha`, branch `qwen4-35B`).**
> This branch is dedicated to **Qwen4-35B-A3B** (56.4B total parameters: 35.9B sparse MoE + 20.5B Engram PLE) running completely on-device on **iPhone 18 Pro / iPhone 18 Pro Max (Apple A20 Pro, `h19p`)** using **CoreAI Apple Neural Engine (Mode-2 INT8)** + standalone **Metal 4.0 NAX GPU** + **8-lane NVMe SSD streaming** (**zero `llama.cpp` or `ggml` runtime code or symbols**).
> *(For the earlier Qwen3.8-27B macOS / M6 dense work, see the [`main`](https://github.com/Anemll/anemll-forge/tree/main) branch.)*

---

## Overview

**Anemll Forge (`v0.1.x-alpha`)** is an open-source research preview demonstrating how a 56.4B-parameter hybrid language model — **[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (40 layers × 256 routed experts, 30 Gated DeltaNet linear-recurrent mixers, 10 QSA sparse attention layers, a `blk.40` Multi-Token Prediction drafter, and a 20.5B Engram n-gram `PLE` table) — can run locally at **50–65 tok/s decode** and **575–753 tok/s 4K prefill** inside an iPhone's 12 GB unified memory (`~6.44–6.98 GB` iOS app memory envelope).

Instead of overloading the mobile GPU alone (which hits thermal throttling) or trying to fit 28 GB of weights into RAM, Anemll Forge coordinates all three Apple Silicon subsystems simultaneously:

- **Apple Neural Engine (CoreAI Mode-2 INT8):** Executes **40/40 layers' Shared Experts** (`shexp_all40_t6.aimodelc`, `127 MB` wired) in parallel with Metal 4 GPU Routed MoE during decode (`+ 6/30` resident `t6` GDN mixers = **46 ANE calls/cycle**), and streams **30/30 GDN layers** (`10× p128+p32` chunks, **1,050 ANE calls** at 4K) during long-context prefill.
- **Metal 4.0 NAX GPU:** Executes Routed MoE (`IQ2_S`, top-8 experts), 24/30 decode GDN mixers, 10/10 QSA sparse attention layers (`M=16` NAX FlashAttention-2), the adaptive `blk.40` MTP5 speculative drafter (`1–5` draft tokens/cycle + `73K Q4_0` SoA head), and the `248K` `Q5_K` verification LM head (`6.1 ms/cycle`).
- **8-Lane NVMe SSD + Exact-Slab Memory Hierarchy:** Holds hot routed experts in a `4,800 MiB` ClassLRU/SLRU cache (`95–97%` warm hit rate), streams decode misses and 10 GB prefill experts via 8-lane `F_NOCACHE` `pread` (0 ms I/O stall in prefill via borrowed-SLRU ping-pong buffers), and demand-pages the 20.5B `IQ4_NL` Engram PLE table via clean `MAP_SHARED` `mmap` (0 MB dirty RAM).

---

## How to Build & Run the iOS App (`Anemll Forge`)

### 1. Requirements
- **iPhone:** **iPhone 18 Pro** or **iPhone 18 Pro Max** (**Apple A20 / A20 Pro, `h19p`**) running **iOS 27.2+** (non-A20 iPhones are intentionally gated in the UI).
- **Storage on iPhone:** At least **~32 GB free** (~28.4 GB Hugging Face weights bundle + ~1.5 GB on-device CoreAI compile cache).
- **Mac & Xcode:** Apple Silicon Mac with **Xcode 27.2+ (`27B52` or `Xcode 27.3`)** and the iOS 27 CoreAI SDK.
- **Apple Developer Account:** Required to sign high-memory iOS entitlements (`increased-memory-limit` and `extended-virtual-addressing`) onto a physical device.

### 2. Clone the `qwen4-35B` Branch
```bash
git clone -b qwen4-35B --single-branch https://github.com/Anemll/anemll-forge.git anemll-forge-qwen4-35B
cd anemll-forge-qwen4-35B
```

### 3. Open & Sign in Xcode
1. Open the Xcode project:
   ```bash
   open research/qwen4/ios_qwen4_verify/AnemllForge.xcodeproj
   ```
2. Select the **`AnemllForge`** target → **Signing & Capabilities**:
   - Ensure **Automatically manage signing** is checked.
   - Select your **Team** in the dropdown (`DEVELOPMENT_TEAM` is intentionally blank in git).
   - If needed for personal device testing, change the **Bundle Identifier** (default `com.anemll.forge`) to a unique reverse-DNS ID (e.g. `com.<yourname>.anemllforge`).
   - Confirm **`AnemllForge.entitlements`** has both high-memory capabilities enabled:
     - `com.apple.developer.kernel.increased-memory-limit` (`YES`)
     - `com.apple.developer.kernel.extended-virtual-addressing` (`YES`)
3. Select your connected **A20 Pro iPhone** as the run destination, switch Build Configuration to **Release** (*Product → Scheme → Edit Scheme → Run → Info → Build Configuration = Release* — strongly recommended for full Metal 4 / Swift speed), and press **⌘R (Run)**.
4. *(First-time install only)* If iOS prompts **"Untrusted Developer"**, ensure Wi-Fi is on and trust your profile in **Settings → General → VPN & Device Management → Apple Development → Trust**.

### 4. Download Weights & First-Run CoreAI Compile (On Device)
1. Launch **Anemll Forge** on your A20 Pro iPhone.
2. On first launch, the **Weights** screen opens automatically and checks free disk space. Tap **Download Weights** to fetch the ~28.4 GB bundle from [`anemll/Qwen4-35B-A3B-CoreAI-ANE`](https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE):
   - Uses **6× parallel workers** for CoreAI ANE bundle files and **6× parallel resumable HTTP `Range` streams** for large GGUF files (safe to pause/relaunch—downloads resume from `.part.chunks.json`).
   - No Hugging Face login or API token is required (the repository is public).
3. Once download completes, keep the app in the foreground for **~15–30 seconds** while Apple CoreAI compiles the Mode-2 INT8 ANE binaries (`chunk_00_03`, `chunk_16_19`, and `shexp_all40_t6`) into the on-device cache.
   - Subsequent launches load in **`< 3 seconds`**.
   - On your very first **2K / 4K Prefill**, CoreAI compiles the 10 streamed `p128` GDN chunks once; subsequent 2K/4K prefills run immediately at full speed.
4. Once the green **`ANE h19p 6L+40Sh`** badge and **`Ready`** status appear, try the preset buttons (**C Ring**, **Tetris HTML**, **2K Prefill**, **4K Prefill**) or chat normally — **100% offline**.

### 5. Optional — Build & Install from the Command Line
```bash
cd research/qwen4/ios_qwen4_verify

xcodebuild \
  -project AnemllForge.xcodeproj \
  -scheme AnemllForge \
  -configuration Release \
  -sdk iphoneos \
  DEVELOPMENT_TEAM=<YOUR_APPLE_DEV_TEAM_ID> \
  -derivedDataPath ./build_ios \
  build

# Install to your connected A20 Pro iPhone:
xcrun devicectl device install app \
  --device <YOUR_IPHONE_UDID> \
  ./build_ios/Build/Products/Release-iphoneos/AnemllForge.app
```

> **Troubleshooting CoreAI Cache After OS/App Updates:** If an iOS or app update invalidates cached CoreAI binaries, Anemll Forge automatically purges and recompiles stale prefill chunks, and also displays an amber **"CoreAI ANE cache needs rebuild → Clear & Rebuild"** banner so you can recover in one tap without re-downloading the 28.4 GB weights.

---

## Hybrid ANE + Metal 4 GPU + NVMe SSD Architecture

Qwen4-35B-A3B has **56.4B total parameters** — nearly **5× larger** than an iPhone 18 Pro's 12 GB unified memory. Anemll Forge runs all three hardware subsystems in parallel:

```text
+---------------------------------------------------------------------------------------------------+
|                           APPLE A20 PRO (h19p, 12 GB UMA, iOS 27.2+)                              |
|                Zero llama.cpp / ggml symbols  •  CoreAI ANE Mode-2 INT8 (mode0 = 0)               |
+---------------------------------------------------------------------------------------------------+
|                                                                                                   |
|  [1] COREAI ANE (Mode-2 Bonded INT8)           [2] METAL 4.0 NAX GPU                              |
|  ───────────────────────────────────           ─────────────────────                              |
|  • Decode / MTP5 Verify (46 calls/cyc):        • Decode / MTP5 Verify (T <= 6):                   |
|    - 40/40L Shared Expert (shexp_all40_t6)       - 40/40L Routed MoE (256 IQ2_S experts, top-8)   |
|      runs IN PARALLEL with GPU Routed MoE        - 24/30L GDN mixers + 10/10L QSA Attention       |
|    - 6/30L GDN Mixers (L00–02, L16–18, t6)       - blk.40 Adaptive MTP5 Drafter (T=1, 1–5 tok)    |
|  • 4K Prefill (1,050 calls, 30/30L GDN):         - 248K Q5_K Verification LM Head (6.1 ms/cyc)    |
|    - Streams 10× p128+p32 GDN chunks           • 4K Prefill (Wavefront):                          |
|      concurrently with GPU MoE & QSA             - 10/10L QSA NAX FlashAttn-2 + 40/40L NAX MoE    |
|                                                                                                   |
|                        ▲  Zero-Copy Shared Buffers / 2-CB Async Overlap  ▲                        |
|                        └────────────────────────┬────────────────────────┘                        |
|                                                 ▼                                                 |
|  [3] NVMe SSD + EXACT-SLAB MEMORY HIERARCHY (~28.4 GB on Flash → ~5.7 GB Active RAM)              |
|  ───────────────────────────────────────────────────────────────────────────────────              |
|  • 4,800 MiB ClassLRU/SLRU Expert Cache (95–97% warm hit rate; 216 MiB dedicated blk.40 MTP slab) |
|  • 8-Lane F_NOCACHE pread: Decode fetches only 3–5% miss experts; Prefill streams 10 GB in        |
|    ping-pong borrowed-SLRU buffers (0 ms I/O stall, MADV_FREE_REUSABLE reclaimed immediately)     |
|  • 20.5B Engram PLE (11.52 GB IQ4_NL) & 248K LM Head: clean MAP_SHARED mmap (0 MB dirty RAM)      |
+---------------------------------------------------------------------------------------------------+
```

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

## Verified Performance (iPhone 18 Pro / Apple A20 Pro `h19p`)

Measured on physical **iPhone 18 Pro (`iPhone19,4`, A20 Pro `h19p`, iOS 27.3)** (`4,800 MiB` SLRU, `6L t6 GDN + 40L ANE ShExp` = `46 ANE calls/cyc`, `LLAMA_GGML_SYMS=0`, `COREAI_SYMS=82`, all bundles audited `aneBondedCompileMode=2`):

| Workload | Cold / Warm Speed | Cycle / Telemetry Notes |
| --- | ---: | --- |
| **C11 Code (`n=128`)** | **43.08 / 54.06 tok/s** | `70.6 ms` median cycle, `SLRU=96.5%`, `avail=1,036 MB`, exact tokens |
| **C11 Code (`n=256`)** | **42.96 / 49.52 tok/s** | `76.5 ms` median cycle, `SLRU=95.0%`, `3.84 tok/cyc` MTP5 |
| **Tetris HTML5 (`n=256`)** | **54.52 / 64.64 tok/s** | `77.4 ms/cyc`, `87.7%` MTP5 accept (`5.06 tok/cyc`), exact HTML5 |
| **Technical Prose (`n=128`)** | **34.17 / 42.57 tok/s** | `71.0 ms/cyc`, `SLRU=96.9%`, `HeadWall=6.1 ms` |
| **4K Prefill (`4,067 tok`)** | **752.93 / 683.28 tok/s** | `5.40 s`, `1,050` ANE calls, exact `FORGE-NAX-4096` passkey recall |

*(Also verified on iPhone 18 Pro Max `iPhone19,3` running iOS 27.2: `575.2` cold / `589.1 tok/s` warm 4K prefill, `1,050` ANE calls, `thermal=nominal`, exact `FORGE-NAX-4096`.)*

### Key Project & Research Files
- **iOS App & Xcode Project:** [`research/qwen4/ios_qwen4_verify/AnemllForge.xcodeproj`](research/qwen4/ios_qwen4_verify/AnemllForge.xcodeproj)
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

Anemll Forge `v0.1.x-alpha` builds on prior ANEMLL research and the open-source models, quantizations, and specifications of the following teams and contributors:

- **Prior ANEMLL Projects — [`Anemll/anemll-flash-llama.cpp`](https://github.com/Anemll/anemll-flash-llama.cpp), [`Anemll/anemll`](https://github.com/Anemll/anemll), & [`Anemll/anemll-forge`](https://github.com/Anemll/anemll-forge):** Prior ANEMLL Flash-MoE NVMe SSD streaming, ClassLRU/SLRU expert caching, CoreAI/ANE conversion workflows, and hybrid ANE + GPU execution research that directly informed this standalone runtime.
- **Qwen Team (Alibaba Cloud) — [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B):** Base 56.4B hybrid Gated DeltaNet + QSA Sparse Attention + MoE + Engram PLE + Multi-Token Prediction (MTP) architecture and weights (Apache-2.0).
- **ISTA-DASLab — [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF):** High-accuracy 2.75 bpw GSQ-RCO mixed-precision `IQ2_S` quantization (`Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf`, commit `5ad37d06`) (Apache-2.0).
- **Unsloth — [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF):** `IQ4_NL` 20.5B Engram PLE table (`Qwen4-35B-A3B-engram-IQ4_NL.gguf_file`) and Dec 7 standalone `Q4_K` MTP speculative drafter (`mtp-Qwen4-35B-A3B-Q4_K.gguf`, commit `252c8a4e`) (Apache-2.0).
- **Salvatore Sanfilippo (`antirez`) — [`antirez/ds4`](https://github.com/antirez/ds4) & [`antirez/qwen4-35b-a3b-gguf`](https://huggingface.co/antirez/qwen4-35b-a3b-gguf):** Reference Qwen4-35B-A3B model details (`ds4`) and BF16/Q4_K reference checkpoint (`8afcea34`) used for numerical parity verification.
- **GGML / `llama.cpp` Community:** GGUF container specification and `IQ2_S`, `IQ4_NL`, `Q4_K`, and `Q5_K` quantization formats *(note: Anemll Forge itself contains zero `llama.cpp` or `ggml` runtime code or symbols — all Metal 4 and CoreAI inference code is independently implemented)*.
- **Apple CoreAI & Metal 4:** This is an independent ANEMLL research project; no endorsement by Apple, Qwen, Alibaba Cloud, ISTA-DASLab, Unsloth, or any upstream author is claimed.

---

## License & Third-Party License Separation

| Component | License | Notes |
| --- | --- | --- |
| **Anemll Forge source code & documentation** (SwiftUI iOS app, CoreAI ANE bridge/exporters, standalone Metal 4 NAX kernels, C++/ObjC++ hybrid runtime, scripts, and docs in this repository) | **[MIT License](LICENSE)** | Independently authored by ANEMLL contributors. |
| **Qwen4-35B-A3B base model & derived quantized weights** (`Qwen/Qwen4-35B-A3B`, ISTA-DASLab GSQ-RCO `IQ2_S` GGUF, Unsloth `IQ4_NL` Engram PLE & `Q4_K` MTP GGUFs, and CoreAI ANE `.aimodelc` exports derived from Qwen4 weights) | **Apache License 2.0** | Retain upstream Apache-2.0 licenses, notices, and redistribution terms; **not** relicensed under MIT. |
| **GGUF container & quantization format specifications** (`ggml`) | **MIT License** | Retain respective upstream copyright notices. |
