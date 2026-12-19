# Anemll Forge `v0.1.x-alpha` — Qwen4-35B-A3B (Research Preview)

> **Status: Research Preview (`v0.1.4-alpha`, branch `qwen4-35B`).**
> This release is an early engineering and research preview demonstrating on-device hybrid **Apple Neural Engine (CoreAI)** + **Metal 4 NAX** + **NVMe SSD streaming** inference for the 56.4B-parameter **Qwen4-35B-A3B** model on **Apple A19 Pro (`h18p`, iPhone 17 Pro / 17 Pro Max)**, **Apple A20 Pro (`h19p`, iPhone 18 Pro / Pro Max / Duo)**, and **Apple M6 (`h18g`)**. Interfaces, bundle layouts, and download sizes are under active iteration and may change between alpha builds.
>
> **Public TestFlight (iOS & macOS — Live Now):** https://testflight.apple.com/join/ThyEupev *(Supports iPhone 17 Pro / 17 Pro Max / 18 Pro / 18 Pro Max / Duo on **iOS 27.0+** and Apple Silicon Macs on **macOS 27.0+** using Universal `.aimodel` bundles.)*

## 0.1.3 development update

The [iOS guide](research/qwen4/ios_qwen4_verify/README.md) covers the new 32K chat presets and the separate eleven-draft benchmark. The [optimization log](research/qwen4/ios_qwen4_verify/OPTIMIZATIONS_SINCE_0.1.2.md) records changes to ANE scheduling, NAX kernels, the Accelerate tail, expert caching, draft verification, UI streaming and energy measurement. The architecture diagrams and benchmark tables below describe the original MTP5 path.

## Overview

| Fast On-Device Decode (`50–65 tok/s`) | 4K Prefill in Parallel (`753 tok/s`) |
| :---: | :---: |
| ![Qwen4-35B-A3B Fast On-Device Decode Overview](docs/images/qwen4_decode_simple.jpg) | ![4K Prefill Three Engines in Parallel Overview](docs/images/qwen4_prefill_simple.jpg) |

**Anemll Forge (`v0.1.x-alpha`)** runs **[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** — a 56.4B total-parameter hybrid architecture combining 35.9B sparse Mixture-of-Experts weights (40 layers × 256 routed experts, 30 Gated DeltaNet linear-recurrent mixers, 10 QSA sparse attention layers, and a Multi-Token Prediction drafter) with a 20.5B Engram n-gram (`PLE`) embedding table — completely locally on an iPhone with 12 GB unified memory and on Apple M6 Macs. The inference engine is a standalone **CoreAI ANE + Metal 4 NAX** implementation written in Swift, Objective-C++, and Metal.

To sustain high throughput without thermal throttling on mobile silicon, the engine splits work across all three hardware subsystems in parallel:

- **Decode & MTP5 Verifier (`T <= 6`, 40/40 layers on ANE — 46 ANE calls/cycle):** All 40 layers' Shared Experts (`shexp_all40_t6.aimodelc`, Mode-2 bonded INT8, `127 MB` wired) execute asynchronously on the Apple Neural Engine in parallel with Metal 4 GPU Routed MoE (`ShExp || GPU MoE`), alongside 6 resident `t6`-only INT8 GDN mixer layers (`L00–02`, `L16–18`). The remaining 24 GDN layers, 10 QSA attention layers, `blk.40` adaptive MTP5 drafter, and `248K` `Q5_K` verification head run on Metal 4 NAX with an exact-slab `4,800 MiB` ClassLRU expert cache backed by `F_NOCACHE` NVMe `pread`.
- **Long-Context Prefill (`T >= 1024`, 30/30 GDN layers on ANE):** A 3-engine zero-copy wavefront streams all 30 GDN layers through Mode-2 INT8 `p128+p32` CoreAI ANE bundles (`ane_h19p_m2_p128_int8`) concurrently with Metal 4 NAX MoE/QSA and 8-lane NVMe layer prefetch, handing post-prefill recurrent state directly into the decode slots with zero Jetsam memory pressure.
- **On-Device iOS Experience (`Anemll Forge`):** Targets Apple A20 (`h19p`) iPhones (non-A20 iPhones are gated with a clear hardware notice), downloads weights directly from Hugging Face ([`anemll/Qwen4-35B-A3B-CoreAI-ANE`](https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE)) using 6× parallel ANE file workers and 6× parallel resumable HTTP `Range` + `pwrite` streams, compiles and caches CoreAI ANE binaries on first launch, and displays live unfakeable ANE call telemetry.

## Hybrid ANE + Metal 4 GPU + NVMe SSD Architecture

![Anemll Forge v0.1-alpha: 56.4B Qwen4-35B-A3B Hybrid ANE + Metal 4 NAX GPU + NVMe SSD Architecture on iPhone 18 Pro](docs/images/anemll_forge_qwen4_35b_architecture.jpg)

Qwen4-35B-A3B has **56.4B total parameters** (`35.9B` sparse MoE backbone + `20.5B` Engram PLE table) — nearly **5× larger** than an iPhone 18 Pro's 12 GB unified memory (`~6.44 GB` effective iOS app Jetsam envelope). Anemll Forge solves both the **memory wall** and the **mobile thermal wall** by running **CoreAI ANE**, **Metal 4.0 NAX GPU**, and **8-lane NVMe SSD** concurrently as three specialized engines.

![Qwen4-35B-A3B Decode and MTP5 Verifier Workflow: Block-by-Block ANE vs Metal 4 GPU Split](docs/images/qwen4_verifier_block_by_block.jpg)

![4K Long-Context Prefill: 3-Engine Zero-Copy Wavefront ANE + Metal 4 GPU + NVMe](docs/images/qwen4_prefill_wavefront_detailed.jpg)

```text
+---------------------------------------------------------------------------------------------------+
|                           APPLE A20 PRO (h19p, 12 GB UMA, iOS 27.3)                               |
|             Standalone CoreAI ANE Mode-2 INT8 (mode0 = 0)  •  Metal 4.0 NAX + NVMe SSD              |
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

### Subsystem Split: Decode (`T <= 6`) vs. Long-Context Prefill (`T >= 1024`)

| Pipeline Stage | CoreAI ANE (`Mode-2 INT8`) | Metal 4.0 NAX GPU | NVMe SSD / Memory Strategy |
| --- | --- | --- | --- |
| **Token Embed + 20.5B Engram PLE** | — | `L00` PLE projections, `L01` norm/conv/gate | Clean `MAP_SHARED` `mmap` gather (`11.52 GB` `IQ4_NL`, zero dirty RAM) |
| **30× GDN Linear-Recurrent Mixers** | **Decode:** `6/30L` resident `t6` (`L00–02, L16–18`)<br>**Prefill:** **`30/30L`** streamed `p128+p32` chunks | **Decode:** `24/30L` fused `simdgroup MMA`<br>**Prefill:** `mHC` + zero-copy state handoff | Per-chunk ANE stream load/release in prefill (zero memory spike) |
| **10× QSA Sparse Attention** | — | **`10/10L`** KV cache + NAX `M=16` FlashAttention-2 | Dense projections clean-mapped from GGUF (`MAP_SHARED`) |
| **40× Shared Expert (`ShExp`)** | **Decode:** **`40/40L`** (`shexp_all40_t6`, `127 MB`) **parallel with GPU MoE** | **Prefill:** `40/40L` NAX GEMM fused with MoE | Single compact Mode-2 INT8 bundle covers all 40 layers in decode |
| **40× Routed MoE (`256` experts, top-8)** | — | **`40/40L`** `IQ2_S` (`grp4` decode / 32-tok NAX prefill) | **Decode:** `4,800 MiB` SLRU (`95–97%` hit) + 8-lane `F_NOCACHE` miss `pread`<br>**Prefill:** 8-lane async 2-buffer ping-pong (`10 GB`, `io = 0 ms` stall) |
| **Speculative Drafter (`blk.40` MTP5)** | — | **`100%`** `T=1` adaptive 1–5 tok draft + `73K Q4_0` SoA head (`~0.8 ms`) | Dedicated `216 MiB` (`128`-slot `Q4_K`) SLRU + HIT-expert overlap behind `pread` |
| **Verification LM Head (`248K` vocab)** | — | **`100%`** `Q5_K` (`q4_mma_q5_K`, `6.1 ms/cyc`) + 2-stage argmax | Clean `MAP_SHARED` `mmap` (zero dirty RAM) |

### NVMe SSD Streaming & ANEMLL Dedup-MoE Algorithm

| 4K Prefill: ANEMLL Dedup-MoE (`0 ms` SSD Stall) | Decode: Exact-Slab Cache (`95–97%` Hit) |
| :---: | :---: |
| ![Prefill Load Once Reuse Across Tokens ANEMLL Dedup-MoE](docs/images/qwen4_ssd_prefill_simple.jpg) | ![Decode Keep Experts Hot Exact-Slab Cache Batch-Pinned Dedup](docs/images/qwen4_ssd_decode_simple.jpg) |

![NVMe SSD Streaming and ANEMLL Dedup-MoE Algorithm Detailed Architecture](docs/images/qwen4_ssd_dedup_moe_detailed.jpg)

- **ANEMLL Dedup-MoE** (first introduced in [`Anemll/anemll-flash-llama.cpp`](https://github.com/Anemll/anemll-flash-llama.cpp) — see [*Flash-MoE Layer-Major Dedup (SSD-streamed)*](https://github.com/Anemll/anemll-flash-llama.cpp/blob/master/docs/flashmoe-layer-major-dedup-single-sidecar.md) and commits [`c7fcbb3`](https://github.com/Anemll/anemll-flash-llama.cpp/commit/c7fcbb3) / [`eee53e2`](https://github.com/Anemll/anemll-flash-llama.cpp/commit/eee53e2)): runs prefill layer-major in a single pass across the full 2K/4K prompt, bucket-sorting all `T × 8` token-expert assignments so each unique routed expert is streamed from NVMe **at most once per layer** (`~250 MB/layer`, `10.0 GB` total) and reused across batched 32-token Metal 4 NAX GEMMs; during `T <= 6` MTP5 decode, deduplicates and pins all batch experts (`pinned[e] = pin_gen`) to prevent redundant reads or self-eviction.
- **NVMe SSD Streaming Hierarchy:** Combines an exact-slab `4,800 MiB` 8-class ClassLRU/SLRU cache (`95–97%` warm hit rate, `8`-lane `F_NOCACHE` miss `pread`), a dedicated `216 MiB` `blk.40` MTP5 `Q4_K` pool, zero-spike **borrowed-SLRU** ping-pong prefill staging (`2 × 330 MiB = 660 MiB` total, `0 ms` I/O stall, reclaimed via `MADV_FREE_REUSABLE`), and clean `MAP_SHARED` `mmap` (`0 MB` dirty RAM) for the `11.52 GB` Engram PLE table and `248K` LM head.

## Verified Performance (iPhone 18 Pro / A20 Pro `h19p`, iOS 27.3)

Measured on physical **iPhone-A20-Pro** (`iPhone19,4`, A20 Pro `h19p`, `4,800 MiB` SLRU, `6L t6 GDN + 40L ANE ShExp` = `46 ANE calls/cyc`, `COREAI_SYMS=82`, all bundles audited `aneBondedCompileMode=2`):

| Workload | Cold / Warm Speed | Cycle / Telemetry Notes |
| --- | ---: | --- |
| **C11 Code (`n=128`)** | **43.08 / 54.06 tok/s** | `70.6 ms` median cycle, `SLRU=96.5%`, `avail=1,036 MB`, exact tokens |
| **C11 Code (`n=256`)** | **42.96 / 49.52 tok/s** | `76.5 ms` median cycle, `SLRU=95.0%`, `3.84 tok/cyc` MTP5 |
| **Tetris HTML5 (`n=256`)** | **54.52 / 64.64 tok/s** | `77.4 ms/cyc`, `87.7%` MTP5 accept (`5.06 tok/cyc`), exact HTML5 |
| **Technical Prose (`n=128`)** | **34.17 / 42.57 tok/s** | `71.0 ms/cyc`, `SLRU=96.9%`, `HeadWall=6.1 ms` |
| **4K Prefill (`4,067 tok`)** | **752.93 / 683.28 tok/s** | `5.40 s`, `1,050` ANE calls, exact `FORGE-NAX-4096` passkey recall |

See [`research/qwen4/ANE_GPU_SPLIT_ARCHITECTURE.md`](research/qwen4/ANE_GPU_SPLIT_ARCHITECTURE.md) and [`research/qwen4/PROVENANCE_AND_AUDIT.md`](research/qwen4/PROVENANCE_AND_AUDIT.md) for architecture diagrams, memory audits, and full benchmark logs.

## Quick Start (iOS — `Anemll Forge`)

1. **Requirements:** iPhone with **Apple A20 / A20 Pro (`h19p`)** running iOS 27.3+, Xcode 27 beta (CoreAI SDK), and ~30 GB free device storage.
2. **Build & Run:** Open [`research/qwen4/ios_qwen4_verify/AnemllForge.xcodeproj`](research/qwen4/ios_qwen4_verify/AnemllForge.xcodeproj) in Xcode, select scheme **`AnemllForge`**, configure your Apple Developer Team under **Signing & Capabilities** (high-memory entitlements `increased-memory-limit` and `extended-virtual-addressing` are pre-configured in `AnemllForge.entitlements`), and run on device.
3. **Download & First-Run Compile:** Launch **Anemll Forge**, tap **Download Weights** to fetch the model bundle from [`anemll/Qwen4-35B-A3B-CoreAI-ANE`](https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE) (~28.4 GB, resumable 6× parallel), and keep the app open for ~15–30 seconds during first-time CoreAI ANE compilation (subsequent launches take `< 3 s`).
4. **Before Uninstalling:** Open **Weights** inside the app and tap **`Wipe All Weights & CoreAI Cache (Before Uninstall)`** so CoreAI's compiled `AIModelCache` (~1–2 GB) and weights (~28.4 GB) are immediately reclaimed by iOS before deleting the app.

## Known Alpha (`v0.1.x`) Limitations

- **iPhone Hardware Scope:** Currently gated to Apple A20 (`h19p`) iPhones because the shipped CoreAI ANE bundles are compiled for `h19p` Mode-2 bonded execution.
- **Download Footprint (~28.4 GB):** Includes the `11.52 GB` `IQ4_NL` Engram PLE table, `13.39 GB` `IQ2_S` routed MoE backbone, `1.58 GB` `Q4_K` MTP5 drafter, and `1.89 GB` CoreAI ANE + meta weights. Future `0.2.x` work will slim this toward ~20–21 GB by extracting `small_weights` directly from the GGUF and testing `IQ2_S` Engram / MTP5 quantizations.
- **Research Preview Stability:** Thermal throttling under prolonged back-to-back 4K prefills and occasional iOS background memory pressure remain active areas of tuning.

## Acknowledgements & Upstream Work

Anemll Forge `v0.1.x-alpha` builds on prior ANEMLL research and the open-source projects, models, quantizations, and kernel implementations of the following teams and contributors:

- **GGML / `llama.cpp` — [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp):** Foundational open-source LLM inference ecosystem (MIT). Our original Flash-MoE / SSD-streamed MoE and Layer-Major Dedup work was built and validated on `llama.cpp` (`Anemll/anemll-flash-llama.cpp`), and our standalone Metal 4 runtime relies directly on the GGUF container specification, `IQ2_S` / `IQ4_NL` / `Q4_K` / `Q5_K` / `Q4_0` quantization formats, and Metal dequantization & matrix-kernel design patterns influenced by `llama.cpp` and `ggml`.
- **Prior ANEMLL Projects — [`Anemll/anemll-flash-llama.cpp`](https://github.com/Anemll/anemll-flash-llama.cpp), [`Anemll/anemll`](https://github.com/Anemll/anemll), & [`Anemll/anemll-forge`](https://github.com/Anemll/anemll-forge):** Prior ANEMLL Flash-MoE NVMe SSD streaming, Layer-Major Dedup-MoE, ClassLRU/SLRU expert caching, CoreAI/ANE conversion workflows, and hybrid ANE + GPU execution research.
- **Qwen Team (Alibaba Cloud) — [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B):** Base 56.4B hybrid Gated DeltaNet + QSA Sparse Attention + MoE + Engram PLE + Multi-Token Prediction (MTP) architecture and weights (Apache-2.0).
- **ISTA-DASLab — [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF):** High-accuracy 2.75 bpw GSQ-RCO mixed-precision `IQ2_S` quantization (`Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf`, commit `5ad37d06`), enabling strong coding and reasoning fidelity at sub-3-bit size (Apache-2.0).
- **Unsloth — [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF):**
  - `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` (`11.52 GB`, `11,520,258,240` bytes): `IQ4_NL` quantization of the 20.5B Engram (`PLE`) n-gram table, clean-`mmap` streamed on iPhone and Mac.
  - `mtp-Qwen4-35B-A3B-Q4_K.gguf` (`1.58 GB`, `1,578,429,920` bytes, Dec 7 standalone release, commit `252c8a4e`): `blk.40` Multi-Token Prediction (`MTP5`) speculative drafter — used directly for the `Q4_K` Metal 4 drafter MoE pool (`216 MiB` SLRU) and as the precision source for the matched `blk.40` dense/mHC/router/QSA/ShExp weights in `small_weights.bin` (Apache-2.0).
- **Salvatore Sanfilippo (`antirez`) — [`antirez/ds4`](https://github.com/antirez/ds4) & [`antirez/qwen4-35b-a3b-gguf`](https://huggingface.co/antirez/qwen4-35b-a3b-gguf):** Reference Qwen4-35B-A3B model details (`ds4`) and BF16/Q4_K reference checkpoint (`8afcea34`) used for numerical parity verification.
- **Apple CoreAI & Metal 4:** This is an independent ANEMLL research project; no endorsement by Apple, Qwen, Alibaba Cloud, ISTA-DASLab, Unsloth, or any upstream author is claimed.

## License & Third-Party License Separation

| Component | License | Notes |
| --- | --- | --- |
| **Anemll Forge source code & documentation** (SwiftUI app, CoreAI ANE bridge/exporters, standalone Metal 4 NAX kernels, C++/ObjC++ hybrid runtime, scripts, and docs in this repository) | **[MIT License](LICENSE)** | Independently authored by ANEMLL contributors. |
| **Qwen4-35B-A3B base model & derived quantized weights** (`Qwen/Qwen4-35B-A3B`, ISTA-DASLab GSQ-RCO `IQ2_S` GGUF, Unsloth `IQ4_NL` Engram PLE & `Q4_K` MTP GGUFs, and CoreAI ANE `.aimodelc` exports derived from Qwen4 weights) | **Apache License 2.0** | Retain upstream Apache-2.0 licenses, notices, and redistribution terms; **not** relicensed under MIT. |
| **GGUF container & quantization format references** (`ggml` / `antirez/ds4`) | **MIT License** | Retain respective upstream copyright notices. |
