# Release 0.2.6: Multi-Precision GSQ-RCO Weights, Verified M5 Ultra/Max Decode Gains, Server Agent Reliability & Stability Fixes

27 December 2026 · Branch: [`qwen4-35B`](https://github.com/Anemll/anemll-forge/tree/qwen4-35B) · Weights: [`anemll/Qwen4-35B-A3B-CoreAI-ANE`](https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE) & [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)

Release **0.2.6** (GitHub intermediate source release on `qwen4-35B`) adds **native 3-bit & 4-bit ISTA-DASLab GSQ-RCO quantization support** with a curated one-click **Model Precision** picker on macOS, promotes **byte-exact `v0.2.6` GPU decode and prefill optimizations** verified across Apple M6, M5 Max, and 80-core M5 Ultra (`+5.4%` to `+8.0%` decode on M5 Ultra), integrates three community server PRs (`#44`, `#46`, `#47`), hardens OpenAI Server Mode for multi-turn coding agents (vision-aware KV prefix caching, in-`<think>` loop recovery, dynamic macOS resident/SLRU sizing, and fast non-APFS external SSD loading), and fixes three Xcode Organizer crashes.

---

## What Changed in `v0.2.6`

### 1. Multi-Precision GSQ-RCO Support & Curated macOS Weights Picker
- **Fast `Q6_K` 2-Stage Shortlist LM Head (`head1b`):** Extended the 1-bit Hadamard shortlist + exact rescore pipeline to `Q6_K` (`h1_dot_q6k_lane`, `h1_exact_all_q6k`, `h1_exact_q6k`, `h1_exact_t1_256_q6k` with 2-byte alignment-safe loads) so `GSQ-RCO IQ3_XXS`, `IQ3_S`, and `Q4_K_S` decode at full speed with no LM-head fallback penalty.
- **Native `IQ4_XS`, `Q3_K`, `Q2_K` MoE + INT8 NAX Prefill Kernels:** Added scalar MoE dequantizers across decode, grouped, NAX, packed, M3U, M1, and lowreg pipelines, plus `Q4_K` / `IQ4_XS` / `Q3_K` / `Q2_K` INT8 NAX prefill peak kernels.
- **Curated macOS Model Precision Picker (Weights Sheet):** Switch or download higher-precision ISTA-DASLab GSQ-RCO GGUFs in one click (6× parallel download, RAM residency badges, and per-tier `.q4state` prefix-cache isolation), reusing existing Engram PLE, MTP5, `small_weights.bin`, and CoreAI ANE bundles with **zero ANE recompilation**:
  - **Compact (`IQ2_S`)** — `2.75 bpw · 13.39 GB · 95.3% BF16` (default; 16–32 GB Macs & iOS)
  - **Balanced (`IQ3_XXS`)** — `3.25 bpw · 15.54 GB · 100.2% BF16` (recommended 32 GB+ Mac upgrade; 100% resident zero-copy)
  - **4-bit (`Q4_K_S`)** — `4.50 bpw · 20.92 GB · 100.6% BF16 · Q8_0 dense` (recommended 48 GB+ Macs)
- **Custom Target GGUF Override (`Q4H_MODEL_GGUF`, PR `#47`):** Supports pointing the engine at a custom target GGUF path (`~` expansion, clear missing-file error, non-BF16 `token_embd.weight` refusal at load, scattered-layout safety copy, and file-size/mtime-keyed prefix cache hashes).

### 2. Verified `v0.2.6` Metal 4 Decode & Prefill Optimizations
Validated with the fail-closed [`research/qwen4/v026_ab`](../research/qwen4/v026_ab/README.md) verification and A/B suite across **Apple M6**, **Apple M5 Max**, and **80-core Apple M5 Ultra (`#24`, `@Li-Lee`)**:
- **Resident NAX Max & Ultra Decode (`decode_opt`):** Promotes the 8 byte-exact decode kernel/scheduling switches (`Q4H_DEC_H1_FAST`, `Q4H_DEC_H1_SCAN256`, `Q4H_DEC_RTG_FAST`, `Q4H_DEC_SCHED_FAST`, `Q4H_DEC_EH_FAST`, `Q4H_DEC_SHEXP_FOLD=2` for `T=5..8` MMA only, `Q4H_DEC_MTP_MOE_FAST`, `Q4H_DEC_MOE_REG`) to default ON on both **M5 Max** and **M5 Ultra** (`+5.4%` to `+8.0%` across all 5 prompts on 80-core M5 Ultra, byte-exact).
- **Byte-Exact NAX Prefill Kernels:** Promotes `Q4H_PF_ROUTER_FAST=2` and `Q4H_PF_GDN_FAST=1` to default ON across resident NAX Macs including **M5 Ultra** (`192/192` exact logits, `+0.4%` to `+0.9%`); keeps `exact4` (`Q4H_PF_SHEXP_GATE_FAST=2`, `Q4H_PF_MHC_FAST=1`) scoped to 12-core **M6** only.
- **Opt-In Experimental Switches:** Keeps `Q4H_WIDE_SPREAD=0` (flat `+0.1–0.2%`), `Q4H_PF_LAST_TRIM=0` (opt-in `=3`), and `Q4H_CONTEXT_COPY=0` (opt-in `=1`, now defaulting to verified `>=12`-token matches via `Q4H_CONTEXT_COPY_SHORT_MATCH=0`). Third-party notices: [`V026_THIRD_PARTY_NOTICES.md`](../research/qwen4/m6_ane/V026_THIRD_PARTY_NOTICES.md).

### 3. OpenAI Server Mode, Agentic Reliability & Dynamic macOS Memory Sizing
- **Qwen4 Chat Template & Cut-Off Tool-Call Guard (PR `#44`):** Renders server prompts using Qwen4's native chat template, enforces `tool_choice: "none"` by omitting tool definitions from the prompt, and finishes truncated tool calls cleanly with `finish_reason: "length"` instead of emitting partial tool invocations.
- **Opt-In Sampling Parameters (PR `#46`):** Supports client `temperature`, `top_p`, `top_k`, and `seed` in OpenAI Server Mode when **Follow Client Temperature** is enabled in Settings (greedy decoding remains the default).
- **Vision-Aware Server KV Prefix Cache:** Tracks `SHA-256` image spans in cached prompt states with an 8-entry encoded-image LRU and rewinds `vision_spans` on restore so multi-turn screenshot conversations reuse cached KV state without re-encoding images or re-prefilling history.
- **In-`<think>` Loop Recovery:** Detects degenerate repetition inside `<think>` blocks and injects `\n</think>\n` once so both Server Mode and Chat/Agent Mode recover cleanly with a real answer instead of terminating on an empty turn.
- **Dynamic macOS Resident/KV/SLRU Sizing & Non-APFS SSD Warm-Up:** Computes resident eligibility dynamically against actual GGUF expert + dense + KV sizes (protecting 32 GB desktop Macs with 12 GiB OS headroom while unlocking larger quants on 48–512 GB Macs), replaces random `mmap` fault warm-up on external USB/exFAT volumes with sequential `4 MiB pread()` + `mincore` skip, and exposes live `all_experts_resident`, `mmap_direct_experts`, `experts_mib`, and `dense_mib` telemetry in `/health` and Settings.

### 4. Stability & Crash Fixes
- Fixed a process-exit static-destructor race (`q4h_free` vs global teardown), a server actor reentrancy / MoE route out-of-bounds crash under concurrent requests, and a read-past-EOF bounds bug on truncated/malformed inputs.
- Updated [`profile_mac_gpu.sh`](../research/qwen4/profile_mac_gpu.sh) to capture `v0.2.6` switch banners, add `code_edit` to the release card, and skip resident-only `40L`/`MTP` profile flags on non-resident SLRU runs.

---

## Known Limitations
- **M5 Ultra KV8 two-turn follow-up (`#25`):** Under investigation; `FP16` KV cache on M5 Ultra is unaffected.
- **TestFlight build:** This `v0.2.6` push is an intermediate GitHub source release on `qwen4-35B`; iOS physical-device verification and TestFlight upload will follow.

---

## Community Contributors (`v0.2.6`)
- **Matthias Nott (`@mnott`)** — PRs `#44` (Qwen4 chat template & tool-call cut-off guard), `#46` (server sampling), and `#47` (`Q4H_MODEL_GGUF` custom target GGUF).
- **`@Li-Lee`** (`#24`) — full 80-core M5 Ultra `v0.2.6` A/B pack verification and near-tie checker feedback.
- **`@jadsonlourenco`** (`#41`) — 16 GB Mac agentic testing, vision prefix-cache ideas, and profiler feedback.
