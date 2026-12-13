# Anemll Forge (`qwen4-35B`) — Release History

Release history for the **Qwen4-35B-A3B (56.4B total params w/ Engram)** iOS research preview on Apple A20 Pro (`h19p`, iOS 27+).

- **Branch:** `qwen4-35B` ([github.com/Anemll/anemll-forge/tree/qwen4-35B](https://github.com/Anemll/anemll-forge/tree/qwen4-35B))
- **Weights:** [huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE](https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE)
- **Public TestFlight Beta:** [testflight.apple.com/join/Z9vasyqk](https://testflight.apple.com/join/Z9vasyqk)

---

## v0.1.4 (Build 1) — 2026-12-13

December 13, 2026 · [Expert-cache pinning & zero-spin study](research/qwen4/ios_qwen4_verify/DUO_LOCK_SLAB.md)

- **Adaptive expert-cache pinning (`Pin hot experts in RAM`, live toggle in Engine Settings):** Prevents iOS XNU from compressing freshly seeded/hot MoE SLRU expert slabs during prefill and decode, eliminating multi-second decompression stalls (`+63.8%` cold decode on 18K 32K-Compact on Duo: `18.08 → 29.62 tok/s` at 6L ANE, and up to `~50 tok/s` mean on experimental 1L MTP11; `C11` warm decode `45.24 tok/s`).
  - Uses an SLRU-aware adaptive cap (`2,600 MiB` when SLRU `> 4.4 GiB` so the clean `MAP_SHARED` LM head never starves; `3,200 MiB` on `5.50 GB` / 32K presets) plus a proactive `1,150 MiB` `os_proc_available_memory()` headroom gate (`0` lock refusals).
  - Unconditionally unlocks (`q4h_m4_unlock_slab`) on app backgrounding, opening in-app Safari links, iOS memory warnings, cold-SLRU trimming, borrowed-scratch prefill, and engine teardown (verified live on Duo: `1,642 MiB` reclaimed in `43.7 ms`, clean 2nd 18K long prefill).
- **Zero-spin GPU waits (`Q4H_SPIN_US=0` default):** Cuts decode interrupt wakeups by `500–6,800×` (`~35K–183K → ~11–628`) and lowers the decode task energy counter by `8–62%` while maintaining or improving interactive decode speed (`32.72 / 45.24 tok/s` on C11).
- **3-step targeted CoreAI ANE cache recovery:** Retries transient ANE decode-layer setup failures without purging, then recompiles only the failing decode chunk(s), falling back to a full cache wipe only as a last resort (eliminates accidental `~120 s` full 10-chunk prefill recompiles).
- **GPU command-buffer site profiler & benchmark launcher overrides:** Opt-in `Q4H_PROFILE_SITES=1` reports per-stage prefill GPU busy time (`0` overhead when off); `benchmark.py` adds env/arg overrides for non-invasive sweeps.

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
