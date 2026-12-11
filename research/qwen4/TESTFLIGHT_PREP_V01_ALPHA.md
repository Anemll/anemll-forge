# Anemll Forge (`v0.1.0-alpha`) — TestFlight Submission & Review Prep

> **Purpose:** Copy-paste this document into ChatGPT to polish final TestFlight copy, App Store Connect metadata, Beta App Review notes, and tester instructions — or use the sections below directly.

---

## 1. App Identity & Technical Facts (Verified)

- **App Name:** Anemll Forge
- **Bundle ID:** `com.anemll.forge`
- **Target Version / Build:** `0.1.0` (Alpha Research Preview) / Build `1`
- **Minimum iOS:** iOS 27.0+ (tested on iOS 27.2 & iOS 27.3)
- **Supported Hardware (v0.1.x-alpha):** **iPhone 18 Pro / iPhone 18 Pro Max (Apple A20 Pro, `h19p`)** with at least **~32 GB free storage** (~28.4 GB model bundle + ~1.5 GB CoreAI compile cache). Non-A20 iPhones are explicitly gated in the UI with a clear hardware notice.
- **Model:** **Qwen4-35B-A3B** (56.4B total parameters: 35.9B sparse MoE backbone + 20.5B Engram PLE table), downloaded on-demand from public Hugging Face repo [`anemll/Qwen4-35B-A3B-CoreAI-ANE`](https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE) (no account or API key required).
- **Engine Architecture:** Standalone **Apple CoreAI (ANE Mode-2 INT8)** + **Metal 4.0 NAX GPU** + **8-lane NVMe SSD streaming** (zero `llama.cpp` / `ggml` runtime code).
  - **Decode (`T <= 6`):** 40/40 layers Shared Expert on ANE (parallel with GPU Routed MoE) + 6/30 GDN mixers on ANE (`46 ANE calls/cycle`) + Metal 4 NAX Routed MoE (`4,800 MiB` exact-slab SLRU cache) + `blk.40` adaptive MTP5 speculative drafter + 248K `Q5_K` verification head.
  - **Long-Context Prefill (`2K / 4K`):** 30/30 GDN layers streamed through Mode-2 INT8 `p128+p32` CoreAI ANE bundles (`1,050 ANE calls` at 4K) concurrently with Metal 4 NAX MoE/QSA and 8-lane async NVMe prefetch.
- **Privacy & Networking:**
  - **Zero** user accounts, sign-in, analytics, tracking, ads, or cloud inference.
  - Network access is used **solely** to download open-source model weights from `huggingface.co` (resumable 6× parallel HTTPS `Range` downloads). After download completes, all inference runs **100% offline on-device** (even in Airplane Mode).
- **Export Compliance:** `ITSAppUsesNonExemptEncryption = NO` (standard HTTPS for model downloads only).
- **Verified Benchmarks (iPhone 18 Pro / Pro Max, A20 Pro `h19p`):**
  - Decode (warm): `49–54 tok/s` C11 code, `64.6 tok/s` HTML5 Tetris, `42.6 tok/s` prose
  - 4K Prefill (`4,067 tok`): `575–753 tok/s` (`5.4–7.0 s`, exact passkey recall `FORGE-NAX-4096`)

---

## 2. Draft — Beta App Description (TestFlight / App Store Connect)

> *Prompt hint for ChatGPT: Tighten this to ~1,000–1,500 characters for TestFlight's "Beta App Description" field while keeping the Research Preview disclaimer and A20/storage requirements crystal clear.*

**Anemll Forge (`v0.1.x-alpha` Research Preview)** brings frontier-class **56.4B-parameter** hybrid AI inference (**Qwen4-35B-A3B**) completely on-device to iPhone 18 Pro and iPhone 18 Pro Max (Apple A20 Pro).

Built from the ground up on **Apple CoreAI (Apple Neural Engine)**, **Metal 4.0 NAX**, and **NVMe SSD streaming**, Anemll Forge runs a 35.9B Mixture-of-Experts model paired with a 20.5B Engram memory table inside mobile unified memory—100% locally, privately, and offline after a one-time weight download.

**Key Highlights:**
- **True 3-Engine Hybrid Execution:** Runs all 40 layers' Shared Experts and GDN mixers on the Apple Neural Engine concurrently with Metal 4.0 NAX Routed MoE and 8-lane NVMe SSD expert streaming.
- **Fast Speculative Decoding & Long-Context Prefill:** Multi-Token Prediction (MTP5) speculative decoding up to 50–65 tok/s and 2K/4K context prefill at 575–750+ tok/s.
- **Live Hardware Telemetry:** Real-time Decode tok/s, Prefill tok/s, ANE call counter, MTP5 tokens/cycle, RAM footprint, SLRU cache hit rate, and thermal state.
- **100% Private & Offline:** No login, no cloud API, no telemetry. After downloading the open-source model weights (~28.4 GB, resumable), everything executes locally on your iPhone.

**Alpha Requirements & Notices:**
- **Research Preview (`v0.1.x-alpha`):** Early preview for developers and researchers; download sizes and UI are actively evolving.
- **Hardware:** Requires **iPhone 18 Pro / 18 Pro Max (Apple A20 Pro, `h19p`)** and **~32 GB free storage** (~28.4 GB weights + CoreAI compile cache).
- **Attribution:** Source code is MIT-licensed by ANEMLL; model weights are derived from Qwen4-35B-A3B (Qwen / Alibaba Cloud, Apache-2.0), ISTA-DASLab GSQ-RCO quantization (Apache-2.0), and Unsloth Engram/MTP quantizations (Apache-2.0).

---

## 3. Draft — "What to Test" (TestFlight Tester Instructions)

> *App Store Connect TestFlight "What to Test" field (concise, actionable for external/internal beta testers).*

Welcome to the **Anemll Forge `v0.1.0-alpha` Research Preview** (Qwen4-35B-A3B on Apple A20 Pro)!

**Before You Start:**
- Requires **iPhone 18 Pro / 18 Pro Max (A20 Pro)** on iOS 27+ and **~32 GB free storage** on Wi-Fi.
- Keep the app open during the initial ~28.4 GB Hugging Face download (6× parallel, resumes automatically if paused or restarted).
- On first launch after download, CoreAI compiles the ANE binaries (~15–30 seconds for decode; first 2K/4K prefill compiles the prefill chunks once). Subsequent launches load in `< 3 seconds`.

**Please Test & Report Feedback On:**
1. **Clean Install & Weight Download:** Tap **Download Weights** → verify smooth 6× parallel progress, pause/resume behavior, and completion across all required components.
2. **First-Run CoreAI Compile:** Confirm the compile/loading card transitions cleanly to `Ready · ANE h19p` with green `ANE h19p 6L+40Sh` badge.
3. **Short Prompts & Speculative Decode:** Try the **C Ring** and **Tetris HTML** preset chips and free-form chat. Check decode speed (tok/s), MTP5 tokens/cycle, and output quality.
4. **2K & 4K Long-Context Prefill:** Tap **2K Prefill** and **4K Prefill** presets twice (cold + warm). Verify accurate passkey recall (`ANEMLL-H19P-2048` / `FORGE-NAX-4096`), Prefill tok/s, and ANE call counter climbing.
5. **Memory Budget & Reset:** Open the **RAM (`5.75G`)** pill to test adjusting the memory ceiling, and test **Reset** between long turns.
6. **Offline / Airplane Mode & Thermals:** After weights are downloaded and compiled, try running a prompt in Airplane Mode and note device warmth/thermal state (`nominal` / `fair` / `serious`) across repeated turns.
7. **CoreAI Cache Recovery (if triggered):** If an OS or TestFlight update ever surfaces an amber **"CoreAI ANE cache needs rebuild"** banner, tap **Clear & Rebuild** and confirm recovery without re-downloading weights.

---

## 4. Draft — Beta App Review Notes (For Apple Review Team)

> *Paste into App Store Connect → TestFlight → Beta App Review Information → Review Notes.*

- **No Login / No Account Required:** Anemll Forge does not have user accounts or cloud services.
- **Hardware Gate:** This `v0.1.0-alpha` research preview uses pre-compiled CoreAI ANE bundles targeting **Apple A20 / A20 Pro (`h19p`)** iPhones (iPhone 18 Pro / Pro Max). On earlier iPhone models, the app intentionally displays a clear hardware compatibility notice rather than crashing or downloading 28.4 GB of incompatible weights.
- **On-Demand Model Download (~28.4 GB):** On first launch on an A20 iPhone, the **Weights** screen prompts the user to download the open-source Qwen4-35B-A3B model files from Hugging Face (`https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE`). Downloads are user-initiated, resumable, and require ~32 GB of free device storage.
- **First-Run Compilation:** Immediately after download, Apple CoreAI compiles the ANE model bundles on-device (~15–30 seconds). Once ready, tap any preset chip (e.g., **Tetris HTML**, **2K Prefill**, **4K Prefill**) or enter a chat message to verify 100% offline on-device inference.
- **High-Memory Entitlements:** Uses `com.apple.developer.kernel.increased-memory-limit` and `com.apple.developer.kernel.extended-virtual-addressing` to map and cache active Mixture-of-Experts weights for a 56.4B-parameter local LLM.

---

## 5. Pre-Archive Xcode Checklist (Important Before Uploading to TestFlight!)

1. **CRITICAL — Remove Debug-Only Entitlement Before Distribution Archive:**
   - `AnemllForge.entitlements` currently includes `com.apple.developer.kernel.increased-debugging-memory-limit = true`.
   - **App Store Connect rejects `increased-debugging-memory-limit` on TestFlight/App Store uploads** (`ITMS-90046`). Keep ONLY:
     - `com.apple.developer.kernel.increased-memory-limit`
     - `com.apple.developer.kernel.extended-virtual-addressing`
   - *(Can be removed from `AnemllForge.entitlements`, or split into Debug vs Release entitlements files.)*
2. **Sync `Info.plist` Version & Build Strings with Xcode Project:**
   - `Info.plist` currently hardcodes `CFBundleShortVersionString = 1.0` and `CFBundleVersion = 1`, while `project.pbxproj` has `MARKETING_VERSION = 0.1.0` and `CURRENT_PROJECT_VERSION = 001`.
   - Recommended: set `Info.plist` to `$(MARKETING_VERSION)` and `$(CURRENT_PROJECT_VERSION)` and change `CURRENT_PROJECT_VERSION` from `001` to `1` (clean integer for App Store Connect).
3. **Verify Supported Orientations & iPad / Device Family:**
   - Currently `UISupportedInterfaceOrientations = [UIInterfaceOrientationPortrait]` (add Landscape Left/Right if you want landscape chat enabled on TestFlight—the UI already has `isLandscape` layout support!).
   - Confirm `TARGETED_DEVICE_FAMILY` is iPhone-only (`1`) if you only want iPhone 18 Pro / Pro Max on TestFlight right now.
4. **Verify Clean Release Archive:**
   - `0` compiler warnings, `LLAMA_GGML_SYMS = 0`, `COREAI_SYMS > 0`.
   - Opaque `1024×1024` `AppIcon` (`hasAlpha: no`) — already verified.
   - `ITSAppUsesNonExemptEncryption = NO` — already set in `Info.plist`.
   - Archive with `-derivedDataPath /Volumes/SSD4TB/...` (or Xcode Organizer) using Team `<YOUR_APPLE_DEV_TEAM_ID>` (`com.anemll.forge`).

---

## 6. Structured Test Matrix (Internal QA Sign-Off Before External Beta)

| # | Test Case | Expected Result | Pass? |
|---|---|---|---|
| 1 | Fresh install on A20 iPhone (empty container) | Launches to Weights prompt, shows `~28.4 GB` missing + free storage | [ ] |
| 2 | Non-A20 iPhone check (e.g. iPhone 17 Pro) | Clean A20 hardware gate message; Download disabled | [ ] |
| 3 | Tap **Download Weights** (Wi-Fi) | 6× parallel ANE files + 6× parallel Range streams; smooth speed & ETA | [ ] |
| 4 | Cancel / kill app mid-GGUF download & relaunch | Resumes cleanly from `.part.chunks.json` with zero lost progress | [ ] |
| 5 | First-run CoreAI compile after download finishes | Compiles in ~15–30s; green `ANE h19p 6L+40Sh` badge; `Ready` status | [ ] |
| 6 | Short decode (**C Ring**, **Tetris HTML**) | Smooth streaming (`~40–65 tok/s` warm), `MTP5 ~3.5–5.0`, `ANE` calls climbing | [ ] |
| 7 | **2K Prefill** (Run 1 cold + Run 2 warm) | Completes cleanly, recalls `ANEMLL-H19P-2048`, Prefill tok/s shown | [ ] |
| 8 | **4K Prefill** (Run 1 cold + Run 2 warm) | Completes cleanly (`575–753 tok/s`), recalls `FORGE-NAX-4096`, no crash | [ ] |
| 9 | Update install over existing build + run 2K/4K | Auto-heals stale CoreAI cache (or shows **Clear & Rebuild** banner) without crash | [ ] |
| 10 | Airplane Mode inference | Full decode + 2K/4K prefill work 100% offline | [ ] |
| 11 | RAM ceiling slider (`4.5G` → `5.75G`) + **Reset** | Clean unload/reload, RAM stays safely below Jetsam, no crash | [ ] |
| 12 | Background / lock screen & return | App resumes cleanly without stuck generating state | [ ] |

---

## 7. Prompt Wrapper (Paste Above Into ChatGPT)

```text
Using the technical brief above for my iOS TestFlight research preview app "Anemll Forge" (v0.1.0-alpha), please draft:
1. A crisp, polished TestFlight "Beta App Description" (under 1,500 chars)
2. A concise "What to Test" list for beta testers (under 1,500 chars)
3. Clear, reassuring "Beta App Review Notes" for Apple's reviewers (explaining the A20 hardware gate, 28.4 GB HF download, high-memory entitlements, and offline operation)
4. A short public announcement post for inviting TestFlight beta testers (with clear hardware/storage expectations and Research Preview framing).
Keep all technical claims strictly accurate to the numbers above—no hype or invented features.
```
