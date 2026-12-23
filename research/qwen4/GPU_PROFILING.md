# ANEMLL Forge — Apple Silicon Mac GPU Profiling & Submission Guide

This document explains how a **human user or an AI coding agent** can run the standardized Qwen4-35B-A3B GPU benchmark & kernel-stage profiler on any Apple Silicon Mac (M5 Ultra, M5 Max, M5, M6, M3 Ultra, M1 Max, etc.) and submit clean, privacy-sanitized results to `Anemll/anemll-forge`.

Script: [`research/qwen4/profile_mac_gpu.sh`](profile_mac_gpu.sh)

---

## 1. Quickstart (1 Command)

### Option A — Build from `qwen4-35B` (`v0.2.5+` cache-safe `-no_cache_mutations`) and run full profile (~8–12 min with thermal rests)
```bash
git checkout qwen4-35B && git pull
./research/qwen4/profile_mac_gpu.sh --build --qsa-rep
```
*(Note: `-no_cache_mutations` cache-safe protection and fail-closed provenance checks are included in `qwen4-35B` `v0.2.5+` and `qwen4-2025-benchmarks`; older pre-`v0.2.5` checkouts lack this guard.)*

### Option B — Reuse a verified cache-safe `AnemllForgeMac.app` build
```bash
./research/qwen4/profile_mac_gpu.sh --app /path/to/AnemllForgeMac.app --verified-commit <sha> --verified-sha256 <hex>
```
*(No silent `/Applications` fallback: `--app` must include `-no_cache_mutations` protection and match either a sibling `build_meta.json`, embedded `Info.plist` `AnemllBuildCommit`+`AnemllBuildBinSHA256`, or explicit `--verified-commit` + `--verified-sha256`.)*

### Option C — Standardized Release Speed Card (no kernel profiling; `c11`/`tetris`/`prose`/`math` + `4K`/`16K`/`32K`/`64K` FP16 & KV8)
```bash
./research/qwen4/profile_mac_gpu.sh --build --release
```
*(Emits a copy-pasteable `RELEASE_CARD.md` table + `SUMMARY.md` + `profile_results.json` using exact default release settings and standardized `32K` / `64K` `-max_ctx 65536` runs. Add `--submit` to open a GitHub issue directly.)*

### Option D — Fast ~2-minute smoke profile (skips 64K, prose/tetris, shorter cooldown)
```bash
./research/qwen4/profile_mac_gpu.sh --build --quick
```

### Key CLI Flags
| Flag | Default | Purpose |
|---|---|---|
| `--build` | off | Builds Release `AnemllForgeMac.app` via `xcodebuild` (no signing needed) before profiling |
| `--app <path>` | required unless `--build` | Path to verified cache-safe `AnemllForgeMac.app` or binary (requires `build_meta.json`, embedded `Info.plist` commit+sha256, or `--verified-commit` + `--verified-sha256`) |
| `--weights-dir <dir>` | auto | Model weights directory (sets `ANEMLL_FORGE_DATA_DIR`; auto-detects sandboxed custom weights path if unset) |
| `--out <dir>` | `./forge_profile_<chip>_<ts>` | Directory for raw logs, `SUMMARY.md`, and `profile_results.json` |
| `--cool <sec>` | `45` | Cooldown rest between runs to avoid thermal throttling (use `60` on laptops, `0` for quick tests) |
| `--quick` | off | Fast ~2 min run (`c11`, `prefill4k`, `prefill16k`, plus GPU stage profiles; sets `--cool 10 --no-64k`) |
| `--release` | off | Standardized Release Speed Card mode: clean uninstrumented decode (`c11`, `tetris`, `prose`, `math`) + prefill (`4K`, `16K`, `32K`, `64K` w/ `-max_ctx 65536`) in FP16 & KV8 + `PASSKEY` + `RELEASE_CARD.md` (skips Phase 3 kernel profiling) |
| `--no-64k` | off | Skips 64K prefill tests (auto-enabled on Macs with `< 48 GB` RAM) |
| `--kv-only <fmt>` | auto (`fp16`+`kv8` on `>= 24 GB`, `kv8` on `<= 16 GB`) | Restrict Phase 1/2 to `fp16` or `kv8` |
| `--moe-cache <MiB>` | auto (`24000` `>= 48 GB`, `16000` `24–32 GB`, `6144` `16 GB`, `1792` `8 GB`) | Override MoE SLRU/resident cache budget (e.g., `--moe-cache 4096` on busy 16 GB Macs) |
| `--mtp <n>` | auto (`7` on `>= 24 GB`, `5` on `<= 16 GB`) | Primary MTP speculative draft depth |
| `--qsa-rep` | off | Adds 5× repeat micro-profiles at 64K (`Q4H_QSA_REP=1/2/4`: index scores, block select, sparse attend) |
| `--ultra-ab` | off | Appends Phase 4: standalone GPU microbench, alternating decode A/B (`NSG`, `M6_LAYOUT`, `VROW`, margins), `SPLIT_COMMIT` interval trace, and prefill A/B |
| `--ultra-ab-only` | off | Runs **only** Phase 4 (skips Phases 1–3 clean decode/prefill sweeps & 40L/MTP stage breakdown; use for targeted kernel A/B retests) |
| `--ab-rounds <n>` | `3` | Alternating rounds for Phase 4 decode A/B (`1` when `--quick` is set) |
| `--powermetrics` | off | With `--ultra-ab*`: samples GPU clock MHz via `sudo powermetrics --samplers gpu_power` (requires interactive `sudo` or NOPASSWD) |
| `--submit` | off | Submits `SUMMARY.md` as a GitHub issue via `gh` (or copies to clipboard + prints issue URL) |
| `--dry-run` | off | Prints every command without executing |

---

## 2. Prerequisites & Measurement Hygiene

1. **Model weights installed:** Run `AnemllForgeMac.app` once (or have the Qwen4-35B-A3B `IQ2_S` GGUF + Engram weights already downloaded in the app's standard model folder).
2. **Power & Thermals:**
   - Plug into full AC power (100 W+ on laptops; Mac Studio is always AC).
   - Verify Low Power Mode is off (`pmset -g | grep lowpowermode`).
   - Close heavy GPU apps (games, video renders, other local LLM servers).
   - Keep `--cool 45` (or `--cool 60` on MacBooks) for published numbers — back-to-back runs without cooldown can drop both Forge and Splash by up to 35% even while macOS reports `thermal=nominal`.
3. **Commit provenance:** Prefer running on a clean checkout of `qwen4-35B` (`v0.2.5+`) or `qwen4-2025-benchmarks` (`git rev-parse --short HEAD` and binary SHA-256 are recorded automatically in the report).
4. **Custom / external weights directories (important with `--build`):**
   - The signed macOS app stores custom weights folders (e.g. `/Volumes/Models/forge-weights`) inside the App Sandbox container plist (`~/Library/Containers/com.anemll.forge/Data/Library/Preferences/com.anemll.forge.plist`).
   - `--build` compiles an **unsandboxed** binary (`CODE_SIGNING_ALLOWED=NO`). `profile_mac_gpu.sh` automatically checks the sandbox container plist and exports `ANEMLL_FORGE_DATA_DIR`, or you can pass `--weights-dir /path/to/forge-weights` (or `ANEMLL_FORGE_DATA_DIR=...`) explicitly.
   - If your weights live on an external SSD and the Mac just rebooted, mount the volume first (`diskutil list` / `diskutil mount <disk>`).
5. **Running over remote SSH:**
   - **Active GUI session required:** `AnemllForgeMac` is an AppKit GUI app (`NSApplicationMain`). Make sure a user is logged into the macOS desktop (`who | grep console`); launching over SSH before desktop login can hang silently on WindowServer (`ClientCallsAuxiliary: Connection interrupted`).
   - **`--powermetrics` over SSH:** `sudo powermetrics` needs an interactive TTY (`ssh -t` or a local Terminal) or a `NOPASSWD` sudoers entry for `/usr/bin/powermetrics`. Over non-interactive SSH without passwordless `sudo`, `--powermetrics` logs a warning and skips GPU clock sampling while the rest of Phase 4 runs normally.
6. **Choosing generic vs `--ultra-ab-only` vs `--ultra-ab`:**
   - **Generic (default):** Phases 1–3 — full baseline decode (`fp16`/`kv8`, `MTP5`/`MTP7`), prefill (`4K`/`16K`/`64K`), and 40L/MTP stage profiles.
   - **`--ultra-ab-only`:** Phase 4 only — skips Phases 1–3; runs standalone GPU microbench, alternating decode kernel/margin A/B, `SPLIT_COMMIT` interval trace, and prefill A/B. *(Note: Phase 4e `Q4H_I8_PREFILL` variants only affect NAX GPUs M5/M6+; on M1–M4 `NAX=0` they run the same FP16 prefill path.)*
   - **`--ultra-ab`:** Runs all Phases 1–4 in one report.

---

## 3. What the Script Measures (3 Isolated Phases)

Clean speed measurements (Phases 1 & 2) are strictly separated from instrumented GPU stage timings (Phase 3) so profiler barriers never distort tok/s numbers.

| Phase | Cases | Env / Settings | What It Captures |
|---|---|---|---|
| **Phase 1 — Clean Decode** | `c11`, `tetris`, `prose` (`n_gen=256`, `runs=2`) | Both `fp16` and `kv8`, plus `MTP=5` vs `MTP=7` on `c11` | Warm decode tok/s, `med_cyc`, `committed tok/cyc`, acceptance %, `pos_acc`, `MTP ms/cyc`, RAM/compressed/wired |
| **Phase 2 — Clean Prefill** | `prefill4k`, `prefill16k`, `prefill32k`, `prefill64k` (`n_gen=64`, `runs=2`) | Default `Q4H_I8_PREFILL` (`7`) vs `Q4H_I8_PREFILL=15`; `fp16` & `kv8` at `32K` (`-max_ctx 40960`) & `64K` (`-max_ctx 65536`) | Warm prefill tok/s & ms, post-prefill decode tok/s, needle-in-a-haystack `PASSKEY PASS/MISSING`, output hash |
| **Phase 3a — GPU Busy/Idle** | `c11` (`fp16`, `runs=1`) | `Q4H_PROFILE_SITES=1 Q4H_PROFILE_CYCLES=1` | Per-cycle wall vs GPU busy ms, inter-command-buffer idle gaps, `verify ms by rows` (`T=2..8`) |
| **Phase 3b — 40L + MTP Stages** | `c11` (`fp16`, `runs=1`) | `Q4H_PROFILE_40L=1 Q4H_PROFILE_MTP=1` | Exact GPU ms per stage across all 40 layers grouped `by_T` (`prefix`, `gdn_mm`, `gdn_rec`, `qsa_mm`, `qsa_att`, `comb_hc`, `router`, `shexp`, `moe_gu`, `moe_dn`) + 1-step `blk.40` MTP drafter µs (`eh_proj`..`head+q40+am`) |
| **Phase 3c — 4K Prefill Stages** | `prefill4k` (`fp16`, `n_gen=1`) | `Q4H_PROFILE_PF=1 Q4H_PROFILE_SITES=1` (default & `I8=15`) | All 15 Layer-0 (GDN) & Layer-3 (QSA) exact GPU stage ms, `GDN x30` vs `QSA x10` total ms, GPU idle gaps |
| **Phase 3d — 64K Split (+QSA)** | `prefill64k` (`fp16`, `n_gen=1`) | `Q4H_I8_PREFILL=15 Q4H_PROFILE_SITES=1` (+ optional `--qsa-rep`) | 64K `GDN x30` vs `QSA x10` ms, idle gaps, and (with `--qsa-rep`) 5× repeat cost of QSA index scores, block select, and sparse attend |

---

## 4. Output Files & Privacy Guarantees

Every run writes a self-contained directory `forge_profile_<chip>_<timestamp>/`:

- **`profile_results.json`** (`schema_version: 1`, ~8–15 KB) — structured JSON ready for automated parsing, diffing, or upload.
- **`SUMMARY.md`** — human-readable Markdown tables, startup NAX banner, GPU stage blocks, **plus** a collapsible `<details>` block containing the full `profile_results.json`.
- **`p1_*.log`, `p2_*.log`, `p3_*.log`** — raw per-run logs (keep locally; you only need to share `profile_results.json` or `SUMMARY.md`).

### Privacy Sanitization
Both `profile_results.json` and `SUMMARY.md` automatically:
- Replace `$HOME` and any `/Users/<username>` paths with `~`.
- Omit hostnames, usernames, IP addresses, serial numbers, and local binary paths.

### `profile_results.json` Schema (`schema_version: 1`)
```json
{
  "schema_version": 1,
  "timestamp_utc": "2026-12-22T18:00:00Z",
  "system": {
    "chip_brand": "Apple M5 Ultra",
    "gpu_model": "Apple M5 Ultra",
    "gpu_cores": 80,
    "metal_support": "Metal 4",
    "ram_gb": 256,
    "os_version": "27.3",
    "os_build": "26C5047e",
    "power_mode": "..."
  },
  "build": {
    "git_sha": "3a81958",
    "git_branch": "qwen4-35B",
    "git_dirty": 0,
    "moe_cache_mib": 24000,
    "mtp_depth": 7,
    "nax_enabled": true,
    "startup_banner": ["..."]
  },
  "decode": [
    {
      "case": "c11_fp16_mtp7",
      "prompt": "c11",
      "kv_fmt": "fp16",
      "mtp": 7,
      "tag": "RUN2_WARM",
      "decode_tok_s": 310.5,
      "med_cyc_ms": 13.2,
      "committed_tok_per_cyc": 4.10,
      "accept_pct": 68.5,
      "mtp_ms_per_cyc": 3.4,
      "pos_acc": [0.85, 0.72, 0.58, 0.44, 0.31],
      "thermal": "nominal"
    }
  ],
  "prefill": [
    {
      "case": "prefill64k_fp16_i8_15",
      "kv_fmt": "fp16",
      "i8_prefill": 15,
      "prompt_tokens": 64320,
      "prefill_ms": 5900.0,
      "prefill_tok_s": 10901.7,
      "post_prefill_decode_tok_s": 240.0,
      "passkey": "PASS",
      "split_ms": { "gpu_l": 5720.0, "head": 20.0, "mtp_cu": 145.0 },
      "thermal": "nominal"
    }
  ],
  "gpu_profiles": {
    "decode_sites": { "cycles_20x": [], "verify_ms_by_rows": {} },
    "decode_40l_ms": { "by_T": {}, "samples": [] },
    "mtp_1step_us": { "stages": {}, "total_us": 0.0, "total_7x_ms": 0.0 },
    "prefill_4k": { "default": {}, "i8_15": {} },
    "prefill_64k_sites_i8_15": {},
    "qsa_repeat_64k": {}
  }
}
```

---

## 5. How to Submit Results

Pick whichever channel is easiest — **`SUMMARY.md` already embeds `profile_results.json`**, so sharing `SUMMARY.md` or `profile_results.json` gives maintainers everything needed.

1. **GitHub Issue (Recommended — public & searchable):**
   - Automatic via `gh` CLI:
     ```bash
     ./research/qwen4/profile_mac_gpu.sh --build --qsa-rep --submit
     ```
     Or submit an existing run:
     ```bash
     gh issue create -R Anemll/anemll-forge \
       --title "GPU Profile: $(sysctl -n machdep.cpu.brand_string) @ $(git rev-parse --short HEAD)" \
       --body-file ./forge_profile_*/SUMMARY.md
     ```
   - Manual via browser: open [New Issue on `Anemll/anemll-forge`](https://github.com/Anemll/anemll-forge/issues/new) and paste `SUMMARY.md` (or attach `profile_results.json`).

2. **GitHub Gist (Fastest for X / Discord replies):**
   ```bash
   gh gist create ./forge_profile_*/SUMMARY.md ./forge_profile_*/profile_results.json
   ```
   Reply with the resulting Gist URL.

3. **Pull Request (For permanent hardware archive):**
   Copy `profile_results.json` to:
   ```text
   results/profiles/<chip_slug>_<gpu_cores>c_<ram_gb>gb_<git_sha>.json
   ```
   and open a PR against `qwen4-35B`.

4. **Email / DM:**
   Attach `profile_results.json` (and optionally `SUMMARY.md`) directly.

---

## 6. Agent Runbook (Instructions for Autonomous AI Agents)

If you are an AI agent asked to profile ANEMLL Forge on a user's Mac and submit or analyze the results, follow these exact steps:

1. **Verify checkout, desktop session, weights & hardware:**
   ```bash
   git fetch origin qwen4-35B && git checkout qwen4-35B && git pull --ff-only
   sysctl -n machdep.cpu.brand_string hw.memsize
   system_profiler SPDisplaysDataType | grep -E "Chipset Model|Total Number of Cores|Metal Support"
   pmset -g | grep -E "lowpowermode|powermode"
   who | grep console || echo "WARN: no GUI desktop session logged in"
   ```
   - Warn the user if `lowpowermode` is `1` or if running on battery power.
   - If running over SSH and weights are on an external volume, verify the volume is mounted (`ls /Volumes`) and pass `--weights-dir <path>` (or rely on `profile_mac_gpu.sh`'s sandbox-plist auto-detection).
   - Note that `SUMMARY.md` automatically compacts embedded JSON if it would exceed GitHub's 65,536-character issue limit, while `profile_results.json` on disk always stays full and untruncated.
2. **Run the profiler (non-interactive):**
   - For a full profile on `>= 48 GB` Macs (e.g., M5 Max / M5 Ultra):
     ```bash
     ./research/qwen4/profile_mac_gpu.sh --build --qsa-rep --out /tmp/forge_profile_out
     ```
   - For a quick verification (`< 3 min`) or `32 GB` Macs:
     ```bash
     ./research/qwen4/profile_mac_gpu.sh --build --quick --out /tmp/forge_profile_out
     ```
3. **Validate the output before submitting:**
   ```bash
   python3 -c '
   import json, sys
   d = json.load(open("/tmp/forge_profile_out/profile_results.json"))
   assert d["schema_version"] == 1
   assert d["build"]["nax_enabled"] in (True, False)
   bad_pk = [p["case"] for p in d["prefill"] if p.get("passkey") not in (None, "PASS")]
   print("Chip:", d["system"]["chip_brand"], "| GPU cores:", d["system"]["gpu_cores"], "| NAX:", d["build"]["nax_enabled"])
   print("Decode cases:", len(d["decode"]), "| Prefill cases:", len(d["prefill"]), "| Passkey failures:", bad_pk)
   print("40L T buckets:", list(d["gpu_profiles"].get("decode_40l_ms", {}).get("by_T", {}).keys()))
   print("MTP 1-step us:", d["gpu_profiles"].get("mtp_1step_us", {}).get("total_us"))
   if bad_pk: sys.exit(1)
   '
   ! grep -q "/Users/" /tmp/forge_profile_out/profile_results.json /tmp/forge_profile_out/SUMMARY.md
   ```
   - Confirm `nax_enabled` is `True` on M5/M6-class GPUs and `startup_banner` has no `Metal 4 NAX dense compile failed` warnings.
   - Confirm every Phase 2 prefill case reports `passkey == "PASS"`.
   - Confirm zero `/Users/` paths exist in `profile_results.json` or `SUMMARY.md`.
4. **How to diagnose bottlenecks from `profile_results.json`:**
   - **Decode ceiling:** compare `decode_sites.cycles_20x` (`busy_ms` vs `wall_ms` → if `wall_ms - busy_ms` is large, check `lead_ms` / `gaps_lt_0_5ms` / `tail_ms` for CPU/UltraFusion barrier bubbles); compare `mtp_1step_us.total_7x_ms` against `decode[].med_cyc_ms` (serial `T=1` drafter share); inspect `decode_40l_ms.by_T` to see which stage (`gdn_mm`, `gdn_rec`, `moe_gu`, `moe_dn`, `comb_hc`, `prefix`, `router`) dominates verify time.
   - **Prefill ceiling:** compare `prefill_4k.default` vs `prefill_4k.i8_15` (`stages_ms` + `gdn_30l_ms` vs `qsa_10l_ms`); at 64K, compare `prefill_64k_sites_i8_15.gdn_30l_ms` vs `qsa_10l_ms` and (when `--qsa-rep` was run) compute `(scores_5x_ms - base_ms) / 4`, `(select_5x_ms - base_ms) / 4`, and `(attend_5x_ms - base_ms) / 4` to isolate exact QSA index score, top-512 select, and sparse attend times.
5. **Submit (only after user confirmation):**
   - Prefer `gh issue create -R Anemll/anemll-forge --title "GPU Profile: ..." --body-file /tmp/forge_profile_out/SUMMARY.md` or `gh gist create /tmp/forge_profile_out/SUMMARY.md /tmp/forge_profile_out/profile_results.json`.
   - Never upload raw `p*.log` files without checking them for local paths first — always submit `SUMMARY.md` and/or `profile_results.json`.
