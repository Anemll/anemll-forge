#!/usr/bin/env bash
# ANEMLL Forge — Apple Silicon Mac GPU Profile & Benchmark Suite
#
# Designed for M5 Ultra / M5 Max / M5 / M6 / M3 Ultra / M1 Max profiling.
# Runs clean throughput sweeps first (no profiler overhead), then captures
# exact per-stage Metal 4 / NAX GPU timings (40L decode, MTP drafter,
# decode GPU busy/idle gaps, and prefill layer stages) into a single
# copy-pasteable SUMMARY.md report.
#
# Usage:
#   ./research/qwen4/profile_mac_gpu.sh --build [options]
#   ./research/qwen4/profile_mac_gpu.sh --app <path> --verified-commit <sha> --verified-sha256 <hex> [options]
#
# Options:
#   --app <path>            Path to verified AnemllForgeMac binary or .app bundle (NO /Applications fallback;
#                           REQUIRES matching build_meta.json bin_sha256, embedded Info.plist
#                           AnemllBuildCommit + AnemllBuildBinSHA256, or --verified-commit + --verified-sha256)
#   --verified-commit <sha> Explicit commit SHA attestation (must match HEAD and bind to actual binary)
#   --verified-sha256 <hex> Actual executable SHA-256 attestation binding --app to the exact binary bytes
#   --allow-dirty-app       Allow --build or --app even if app/engine sources have uncommitted changes
#   --weights-dir <d>       Model weights directory (sets ANEMLL_FORGE_DATA_DIR; auto-detects sandboxed custom dir)
#   --build                 Build Release AnemllForgeMac from this checkout before running
#
# Cache safety: passes -no_cache_mutations and Q4H_SKIP_BOOT_CACHE_VERIFY=1 on every launch
# (including --powermetrics), fails closed before launch if the binary lacks [NO_CACHE_MUTATIONS],
# and requires [NO_CACHE_MUTATIONS] enabled=1 in every launch log.
# IMPORTANT: Opening the built AnemllForgeMac.app normally (without -no_cache_mutations) runs
# WITHOUT this guard and shares the real bundle ID (com.anemll.forge). Framework/OS-managed
# writes (e.g., MTLCompilerService Metal shader caches, AppKit/Foundation state, OS page cache)
# remain outside app control.
#   --out <dir>        Output directory (default: ./forge_profile_<chip>_<timestamp>)
#   --cool <sec>       Cooldown seconds between benchmark runs (default: 45; use 0 for quick smoke)
#   --quick            Fast ~2 min profile (c11 + prefill4k/16k + GPU stage profiles; skips 64K & prose/tetris)
#   --release          Standardized Release Speed Card mode: clean, uninstrumented default-settings
#                      decode (c11/tetris/prose/math) + prefill (4K/16K/32K/64K, FP16 & KV8) + PASSKEY
#                      + copy-pasteable RELEASE_CARD.md table (skips Phase 3 kernel profiling)
#   --no-64k           Skip 64K prefill tests (for 32 GB Macs or faster runs)
#   --kv-only <fmt>    Only run "fp16" or "kv8" in Phase 1/2 (default: both on >=24 GB; kv8 on <=16 GB)
#   --moe-cache <MiB>  Override MoE expert cache budget in MiB (default: 24000 >=48GB, 16000 24-32GB, 6144 16GB, 1792 8GB)
#   --mtp <n>          Primary MTP draft depth (default: 7 on >=24 GB; 5 on <=16 GB)
#   --qsa-rep          Also run 64K QSA repeat micro-profile (Q4H_QSA_REP=1/2/4)
#   --ultra-ab         Append Phase 4: M5 Ultra deep A/B & hardware microbench suite
#                      (standalone barrier/handoff/BW microbench, Q4H_DENSE_NSG 4 or 8, Q4H_M6_LAYOUT=1,
#                       Q4H_VROW=0, old or new MTP margins, SPLIT_COMMIT=0/1 GPU gap trace,
#                       INT8 experts & 4224 vs 8192 chunk cap A/B)
#   --ultra-ab-only    Run ONLY Phase 4 (skips Phases 1-3; fast targeted retest)
#   --ab-rounds <n>    Alternating rounds for Phase 4 decode A/B (default: 3)
#   --powermetrics     With --ultra-ab*: sample GPU clock via `sudo powermetrics --samplers gpu_power`
#   --submit           After finishing, create a GitHub issue on Anemll/anemll-forge via `gh`
#                      (or copy SUMMARY.md to clipboard and print a pre-filled issue URL)
#   --dry-run          Print commands without executing
#   -h, --help         Show this help
#
# Full guide (human + agent runbook): research/qwen4/GPU_PROFILING.md
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

APP_BIN=""
VERIFIED_COMMIT=""
VERIFIED_SHA256=""
ALLOW_DIRTY_APP=0
WEIGHTS_DIR="${ANEMLL_FORGE_DATA_DIR:-}"
DO_BUILD=0
OUT_DIR=""
COOL_SEC=45
QUICK=0
RELEASE_MODE=0
SKIP_64K=0
SKIP_32K=0
SKIP_16K=0
KV_ONLY=""
MOE_CACHE_OVERRIDE=""
MTP_DEPTH=""
DO_QSA_REP=0
DO_ULTRA_AB=0
ULTRA_AB_ONLY=0
AB_ROUNDS=""
DO_POWERMETRICS=0
DO_SUBMIT=0
DRY_RUN=0

usage() {
    awk 'NR==1{next} /^#/{sub(/^# ?/,""); print; next} {exit}' "$0"
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --app)             APP_BIN="$2"; shift 2 ;;
        --verified-commit) VERIFIED_COMMIT="$2"; shift 2 ;;
        --verified-sha256) VERIFIED_SHA256="$2"; shift 2 ;;
        --allow-dirty-app) ALLOW_DIRTY_APP=1; shift ;;
        --weights-dir)     WEIGHTS_DIR="$2"; shift 2 ;;
        --build)         DO_BUILD=1; shift ;;
        --out)           OUT_DIR="$2"; shift 2 ;;
        --cool)          COOL_SEC="$2"; shift 2 ;;
        --quick)         QUICK=1; COOL_SEC=10; SKIP_64K=1; shift ;;
        --release)       RELEASE_MODE=1; shift ;;
        --no-64k)        SKIP_64K=1; shift ;;
        --kv-only)       KV_ONLY="$2"; shift 2 ;;
        --moe-cache)     MOE_CACHE_OVERRIDE="$2"; shift 2 ;;
        --mtp)           MTP_DEPTH="$2"; shift 2 ;;
        --qsa-rep)       DO_QSA_REP=1; shift ;;
        --ultra-ab)      DO_ULTRA_AB=1; shift ;;
        --ultra-ab-only) DO_ULTRA_AB=1; ULTRA_AB_ONLY=1; shift ;;
        --ab-rounds)     AB_ROUNDS="$2"; shift 2 ;;
        --powermetrics)  DO_POWERMETRICS=1; shift ;;
        --submit)        DO_SUBMIT=1; shift ;;
        --dry-run)       DRY_RUN=1; shift ;;
        -h|--help)       usage ;;
        *)               echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

if [[ -z "$AB_ROUNDS" ]]; then
    if (( QUICK == 1 )); then AB_ROUNDS=1; else AB_ROUNDS=3; fi
fi

# ---------------------------------------------------------------------------
# 1. Hardware & environment detection
# ---------------------------------------------------------------------------
CHIP_BRAND="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo 'Unknown Apple Silicon')"
RAM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
RAM_GB=$(( RAM_BYTES / 1073741824 ))
OS_VER="$(sw_vers -productVersion 2>/dev/null || echo '?')"
OS_BUILD="$(sw_vers -buildVersion 2>/dev/null || echo '?')"
GPU_INFO="$(system_profiler SPDisplaysDataType 2>/dev/null | awk -F': ' '/Chipset Model:|Total Number of Cores:|Metal Support:/ {gsub(/^[ \t]+/, "", $1); printf "%s=%s | ", $1, $2}' | sed 's/ | $//')"
POWER_INFO="$(pmset -g 2>/dev/null | awk '/lowpowermode|powermode|AC Power|Battery Power/ {gsub(/^[ \t]+/, ""); printf "%s; ", $0}' | sed 's/; $//')"
GIT_SHA="$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo 'unknown')"
GIT_FULL_SHA="$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo 'unknown')"
GIT_BRANCH="$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || echo 'unknown')"
GIT_DIRTY="$( (git -C "$REPO_ROOT" status --porcelain 2>/dev/null || true) | wc -l | tr -d ' ')"
APP_SRC_DIRTY="$( (git -C "$REPO_ROOT" status --porcelain -- research/qwen4/ios_qwen4_verify research/qwen4/m6_ane 2>/dev/null || true) | wc -l | tr -d ' ')"

# Global ANE compile mode hygiene (even though -ane_layers 0 runs GPU-only)
if [[ "$CHIP_BRAND" == *"M6"* ]] || [[ "$CHIP_BRAND" == *"M7"* ]]; then
    export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
elif [[ "$CHIP_BRAND" == *"M5"* ]] || [[ "$CHIP_BRAND" == *"M4"* ]]; then
    export MPSGRAPH_ANE_BONDED_COMPILE_MODE=1
fi

# Tiered RAM budget:
#   >=48 GB : 24000 MiB resident mmap, FP16+KV8, MTP7, up to 64K
#   24-32 GB: 16000 MiB resident mmap, FP16+KV8, MTP7, up to 32K (skip 64K)
#   16 GB   :  6144 MiB ClassLRU streaming, KV8, MTP5, up to 16K (skip 32K/64K)
#    8 GB   :  1792 MiB ClassLRU streaming, KV8, MTP5, 4K (skip 16K/32K/64K)
if (( RAM_GB >= 48 )); then
    MOE_CACHE_MIB=24000
    DEFAULT_MTP=7
elif (( RAM_GB >= 24 )); then
    MOE_CACHE_MIB=16000
    SKIP_64K=1
    DEFAULT_MTP=7
elif (( RAM_GB >= 12 )); then
    MOE_CACHE_MIB=6144
    SKIP_64K=1
    SKIP_32K=1
    DEFAULT_MTP=5
    if [[ -z "$KV_ONLY" ]]; then KV_ONLY="kv8"; fi
else
    MOE_CACHE_MIB=1792
    SKIP_64K=1
    SKIP_32K=1
    SKIP_16K=1
    DEFAULT_MTP=5
    if [[ -z "$KV_ONLY" ]]; then KV_ONLY="kv8"; fi
fi
if [[ -n "$MOE_CACHE_OVERRIDE" ]]; then
    MOE_CACHE_MIB="$MOE_CACHE_OVERRIDE"
fi
if [[ -z "$MTP_DEPTH" ]]; then
    MTP_DEPTH="$DEFAULT_MTP"
fi

CHIP_SLUG="$(echo "$CHIP_BRAND" | tr '[:upper:]' '[:lower:]' | sed 's/apple //; s/[^a-z0-9]/_/g; s/__*/_/g; s/^_//; s/_$//')"
STAMP="$(date +%Y%m%d_%H%M%S)"
if [[ -z "$OUT_DIR" ]]; then
    OUT_DIR="$(pwd)/forge_profile_${CHIP_SLUG}_${STAMP}"
fi
mkdir -p "$OUT_DIR"

# ---------------------------------------------------------------------------
# 1b. Weights directory auto-detection (unsandboxed --build vs sandboxed app)
# ---------------------------------------------------------------------------
has_qwen4_weights() {
    local d="$1"
    [[ -n "$d" && -d "$d" && -f "$d/small_weights.bin" ]]
}

if [[ -z "$WEIGHTS_DIR" ]]; then
    # Check standard unsandboxed locations first, then fall back to the App Sandbox container plist/dir.
    UNSANDBOXED_DEFAULT="$HOME/Library/Application Support/AnemllForge"
    UNSANDBOXED_CUSTOM="$(defaults read com.anemll.forge q4_macos_custom_weights_dir 2>/dev/null || true)"
    SANDBOX_PLIST="$HOME/Library/Containers/com.anemll.forge/Data/Library/Preferences/com.anemll.forge.plist"
    SANDBOX_CUSTOM=""
    if [[ -f "$SANDBOX_PLIST" ]]; then
        SANDBOX_CUSTOM="$(defaults read "$SANDBOX_PLIST" q4_macos_custom_weights_dir 2>/dev/null || true)"
    fi
    SANDBOX_DEFAULT="$HOME/Library/Containers/com.anemll.forge/Data/Library/Application Support/AnemllForge"

    if has_qwen4_weights "$UNSANDBOXED_CUSTOM"; then
        WEIGHTS_DIR="$UNSANDBOXED_CUSTOM"
    elif has_qwen4_weights "$UNSANDBOXED_DEFAULT"; then
        WEIGHTS_DIR="$UNSANDBOXED_DEFAULT"
    elif has_qwen4_weights "$SANDBOX_CUSTOM"; then
        WEIGHTS_DIR="$SANDBOX_CUSTOM"
        echo "[WEIGHTS] Auto-detected sandboxed custom weights dir: $WEIGHTS_DIR"
    elif has_qwen4_weights "$SANDBOX_DEFAULT"; then
        WEIGHTS_DIR="$SANDBOX_DEFAULT"
        echo "[WEIGHTS] Auto-detected sandboxed default weights dir: $WEIGHTS_DIR"
    elif [[ -n "$SANDBOX_CUSTOM" && ! -d "$SANDBOX_CUSTOM" ]]; then
        echo "WARN: Sandboxed custom weights dir is configured as '$SANDBOX_CUSTOM' but does not exist (external volume unmounted?)." >&2
    fi
fi

if [[ -n "$WEIGHTS_DIR" ]]; then
    WEIGHTS_DIR="${WEIGHTS_DIR/#\~/$HOME}"
    if (( DRY_RUN == 0 )) && [[ ! -d "$WEIGHTS_DIR" ]]; then
        echo "ERROR: Weights directory not found: $WEIGHTS_DIR" >&2
        echo "If weights live on an external SSD, mount the volume first (e.g. 'diskutil list' / 'diskutil mount <disk>')." >&2
        exit 1
    fi
    export ANEMLL_FORGE_DATA_DIR="$WEIGHTS_DIR"
fi

# Warn early if running over headless SSH with no desktop GUI login (AppKit app requires a WindowServer session)
if ! who 2>/dev/null | awk '$2 == "console" { found=1 } END { exit !found }'; then
    echo "WARN: No active macOS desktop ('console') login detected. AnemllForgeMac is an AppKit app and may hang over SSH until a user logs into the GUI session." >&2
fi

# ---------------------------------------------------------------------------
# 2. Fail-closed binary provenance & cache-safety check (NO /Applications fallback!)
# ---------------------------------------------------------------------------
resolve_app_bin() {
    local cand="$1"
    if [[ -d "$cand" && -x "$cand/Contents/MacOS/AnemllForgeMac" ]]; then
        echo "$cand/Contents/MacOS/AnemllForgeMac"
    elif [[ -x "$cand" ]]; then
        echo "$cand"
    fi
}

bin_has_ncm_guard() {
    python3 -c 'import sys; sys.exit(0 if b"[NO_CACHE_MUTATIONS]" in open(sys.argv[1], "rb").read() else 1)' "$1"
}

if (( DO_BUILD == 0 )) && [[ -z "$APP_BIN" ]]; then
    echo "ERROR: Refusing to fall back to an unverified /Applications or cached binary." >&2
    echo "       Pass --build (recommended) OR --app <path> with matching build_meta.json / Info.plist commit+sha256 / --verified-commit + --verified-sha256." >&2
    exit 2
fi
if (( DO_BUILD == 1 )) && [[ -n "$APP_BIN" ]]; then
    echo "ERROR: Pass either --build OR --app <path>, not both." >&2
    exit 2
fi
if (( ALLOW_DIRTY_APP == 0 && APP_SRC_DIRTY > 0 )); then
    echo "ERROR: App/engine sources (research/qwen4/ios_qwen4_verify or m6_ane) have $APP_SRC_DIRTY uncommitted changes." >&2
    echo "       Use a clean worktree (so checkout provenance matches the binary) or pass --allow-dirty-app to override." >&2
    exit 2
fi

ACTUAL_BIN_SHA256="dry_run"
BINARY_PROVENANCE=""
BUILT_APP_SRC_DIRTY="$APP_SRC_DIRTY"
if (( DO_BUILD == 1 )); then
    BUILD_DD="$OUT_DIR/derived_data"
    BINARY_PROVENANCE="built_from_worktree:${GIT_SHA}"
    echo "[BUILD] Building Release AnemllForgeMac from $REPO_ROOT (commit $GIT_SHA)..."
    if (( DRY_RUN == 0 )); then
        xcodebuild \
            -project "$REPO_ROOT/research/qwen4/ios_qwen4_verify/AnemllForge.xcodeproj" \
            -scheme AnemllForgeMac \
            -configuration Release \
            -derivedDataPath "$BUILD_DD" \
            CODE_SIGNING_ALLOWED=NO \
            build > "$OUT_DIR/build.log" 2>&1 || {
                echo "ERROR: xcodebuild failed. Tail of $OUT_DIR/build.log:" >&2
                tail -n 30 "$OUT_DIR/build.log" >&2
                exit 1
            }
        BUILT_APP="$BUILD_DD/Build/Products/Release/AnemllForgeMac.app"
        APP_BIN="$BUILT_APP/Contents/MacOS/AnemllForgeMac"
        ACTUAL_BIN_SHA256="$(shasum -a 256 "$APP_BIN" | awk '{print $1}')"
        BUILT_APP_SRC_DIRTY="$APP_SRC_DIRTY"
        BINARY_PROVENANCE="built_from_worktree:${GIT_SHA}:sha256=${ACTUAL_BIN_SHA256:0:12}"
        if (( APP_SRC_DIRTY > 0 )); then
            BINARY_PROVENANCE="${BINARY_PROVENANCE}:built_dirty_app=${APP_SRC_DIRTY}"
        fi
        if [[ -f "$BUILT_APP/Contents/Info.plist" ]]; then
            plutil -replace AnemllBuildCommit -string "$GIT_FULL_SHA" "$BUILT_APP/Contents/Info.plist" 2>/dev/null || true
            plutil -replace AnemllBuildBinSHA256 -string "$ACTUAL_BIN_SHA256" "$BUILT_APP/Contents/Info.plist" 2>/dev/null || true
            plutil -replace AnemllBuildAppSrcDirty -string "$APP_SRC_DIRTY" "$BUILT_APP/Contents/Info.plist" 2>/dev/null || true
        fi
        python3 - "$BUILD_DD/build_meta.json" "$GIT_SHA" "$GIT_FULL_SHA" "$GIT_BRANCH" "$ACTUAL_BIN_SHA256" "$APP_SRC_DIRTY" <<'PY'
import datetime, json, sys
p, sha, fsha, br, bsha, dirty = sys.argv[1:7]
json.dump({"git_sha": sha, "git_full_sha": fsha, "git_branch": br, "app_src_dirty": int(dirty), "bin_sha256": bsha,
           "built_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}, open(p, "w"), indent=2)
PY
    else
        APP_BIN="$BUILD_DD/Build/Products/Release/AnemllForgeMac.app/Contents/MacOS/AnemllForgeMac"
    fi
else
    APP_ORIG="$APP_BIN"
    RESOLVED="$(resolve_app_bin "$APP_BIN" || true)"
    if [[ -n "$RESOLVED" ]]; then APP_BIN="$RESOLVED"; fi
    if (( DRY_RUN == 0 )) && [[ ! -x "$APP_BIN" ]]; then
        echo "ERROR: AnemllForgeMac binary not found at: $APP_BIN" >&2
        exit 2
    fi
    if (( DRY_RUN == 0 )); then
        ACTUAL_BIN_SHA256="$(shasum -a 256 "$APP_BIN" | awk '{print $1}')"
    fi
    APP_BUNDLE_DIR=""
    if [[ -d "$APP_ORIG" && "$APP_ORIG" == *.app ]]; then
        APP_BUNDLE_DIR="$APP_ORIG"
    elif [[ "$APP_BIN" == *.app/Contents/MacOS/* ]]; then
        APP_BUNDLE_DIR="$(dirname "$(dirname "$(dirname "$APP_BIN")")")"
    fi
    META_CAND=""
    if [[ -n "$APP_BUNDLE_DIR" ]]; then
        META_CAND="$(dirname "$(dirname "$(dirname "$(dirname "$APP_BUNDLE_DIR")")")")/build_meta.json"
    else
        META_CAND="$(dirname "$APP_BIN")/build_meta.json"
    fi
    META_SHA=""; META_FULL_SHA=""; META_BIN_SHA256=""; META_APP_SRC_DIRTY="unknown"
    if [[ -f "$META_CAND" ]]; then
        META_SHA="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("git_sha",""))' "$META_CAND" 2>/dev/null || true)"
        META_FULL_SHA="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("git_full_sha",""))' "$META_CAND" 2>/dev/null || true)"
        META_BIN_SHA256="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("bin_sha256",""))' "$META_CAND" 2>/dev/null || true)"
        META_APP_SRC_DIRTY="$(python3 -c 'import json,sys; v=json.load(open(sys.argv[1])).get("app_src_dirty",None); print(v if isinstance(v,int) and not isinstance(v,bool) and v>=0 else "unknown")' "$META_CAND" 2>/dev/null || echo "unknown")"
    fi
    PLIST_COMMIT=""; PLIST_BIN_SHA256=""; PLIST_APP_SRC_DIRTY="unknown"
    if [[ -n "$APP_BUNDLE_DIR" && -f "$APP_BUNDLE_DIR/Contents/Info.plist" ]]; then
        PLIST_COMMIT="$(plutil -extract AnemllBuildCommit raw -o - "$APP_BUNDLE_DIR/Contents/Info.plist" 2>/dev/null || true)"
        PLIST_BIN_SHA256="$(plutil -extract AnemllBuildBinSHA256 raw -o - "$APP_BUNDLE_DIR/Contents/Info.plist" 2>/dev/null || true)"
        _raw_pd="$(plutil -extract AnemllBuildAppSrcDirty raw -o - "$APP_BUNDLE_DIR/Contents/Info.plist" 2>/dev/null || true)"
        if [[ "$_raw_pd" =~ ^[0-9]+$ ]]; then PLIST_APP_SRC_DIRTY="$_raw_pd"; fi
        unset _raw_pd
    fi
    if [[ -n "$VERIFIED_COMMIT" ]] && [[ "$GIT_SHA" != "$VERIFIED_COMMIT" && "$GIT_FULL_SHA" != "$VERIFIED_COMMIT"* ]]; then
        echo "ERROR: --verified-commit '$VERIFIED_COMMIT' does not match repo HEAD '$GIT_SHA' ($GIT_FULL_SHA)." >&2
        exit 2
    fi
    if (( DRY_RUN == 0 )) && [[ -n "$VERIFIED_SHA256" && "$ACTUAL_BIN_SHA256" != "$VERIFIED_SHA256" ]]; then
        echo "ERROR: --verified-sha256 '$VERIFIED_SHA256' does not match actual binary SHA-256 '$ACTUAL_BIN_SHA256' ($APP_BIN)." >&2
        exit 2
    fi
    if [[ -f "$META_CAND" ]]; then
        if [[ "$META_SHA" != "$GIT_SHA" && "$META_FULL_SHA" != "$GIT_FULL_SHA" ]]; then
            echo "ERROR: Prebuilt app build_meta.json commit '$META_SHA' does not match repo HEAD '$GIT_SHA'." >&2
            exit 2
        fi
        if (( DRY_RUN == 0 )) && [[ -z "$META_BIN_SHA256" || "$META_BIN_SHA256" != "$ACTUAL_BIN_SHA256" ]]; then
            echo "ERROR: Prebuilt app build_meta.json bin_sha256 '${META_BIN_SHA256:-MISSING}' does not match actual binary '$ACTUAL_BIN_SHA256'." >&2
            exit 2
        fi
        BUILT_APP_SRC_DIRTY="$META_APP_SRC_DIRTY"
        BINARY_PROVENANCE="prebuilt_from_build_meta:${META_SHA}:sha256=${ACTUAL_BIN_SHA256:0:12}"
    elif [[ -n "$PLIST_COMMIT" ]]; then
        if [[ "$PLIST_COMMIT" != "$GIT_FULL_SHA" && "$PLIST_COMMIT" != "$GIT_SHA"* ]]; then
            echo "ERROR: Embedded Info.plist AnemllBuildCommit '$PLIST_COMMIT' does not match repo HEAD '$GIT_FULL_SHA'." >&2
            exit 2
        fi
        if (( DRY_RUN == 0 )) && [[ -z "$PLIST_BIN_SHA256" || "$PLIST_BIN_SHA256" != "$ACTUAL_BIN_SHA256" ]]; then
            echo "ERROR: Embedded Info.plist AnemllBuildBinSHA256 '${PLIST_BIN_SHA256:-MISSING}' does not match actual binary '$ACTUAL_BIN_SHA256'." >&2
            exit 2
        fi
        BUILT_APP_SRC_DIRTY="$PLIST_APP_SRC_DIRTY"
        BINARY_PROVENANCE="prebuilt_from_info_plist:${PLIST_COMMIT:0:7}:sha256=${ACTUAL_BIN_SHA256:0:12}"
    elif [[ -n "$VERIFIED_COMMIT" && -n "$VERIFIED_SHA256" ]]; then
        BUILT_APP_SRC_DIRTY="unknown"
        BINARY_PROVENANCE="external_app_verified:${VERIFIED_COMMIT}:sha256=${ACTUAL_BIN_SHA256:0:12}"
    elif [[ -n "$VERIFIED_COMMIT" ]]; then
        echo "ERROR: --verified-commit '$VERIFIED_COMMIT' alone only matches checkout HEAD and is not bound to binary '$APP_BIN'." >&2
        echo "       Pass --verified-sha256 <actual_sha256> alongside --verified-commit, use a --build app, or pass --build." >&2
        exit 2
    else
        echo "ERROR: Unverified --app binary '$APP_BIN' (no matching build_meta.json, Info.plist commit+sha256, or --verified-commit + --verified-sha256)." >&2
        exit 2
    fi
    if [[ "$BUILT_APP_SRC_DIRTY" =~ ^[0-9]+$ ]] && (( BUILT_APP_SRC_DIRTY > 0 )); then
        if (( ALLOW_DIRTY_APP == 0 )); then
            echo "ERROR: Prebuilt app was built from dirty app/engine sources (built_app_src_dirty=$BUILT_APP_SRC_DIRTY); refusing reuse without --allow-dirty-app." >&2
            exit 2
        fi
        BINARY_PROVENANCE="${BINARY_PROVENANCE}:built_dirty_app=${BUILT_APP_SRC_DIRTY}"
    elif [[ "$BUILT_APP_SRC_DIRTY" == "unknown" ]]; then
        BINARY_PROVENANCE="${BINARY_PROVENANCE}:built_dirty_unknown"
    fi
    if (( APP_SRC_DIRTY > 0 )); then
        BINARY_PROVENANCE="${BINARY_PROVENANCE}:dirty_app_override"
    fi
fi

export Q4H_SKIP_BOOT_CACHE_VERIFY=1
if (( DRY_RUN == 0 )) && [[ ! -x "$APP_BIN" ]]; then
    echo "ERROR: AnemllForgeMac binary not found." >&2
    exit 2
fi
if (( DRY_RUN == 0 )) && ! bin_has_ncm_guard "$APP_BIN"; then
    echo "ERROR: Binary at $APP_BIN does not include -no_cache_mutations cache-safety protection; refusing to launch." >&2
    echo "       Rebuild with --build from a cache-safe commit or pass a verified -no_cache_mutations binary." >&2
    exit 2
fi

echo "========================================================================"
echo "ANEMLL Forge Mac GPU Profiler"
echo "  Chip:     $CHIP_BRAND (${RAM_GB} GB RAM)"
echo "  GPU:      $GPU_INFO"
echo "  macOS:    $OS_VER ($OS_BUILD)"
echo "  Commit:    $GIT_SHA ($GIT_BRANCH, dirty=$GIT_DIRTY, built_app_src_dirty=$BUILT_APP_SRC_DIRTY, checkout_app_src_dirty=$APP_SRC_DIRTY)"
echo "  Provenance:$BINARY_PROVENANCE"
echo "  Binary:    $APP_BIN"
echo "  BinSHA256: $ACTUAL_BIN_SHA256"
if [[ -n "${ANEMLL_FORGE_DATA_DIR:-}" ]]; then
    echo "  Weights:  $ANEMLL_FORGE_DATA_DIR"
fi
echo "  Cache:    ${MOE_CACHE_MIB} MiB | MTP=${MTP_DEPTH} | Cool=${COOL_SEC}s | Quick=${QUICK} | Skip64K=${SKIP_64K} | UltraAB=${DO_ULTRA_AB}(only=${ULTRA_AB_ONLY},rounds=${AB_ROUNDS},pm=${DO_POWERMETRICS})"
echo "  Output:   $OUT_DIR"
echo "========================================================================"

# ---------------------------------------------------------------------------
# 3. Runner helper with cooldown
# ---------------------------------------------------------------------------
RUN_COUNT=0
LAUNCH_FAILURES=0
LAUNCH_SUCCESSES=0
LAUNCHED_MANIFEST="$OUT_DIR/.launched_cases"
if (( DRY_RUN == 0 )); then : > "$LAUNCHED_MANIFEST"; fi
# Another Forge app on the GPU spoils a launch: look for one while ours runs and mark the log.
other_app_running() {
    local p
    for p in $(pgrep -x AnemllForgeMac || true); do
        if [[ "$p" != "$1" && "$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')" != "$1" ]]; then return 0; fi
    done
    return 1
}
run_marked() {  # log, command...
    local log="$1" pid seen=0 rc=0; shift
    "$@" > "$log" 2>&1 &
    pid=$!
    while kill -0 "$pid" 2>/dev/null; do if other_app_running "$pid"; then seen=1; fi; sleep 0.5; done
    wait "$pid" || rc=$?
    if (( seen )); then echo "[DISTURBED] another Forge app was running" >> "$log"; echo "  WARN: another Forge app was running during this launch"; fi
    echo "[EXIT_CODE] rc=$rc" >> "$log"
    return $rc
}
run_case_cool() {
    local cool_s="$1"
    local name="$2"
    local extra_env="$3"
    shift 3
    local log="$OUT_DIR/${name}.log"

    if (( RUN_COUNT > 0 && cool_s > 0 )); then
        echo "[COOL] Resting ${cool_s}s before $name..."
        if (( DRY_RUN == 0 )); then sleep "$cool_s"; fi
    fi
    RUN_COUNT=$(( RUN_COUNT + 1 ))

    local cmd=("$APP_BIN" -hybrid_full -autoexit -no_cache_mutations -NSAppSleepDisabled YES -ane_layers 0 -moe_cache_mib "$MOE_CACHE_MIB" "$@")
    echo "[RUN $RUN_COUNT] $name"
    echo "  env: ${extra_env:-<default>}"
    echo "  cmd: ${cmd[*]}"

    if (( DRY_RUN == 1 )); then
        return 0
    fi

    local t0 rc=0
    t0="$(date +%s)"
    if [[ -n "$extra_env" ]]; then
        # shellcheck disable=SC2086
        run_marked "$log" env $extra_env "${cmd[@]}" || rc=$?
    else
        run_marked "$log" "${cmd[@]}" || rc=$?
    fi
    if (( rc != 0 )); then
        LAUNCH_FAILURES=$(( LAUNCH_FAILURES + 1 ))
        echo "  WARN: $name exited non-zero (rc=$rc; see $log)"
    else
        LAUNCH_SUCCESSES=$(( LAUNCH_SUCCESSES + 1 ))
    fi
    printf '%s\t%d\n' "$name" "$rc" >> "$LAUNCHED_MANIFEST"
    local dt=$(( $(date +%s) - t0 ))
    if ! grep -Fq "[NO_CACHE_MUTATIONS] enabled=1" "$log" 2>/dev/null; then
        echo "ERROR: $name log is missing [NO_CACHE_MUTATIONS] enabled=1 startup marker ($log); aborting fail-closed." >&2
        exit 2
    fi

    # Print quick one-line preview
    local pf_line dec_line pk_line vr_line
    pf_line="$(grep -E '^\[RUN2_WARM\] prefill:|^\[RUN1_COLD\] prefill:' "$log" | tail -n 1 || true)"
    dec_line="$(grep -E '^\[RUN2_WARM\] DECODE|^\[RUN1_COLD\] DECODE' "$log" | tail -n 1 || true)"
    pk_line="$(grep -E 'PASSKEY' "$log" | tail -n 1 || true)"
    vr_line="$(grep -E '^\[q4h_m4\] verify ms by rows:' "$log" | tail -n 1 || true)"
    echo "  done in ${dt}s"
    if [[ -n "$pf_line"  ]]; then echo "  $pf_line";  fi
    if [[ -n "$dec_line" ]]; then echo "  $dec_line"; fi
    if [[ -n "$vr_line"  ]]; then echo "  $vr_line";  fi
    if [[ -n "$pk_line"  ]]; then echo "  $pk_line";  fi
}

run_case() {
    run_case_cool "$COOL_SEC" "$@"
}

KV_LIST=("fp16" "kv8")
if [[ -n "$KV_ONLY" ]]; then
    KV_LIST=("$KV_ONLY")
fi

if (( ULTRA_AB_ONLY == 0 )); then
# ---------------------------------------------------------------------------
# Phase 1: Clean Decode Sweep (NO profiler env vars -> exact throughput)
# ---------------------------------------------------------------------------
echo ""
echo "=== Phase 1: Clean Decode Sweep (FP16 KV vs KV8) ==="
for kv in "${KV_LIST[@]}"; do
    run_case "p1_decode_c11_${kv}_mtp${MTP_DEPTH}" "" \
        -prompt c11 -kv_fmt "$kv" -mtp "$MTP_DEPTH" -max_ctx 16384 -n_gen 256 -runs 2
done

if (( QUICK == 0 )); then
    for kv in "${KV_LIST[@]}"; do
        run_case "p1_decode_tetris_${kv}_mtp${MTP_DEPTH}" "" \
            -prompt tetris -kv_fmt "$kv" -mtp "$MTP_DEPTH" -max_ctx 16384 -n_gen 256 -runs 2
        run_case "p1_decode_prose_${kv}_mtp${MTP_DEPTH}" "" \
            -prompt prose -kv_fmt "$kv" -mtp "$MTP_DEPTH" -max_ctx 16384 -n_gen 256 -runs 2
        if (( RELEASE_MODE == 1 )); then
            run_case "p1_decode_math_${kv}_mtp${MTP_DEPTH}" "" \
                -prompt math -kv_fmt "$kv" -mtp "$MTP_DEPTH" -max_ctx 16384 -n_gen 256 -runs 2
            if [[ -f "$SCRIPT_DIR/v026_ab/prompts/code_edit.txt" ]]; then
                run_case "p1_decode_code_edit_${kv}_mtp${MTP_DEPTH}" "" \
                    -prompt "file:$SCRIPT_DIR/v026_ab/prompts/code_edit.txt" -kv_fmt "$kv" -mtp "$MTP_DEPTH" -max_ctx 16384 -n_gen 512 -runs 2
            fi
        fi
    done
    # MTP depth comparison on c11 (checks if serial T=1 drafter favors shallower MTP on Ultra; skipped in --release)
    if (( RELEASE_MODE == 0 && MTP_DEPTH != 5 )); then
        run_case "p1_decode_c11_fp16_mtp5" "" \
            -prompt c11 -kv_fmt fp16 -mtp 5 -max_ctx 16384 -n_gen 256 -runs 2
    fi
fi

# ---------------------------------------------------------------------------
# Phase 2: Clean Prefill Sweep (4K -> 16K -> 32K -> 64K + post-prefill decode + PASSKEY)
# ---------------------------------------------------------------------------
echo ""
echo "=== Phase 2: Clean Prefill Sweep (4K / 16K / 32K / 64K) ==="
if (( RELEASE_MODE == 1 )); then
    for kv in "${KV_LIST[@]}"; do
        run_case "p2_prefill4k_${kv}_i8def" "" \
            -prompt prefill4k -kv_fmt "$kv" -mtp "$MTP_DEPTH" -max_ctx 16384 -n_gen 64 -runs 2
        if (( SKIP_16K == 0 )); then
            run_case "p2_prefill16k_${kv}_i8def" "" \
                -prompt prefill16k -kv_fmt "$kv" -mtp "$MTP_DEPTH" -max_ctx 24576 -n_gen 64 -runs 2
        fi
        if (( SKIP_32K == 0 )); then
            run_case "p2_prefill32k_${kv}_i8def" "" \
                -prompt prefill32k -kv_fmt "$kv" -mtp "$MTP_DEPTH" -max_ctx 40960 -n_gen 64 -runs 2
        fi
        if (( SKIP_64K == 0 )); then
            run_case "p2_prefill64k_${kv}_i8def" "" \
                -prompt prefill64k -kv_fmt "$kv" -mtp "$MTP_DEPTH" -max_ctx 65536 -n_gen 64 -runs 2
        fi
    done
else
    PF_KV="${KV_LIST[0]}"
    run_case "p2_prefill4k_${PF_KV}_i8def" "" \
        -prompt prefill4k -kv_fmt "$PF_KV" -mtp "$MTP_DEPTH" -max_ctx 16384 -n_gen 64 -runs 2
    run_case "p2_prefill4k_${PF_KV}_i8_15" "Q4H_I8_PREFILL=15" \
        -prompt prefill4k -kv_fmt "$PF_KV" -mtp "$MTP_DEPTH" -max_ctx 16384 -n_gen 64 -runs 2
    if (( SKIP_16K == 0 )); then
        run_case "p2_prefill16k_${PF_KV}_i8def" "" \
            -prompt prefill16k -kv_fmt "$PF_KV" -mtp "$MTP_DEPTH" -max_ctx 24576 -n_gen 64 -runs 2
        run_case "p2_prefill16k_${PF_KV}_i8_15" "Q4H_I8_PREFILL=15" \
            -prompt prefill16k -kv_fmt "$PF_KV" -mtp "$MTP_DEPTH" -max_ctx 24576 -n_gen 64 -runs 2
    fi
    if (( SKIP_32K == 0 )); then
        run_case "p2_prefill32k_fp16_i8def" "" \
            -prompt prefill32k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 40960 -n_gen 64 -runs 2
        if [[ "$KV_ONLY" != "fp16" ]]; then
            run_case "p2_prefill32k_kv8_i8def" "" \
                -prompt prefill32k -kv_fmt kv8 -mtp "$MTP_DEPTH" -max_ctx 40960 -n_gen 64 -runs 2
        fi
    fi

    if (( SKIP_64K == 0 )); then
        run_case "p2_prefill64k_fp16_i8def" "" \
            -prompt prefill64k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 65536 -n_gen 64 -runs 2
        run_case "p2_prefill64k_fp16_i8_15" "Q4H_I8_PREFILL=15" \
            -prompt prefill64k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 65536 -n_gen 64 -runs 2
        if [[ "$KV_ONLY" != "fp16" ]]; then
            run_case "p2_prefill64k_kv8_i8def" "" \
                -prompt prefill64k -kv_fmt kv8 -mtp "$MTP_DEPTH" -max_ctx 65536 -n_gen 64 -runs 2
            run_case "p2_prefill64k_kv8_i8_15" "Q4H_I8_PREFILL=15" \
                -prompt prefill64k -kv_fmt kv8 -mtp "$MTP_DEPTH" -max_ctx 65536 -n_gen 64 -runs 2
        fi
    fi
fi

# ---------------------------------------------------------------------------
# Phase 3: Deep GPU Kernel-Stage Profiling (isolated runs; skipped in --release)
# ---------------------------------------------------------------------------
if (( RELEASE_MODE == 0 )); then
echo ""
echo "=== Phase 3: GPU Kernel-Stage Profiling ==="

# 3a. Decode GPU busy/idle gaps + per-row verify times (NO 40L sync barriers!)
run_case "p3_prof_decode_sites_fp16" "Q4H_PROFILE_SITES=1 Q4H_PROFILE_CYCLES=1" \
    -prompt c11 -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 16384 -n_gen 256 -runs 1

# 3b. Exact 40-layer verify (every live batch T on cycles 10..19) + 1-step blk.40 MTP drafter stages
#     These instrumentation hooks run inside the resident-graph path (all_experts_resident, >=10240 MiB cache).
if (( MOE_CACHE_MIB >= 10240 )); then
    run_case "p3_prof_decode_40l_mtp_fp16" "Q4H_PROFILE_40L=1 Q4H_PROFILE_MTP=1" \
        -prompt c11 -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 16384 -n_gen 256 -runs 1
else
    echo "  [skip] p3_prof_decode_40l_mtp_fp16 (40L/MTP stage profiler requires resident expert cache >= 10240 MiB; current moe_cache=${MOE_CACHE_MIB} MiB)"
fi

# 3c. Prefill per-stage GPU timings at 4K (default I8=3 and full I8=15)
#     Use -n_gen 1 since Q4H_PROFILE_PF repeats layer 0/2 stages in-place to time them.
run_case "p3_prof_pf4k_i8def" "Q4H_PROFILE_PF=1 Q4H_PROFILE_SITES=1" \
    -prompt prefill4k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 16384 -n_gen 1 -runs 1
run_case "p3_prof_pf4k_i8_15" "Q4H_I8_PREFILL=15 Q4H_PROFILE_PF=1 Q4H_PROFILE_SITES=1" \
    -prompt prefill4k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 16384 -n_gen 1 -runs 1

# 3d. Prefill 64K GDN vs QSA split & idle gaps (plus optional QSA repeat micro-profile)
if (( SKIP_64K == 0 )); then
    run_case "p3_prof_pf64k_sites_i8_15" "Q4H_I8_PREFILL=15 Q4H_PROFILE_SITES=1" \
        -prompt prefill64k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 65536 -n_gen 1 -runs 1
    if (( DO_QSA_REP == 1 )); then
        run_case "p3_prof_pf64k_qsa_scores" "Q4H_I8_PREFILL=15 Q4H_QSA_REP=1" \
            -prompt prefill64k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 65536 -n_gen 1 -runs 1
        run_case "p3_prof_pf64k_qsa_select" "Q4H_I8_PREFILL=15 Q4H_QSA_REP=2" \
            -prompt prefill64k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 65536 -n_gen 1 -runs 1
        run_case "p3_prof_pf64k_qsa_attend" "Q4H_I8_PREFILL=15 Q4H_QSA_REP=4" \
            -prompt prefill64k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 65536 -n_gen 1 -runs 1
    fi
fi
fi # RELEASE_MODE == 0
fi # ULTRA_AB_ONLY == 0

# ---------------------------------------------------------------------------
# Phase 4: M5 Ultra Deep Diagnostic & Alternating A/B Suite (--ultra-ab*)
# ---------------------------------------------------------------------------
if (( DO_ULTRA_AB == 1 )); then
    echo ""
    echo "=== Phase 4: M5 Ultra Deep Diagnostic & Alternating A/B Suite ==="

    # 4a. Standalone Zero-Model GPU Microbench (handoff gaps, read BW, barrier cost, NSG sweep)
    BENCH_SRC="$SCRIPT_DIR/bench_ultra_gpu.mm"
    BENCH_BIN="$OUT_DIR/bench_ultra_gpu"
    if [[ -f "$BENCH_SRC" ]]; then
        echo "[MICROBENCH] Building & running standalone GPU microbenchmark ($BENCH_SRC)..."
        if (( DRY_RUN == 1 )); then
            echo "  cmd: clang++ -O2 -std=c++17 -fobjc-arc -framework Foundation -framework Metal $BENCH_SRC -o $BENCH_BIN && $BENCH_BIN"
        else
            if clang++ -O2 -std=c++17 -fobjc-arc -framework Foundation -framework Metal \
                "$BENCH_SRC" -o "$BENCH_BIN" > "$OUT_DIR/u4_microbench_build.log" 2>&1; then
                "$BENCH_BIN" > "$OUT_DIR/u4_microbench.log" 2>&1 || echo "  WARN: bench_ultra_gpu exited non-zero"
                echo "  saved $OUT_DIR/u4_microbench.log"
            else
                echo "  WARN: bench_ultra_gpu compile failed (see $OUT_DIR/u4_microbench_build.log)"
            fi
        fi
    fi

    # 4b. Optional GPU Clock Sample during continuous c11 decode (--powermetrics)
    if (( DO_POWERMETRICS == 1 )); then
        echo "[POWERMETRICS] Sampling GPU clock (sudo powermetrics --samplers gpu_power -i 500) during c11 decode..."
        if (( DRY_RUN == 1 )); then
            echo "  cmd: sudo powermetrics --samplers gpu_power -i 200 -n 600 (during c11 -n_gen 1500 -runs 1 + bench_ultra_gpu --load 5)"
        else
            if sudo -v; then
                sudo powermetrics --samplers gpu_power -i 200 -n 600 > "$OUT_DIR/u4_powermetrics_gpu.log" 2>&1 &
                PM_PID=$!
                sleep 1
                PM_RC=0
                "$APP_BIN" -hybrid_full -autoexit -no_cache_mutations -NSAppSleepDisabled YES -ane_layers 0 -moe_cache_mib "$MOE_CACHE_MIB" \
                    -prompt c11 -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 16384 -n_gen 1500 -runs 1 \
                    > "$OUT_DIR/u4_powermetrics_c11.log" 2>&1 || PM_RC=$?
                echo "[EXIT_CODE] rc=$PM_RC" >> "$OUT_DIR/u4_powermetrics_c11.log"
                printf 'u4_powermetrics_c11\t%d\n' "$PM_RC" >> "$LAUNCHED_MANIFEST"
                if (( PM_RC != 0 )); then
                    LAUNCH_FAILURES=$(( LAUNCH_FAILURES + 1 ))
                    echo "  WARN: u4_powermetrics_c11 exited non-zero (rc=$PM_RC)"
                fi
                if ! grep -Fq "[NO_CACHE_MUTATIONS] enabled=1" "$OUT_DIR/u4_powermetrics_c11.log" 2>/dev/null; then
                    sudo kill -TERM "$PM_PID" 2>/dev/null || true
                    wait "$PM_PID" 2>/dev/null || true
                    echo "ERROR: u4_powermetrics_c11.log is missing [NO_CACHE_MUTATIONS] enabled=1 startup marker; aborting fail-closed." >&2
                    exit 2
                fi
                sleep 1
                sudo kill -TERM "$PM_PID" 2>/dev/null || true
                wait "$PM_PID" 2>/dev/null || true
                echo "  saved $OUT_DIR/u4_powermetrics_gpu.log"
                if [[ -x "$BENCH_BIN" ]]; then   # same sample under full load: the clock decode is compared with
                    sudo powermetrics --samplers gpu_power -i 200 -n 40 > "$OUT_DIR/u4_powermetrics_full.log" 2>&1 &
                    PM_PID=$!
                    "$BENCH_BIN" --load 5 || true
                    sudo kill -TERM "$PM_PID" 2>/dev/null || true
                    wait "$PM_PID" 2>/dev/null || true
                fi
            else
                echo "  WARN: sudo authentication failed; skipping powermetrics GPU clock sample"
            fi
        fi
    else
        echo "[INFO] Tip: add --powermetrics (or run 'sudo powermetrics --samplers gpu_power -i 500' during decode) to sample GPU clock MHz."
    fi

    # 4c. Alternating Decode A/B Matrix (Q4H_PROFILE_SITES=1 -> compare verify ms by rows & wall/busy ms, NOT just tok/s!)
    AB_COOL_DEC=$(( COOL_SEC < 10 ? COOL_SEC : 10 ))
    # Kernel settings are judged on verify time, two prompts are enough. Margins can only be judged on tok/s, where the text of
    # one prompt moves the result by several percent: more prompts, not more rounds (the text of a prompt repeats exactly).
    if (( DRY_RUN == 0 )); then sleep "$COOL_SEC"; fi   # the GPU tests above must not warm up the first launch
    AB_PROMPTS=("c11" "prose" "story" "tetris" "math")
    if (( QUICK == 1 )); then AB_PROMPTS=("c11"); fi

    echo ""
    echo "--- Phase 4c: Decode Alternating A/B ($AB_ROUNDS rounds x ${#AB_PROMPTS[@]} prompts, cool=${AB_COOL_DEC}s) ---"
    for (( r = 1; r <= AB_ROUNDS; r++ )); do
        for prompt in "${AB_PROMPTS[@]}"; do
            # Match actual per-chip defaults so no variant tests the default against itself:
            # - NAX Ultras (M5/M6 Ultra): default NSG=8, margins 1.4/2.8, chain=1, layout=0
            # - Non-NAX Ultras (M2/M3 Ultra): default NSG=4, margins 0.6/1.4, chain=1, layout=0
            # - M5 Max / M6: default layout=1, chain=1 (M6 also defaults margins 1.4/2.8)
            IS_NAX_CHIP=0; if [[ "$CHIP_BRAND" == *M5* || "$CHIP_BRAND" == *M6* ]]; then IS_NAX_CHIP=1; fi
            IS_NAX_ULTRA=0; if (( IS_NAX_CHIP == 1 )) && [[ "$CHIP_BRAND" == *Ultra* ]]; then IS_NAX_ULTRA=1; fi
            MARGIN_VAR="margin_14_28"; if (( IS_NAX_ULTRA == 1 )) || [[ "$CHIP_BRAND" == *M6* ]]; then MARGIN_VAR="margin_06_14"; fi
            NSG_VAR="nsg8"; if (( IS_NAX_ULTRA == 1 )); then NSG_VAR="nsg4"; fi
            CHAIN_VAR="chain0"
            LAYOUT_VAR="layout"; if [[ "$CHIP_BRAND" == *M6* || "$CHIP_BRAND" == *M5*Max* ]]; then LAYOUT_VAR="layout0"; fi
            AB_VARS=("base" "$CHAIN_VAR" "$NSG_VAR" "$LAYOUT_VAR" "vrow0" "$MARGIN_VAR")
            if [[ "$prompt" != "c11" && "$prompt" != "prose" ]]; then
                if (( r > 1 )); then continue; fi
                AB_VARS=("base" "$CHAIN_VAR" "$MARGIN_VAR")
            fi
            n_vars=${#AB_VARS[@]}
            for (( i = 0; i < n_vars; i++ )); do
                var="${AB_VARS[$(( (i + r - 1) % n_vars ))]}"
                var_env="Q4H_PROFILE_SITES=1"; var_args=()
                case "$var" in
                    chain0)       var_env="$var_env Q4H_GPU_CHAIN=0" ;;   # disable GPU-chained verify->accept->rollback||catchup->draft
                    chain1)       var_env="$var_env Q4H_GPU_CHAIN=1" ;;   # enable GPU-chained decode (opt-in on M1-M4)
                    nsg8)         var_env="$var_env Q4H_DENSE_NSG=8" ;;
                    nsg4)         var_env="$var_env Q4H_DENSE_NSG=4" ;;
                    layout)       var_env="$var_env Q4H_M6_LAYOUT=1" ;;   # layout per weight format, tuned on the M6
                    layout0)      var_env="$var_env Q4H_M6_LAYOUT=0" ;;   # disable per-format dense layout (default on M6/M5 Max)
                    vrow0)        var_env="$var_env Q4H_VROW=0" ;;        # only touches verifies of 2-4 rows: 5-8 rows must not move
                    margin_06_14) var_args=(-mtp_margin 0.6 -mtp_margin_hi 1.4) ;;
                    margin_14_28) var_args=(-mtp_margin 1.4 -mtp_margin_hi 2.8) ;;
                esac
                run_case_cool "$AB_COOL_DEC" "u4_dec_${prompt}_${var}_r${r}" "$var_env" \
                    -prompt "$prompt" -kv_fmt fp16 -mtp "$MTP_DEPTH" ${var_args[@]+"${var_args[@]}"} -max_ctx 16384 -n_gen 256 -runs 2
            done
        done
    done

    # 4d. Per-Buffer GPU Gap / Interval Trace (Q4H_SPLIT_COMMIT=1 vs 0, and Q4H_GPU_CHAIN toggle)
    echo ""
    echo "--- Phase 4d: Per-Buffer GPU Interval Trace (Q4H_SPLIT_COMMIT=1 vs 0, Q4H_GPU_CHAIN toggle) ---"
    run_case_cool "$AB_COOL_DEC" "u4_iv_c11_split1" \
        "Q4H_PROFILE_SITES=1 Q4H_PROFILE_IV=1 Q4H_SPLIT_COMMIT=1" \
        -prompt c11 -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 16384 -n_gen 256 -runs 1
    if [[ "$CHIP_BRAND" == *M5* || "$CHIP_BRAND" == *M6* ]]; then
        run_case_cool "$AB_COOL_DEC" "u4_iv_c11_chain0" \
            "Q4H_PROFILE_SITES=1 Q4H_PROFILE_IV=1 Q4H_SPLIT_COMMIT=1 Q4H_GPU_CHAIN=0" \
            -prompt c11 -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 16384 -n_gen 256 -runs 1
    else
        run_case_cool "$AB_COOL_DEC" "u4_iv_c11_chain1" \
            "Q4H_PROFILE_SITES=1 Q4H_PROFILE_IV=1 Q4H_SPLIT_COMMIT=1 Q4H_GPU_CHAIN=1" \
            -prompt c11 -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 16384 -n_gen 256 -runs 1
    fi
    run_case_cool "$AB_COOL_DEC" "u4_iv_c11_split0" \
        "Q4H_PROFILE_SITES=1 Q4H_PROFILE_IV=1 Q4H_SPLIT_COMMIT=0" \
        -prompt c11 -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 16384 -n_gen 256 -runs 1

    # 4e. Prefill INT8 Experts (6 vs 7 vs 15) & Chunk Cap (4224 vs 8192) Alternating A/B
    PF_AB_ROUNDS=$(( AB_ROUNDS < 2 ? AB_ROUNDS : 2 ))
    AB_COOL_PF=$(( COOL_SEC < 20 ? COOL_SEC : 20 ))
    echo ""
    echo "--- Phase 4e: Prefill INT8 Experts & Chunk Cap Alternating A/B ($PF_AB_ROUNDS rounds, cool=${AB_COOL_PF}s) ---"
    for (( r = 1; r <= PF_AB_ROUNDS; r++ )); do
        run_case_cool "$AB_COOL_DEC" "u4_pf4k_fp16_i8_6_r${r}" "Q4H_I8_PREFILL=6" \
            -prompt prefill4k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 16384 -n_gen 32 -runs 2
        run_case_cool "$AB_COOL_DEC" "u4_pf4k_fp16_i8_7_r${r}" "Q4H_I8_PREFILL=7" \
            -prompt prefill4k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 16384 -n_gen 32 -runs 2
        run_case_cool "$AB_COOL_DEC" "u4_pf4k_fp16_i8_15_r${r}" "Q4H_I8_PREFILL=15" \
            -prompt prefill4k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 16384 -n_gen 32 -runs 2
    done

    if (( SKIP_64K == 0 )); then
        for (( r = 1; r <= PF_AB_ROUNDS; r++ )); do
            run_case_cool "$AB_COOL_PF" "u4_pf64k_fp16_cap4224_i8_6_r${r}" "Q4H_RESIDENT_PF_CAP=4224 Q4H_I8_PREFILL=6" \
                -prompt prefill64k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 70000 -n_gen 32 -runs 2
            run_case_cool "$AB_COOL_PF" "u4_pf64k_fp16_cap4224_i8_7_r${r}" "Q4H_RESIDENT_PF_CAP=4224 Q4H_I8_PREFILL=7" \
                -prompt prefill64k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 70000 -n_gen 32 -runs 2
            run_case_cool "$AB_COOL_PF" "u4_pf64k_fp16_cap8192_i8_7_r${r}" "Q4H_RESIDENT_PF_CAP=8192 Q4H_I8_PREFILL=7" \
                -prompt prefill64k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 70000 -n_gen 32 -runs 2
            run_case_cool "$AB_COOL_PF" "u4_pf64k_fp16_cap8192_i8_6_r${r}" "Q4H_RESIDENT_PF_CAP=8192 Q4H_I8_PREFILL=6" \
                -prompt prefill64k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 70000 -n_gen 32 -runs 2
            run_case_cool "$AB_COOL_PF" "u4_pf64k_fp16_cap8192_i8_15_r${r}" "Q4H_RESIDENT_PF_CAP=8192 Q4H_I8_PREFILL=15" \
                -prompt prefill64k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 70000 -n_gen 32 -runs 2
            if [[ "$KV_ONLY" != "fp16" ]]; then
                run_case_cool "$AB_COOL_PF" "u4_pf64k_kv8_cap4224_i8_7_r${r}" "Q4H_RESIDENT_PF_CAP=4224 Q4H_I8_PREFILL=7" \
                    -prompt prefill64k -kv_fmt kv8 -mtp "$MTP_DEPTH" -max_ctx 70000 -n_gen 32 -runs 2
                run_case_cool "$AB_COOL_PF" "u4_pf64k_kv8_cap8192_i8_7_r${r}" "Q4H_RESIDENT_PF_CAP=8192 Q4H_I8_PREFILL=7" \
                    -prompt prefill64k -kv_fmt kv8 -mtp "$MTP_DEPTH" -max_ctx 70000 -n_gen 32 -runs 2
            fi
        done
    fi
fi

if (( DRY_RUN == 1 )); then
    echo "[DRY-RUN] Complete."
    exit 0
fi

# ---------------------------------------------------------------------------
# 4. Build copy-pasteable SUMMARY.md + privacy-sanitized profile_results.json
# ---------------------------------------------------------------------------
SUMMARY="$OUT_DIR/SUMMARY.md"
JSON_OUT="$OUT_DIR/profile_results.json"
SUMMARY_RC=0
python3 - "$OUT_DIR" "$SUMMARY" "$JSON_OUT" "$CHIP_BRAND" "$RAM_GB" "$GPU_INFO" "$OS_VER" "$OS_BUILD" "$POWER_INFO" "$GIT_SHA" "$GIT_BRANCH" "$GIT_DIRTY" "$MOE_CACHE_MIB" "$MTP_DEPTH" "$ACTUAL_BIN_SHA256" "$APP_SRC_DIRTY" "$BUILT_APP_SRC_DIRTY" "$BINARY_PROVENANCE" "$RUN_COUNT" "$LAUNCH_FAILURES" "$LAUNCH_SUCCESSES" "$RELEASE_MODE" <<'PY' || SUMMARY_RC=$?
import datetime, glob, json, os, re, sys

(out_dir, summary_path, json_path, chip, ram_gb_s, gpu_info, os_ver, os_build,
 power_info, git_sha, git_branch, git_dirty_s, moe_cache_s, mtp_s,
 bin_sha256, app_src_dirty_s, built_dirty_s, provenance, run_count_s, launch_failures_s, launch_successes_s, release_mode_s) = sys.argv[1:23]
release_mode = (release_mode_s == "1")

ram_gb = int(ram_gb_s)
git_dirty = int(git_dirty_s)
checkout_app_dirty = int(app_src_dirty_s)
built_app_dirty = int(built_dirty_s) if built_dirty_s.isdigit() else "unknown"
if (isinstance(built_app_dirty, int) and built_app_dirty > 0) or checkout_app_dirty > 0:
    app_src_dirty_status = "dirty"
    effective_app_dirty = built_app_dirty if (isinstance(built_app_dirty, int) and built_app_dirty > 0) else checkout_app_dirty
elif built_app_dirty == "unknown":
    app_src_dirty_status = "unknown"
    effective_app_dirty = "unknown"
else:
    app_src_dirty_status = "clean"
    effective_app_dirty = 0
run_count = int(run_count_s)
launch_failures = int(launch_failures_s)
launch_successes = int(launch_successes_s)
moe_cache_mib = int(moe_cache_s)
mtp_depth = int(mtp_s)
home_dir = os.path.expanduser("~")

def sanitize(s):
    if not s:
        return s
    if home_dir and home_dir != "/":
        s = s.replace(home_dir, "~")
    s = re.sub(r"/Users/[^/\s]+", "~", s)
    return s

def read(name):
    p = os.path.join(out_dir, name + ".log")
    return open(p, errors="replace").read() if os.path.exists(p) else ""

def parse_run(text, prefer_warm=True):
    tags = ["RUN2_WARM", "RUN1_COLD"] if prefer_warm else ["RUN1_COLD", "RUN2_WARM"]
    res = {}
    for tag in tags:
        m_pf = re.search(
            rf"\[{tag}\] prefill:\s*(\d+) tok in ([\d.]+) ms \(([\d.]+) t/s\).*"
            rf"split\(GpuL=([\d.]+) AneGdn=([\d.]+) AneQsa=([\d.]+) QsaM=([\d.]+) "
            rf"Pre=([\d.]+) Post=([\d.]+) Head=([\d.]+) MtpCu=([\d.]+)\).*thermal=(\S+)",
            text,
        )
        m_dec = re.search(
            rf"\[{tag}\] DECODE \([^)]+\):\s*(\d+) tok in ([\d.]+) ms -> ([\d.]+) tok/s "
            rf"\(med_cyc=([\d.]+) ms\) \| first_cyc=([\d.]+) ms max_cyc=([\d.]+) ms \| "
            rf"fp=([\d.]+) MB \| avail=([\d.]+) MB \| comp=([\d.]+) MB.*wired=([\d.]+)% \| thermal=(\S+)",
            text,
        )
        m_mtp = re.search(
            rf"\[{tag}\] MTP(\d+) STATS \| cycles=(\d+) drafted=(\d+) accepted=(\d+) \(([\d.]+)%\) \| "
            rf"committed=([\d.]+) tok/cyc \| pos_acc=\(([^)]+)\) \| mtp=([\d.]+) ms/cyc",
            text,
        )
        m_pk = re.search(rf"\[{tag}\] PASSKEY (\S+)", text)
        m_hash = re.search(rf"\[{tag}\] WORK .*token_hash=([0-9a-fA-F]+)", text)
        if m_pf or m_dec:
            res["tag"] = tag
            if m_hash:
                res["token_hash"] = m_hash.group(1)
            if m_pf:
                res["pf_tok"] = int(m_pf.group(1))
                res["pf_ms"] = float(m_pf.group(2))
                res["pf_tps"] = float(m_pf.group(3))
                res["pf_split_ms"] = {
                    "gpu_l": float(m_pf.group(4)),
                    "ane_gdn": float(m_pf.group(5)),
                    "ane_qsa": float(m_pf.group(6)),
                    "qsa_m": float(m_pf.group(7)),
                    "head": float(m_pf.group(10)),
                    "mtp_cu": float(m_pf.group(11)),
                }
                res["pf_thermal"] = m_pf.group(12)
            if m_dec:
                res["dec_tok"] = int(m_dec.group(1))
                res["dec_ms"] = float(m_dec.group(2))
                res["dec_tps"] = float(m_dec.group(3))
                res["med_cyc"] = float(m_dec.group(4))
                res["first_cyc"] = float(m_dec.group(5))
                res["max_cyc"] = float(m_dec.group(6))
                res["fp_mb"] = float(m_dec.group(7))
                res["avail_mb"] = float(m_dec.group(8))
                res["comp_mb"] = float(m_dec.group(9))
                res["wired_pct"] = float(m_dec.group(10))
                res["dec_thermal"] = m_dec.group(11)
            if m_mtp:
                res["mtp"] = int(m_mtp.group(1))
                res["cycles"] = int(m_mtp.group(2))
                res["drafted"] = int(m_mtp.group(3))
                res["accepted"] = int(m_mtp.group(4))
                res["acc_pct"] = float(m_mtp.group(5))
                res["tok_cyc"] = float(m_mtp.group(6))
                res["pos_acc"] = m_mtp.group(7)
                res["pos_acc_list"] = [float(x) for x in m_mtp.group(7).split(",") if x.strip()]
                res["mtp_ms"] = float(m_mtp.group(8))
            if m_pk:
                res["passkey"] = m_pk.group(1)
            break
    return res

# Parse GPU info fields cleanly
gpu_model = ""
gpu_cores = None
metal_support = ""
for part in gpu_info.split("|"):
    if "=" in part:
        k, v = [x.strip() for x in part.split("=", 1)]
        if "Chipset Model" in k:
            gpu_model = v
        elif "Total Number of Cores" in k:
            try:
                gpu_cores = int(v)
            except ValueError:
                pass
        elif "Metal Support" in k:
            metal_support = v

# Startup banner from first available log
banner = []
nax_enabled = None
first_logs = sorted(
    glob.glob(os.path.join(out_dir, "p1_*.log"))
    + glob.glob(os.path.join(out_dir, "p2_*.log"))
    + glob.glob(os.path.join(out_dir, "u4_dec_*.log"))
    + glob.glob(os.path.join(out_dir, "u4_pf*.log"))
)
if first_logs:
    t0 = open(first_logs[0], errors="replace").read()
    for ln in t0.splitlines():
        if any(k in ln for k in [
            "Metal4 NAX=", "INT8 prefill:", "two-stage", "exact-row", "draft loop",
            "Ultra ", "wide resident prefill", "fused GDN", "v026 ", "context copy:", "layer-39 trim:",
            "WARN", "GPU:", "resident", "HEAD1B", "OS:", "M3 Ultra", "sparse"
        ]):
            banner.append(sanitize(ln))
            m_nax = re.search(r"Metal4 NAX=(\d+)", ln)
            if m_nax:
                nax_enabled = (m_nax.group(1) == "1")
    banner = banner[:40]

# Validate EVERY required launch for exit code, guard marker, fatal errors, and expected positive metrics
metric_failures = []
launched_cases = []
manifest_path = os.path.join(out_dir, ".launched_cases")
if os.path.exists(manifest_path):
    for ln in open(manifest_path, errors="replace"):
        parts = ln.strip().split("\t")
        if len(parts) == 2:
            launched_cases.append((parts[0], int(parts[1])))

if run_count == 0 or not launched_cases:
    metric_failures.append(f"no model launches executed (run_count={run_count}, manifest={len(launched_cases)})")

for case_name, case_rc in launched_cases:
    txt = read(case_name)
    if case_rc != 0:
        metric_failures.append(f"{case_name}: non-zero exit_code={case_rc}")
        continue
    if "[NO_CACHE_MUTATIONS] enabled=1" not in txt:
        metric_failures.append(f"{case_name}: missing [NO_CACHE_MUTATIONS] enabled=1 marker")
    if "ERROR in full hybrid engine:" in txt or "[q4h] FATAL:" in txt:
        metric_failures.append(f"{case_name}: engine error/fatal reported despite exit 0")
    prefer_warm = not (case_name.startswith("p3_") or case_name.startswith("u4_iv_") or case_name == "u4_powermetrics_c11")
    pr = parse_run(txt, prefer_warm=prefer_warm)
    need_pf = case_name.startswith("p2_") or case_name.startswith("p3_prof_pf") or case_name.startswith("u4_pf")
    need_dec = not case_name.startswith("p3_prof_pf")
    if need_pf and not (pr.get("pf_tok", 0) > 0 and pr.get("pf_tps", 0) > 0):
        metric_failures.append(f"{case_name}: missing/zero prefill metrics (exit 0 without expected prefill output)")
    if need_dec and not (pr.get("dec_tok", 0) > 0 and pr.get("dec_tps", 0) > 0):
        metric_failures.append(f"{case_name}: missing/zero decode metrics (exit 0 without expected decode output)")

profile_failed = (launch_failures > 0 or run_count == 0 or len(metric_failures) > 0)

# Structured JSON payload (sanitized, safe to email or upload publicly)
payload = {
    "schema_version": 1,
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "system": {
        "chip_brand": chip,
        "gpu_model": gpu_model or chip,
        "gpu_cores": gpu_cores,
        "metal_support": metal_support,
        "ram_gb": ram_gb,
        "os_version": os_ver,
        "os_build": os_build,
        "power_mode": power_info,
    },
    "build": {
        "git_sha": git_sha,
        "git_branch": git_branch,
        "git_dirty": git_dirty,
        "app_src_dirty": effective_app_dirty,
        "built_app_src_dirty": built_app_dirty,
        "checkout_app_src_dirty": checkout_app_dirty,
        "app_src_dirty_status": app_src_dirty_status,
        "binary_provenance": provenance,
        "bin_sha256": bin_sha256,
        "run_count": run_count,
        "launch_failures": launch_failures,
        "launch_successes": launch_successes,
        "metric_failures": len(metric_failures),
        "failed": profile_failed,
        "moe_cache_mib": moe_cache_mib,
        "mtp_depth": mtp_depth,
        "mode": "release" if release_mode else "profile",
        "nax_enabled": nax_enabled,
        "startup_banner": banner,
    },
    "validation": {
        "passed": (not profile_failed),
        "launch_failures": launch_failures,
        "metric_failures": len(metric_failures),
        "failures": metric_failures,
    },
    "decode": [],
    "prefill": [],
    "gpu_profiles": {},
}

lines = []
lines.append(f"# ANEMLL Forge Mac GPU Profile — {chip} ({ram_gb} GB)")
lines.append("")
if profile_failed:
    lines.append(f"> **PROFILE FAILED:** `launch_failures={launch_failures}`, `metric_failures={len(metric_failures)}`, `launch_successes={launch_successes}`, `runs={run_count}`. Do **NOT** share incomplete or `0.0 tok/s` results.")
    for mf in metric_failures[:20]:
        lines.append(f"> - `FAIL`: {mf}")
else:
    lines.append("> **To share results:** attach `profile_results.json` (privacy-sanitized, no personal paths or hostnames) or paste this `SUMMARY.md`.")
lines.append("")
lines.append("## System & Build")
lines.append(f"- **Chip / RAM:** {chip} / {ram_gb} GB")
lines.append(f"- **GPU:** {gpu_info}")
lines.append(f"- **macOS:** {os_ver} ({os_build})")
lines.append(f"- **Power:** {power_info}")
lines.append(f"- **Repo Commit:** `{git_sha}` (`{git_branch}`, dirty={git_dirty}, app_src_dirty={effective_app_dirty} [built={built_app_dirty}, checkout={checkout_app_dirty}, status={app_src_dirty_status}])")
lines.append(f"- **Provenance / Binary SHA-256:** `{provenance}` | `{bin_sha256}`")
lines.append(f"- **MoE Cache / MTP:** {moe_cache_mib} MiB / MTP{mtp_depth}")
lines.append("")

if banner:
    lines.append("## Startup & Feature Banner")
    lines.append("```text")
    lines.extend(banner)
    lines.append("```")
    lines.append("")

# Phase 1: Decode
p1_logs = sorted(glob.glob(os.path.join(out_dir, "p1_*.log")))
if p1_logs:
    lines.append("## Phase 1 — Decode Sweep (Warm)")
    lines.append("| Case | Decode tok/s | med_cyc (ms) | committed tok/cyc | accept % | MTP (ms/cyc) | pos_acc (1..5) | thermal |")
    lines.append("|---|---:|---:|---:|---:|---:|---|---|")
    for p in p1_logs:
        name = os.path.basename(p)[:-4].replace("p1_decode_", "")
        r = parse_run(open(p, errors="replace").read())
        m_p1 = re.match(r"^(.+)_(fp16|kv8)_mtp\d+$", name)
        if m_p1:
            prompt_k, kv_k = m_p1.group(1), m_p1.group(2)
        else:
            parts = name.split("_")
            prompt_k = parts[0] if len(parts) > 0 else name
            kv_k = parts[1] if len(parts) > 1 else ""
        payload["decode"].append({
            "case": name,
            "prompt": prompt_k,
            "kv_fmt": kv_k,
            "mtp": r.get("mtp", mtp_depth),
            "tag": r.get("tag"),
            "decode_tok_s": r.get("dec_tps"),
            "med_cyc_ms": r.get("med_cyc"),
            "first_cyc_ms": r.get("first_cyc"),
            "max_cyc_ms": r.get("max_cyc"),
            "committed_tok_per_cyc": r.get("tok_cyc"),
            "accept_pct": r.get("acc_pct"),
            "mtp_ms_per_cyc": r.get("mtp_ms"),
            "pos_acc": r.get("pos_acc_list", []),
            "footprint_mb": r.get("fp_mb"),
            "compressed_mb": r.get("comp_mb"),
            "wired_pct": r.get("wired_pct"),
            "token_hash": r.get("token_hash"),
            "thermal": r.get("dec_thermal"),
        })
        lines.append(
            f"| `{name}` | {r.get('dec_tps', 0):.1f} | {r.get('med_cyc', 0):.2f} | "
            f"{r.get('tok_cyc', 0):.2f} | {r.get('acc_pct', 0):.1f}% | "
            f"{r.get('mtp_ms', 0):.2f} | `{r.get('pos_acc', '-')}` | {r.get('dec_thermal', '-')} |"
        )
    lines.append("")

# Phase 2: Prefill (sorted numerically by context length: 4k -> 16k -> 32k -> 64k)
def pf_sort_key(path):
    base = os.path.basename(path)
    m = re.search(r"prefill(\d+)k", base)
    return (int(m.group(1)) if m else 999999, base)

p2_logs = sorted(glob.glob(os.path.join(out_dir, "p2_*.log")), key=pf_sort_key)
if p2_logs:
    lines.append("## Phase 2 — Prefill Sweep (Warm)")
    lines.append("| Case | Prompt tok | Prefill ms | Prefill tok/s | Post-PF Decode tok/s | PASSKEY | thermal |")
    lines.append("|---|---:|---:|---:|---:|---|---|")
    for p in p2_logs:
        name = os.path.basename(p)[:-4].replace("p2_", "")
        r = parse_run(open(p, errors="replace").read())
        payload["prefill"].append({
            "case": name,
            "kv_fmt": "kv8" if "_kv8_" in name else "fp16",
            "i8_prefill": 15 if name.endswith("i8_15") else "default",
            "tag": r.get("tag"),
            "prompt_tokens": r.get("pf_tok"),
            "prefill_ms": r.get("pf_ms"),
            "prefill_tok_s": r.get("pf_tps"),
            "post_prefill_decode_tok_s": r.get("dec_tps"),
            "passkey": r.get("passkey"),
            "token_hash": r.get("token_hash"),
            "split_ms": r.get("pf_split_ms"),
            "thermal": r.get("pf_thermal"),
        })
        lines.append(
            f"| `{name}` | {r.get('pf_tok', 0)} | {r.get('pf_ms', 0):.1f} | "
            f"**{r.get('pf_tps', 0):.1f}** | {r.get('dec_tps', 0):.1f} | "
            f"{r.get('passkey', '-')} | {r.get('pf_thermal', '-')} |"
        )
    lines.append("")

if release_mode:
    dec_map = {(d["prompt"], d["kv_fmt"]): d for d in payload["decode"]}
    pf_map = {}
    for p in payload["prefill"]:
        m_ctx = re.search(r"prefill(\d+k)", p["case"])
        if m_ctx:
            pf_map[(m_ctx.group(1), p["kv_fmt"])] = p
    has_code_edit = any(k[0] == "code_edit" for k in dec_map)
    ce_hdr = " code_edit (tok/s) |" if has_code_edit else ""
    ce_sep = "---:|" if has_code_edit else ""
    card = [
        f"## Release Speed Card — {chip} ({gpu_cores or '?'}c, {ram_gb} GB) @ `{git_sha}`",
        "",
        f"| KV | c11 (tok/s) | tetris (tok/s) | prose (tok/s) | math (tok/s) |{ce_hdr} 4K PF / Dec | 16K PF / Dec | 32K PF / Dec | 64K PF / Dec | PASSKEY |",
        f"|---|---:|---:|---:|---:|{ce_sep}---|---|---|---|---|",
    ]
    for kv in ("fp16", "kv8"):
        if not any(k[1] == kv for k in dec_map) and not any(k[1] == kv for k in pf_map):
            continue
        def fd(pr):
            d = dec_map.get((pr, kv))
            return f"{d['decode_tok_s']:.1f}" if d and d.get("decode_tok_s") else "-"
        def fp(ctx):
            p = pf_map.get((ctx, kv))
            if not p or not p.get("prefill_tok_s"):
                return "-"
            dec_s = f"{p['post_prefill_decode_tok_s']:.1f}" if p.get("post_prefill_decode_tok_s") else "-"
            return f"{p['prefill_tok_s']:.1f} / {dec_s}"
        pks = [pf_map[(c, kv)].get("passkey") for c in ("4k", "16k", "32k", "64k") if (c, kv) in pf_map]
        pk_str = f"{sum(1 for x in pks if x == 'PASS')}/{len(pks)} PASS" if pks else "-"
        ce_val = f" {fd('code_edit')} |" if has_code_edit else ""
        card.append(
            f"| `{kv.upper()}` | {fd('c11')} | {fd('tetris')} | {fd('prose')} | {fd('math')} |{ce_val} "
            f"{fp('4k')} | {fp('16k')} | {fp('32k')} | {fp('64k')} | {pk_str} |"
        )
    card.append("")
    lines.extend(card)
    with open(os.path.join(out_dir, "RELEASE_CARD.md"), "w") as cf:
        cf.write("\n".join(card))

# Phase 3: Deep GPU stage breakdowns (structured JSON + Markdown excerpts)
if not release_mode:
    lines.append("## Phase 3 — GPU Stage Breakdowns")

# 3a. Decode sites
txt_sites = read("p3_prof_decode_sites_fp16")
if txt_sites:
    cyc_rows = []
    for m in re.finditer(
        r"decode gpu per cycle: wall ([\d.]+) ms, busy ([\d.]+) \(longest buffer ([\d.]+)\), "
        r"begin to first start ([\d.]+), gaps <0\.5 ms ([\d.]+), longer gaps ([\d.]+), "
        r"last end to next begin ([\d.]+) \| ([\d.]+) buffers, ([\d.]+) gaps, T ([\d.]+)",
        txt_sites,
    ):
        cyc_rows.append({
            "wall_ms": float(m.group(1)),
            "busy_ms": float(m.group(2)),
            "longest_buf_ms": float(m.group(3)),
            "lead_ms": float(m.group(4)),
            "gaps_lt_0_5ms": float(m.group(5)),
            "gaps_ge_0_5ms": float(m.group(6)),
            "tail_ms": float(m.group(7)),
            "buffers": float(m.group(8)),
            "gaps": float(m.group(9)),
            "avg_T": float(m.group(10)),
        })
    verify_rows = {}
    for m in re.finditer(r"verify ms by rows:([^\n]+)", txt_sites):
        for kv in re.finditer(r"(\d+)=([\d.]+)\((\d+)\)", m.group(1)):
            verify_rows[kv.group(1)] = {"ms": float(kv.group(2)), "n": int(kv.group(3))}
    payload["gpu_profiles"]["decode_sites"] = {
        "cycles_20x": cyc_rows,
        "verify_ms_by_rows": verify_rows,
    }

# 3b. Decode 40L + MTP 1-step
txt_40l = read("p3_prof_decode_40l_mtp_fp16")
if txt_40l:
    samples_40l = []
    for m in re.finditer(
        r"\[PROFILE_40L T=(\d+)\] prefix=([\d.]+) gdn_mm=([\d.]+) gdn_rec=([\d.]+) "
        r"qsa_mm=([\d.]+) qsa_att=([\d.]+) comb_hc=([\d.]+) router=([\d.]+) "
        r"shexp=([\d.]+) moe_gu=([\d.]+) moe_dn=([\d.]+) \| sum=([\d.]+) ms",
        txt_40l,
    ):
        samples_40l.append({
            "T": int(m.group(1)),
            "prefix": float(m.group(2)),
            "gdn_mm": float(m.group(3)),
            "gdn_rec": float(m.group(4)),
            "qsa_mm": float(m.group(5)),
            "qsa_att": float(m.group(6)),
            "comb_hc": float(m.group(7)),
            "router": float(m.group(8)),
            "shexp": float(m.group(9)),
            "moe_gu": float(m.group(10)),
            "moe_dn": float(m.group(11)),
            "sum": float(m.group(12)),
        })
    by_t = {}
    if samples_40l:
        keys = [k for k in samples_40l[0] if k != "T"]
        for t_val in sorted({s["T"] for s in samples_40l}):
            grp = [s for s in samples_40l if s["T"] == t_val]
            entry = {"n_samples": len(grp)}
            for k in keys:
                entry[k] = round(sum(x[k] for x in grp) / len(grp), 3)
            by_t[str(t_val)] = entry
    mtp_stages = {}
    mtp_total_us = None
    for m in re.finditer(r"\[MTP_STAGE\] (\S+)\s+=\s+([\d.]+) us", txt_40l):
        if m.group(1) == "TOTAL":
            mtp_total_us = float(m.group(2))
        else:
            mtp_stages[m.group(1)] = float(m.group(2))
    m_tot = re.search(r"\[MTP_STAGE\] TOTAL 1-step\s+=\s+([\d.]+) us", txt_40l)
    if m_tot:
        mtp_total_us = float(m_tot.group(1))
    payload["gpu_profiles"]["decode_40l_ms"] = {
        "by_T": by_t,
        "samples": samples_40l,
    }
    payload["gpu_profiles"]["mtp_1step_us"] = {
        "stages": mtp_stages,
        "total_us": mtp_total_us,
        "total_7x_ms": round(mtp_total_us * 7e-3, 3) if mtp_total_us else None,
    }

# 3c. Prefill 4K stages
def parse_pf_stages(txt):
    stages = {}
    for m in re.finditer(r"\[PF_STAGE T=\d+\] (\S+)\s+=\s+([\d.]+) ms", txt):
        stages[m.group(1)] = float(m.group(2))
    out = {"stages_ms": stages}
    m_lt = re.search(r"trunk by layer type: GDN x30 = ([\d.]+) ms, QSA x10 = ([\d.]+) ms", txt)
    if m_lt:
        out["gdn_30l_ms"] = float(m_lt.group(1))
        out["qsa_10l_ms"] = float(m_lt.group(2))
    m_busy = re.search(r"gpu busy buffers=(\d+) union_s=([\d.]+) sum_s=([\d.]+) span_s=([\d.]+)", txt)
    if m_busy:
        out["gpu_busy"] = {
            "buffers": int(m_busy.group(1)),
            "union_s": float(m_busy.group(2)),
            "sum_s": float(m_busy.group(3)),
            "span_s": float(m_busy.group(4)),
        }
    m_sites = re.search(r"\[q4h_m4\] gpu sites([^\n]+)", txt)
    if m_sites:
        sites = {}
        for sm in re.finditer(r"(\d+):([^=\s]+)=([\d.]+)", m_sites.group(1)):
            sites[sm.group(2)] = float(sm.group(3))
        if sites:
            out["gpu_sites_ms"] = sites
    return out

pf4k_def = read("p3_prof_pf4k_i8def")
pf4k_15 = read("p3_prof_pf4k_i8_15")
if pf4k_def or pf4k_15:
    payload["gpu_profiles"]["prefill_4k"] = {}
    if pf4k_def:
        payload["gpu_profiles"]["prefill_4k"]["default"] = parse_pf_stages(pf4k_def)
    if pf4k_15:
        payload["gpu_profiles"]["prefill_4k"]["i8_15"] = parse_pf_stages(pf4k_15)

pf64k_sites = read("p3_prof_pf64k_sites_i8_15")
if pf64k_sites:
    d64 = parse_pf_stages(pf64k_sites)
    r64 = parse_run(pf64k_sites, prefer_warm=False)
    d64["prefill_ms"] = r64.get("pf_ms")
    d64["prefill_tok_s"] = r64.get("pf_tps")
    payload["gpu_profiles"]["prefill_64k_sites_i8_15"] = d64

qsa_rep = {}
for qname, key in [
    ("p3_prof_pf64k_qsa_scores", "scores_5x_ms"),
    ("p3_prof_pf64k_qsa_select", "select_5x_ms"),
    ("p3_prof_pf64k_qsa_attend", "attend_5x_ms"),
]:
    t = read(qname)
    if t:
        r = parse_run(t, prefer_warm=False)
        qsa_rep[key] = r.get("pf_ms")
if qsa_rep:
    payload["gpu_profiles"]["qsa_repeat_64k"] = qsa_rep

def add_extract(title, log_name, patterns):
    txt = read(log_name)
    if not txt:
        return
    matched = [sanitize(ln) for ln in txt.splitlines() if any(p in ln for p in patterns)]
    if not matched:
        return
    lines.append(f"### {title}")
    lines.append("```text")
    lines.extend(matched)
    lines.append("```")
    lines.append("")

add_extract(
    "Decode GPU Busy vs Idle Gaps & Verify Latency (Q4H_PROFILE_SITES=1)",
    "p3_prof_decode_sites_fp16",
    ["decode gpu per cycle:", "verify ms by rows:", "DECODE (", "MTP7 STATS", "MTP5 STATS", "PROFILE/CYC", "METAL/CYC"],
)
add_extract(
    "40-Layer Verify & 1-Step MTP Drafter Stages (Q4H_PROFILE_40L + Q4H_PROFILE_MTP)",
    "p3_prof_decode_40l_mtp_fp16",
    ["[PROFILE_40L", "[PROFILE_MTP", "[MTP_STAGE]"],
)
if not release_mode and not payload["gpu_profiles"].get("decode_40l_ms", {}).get("samples") and not payload["gpu_profiles"].get("mtp_1step_us", {}).get("stages"):
    if moe_cache_mib < 10240:
        lines.append(f"- *40-Layer Verify & 1-Step MTP Drafter Stages:* N/A on non-resident SSD-streaming cache (`moe_cache={moe_cache_mib} MiB < 10240 MiB`).")
        lines.append("")
    elif txt_40l:
        lines.append("- *40-Layer Verify & 1-Step MTP Drafter Stages:* no `[PROFILE_40L]`/`[PROFILE_MTP]` lines emitted (non-resident expert path).")
        lines.append("")
add_extract(
    "4K Prefill GPU Stages — Default I8 (Q4H_PROFILE_PF=1)",
    "p3_prof_pf4k_i8def",
    ["INT8 prefill:", "[PROFILE_PF", "[PF_STAGE", "trunk by layer type:", "gpu busy buffers=", "gpu idle gaps:", "gpu sites", "prefill:"],
)
add_extract(
    "4K Prefill GPU Stages — Q4H_I8_PREFILL=15 (Q4H_PROFILE_PF=1)",
    "p3_prof_pf4k_i8_15",
    ["INT8 prefill:", "[PROFILE_PF", "[PF_STAGE", "trunk by layer type:", "gpu busy buffers=", "gpu idle gaps:", "gpu sites", "prefill:"],
)
add_extract(
    "64K Prefill GDN vs QSA Split & Idle Gaps — Q4H_I8_PREFILL=15",
    "p3_prof_pf64k_sites_i8_15",
    ["trunk by layer type:", "gpu busy buffers=", "gpu idle gaps:", "gpu sites", "prefill:"],
)

for qname, qtitle in [
    ("p3_prof_pf64k_qsa_scores", "64K QSA Repeat: Index Scores (5x)"),
    ("p3_prof_pf64k_qsa_select", "64K QSA Repeat: Block Select (5x)"),
    ("p3_prof_pf64k_qsa_attend", "64K QSA Repeat: Sparse Attend (5x)"),
]:
    add_extract(qtitle, qname, ["prefill:"])

# Phase 4: Ultra Deep Diagnostic & Alternating A/B Suite
def parse_sites_summary(txt):
    cyc_rows = []
    for m in re.finditer(
        r"decode gpu per cycle: wall ([\d.]+) ms, busy ([\d.]+) \(longest buffer ([\d.]+)\), "
        r"begin to first start ([\d.]+), gaps <0\.5 ms ([\d.]+), longer gaps ([\d.]+), "
        r"last end to next begin ([\d.]+) \| ([\d.]+) buffers, ([\d.]+) gaps, T ([\d.]+)",
        txt,
    ):
        cyc_rows.append({
            "wall_ms": float(m.group(1)),
            "busy_ms": float(m.group(2)),
            "longest_buf_ms": float(m.group(3)),
            "lead_ms": float(m.group(4)),
            "gaps_lt_0_5ms": float(m.group(5)),
            "gaps_ge_0_5ms": float(m.group(6)),
            "tail_ms": float(m.group(7)),
            "buffers": float(m.group(8)),
            "gaps": float(m.group(9)),
            "avg_T": float(m.group(10)),
        })
    # Drop first cold 20-cycle window if >= 2 windows exist (warm steady-state)
    warm_cyc = cyc_rows[1:] if len(cyc_rows) >= 2 else cyc_rows
    cyc_avg = {}
    if warm_cyc:
        for k in ["wall_ms", "busy_ms", "lead_ms", "gaps_lt_0_5ms", "gaps_ge_0_5ms", "tail_ms", "avg_T"]:
            cyc_avg[k] = round(sum(c[k] for c in warm_cyc) / len(warm_cyc), 3)
    # The printed means cover the whole launch: take out what was printed before the cold run ended.
    def last_rows(s):
        found = re.findall(r"verify ms by rows:([^\n]+)", s)
        return {k: (float(ms), int(n)) for k, ms, n in re.findall(r"(\d+)=([\d.]+)\((\d+)\)", found[-1])} if found else {}
    total = last_rows(txt)
    cold = last_rows(txt.split("[RUN1_COLD] DECODE")[0]) if "[RUN2_WARM] DECODE" in txt else {}
    verify_rows = {}
    for k, (ms, n) in total.items():
        ms0, n0 = cold.get(k, (0.0, 0))
        if n > n0:
            verify_rows[k] = {"ms": round((ms * n - ms0 * n0) / (n - n0), 2), "n": n - n0}
    return cyc_avg, verify_rows

def pool_rows(launches):
    acc = {}
    for x in launches:
        for k, v in x["verify_ms_by_rows"].items():
            a = acc.setdefault(k, [0.0, 0]); a[0] += v["ms"] * v["n"]; a[1] += v["n"]
    return {k: (a / n, n) for k, (a, n) in acc.items()}

def verify_change(launches, base):
    """Verify ms against base at base's row mix: does not move when the text changes."""
    a, b = pool_rows(launches), pool_rows(base)
    ks = [k for k in b if k in a and a[k][1] >= 3 and b[k][1] >= 3]
    n = sum(b[k][1] for k in ks)
    return sum((a[k][0] - b[k][0]) * b[k][1] for k in ks) / n if n else None

def drop_slow(launches):
    """Launches of one setting on one prompt produce the same text, so their verify times must agree: leave out those >3% above the fastest."""
    def mean(x):
        n = sum(v["n"] for v in x["verify_ms_by_rows"].values())
        return sum(v["ms"] * v["n"] for v in x["verify_ms_by_rows"].values()) / n if n else None
    ms = [mean(x) for x in launches]
    best = min((m for m in ms if m), default=None)
    return [x for x, m in zip(launches, ms) if best is None or m is None or m <= 1.03 * best]

def gpu_clock(txt):
    """Median GPU MHz over the samples in which the GPU was busy at least half of the time."""
    v = []
    for part in txt.split("*** Sampled system activity"):
        f, a = re.search(r"GPU HW active frequency:\s*([\d.]+) MHz", part), re.search(r"GPU HW active residency:\s*([\d.]+)%", part)
        if f and a and float(a.group(1)) >= 50: v.append(float(f.group(1)))
    v.sort()
    return (v[len(v) // 2], v[0], v[-1], len(v)) if v else None

u4_micro = read("u4_microbench")
u4_pm = read("u4_powermetrics_gpu")
u4_dec_logs = sorted(glob.glob(os.path.join(out_dir, "u4_dec_*.log")))
u4_iv_logs = sorted(glob.glob(os.path.join(out_dir, "u4_iv_*.log")))
u4_pf_logs = sorted(glob.glob(os.path.join(out_dir, "u4_pf*.log")))

if u4_micro or u4_pm or u4_dec_logs or u4_iv_logs or u4_pf_logs:
    payload["ultra_ab"] = {}
    lines.append("## Phase 4 — Ultra Deep Diagnostic & Alternating A/B Suite")
    lines.append("")

    if u4_micro:
        payload["ultra_ab"]["microbench_raw"] = sanitize(u4_micro).strip()
        lines.append("### 4a. Standalone GPU Microbenchmark (Handoff, Read BW, Barriers, NSG)")
        lines.append("```text")
        lines.extend(sanitize(u4_micro).strip().splitlines())
        lines.append("```")
        lines.append("")

    if u4_pm:
        pm_lines = [
            sanitize(ln.strip()) for ln in u4_pm.splitlines()
            if any(k in ln for k in ["GPU HW active frequency", "GPU HW active residency", "GPU Power", "GPU idle residency"])
        ]
        payload["ultra_ab"]["powermetrics_gpu"] = pm_lines
        lines.append("### 4b. GPU Clock & Residency During c11 Decode (`powermetrics`)")
        for label, log in (("decode", u4_pm), ("full load", read("u4_powermetrics_full"))):
            c = gpu_clock(log or "")
            lines.append(f"- {label}: " + (f"median **{c[0]:.0f} MHz** (lowest {c[1]:.0f}, highest {c[2]:.0f}, {c[3]} busy samples)" if c else "no busy samples"))
        lines.append("")

    if u4_dec_logs:
        # Group by (prompt, variant) across rounds
        grouped = {}
        variant_order = ["base", "chain0", "chain1", "nsg4", "nsg8", "nsg16", "layout", "layout0", "vrow0", "hc_vrow0", "margin_06_14", "margin_14_28"]
        for p in u4_dec_logs:
            base_name = os.path.basename(p)[:-4]
            m = re.match(r"u4_dec_([^_]+)_(.+)_r(\d+)$", base_name)
            if not m:
                continue
            prompt_k, var_k, r_idx = m.group(1), m.group(2), int(m.group(3))
            txt = open(p, errors="replace").read()
            if "[DISTURBED]" in txt:
                lines.append(f"> left out `{base_name}`: another Forge app was running. Repeat it.")
                continue
            r = parse_run(txt)
            cyc_avg, vrows = parse_sites_summary(txt)
            grouped.setdefault(prompt_k, {}).setdefault(var_k, []).append({
                "round": r_idx,
                "decode_tok_s": r.get("dec_tps"),
                "med_cyc_ms": r.get("med_cyc"),
                "committed_tok_per_cyc": r.get("tok_cyc"),
                "accept_pct": r.get("acc_pct"),
                "token_hash": r.get("token_hash"),
                "thermal": r.get("dec_thermal"),
                "cyc_avg": cyc_avg,
                "verify_ms_by_rows": vrows,
            })
        payload["ultra_ab"]["decode_ab"] = grouped
        used = {pk: {vk: drop_slow(xs) for vk, xs in g.items()} for pk, g in grouped.items()}
        slow = [f"{pk} {vk} r{x['round']}" for pk, g in grouped.items() for vk, xs in g.items() for x in xs if x not in used[pk][vk]]
        single = max((len(xs) for g in grouped.values() for xs in g.values()), default=0) < 2
        grouped = used
        lines.append("### 4c. Decode Alternating A/B (Compare `verify ms` & `wall/busy ms`, NOT just `tok/s`!)")
        if slow:
            lines.append(f"> left out, more than 3% slower than another launch of the same setting: {', '.join(slow)}")
        if single:
            lines.append("> **One round only: a launch slowed down by something else on the Mac looks like a slower setting. Use at least 2 rounds to decide.**")
        lines.append("> Settings marked `hash!=base` change greedy text, which shifts `tok/cyc` and `tok/s` independently of kernel speed.")
        lines.append("")
        for prompt_k in sorted(grouped.keys()):
            lines.append(f"#### Prompt: `{prompt_k}` (mean across alternating rounds)")
            lines.append("| Variant | n | T=2 (ms) | T=3 (ms) | T=4 (ms) | T=5 (ms) | T=6 (ms) | T=8 (ms) | verify change (ms, same rows) | wall (ms/cyc) | busy (ms/cyc) | tok/cyc | tok/s | hash |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
            base_hashes = {x.get("token_hash") for x in grouped[prompt_k].get("base", []) if x.get("token_hash")}
            base_hash = next(iter(base_hashes), None)
            ordered_vars = [v for v in variant_order if v in grouped[prompt_k]] + [v for v in sorted(grouped[prompt_k]) if v not in variant_order]
            for var_k in ordered_vars:
                runs = grouped[prompt_k][var_k]
                def mean_v(t_key):
                    vals = [x["verify_ms_by_rows"][t_key]["ms"] for x in runs if t_key in x["verify_ms_by_rows"]]
                    return f"{sum(vals)/len(vals):.2f}" if vals else "-"
                def mean_c(c_key):
                    vals = [x["cyc_avg"][c_key] for x in runs if c_key in x["cyc_avg"]]
                    return f"{sum(vals)/len(vals):.2f}" if vals else "-"
                def mean_r(r_key, fmt="{:.1f}"):
                    vals = [x[r_key] for x in runs if x.get(r_key) is not None]
                    return fmt.format(sum(vals)/len(vals)) if vals else "-"
                dv = verify_change(runs, grouped[prompt_k].get("base", []))
                dv_s = "-" if dv is None or var_k == "base" else f"**{dv:+.2f}**"
                hashes = {x.get("token_hash") for x in runs if x.get("token_hash")}
                h_str = "-"
                if hashes:
                    h0 = next(iter(hashes))
                    if len(hashes) > 1:
                        h_str = "varies"
                    elif base_hash and h0 == base_hash:
                        h_str = f"`{h0[:8]}` (=base)"
                    else:
                        h_str = f"`{h0[:8]}` (**!=base**)"
                lines.append(
                    f"| `{var_k}` | {len(runs)} | {mean_v('2')} | {mean_v('3')} | {mean_v('4')} | "
                    f"{mean_v('5')} | {mean_v('6')} | {mean_v('8')} | {dv_s} | {mean_c('wall_ms')} | {mean_c('busy_ms')} | "
                    f"{mean_r('committed_tok_per_cyc', '{:.2f}')} | {mean_r('decode_tok_s', '{:.1f}')} | {h_str} |"
                )
            lines.append("")

        lines.append("#### All prompts, against `base`")
        # Margins only change how many drafts are verified, not the kernels: at equal rows any change they show is noise.
        noise = [abs(d) for g in grouped.values() for mk in ("margin_06_14", "margin_14_28") for d in [verify_change(g.get(mk, []), g.get("base", []))] if d is not None]
        if noise:
            lines.append(f"> Noise check: the margin setting runs the same kernels as `base`, yet its verify time differs by up to {max(noise):.2f} ms. "
                         "Do not read a kernel change smaller than that." + (" **Too noisy to judge the kernel settings: rerun on an idle Mac.**" if max(noise) > 0.15 else ""))
        for var_k in variant_order[1:]:
            rel, dvs = [], []
            for g in grouped.values():
                if var_k not in g or "base" not in g: continue
                tps = lambda xs: [x["decode_tok_s"] for x in xs if x["decode_tok_s"]]
                a, b = tps(g[var_k]), tps(g["base"])
                if a and b: rel.append(100 * ((sum(a) / len(a)) / (sum(b) / len(b)) - 1))
                d = verify_change(g[var_k], g["base"])
                if d is not None: dvs.append(d)
            if rel:
                mean = sum(rel) / len(rel)
                se = (sum((x - mean) ** 2 for x in rel) / (len(rel) - 1) / len(rel)) ** 0.5 if len(rel) > 1 else None
                lines.append(f"- `{var_k}`: tok/s {mean:+.1f}% over {len(rel)} prompt(s)" + (f", standard error {se:.1f}" if se is not None else "") + (f"; verify {sum(dvs) / len(dvs):+.2f} ms" if dvs else ""))
        lines.append("")

    if u4_iv_logs:
        iv_data = {}
        lines.append("### 4d. Per-Buffer GPU Interval Trace (`Q4H_SPLIT_COMMIT=1` vs `0`)")
        for p in u4_iv_logs:
            name = os.path.basename(p)[:-4].replace("u4_iv_", "")
            txt = open(p, errors="replace").read()
            cyc_avg, vrows = parse_sites_summary(txt)
            iv_lines = [sanitize(ln) for ln in txt.splitlines() if "[q4h_m4] IV " in ln or "decode gpu per cycle:" in ln or "verify ms by rows:" in ln]
            iv_data[name] = {"cyc_avg": cyc_avg, "verify_ms_by_rows": vrows, "iv_sample": iv_lines[:30]}
            lines.append(f"#### `{name}`")
            cycles = [(int(w), [tuple(map(int, x.split("-"))) for x in iv.split()]) for w, iv in re.findall(r"IV next_T=\d+ wall=(\d+)((?: \d+-\d+)+)", txt)][5:]
            if cycles:
                counts = [len(iv) for _, iv in cycles]; k = max(set(counts), key=counts.count); cs = [c for c in cycles if len(c[1]) == k]
                med = lambda f: sorted(f(c) for c in cs)[len(cs) // 2]
                lines.append(f"Median of {len(cs)} cycles with {k} buffers, us: start to first buffer {med(lambda c: c[1][0][0])}, buffers {[med(lambda c, i=i: c[1][i][1] - c[1][i][0]) for i in range(k)]}, "
                             f"gaps {[med(lambda c, i=i: c[1][i + 1][0] - c[1][i][1]) for i in range(k - 1)]}, last buffer to end {med(lambda c: c[0] - c[1][-1][1])}")
                lines.append("")
            lines.append("```text")
            # Keep summary lines + representative IV lines (cap lower for wide multi-buffer traces to stay within GitHub's 65 KB issue limit)
            max_iv_md = 4 if (cycles and k > 16) else 20
            shown = 0
            iv_total = sum(1 for ln in iv_lines if "[q4h_m4] IV " in ln)
            for ln in iv_lines:
                if "[q4h_m4] IV " in ln:
                    if shown < max_iv_md:
                        lines.append(ln)
                        shown += 1
                    elif shown == max_iv_md:
                        lines.append(f"... ({iv_total - max_iv_md} additional IV lines in profile_results.json) ...")
                        shown += 1
                else:
                    lines.append(ln)
            lines.append("```")
            lines.append("")
        payload["ultra_ab"]["split_commit_iv"] = iv_data

    if u4_pf_logs:
        pf_grouped = {}
        for p in u4_pf_logs:
            base_name = os.path.basename(p)[:-4]
            m = re.match(r"u4_(pf\d+k_.+)_r(\d+)$", base_name)
            if not m:
                continue
            case_k, r_idx = m.group(1), int(m.group(2))
            txt = open(p, errors="replace").read()
            r = parse_run(txt)
            m_tiles = re.findall(r"packed MoE tiles=(\d+)", txt)
            tiles = int(m_tiles[-1]) if m_tiles else None
            pf_grouped.setdefault(case_k, []).append({
                "round": r_idx,
                "prompt_tokens": r.get("pf_tok"),
                "prefill_ms": r.get("pf_ms"),
                "prefill_tok_s": r.get("pf_tps"),
                "packed_moe_tiles": tiles,
                "post_prefill_decode_tok_s": r.get("dec_tps"),
                "passkey": r.get("passkey"),
                "thermal": r.get("pf_thermal"),
            })
        payload["ultra_ab"]["prefill_ab"] = pf_grouped
        lines.append("### 4e. Prefill INT8 Experts & Chunk Cap Alternating A/B (Warm Mean)")
        lines.append("| Case | n | Prompt tok | Prefill ms | Prefill tok/s | MoE tiles | Post-PF Decode | PASSKEY | thermal |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|---|")
        def u4_pf_sort(k):
            m = re.search(r"pf(\d+)k", k)
            m_i8 = re.search(r"i8_(\d+)", k)
            return (int(m.group(1)) if m else 999999, "_kv8_" in k, "cap8192" in k, int(m_i8.group(1)) if m_i8 else 99, k)
        for case_k in sorted(pf_grouped.keys(), key=u4_pf_sort):
            runs = pf_grouped[case_k]
            def mean_f(key, fmt="{:.1f}"):
                vals = [x[key] for x in runs if x.get(key) is not None]
                return fmt.format(sum(vals)/len(vals)) if vals else "-"
            pks = "/".join(x.get("passkey") or "-" for x in runs)
            ths = "/".join(sorted({x.get("thermal") or "-" for x in runs}))
            toks = runs[0].get("prompt_tokens") or 0
            tiles_s = str(runs[-1].get("packed_moe_tiles")) if runs[-1].get("packed_moe_tiles") is not None else "-"
            lines.append(
                f"| `{case_k}` | {len(runs)} | {toks} | {mean_f('prefill_ms')} | **{mean_f('prefill_tok_s')}** | "
                f"{tiles_s} | {mean_f('post_prefill_decode_tok_s')} | {pks} | {ths} |"
            )
        lines.append("")

with open(json_path, "w") as f:
    json.dump(payload, f, indent=2)
    f.write("\n")

# Keep SUMMARY.md within GitHub's 65,536-character issue body limit (profile_results.json on disk stays full/untruncated).
GH_LIMIT = 63500
def render_summary(embed_obj, compact=False):
    jtxt = json.dumps(embed_obj, separators=(",", ":")) if compact else json.dumps(embed_obj, indent=2)
    note = " (compact; full untruncated JSON in profile_results.json)" if compact else ""
    tail = [
        "## Machine-Readable JSON (`profile_results.json`)",
        "<details>",
        f"<summary>Click to expand profile_results.json{note}</summary>",
        "",
        "```json",
        jtxt,
        "```",
        "</details>",
    ]
    return "\n".join(lines + tail) + "\n"

summary_text = render_summary(payload, compact=False)
if len(summary_text) > GH_LIMIT:
    import copy
    slim = copy.deepcopy(payload)
    iv_map = slim.get("ultra_ab", {}).get("split_commit_iv", {})
    for v in iv_map.values():
        if isinstance(v, dict) and isinstance(v.get("iv_sample"), list):
            total = len(v["iv_sample"])
            non_iv = [ln for ln in v["iv_sample"] if "[q4h_m4] IV " not in ln]
            iv_first = [ln for ln in v["iv_sample"] if "[q4h_m4] IV " in ln][:2]
            v["iv_sample"] = iv_first + non_iv
            v["iv_sample_truncated_from"] = total
    summary_text = render_summary(slim, compact=True)

with open(summary_path, "w") as f:
    f.write(summary_text)
if profile_failed:
    sys.exit(2)
PY

ISSUE_TITLE="GPU Profile: ${CHIP_BRAND} (${RAM_GB} GB) @ ${GIT_SHA}"
ISSUE_URL="https://github.com/Anemll/anemll-forge/issues/new?title=$(python3 -c 'import urllib.parse,sys; print(urllib.parse.quote(sys.argv[1]))' "$ISSUE_TITLE")"

echo ""
echo "========================================================================"
if (( SUMMARY_RC != 0 || LAUNCH_FAILURES > 0 || RUN_COUNT == 0 )); then
    echo "PROFILE FAILED (summary_rc=$SUMMARY_RC, launch_failures=$LAUNCH_FAILURES, launch_successes=$LAUNCH_SUCCESSES, runs=$RUN_COUNT)."
    echo "Refusing to mark DONE or share incomplete/0.0 tok/s output; retained logs:"
    echo "  JSON:     $JSON_OUT"
    echo "  Markdown: $SUMMARY"
    echo "========================================================================"
    if (( DO_SUBMIT == 1 )); then
        echo "ERROR: Refusing --submit because profile failed launch or metric validation." >&2
    fi
    exit 2
fi
echo "DONE! Share either file (both are privacy-sanitized, no personal paths):"
echo "  JSON (email / upload): $JSON_OUT"
echo "  Markdown + JSON:       $SUMMARY"
echo ""
echo "Submit via GitHub CLI:"
echo "  gh issue create -R Anemll/anemll-forge --title \"$ISSUE_TITLE\" --body-file \"$SUMMARY\""
echo "Or share a Gist link (great for X / Discord):"
echo "  gh gist create \"$SUMMARY\" \"$JSON_OUT\""
echo "Or open in browser & paste SUMMARY.md:"
echo "  $ISSUE_URL"
echo "Guide: research/qwen4/GPU_PROFILING.md"
echo "========================================================================"

if (( DO_SUBMIT == 1 )); then
    if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
        echo "[SUBMIT] Creating GitHub issue on Anemll/anemll-forge..."
        gh issue create -R Anemll/anemll-forge --title "$ISSUE_TITLE" --body-file "$SUMMARY"
    else
        if command -v pbcopy >/dev/null 2>&1; then
            pbcopy < "$SUMMARY"
            echo "[SUBMIT] gh CLI not authenticated — copied SUMMARY.md to clipboard."
        fi
        echo "[SUBMIT] Open this URL and paste:"
        echo "  $ISSUE_URL"
    fi
fi
