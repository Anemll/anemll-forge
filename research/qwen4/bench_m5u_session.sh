#!/usr/bin/env bash
# ANEMLL Forge — Consolidated M5 Ultra Decode-First Benchmark & Diagnostic Session
#
# Candidate: origin/qwen4-2025-benchmarks (official Release xcodebuild + -no_cache_mutations).
# Cache safety: passes -no_cache_mutations and Q4H_SKIP_BOOT_CACHE_VERIFY=1 on every launch
# (including --with-xctrace), fails closed before launch if the binary lacks [NO_CACHE_MUTATIONS],
# and requires [NO_CACHE_MUTATIONS] enabled=1 in every launch log. Blocks app-level CoreAI/ANE/
# Vision cache audits/purges/compiles, purgeMetalShaderCaches, ledger/debug-log/prefix-cache/
# weights-dir/saved-folder-pref writes. IMPORTANT:
#   - Opening the built AnemllForgeMac.app normally (without -no_cache_mutations) runs WITHOUT this
#     guard and shares the real bundle ID (com.anemll.forge).
#   - Framework/OS-managed writes (e.g., MTLCompilerService Metal shader caches, AppKit/Foundation
#     framework state, OS UBC page cache) remain outside app control.
# Aligned with #31's prior setup (--build, auto-detected weights, 24000 MiB cache, MTP7,
# FP16, max_ctx=16384, n_gen=256, runs=2, no sudo/--powermetrics) while isolating all 3 rows
# of Claude's decode table (existing switches only; NOT a claim of a new speedup):
#   1a. Verifier (existing overlap):  Q4H_RESIDENT_CONC=1 vs 0  (uninstrumented alternating + 1 sites pair + optional --with-xctrace)
#   1b. Verifier (existing fusion):   Q4H_GDN_CONV_FUSE=1 vs 0  (Batch 2A 2ffe023; distinct from unimplemented further fusion)
#   2.  Drafter  (existing early):    Q4H_MTP_EARLY=1 vs 0      (with Q4H_GPU_CHAIN=0 on BOTH sides to avoid mixing effects)
#   3.  Whole cycle (existing chain): Q4H_GPU_CHAIN=1 vs 0      (c11 + tetris unchanged-text control)
#   4.  Required standalone 32K prefill add-on (independently reported in the same session:
#       -prompt prefill32k -max_ctx 40960, FP16 & KV8, I8=7 & I8=15, PASSKEY + hash + draft_index)
#   5.  Necessary correctness checks:
#       - Crossing-6,144 determinism (~5,950 -> >6,144, Q4H_MTP_SPARSE=1, 5x FP16 & 5x KV8 + chain0)
#       - Long-context two-turn follow-up (-prompt prefill18k -followup -runs 1, FP16 & KV8;
#         pos ~17.5K, NOT a chaining test because GPU chaining turns off at 6,144)
#   6.  Optional (--with-64k): 64K -max_ctx 65536 (draft_index ON) vs 70000 (OFF) repeat stability
#       (note: -NSAppSleepDisabled YES is set on every run; NOT an App Nap on/off test)
#
# Default core session (rounds=3, cross-reps=5, cool=10s): 74 launches, 12m30s cooldown alone
# (~20-23 min total on M5 Ultra including --build; no sudo required).
# Exit codes: 0 = PASS, 2 = FAIL (execution/repeat/crossing/hash failure), 3 = REVIEW_REQUIRED (unresolved cross-path hash diff or disturbed timing).
#
# Usage:
#   ./research/qwen4/bench_m5u_session.sh --build [options]
#   ./research/qwen4/bench_m5u_session.sh --app <path> --verified-commit <sha> --verified-sha256 <hex> [options]
#
# Options:
#   --build                  Build official Release AnemllForgeMac via xcodebuild (fails closed if app sources are dirty)
#   --app <path>             Path to prebuilt AnemllForgeMac.app or binary (REQUIRES matching build_meta.json bin_sha256,
#                            embedded Info.plist AnemllBuildCommit+AnemllBuildBinSHA256, or --verified-commit + --verified-sha256)
#   --verified-commit <sha>  Explicit commit SHA attestation (must match HEAD and bind to the actual binary)
#   --verified-sha256 <hex>  Actual executable SHA-256 attestation binding --app to the exact binary bytes
#   --allow-dirty-app        Allow --build or --app even if app/engine source dirs have uncommitted changes
#   --weights-dir <d>        Model weights directory (sets ANEMLL_FORGE_DATA_DIR; auto-detects sandboxed dir)
#   --out <dir>              Output directory (default: ./m5u_session_<chip>_<timestamp>)
#   --sections <csv>         Comma list of sections (default: overlap,fusion,early,chain,32k,correctness)
#   --rounds <n>             Alternating rounds per decode A/B section (default: 3)
#   --cross-reps <n>         Repetitions per format for crossing-6,144 determinism (default: 5)
#   --cool <sec>             Cooldown seconds between decode launches (default: 10)
#   --with-xctrace           Also capture a separate 1-launch Metal System Trace (CONC=1) via xctrace
#   --with-64k               Also run optional 64K -max_ctx 65536 vs 70000 repeat stability check
#   --smoke                  Minimal local smoke check (rounds=1, cross-reps=1, n_gen=16, sites_ngen=96, cool=0, skips 32K/18K)
#   --dry-run                Print every planned command, launch count, and cooldown total without executing
#   -h, --help               Show this help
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
SECTIONS="overlap,fusion,early,chain,32k,correctness"
ROUNDS=3
CROSS_REPS=5
COOL_SEC=10
WITH_XCTRACE=0
WITH_64K=0
SMOKE=0
DRY_RUN=0

usage() {
    awk 'NR==1{next} /^#/{sub(/^# ?/,""); print; next} {exit}' "$0"
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build)           DO_BUILD=1; shift ;;
        --app)             APP_BIN="$2"; shift 2 ;;
        --verified-commit) VERIFIED_COMMIT="$2"; shift 2 ;;
        --verified-sha256) VERIFIED_SHA256="$2"; shift 2 ;;
        --allow-dirty-app) ALLOW_DIRTY_APP=1; shift ;;
        --weights-dir)     WEIGHTS_DIR="$2"; shift 2 ;;
        --out)             OUT_DIR="$2"; shift 2 ;;
        --sections)        SECTIONS="$2"; shift 2 ;;
        --rounds)          ROUNDS="$2"; shift 2 ;;
        --cross-reps)      CROSS_REPS="$2"; shift 2 ;;
        --cool)            COOL_SEC="$2"; shift 2 ;;
        --with-xctrace)    WITH_XCTRACE=1; shift ;;
        --with-64k)        WITH_64K=1; shift ;;
        --smoke)           SMOKE=1; ROUNDS=1; CROSS_REPS=1; COOL_SEC=0; shift ;;
        --dry-run)         DRY_RUN=1; shift ;;
        -h|--help)         usage ;;
        *)                 echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

# Fail closed on empty or unknown --sections tokens so an invalid section cannot silently run 0 launches and PASS
if [[ -z "$SECTIONS" ]]; then
    echo "ERROR: --sections cannot be empty (allowed: overlap,fusion,early,chain,32k,correctness)." >&2
    exit 2
fi
IFS=',' read -r -a _SEC_TOKENS <<< "$SECTIONS"
for _sec in "${_SEC_TOKENS[@]}"; do
    case "$_sec" in
        overlap|fusion|early|chain|32k|correctness) ;;
        *)
            echo "ERROR: Unknown section '$_sec' in --sections '$SECTIONS' (allowed: overlap,fusion,early,chain,32k,correctness)." >&2
            exit 2
            ;;
    esac
done
unset _SEC_TOKENS _sec

has_section() {
    [[ ",$SECTIONS," == *",$1,"* ]]
}

# ---------------------------------------------------------------------------
# 1. Hardware, OS, power, repo provenance, and ANE compile-mode hygiene
# ---------------------------------------------------------------------------
CHIP_BRAND="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo 'Unknown Apple Silicon')"
RAM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
RAM_GB=$(( RAM_BYTES / 1073741824 ))
OS_VER="$(sw_vers -productVersion 2>/dev/null || echo '?')"
OS_BUILD="$(sw_vers -buildVersion 2>/dev/null || echo '?')"
XCODE_VER="$(xcodebuild -version 2>/dev/null | tr '\n' ' ' | sed 's/ *$//' || echo 'none')"
GPU_INFO="$(system_profiler SPDisplaysDataType 2>/dev/null | awk -F': ' '/Chipset Model:|Total Number of Cores:|Metal Support:/ {gsub(/^[ \t]+/, "", $1); printf "%s=%s | ", $1, $2}' | sed 's/ | $//')"
POWER_INFO="$(pmset -g 2>/dev/null | awk '/lowpowermode|powermode|AC Power|Battery Power/ {gsub(/^[ \t]+/, ""); printf "%s; ", $0}' | sed 's/; $//')"
GIT_SHA="$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo 'unknown')"
GIT_FULL_SHA="$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo 'unknown')"
GIT_BRANCH="$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || echo 'unknown')"
GIT_DIRTY="$( (git -C "$REPO_ROOT" status --porcelain 2>/dev/null || true) | wc -l | tr -d ' ')"
APP_SRC_DIRTY="$( (git -C "$REPO_ROOT" status --porcelain -- research/qwen4/ios_qwen4_verify research/qwen4/m6_ane 2>/dev/null || true) | wc -l | tr -d ' ')"

# Global ANE compile mode hygiene (H18+/H19+ => 2; H17/M5/M4 => 1)
if [[ "$CHIP_BRAND" == *"M6"* ]] || [[ "$CHIP_BRAND" == *"M7"* ]]; then
    export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
elif [[ "$CHIP_BRAND" == *"M5"* ]] || [[ "$CHIP_BRAND" == *"M4"* ]]; then
    export MPSGRAPH_ANE_BONDED_COMPILE_MODE=1
fi
ANE_BONDED_MODE="${MPSGRAPH_ANE_BONDED_COMPILE_MODE:-unset}"

if (( RAM_GB >= 48 )); then
    MOE_CACHE_MIB=24000
else
    MOE_CACHE_MIB=16000
fi

# ---------------------------------------------------------------------------
# 2. Fail-closed binary provenance check (NO silent /Applications fallback!)
# ---------------------------------------------------------------------------
resolve_app_bin() {
    local cand="$1"
    if [[ -d "$cand" && -x "$cand/Contents/MacOS/AnemllForgeMac" ]]; then
        echo "$cand/Contents/MacOS/AnemllForgeMac"
    elif [[ -x "$cand" ]]; then
        echo "$cand"
    fi
}

if (( DO_BUILD == 0 )) && [[ -z "$APP_BIN" ]]; then
    echo "ERROR: Refusing to fall back to an unverified /Applications or cached binary." >&2
    echo "       Pass --build (recommended) OR --app <path> with matching build_meta.json / Info.plist commit / --verified-commit + --verified-sha256." >&2
    exit 1
fi
if (( DO_BUILD == 1 )) && [[ -n "$APP_BIN" ]]; then
    echo "ERROR: Pass either --build OR --app <path>, not both." >&2
    exit 1
fi
if (( ALLOW_DIRTY_APP == 0 && APP_SRC_DIRTY > 0 )); then
    echo "ERROR: App/engine sources (research/qwen4/ios_qwen4_verify or m6_ane) have $APP_SRC_DIRTY uncommitted changes." >&2
    echo "       Use a clean worktree (so checkout provenance matches the binary) or pass --allow-dirty-app to override." >&2
    exit 2
fi

BINARY_PROVENANCE=""
ACTUAL_BIN_SHA256="dry_run"
BUILT_APP_SRC_DIRTY="$APP_SRC_DIRTY"
if (( DO_BUILD == 0 )); then
    APP_ORIG="$APP_BIN"
    RESOLVED="$(resolve_app_bin "$APP_BIN" || true)"
    if [[ -n "$RESOLVED" ]]; then APP_BIN="$RESOLVED"; fi
    if (( DRY_RUN == 0 )) && [[ ! -x "$APP_BIN" ]]; then
        echo "ERROR: Verified AnemllForgeMac executable not found at: $APP_BIN" >&2
        exit 1
    fi
    if (( DRY_RUN == 0 )); then
        ACTUAL_BIN_SHA256="$(shasum -a 256 "$APP_BIN" | awk '{print $1}')"
    fi
    # Locate sibling build_meta.json and bundle Info.plist (if .app)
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
    META_SHA=""
    META_FULL_SHA=""
    META_BIN_SHA256=""
    META_APP_SRC_DIRTY="unknown"
    if [[ -f "$META_CAND" ]]; then
        META_SHA="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("git_sha",""))' "$META_CAND" 2>/dev/null || true)"
        META_FULL_SHA="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("git_full_sha",""))' "$META_CAND" 2>/dev/null || true)"
        META_BIN_SHA256="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("bin_sha256",""))' "$META_CAND" 2>/dev/null || true)"
        META_APP_SRC_DIRTY="$(python3 -c 'import json,sys; v=json.load(open(sys.argv[1])).get("app_src_dirty",None); print(v if isinstance(v,int) and not isinstance(v,bool) and v>=0 else "unknown")' "$META_CAND" 2>/dev/null || echo "unknown")"
    fi
    PLIST_COMMIT=""
    PLIST_BIN_SHA256=""
    PLIST_APP_SRC_DIRTY="unknown"
    if [[ -n "$APP_BUNDLE_DIR" && -f "$APP_BUNDLE_DIR/Contents/Info.plist" ]]; then
        PLIST_COMMIT="$(plutil -extract AnemllBuildCommit raw -o - "$APP_BUNDLE_DIR/Contents/Info.plist" 2>/dev/null || true)"
        PLIST_BIN_SHA256="$(plutil -extract AnemllBuildBinSHA256 raw -o - "$APP_BUNDLE_DIR/Contents/Info.plist" 2>/dev/null || true)"
        _raw_pd="$(plutil -extract AnemllBuildAppSrcDirty raw -o - "$APP_BUNDLE_DIR/Contents/Info.plist" 2>/dev/null || true)"
        if [[ "$_raw_pd" =~ ^[0-9]+$ ]]; then PLIST_APP_SRC_DIRTY="$_raw_pd"; fi
        unset _raw_pd
    fi

    # If caller supplied --verified-commit, validate against checkout HEAD first
    if [[ -n "$VERIFIED_COMMIT" ]]; then
        if [[ "$GIT_SHA" != "$VERIFIED_COMMIT" && "$GIT_FULL_SHA" != "$VERIFIED_COMMIT"* ]]; then
            echo "ERROR: --verified-commit '$VERIFIED_COMMIT' does not match repo HEAD '$GIT_SHA' ($GIT_FULL_SHA)." >&2
            exit 2
        fi
    fi
    # If caller supplied --verified-sha256, validate against actual binary bytes
    if (( DRY_RUN == 0 )) && [[ -n "$VERIFIED_SHA256" && "$ACTUAL_BIN_SHA256" != "$VERIFIED_SHA256" ]]; then
        echo "ERROR: --verified-sha256 '$VERIFIED_SHA256' does not match actual binary SHA-256 '$ACTUAL_BIN_SHA256' ($APP_BIN)." >&2
        exit 2
    fi

    # Bind provenance to the ACTUAL binary (not checkout alone!):
    if [[ -f "$META_CAND" ]]; then
        if [[ "$META_SHA" != "$GIT_SHA" && "$META_FULL_SHA" != "$GIT_FULL_SHA" ]]; then
            echo "ERROR: Prebuilt app build_meta.json commit '$META_SHA' does not match repo HEAD '$GIT_SHA'." >&2
            exit 2
        fi
        if (( DRY_RUN == 0 )); then
            if [[ -z "$META_BIN_SHA256" || "$META_BIN_SHA256" != "$ACTUAL_BIN_SHA256" ]]; then
                echo "ERROR: Prebuilt app build_meta.json bin_sha256 '${META_BIN_SHA256:-MISSING}' does not match actual binary '$ACTUAL_BIN_SHA256'." >&2
                exit 2
            fi
        fi
        BUILT_APP_SRC_DIRTY="$META_APP_SRC_DIRTY"
        BINARY_PROVENANCE="prebuilt_from_build_meta:${META_SHA}:sha256=${ACTUAL_BIN_SHA256:0:12}"
    elif [[ -n "$PLIST_COMMIT" ]]; then
        if [[ "$PLIST_COMMIT" != "$GIT_FULL_SHA" && "$PLIST_COMMIT" != "$GIT_SHA"* ]]; then
            echo "ERROR: Embedded Info.plist AnemllBuildCommit '$PLIST_COMMIT' does not match repo HEAD '$GIT_FULL_SHA'." >&2
            exit 2
        fi
        if [[ -n "$VERIFIED_COMMIT" && "$PLIST_COMMIT" != "$VERIFIED_COMMIT"* ]]; then
            echo "ERROR: Embedded Info.plist AnemllBuildCommit '$PLIST_COMMIT' does not match --verified-commit '$VERIFIED_COMMIT'." >&2
            exit 2
        fi
        if (( DRY_RUN == 0 )); then
            if [[ -z "$PLIST_BIN_SHA256" || "$PLIST_BIN_SHA256" != "$ACTUAL_BIN_SHA256" ]]; then
                echo "ERROR: Embedded Info.plist AnemllBuildBinSHA256 '${PLIST_BIN_SHA256:-MISSING}' does not match actual binary '$ACTUAL_BIN_SHA256'." >&2
                exit 2
            fi
        fi
        BUILT_APP_SRC_DIRTY="$PLIST_APP_SRC_DIRTY"
        BINARY_PROVENANCE="prebuilt_from_info_plist:${PLIST_COMMIT:0:7}:sha256=${ACTUAL_BIN_SHA256:0:12}"
    elif [[ -n "$VERIFIED_COMMIT" && -n "$VERIFIED_SHA256" ]]; then
        BUILT_APP_SRC_DIRTY="unknown"
        BINARY_PROVENANCE="external_app_verified:${VERIFIED_COMMIT}:sha256=${ACTUAL_BIN_SHA256:0:12}"
    elif [[ -n "$VERIFIED_COMMIT" ]]; then
        echo "ERROR: --verified-commit '$VERIFIED_COMMIT' alone only matches checkout HEAD and is not bound to binary '$APP_BIN'." >&2
        echo "       Pass --verified-sha256 <actual_sha256> alongside --verified-commit, use a --build app with build_meta.json / Info.plist AnemllBuildCommit, or pass --build." >&2
        exit 2
    else
        echo "ERROR: Unverified --app binary '$APP_BIN' (no matching build_meta.json, Info.plist AnemllBuildCommit, or --verified-commit + --verified-sha256)." >&2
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

# Auto-detect sandboxed custom weights dir when running an unsandboxed --build binary
has_qwen4_weights() {
    local d="$1"
    [[ -n "$d" && -d "$d" && -f "$d/small_weights.bin" ]]
}
if [[ -z "$WEIGHTS_DIR" ]]; then
    UNSANDBOXED_DEFAULT="$HOME/Library/Application Support/AnemllForge"
    UNSANDBOXED_CUSTOM="$(defaults read com.anemll.forge q4_macos_custom_weights_dir 2>/dev/null || true)"
    SANDBOX_PLIST="$HOME/Library/Containers/com.anemll.forge/Data/Library/Preferences/com.anemll.forge.plist"
    SANDBOX_CUSTOM=""
    if [[ -f "$SANDBOX_PLIST" ]]; then
        SANDBOX_CUSTOM="$(defaults read "$SANDBOX_PLIST" q4_macos_custom_weights_dir 2>/dev/null || true)"
    fi
    SANDBOX_DEFAULT="$HOME/Library/Containers/com.anemll.forge/Data/Library/Preferences/../Application Support/AnemllForge"
    if has_qwen4_weights "$UNSANDBOXED_CUSTOM"; then WEIGHTS_DIR="$UNSANDBOXED_CUSTOM"
    elif has_qwen4_weights "$UNSANDBOXED_DEFAULT"; then WEIGHTS_DIR="$UNSANDBOXED_DEFAULT"
    elif has_qwen4_weights "$SANDBOX_CUSTOM"; then WEIGHTS_DIR="$SANDBOX_CUSTOM"
    elif has_qwen4_weights "$SANDBOX_DEFAULT"; then WEIGHTS_DIR="$SANDBOX_DEFAULT"
    fi
fi
if [[ -n "$WEIGHTS_DIR" ]]; then
    WEIGHTS_DIR="${WEIGHTS_DIR/#\~/$HOME}"
    if (( DRY_RUN == 0 )) && [[ ! -d "$WEIGHTS_DIR" ]]; then
        echo "ERROR: Weights directory not found: $WEIGHTS_DIR" >&2
        exit 1
    fi
    export ANEMLL_FORGE_DATA_DIR="$WEIGHTS_DIR"
fi

if ! who 2>/dev/null | awk '$2 == "console" { found=1 } END { exit !found }'; then
    echo "WARN: No active macOS desktop ('console') session detected; AppKit app may hang over headless SSH." >&2
fi

CHIP_SLUG="$(echo "$CHIP_BRAND" | tr '[:upper:]' '[:lower:]' | sed 's/apple //; s/[^a-z0-9]/_/g; s/__*/_/g; s/^_//; s/_$//')"
STAMP="$(date +%Y%m%d_%H%M%S)"
if [[ -z "$OUT_DIR" ]]; then
    OUT_DIR="$(pwd)/m5u_session_${CHIP_SLUG}_${STAMP}"
fi
if (( DRY_RUN == 0 )); then
    mkdir -p "$OUT_DIR"
fi

# ---------------------------------------------------------------------------
# 3. Build or resolve verified AnemllForgeMac binary
# ---------------------------------------------------------------------------
if (( DO_BUILD == 1 )); then
    BUILD_DD="$OUT_DIR/derived_data"
    BINARY_PROVENANCE="built_from_worktree:${GIT_SHA}"
    echo "[BUILD] Building official Release AnemllForgeMac via xcodebuild ($REPO_ROOT @ $GIT_SHA)..."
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
        if [[ -f "$BUILT_APP/Contents/Info.plist" ]]; then
            plutil -replace AnemllBuildCommit -string "$GIT_FULL_SHA" "$BUILT_APP/Contents/Info.plist" 2>/dev/null || true
            plutil -replace AnemllBuildBinSHA256 -string "$ACTUAL_BIN_SHA256" "$BUILT_APP/Contents/Info.plist" 2>/dev/null || true
            plutil -replace AnemllBuildAppSrcDirty -string "$APP_SRC_DIRTY" "$BUILT_APP/Contents/Info.plist" 2>/dev/null || true
        fi
        BUILT_APP_SRC_DIRTY="$APP_SRC_DIRTY"
        BINARY_PROVENANCE="built_from_worktree:${GIT_SHA}:sha256=${ACTUAL_BIN_SHA256:0:12}"
        if (( APP_SRC_DIRTY > 0 )); then
            BINARY_PROVENANCE="${BINARY_PROVENANCE}:built_dirty_app=${APP_SRC_DIRTY}"
        fi
        python3 - "$BUILD_DD/build_meta.json" "$GIT_SHA" "$GIT_FULL_SHA" "$GIT_BRANCH" "$APP_SRC_DIRTY" "$XCODE_VER" "$ANE_BONDED_MODE" "$ACTUAL_BIN_SHA256" <<'PY'
import datetime, json, sys
p, sha, fsha, br, dirty, xc, ane, bsha = sys.argv[1:9]
json.dump({
    "git_sha": sha, "git_full_sha": fsha, "git_branch": br,
    "app_src_dirty": int(dirty), "xcode": xc, "ane_bonded_mode": ane,
    "bin_sha256": bsha,
    "built_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
}, open(p, "w"), indent=2)
PY
    fi
    APP_BIN="$BUILD_DD/Build/Products/Release/AnemllForgeMac.app/Contents/MacOS/AnemllForgeMac"
fi

bin_has_ncm_guard() {
    python3 -c 'import sys; sys.exit(0 if b"[NO_CACHE_MUTATIONS]" in open(sys.argv[1], "rb").read() else 1)' "$1"
}

export Q4H_SKIP_BOOT_CACHE_VERIFY=1
if (( DRY_RUN == 0 )) && [[ ! -x "$APP_BIN" ]]; then
    echo "ERROR: Verified AnemllForgeMac executable not found at: $APP_BIN" >&2
    exit 1
fi
if (( DRY_RUN == 0 )) && ! bin_has_ncm_guard "$APP_BIN"; then
    echo "ERROR: Binary at $APP_BIN does not include -no_cache_mutations cache-safety protection; refusing to launch." >&2
    echo "       Rebuild with --build from a cache-safe commit or pass a verified -no_cache_mutations binary." >&2
    exit 2
fi

echo "========================================================================"
echo "ANEMLL Forge — Consolidated Decode-First Session (+ 32K Add-On)"
echo "  Chip:       $CHIP_BRAND (${RAM_GB} GB RAM)"
echo "  GPU:        $GPU_INFO"
echo "  macOS:      $OS_VER ($OS_BUILD) | Xcode: $XCODE_VER"
echo "  Power:      $POWER_INFO | ANE_BONDED_MODE=$ANE_BONDED_MODE"
echo "  Commit:     $GIT_SHA ($GIT_BRANCH, dirty=$GIT_DIRTY, app_src_dirty=$APP_SRC_DIRTY)"
echo "  Provenance: $BINARY_PROVENANCE"
echo "  Binary:     $APP_BIN"
if [[ -n "${ANEMLL_FORGE_DATA_DIR:-}" ]]; then echo "  Weights:    $ANEMLL_FORGE_DATA_DIR"; fi
echo "  Sections:   $SECTIONS | Cache=${MOE_CACHE_MIB}MiB | Rounds=${ROUNDS} | CrossReps=${CROSS_REPS} | Cool=${COOL_SEC}s | xctrace=${WITH_XCTRACE} | 64K=${WITH_64K} | smoke=${SMOKE}"
echo "  Output:     $OUT_DIR"
echo "========================================================================"

# ---------------------------------------------------------------------------
# 4. Runner helpers (never abort silently on launch failure; always record rc)
# ---------------------------------------------------------------------------
RUN_COUNT=0
TOTAL_COOL_SEC=0
LAUNCH_FAILURES=0

other_app_running() {
    local p
    for p in $(pgrep -x AnemllForgeMac || true); do
        if [[ "$p" != "$1" && "$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')" != "$1" ]]; then return 0; fi
    done
    return 1
}

run_marked() {
    local log="$1" pid seen=0 rc=0; shift
    "$@" > "$log" 2>&1 &
    pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        if other_app_running "$pid"; then seen=1; fi
        sleep 0.5
    done
    wait "$pid" || rc=$?
    if (( seen )); then
        echo "[DISTURBED] another Forge app was running" >> "$log"
        echo "  WARN: another Forge app was running ([DISTURBED])"
    fi
    echo "[EXIT_CODE] rc=$rc" >> "$log"
    return $rc
}

run_case() {
    local cool_s="$1" name="$2" extra_env="$3"; shift 3
    local log="$OUT_DIR/${name}.log"
    if (( RUN_COUNT > 0 && cool_s > 0 )); then
        TOTAL_COOL_SEC=$(( TOTAL_COOL_SEC + cool_s ))
        echo "[COOL] Resting ${cool_s}s before $name..."
        if (( DRY_RUN == 0 )); then sleep "$cool_s"; fi
    fi
    RUN_COUNT=$(( RUN_COUNT + 1 ))
    local cmd=("$APP_BIN" -NSAppSleepDisabled YES -hybrid_full -autoexit -no_cache_mutations -ane_layers 0 -moe_cache_mib "$MOE_CACHE_MIB" "$@")
    echo "[RUN $RUN_COUNT] $name"
    echo "  env: ${extra_env:-<default>}"
    echo "  cmd: ${cmd[*]}"
    if (( DRY_RUN == 1 )); then return 0; fi
    local t0 rc=0
    t0="$(date +%s)"
    if [[ -n "$extra_env" ]]; then
        # shellcheck disable=SC2086
        run_marked "$log" env $extra_env "${cmd[@]}" || rc=$?
    else
        run_marked "$log" "${cmd[@]}" || rc=$?
    fi
    local dt=$(( $(date +%s) - t0 ))
    if (( rc != 0 )); then
        LAUNCH_FAILURES=$(( LAUNCH_FAILURES + 1 ))
        echo "  ERROR: $name exited with rc=$rc (see $log)"
    fi
    local pf_line dec_line pk_line vr_line hash_line idx_line
    pf_line="$(grep -E '^\[(RUN2_WARM|RUN1_COLD|FOLLOWUP)\] prefill:' "$log" | tail -n 1 || true)"
    dec_line="$(grep -E '^\[(RUN2_WARM|RUN1_COLD|FOLLOWUP)\] DECODE' "$log" | tail -n 1 || true)"
    vr_line="$(grep -E '^\[q4h_m4\] verify ms by rows:' "$log" | tail -n 1 || true)"
    idx_line="$(grep -E '^\[q4h_m4\] draft index calls=' "$log" | tail -n 1 || true)"
    pk_line="$(grep -E 'PASSKEY' "$log" | tail -n 1 || true)"
    hash_line="$(grep -E 'token_hash=' "$log" | tail -n 1 || true)"
    echo "  done in ${dt}s (rc=$rc)"
    [[ -n "$pf_line"   ]] && echo "  $pf_line"
    [[ -n "$dec_line"  ]] && echo "  $dec_line"
    [[ -n "$vr_line"   ]] && echo "  $vr_line"
    [[ -n "$idx_line"  ]] && echo "  $idx_line"
    [[ -n "$pk_line"   ]] && echo "  $pk_line"
    if [[ -n "$hash_line" ]]; then
        echo "  $hash_line"
    else
        echo "  ERROR: missing token_hash in $log"
    fi
}

DEC_NGEN=256
SITES_NGEN=256
DEC_RUNS=2
PROMPTS_STD=("c11" "prose")
PROMPTS_CHAIN=("c11" "tetris")
CROSS_NGEN=450
if (( SMOKE == 1 )); then
    DEC_NGEN=16
    SITES_NGEN=96
    DEC_RUNS=1
    PROMPTS_STD=("c11")
    PROMPTS_CHAIN=("c11" "tetris")
    CROSS_NGEN=380
fi

run_ab_block() {
    local prefix="$1" title="$2" on_tag="$3" off_tag="$4" on_env="$5" off_env="$6" prompts_csv="$7"
    local IFS=','
    local -a prompts_arr=()
    read -ra prompts_arr <<< "$prompts_csv"
    IFS=$' \t\n'
    echo ""
    echo "=== $title ==="
    for (( r = 1; r <= ROUNDS; r++ )); do
        for prompt in "${prompts_arr[@]}"; do
            if (( r % 2 == 1 )); then
                order=("$on_tag" "$off_tag")
            else
                order=("$off_tag" "$on_tag")
            fi
            for v in "${order[@]}"; do
                local env_s; env_s="$( [[ "$v" == "$on_tag" ]] && echo "$on_env" || echo "$off_env" )"
                run_case "$COOL_SEC" "${prefix}_${prompt}_${v}_r${r}" "$env_s" \
                    -prompt "$prompt" -kv_fmt fp16 -mtp 7 -max_ctx 16384 -n_gen "$DEC_NGEN" -runs "$DEC_RUNS"
            done
        done
    done
    local sites_prompt="${prompts_arr[0]}"
    echo "--- ${prefix}: Matched-row CB verify pair (${sites_prompt}, Q4H_PROFILE_SITES=1; CB-level only) ---"
    run_case "$COOL_SEC" "${prefix}_${sites_prompt}_${on_tag}_sites" "${on_env} Q4H_PROFILE_SITES=1" \
        -prompt "$sites_prompt" -kv_fmt fp16 -mtp 7 -max_ctx 16384 -n_gen "$SITES_NGEN" -runs 1
    run_case "$COOL_SEC" "${prefix}_${sites_prompt}_${off_tag}_sites" "${off_env} Q4H_PROFILE_SITES=1" \
        -prompt "$sites_prompt" -kv_fmt fp16 -mtp 7 -max_ctx 16384 -n_gen "$SITES_NGEN" -runs 1
}

STD_CSV="$(IFS=,; echo "${PROMPTS_STD[*]}")"
CHAIN_CSV="$(IFS=,; echo "${PROMPTS_CHAIN[*]}")"

# ---------------------------------------------------------------------------
# Section 1a: Verifier — Isolated EXISTING Overlap A/B (Q4H_RESIDENT_CONC=1 vs 0)
# ---------------------------------------------------------------------------
if has_section "overlap"; then
    run_ab_block "s1_overlap" \
        "Section 1a [Verifier]: Isolated EXISTING Overlap A/B (Q4H_RESIDENT_CONC=1 vs 0, uninstrumented)" \
        "conc1" "conc0" "Q4H_RESIDENT_CONC=1" "Q4H_RESIDENT_CONC=0" "$STD_CSV"

    if (( WITH_XCTRACE == 1 )); then
        echo "--- Section 1a-trace: Optional 1-launch Metal System Trace (CONC=1, separate from timing) ---"
        TRACE_OUT="$OUT_DIR/s1_conc1_metal_trace.trace"
        XCTRACE_CMD=(
            xcrun xctrace record --template "Metal System Trace" --output "$TRACE_OUT"
            --target-stdout -
            --env "Q4H_NO_CACHE_MUTATIONS=1"
            --env "Q4H_SKIP_BOOT_CACHE_VERIFY=1"
            --env "MPSGRAPH_ANE_BONDED_COMPILE_MODE=$ANE_BONDED_MODE"
        )
        if [[ -n "${ANEMLL_FORGE_DATA_DIR:-}" ]]; then
            XCTRACE_CMD+=(--env "ANEMLL_FORGE_DATA_DIR=$ANEMLL_FORGE_DATA_DIR")
        fi
        XCTRACE_CMD+=(
            --launch --
            "$APP_BIN" -NSAppSleepDisabled YES -hybrid_full -autoexit -no_cache_mutations -ane_layers 0 -moe_cache_mib "$MOE_CACHE_MIB"
            -prompt c11 -kv_fmt fp16 -mtp 7 -max_ctx 16384 -n_gen 32 -runs 1
        )
        if (( DRY_RUN == 1 )); then
            echo "  cmd: ${XCTRACE_CMD[*]}"
        else
            XTRC=0
            "${XCTRACE_CMD[@]}" > "$OUT_DIR/s1_xctrace.log" 2>&1 || XTRC=$?
            echo "[EXIT_CODE] rc=$XTRC" >> "$OUT_DIR/s1_xctrace.log"
            if (( XTRC != 0 )); then
                LAUNCH_FAILURES=$(( LAUNCH_FAILURES + 1 ))
                echo "  ERROR: xctrace capture exited with rc=$XTRC (see $OUT_DIR/s1_xctrace.log)"
            elif ! grep -Fq "[NO_CACHE_MUTATIONS] enabled=1" "$OUT_DIR/s1_xctrace.log" 2>/dev/null; then
                LAUNCH_FAILURES=$(( LAUNCH_FAILURES + 1 ))
                echo "  ERROR: s1_xctrace.log missing [NO_CACHE_MUTATIONS] enabled=1 startup marker"
            fi
        fi
    fi
fi

# ---------------------------------------------------------------------------
# Section 1b: Verifier — Isolated EXISTING Batch 2A Fusion A/B (Q4H_GDN_CONV_FUSE=1 vs 0)
# ---------------------------------------------------------------------------
if has_section "fusion"; then
    run_ab_block "s2_fusion" \
        "Section 1b [Verifier]: Isolated EXISTING Batch 2A Fusion A/B (Q4H_GDN_CONV_FUSE=1 vs 0, uninstrumented)" \
        "fuse1" "fuse0" "Q4H_GDN_CONV_FUSE=1" "Q4H_GDN_CONV_FUSE=0" "$STD_CSV"
fi

# ---------------------------------------------------------------------------
# Section 2: Drafter — Isolated EXISTING Early Stop A/B (Q4H_MTP_EARLY=1 vs 0, Q4H_GPU_CHAIN=0 on BOTH sides)
# ---------------------------------------------------------------------------
if has_section "early"; then
    run_ab_block "s3_early" \
        "Section 2 [Drafter]: Isolated EXISTING Early Stop A/B (Q4H_MTP_EARLY=1 vs 0, Q4H_GPU_CHAIN=0 on BOTH sides)" \
        "early1" "early0" "Q4H_GPU_CHAIN=0 Q4H_MTP_EARLY=1" "Q4H_GPU_CHAIN=0 Q4H_MTP_EARLY=0" "$STD_CSV"
fi

# ---------------------------------------------------------------------------
# Section 3: Whole Cycle — Isolated EXISTING GPU Chaining A/B (Q4H_GPU_CHAIN=1 vs 0)
#   Includes tetris (verified unchanged-text control on #31) alongside c11
# ---------------------------------------------------------------------------
if has_section "chain"; then
    run_ab_block "s4_chain" \
        "Section 3 [Whole Cycle]: Isolated EXISTING GPU Chaining A/B (Q4H_GPU_CHAIN=1 vs 0, c11 + tetris unchanged-text control)" \
        "chain1" "chain0" "Q4H_GPU_CHAIN=1" "Q4H_GPU_CHAIN=0" "$CHAIN_CSV"
fi

# ---------------------------------------------------------------------------
# Section 4: Required Standalone 32K Prefill Add-On (Independently Reported)
# ---------------------------------------------------------------------------
if has_section "32k" && (( SMOKE == 0 )); then
    PF32_COOL=$(( COOL_SEC == 0 ? 0 : (COOL_SEC < 30 ? 30 : COOL_SEC) ))
    echo ""
    echo "=== Section 4: Required Standalone 32K Prefill Add-On (-max_ctx 40960) ==="
    run_case "$PF32_COOL" "s5_pf32k_fp16_i8def" "" \
        -prompt prefill32k -kv_fmt fp16 -mtp 7 -max_ctx 40960 -n_gen 64 -runs 2
    run_case "$PF32_COOL" "s5_pf32k_fp16_i8_15" "Q4H_I8_PREFILL=15" \
        -prompt prefill32k -kv_fmt fp16 -mtp 7 -max_ctx 40960 -n_gen 64 -runs 2
    run_case "$PF32_COOL" "s5_pf32k_kv8_i8def" "" \
        -prompt prefill32k -kv_fmt kv8 -mtp 7 -max_ctx 40960 -n_gen 64 -runs 2
    run_case "$PF32_COOL" "s5_pf32k_kv8_i8_15" "Q4H_I8_PREFILL=15" \
        -prompt prefill32k -kv_fmt kv8 -mtp 7 -max_ctx 40960 -n_gen 64 -runs 2
fi

# ---------------------------------------------------------------------------
# Section 5: Necessary Correctness Checks (Crossing-6,144 + Long-Context 18K Follow-up)
# ---------------------------------------------------------------------------
if has_section "correctness"; then
    echo ""
    echo "=== Section 5: Correctness Checks (Crossing-6,144 + Long-Context 18K Two-Turn Follow-Up) ==="
    CROSS_FILE="$OUT_DIR/cross_6144_prompt.txt"
    if (( DRY_RUN == 0 )); then
python3 - "$CROSS_FILE" <<'PY'
import sys
p = sys.argv[1]
parts = [
    "<|im_start|>system\nReasoning effort is set to none.<|im_end|>\n"
    "<|im_start|>user\nReview the following architecture log and then write a long, complete, line-by-line C11 implementation with detailed explanations.\n\n"
]
# Sized to ~5,950 tokens (< -prompt_tokens 6050) so chat closing tags stay intact,
# decode starts below 6,144 (chaining active), and generation crosses 6,144 cleanly.
for i in range(1, 83):
    parts.append(
        f"Record {i}: Layer {(i % 40)} routes top-8 of 256 quantized experts with sigmoid-gated shared expert "
        f"and 4-stream hyper-connection mixing across GDN recurrent and QSA sparse attention blocks. "
        f"Measured ring throughput step {i} = {240 + (i % 37)}.{(i * 7) % 10} tok/s with checksum {1000 + i * 13}.\n"
    )
parts.append(
    "\nNow write a complete, detailed C11 implementation of a bounded lock-free SPSC ring buffer "
    "(header, atomic memory-order proof, full source code, and test harness) without truncating.<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
)
open(p, "w").write("".join(parts))
PY
    fi

    CROSS_COOL=$(( COOL_SEC == 0 ? 0 : 5 ))
    TT_COOL=$(( COOL_SEC == 0 ? 0 : 10 ))
    for kv in fp16 kv8; do
        for (( c = 1; c <= CROSS_REPS; c++ )); do
            run_case "$CROSS_COOL" "s6_cross6144_${kv}_r${c}" "Q4H_MTP_SPARSE=1" \
                -prompt "file:$CROSS_FILE" -prompt_tokens 6050 -kv_fmt "$kv" -mtp 7 -max_ctx 16384 -n_gen "$CROSS_NGEN" -runs 1
        done
        # 1 unchained control per format to verify chain=1 matches chain=0 across the 6,144 boundary
        run_case "$CROSS_COOL" "s6_cross6144_${kv}_chain0" "Q4H_MTP_SPARSE=1 Q4H_GPU_CHAIN=0" \
            -prompt "file:$CROSS_FILE" -prompt_tokens 6050 -kv_fmt "$kv" -mtp 7 -max_ctx 16384 -n_gen "$CROSS_NGEN" -runs 1
    done

    if (( SMOKE == 0 )); then
        # Long-context two-turn follow-up (pos ~17.5K > 6,144; NOT a chaining test because chaining ends at 6,144)
        # Use -n_gen 128 so coherent safety/refusal preambles on Turn 2 do not truncate right before the passkey.
        for kv in fp16 kv8; do
            run_case "$TT_COOL" "s6_twoturn_18k_${kv}" "Q4H_MTP_SPARSE=1" \
                -prompt prefill18k -followup -kv_fmt "$kv" -mtp 7 -max_ctx 24576 -n_gen 128 -runs 1
        done
    fi
fi

# ---------------------------------------------------------------------------
# Section 6: Optional 64K -max_ctx 65536 vs 70000 Repeat Stability Check (--with-64k)
#   Note: -NSAppSleepDisabled YES is set on every launch (NOT an App Nap on/off test)
# ---------------------------------------------------------------------------
if (( WITH_64K == 1 && SMOKE == 0 )); then
    PF64_COOL=$(( COOL_SEC == 0 ? 0 : (COOL_SEC < 30 ? 30 : COOL_SEC) ))
    echo ""
    echo "=== Section 6 (Optional): 64K -max_ctx 65536 (draft_index ON) vs 70000 (OFF) Repeat Stability ==="
    for r in 1 2; do
        run_case "$PF64_COOL" "s7_pf64k_fp16_ctx65536_r${r}" "Q4H_MTP_SPARSE=1" \
            -prompt prefill64k -kv_fmt fp16 -mtp 7 -max_ctx 65536 -n_gen 64 -runs 2
        run_case "$PF64_COOL" "s7_pf64k_fp16_ctx70000_r${r}" "Q4H_MTP_SPARSE=1" \
            -prompt prefill64k -kv_fmt fp16 -mtp 7 -max_ctx 70000 -n_gen 64 -runs 2
    done
fi

if (( DRY_RUN == 1 )); then
    COOL_MIN=$(( TOTAL_COOL_SEC / 60 ))
    COOL_REM=$(( TOTAL_COOL_SEC % 60 ))
    echo "[DRY-RUN] Complete: planned_launches=$RUN_COUNT total_cooldown=${TOTAL_COOL_SEC}s (${COOL_MIN}m${COOL_REM}s)"
    exit 0
fi

# ---------------------------------------------------------------------------
# 7. Always generate retained, privacy-sanitized SUMMARY.md + session_results.json,
#    then fail explicitly (rc=2) if any launch/hash/correctness check failed.
# ---------------------------------------------------------------------------
SUMMARY="$OUT_DIR/SUMMARY.md"
JSON_OUT="$OUT_DIR/session_results.json"
SUMMARY_RC=0
python3 - "$OUT_DIR" "$SUMMARY" "$JSON_OUT" "$CHIP_BRAND" "$RAM_GB" "$GPU_INFO" "$OS_VER" "$OS_BUILD" "$XCODE_VER" "$POWER_INFO" "$ANE_BONDED_MODE" "$GIT_SHA" "$GIT_BRANCH" "$GIT_DIRTY" "$APP_SRC_DIRTY" "$BINARY_PROVENANCE" "$MOE_CACHE_MIB" "$SECTIONS" "$RUN_COUNT" "$TOTAL_COOL_SEC" "$ACTUAL_BIN_SHA256" "$BUILT_APP_SRC_DIRTY" <<'PY' || SUMMARY_RC=$?
import datetime, glob, json, os, re, sys

(out_dir, summary_path, json_path, chip, ram_s, gpu_info, os_ver, os_build,
 xcode_ver, power_info, ane_mode, git_sha, git_branch, git_dirty_s,
 app_dirty_s, provenance, cache_s, sections_s, run_count_s, cool_tot_s, bin_sha256, built_dirty_s) = sys.argv[1:23]

checkout_app_dirty = int(app_dirty_s)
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

home = os.path.expanduser("~")
def sanitize(s):
    if not s: return s
    if home and home != "/": s = s.replace(home, "~")
    return re.sub(r"/Users/[^/\s]+", "~", s)

def parse_log(path, tag_order=("RUN2_WARM", "RUN1_COLD")):
    txt = open(path, errors="replace").read()
    m_rc = re.findall(r"\[EXIT_CODE\] rc=(-?\d+)", txt)
    rc = int(m_rc[-1]) if m_rc else None
    res = {
        "file": os.path.basename(path),
        "exit_code": rc,
        "disturbed": "[DISTURBED]" in txt,
        "no_cache_mutations": "[NO_CACHE_MUTATIONS] enabled=1" in txt,
    }
    for tag in tag_order:
        m_pf = re.search(rf"\[{tag}\] prefill:\s*(\d+) tok in ([\d.]+) ms \(([\d.]+) t/s\).*thermal=(\S+)", txt)
        m_dec = re.search(
            rf"\[{tag}\] DECODE \([^)]+\):\s*(\d+) tok in ([\d.]+) ms -> ([\d.]+) tok/s "
            rf"\(med_cyc=([\d.]+) ms\) \| first_cyc=([\d.]+) ms max_cyc=([\d.]+) ms \| "
            rf"fp=([\d.]+) MB \| avail=([\d.]+) MB \| comp=([\d.]+) MB.*wired=([\d.]+)% \| thermal=(\S+)", txt)
        m_mtp = re.search(
            rf"\[{tag}\] MTP(\d+) STATS \| cycles=(\d+) drafted=(\d+) accepted=(\d+) \(([\d.]+)%\) \| "
            rf"committed=([\d.]+) tok/cyc", txt)
        m_pk = re.search(rf"\[{tag}\] PASSKEY (\S+)", txt)
        m_hash = re.search(rf"\[{tag}\] WORK .*token_hash=([0-9a-fA-F]+)", txt)
        if m_pf or m_dec:
            res["tag"] = tag
            if m_pf:
                res["pf_tok"] = int(m_pf.group(1))
                res["pf_ms"] = float(m_pf.group(2))
                res["pf_tps"] = float(m_pf.group(3))
                res["pf_thermal"] = m_pf.group(4)
            if m_dec:
                res["dec_tok"] = int(m_dec.group(1))
                res["dec_ms"] = float(m_dec.group(2))
                res["dec_tps"] = float(m_dec.group(3))
                res["med_cyc"] = float(m_dec.group(4))
                res["max_cyc"] = float(m_dec.group(6))
                res["comp_mb"] = float(m_dec.group(9))
                res["avail_mb"] = float(m_dec.group(8))
                res["wired_pct"] = float(m_dec.group(10))
                res["thermal"] = m_dec.group(11)
            if m_mtp:
                res["cycles"] = int(m_mtp.group(2))
                res["drafted"] = int(m_mtp.group(3))
                res["accepted"] = int(m_mtp.group(4))
                res["accept_pct"] = float(m_mtp.group(5))
                res["tok_per_cyc"] = float(m_mtp.group(6))
            if m_pk: res["passkey"] = m_pk.group(1)
            if m_hash: res["token_hash"] = m_hash.group(1)
            break
    m_idx = re.findall(r"\[q4h_m4\] draft index calls=(\d+) visible=(\d+) selected=(\d+)", txt)
    if m_idx:
        c, v, sel = map(int, m_idx[-1])
        res["draft_index"] = {"calls": c, "visible": v, "selected": sel}
    m_vr = re.findall(r"\[q4h_m4\] verify ms by rows:(.*)", txt)
    if m_vr:
        res["verify_ms_by_rows"] = {
            int(k): {"ms": float(ms), "n": int(n)}
            for k, ms, n in re.findall(r"(\d+)=([\d.]+)\((\d+)\)", m_vr[-1])
        }
    m_cyc = re.findall(r"\[q4h_m4\] decode gpu per cycle: wall ([\d.]+) ms, busy ([\d.]+)", txt)
    if m_cyc:
        res["gpu_wall_ms"] = float(m_cyc[-1][0])
        res["gpu_busy_ms"] = float(m_cyc[-1][1])
    m_md = re.findall(r"\[q4h_m4\] MTP direct drafts=(\d+)", txt)
    if m_md:
        res["mtp_direct_drafts"] = int(m_md[-1])
    res["flags"] = {
        "gdn_conv_fuse_on": ("fused GDN conv1d+recur decode on" in txt),
        "gpu_chain_on": ("GPU-chained verify->accept->rollback->draft on" in txt),
        "draft_gpu_gate_on": ("draft loop stops on the GPU:" in txt),
    }
    return res

banner = []
for p in sorted(glob.glob(os.path.join(out_dir, "s*.log"))):
    for ln in open(p, errors="replace"):
        s = sanitize(ln.rstrip("\n"))
        if any(k in s for k in ("OS: Version", "[q4h_m4]", "[ANEMLL-FORGE Qwen4 M4")):
            if not any(x in s for x in ("decode gpu per cycle", "verify ms by rows", "draft index calls=", "MTP direct drafts=", "draft loop stops")):
                banner.append(s)
    if banner:
        break

payload = {
    "schema_version": 3,
    "session_type": "m5u_consolidated_decode_first_plus_32k",
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "system": {
        "chip_brand": chip, "ram_gb": int(ram_s), "gpu_info": gpu_info,
        "os_version": os_ver, "os_build": os_build, "xcode": xcode_ver,
        "power_mode": power_info, "ane_bonded_mode": ane_mode,
    },
    "build": {
        "git_sha": git_sha, "git_branch": git_branch,
        "git_dirty": int(git_dirty_s), "app_src_dirty": effective_app_dirty,
        "built_app_src_dirty": built_app_dirty, "checkout_app_src_dirty": checkout_app_dirty,
        "app_src_dirty_status": app_src_dirty_status,
        "binary_provenance": provenance,
        "bin_sha256": bin_sha256,
        "cache_safety": "pending",
        "moe_cache_mib": int(cache_s), "sections": sections_s,
        "planned_launches": int(run_count_s), "total_cooldown_sec": int(cool_tot_s),
        "startup_banner": banner[:16],
    },
    "overlap_ab": {}, "overlap_sites": {}, "overlap_summary": {},
    "fusion_ab": {},  "fusion_sites": {},  "fusion_summary": {},
    "early_ab": {},   "early_sites": {},   "early_summary": {},
    "chain_ab": {},   "chain_sites": {},   "chain_summary": {},
    "prefill_32k": [], "cross_6144": {}, "cross_6144_verdict": {},
    "twoturn_18k": {}, "optional_64k": [], "optional_xctrace": None,
    "validation": {"status": "PASS", "passed": True, "execution_passed": True, "correctness_resolved": True, "timing_valid": True, "failures": [], "review_required": [], "disturbed_runs": [], "warnings": []},
}

failures = payload["validation"]["failures"]
review_required = payload["validation"]["review_required"]
disturbed_runs = payload["validation"]["disturbed_runs"]
warnings = payload["validation"]["warnings"]
checked_logs = 0
ncm_missing_logs = []

def check_basic_run(label, r, require_dec=True, require_passkey=False, require_draft_index=False):
    global checked_logs
    checked_logs += 1
    if r.get("exit_code") not in (0, None):
        failures.append(f"{label}: non-zero exit_code={r.get('exit_code')}")
    if r.get("exit_code") is None:
        failures.append(f"{label}: missing [EXIT_CODE] marker (aborted/incomplete)")
    if not r.get("no_cache_mutations"):
        ncm_missing_logs.append(label)
        failures.append(f"{label}: missing [NO_CACHE_MUTATIONS] enabled=1 marker")
    if require_dec and "dec_tps" not in r:
        failures.append(f"{label}: missing DECODE metrics")
    if not r.get("token_hash"):
        failures.append(f"{label}: missing token_hash")
    r["timing_valid"] = (not r.get("disturbed"))
    if r.get("disturbed"):
        msg = f"{label}: [DISTURBED] concurrent AnemllForgeMac detected (timing invalid)"
        disturbed_runs.append(label)
        warnings.append(msg)
    if require_passkey and r.get("passkey") != "PASS":
        failures.append(f"{label}: PASSKEY={r.get('passkey', 'MISSING')} (expected PASS)")
    if require_draft_index:
        calls = r.get("draft_index", {}).get("calls", 0)
        if calls <= 0:
            failures.append(f"{label}: draft_index calls={calls} (expected > 0)")

def collect_ab(prefix, dest_ab, dest_sites):
    for p in sorted(glob.glob(os.path.join(out_dir, f"{prefix}_*.log"))):
        base = os.path.basename(p)[:-4]
        if base.endswith("_sites"):
            r = parse_log(p, ("RUN1_COLD",))
            dest_sites[base] = r
            check_basic_run(base, r)
            continue
        m = re.match(rf"{prefix}_([^_]+)_([^_]+)_r(\d+)$", base)
        if not m: continue
        prompt, var, rnd = m.group(1), m.group(2), int(m.group(3))
        r = parse_log(p)
        r["round"] = rnd
        dest_ab.setdefault(prompt, {}).setdefault(var, []).append(r)
        check_basic_run(base, r)

collect_ab("s1_overlap", payload["overlap_ab"], payload["overlap_sites"])
collect_ab("s2_fusion",  payload["fusion_ab"],  payload["fusion_sites"])
collect_ab("s3_early",   payload["early_ab"],   payload["early_sites"])
collect_ab("s4_chain",   payload["chain_ab"],   payload["chain_sites"])

for p in sorted(glob.glob(os.path.join(out_dir, "s5_pf32k_*.log"))):
    r = parse_log(p); r["case"] = os.path.basename(p)[:-4]
    check_basic_run(r["case"], r, require_passkey=True, require_draft_index=True)
    r["pf_tps_valid"] = r.get("pf_tps") if r["timing_valid"] else None
    r["dec_tps_valid"] = r.get("dec_tps") if r["timing_valid"] else None
    payload["prefill_32k"].append(r)

for p in sorted(glob.glob(os.path.join(out_dir, "s6_cross6144_*.log"))):
    base = os.path.basename(p)[:-4]
    m = re.match(r"s6_cross6144_(fp16|kv8)_(.+)$", base)
    if m:
        r = {"run": m.group(2), **parse_log(p, ("RUN1_COLD",))}
        payload["cross_6144"].setdefault(m.group(1), []).append(r)
        check_basic_run(base, r)

# Programmatically verify crossing-6,144 determinism & boundary crossing per format.
# Distinguish hard failures (failed launch, missing hash, did not cross 6144, draft_index==0,
# or repeat mismatch WITHIN the same chain=1 case) from a review warning when distinct valid
# cases (chain=1 vs chain=0) produce different greedy text despite clean crossing and stable repeats.
for kv, runs in payload["cross_6144"].items():
    reasons = []
    cross_warnings = []
    rep_hashes = []
    chain0_hash = None
    has_chain0 = False
    for r in runs:
        p0 = r.get("pf_tok", 0)
        p1 = p0 + r.get("dec_tok", 0)
        if p0 <= 0 or p0 >= 6144:
            reasons.append(f"{r['run']}: start_pos={p0} not < 6144")
        if p1 <= 6144:
            reasons.append(f"{r['run']}: end_pos={p1} did not cross 6144")
        di_calls = r.get("draft_index", {}).get("calls", 0)
        if di_calls <= 0:
            reasons.append(f"{r['run']}: draft_index calls={di_calls} (expected > 0)")
        h = r.get("token_hash")
        if r["run"] == "chain0":
            has_chain0 = True
            if not h:
                reasons.append("chain0: missing token_hash")
            else:
                chain0_hash = h
        else:
            if not h:
                reasons.append(f"{r['run']}: missing token_hash")
            else:
                rep_hashes.append(h)
    uniq_rep = sorted(set(rep_hashes))
    if len(uniq_rep) != 1:
        reasons.append(f"repeat hashes unstable/missing within chain=1 repeats: {uniq_rep}")
    chain_vs_unchained_match = None
    cross_path_comparison = "NOT_APPLICABLE"
    if len(uniq_rep) == 1 and chain0_hash:
        chain_vs_unchained_match = (uniq_rep[0] == chain0_hash)
        if chain_vs_unchained_match:
            cross_path_comparison = "MATCH"
        else:
            cross_path_comparison = "DIVERGED_REVIEW_REQUIRED"
            w = (
                f"cross_6144[{kv}]: chain=1 ({uniq_rep[0]}) != chain=0 ({chain0_hash}) "
                f"text differs across distinct paths (repeats deterministic; cross-path speed comparison suppressed)"
            )
            cross_warnings.append(w)
            review_required.append(w)
            warnings.append(w)
    exec_ok = (len(reasons) == 0)
    corr_ok = exec_ok and (cross_path_comparison != "DIVERGED_REVIEW_REQUIRED")
    v_status = "FAIL" if not exec_ok else ("REVIEW_REQUIRED" if cross_path_comparison == "DIVERGED_REVIEW_REQUIRED" else "PASS")
    verdict = {
        "status": v_status,
        "execution_passed": exec_ok,
        "correctness_resolved": corr_ok,
        "cross_path_comparison": cross_path_comparison,
        "speed_comparison_suppressed": (cross_path_comparison == "DIVERGED_REVIEW_REQUIRED"),
        "reasons": reasons,
        "warnings": cross_warnings,
        "repeat_hashes": uniq_rep,
        "repeat_count": len(rep_hashes),
        "chain0_present": has_chain0,
        "chain0_hash": chain0_hash,
        "chain_vs_unchained_match": chain_vs_unchained_match,
    }
    payload["cross_6144_verdict"][kv] = verdict
    if reasons:
        failures.append(f"cross_6144[{kv}]: " + "; ".join(reasons))

for p in sorted(glob.glob(os.path.join(out_dir, "s6_twoturn_18k_*.log"))):
    base = os.path.basename(p)[:-4]
    t1 = parse_log(p, ("RUN1_COLD",))
    t2 = parse_log(p, ("FOLLOWUP",))
    payload["twoturn_18k"][base] = {"turn1": t1, "turn2_followup": t2}
    check_basic_run(f"{base}[turn1]", t1, require_passkey=True)
    check_basic_run(f"{base}[turn2]", t2, require_passkey=True)

for p in sorted(glob.glob(os.path.join(out_dir, "s7_pf64k_*.log"))):
    r = parse_log(p); r["case"] = os.path.basename(p)[:-4]
    check_basic_run(r["case"], r, require_passkey=True)
    r["pf_tps_valid"] = r.get("pf_tps") if r["timing_valid"] else None
    r["dec_tps_valid"] = r.get("dec_tps") if r["timing_valid"] else None
    payload["optional_64k"].append(r)

xctrace_log = os.path.join(out_dir, "s1_xctrace.log")
if os.path.exists(xctrace_log):
    checked_logs += 1
    xtxt = open(xctrace_log, errors="replace").read()
    xrc_m = re.findall(r"\[EXIT_CODE\] rc=(-?\d+)", xtxt)
    xrc = int(xrc_m[-1]) if xrc_m else None
    xncm = "[NO_CACHE_MUTATIONS] enabled=1" in xtxt
    xinfo = {
        "file": "s1_xctrace.log",
        "exit_code": xrc,
        "no_cache_mutations": xncm,
        "trace_exists": os.path.exists(os.path.join(out_dir, "s1_conc1_metal_trace.trace")),
    }
    payload["optional_xctrace"] = xinfo
    if xrc != 0:
        failures.append(f"s1_xctrace: non-zero/missing exit_code={xrc}")
    if not xncm:
        ncm_missing_logs.append("s1_xctrace")
        failures.append("s1_xctrace: missing [NO_CACHE_MUTATIONS] enabled=1 marker")

if checked_logs == 0:
    failures.append("no launch logs executed/parsed (nothing ran)")

cache_safety_verified = (checked_logs > 0 and len(ncm_missing_logs) == 0)
payload["build"]["cache_safety"] = "verified_no_cache_mutations" if cache_safety_verified else "UNVERIFIED_MISSING_MARKER"
cache_safe_label = "verified (`-no_cache_mutations`)" if cache_safety_verified else f"UNVERIFIED (missing `[NO_CACHE_MUTATIONS] enabled=1` in {len(ncm_missing_logs)} log(s); checked={checked_logs})"

def fmt_spread(vals):
    if not vals: return "-"
    if len(vals) == 1: return f"{vals[0]:.2f}"
    return f"{min(vals):.2f}–{max(vals):.2f}"

lines = [
    f"# ANEMLL Forge Consolidated Decode-First Session — {chip} ({ram_s} GB)",
    "",
    "> **Diagnostic scope:** Sections 1a (`Q4H_RESIDENT_CONC`), 1b (`Q4H_GDN_CONV_FUSE`), 2 (`Q4H_MTP_EARLY` with `Q4H_GPU_CHAIN=0` on both sides), and 3 (`Q4H_GPU_CHAIN`) isolate **existing** switches in `33e340b` (not a new speedup claim; further intra-layer verifier fusion is unimplemented).",
    "",
]

def fmt_ab_section(title, ab, sites, sum_dest, on_key, off_key):
    if not ab and not sites: return []
    out = [f"## {title}"]
    out.append("| Prompt | Variant | n | Mean tok/s | Range (min–max) | Delta vs Off | Mean med_cyc (ms) | tok/cyc | Unique Hashes | Parity | Disturbed | Thermal | Wired % |")
    out.append("|---|---|---:|---:|---|---:|---:|---:|---|---|---|---|---:|")
    for pr in sorted(ab.keys()):
        on_runs = ab[pr].get(on_key, [])
        off_runs = ab[pr].get(off_key, [])
        on_hashes = sorted({x.get("token_hash") for x in on_runs if x.get("token_hash")})
        off_hashes = sorted({x.get("token_hash") for x in off_runs if x.get("token_hash")})
        on_missing = any(not x.get("token_hash") or x.get("exit_code") != 0 for x in on_runs)
        off_missing = any(not x.get("token_hash") or x.get("exit_code") != 0 for x in off_runs)
        any_disturbed = any(x.get("disturbed") for x in (on_runs + off_runs))
        on_tps = [x["dec_tps"] for x in on_runs if "dec_tps" in x]
        off_tps = [x["dec_tps"] for x in off_runs if "dec_tps" in x]
        on_mean = (sum(on_tps) / len(on_tps)) if on_tps else 0.0
        off_mean = (sum(off_tps) / len(off_tps)) if off_tps else 0.0
        raw_delta = ((on_mean / off_mean) - 1.0) * 100.0 if (on_mean > 0 and off_mean > 0) else None

        repeat_unstable = (len(on_hashes) > 1 or len(off_hashes) > 1)
        det_hash_diff = (not on_missing and not off_missing and len(on_hashes) == 1 and len(off_hashes) == 1 and on_hashes != off_hashes)

        if repeat_unstable:
            failures.append(f"{title} [{pr}]: same-setting repeat hashes unstable (on={on_hashes}, off={off_hashes})")
        if det_hash_diff:
            rr_msg = (
                f"{title} [{pr}]: deterministic output hash differs between {on_key} ({on_hashes[0]}) "
                f"and {off_key} ({off_hashes[0]}) (speed comparison suppressed)"
            )
            review_required.append(rr_msg)
            warnings.append(rr_msg)

        suppressed_reason = None
        if on_missing or off_missing:
            suppressed_reason = "FAIL/MISSING_HASH"
        elif repeat_unstable:
            suppressed_reason = "UNSTABLE_HASH"
        elif det_hash_diff:
            suppressed_reason = "HASH_DIFF"
        elif any_disturbed:
            suppressed_reason = "DISTURBED"

        comp_status = (
            "FAIL" if (on_missing or off_missing)
            else "UNSTABLE_HASH_FAIL" if repeat_unstable
            else "HASH_DIFF_REVIEW_REQUIRED" if det_hash_diff
            else "DISTURBED_SUPPRESSED" if any_disturbed
            else "MATCH"
        )
        valid_delta = round(raw_delta, 3) if (raw_delta is not None and suppressed_reason is None) else None
        sum_dest[pr] = {
            "on_mean_tps": on_mean, "off_mean_tps": off_mean,
            "delta_pct": valid_delta,
            "delta_pct_raw": valid_delta,
            "delta_suppressed_reason": suppressed_reason,
            "comparison_status": comp_status,
            "on_hashes": on_hashes, "off_hashes": off_hashes,
            "any_disturbed": any_disturbed,
        }

        for vk in (on_key, off_key):
            runs = ab[pr].get(vk, [])
            if not runs: continue
            tps = [x["dec_tps"] for x in runs if "dec_tps" in x]
            cyc = [x["med_cyc"] for x in runs if "med_cyc" in x]
            tpc = [x["tok_per_cyc"] for x in runs if "tok_per_cyc" in x]
            hs = sorted({x.get("token_hash", "MISSING") for x in runs})
            th = "/".join(sorted({x.get("thermal", "-") for x in runs}))
            wd = [x["wired_pct"] for x in runs if "wired_pct" in x]
            dist_n = sum(1 for x in runs if x.get("disturbed"))
            dist_s = f"YES({dist_n})" if dist_n else "no"
            if any(not x.get("token_hash") for x in runs):
                par = "MISSING"
            elif len(hs) > 1:
                par = f"UNSTABLE({len(hs)})"
            elif vk == on_key:
                par = "ref"
            else:
                par = "EXACT" if (hs == on_hashes and len(on_hashes) == 1) else "DIFF"
            mean_tps = (sum(tps) / len(tps)) if tps else 0.0
            mean_cyc = (sum(cyc) / len(cyc)) if cyc else 0.0
            if vk == on_key:
                if suppressed_reason:
                    delta_s = f"SUPPRESSED ({suppressed_reason})"
                elif raw_delta is not None:
                    delta_s = f"{raw_delta:+.2f}%"
                else:
                    delta_s = "-"
            else:
                delta_s = "base"
            out.append(
                f"| `{pr}` | `{vk}` | {len(runs)} | {mean_tps:.2f} | {fmt_spread(tps)} | {delta_s} | {mean_cyc:.2f} | "
                f"{(sum(tpc)/len(tpc) if tpc else 0):.2f} | `{','.join(h[:8] for h in hs)}` | {par} | {dist_s} | {th} | {(sum(wd)/len(wd) if wd else 0):.0f}% |"
            )
    if sites:
        out.append("")
        out.append("Matched-row `Q4H_PROFILE_SITES=1` pair (CB-level only; cannot prove per-dispatch GPU overlap inside a CB):")
        out.append("| Case | Wall (ms) | Busy (ms) | Direct Drafts | Verify ms by rows (`T=2..8`) | Hash | Disturbed |")
        out.append("|---|---:|---:|---:|---|---|---|")
        for k in sorted(sites.keys()):
            r = sites[k]
            vr = " ".join(f"T{t}={v['ms']:.2f}({v['n']})" for t, v in sorted(r.get("verify_ms_by_rows", {}).items()))
            h = r.get("token_hash", "MISSING")
            out.append(f"| `{k}` | {r.get('gpu_wall_ms', 0):.2f} | {r.get('gpu_busy_ms', 0):.2f} | {r.get('mtp_direct_drafts','-')} | `{vr}` | `{h[:8]}` | {'YES' if r.get('disturbed') else 'no'} |")
    out.append("")
    return out

ab_lines = []
ab_lines += fmt_ab_section("Section 1a [Verifier] — Isolated Existing Overlap A/B (`Q4H_RESIDENT_CONC=1` vs `0`, Uninstrumented)", payload["overlap_ab"], payload["overlap_sites"], payload["overlap_summary"], "conc1", "conc0")
ab_lines += fmt_ab_section("Section 1b [Verifier] — Isolated Existing Batch 2A Fusion A/B (`Q4H_GDN_CONV_FUSE=1` vs `0`, Uninstrumented)", payload["fusion_ab"], payload["fusion_sites"], payload["fusion_summary"], "fuse1", "fuse0")
ab_lines += fmt_ab_section("Section 2 [Drafter] — Isolated Existing Early Stop A/B (`Q4H_MTP_EARLY=1` vs `0`, `Q4H_GPU_CHAIN=0` on BOTH sides)", payload["early_ab"], payload["early_sites"], payload["early_summary"], "early1", "early0")
ab_lines += fmt_ab_section("Section 3 [Whole Cycle] — Isolated Existing GPU Chaining A/B (`Q4H_GPU_CHAIN=1` vs `0`, Uninstrumented)", payload["chain_ab"], payload["chain_sites"], payload["chain_summary"], "chain1", "chain0")

exec_passed = (len(failures) == 0)
corr_resolved = exec_passed and (len(review_required) == 0)
timing_valid = (len(disturbed_runs) == 0)
overall_status = "FAIL" if not exec_passed else ("REVIEW_REQUIRED" if (not corr_resolved or not timing_valid) else "PASS")
payload["validation"]["status"] = overall_status
payload["validation"]["execution_passed"] = exec_passed
payload["validation"]["correctness_resolved"] = corr_resolved
payload["validation"]["timing_valid"] = timing_valid
payload["validation"]["passed"] = (overall_status == "PASS")

# Top-level Validation & Failure Summary
overall_label = "REVIEW REQUIRED" if overall_status == "REVIEW_REQUIRED" else overall_status
lines.append("## Validation & Failure Summary")
lines.append(
    f"- **Overall status:** **{overall_label}** "
    f"(execution_passed={exec_passed}, correctness_resolved={corr_resolved}, timing_valid={timing_valid}, "
    f"failures={len(failures)}, review_required={len(review_required)}, disturbed={len(disturbed_runs)}, warnings={len(warnings)})"
)
if failures:
    lines.append("- **Failures:**")
    for f in failures:
        lines.append(f"  - `FAIL`: {f}")
if review_required:
    lines.append("- **Review Required (execution succeeded; unresolved cross-path hash divergence):**")
    for rr in review_required:
        lines.append(f"  - `REVIEW REQUIRED`: {rr}")
if disturbed_runs:
    lines.append("- **Timing Invalid (`[DISTURBED]` concurrent Forge launches detected):**")
    for dr in disturbed_runs:
        lines.append(f"  - `TIMING INVALID`: `{dr}`")
if warnings:
    lines.append("- **Warnings (including `[DISTURBED]` / hash diffs):**")
    for w in warnings:
        lines.append(f"  - `WARN`: {w}")
lines += [
    "",
    "## System & Build",
    f"- **Chip / RAM:** {chip} / {ram_s} GB",
    f"- **GPU:** {gpu_info}",
    f"- **macOS / Xcode:** {os_ver} ({os_build}) | {xcode_ver}",
    f"- **Power / ANE mode:** {power_info} | `MPSGRAPH_ANE_BONDED_COMPILE_MODE={ane_mode}`",
    f"- **Commit / Provenance:** `{git_sha}` (`{git_branch}`, dirty={git_dirty_s}, app_src_dirty={effective_app_dirty} [built={built_app_dirty}, checkout={checkout_app_dirty}, status={app_src_dirty_status}]) | `{provenance}` | `bin_sha256={bin_sha256}` | cache-safe={cache_safe_label}",
    "- **Cache-safety scope:** Blocks app-level CoreAI/ANE/Vision cache audits/purges/compiles, `purgeMetalShaderCaches`, and ledger/debug-log/prefix-cache/weights-dir/saved-folder-pref writes. Opening the built `.app` normally (without `-no_cache_mutations`) has no guard and shares the real bundle ID (`com.anemll.forge`). Framework/OS-managed writes (e.g., `MTLCompilerService` Metal caches, AppKit/Foundation state, OS page cache) are outside app control.",
    f"- **Config:** MoE cache={cache_s} MiB | Sections=`{sections_s}` | Launches={run_count_s} | Cooldown={cool_tot_s}s",
    "",
    "## Startup Banner",
    "```text", *banner[:16], "```", "",
]
lines += ab_lines

if payload["prefill_32k"]:
    lines.append("## Section 4 — Standalone 32K Prefill Add-On (Independently Reported, `-max_ctx 40960`)")
    lines.append("| Case | Prompt tok | Prefill ms | Prefill tok/s | Post-32K Decode tok/s | Draft Index Calls | PASSKEY | Token Hash | Timing Valid | Disturbed | Thermal |")
    lines.append("|---|---:|---:|---:|---:|---:|---|---|---|---|---|")
    for r in payload["prefill_32k"]:
        di = r.get("draft_index", {}).get("calls", "-")
        h = r.get("token_hash", "MISSING")
        tv = r.get("timing_valid", True)
        pf_s = f"**{r.get('pf_tps',0):.1f}**" if tv else "INVALID (DISTURBED)"
        dec_s = f"{r.get('dec_tps',0):.1f}" if tv else "INVALID (DISTURBED)"
        lines.append(f"| `{r['case']}` | {r.get('pf_tok',0)} | {r.get('pf_ms',0):.1f} | {pf_s} | {dec_s} | {di} | {r.get('passkey','MISSING')} | `{h[:8]}` | {'YES' if tv else 'NO'} | {'YES' if r.get('disturbed') else 'no'} | {r.get('pf_thermal','-')} |")
    lines.append("")

if payload["cross_6144"]:
    lines.append("## Section 5a — Crossing-6,144 Determinism (`<6,144 -> >6,144`, `Q4H_MTP_SPARSE=1`)")
    for kv in ("fp16", "kv8"):
        v = payload["cross_6144_verdict"].get(kv)
        if v:
            if v["status"] == "FAIL":
                st = "FAIL: " + "; ".join(v["reasons"])
            elif v["status"] == "REVIEW_REQUIRED":
                st = "REVIEW REQUIRED: " + "; ".join(v["warnings"])
            else:
                st = "PASS"
            lines.append(f"- **`{kv}` verdict:** **{st}**")
    lines.append("")
    lines.append("| Format | Run | Pos (`start->end`) | Crossed 6144 | Decode tok/s | Cycles | Accepted | Draft Index (calls/vis/sel) | Token Hash | Disturbed |")
    lines.append("|---|---|---|---|---:|---:|---:|---|---|---|")
    for kv in ("fp16", "kv8"):
        for r in payload["cross_6144"].get(kv, []):
            di = r.get("draft_index", {})
            dis = f"{di.get('calls','-')}/{di.get('visible','-')}/{di.get('selected','-')}" if di else "-"
            p0 = r.get("pf_tok", 0)
            p1 = p0 + r.get("dec_tok", 0)
            crossed = "YES" if (0 < p0 < 6144 and p1 > 6144 and di.get("calls", 0) > 0) else "NO"
            lines.append(f"| `{kv}` | `{r['run']}` | `{p0}->{p1}` | {crossed} | {r.get('dec_tps',0):.2f} | {r.get('cycles','-')} | {r.get('accepted','-')} | `{dis}` | `{r.get('token_hash','MISSING')}` | {'YES' if r.get('disturbed') else 'no'} |")
    lines.append("")

if payload["twoturn_18k"]:
    lines.append("## Section 5b — Long-Context Two-Turn Follow-Up (`prefill18k -followup`, pos ~17.5K)")
    lines.append("> **Scope note:** This is a **long-context follow-up check**, NOT a chaining test — GPU chaining turns off at `6,144`, and stock `33e340b` CLI `-followup` (`HybridEngine.swift:5353`) only accepts `prefill18k`.")
    lines.append("| Case | Turn-1 PASSKEY | Turn-1 Hash | Turn-2 PASSKEY | Turn-2 Hash | Turn-2 Decode tok/s | Disturbed |")
    lines.append("|---|---|---|---|---|---:|---|")
    for k in sorted(payload["twoturn_18k"].keys()):
        t1, t2 = payload["twoturn_18k"][k]["turn1"], payload["twoturn_18k"][k]["turn2_followup"]
        dist = "YES" if (t1.get("disturbed") or t2.get("disturbed")) else "no"
        lines.append(f"| `{k}` | {t1.get('passkey','MISSING')} | `{t1.get('token_hash','MISSING')[:8]}` | {t2.get('passkey','MISSING')} | `{t2.get('token_hash','MISSING')[:8]}` | {t2.get('dec_tps',0):.2f} | {dist} |")
    lines.append("")

if payload["optional_64k"]:
    lines.append("## Section 6 (Optional) — 64K `-max_ctx 65536` (draft_index ON) vs `70000` (OFF) Repeat Stability")
    lines.append("> **Scope note:** `-NSAppSleepDisabled YES` is passed on every run; this checks 64K repeat stability with App Nap already disabled, NOT App Nap on vs off.")
    lines.append("| Case | Prefill tok/s | Post-64K Decode tok/s | max_cyc (ms) | Draft Index Calls | PASSKEY | Token Hash | Timing Valid | Disturbed | Thermal |")
    lines.append("|---|---:|---:|---:|---:|---|---|---|---|---|")
    for r in payload["optional_64k"]:
        di = r.get("draft_index", {}).get("calls", "-")
        h = r.get("token_hash", "MISSING")
        tv = r.get("timing_valid", True)
        pf_s = f"{r.get('pf_tps',0):.1f}" if tv else "INVALID (DISTURBED)"
        dec_s = f"{r.get('dec_tps',0):.1f}" if tv else "INVALID (DISTURBED)"
        lines.append(f"| `{r['case']}` | {pf_s} | {dec_s} | {r.get('max_cyc',0):.1f} | {di} | {r.get('passkey','MISSING')} | `{h[:8]}` | {'YES' if tv else 'NO'} | {'YES' if r.get('disturbed') else 'no'} | {r.get('thermal','-')} |")
    lines.append("")

lines += [
    "## Machine-Readable JSON (`session_results.json`)",
    "<details><summary>Click to expand compact session_results.json</summary>",
    "", "```json", json.dumps(payload, separators=(",", ":")), "```", "</details>",
]

with open(json_path, "w") as f:
    json.dump(payload, f, indent=2); f.write("\n")
with open(summary_path, "w") as f:
    f.write("\n".join(lines) + "\n")

if not payload["validation"]["execution_passed"]:
    sys.exit(2)
if not payload["validation"]["passed"]:
    sys.exit(3)
PY

VAL_STATUS="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("validation",{}).get("status","UNKNOWN"))' "$JSON_OUT" 2>/dev/null || echo 'UNKNOWN')"
echo ""
echo "========================================================================"
if (( SUMMARY_RC == 0 && LAUNCH_FAILURES == 0 )) && [[ "$VAL_STATUS" == "PASS" ]]; then
    echo "SESSION COMPLETE — VALIDATION PASS (rc=0; privacy-sanitized, all logs preserved):"
elif (( SUMMARY_RC == 3 && LAUNCH_FAILURES == 0 )) && [[ "$VAL_STATUS" == "REVIEW_REQUIRED" ]]; then
    echo "SESSION COMPLETE — REVIEW REQUIRED (rc=3; execution passed; unresolved cross-path hash divergence or disturbed timing; all logs preserved):"
else
    echo "SESSION COMPLETE — VALIDATION FAIL (status=$VAL_STATUS, rc=$SUMMARY_RC, launch_failures=$LAUNCH_FAILURES; summary & logs preserved):"
fi
echo "  SUMMARY.md:           $SUMMARY"
echo "  session_results.json: $JSON_OUT"
echo "========================================================================"
if (( LAUNCH_FAILURES != 0 || SUMMARY_RC == 2 )); then
    exit 2
elif (( SUMMARY_RC == 3 )); then
    exit 3
elif (( SUMMARY_RC != 0 )); then
    exit "$SUMMARY_RC"
fi
