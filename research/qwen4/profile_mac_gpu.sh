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
#   ./research/qwen4/profile_mac_gpu.sh [options]
#
# Options:
#   --app <path>       Path to AnemllForgeMac binary or .app bundle
#                      (auto-detects /Applications/AnemllForgeMac.app and ~/Applications/AnemllForgeMac.app)
#   --build            Build Release AnemllForgeMac from this checkout before running
#   --out <dir>        Output directory (default: ./forge_profile_<chip>_<timestamp>)
#   --cool <sec>       Cooldown seconds between benchmark runs (default: 45; use 0 for quick smoke)
#   --quick            Fast ~2 min profile (c11 + prefill4k/16k + GPU stage profiles; skips 64K & prose/tetris)
#   --no-64k           Skip 64K prefill tests (for 32 GB Macs or faster runs)
#   --kv-only <fmt>    Only run "fp16" or "kv8" in Phase 1/2 (default: both)
#   --mtp <n>          Primary MTP draft depth (default: 7)
#   --qsa-rep          Also run 64K QSA repeat micro-profile (Q4H_QSA_REP=1/2/4)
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
DO_BUILD=0
OUT_DIR=""
COOL_SEC=45
QUICK=0
SKIP_64K=0
KV_ONLY=""
MTP_DEPTH=7
DO_QSA_REP=0
DO_SUBMIT=0
DRY_RUN=0

usage() {
    sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --app)      APP_BIN="$2"; shift 2 ;;
        --build)    DO_BUILD=1; shift ;;
        --out)      OUT_DIR="$2"; shift 2 ;;
        --cool)     COOL_SEC="$2"; shift 2 ;;
        --quick)    QUICK=1; COOL_SEC=10; SKIP_64K=1; shift ;;
        --no-64k)   SKIP_64K=1; shift ;;
        --kv-only)  KV_ONLY="$2"; shift 2 ;;
        --mtp)      MTP_DEPTH="$2"; shift 2 ;;
        --qsa-rep)  DO_QSA_REP=1; shift ;;
        --submit)   DO_SUBMIT=1; shift ;;
        --dry-run)  DRY_RUN=1; shift ;;
        -h|--help)  usage ;;
        *)          echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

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
GIT_BRANCH="$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || echo 'unknown')"
GIT_DIRTY="$(git -C "$REPO_ROOT" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"

# Global ANE compile mode hygiene (even though -ane_layers 0 runs GPU-only)
if [[ "$CHIP_BRAND" == *"M6"* ]] || [[ "$CHIP_BRAND" == *"M7"* ]]; then
    export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
elif [[ "$CHIP_BRAND" == *"M5"* ]] || [[ "$CHIP_BRAND" == *"M4"* ]]; then
    export MPSGRAPH_ANE_BONDED_COMPILE_MODE=1
fi

# Resident MoE cache budget: >=48 GB Macs hold all 40 layers (~20.5 GB) resident
if (( RAM_GB >= 48 )); then
    MOE_CACHE_MIB=24000
else
    MOE_CACHE_MIB=16000
    SKIP_64K=1
fi

CHIP_SLUG="$(echo "$CHIP_BRAND" | tr '[:upper:]' '[:lower:]' | sed 's/apple //; s/[^a-z0-9]/_/g; s/__*/_/g; s/^_//; s/_$//')"
STAMP="$(date +%Y%m%d_%H%M%S)"
if [[ -z "$OUT_DIR" ]]; then
    OUT_DIR="$(pwd)/forge_profile_${CHIP_SLUG}_${STAMP}"
fi
mkdir -p "$OUT_DIR"

# ---------------------------------------------------------------------------
# 2. Locate or build AnemllForgeMac binary
# ---------------------------------------------------------------------------
resolve_app_bin() {
    local cand="$1"
    if [[ -d "$cand" && -x "$cand/Contents/MacOS/AnemllForgeMac" ]]; then
        echo "$cand/Contents/MacOS/AnemllForgeMac"
    elif [[ -x "$cand" ]]; then
        echo "$cand"
    fi
}

if (( DO_BUILD == 1 )); then
    BUILD_DD="$OUT_DIR/derived_data"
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
        APP_BIN="$BUILD_DD/Build/Products/Release/AnemllForgeMac.app/Contents/MacOS/AnemllForgeMac"
    else
        APP_BIN="$BUILD_DD/Build/Products/Release/AnemllForgeMac.app/Contents/MacOS/AnemllForgeMac"
    fi
fi

if [[ -n "$APP_BIN" ]]; then
    RESOLVED="$(resolve_app_bin "$APP_BIN" || true)"
    if [[ -n "$RESOLVED" ]]; then APP_BIN="$RESOLVED"; fi
else
    for cand in \
        "/Applications/AnemllForgeMac.app" \
        "$HOME/Applications/AnemllForgeMac.app" \
        "$REPO_ROOT/build/Build/Products/Release/AnemllForgeMac.app"; do
        RESOLVED="$(resolve_app_bin "$cand" || true)"
        if [[ -n "$RESOLVED" ]]; then
            APP_BIN="$RESOLVED"
            break
        fi
    done
fi

if (( DRY_RUN == 0 )) && [[ ! -x "$APP_BIN" ]]; then
    echo "ERROR: AnemllForgeMac binary not found." >&2
    echo "Pass --app /path/to/AnemllForgeMac.app or --build to compile from source." >&2
    exit 1
fi

echo "========================================================================"
echo "ANEMLL Forge Mac GPU Profiler"
echo "  Chip:     $CHIP_BRAND (${RAM_GB} GB RAM)"
echo "  GPU:      $GPU_INFO"
echo "  macOS:    $OS_VER ($OS_BUILD)"
echo "  Commit:   $GIT_SHA ($GIT_BRANCH, dirty=$GIT_DIRTY)"
echo "  Binary:   $APP_BIN"
echo "  Cache:    ${MOE_CACHE_MIB} MiB | MTP=${MTP_DEPTH} | Cool=${COOL_SEC}s | Quick=${QUICK} | Skip64K=${SKIP_64K}"
echo "  Output:   $OUT_DIR"
echo "========================================================================"

# ---------------------------------------------------------------------------
# 3. Runner helper with cooldown
# ---------------------------------------------------------------------------
RUN_COUNT=0
run_case() {
    local name="$1"
    local extra_env="$2"
    shift 2
    local log="$OUT_DIR/${name}.log"

    if (( RUN_COUNT > 0 && COOL_SEC > 0 )); then
        echo "[COOL] Resting ${COOL_SEC}s before $name..."
        if (( DRY_RUN == 0 )); then sleep "$COOL_SEC"; fi
    fi
    RUN_COUNT=$(( RUN_COUNT + 1 ))

    local cmd=("$APP_BIN" -hybrid_full -autoexit -ane_layers 0 -moe_cache_mib "$MOE_CACHE_MIB" "$@")
    echo "[RUN $RUN_COUNT] $name"
    echo "  env: ${extra_env:-<default>}"
    echo "  cmd: ${cmd[*]}"

    if (( DRY_RUN == 1 )); then
        return 0
    fi

    local t0
    t0="$(date +%s)"
    if [[ -n "$extra_env" ]]; then
        # shellcheck disable=SC2086
        env $extra_env "${cmd[@]}" > "$log" 2>&1 || {
            echo "  WARN: $name exited non-zero (see $log)"
        }
    else
        "${cmd[@]}" > "$log" 2>&1 || {
            echo "  WARN: $name exited non-zero (see $log)"
        }
    fi
    local dt=$(( $(date +%s) - t0 ))

    # Print quick one-line preview
    local pf_line dec_line pk_line
    pf_line="$(grep -E '^\[RUN2_WARM\] prefill:|^\[RUN1_COLD\] prefill:' "$log" | tail -n 1 || true)"
    dec_line="$(grep -E '^\[RUN2_WARM\] DECODE|^\[RUN1_COLD\] DECODE' "$log" | tail -n 1 || true)"
    pk_line="$(grep -E 'PASSKEY' "$log" | tail -n 1 || true)"
    echo "  done in ${dt}s"
    if [[ -n "$pf_line"  ]]; then echo "  $pf_line";  fi
    if [[ -n "$dec_line" ]]; then echo "  $dec_line"; fi
    if [[ -n "$pk_line"  ]]; then echo "  $pk_line";  fi
}

KV_LIST=("fp16" "kv8")
if [[ -n "$KV_ONLY" ]]; then
    KV_LIST=("$KV_ONLY")
fi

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
    done
    # MTP depth comparison on c11 (checks if serial T=1 drafter favors shallower MTP on Ultra)
    if (( MTP_DEPTH != 5 )); then
        run_case "p1_decode_c11_fp16_mtp5" "" \
            -prompt c11 -kv_fmt fp16 -mtp 5 -max_ctx 16384 -n_gen 256 -runs 2
    fi
fi

# ---------------------------------------------------------------------------
# Phase 2: Clean Prefill Sweep (4K -> 16K -> 64K + post-prefill decode + PASSKEY)
# ---------------------------------------------------------------------------
echo ""
echo "=== Phase 2: Clean Prefill Sweep ==="
run_case "p2_prefill4k_fp16_i8def" "" \
    -prompt prefill4k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 16384 -n_gen 64 -runs 2
run_case "p2_prefill4k_fp16_i8_15" "Q4H_I8_PREFILL=15" \
    -prompt prefill4k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 16384 -n_gen 64 -runs 2
run_case "p2_prefill16k_fp16_i8def" "" \
    -prompt prefill16k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 24576 -n_gen 64 -runs 2
run_case "p2_prefill16k_fp16_i8_15" "Q4H_I8_PREFILL=15" \
    -prompt prefill16k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 24576 -n_gen 64 -runs 2

if (( SKIP_64K == 0 )); then
    run_case "p2_prefill64k_fp16_i8def" "" \
        -prompt prefill64k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 70000 -n_gen 64 -runs 2
    run_case "p2_prefill64k_fp16_i8_15" "Q4H_I8_PREFILL=15" \
        -prompt prefill64k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 70000 -n_gen 64 -runs 2
    if [[ "$KV_ONLY" != "fp16" ]]; then
        run_case "p2_prefill64k_kv8_i8def" "" \
            -prompt prefill64k -kv_fmt kv8 -mtp "$MTP_DEPTH" -max_ctx 70000 -n_gen 64 -runs 2
        run_case "p2_prefill64k_kv8_i8_15" "Q4H_I8_PREFILL=15" \
            -prompt prefill64k -kv_fmt kv8 -mtp "$MTP_DEPTH" -max_ctx 70000 -n_gen 64 -runs 2
    fi
fi

# ---------------------------------------------------------------------------
# Phase 3: Deep GPU Kernel-Stage Profiling (isolated runs)
# ---------------------------------------------------------------------------
echo ""
echo "=== Phase 3: GPU Kernel-Stage Profiling ==="

# 3a. Decode GPU busy/idle gaps + per-row verify times (NO 40L sync barriers!)
run_case "p3_prof_decode_sites_fp16" "Q4H_PROFILE_SITES=1 Q4H_PROFILE_CYCLES=1" \
    -prompt c11 -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 16384 -n_gen 256 -runs 1

# 3b. Exact 40-layer verify (every live batch T on cycles 10..19) + 1-step blk.40 MTP drafter stages
run_case "p3_prof_decode_40l_mtp_fp16" "Q4H_PROFILE_40L=1 Q4H_PROFILE_MTP=1" \
    -prompt c11 -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 16384 -n_gen 256 -runs 1

# 3c. Prefill per-stage GPU timings at 4K (default I8=3 and full I8=15)
#     Use -n_gen 1 since Q4H_PROFILE_PF repeats layer 0/2 stages in-place to time them.
run_case "p3_prof_pf4k_i8def" "Q4H_PROFILE_PF=1 Q4H_PROFILE_SITES=1" \
    -prompt prefill4k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 16384 -n_gen 1 -runs 1
run_case "p3_prof_pf4k_i8_15" "Q4H_I8_PREFILL=15 Q4H_PROFILE_PF=1 Q4H_PROFILE_SITES=1" \
    -prompt prefill4k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 16384 -n_gen 1 -runs 1

# 3d. Prefill 64K GDN vs QSA split & idle gaps (plus optional QSA repeat micro-profile)
if (( SKIP_64K == 0 )); then
    run_case "p3_prof_pf64k_sites_i8_15" "Q4H_I8_PREFILL=15 Q4H_PROFILE_SITES=1" \
        -prompt prefill64k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 70000 -n_gen 1 -runs 1
    if (( DO_QSA_REP == 1 )); then
        run_case "p3_prof_pf64k_qsa_scores" "Q4H_I8_PREFILL=15 Q4H_QSA_REP=1" \
            -prompt prefill64k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 70000 -n_gen 1 -runs 1
        run_case "p3_prof_pf64k_qsa_select" "Q4H_I8_PREFILL=15 Q4H_QSA_REP=2" \
            -prompt prefill64k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 70000 -n_gen 1 -runs 1
        run_case "p3_prof_pf64k_qsa_attend" "Q4H_I8_PREFILL=15 Q4H_QSA_REP=4" \
            -prompt prefill64k -kv_fmt fp16 -mtp "$MTP_DEPTH" -max_ctx 70000 -n_gen 1 -runs 1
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
python3 - "$OUT_DIR" "$SUMMARY" "$JSON_OUT" "$CHIP_BRAND" "$RAM_GB" "$GPU_INFO" "$OS_VER" "$OS_BUILD" "$POWER_INFO" "$GIT_SHA" "$GIT_BRANCH" "$GIT_DIRTY" "$MOE_CACHE_MIB" "$MTP_DEPTH" <<'PY'
import datetime, glob, json, os, re, sys

(out_dir, summary_path, json_path, chip, ram_gb_s, gpu_info, os_ver, os_build,
 power_info, git_sha, git_branch, git_dirty_s, moe_cache_s, mtp_s) = sys.argv[1:15]

ram_gb = int(ram_gb_s)
git_dirty = int(git_dirty_s)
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
        if m_pf or m_dec:
            res["tag"] = tag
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
first_logs = sorted(glob.glob(os.path.join(out_dir, "p1_*.log")) + glob.glob(os.path.join(out_dir, "p2_*.log")))
if first_logs:
    t0 = open(first_logs[0], errors="replace").read()
    for ln in t0.splitlines():
        if any(k in ln for k in [
            "Metal4 NAX=", "INT8 prefill:", "two-stage", "exact-row", "draft loop",
            "Ultra ", "wide resident prefill", "fused GDN",
            "WARN", "GPU:", "resident", "HEAD1B", "OS:", "M3 Ultra", "sparse"
        ]):
            banner.append(sanitize(ln))
            m_nax = re.search(r"Metal4 NAX=(\d+)", ln)
            if m_nax:
                nax_enabled = (m_nax.group(1) == "1")
    banner = banner[:30]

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
        "moe_cache_mib": moe_cache_mib,
        "mtp_depth": mtp_depth,
        "nax_enabled": nax_enabled,
        "startup_banner": banner,
    },
    "decode": [],
    "prefill": [],
    "gpu_profiles": {},
}

lines = []
lines.append(f"# ANEMLL Forge Mac GPU Profile — {chip} ({ram_gb} GB)")
lines.append("")
lines.append("> **To share results:** attach `profile_results.json` (privacy-sanitized, no personal paths or hostnames) or paste this `SUMMARY.md`.")
lines.append("")
lines.append("## System & Build")
lines.append(f"- **Chip / RAM:** {chip} / {ram_gb} GB")
lines.append(f"- **GPU:** {gpu_info}")
lines.append(f"- **macOS:** {os_ver} ({os_build})")
lines.append(f"- **Power:** {power_info}")
lines.append(f"- **Repo Commit:** `{git_sha}` (`{git_branch}`, dirty={git_dirty})")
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
            "thermal": r.get("dec_thermal"),
        })
        lines.append(
            f"| `{name}` | {r.get('dec_tps', 0):.1f} | {r.get('med_cyc', 0):.2f} | "
            f"{r.get('tok_cyc', 0):.2f} | {r.get('acc_pct', 0):.1f}% | "
            f"{r.get('mtp_ms', 0):.2f} | `{r.get('pos_acc', '-')}` | {r.get('dec_thermal', '-')} |"
        )
    lines.append("")

# Phase 2: Prefill (sorted numerically by context length: 4k -> 16k -> 64k)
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
            "split_ms": r.get("pf_split_ms"),
            "thermal": r.get("pf_thermal"),
        })
        lines.append(
            f"| `{name}` | {r.get('pf_tok', 0)} | {r.get('pf_ms', 0):.1f} | "
            f"**{r.get('pf_tps', 0):.1f}** | {r.get('dec_tps', 0):.1f} | "
            f"{r.get('passkey', '-')} | {r.get('pf_thermal', '-')} |"
        )
    lines.append("")

# Phase 3: Deep GPU stage breakdowns (structured JSON + Markdown excerpts)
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

with open(json_path, "w") as f:
    json.dump(payload, f, indent=2)
    f.write("\n")

lines.append("## Machine-Readable JSON (`profile_results.json`)")
lines.append("<details>")
lines.append("<summary>Click to expand profile_results.json</summary>")
lines.append("")
lines.append("```json")
lines.append(json.dumps(payload, indent=2))
lines.append("```")
lines.append("</details>")

with open(summary_path, "w") as f:
    f.write("\n".join(lines) + "\n")
PY

ISSUE_TITLE="GPU Profile: ${CHIP_BRAND} (${RAM_GB} GB) @ ${GIT_SHA}"
ISSUE_URL="https://github.com/Anemll/anemll-forge/issues/new?title=$(python3 -c 'import urllib.parse,sys; print(urllib.parse.quote(sys.argv[1]))' "$ISSUE_TITLE")"

echo ""
echo "========================================================================"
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
