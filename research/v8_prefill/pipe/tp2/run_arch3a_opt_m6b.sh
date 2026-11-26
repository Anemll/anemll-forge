#!/bin/zsh
# Arch 3A Optimization Suite on m6b:
#   - p0=64 multi-tile INT8 KV attention parity
#   - T=16 GPU half-mixer parity
#   - Shared T=8 + T=16 Core AI mode 2 bonded half-FFN (1.0x weight sharing + wired delta + speed)
#   - Rank 0 (8192ch) vs Rank 1 (9216ch) vs 6144ch cold-SLC 4L FFN timing
#   - Simultaneous ANE || GPU FFN co-execution bandwidth test on M6 fabric
#   - Full 4-layer T=16 Arch 3A alternating loop across 8K, 32K, 64K, 96K
set -euo pipefail
S="/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/scripts"
ROOT="/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-tp2"
SRC="$ROOT/research/v8_prefill/pipe/tp2"
OUT="$ROOT/research/v8_prefill/results/25nov/tp2/arch3a_opt"
BUILDPY="/Users/anemll/SourceRelease/GITHUB/ML_playground/ane-vector-lut/coreai/.venv/bin/python"
LOCAL_OPT="/tmp/arch3a_opt_export"
HOST="10.1.12.62"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=5 -o HostKeyAlias=m6b.local "$HOST")
mkdir -p "$OUT"

if [[ "${SKIP_EXPORT:-0}" != "1" ]]; then
  echo "== [1/4] Exporting T8+T16 shared FFN, 6144ch FFN, and T16 / p0=64 FP32 refs (CPU-only on m6) =="
  EXPORT_DIR="$HOME/Models/vq27b/export/release_vq3pA_mixh_s600_k1_mat" \
  MODEL="/Volumes/SSD4TB/Qwen3.8-27B" \
  "$BUILDPY" "$SRC/export_arch3a_opt.py" "$LOCAL_OPT" 2>&1 | tee "$OUT/export_opt.log"
fi

echo "== [2/4] Syncing opt sources + packages to m6b:~/tp2/arch3a_opt/ and compiling =="
"${SSH[@]}" "mkdir -p ~/tp2/arch3a_opt ~/tp2/logs"
rsync -az -e "ssh -o HostKeyAlias=m6b.local" "$SRC/tp2_mix_t.metal" "$SRC/tp2_arch3a_opt.m" "$HOST:~/tp2/arch3a_opt/"
rsync -az --delete -e "ssh -o HostKeyAlias=m6b.local" "$LOCAL_OPT/" "$HOST:~/tp2/arch3a_opt/data/"
"${SSH[@]}" 'cd ~/tp2/arch3a_opt && xcrun clang -O2 -Wall -fobjc-arc -framework Foundation -framework Metal -framework IOSurface -lm -o tp2_arch3a_opt tp2_arch3a_opt.m'

echo "== [3/4] Acquiring official m6b-ane lock and pausing dual_replica =="
"$S/lock.sh" acquire m6b-ane neon "Arch 3A opt: T16, Rank1, ANE||GPU co-exec, p64 verify"
cleanup() {
  echo "== Restoring dual_replica and releasing m6b-ane lock =="
  "$S/replica.sh" start neon || true
  "$S/lock.sh" release m6b-ane neon || true
}
trap cleanup EXIT

"$S/replica.sh" stop neon

echo "== [4/4] Running verify-p64, verify-t16, and bench-opt on m6b =="
"${SSH[@]}" 'set -euo pipefail
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
BASE=~/tp2/arch3a_4l/data
DIR=~/tp2/arch3a_opt
LOG=~/tp2/logs/arch3a_opt_run.log
WLOG=~/tp2/logs/arch3a_opt_swap.log
DYLIB=~/tp2_mlp/src/build/libcoreai_bridge.dylib
PS="$DIR/data/tp0_ffn_L00-03_T8_T16.aimodel"
P6="$DIR/data/tp0_ffn6k_L00-03_T8.aimodel"
P1="$BASE/tp1_ffn_L00-03.aimodel"

~/pp2/tools/swap_watchdog.sh $$ 1024 "$WLOG" >/dev/null 2>&1 &
WPID=$!
trap "kill $WPID 2>/dev/null || true" EXIT
sleep 0.2

ids=($(JRNL_PY="$DIR/tp2_arch3a_opt" "$PY" ~/pp2/tools/jrnl.py attempt arch3a_opt "$PS" "$P1" "$P6"))
ok=failed
{
  echo "=== ARCH 3A OPT RUN ON $(hostname) $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  tail -n 1 "$WLOG" 2>/dev/null || true
  MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 "$DIR/tp2_arch3a_opt" --verify-p64 "$BASE" "$DIR/data" "$DIR/tp2_mix_t.metal"
  MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 "$DIR/tp2_arch3a_opt" --verify-t16 "$BASE" "$DIR/data" "$DIR/tp2_mix_t.metal"
  MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 "$DIR/tp2_arch3a_opt" --bench-opt  "$BASE" "$DIR/data" "$DIR/tp2_mix_t.metal" "$DYLIB" 80
  echo "--- Cleanup probe Core AI caches from same executable (Rule 8) ---"
  DEL_LIB=~/tp2/arch3a_4l/libcoreai_del.dylib
  "$DIR/tp2_arch3a_opt" --delete-cache "$DEL_LIB" "$PS" || true
  "$DIR/tp2_arch3a_opt" --delete-cache "$DEL_LIB" "$P1" || true
  "$DIR/tp2_arch3a_opt" --delete-cache "$DEL_LIB" "$P6" || true
  df -h / | tail -n 1
} 2>&1 | tee "$LOG"
ok=ok
JRNL_PY="$DIR/tp2_arch3a_opt" "$PY" ~/pp2/tools/jrnl.py result arch3a_opt "$ok" "${ids[1]}" "$PS"
JRNL_PY="$DIR/tp2_arch3a_opt" "$PY" ~/pp2/tools/jrnl.py result arch3a_opt "$ok" "${ids[2]}" "$P1"
JRNL_PY="$DIR/tp2_arch3a_opt" "$PY" ~/pp2/tools/jrnl.py result arch3a_opt "$ok" "${ids[3]}" "$P6"
'

rsync -az -e "ssh -o HostKeyAlias=m6b.local" "$HOST:~/tp2/logs/arch3a_opt_run.log" "$OUT/"
rm -rf "$LOCAL_OPT"
echo "DONE. Raw logs in $OUT/"
