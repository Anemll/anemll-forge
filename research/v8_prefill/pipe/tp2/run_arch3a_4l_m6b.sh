#!/bin/zsh
# Gate Arch 3A 4-Layer Real-Weight Prototype (L0..L3: 3 GDN + 1 Full Attention).
# 1. Exports real Qwen3.8-27B V8 L0..L3 weights + Core AI T=8 half-FFNs + FP32 refs on m6 (CPU-only, <500 MB RAM).
# 2. Syncs to m6b:~/tp2/arch3a_4l/, compiles tp2_arch3a_4l.
# 3. Acquires official m6b-ane lock, stops dual_replica, arms swap_watchdog.sh, journals Core AI loads,
#    runs --verify (TP0+TP1 vs FP32 ref) and --bench (ctx 8K/32K/64K/96K), cleans probe Core AI caches,
#    restores dual_replica, releases lock.
set -euo pipefail
S="/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/scripts"
ROOT="/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-tp2"
SRC="$ROOT/research/v8_prefill/pipe/tp2"
OUT="$ROOT/research/v8_prefill/results/25nov/tp2/arch3a_4l"
BUILDPY="/Users/anemll/SourceRelease/GITHUB/ML_playground/ane-vector-lut/coreai/.venv/bin/python"
LOCAL_EXP="/tmp/arch3a_4l_export"
HOST="10.1.12.62"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=5 -o HostKeyAlias=m6b.local "$HOST")
mkdir -p "$OUT"

if [[ "${SKIP_EXPORT:-0}" != "1" ]]; then
  echo "== [1/4] Exporting real Qwen3.8-27B V8 L0..L3 (CPU-only, zero ANE/GPU on m6) =="
  EXPORT_DIR="$HOME/Models/vq27b/export/release_vq3pA_mixh_s600_k1_mat" \
  MODEL="/Volumes/SSD4TB/Qwen3.8-27B" \
  "$BUILDPY" "$SRC/export_arch3a_4l.py" "$LOCAL_EXP" 2>&1 | tee "$OUT/export.log"
fi

echo "== [2/4] Syncing sources and exported weights to m6b:~/tp2/arch3a_4l/ and compiling =="
"${SSH[@]}" "mkdir -p ~/tp2/arch3a_4l ~/tp2/logs"
rsync -az -e "ssh -o HostKeyAlias=m6b.local" "$SRC/tp2_mix.metal" "$SRC/tp2_arch3a_4l.m" "$HOST:~/tp2/arch3a_4l/"
rsync -az --delete -e "ssh -o HostKeyAlias=m6b.local" "$LOCAL_EXP/" "$HOST:~/tp2/arch3a_4l/data/"
"${SSH[@]}" 'cd ~/tp2/arch3a_4l && xcrun clang -O2 -Wall -fobjc-arc -framework Foundation -framework Metal -framework IOSurface -lm -o tp2_arch3a_4l tp2_arch3a_4l.m'

echo "== [3/4] Acquiring official m6b-ane lock and pausing dual_replica =="
"$S/lock.sh" acquire m6b-ane neon "Arch 3A 4-layer real-weight verify + bench"
cleanup() {
  echo "== Restoring dual_replica and releasing m6b-ane lock =="
  "$S/replica.sh" start neon || true
  "$S/lock.sh" release m6b-ane neon || true
}
trap cleanup EXIT

"$S/replica.sh" stop neon

echo "== [4/4] Running --verify and --bench on m6b (Core AI mode 2 bonded, swap watchdog armed, jrnl.py logged) =="
"${SSH[@]}" 'set -euo pipefail
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
DIR=~/tp2/arch3a_4l
LOG=~/tp2/logs/arch3a_4l_run.log
WLOG=~/tp2/logs/arch3a_4l_swap.log
DYLIB=~/tp2_mlp/src/build/libcoreai_bridge.dylib
P0="$DIR/data/tp0_ffn_L00-03.aimodel"
P1="$DIR/data/tp1_ffn_L00-03.aimodel"

~/pp2/tools/swap_watchdog.sh $$ 1024 "$WLOG" >/dev/null 2>&1 &
WPID=$!
trap "kill $WPID 2>/dev/null || true" EXIT
sleep 0.2

# Journal Core AI loads under ~/tp2/arch3a_4l/tp2_arch3a_4l (Rule 7)
ids=($(JRNL_PY="$DIR/tp2_arch3a_4l" "$PY" ~/pp2/tools/jrnl.py attempt arch3a_4l "$P0" "$P1"))
ok=failed
{
  echo "=== ARCH 3A 4-LAYER REAL-WEIGHT RUN ON $(hostname) $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  head -n 2 "$WLOG" 2>/dev/null || true
  MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 "$DIR/tp2_arch3a_4l" --verify "$DIR/data" "$DIR/tp2_mix.metal" "$DYLIB"
  MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 "$DIR/tp2_arch3a_4l" --bench  "$DIR/data" "$DIR/tp2_mix.metal" "$DYLIB" 100
  echo "--- Cleanup probe Core AI caches from same executable (Rule 8) ---"
  DEL_LIB="$DIR/libcoreai_del.dylib"
  if [[ ! -f "$DEL_LIB" ]]; then
    cat > "$DIR/coreai_del.swift" <<'SW'
import CoreAI
import Foundation
@_cdecl("coreai_delete_entries")
public func coreai_delete_entries(_ path: UnsafePointer<CChar>, _ err: UnsafeMutablePointer<CChar>, _ n: Int) -> Int32 {
    do { try AIModelCache.default.deleteEntries(for: URL(fileURLWithPath: String(cString: path))); return 0 }
    catch { _ = String(describing: error).withCString { p in strncpy(err, p, n - 1) }; return 1 }
}
SW
    xcrun swiftc -O -emit-library -o "$DEL_LIB" "$DIR/coreai_del.swift"
  fi
  if [[ "${KEEP_CACHE:-0}" != "1" ]]; then
    "$DIR/tp2_arch3a_4l" --delete-cache "$DEL_LIB" "$P0" || true
    "$DIR/tp2_arch3a_4l" --delete-cache "$DEL_LIB" "$P1" || true
  fi
  df -h / | tail -n 1
} 2>&1 | tee "$LOG"
ok=ok
JRNL_PY="$DIR/tp2_arch3a_4l" "$PY" ~/pp2/tools/jrnl.py result arch3a_4l "$ok" "${ids[1]}" "$P0"
JRNL_PY="$DIR/tp2_arch3a_4l" "$PY" ~/pp2/tools/jrnl.py result arch3a_4l "$ok" "${ids[2]}" "$P1"
'

rsync -az -e "ssh -o HostKeyAlias=m6b.local" "$HOST:~/tp2/logs/arch3a_4l_run.log" "$OUT/"
if [[ "${KEEP_EXPORT:-0}" != "1" ]]; then
  rm -rf "$LOCAL_EXP"
fi
echo "DONE. Raw logs in $OUT/"
