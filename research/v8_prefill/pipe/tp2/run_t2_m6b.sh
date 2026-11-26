#!/bin/zsh
# Gate T2 (GPU <-> Bonded ANE alternating latency) + T3b (_ANESharedEvents) + T1 chain4 verify on m6b.
# Zero interruption to m6's 8765 server; acquires ~/pp2/m6b_ane.lock, pauses/restores dual_replica via trap.
set -euo pipefail
ROOT="/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-tp2"
SRC="$ROOT/research/v8_prefill/pipe/tp2"
OUT="$ROOT/research/v8_prefill/results/25nov/two_mac/t1_mil_vq3"
HOST="10.1.12.62"
SSH=(ssh -o ConnectTimeout=5 -o HostKeyAlias=m6b.local "$HOST")
mkdir -p "$OUT"

rsync -az -e "ssh -o HostKeyAlias=m6b.local" "$SRC/t1_bench.m" "$SRC/t2_gpu_ane_bench.m" "$HOST:~/tp2_t1/"

"${SSH[@]}" 'set -euo pipefail
cd ~/tp2_t1
xcrun clang -O2 -Wall -fobjc-arc -framework Foundation -framework IOSurface -framework CoreML -lrdma -o t1_bench t1_bench.m
xcrun clang -O2 -Wall -fobjc-arc -framework Foundation -framework IOSurface -framework Metal -o t2_bench t2_gpu_ane_bench.m
'

"${SSH[@]}" 'set -euo pipefail
LOCK=~/pp2/m6b_ane.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "ERROR: $LOCK already held: $(cat "$LOCK/owner" 2>/dev/null || echo unknown)" >&2
  exit 1
fi
echo "neon-t2 pid=$$ $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$LOCK/owner"

restore_replica() {
  echo "-- Restoring dual_replica on m6b --"
  if ! pgrep -f "dual_replica.py" >/dev/null 2>&1; then
    nohup ~/pp2/start_replica.sh >> ~/pp2/logs/dual_replica.out 2>&1 < /dev/null &
    for i in $(seq 1 60); do
      if lsof -nP -iTCP:18766 -sTCP:LISTEN >/dev/null 2>&1; then
        echo "dual_replica listening on 18766 (after ${i}s)"
        break
      fi
      sleep 1
    done
  fi
  rm -rf "$LOCK"
}
trap restore_replica EXIT

PIDS=$(pgrep -f "dual_replica.py" || true)
if [ -n "$PIDS" ]; then
  echo "Stopping dual_replica pid(s): $PIDS"
  kill $PIDS
  for i in $(seq 1 30); do
    pgrep -f "dual_replica.py" >/dev/null 2>&1 || break
    sleep 0.5
  done
fi

LOG=~/tp2_t1/logs/t2_run.log
M=~/tp2_t1/models
{
  echo "=== T2 + T3b RUN ON $(hostname) $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  echo "--- T1 chain4 output-verified rerun (bonded) ---"
  ~/tp2_t1/t1_bench --chain4 "$M/mlp_tp0_L0_omul_T8.mlmodelc" "$M/mlp_tp0_L1_omul_T8.mlmodelc" "$M/mlp_tp0_L2_omul_T8.mlmodelc" "$M/mlp_tp0_L3_omul_T8.mlmodelc" --iters 600
  echo "--- T2 GPU <-> ANE alternating + T3b _ANESharedEvents (iters=250) ---"
  ~/tp2_t1/t2_bench "$M/mlp_tp0_L0_omul_T8.mlmodelc" "$M/mlp_tp0_L1_omul_T8.mlmodelc" "$M/mlp_tp0_L2_omul_T8.mlmodelc" "$M/mlp_tp0_L3_omul_T8.mlmodelc" 250
} 2>&1 | tee "$LOG"
'

rsync -az -e "ssh -o HostKeyAlias=m6b.local" "$HOST:~/tp2_t1/logs/t2_run.log" "$OUT/"
echo "DONE. Raw log in $OUT/t2_run.log"
