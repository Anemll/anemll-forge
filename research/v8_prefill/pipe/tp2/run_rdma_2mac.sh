#!/bin/zsh
# Real Two-Mac Arch 3A TP2 RDMA AllReduce Runner (Rank 0 on m6 rdma_en3 <-> Rank 1 on m6b rdma_en2).
# REQUIRES BOTH locks (m6b-ane + 8765) AND passing gate_8765.sh BEFORE stopping forge on m6:8765!
# Do NOT run until Claude confirms a gated 8765 window in HANDOFF.md.
set -euo pipefail

HERE=${0:a:h}
ROOT=$(cd $HERE/../.. && pwd)
RES=$ROOT/results/25nov/tp2/arch3a_rdma
mkdir -p $RES

S=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/scripts
WD=/Volumes/SSD4TB/anemll-forge-research/tools/swap_watchdog.sh
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
M6_CAI=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/coreai/swift_bridge/libcoreai_bridge.dylib
M6_DATA=${M6_DATA:-/tmp/arch3a_v2_4k}
TAG=${TAG:-sa_4k}
T_VAL=${T_VAL:-8}
ITERS=${ITERS:-80}
PORT=${PORT:-18610}
M6B_SSH=(ssh -o HostKeyAlias=m6b.local -o BatchMode=yes 10.1.12.62)

if [ ! -d "$M6_DATA/$TAG" ]; then
  echo "ERROR: $M6_DATA/$TAG not found on m6 (export first with export_arch3a_v2.py)" >&2
  exit 1
fi

echo "=== [1/4] Build tp2_arch3a_v2 and libcoreai_del.dylib locally on m6 ==="
mkdir -p /tmp/tp2_m6_bin
xcrun clang -O3 -Wall -Wno-deprecated-declarations -fobjc-arc -framework Foundation -framework Metal -lrdma \
  -o /tmp/tp2_m6_bin/tp2_arch3a_v2 $HERE/tp2_arch3a_v2.m
rsync -az -e "ssh -o HostKeyAlias=m6b.local" 10.1.12.62:~/tp2/arch3a_4l/libcoreai_del.dylib /tmp/tp2_m6_bin/

echo "=== [2/4] Check 8765 gate (must be idle >= 5 min) ==="
$S/gate_8765.sh 5

echo "=== [3/4] Acquire m6b-ane lock (caller must coordinate 8765 stop/restart with Claude) ==="
# Note: Only stops m6b dual_replica here; stops/restarts m6:8765 ONLY if STOP_8765=1 is explicitly set after Claude opens the window.
cleanup() {
  echo "=== [4/4] Cleaning caches on both Macs and restoring replica/locks ==="
  /tmp/tp2_m6_bin/tp2_arch3a_v2 --delete-cache /tmp/tp2_m6_bin/libcoreai_del.dylib \
    "$M6_DATA/$TAG/tp0_ffn6k_${TAG}_L00-03.aimodel" || true
  $M6B_SSH "~/tp2/arch3a_v2/tp2_arch3a_v2 --delete-cache ~/tp2/arch3a_4l/libcoreai_del.dylib ~/tp2/arch3a_v2/data/$TAG/tp1_ffn6k_${TAG}_L00-03.aimodel" || true
  $S/replica.sh start neon || true
  $S/lock.sh release m6b-ane neon || true
}
trap cleanup EXIT

$S/lock.sh acquire m6b-ane neon "arch3a_v2 live 2-Mac RDMA AllReduce ($TAG T=$T_VAL)"
$S/replica.sh stop neon

# Start Rank 1 listener on m6b (rdma_en2) in background
$M6B_SSH "cd ~/tp2/arch3a_v2 && MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 CAI_DYLIB=~/tp2_mlp/src/build/libcoreai_bridge.dylib \
  ./tp2_arch3a_v2 --rdma-tp2 tp2_mix_v2.metal data/$TAG $TAG 1 rdma_en2 listen $PORT $T_VAL $ITERS" \
  > $RES/rdma_${TAG}_T${T_VAL}_rank1_m6b.log 2>&1 &
R1_PID=$!
sleep 2

# Run Rank 0 client on m6 (rdma_en3 -> 10.1.12.62) with watchdog
(
  MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 CAI_DYLIB=$M6_CAI \
  /tmp/tp2_m6_bin/tp2_arch3a_v2 --rdma-tp2 $HERE/tp2_mix_v2.metal $M6_DATA/$TAG $TAG 0 rdma_en3 10.1.12.62 $PORT $T_VAL $ITERS
) 2>&1 | tee $RES/rdma_${TAG}_T${T_VAL}_rank0_m6.log &
R0_PID=$!
$WD $R0_PID 1024 $RES/rdma_${TAG}_T${T_VAL}_wd.log >/dev/null 2>&1 &
wait $R0_PID
wait $R1_PID
echo "=== Live 2-Mac RDMA run complete! Logs in $RES/ ==="
