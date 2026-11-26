#!/bin/zsh
# Test BOTH optimizations on m6b:
#   1. MTLDispatchTypeConcurrent + 3-way parallel lrb/proj on base & sa (6K+2K/3K)
#   2. Optimal 4K+4K (Rank 0) / 5K+4K (Rank 1) ANE || GPU split on base & sa
#   3. Print T1 _ANEInMemoryModelDescriptor hex IDs (read-only CPU hash) for Anemll's aned cleanup
set -euo pipefail

HERE=${0:a:h}
ROOT=$(cd $HERE/../.. && pwd)
RES=$ROOT/results/25nov/tp2/arch3a_v2
mkdir -p $RES

S=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/scripts
WD=/Volumes/SSD4TB/anemll-forge-research/tools/swap_watchdog.sh
BUILDPY=/Users/anemll/SourceRelease/GITHUB/ML_playground/ane-vector-lut/coreai/.venv/bin/python
STAGE=/tmp/arch3a_v2_4k
REMOTE_DIR=~/tp2/arch3a_v2
M6B_SSH=(ssh -o HostKeyAlias=m6b.local -o BatchMode=yes 10.1.12.62)

echo "=== [1/4] Export BASE_4K and SA_4K (R0: 4K ANE + 4K GPU, R1: 5K ANE + 4K GPU) on m6 ==="
rm -rf $STAGE
mkdir -p $STAGE/base_4k $STAGE/sa_4k

(
  EXPORT_DIR=/Users/anemll/Models/vq27b/export/release_vq3pA_mixh_s600_k1_mat \
  MODEL=/Volumes/SSD4TB/Qwen3.8-27B \
  /usr/bin/time -l $BUILDPY $HERE/export_arch3a_v2.py $STAGE/base_4k base_4k 4096 5120
) > $RES/export_base_4k.log 2>&1 &
EP=$!
$WD $EP 1024 $RES/export_base_4k_wd.log >/dev/null 2>&1 &
wait $EP
tail -n 3 $RES/export_base_4k.log

(
  EXPORT_DIR=/Volumes/SSD4TB/anemll-forge-research/exports/release_vq3pA_sa_p64 \
  MODEL=/Volumes/SSD4TB/Qwen3.8-27B \
  /usr/bin/time -l $BUILDPY $HERE/export_arch3a_v2.py $STAGE/sa_4k sa_4k 4096 5120
) > $RES/export_sa_4k.log 2>&1 &
EP=$!
$WD $EP 1024 $RES/export_sa_4k_wd.log >/dev/null 2>&1 &
wait $EP
tail -n 3 $RES/export_sa_4k.log

echo "=== [2/4] Sync updated concurrent tp2_arch3a_v2.m and 4K splits to m6b ==="
rsync -az -e "ssh -o HostKeyAlias=m6b.local" \
  $HERE/tp2_mix_v2.metal $HERE/tp2_arch3a_v2.m \
  10.1.12.62:$REMOTE_DIR/
rsync -az -e "ssh -o HostKeyAlias=m6b.local" \
  $STAGE/base_4k $STAGE/sa_4k 10.1.12.62:$REMOTE_DIR/data/

$M6B_SSH "cd $REMOTE_DIR && xcrun clang -O3 -Wall -Wno-deprecated-declarations -fobjc-arc -framework Foundation -framework Metal -lrdma -o tp2_arch3a_v2 tp2_arch3a_v2.m"

cleanup() {
  echo "=== [4/4] Restoring dual_replica on m6b and releasing m6b-ane lock ==="
  $S/replica.sh start neon || true
  $S/lock.sh release m6b-ane neon || true
  if [ "${KEEP_EXPORT:-0}" != "1" ]; then
    rm -rf $STAGE
  fi
}
trap cleanup EXIT

echo "=== [3/4] Acquire m6b-ane lock and run concurrent 6K+2K/3K & 4K/5K+4K bench + parity ==="
$S/lock.sh acquire m6b-ane neon "arch3a_v2 concurrent GPU + 4K/5K+4K optimal split"
$S/replica.sh stop neon

$M6B_SSH 'zsh -s' <<'REMOTE' | tee $RES/arch3a_v2_4k_run.log
set -euo pipefail
cd ~/tp2/arch3a_v2
LOG=~/tp2/logs/arch3a_v2_4k_run.log
: > $LOG
echo "=== ARCH 3A V2 CONCURRENT + 4K/5K SPLIT RUN ON $(hostname) $(date -u +%Y-%m-%dT%H:%M:%SZ) ===" | tee -a $LOG

WD=~/pp2/tools/swap_watchdog.sh
$WD $$ 1024 ~/tp2/logs/arch3a_v2_4k_swap.log >/dev/null 2>&1 &
WDP=$!
trap "kill $WDP 2>/dev/null || true" EXIT
sleep 0.2
tail -n 1 ~/tp2/logs/arch3a_v2_4k_swap.log | tee -a $LOG

PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
JRNL=~/pp2/tools/jrnl.py
DEL_DYLIB=~/tp2/arch3a_4l/libcoreai_del.dylib
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
export CAI_DYLIB=~/tp2_mlp/src/build/libcoreai_bridge.dylib

PKGS=(
  ~/tp2/arch3a_v2/data/base/tp0_ffn6k_base_L00-03.aimodel
  ~/tp2/arch3a_v2/data/base/tp1_ffn6k_base_L00-03.aimodel
  ~/tp2/arch3a_v2/data/base/tp0_ffn8k_base_L00-03.aimodel
  ~/tp2/arch3a_v2/data/sa/tp0_ffn6k_sa_L00-03.aimodel
  ~/tp2/arch3a_v2/data/sa/tp1_ffn6k_sa_L00-03.aimodel
  ~/tp2/arch3a_v2/data/sa/tp0_ffn8k_sa_L00-03.aimodel
  ~/tp2/arch3a_v2/data/base_4k/tp0_ffn6k_base_4k_L00-03.aimodel
  ~/tp2/arch3a_v2/data/base_4k/tp1_ffn6k_base_4k_L00-03.aimodel
  ~/tp2/arch3a_v2/data/base_4k/tp0_ffn8k_base_4k_L00-03.aimodel
  ~/tp2/arch3a_v2/data/sa_4k/tp0_ffn6k_sa_4k_L00-03.aimodel
  ~/tp2/arch3a_v2/data/sa_4k/tp1_ffn6k_sa_4k_L00-03.aimodel
  ~/tp2/arch3a_v2/data/sa_4k/tp0_ffn8k_sa_4k_L00-03.aimodel
)
AIDS=($(JRNL_PY=~/tp2/arch3a_v2/tp2_arch3a_v2 $PY $JRNL attempt tp2_arch3a_v2_4k "${PKGS[@]}"))

echo "--- 1. Concurrent GPU re-bench on 6K+2K/3K (base & sa) ---" | tee -a $LOG
./tp2_arch3a_v2 --bench-single tp2_mix_v2.metal data/base base 60 2>&1 | tee -a $LOG
./tp2_arch3a_v2 --bench-single tp2_mix_v2.metal data/sa sa 60 2>&1 | tee -a $LOG

echo "--- 2. Parity + Bench on 4K/5K + 4K GPU split (base_4k & sa_4k) ---" | tee -a $LOG
./tp2_arch3a_v2 --verify-real tp2_mix_v2.metal data/base_4k base_4k 2>&1 | tee -a $LOG
./tp2_arch3a_v2 --bench-single tp2_mix_v2.metal data/base_4k base_4k 60 2>&1 | tee -a $LOG
./tp2_arch3a_v2 --verify-real tp2_mix_v2.metal data/sa_4k sa_4k 2>&1 | tee -a $LOG
./tp2_arch3a_v2 --bench-single tp2_mix_v2.metal data/sa_4k sa_4k 60 2>&1 | tee -a $LOG

for idx in {1..${#PKGS[@]}}; do
  JRNL_PY=~/tp2/arch3a_v2/tp2_arch3a_v2 $PY $JRNL result tp2_arch3a_v2_4k ok "${AIDS[$idx]}" "${PKGS[$idx]}"
done

echo "--- 3. Clean ALL probe Core AI caches (Rule 8) ---" | tee -a $LOG
for p in "${PKGS[@]}"; do
  ./tp2_arch3a_v2 --delete-cache "$DEL_DYLIB" "$p" 2>&1 | tee -a $LOG
done
df -h / | tail -n 1 | tee -a $LOG
REMOTE
