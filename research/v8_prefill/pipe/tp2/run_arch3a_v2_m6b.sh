#!/bin/zsh
# Arch 3A v2 end-to-end verification + same-window baseline + real Hybrid ANE_6K||GPU_2K/3K benchmark on m6b
# Runs BOTH base (release_vq3pA_mixh_s600_k1_mat) and super-adapter (release_vq3pA_sa_p64) exports with watchdog + peak RSS.
set -euo pipefail

HERE=${0:a:h}
ROOT=$(cd $HERE/../.. && pwd)
RES=$ROOT/results/25nov/tp2/arch3a_v2
mkdir -p $RES

S=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/scripts
WD=/Volumes/SSD4TB/anemll-forge-research/tools/swap_watchdog.sh
BUILDPY=/Users/anemll/SourceRelease/GITHUB/ML_playground/ane-vector-lut/coreai/.venv/bin/python
STAGE=/tmp/arch3a_v2_export
REMOTE_DIR=~/tp2/arch3a_v2
M6B_SSH=(ssh -o HostKeyAlias=m6b.local -o BatchMode=yes 10.1.12.62)

if [ "${SKIP_EXPORT:-0}" != "1" ]; then
  echo "=== [1/5] Export BASE and SA_P64 on m6 (watchdog armed + /usr/bin/time -l peak RSS) ==="
  rm -rf $STAGE
  mkdir -p $STAGE/base $STAGE/sa

  (
    EXPORT_DIR=/Users/anemll/Models/vq27b/export/release_vq3pA_mixh_s600_k1_mat \
    MODEL=/Volumes/SSD4TB/Qwen3.8-27B \
    /usr/bin/time -l $BUILDPY $HERE/export_arch3a_v2.py $STAGE/base base
  ) > $RES/export_base.log 2>&1 &
  EP=$!
  $WD $EP 1024 $RES/export_base_wd.log >/dev/null 2>&1 &
  wait $EP
  tail -n 20 $RES/export_base.log

  (
    EXPORT_DIR=/Volumes/SSD4TB/anemll-forge-research/exports/release_vq3pA_sa_p64 \
    MODEL=/Volumes/SSD4TB/Qwen3.8-27B \
    /usr/bin/time -l $BUILDPY $HERE/export_arch3a_v2.py $STAGE/sa sa
  ) > $RES/export_sa.log 2>&1 &
  EP=$!
  $WD $EP 1024 $RES/export_sa_wd.log >/dev/null 2>&1 &
  wait $EP
  tail -n 20 $RES/export_sa.log

  echo "=== [2/5] Sync code & data to m6b:$REMOTE_DIR ==="
  $M6B_SSH "mkdir -p $REMOTE_DIR/data ~/tp2/logs"
  rsync -az --delete -e "ssh -o HostKeyAlias=m6b.local" \
    $STAGE/ 10.1.12.62:$REMOTE_DIR/data/
fi
rsync -az -e "ssh -o HostKeyAlias=m6b.local" \
  $HERE/tp2_mix_v2.metal $HERE/tp2_arch3a_v2.m $HERE/bench_baseline_sa_m6b.py \
  10.1.12.62:$REMOTE_DIR/

echo "=== [3/5] Compile tp2_arch3a_v2 on m6b ==="
$M6B_SSH "cd $REMOTE_DIR && xcrun clang -O3 -Wall -Wno-deprecated-declarations -fobjc-arc -framework Foundation -framework Metal -lrdma -o tp2_arch3a_v2 tp2_arch3a_v2.m"

echo "=== [4/5] Acquire m6b-ane lock, stop replica, run same-window baseline + v2 verify/bench, clean caches ==="
cleanup() {
  echo "=== [5/5] Restoring dual_replica on m6b and releasing m6b-ane lock ==="
  $S/replica.sh start neon || true
  $S/lock.sh release m6b-ane neon || true
  if [ "${KEEP_EXPORT:-0}" != "1" ]; then
    rm -rf $STAGE
  fi
}
trap cleanup EXIT

$S/lock.sh acquire m6b-ane neon "arch3a_v2 baseline + real-state tree8 + hybrid ANE+GPU"
$S/replica.sh stop neon

$M6B_SSH 'zsh -s' <<'REMOTE' | tee $RES/arch3a_v2_run.log
set -euo pipefail
cd ~/tp2/arch3a_v2
LOG=~/tp2/logs/arch3a_v2_run.log
: > $LOG
echo "=== ARCH 3A V2 RUN ON $(hostname) $(date -u +%Y-%m-%dT%H:%M:%SZ) ===" | tee -a $LOG

WD=~/pp2/tools/swap_watchdog.sh
$WD $$ 1024 ~/tp2/logs/arch3a_v2_swap.log >/dev/null 2>&1 &
WDP=$!
trap "kill $WDP 2>/dev/null || true" EXIT
sleep 0.3
cat ~/tp2/logs/arch3a_v2_swap.log | tee -a $LOG

PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
JRNL=~/pp2/tools/jrnl.py
DEL_DYLIB=~/tp2/arch3a_4l/libcoreai_del.dylib

echo "=== PART A: Same-window Single-Mac Served Baseline (~/pp2/build_sa = v8_dec8ts_sa) ===" | tee -a $LOG
B=/Users/anemll/Models/anemll-forge-qwen3.8-27B-192K
env MODEL=$B/model SILU=tanh MLP_SILU=tanh GDN_SQ=16 GDN_SV=64 MLP_DS=1 MLP_DS_DYN=0 V3_KV_IN=1 V3_PREFILL=0 \
  EMBED_NPY=$B/model/embed_tokens_fp16.npy RUNTIME=coreai MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 TREE=1 TREE_SAMPLED=1 \
  RUNG_SLICE=24,40,48,56 $PY bench_baseline_sa_m6b.py --iters 15 --warmup 3 2>&1 | tee -a $LOG

echo "=== PART B: Journal and Run Arch 3A v2 (BASE + SA_P64) ===" | tee -a $LOG
PKGS=(
  ~/tp2/arch3a_v2/data/base/tp0_ffn6k_base_L00-03.aimodel
  ~/tp2/arch3a_v2/data/base/tp1_ffn6k_base_L00-03.aimodel
  ~/tp2/arch3a_v2/data/base/tp0_ffn8k_base_L00-03.aimodel
  ~/tp2/arch3a_v2/data/sa/tp0_ffn6k_sa_L00-03.aimodel
  ~/tp2/arch3a_v2/data/sa/tp1_ffn6k_sa_L00-03.aimodel
  ~/tp2/arch3a_v2/data/sa/tp0_ffn8k_sa_L00-03.aimodel
)
AIDS=($(JRNL_PY=~/tp2/arch3a_v2/tp2_arch3a_v2 $PY $JRNL attempt tp2_arch3a_v2 "${PKGS[@]}"))

export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
export CAI_DYLIB=~/tp2_mlp/src/build/libcoreai_bridge.dylib
./tp2_arch3a_v2 --verify-real tp2_mix_v2.metal data/base base 2>&1 | tee -a $LOG
./tp2_arch3a_v2 --bench-single tp2_mix_v2.metal data/base base 60 2>&1 | tee -a $LOG

./tp2_arch3a_v2 --verify-real tp2_mix_v2.metal data/sa sa 2>&1 | tee -a $LOG
./tp2_arch3a_v2 --bench-single tp2_mix_v2.metal data/sa sa 60 2>&1 | tee -a $LOG

for idx in {1..${#PKGS[@]}}; do
  JRNL_PY=~/tp2/arch3a_v2/tp2_arch3a_v2 $PY $JRNL result tp2_arch3a_v2 ok "${AIDS[$idx]}" "${PKGS[$idx]}"
done

echo "=== PART C: Clean probe Core AI caches from same executable (Rule 8) ===" | tee -a $LOG
for p in "${PKGS[@]}"; do
  ./tp2_arch3a_v2 --delete-cache "$DEL_DYLIB" "$p" 2>&1 | tee -a $LOG
done
df -h / | tail -n 1 | tee -a $LOG
REMOTE

echo "=== Arch 3A v2 run complete; raw log saved to $RES/arch3a_v2_run.log ==="
