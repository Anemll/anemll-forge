#!/bin/zsh
# Option 1 Pre-Export Tuning Runner (100% on m6b, ZERO m6 RAM / ZERO 8765 interruption!):
#   1. Exports on m6b (using ~/tp2/coreai_venv + swap_watchdog + /usr/bin/time -l):
#        - sa_bal1: R0 = 4K ANE + 4K GPU, R1 = 4K ANE + 5K GPU (exact Rank 1 ANE balance!)
#        - sa_bal2: R0 = 3K ANE + 5K GPU, R1 = 3K ANE + 6K GPU (pushing FFN even lower!)
#        - tp2_head: half-vocab ANE (124K), GPU tiled LUT4 (124K), Hybrid ANE 64K || GPU 60K (T=8 & T=16)
#   2. Under m6b-ane lock (dual_replica paused & restored on exit):
#        - Parity + single-Mac bench of sa_bal1 and sa_bal2 (R0 & R1, T=8 & T=16)
#        - Parity + bench of full head_T8 vs ANE half vs GPU half vs Hybrid ANE||GPU (T=8 & T=16)
#   3. Journals all Core AI loads on m6b, deletes ALL probe caches via same executable, saves logs to $RES.
set -euo pipefail

HERE=${0:a:h}
ROOT=$(cd $HERE/../.. && pwd)
RES=$ROOT/results/26nov/tp2/opt1_tuning
mkdir -p $RES

S=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/scripts
M6B_SSH=(ssh -o HostKeyAlias=m6b.local -o BatchMode=yes 10.1.12.62)

echo "=== [1/4] Sync Option 1 scripts & sources to m6b (ZERO compute/export on m6) ==="
rsync -az -e "ssh -o HostKeyAlias=m6b.local" \
  $HERE/../ref_layers.py \
  $HERE/export_arch3a_v2.py $HERE/export_tp2_head.py \
  $HERE/tp2_mix_v2.metal $HERE/tp2_arch3a_v2.m \
  $HERE/tp2_head.metal $HERE/tp2_head_bench.m \
  10.1.12.62:~/tp2/opt1/

echo "=== [2/4] Run exports & clang builds on m6b (with swap_watchdog + /usr/bin/time -l) ==="
"${M6B_SSH[@]}" "SKIP_EXPORT=${SKIP_EXPORT:-0} zsh -s" <<'REMOTE' 2>&1 | tee $RES/m6b_export.log
set -euo pipefail
cd ~/tp2/opt1
BUILDPY=~/tp2/coreai_venv/bin/python
WD=~/pp2/tools/swap_watchdog.sh
export EXPORT_DIR=~/tp2/src_sa
export MODEL=~/tp2/src_model
export EMBED_NPY=~/Models/anemll-forge-qwen3.8-27B-192K/model/embed_tokens_fp16.npy

echo "--- Build binaries on m6b ---"
xcrun clang -O3 -Wall -Wno-deprecated-declarations -fobjc-arc -framework Foundation -framework Metal -lrdma \
  -o tp2_arch3a_v2 tp2_arch3a_v2.m
xcrun clang -O3 -Wall -Wno-deprecated-declarations -fobjc-arc -framework Foundation -framework Metal \
  -o tp2_head_bench tp2_head_bench.m

run_exp() {
  local name=$1; shift
  echo "--- Exporting $name on m6b ---"
  /usr/bin/time -l "$@" > ~/tp2/opt1/exp_${name}.log 2>&1 &
  local ep=$!
  $WD $ep 1024 ~/tp2/opt1/exp_${name}_wd.log >/dev/null 2>&1 &
  local wp=$!
  wait $ep
  kill $wp 2>/dev/null || true
  grep -E "DONE|maximum resident|peak memory" ~/tp2/opt1/exp_${name}.log || tail -n 5 ~/tp2/opt1/exp_${name}.log
}

if [ "${SKIP_EXPORT:-0}" != "1" ]; then
  run_exp sa_bal1 $BUILDPY export_arch3a_v2.py ~/tp2/opt1/data/sa_bal1 sa_bal1 4096 4096
  run_exp sa_bal2 $BUILDPY export_arch3a_v2.py ~/tp2/opt1/data/sa_bal2 sa_bal2 3072 3072
  run_exp tp2_head $BUILDPY export_tp2_head.py ~/tp2/opt1/data/tp2_head
fi
df -h / | tail -n 1
REMOTE

cleanup() {
  echo "=== [4/4] Restoring dual_replica on m6b and releasing m6b-ane lock ==="
  $S/replica.sh start neon || true
  $S/lock.sh release m6b-ane neon || true
}
trap cleanup EXIT

echo "=== [3/4] Acquire m6b-ane lock, run parity + benchmarks, journal & delete probe caches ==="
$S/lock.sh acquire m6b-ane neon "opt1 Rank1 FFN balance + TP2 LM head"
$S/replica.sh stop neon

"${M6B_SSH[@]}" 'zsh -s' <<'REMOTE' 2>&1 | tee $RES/m6b_bench.log
set -euo pipefail
cd ~/tp2/opt1
WD=~/pp2/tools/swap_watchdog.sh
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
JRNL=~/pp2/tools/jrnl.py
DEL_DYLIB=~/tp2/arch3a_4l/libcoreai_del.dylib
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
export CAI_DYLIB=~/tp2_mlp/src/build/libcoreai_bridge.dylib

FFN_PKGS=(
  ~/tp2/opt1/data/sa_bal1/tp0_ffn6k_sa_bal1_L00-03.aimodel
  ~/tp2/opt1/data/sa_bal1/tp1_ffn6k_sa_bal1_L00-03.aimodel
  ~/tp2/opt1/data/sa_bal1/tp0_ffn8k_sa_bal1_L00-03.aimodel
  ~/tp2/opt1/data/sa_bal2/tp0_ffn6k_sa_bal2_L00-03.aimodel
  ~/tp2/opt1/data/sa_bal2/tp1_ffn6k_sa_bal2_L00-03.aimodel
  ~/tp2/opt1/data/sa_bal2/tp0_ffn8k_sa_bal2_L00-03.aimodel
)
HEAD_PKGS=(
  ~/tp2/opt1/data/tp2_head/head_tp0_half.aimodel
  ~/tp2/opt1/data/tp2_head/head_tp0_ane64k.aimodel
)

AIDS_F=($(JRNL_PY=~/tp2/opt1/tp2_arch3a_v2 $PY $JRNL attempt opt1_ffn "${FFN_PKGS[@]}"))
AIDS_H=($(JRNL_PY=~/tp2/opt1/tp2_head_bench $PY $JRNL attempt opt1_head "${HEAD_PKGS[@]}"))

run_wd() {
  "$@" &
  local bp=$!
  $WD $bp 1024 ~/tp2/opt1/bench_wd.log >/dev/null 2>&1 &
  local wp=$!
  wait $bp
  local rc=$?
  kill $wp 2>/dev/null || true
  return $rc
}

echo "=== PART A: sa_bal1 (R0: 4K+4K, R1: 4K ANE + 5K GPU) ==="
run_wd ./tp2_arch3a_v2 --verify-real tp2_mix_v2.metal data/sa_bal1 sa_bal1
run_wd ./tp2_arch3a_v2 --bench-single tp2_mix_v2.metal data/sa_bal1 sa_bal1 80

echo "=== PART B: sa_bal2 (R0: 3K ANE + 5K GPU, R1: 3K ANE + 6K GPU) ==="
run_wd ./tp2_arch3a_v2 --verify-real tp2_mix_v2.metal data/sa_bal2 sa_bal2
run_wd ./tp2_arch3a_v2 --bench-single tp2_mix_v2.metal data/sa_bal2 sa_bal2 80

echo "=== PART C: TP2 Vocab-Split LM Head (Full ANE vs Half ANE vs Half GPU vs Hybrid ANE||GPU) ==="
run_wd ./tp2_head_bench tp2_head.metal data/tp2_head ~/pp2/head/head_T8.aimodel 80

for idx in {1..${#FFN_PKGS[@]}}; do
  JRNL_PY=~/tp2/opt1/tp2_arch3a_v2 $PY $JRNL result opt1_ffn ok "${AIDS_F[$idx]}" "${FFN_PKGS[$idx]}"
done
for idx in {1..${#HEAD_PKGS[@]}}; do
  JRNL_PY=~/tp2/opt1/tp2_head_bench $PY $JRNL result opt1_head ok "${AIDS_H[$idx]}" "${HEAD_PKGS[$idx]}"
done

echo "=== DELETE_CACHE (all 6 probe packages, same executables) ==="
for p in "${FFN_PKGS[@]}"; do
  ./tp2_arch3a_v2 --delete-cache "$DEL_DYLIB" "$p"
done
for p in "${HEAD_PKGS[@]}"; do
  ./tp2_head_bench --delete-cache "$DEL_DYLIB" "$p"
done
df -h / | tail -n 1
REMOTE

grep DELETE_CACHE $RES/m6b_bench.log > $RES/delete_cache.log || true
echo "DONE. Raw logs in $RES/"
