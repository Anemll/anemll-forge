#!/bin/zsh
# Full 64-Layer Gate Runner (100% on m6b, ZERO 8765 interruption!):
#   1. Real 64-layer Rank 1 (5K ANE + 4K GPU + head_tp1_half) at Lmax=98304 (96K):
#        - Exact phys_footprint & host wired RAM audit on 24 GB m6b
#        - Real 64-layer end-to-end timing (T=8 and T=16, 8K/32K/64K/96K)
#   2. Full 64-layer 2-rank token-level parity gate (TP0 + TP1 vs live served v8_dec8ts_sa):
#        - Teacher-forced exact greedy match % + logit gap
#        - Free-running autoregressive exact prefix & text comparison on 4 smoke_2k_v1 tasks
#   3. Full Core AI journaling + same-executable DELETE_CACHE for all 18 packages + replica restore.
set -euo pipefail

HERE=${0:a:h}
ROOT=$(cd $HERE/../.. && pwd)
RES=$ROOT/results/26nov/tp2/gate_64l
mkdir -p $RES
S=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/scripts
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
M6B_SSH=(ssh -o HostKeyAlias=m6b.local -o BatchMode=yes 10.1.12.62)

echo "=== [1/4] Sync engine64 sources & compile on m6b ==="
rsync -az -e "ssh -o HostKeyAlias=m6b.local" \
  $HERE/tp2_engine_64l.m $HERE/tp2_mix_v2.metal \
  10.1.12.62:~/tp2/engine64/
"${M6B_SSH[@]}" "cd ~/tp2/engine64 && xcrun clang -O3 -Wall -Wno-deprecated-declarations -fobjc-arc -framework Foundation -framework Metal -o tp2_engine_64l tp2_engine_64l.m"

cleanup() {
  echo "=== [4/4] Restoring dual_replica on m6b and releasing m6b-ane lock ==="
  $S/replica.sh start neon || true
  $S/lock.sh release m6b-ane neon || true
}
trap cleanup EXIT

echo "=== [2/4] Acquire m6b-ane lock and pause dual_replica ==="
$S/lock.sh acquire m6b-ane neon "64L real bench + 96K RAM audit + token parity gate"
$S/replica.sh stop neon

echo "=== [3/4] Run 64L Rank 1 bench (96K) + 64L 2-rank token parity gate on m6b ==="
"${M6B_SSH[@]}" 'zsh -s' <<'REMOTE' 2>&1 | tee $RES/m6b_gate_64l.log
set -euo pipefail
cd ~/tp2/engine64
WD=~/pp2/tools/swap_watchdog.sh
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
JRNL=~/pp2/tools/jrnl.py
DEL_DYLIB=~/tp2/arch3a_4l/libcoreai_del.dylib
MDIR=~/tp2/model64_sa_4k
EMB=~/Models/anemll-forge-qwen3.8-27B-192K/model/embed_tokens_fp16.npy
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
export CAI_DYLIB=~/tp2_mlp/src/build/libcoreai_bridge.dylib

PKGS=(
  $MDIR/tp0/ane/tp0_ffn4k_L00-07.aimodel
  $MDIR/tp0/ane/tp0_ffn4k_L08-15.aimodel
  $MDIR/tp0/ane/tp0_ffn4k_L16-23.aimodel
  $MDIR/tp0/ane/tp0_ffn4k_L24-31.aimodel
  $MDIR/tp0/ane/tp0_ffn4k_L32-39.aimodel
  $MDIR/tp0/ane/tp0_ffn4k_L40-47.aimodel
  $MDIR/tp0/ane/tp0_ffn4k_L48-55.aimodel
  $MDIR/tp0/ane/tp0_ffn4k_L56-63.aimodel
  $MDIR/tp0/ane/head_tp0_half.aimodel
  $MDIR/tp1/ane/tp1_ffn5k_L00-07.aimodel
  $MDIR/tp1/ane/tp1_ffn5k_L08-15.aimodel
  $MDIR/tp1/ane/tp1_ffn5k_L16-23.aimodel
  $MDIR/tp1/ane/tp1_ffn5k_L24-31.aimodel
  $MDIR/tp1/ane/tp1_ffn5k_L32-39.aimodel
  $MDIR/tp1/ane/tp1_ffn5k_L40-47.aimodel
  $MDIR/tp1/ane/tp1_ffn5k_L48-55.aimodel
  $MDIR/tp1/ane/tp1_ffn5k_L56-63.aimodel
  $MDIR/tp1/ane/head_tp1_half.aimodel
)
AIDS=($(JRNL_PY=~/tp2/engine64/tp2_engine_64l $PY $JRNL attempt gate_64l "${PKGS[@]}"))

run_wd() {
  "$@" &
  local bp=$!
  $WD $bp 1024 ~/tp2/engine64/gate_wd.log >/dev/null 2>&1 &
  local wp=$!
  wait $bp
  local rc=$?
  kill $wp 2>/dev/null || true
  return $rc
}

ok=ok
echo "--- PART 1: Full 64L 2-Rank Streaming Token-Level Parity Gate (<2 GiB RAM/chunk, 0 swap; pre-warms ANE cache!) ---"
for c in 0 1 2 3 4 5 6 7; do
  run_wd ./tp2_engine_64l --parity-chunk tp2_mix_v2.metal $MDIR $EMB ~/tp2/parity_cases $c 64 || { ok=failed; break; }
done
if [[ "$ok" == "ok" ]]; then
  run_wd ./tp2_engine_64l --parity-heads tp2_mix_v2.metal $MDIR ~/tp2/parity_cases 64 || ok=failed
fi

echo "--- PART 2: Real 64L Rank 1 (5K ANE + 4K GPU + head_tp1_half) at Lmax=98304 (96K), cached steady-state ---"
run_wd ./tp2_engine_64l --bench-rank64 tp2_mix_v2.metal $MDIR/tp1 1 8 30 98304 || ok=failed
run_wd ./tp2_engine_64l --bench-rank64 tp2_mix_v2.metal $MDIR/tp1 1 16 20 98304 || ok=failed

for idx in {1..${#PKGS[@]}}; do
  JRNL_PY=~/tp2/engine64/tp2_engine_64l $PY $JRNL result gate_64l $ok "${AIDS[$idx]}" "${PKGS[$idx]}"
done

echo "--- PART 3: DELETE_CACHE (all 18 packages, same executable) ---"
./tp2_engine_64l --delete-cache "$DEL_DYLIB" "${PKGS[@]}"
df -h / | tail -n 1
[[ "$ok" == "ok" ]]
REMOTE

grep DELETE_CACHE $RES/m6b_gate_64l.log > $RES/delete_cache.log || true
rsync -az -e "ssh -o HostKeyAlias=m6b.local" 10.1.12.62:~/tp2/parity_cases/ /tmp/tp2_parity_cases/
$PY $HERE/prep_parity_prompts.py --out /tmp/tp2_parity_cases --compare | tee $RES/token_diff.log
echo "DONE 64L GATE. Raw logs in $RES/"
