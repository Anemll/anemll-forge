#!/bin/zsh
# Combined m6b Verification Suite (ONE single m6b-ane lock window, ZERO m6:8765 touch!):
#   Part 1: FP32 PyTorch reference check of L24, L27, L40, L63 lut4_mmT_lr mixers (Claude 03:40 #4)
#   Part 2: Real 2-Rank tp2_worker loopback test (all 4 cases 253 pos + 248K sampled logits +
#           DFlash2 taps + PULL->RESET->PUSH handover + branched tree [0,1,6,7] commit)
#   Part 3: Full 253-position KL / Top-1 / Top-5 / Logit Cosine / Tap Cosine audit vs served
#           CoreAIQwenBridge (~/pp2/build_sa) (Claude 03:40 #4)
set -euo pipefail

WT="/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-tp2"
TP2="$WT/research/v8_prefill/pipe/tp2"
S="/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/scripts"
RES="$WT/research/v8_prefill/results/26nov/tp2/worker_test"
M6B_SSH=(ssh -o HostKeyAlias=m6b.local -o BatchMode=yes 10.1.12.62)
mkdir -p "$RES"

$S/lock.sh acquire m6b-ane neon "TP2 worker loopback + L24..63 FP32 + 253-pos KL audit"
cleanup() {
    $S/replica.sh start neon || true
    $S/lock.sh release m6b-ane neon || true
}
trap cleanup EXIT

$S/replica.sh stop neon

rsync -aL -e "ssh -o HostKeyAlias=m6b.local" \
    "$TP2/tp2_ipc.h" "$TP2/tp2_rdma_helper.c" "$TP2/tp2_worker.m" "$TP2/tp2_engine_64l.m" \
    "$TP2/tp2_mix_v2.metal" "$TP2/tp2_verify.py" "$TP2/test_tp2_worker.py" \
    "$TP2/verify_lut4_fp32.py" "$TP2/verify_kl_253_m6b.py" \
    10.1.12.62:~/tp2/worker_test/

"${M6B_SSH[@]}" 'zsh -s' <<'REMOTE' 2>&1 | tee "$RES/m6b_worker_test.log"
set -euo pipefail
mkdir -p ~/tp2/worker_test/logs
cd ~/tp2/worker_test
WD=~/pp2/tools/swap_watchdog.sh
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
COREAI_PY=~/tp2/coreai_venv/venv/bin/python
JRNL=~/pp2/tools/jrnl.py
DEL_DYLIB=~/tp2/arch3a_4l/libcoreai_del.dylib
MDIR=~/tp2/model64_sa_4k
EMB=~/Models/anemll-forge-qwen3.8-27B-192K/model/embed_tokens_fp16.npy
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
export CAI_DYLIB=~/tp2_mlp/src/build/libcoreai_bridge.dylib
export TP2_HELPER_TIMEOUT_S=0

echo "=== Free disk check ==="
df -g ~

echo "=== Building tp2_rdma_helper, tp2_worker, tp2_engine_64l on m6b ==="
xcrun clang -O3 -Wall -lrdma -o tp2_rdma_helper tp2_rdma_helper.c
xcrun clang -O3 -Wall -Wno-deprecated-declarations -fobjc-arc -framework Foundation -framework Metal \
    -o tp2_worker tp2_worker.m
xcrun clang -O3 -Wall -Wno-deprecated-declarations -fobjc-arc -framework Foundation -framework Metal \
    -o tp2_engine_64l tp2_engine_64l.m

echo "=== PART 1: FP32 PyTorch reference check of L24, L27, L40, L63 scalar LUT4 mixers ==="
$PY verify_lut4_fp32.py --engine ./tp2_engine_64l --metal ./tp2_mix_v2.metal --layers 24,27,40,63

echo "=== PART 2: Persistent tp2_worker (R0 + R1) Loopback + Handover + Tree + 253-pos Dump ==="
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
AIDS=($(JRNL_PY=~/tp2/worker_test/tp2_worker $PY $JRNL attempt tp2_worker_test "${PKGS[@]}"))

./tp2_rdma_helper /tp2_loop_r1 tcp listen 19611 81920 > logs/h1.log 2>&1 &
HP1=$!
sleep 0.5
./tp2_rdma_helper /tp2_loop_r0 tcp 127.0.0.1 19611 81920 > logs/h0.log 2>&1 &
HP0=$!
sleep 0.5

./tp2_worker --rank 1 --metal tp2_mix_v2.metal --model $MDIR/tp1 --shm /tp2_loop_r1 \
    --T 8 --Lmax 4096 > logs/w1.log 2>&1 &
WP1=$!
$WD $WP1 1024 logs/wd_w1.log >/dev/null 2>&1 &
WD1=$!

echo "Waiting for Rank 1 worker ready (PID=$WP1)..."
for i in {1..180}; do
    if grep -q "WORKER R1: ready" logs/w1.log 2>/dev/null; then
        echo "Rank 1 READY after ${i}s"
        break
    fi
    if ! kill -0 $WP1 2>/dev/null; then
        echo "ERROR: Rank 1 died during startup!"; cat logs/h1.log logs/w1.log || true
        kill $HP0 $HP1 $WD1 2>/dev/null || true; exit 1
    fi
    sleep 1
done

./tp2_worker --rank 0 --metal tp2_mix_v2.metal --model $MDIR/tp0 --shm /tp2_loop_r0 \
    --T 8 --Lmax 4096 --sock /tmp/tp2_worker_test.sock --ctrl-shm /tp2_ctrl_test > logs/w0.log 2>&1 &
WP0=$!
$WD $WP0 1024 logs/wd_w0.log >/dev/null 2>&1 &
WD0=$!

echo "Waiting for Rank 0 worker READY (PID=$WP0)..."
for i in {1..180}; do
    if grep -q "WORKER R0: READY" logs/w0.log 2>/dev/null; then
        echo "Rank 0 READY after ${i}s"
        break
    fi
    if ! kill -0 $WP0 2>/dev/null || ! kill -0 $WP1 2>/dev/null; then
        echo "ERROR: worker died during Rank 0 startup!"; cat logs/h0.log logs/h1.log logs/w0.log logs/w1.log || true
        kill -9 $WP0 $WP1 $HP0 $HP1 $WD0 $WD1 2>/dev/null || true; exit 1
    fi
    sleep 1
done

set +e
$PY test_tp2_worker.py \
    --sock /tmp/tp2_worker_test.sock \
    --ctrl-shm /tp2_ctrl_test \
    --embed "$EMB" \
    --cases-dir ~/tp2/parity_cases \
    --out-npz ~/tp2/worker_test/tp2_253.npz
RC=$?
set -e

if (( RC != 0 )); then
    kill -TERM $WP0 $WP1 $HP0 $HP1 2>/dev/null || true
    sleep 1
    kill -9 $WP0 $WP1 $HP0 $HP1 2>/dev/null || true
fi
wait $WP0 2>/dev/null || true
wait $WP1 2>/dev/null || true
wait $HP0 2>/dev/null || true
wait $HP1 2>/dev/null || true
kill $WD0 $WD1 2>/dev/null || true

echo "=== Worker R0 & R1 summary ==="
grep -E "MEM|WORKER" logs/w0.log logs/w1.log || true
cat logs/wd_w0.log logs/wd_w1.log || true

jstatus=$([[ $RC -eq 0 ]] && echo ok || echo failed)
for (( k = 1; k <= ${#PKGS[@]}; k++ )); do
    JRNL_PY=~/tp2/worker_test/tp2_worker $PY $JRNL result tp2_worker_test "$jstatus" "${AIDS[$k]}" "${PKGS[$k]}" || true
done

echo "=== Deleting probe caches for tp2_worker ==="
./tp2_worker --delete-cache "$DEL_DYLIB" "${PKGS[@]}" | tee logs/delete_cache.log

if (( RC == 0 )); then
    echo "=== PART 3: Full 253-Position KL / Top-1 / Top-5 / Logit & Tap Cosine vs Served build_sa ==="
    $PY verify_kl_253_m6b.py \
        --tp2-npz ~/tp2/worker_test/tp2_253.npz \
        --cases-dir ~/tp2/parity_cases \
        --build-dir ~/pp2/build_sa
    RC=$?
fi

rm -f ~/tp2/worker_test/tp2_253.npz
exit $RC
REMOTE

scp -q -o HostKeyAlias=m6b.local 10.1.12.62:~/tp2/worker_test/logs/delete_cache.log "$RES/delete_cache.log"
echo "=== DONE: saved to $RES/m6b_worker_test.log ==="
