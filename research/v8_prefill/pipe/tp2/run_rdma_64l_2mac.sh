#!/bin/zsh
# Real Two-Mac Full 64-Layer Arch 3A TP2 RDMA SHM Runner (m6 Rank 0 <-> m6b Rank 1).
# Runs ALL 64 distinct layers + 128 real RDMA AllReduces + TP2 half-vocab ANE head + RDMA argmax + 64L GPU commit.
# Includes ALL of Claude's 01:50 process fixes:
#   - Detached forge restore (start_new_session=True) + 30s survival check + 2K smoke
#   - No plain swap_watchdog on forge (start_dual.sh arms forge_watchdog.sh)
#   - Journals & deletes all 9 Core AI caches on BOTH Macs (saved to delete_cache.log)
#   - Checks both Rank 0 and Rank 1 exit codes + nan=0
set -u

HERE=${0:a:h}
ROOT=$(cd $HERE/../.. && pwd)
RES=$ROOT/results/26nov/tp2/live_2mac_64l
mkdir -p $RES

S=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/scripts
WD=/Volumes/SSD4TB/anemll-forge-research/tools/swap_watchdog.sh
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
SRV=/Users/anemll/Documents/Codex/ios-prefill-20261030/pp2srv
JR_M6=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/review_tp2/jr_m6.py
M6_CAI=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/coreai/swift_bridge/libcoreai_bridge.dylib
M6_MODEL=/Volumes/SSD4TB/anemll-forge-research/tp2_sa_4k_64l/tp0
M6B_MODEL=/Users/anemll/tp2/model64_sa_4k/tp1
ITERS=${ITERS:-30}
LMAX=${LMAX:-98304}
M6B_SSH=(ssh -o HostKeyAlias=m6b.local -o BatchMode=yes 10.1.12.62)
M6_BIN=/tmp/tp2_64l_m6_bin

say() { echo "$(date +%T) $*"; }

say "=== [1/4] Build tp2_engine_64l + tp2_rdma_helper on m6 and m6b ==="
mkdir -p $M6_BIN
xcrun clang -O3 -Wall -Wno-deprecated-declarations -fobjc-arc -framework Foundation -framework Metal \
  -o $M6_BIN/tp2_engine_64l $HERE/tp2_engine_64l.m || exit 1
xcrun clang -O3 -Wall -lrdma -o $M6_BIN/tp2_rdma_helper $HERE/tp2_rdma_helper.c || exit 1
cp $HERE/tp2_mix_v2.metal $M6_BIN/
rsync -az -e "ssh -o HostKeyAlias=m6b.local" 10.1.12.62:~/tp2/arch3a_4l/libcoreai_del.dylib $M6_BIN/

rsync -az -e "ssh -o HostKeyAlias=m6b.local" \
  $HERE/tp2_ipc.h $HERE/tp2_engine_64l.m $HERE/tp2_mix_v2.metal $HERE/tp2_rdma_helper.c \
  10.1.12.62:~/tp2/engine64/
"${M6B_SSH[@]}" "cd ~/tp2/engine64 && \
  xcrun clang -O3 -Wall -Wno-deprecated-declarations -fobjc-arc -framework Foundation -framework Metal -o tp2_engine_64l tp2_engine_64l.m && \
  xcrun clang -O3 -Wall -lrdma -o tp2_rdma_helper tp2_rdma_helper.c" || exit 1

P6=(
  $M6_MODEL/ane/tp0_ffn4k_L00-07.aimodel $M6_MODEL/ane/tp0_ffn4k_L08-15.aimodel
  $M6_MODEL/ane/tp0_ffn4k_L16-23.aimodel $M6_MODEL/ane/tp0_ffn4k_L24-31.aimodel
  $M6_MODEL/ane/tp0_ffn4k_L32-39.aimodel $M6_MODEL/ane/tp0_ffn4k_L40-47.aimodel
  $M6_MODEL/ane/tp0_ffn4k_L48-55.aimodel $M6_MODEL/ane/tp0_ffn4k_L56-63.aimodel
  $M6_MODEL/ane/head_tp0_half.aimodel
)
PB=(
  $M6B_MODEL/ane/tp1_ffn5k_L00-07.aimodel $M6B_MODEL/ane/tp1_ffn5k_L08-15.aimodel
  $M6B_MODEL/ane/tp1_ffn5k_L16-23.aimodel $M6B_MODEL/ane/tp1_ffn5k_L24-31.aimodel
  $M6B_MODEL/ane/tp1_ffn5k_L32-39.aimodel $M6B_MODEL/ane/tp1_ffn5k_L40-47.aimodel
  $M6B_MODEL/ane/tp1_ffn5k_L48-55.aimodel $M6B_MODEL/ane/tp1_ffn5k_L56-63.aimodel
  $M6B_MODEL/ane/head_tp1_half.aimodel
)

say "=== [2/4] Gate check and acquire BOTH locks (8765 + m6b-ane) ==="
$S/gate_8765.sh 5 || exit 2
$S/lock.sh acquire 8765 neon "live 2-Mac 64L RDMA shm bench" || exit 3
$S/lock.sh acquire m6b-ane neon "live 2-Mac 64L RDMA shm bench" || { $S/lock.sh release 8765 neon; exit 3; }

FORGE_STOPPED=0
cleanup() {
  say "=== [4/4] Cleaning helpers, caches on both Macs, restoring forge + replica + locks ==="
  pkill -f "$M6_BIN/tp2_rdma_helper" 2>/dev/null || true
  pkill -f "$M6_BIN/tp2_engine_64l" 2>/dev/null || true
  "${M6B_SSH[@]}" 'pkill -f "tp2_rdma_helper /tp2_64l_shm" 2>/dev/null || true; pkill -f "tp2_engine_64l --rdma-shm-64l" 2>/dev/null || true' || true
  {
    echo "--- m6 DELETE_CACHE ---"
    $M6_BIN/tp2_engine_64l --delete-cache $M6_BIN/libcoreai_del.dylib "${P6[@]}" 2>&1 || true
    echo "--- m6b DELETE_CACHE ---"
    "${M6B_SSH[@]}" "~/tp2/engine64/tp2_engine_64l --delete-cache ~/tp2/arch3a_4l/libcoreai_del.dylib ${PB[*]}" 2>&1 || true
  } | tee "$RES/delete_cache.log"
  if (( FORGE_STOPPED )); then
    $PY -c "import subprocess; f=open('$RES/forge_launcher.out','wb'); subprocess.Popen(['./start_dual.sh'], cwd='$SRV', stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)"
    for i in {1..90}; do lsof -nP -iTCP:8765 -sTCP:LISTEN >/dev/null 2>&1 && break; sleep 2; done
    np=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN | head -1)
    say "forge back: pid $np (verifying still listening after 30s)"
    sleep 30
    np2=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN | head -1)
    say "forge 30s check: pid $np2"
  fi
  $S/replica.sh start neon || true
  if (( FORGE_STOPPED )) && $S/gate_8765.sh 0; then
    say "running 2K smoke check against restored 8765 (under locks)..."
    (cd /Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill && \
      $PY bench_tree/tree_bench.py --prompts bench_tree/smoke_2k_v1.json --rungs 2k --tasks 1,8 \
        --label tp2_restore_smoke --out "$RES/forge_smoke.json" --log "$RES/forge_smoke_srv.log" --idle-s 5) \
      > "$RES/forge_smoke.log" 2>&1 || say "WARNING: forge 2K smoke returned non-zero"
    tail -n 10 "$RES/forge_smoke.log"
    grep -q "291cfc5007e94fe6" "$RES/forge_smoke.log" && say "forge smoke checksum OK (291cfc5007e94fe6)" || say "WARNING: smoke checksum mismatch"
  fi
  $S/lock.sh release m6b-ane neon || true
  $S/lock.sh release 8765 neon || true
}
trap cleanup EXIT

$S/gate_8765.sh 5 || exit 2
p=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN | head -1)
say "stopping forge pid $p"
kill -TERM $p
for i in {1..60}; do kill -0 $p 2>/dev/null || break; sleep 1; done
FORGE_STOPPED=1
sleep 2
$S/replica.sh stop neon

A6=($($PY $JR_M6 attempt $M6_BIN/tp2_engine_64l live_64l "${P6[@]}"))
AB=($("${M6B_SSH[@]}" "JRNL_PY=/Users/anemll/tp2/engine64/tp2_engine_64l $PY ~/pp2/tools/jrnl.py attempt live_64l ${PB[*]}"))

ok=ok
for T in 8 16; do
  MSG=$((5120 * T * 2))
  PORT=$((18650 + T))
  SHM="/tp2_64l_shm_${T}_$$"
  say "=== [3/4] Running LIVE 2-Mac 64-Layer RDMA SHM (T=$T, Lmax=$LMAX, iters=$ITERS) ==="

  "${M6B_SSH[@]}" "cd ~/tp2/engine64 && TP2_HELPER_TIMEOUT_S=600 ./tp2_rdma_helper $SHM rdma_en2 listen $PORT $MSG" > $RES/helper_T${T}_m6b.log 2>&1 &
  H1=$!
  sleep 1
  "${M6B_SSH[@]}" "cd ~/tp2/engine64 && MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 CAI_DYLIB=~/tp2_mlp/src/build/libcoreai_bridge.dylib \
    ./tp2_engine_64l --rdma-shm-64l tp2_mix_v2.metal $M6B_MODEL 1 $SHM $T $ITERS $LMAX" > $RES/rank1_T${T}_m6b.log 2>&1 &
  R1=$!

  TP2_HELPER_TIMEOUT_S=600 $M6_BIN/tp2_rdma_helper $SHM rdma_en3 10.1.12.62 $PORT $MSG > $RES/helper_T${T}_m6.log 2>&1 &
  H0=$!
  sleep 1
  MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 CAI_DYLIB=$M6_CAI \
    $M6_BIN/tp2_engine_64l --rdma-shm-64l $M6_BIN/tp2_mix_v2.metal $M6_MODEL 0 $SHM $T $ITERS $LMAX > $RES/rank0_T${T}_m6.log 2>&1 &
  R0=$!
  $WD $R0 1024 $RES/rank0_T${T}_wd.log >/dev/null 2>&1 &

  for i in {1..420}; do kill -0 $R0 2>/dev/null || break; sleep 1; done
  if kill -0 $R0 2>/dev/null; then say "T=$T rank0 timeout -> kill"; kill -TERM $R0; ok=failed; fi
  wait $R0; rc0=$?
  for i in {1..20}; do kill -0 $R1 2>/dev/null || break; sleep 1; done
  if kill -0 $R1 2>/dev/null; then
    "${M6B_SSH[@]}" 'pkill -f "tp2_engine_64l --rdma-shm-64l"'
    kill $R1 2>/dev/null || true
    rc1=124
  else
    wait $R1; rc1=$?
  fi
  kill $H0 2>/dev/null || true
  kill $H1 2>/dev/null || true
  say "T=$T finished (rc0=$rc0 rc1=$rc1)"
  (( rc0 == 0 && rc1 == 0 )) || ok=failed
  grep -q 'nan=0' $RES/rank0_T${T}_m6.log && grep -q 'nan=0' $RES/rank1_T${T}_m6b.log || ok=failed
  cat $RES/rank0_T${T}_m6.log
  cat $RES/rank1_T${T}_m6b.log
done

for idx in {1..${#P6[@]}}; do
  $PY $JR_M6 result $M6_BIN/tp2_engine_64l live_64l $ok "${A6[$idx]}" "${P6[$idx]}"
  "${M6B_SSH[@]}" "JRNL_PY=/Users/anemll/tp2/engine64/tp2_engine_64l $PY ~/pp2/tools/jrnl.py result live_64l $ok ${AB[$idx]} ${PB[$idx]}"
done
say "DONE (status=$ok). Raw logs in $RES/"
