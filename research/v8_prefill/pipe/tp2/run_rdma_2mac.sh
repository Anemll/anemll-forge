#!/bin/zsh
# Real Two-Mac Arch 3A TP2 RDMA AllReduce Runner using Separate Helper Process (--rdma-shm).
# Keeps ALL Thunderbolt sockets & RDMA QPs out of the ANE/GPU compute process (fixes DIAGNOSIS.md).
# Includes ALL 5 of Claude's wrapper fixes:
#   1. Stops and restores forge on 8765 under both locks + gate_8765.sh 5
#   2. Watchdog watches the binary's PID directly (not tee)
#   3. Journals Core AI loads on BOTH m6 and m6b
#   4. Deletes probe Core AI caches on BOTH m6 and m6b (same executable)
#   5. Kills any leftover rank-1 / helper processes on exit
set -u

HERE=${0:a:h}
ROOT=$(cd $HERE/../.. && pwd)
RES=$ROOT/results/25nov/tp2/arch3a_rdma_shm
mkdir -p $RES

S=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/scripts
WD=/Volumes/SSD4TB/anemll-forge-research/tools/swap_watchdog.sh
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
SRV=/Users/anemll/Documents/Codex/ios-prefill-20261030/pp2srv
JR_M6=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/review_tp2/jr_m6.py
M6_CAI=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/coreai/swift_bridge/libcoreai_bridge.dylib
M6_DATA=${M6_DATA:-/tmp/arch3a_v2_4k}
M6B_DATA=${M6B_DATA:-/Users/anemll/tp2/arch3a_v2/data}
TAG=${TAG:-sa_4k}
ITERS=${ITERS:-80}
M6B_SSH=(ssh -o HostKeyAlias=m6b.local -o BatchMode=yes 10.1.12.62)
M6_BIN=/tmp/tp2_m6_bin

say() { echo "$(date +%T) $*"; }

say "=== [1/4] Build tp2_arch3a_v2 + tp2_rdma_helper on m6 and m6b ==="
mkdir -p $M6_BIN
xcrun clang -O3 -Wall -Wno-deprecated-declarations -fobjc-arc -framework Foundation -framework Metal -lrdma \
  -o $M6_BIN/tp2_arch3a_v2 $HERE/tp2_arch3a_v2.m || exit 1
xcrun clang -O3 -Wall -lrdma -o $M6_BIN/tp2_rdma_helper $HERE/tp2_rdma_helper.c || exit 1
cp $HERE/tp2_mix_v2.metal $M6_BIN/
rsync -az -e "ssh -o HostKeyAlias=m6b.local" 10.1.12.62:~/tp2/arch3a_4l/libcoreai_del.dylib $M6_BIN/

rsync -az -e "ssh -o HostKeyAlias=m6b.local" \
  $HERE/tp2_arch3a_v2.m $HERE/tp2_mix_v2.metal $HERE/tp2_rdma_helper.c \
  10.1.12.62:~/tp2/arch3a_v2/
"${M6B_SSH[@]}" "cd ~/tp2/arch3a_v2 && \
  xcrun clang -O3 -Wall -Wno-deprecated-declarations -fobjc-arc -framework Foundation -framework Metal -lrdma -o tp2_arch3a_v2 tp2_arch3a_v2.m && \
  xcrun clang -O3 -Wall -lrdma -o tp2_rdma_helper tp2_rdma_helper.c" || exit 1

say "=== [2/4] Gate check and acquire BOTH locks (8765 + m6b-ane) ==="
$S/gate_8765.sh 5 || exit 2
$S/lock.sh acquire 8765 neon "arch3a_v2 live 2-Mac RDMA shm helper ($TAG)" || exit 3
$S/lock.sh acquire m6b-ane neon "arch3a_v2 live 2-Mac RDMA shm helper ($TAG)" || { $S/lock.sh release 8765 neon; exit 3; }

FORGE_STOPPED=0
P6="$M6_DATA/$TAG/tp0_ffn6k_${TAG}_L00-03.aimodel"
PB="$M6B_DATA/$TAG/tp1_ffn6k_${TAG}_L00-03.aimodel"

cleanup() {
  say "=== [4/4] Cleaning helpers, caches on both Macs, restoring forge + replica + locks ==="
  pkill -f "$M6_BIN/tp2_rdma_helper" 2>/dev/null || true
  pkill -f "$M6_BIN/tp2_arch3a_v2" 2>/dev/null || true
  "${M6B_SSH[@]}" 'pkill -f "tp2/arch3a_v2/tp2_rdma_helper" 2>/dev/null || true; pkill -f "tp2/arch3a_v2/tp2_arch3a_v2" 2>/dev/null || true' || true
  {
    echo "--- m6 DELETE_CACHE ---"
    $M6_BIN/tp2_arch3a_v2 --delete-cache $M6_BIN/libcoreai_del.dylib "$P6" 2>&1 | grep DELETE_CACHE || true
    echo "--- m6b DELETE_CACHE ---"
    "${M6B_SSH[@]}" "~/tp2/arch3a_v2/tp2_arch3a_v2 --delete-cache ~/tp2/arch3a_4l/libcoreai_del.dylib $PB" 2>&1 | grep DELETE_CACHE || true
  } | tee "$RES/delete_cache.log"
  if (( FORGE_STOPPED )); then
    # Start forge detached in its own session so caller shell teardown cannot kill it (Claude review 01:50 #1).
    # Do NOT arm plain swap_watchdog.sh on forge: start_dual.sh already arms forge_watchdog.sh (#2).
    $PY -c "import subprocess; f=open('$RES/forge_launcher.out','wb'); subprocess.Popen(['./start_dual.sh'], cwd='$SRV', stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)"
    for i in {1..90}; do lsof -nP -iTCP:8765 -sTCP:LISTEN >/dev/null 2>&1 && break; sleep 2; done
    np=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN | head -1)
    say "forge back: pid $np (verifying still listening after 30s)"
    sleep 30
    np2=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN | head -1)
    say "forge 30s check: pid $np2"
  fi
  $S/replica.sh start neon || true
  $S/lock.sh release m6b-ane neon || true
  $S/lock.sh release 8765 neon || true
  if (( FORGE_STOPPED )); then
    say "running 2K smoke check against restored 8765..."
    (cd /Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill && \
      $PY bench_tree/tree_bench.py --prompts bench_tree/smoke_2k_v1.json --rungs 2k --tasks 1,8) > "$RES/forge_smoke.log" 2>&1 || true
    tail -n 10 "$RES/forge_smoke.log"
  fi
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

A6=$($PY $JR_M6 attempt $M6_BIN/tp2_arch3a_v2 neon_rdma_shm "$P6")
AB=$("${M6B_SSH[@]}" "JRNL_PY=/Users/anemll/tp2/arch3a_v2/tp2_arch3a_v2 $PY ~/pp2/tools/jrnl.py attempt neon_rdma_shm $PB")

ok=ok
for T in 8 16; do
  MSG=$((5120 * T * 2))
  PORT=$((18630 + T))
  SHM="/tp2_shm_${T}_$$"
  say "=== [3/4] Running live 2-Mac RDMA SHM ($TAG, T=$T, msg=$MSG B, port=$PORT) ==="

  # Start helper + compute on m6b (Rank 1, rdma_en2)
  "${M6B_SSH[@]}" "cd ~/tp2/arch3a_v2 && ./tp2_rdma_helper $SHM rdma_en2 listen $PORT $MSG" > $RES/helper_T${T}_m6b.log 2>&1 &
  H1=$!
  sleep 1
  "${M6B_SSH[@]}" "cd ~/tp2/arch3a_v2 && MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 CAI_DYLIB=~/tp2_mlp/src/build/libcoreai_bridge.dylib \
    ./tp2_arch3a_v2 --rdma-shm tp2_mix_v2.metal $M6B_DATA/$TAG $TAG 1 $SHM $T $ITERS" > $RES/rank1_T${T}_m6b.log 2>&1 &
  R1=$!

  # Start helper + compute on m6 (Rank 0, rdma_en3)
  $M6_BIN/tp2_rdma_helper $SHM rdma_en3 10.1.12.62 $PORT $MSG > $RES/helper_T${T}_m6.log 2>&1 &
  H0=$!
  sleep 1
  MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 CAI_DYLIB=$M6_CAI \
    $M6_BIN/tp2_arch3a_v2 --rdma-shm $M6_BIN/tp2_mix_v2.metal $M6_DATA/$TAG $TAG 0 $SHM $T $ITERS > $RES/rank0_T${T}_m6.log 2>&1 &
  R0=$!
  $WD $R0 1024 $RES/rank0_T${T}_wd.log >/dev/null 2>&1 &

  for i in {1..300}; do kill -0 $R0 2>/dev/null || break; sleep 1; done
  if kill -0 $R0 2>/dev/null; then say "T=$T rank0 timeout -> kill"; kill -TERM $R0; ok=failed; fi
  wait $R0; rc0=$?
  for i in {1..20}; do kill -0 $R1 2>/dev/null || break; sleep 1; done
  if kill -0 $R1 2>/dev/null; then
    "${M6B_SSH[@]}" 'pkill -f "tp2/arch3a_v2/tp2_arch3a_v2"'
    kill $R1 2>/dev/null || true
    rc1=124
  else
    wait $R1; rc1=$?
  fi
  kill $H0 2>/dev/null || true
  kill $H1 2>/dev/null || true
  say "T=$T finished (rc0=$rc0 rc1=$rc1)"
  (( rc0 == 0 && rc1 == 0 )) || ok=failed
  if (( T == 8 )); then
    grep -q '\[PASS\]' $RES/rank0_T${T}_m6.log && grep -q '\[PASS\]' $RES/rank1_T${T}_m6b.log || ok=failed
  fi
  grep -q 'nan=0' $RES/rank0_T${T}_m6.log && grep -q 'nan=0' $RES/rank1_T${T}_m6b.log || ok=failed
  cat $RES/rank0_T${T}_m6.log
  cat $RES/rank1_T${T}_m6b.log
done

$PY $JR_M6 result $M6_BIN/tp2_arch3a_v2 neon_rdma_shm $ok "$A6" "$P6"
"${M6B_SSH[@]}" "JRNL_PY=/Users/anemll/tp2/arch3a_v2/tp2_arch3a_v2 $PY ~/pp2/tools/jrnl.py result neon_rdma_shm $ok $AB $PB"
say "DONE (status=$ok). Raw logs in $RES/"
