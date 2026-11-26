#!/bin/zsh
# Gated 8765 window 7, 26 Nov 2026: Neon's live two-Mac 64-layer TP2 (aad2480, tp2_engine_64l --rdma-shm-64l), rank 0 on
# m6 <-> rank 1 on m6b through tp2_rdma_helper over POSIX shm; T=8 then T=16, 30 iters, Lmax 98304.
# My copy of Neon's run_rdma_64l_2mac.sh with these fixes:
# - kill patterns that match the m6b command lines (`./tp2_engine_64l --rdma-shm-64l`, `./tp2_rdma_helper /tp2_64l_shm`);
# - helper idle timeout 600 s (the 180 s default starts before the ~85 s cold compile; the compute waits forever after);
# - the smoke gets --out/--label/--log, runs only when gate_8765.sh 0 passes, and is checked against the served checksum;
# - locks held until after the smoke; my own binary dirs; results here.
set -u
S=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/scripts
R=${0:A:h}; O=$R/window7; mkdir -p $O
V=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill
TP=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-tp2/research/v8_prefill/pipe/tp2
SSH=(ssh -o BatchMode=yes -o HostKeyAlias=m6b.local 10.1.12.62)
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
WD=/Volumes/SSD4TB/anemll-forge-research/tools/swap_watchdog.sh
SLOG=/Volumes/SSD4TB/anemll-forge-research/coreai_seg_logs/v8_server.log
SRV=/Users/anemll/Documents/Codex/ios-prefill-20261030/pp2srv
BIN=/private/tmp/claude-501/-Users-anemll-SourceRelease-GITHUB-ML-playground-anemll-forge/e4e29b3c-8360-4ddd-8f48-0762d3ef8250/scratchpad/tp2bin64
RB=/Users/anemll/tp2/review_bin64
M6CAI=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/coreai/swift_bridge/libcoreai_bridge.dylib
M6_MODEL=/Volumes/SSD4TB/anemll-forge-research/tp2_sa_4k_64l/tp0
M6B_MODEL=/Users/anemll/tp2/model64_sa_4k/tp1
EXPECT=291cfc5007e94fe6
ITERS=30; LMAX=98304
P6=($M6_MODEL/ane/tp0_ffn4k_L{00-07,08-15,16-23,24-31,32-39,40-47,48-55,56-63}.aimodel $M6_MODEL/ane/head_tp0_half.aimodel)
PB=($M6B_MODEL/ane/tp1_ffn5k_L{00-07,08-15,16-23,24-31,32-39,40-47,48-55,56-63}.aimodel $M6B_MODEL/ane/head_tp1_half.aimodel)
say() { echo "$(date +%T) $*"; }

say "source: $(git -C $TP rev-parse --short HEAD) engine $(shasum -a 256 $TP/tp2_engine_64l.m | cut -c1-8) helper $(shasum -a 256 $TP/tp2_rdma_helper.c | cut -c1-8)"
for p in "${P6[@]}"; do [ -d $p ] || { say "missing $p"; exit 1; }; done
mkdir -p $BIN && xcrun clang -O3 -Wall -Wno-deprecated-declarations -fobjc-arc -framework Foundation -framework Metal \
  -o $BIN/tp2_engine_64l $TP/tp2_engine_64l.m 2> $O/build_m6.log && xcrun clang -O3 -Wall -lrdma -o $BIN/tp2_rdma_helper \
  $TP/tp2_rdma_helper.c 2>> $O/build_m6.log || { say "m6 build failed"; exit 1; }
cp $TP/tp2_mix_v2.metal $BIN/; rsync -az -e "ssh -o HostKeyAlias=m6b.local" 10.1.12.62:~/tp2/arch3a_4l/libcoreai_del.dylib $BIN/
"${SSH[@]}" "mkdir -p $RB" && rsync -az -e "ssh -o HostKeyAlias=m6b.local" $TP/tp2_engine_64l.m $TP/tp2_mix_v2.metal $TP/tp2_rdma_helper.c 10.1.12.62:$RB/
"${SSH[@]}" "cd $RB && for p in ${PB[*]}; do [ -d \$p ] || { echo missing \$p; exit 1; }; done && \
  xcrun clang -O3 -Wall -Wno-deprecated-declarations -fobjc-arc -framework Foundation -framework Metal -o tp2_engine_64l tp2_engine_64l.m 2>/dev/null && \
  xcrun clang -O3 -Wall -lrdma -o tp2_rdma_helper tp2_rdma_helper.c 2>/dev/null && echo m6b-built" || { say "m6b build failed"; exit 1; }

$S/gate_8765.sh 5 || { say "ABORT: gate"; exit 2; }
$S/lock.sh acquire 8765 claude "live two-Mac 64L TP2 window for Neon's aad2480" || exit 3
$S/lock.sh acquire m6b-ane claude "live two-Mac 64L TP2 window for Neon's aad2480" || { $S/lock.sh release 8765 claude; exit 3; }
FORGE_STOPPED=0
killall_tp2() {
  pkill -f "tp2_engine_64l --rdma-shm-64l" 2>/dev/null; pkill -f "tp2_rdma_helper /tp2_64l_shm" 2>/dev/null
  "${SSH[@]}" 'pkill -f "tp2_engine_64l --rdma-shm-64l"; pkill -f "tp2_rdma_helper /tp2_64l_shm"; sleep 1; pgrep -fl "tp2_engine_64l|tp2_rdma_helper" || echo "m6b: no tp2 processes"'
}
restore() {
  say "restore: processes, caches, forge, smoke, replica, locks"
  killall_tp2
  { echo "--- m6 DELETE_CACHE ---"; $BIN/tp2_engine_64l --delete-cache $BIN/libcoreai_del.dylib "${P6[@]}" 2>&1
    echo "--- m6b DELETE_CACHE ---"; "${SSH[@]}" "$RB/tp2_engine_64l --delete-cache ~/tp2/arch3a_4l/libcoreai_del.dylib ${PB[*]}" 2>&1; } > $O/delete_cache.log
  grep -c 'rc=0' $O/delete_cache.log | xargs -I{} echo "$(date +%T) delete_cache rc=0 lines: {}"
  if (( FORGE_STOPPED )); then
    $PY -c "import subprocess; f=open('$O/forge_launcher.out','wb'); subprocess.Popen(['./start_dual.sh'], cwd='$SRV', stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)"
    for i in {1..90}; do lsof -nP -iTCP:8765 -sTCP:LISTEN >/dev/null 2>&1 && break; sleep 2; done
    np=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN | head -1); say "forge back: pid $np"; sleep 30
    np2=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN | head -1); say "forge after 30 s: pid ${np2:-NONE}"
  fi
  $S/replica.sh start claude
  if (( FORGE_STOPPED )); then
    if $S/gate_8765.sh 0 >/dev/null; then
      (cd $V && $PY bench_tree/tree_bench.py --prompts bench_tree/smoke_2k_v1.json --rungs 2k --tasks 1,8 --label window7_smoke \
        --out $O/smoke.json --log $SLOG --idle-s 5) > $O/smoke.log 2>&1
      c=$(grep -o 'output checksum [0-9a-f]*' $O/smoke.log | awk '{print $3}')
      [ "$c" = "$EXPECT" ] && say "smoke PASS ($c)" || say "smoke FAIL (got ${c:-none}, want $EXPECT)"
    else say "smoke skipped: 8765 busy (Pi)"; fi
  fi
  $S/lock.sh release m6b-ane claude; $S/lock.sh release 8765 claude
}
trap restore EXIT
$S/gate_8765.sh 5 || { say "ABORT: gate (re-check)"; exit 2; }
p=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN | head -1); say "stopping forge pid $p"; kill -TERM $p
for i in {1..60}; do kill -0 $p 2>/dev/null || break; sleep 1; done; FORGE_STOPPED=1; sleep 2
$S/replica.sh stop claude
A6=($($PY $R/jr_m6.py attempt $BIN/tp2_engine_64l claude_tp2_64l "${P6[@]}"))
AB=($("${SSH[@]}" "JRNL_PY=$RB/tp2_engine_64l $PY ~/pp2/tools/jrnl.py attempt claude_tp2_64l ${PB[*]}"))
say "journal attempts: m6 ${#A6[@]}, m6b ${#AB[@]}"
ok=ok
for T in 8 16; do
  MSG=$((5120 * T * 2)); PORT=$((18670 + T)); SHM="/tp2_64l_shm_${T}_$$"
  say "T=$T: helpers + ranks (msg $MSG B, port $PORT)"
  "${SSH[@]}" "cd $RB && TP2_HELPER_TIMEOUT_S=600 ./tp2_rdma_helper $SHM rdma_en2 listen $PORT $MSG" > $O/helper_T${T}_m6b.log 2>&1 &
  H1=$!; sleep 1
  "${SSH[@]}" "cd $RB && MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 CAI_DYLIB=~/tp2_mlp/src/build/libcoreai_bridge.dylib \
    ./tp2_engine_64l --rdma-shm-64l tp2_mix_v2.metal $M6B_MODEL 1 $SHM $T $ITERS $LMAX" > $O/rank1_T${T}_m6b.log 2>&1 &
  R1=$!
  TP2_HELPER_TIMEOUT_S=600 $BIN/tp2_rdma_helper $SHM rdma_en3 10.1.12.62 $PORT $MSG > $O/helper_T${T}_m6.log 2>&1 &
  H0=$!; sleep 1
  MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 CAI_DYLIB=$M6CAI \
    $BIN/tp2_engine_64l --rdma-shm-64l $BIN/tp2_mix_v2.metal $M6_MODEL 0 $SHM $T $ITERS $LMAX > $O/rank0_T${T}_m6.log 2>&1 &
  R0=$!; $WD $R0 1024 $O/rank0_T${T}_wd.log >/dev/null 2>&1 &
  for i in {1..480}; do kill -0 $R0 2>/dev/null || break; sleep 1; done
  if kill -0 $R0 2>/dev/null; then say "rank 0 still running after 8 min: killing"; kill -TERM $R0; ok=failed; fi
  wait $R0; rc0=$?
  for i in {1..30}; do kill -0 $R1 2>/dev/null || break; sleep 1; done
  if kill -0 $R1 2>/dev/null; then say "rank 1 left running: killing"; killall_tp2; kill $R1 2>/dev/null; rc1=124; else wait $R1; rc1=$?; fi
  sleep 2; kill $H0 $H1 2>/dev/null
  say "T=$T done: rc0=$rc0 rc1=$rc1"; (( rc0 == 0 && rc1 == 0 )) || ok=failed
  grep -q 'nan=0' $O/rank0_T${T}_m6.log && grep -q 'nan=0' $O/rank1_T${T}_m6b.log || ok=failed
  grep -h 'LIVE_2MAC_64L\|LOAD\|MEM' $O/rank0_T${T}_m6.log $O/rank1_T${T}_m6b.log | cut -c1-170
done
i=1; for p in "${P6[@]}"; do $PY $R/jr_m6.py result $BIN/tp2_engine_64l claude_tp2_64l $ok ${A6[$i]} $p; i=$((i+1)); done
"${SSH[@]}" "i=1; ids=(${AB[*]}); for p in ${PB[*]}; do JRNL_PY=$RB/tp2_engine_64l $PY ~/pp2/tools/jrnl.py result claude_tp2_64l $ok \${ids[\$i]} \$p; i=\$((i+1)); done"
say "runs: $ok"
