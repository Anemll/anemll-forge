#!/bin/zsh
# Gated 8765 window 2, 25 Nov 2026: Claude's diagnosis of the live two-Mac TP2 gap. a2b24a5 + per-stage timers
# (tp2_arch3a_v2_stages.m), rank 0 on m6 <-> rank 1 on m6b, sa_4k, T=8, 80 iters; then --bench-single sa_4k on BOTH Macs at once.
# Fixes over run_rdma_2mac.sh: forge stopped and restored here, watchdog on the binary's pid (not tee), Core AI loads
# journaled on both Macs, both packages' caches deleted on both Macs, a rank-1 listener left behind is killed.
set -u
S=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/scripts
R=${0:A:h}; O=$R/window2; mkdir -p $O
TP=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-tp2/research/v8_prefill/pipe/tp2
SSH=(ssh -o BatchMode=yes -o HostKeyAlias=m6b.local 10.1.12.62)
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
WD=/Volumes/SSD4TB/anemll-forge-research/tools/swap_watchdog.sh
SLOG=/Volumes/SSD4TB/anemll-forge-research/coreai_seg_logs/v8_server.log
SRV=/Users/anemll/Documents/Codex/ios-prefill-20261030/pp2srv
BIN=/private/tmp/claude-501/-Users-anemll-SourceRelease-GITHUB-ML-playground-anemll-forge/e4e29b3c-8360-4ddd-8f48-0762d3ef8250/scratchpad/tp2bin
M6CAI=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/coreai/swift_bridge/libcoreai_bridge.dylib
D6=/tmp/arch3a_v2_4k/sa_4k; DB=/Users/anemll/tp2/arch3a_v2/data/sa_4k; TAG=sa_4k
P6=($D6/tp0_ffn6k_${TAG}_L00-03.aimodel $D6/tp1_ffn6k_${TAG}_L00-03.aimodel $D6/tp0_ffn8k_${TAG}_L00-03.aimodel)
PB=($DB/tp0_ffn6k_${TAG}_L00-03.aimodel $DB/tp1_ffn6k_${TAG}_L00-03.aimodel $DB/tp0_ffn8k_${TAG}_L00-03.aimodel)
say() { echo "$(date +%T) $*"; }
SRC=$R/tp2_arch3a_v2_stages.m; say "build: m6 + m6b from $(shasum -a 256 $SRC | cut -c1-8) (a2b24a5 + stage timers)"
mkdir -p $BIN && xcrun clang -O3 -Wall -Wno-deprecated-declarations -fobjc-arc -framework Foundation -framework Metal -lrdma \
  -o $BIN/tp2_arch3a_v2 $SRC 2> $O/build_m6.log || { say "m6 build failed"; exit 1; }
cp $TP/tp2_mix_v2.metal $BIN/; rsync -az -e "ssh -o HostKeyAlias=m6b.local" 10.1.12.62:~/tp2/arch3a_4l/libcoreai_del.dylib $BIN/
rsync -az -e "ssh -o HostKeyAlias=m6b.local" $SRC 10.1.12.62:tp2/review_bin/tp2_arch3a_v2.m
"${SSH[@]}" "mkdir -p ~/tp2/review_bin && cp ~/tp2/arch3a_v2/tp2_mix_v2.metal ~/tp2/review_bin/ && cd ~/tp2/review_bin && \
  shasum -a 256 tp2_arch3a_v2.m | cut -c1-8 && xcrun clang -O3 -Wall -Wno-deprecated-declarations -fobjc-arc -framework Foundation -framework Metal -lrdma \
  -o tp2_arch3a_v2 tp2_arch3a_v2.m 2>/dev/null && echo m6b-built" || { say "m6b build failed"; exit 1; }
$S/gate_8765.sh 5 || { say "ABORT: gate"; exit 2; }
$S/lock.sh acquire 8765 claude "two-Mac TP2 RDMA window for Neon's a2b24a5" || exit 3
$S/lock.sh acquire m6b-ane claude "two-Mac TP2 RDMA window for Neon's a2b24a5" || { $S/lock.sh release 8765 claude; exit 3; }
FORGE_STOPPED=0
restore() {
  say "restore: caches, forge, replica, locks"
  for p in "${P6[@]}"; do $BIN/tp2_arch3a_v2 --delete-cache $BIN/libcoreai_del.dylib $p 2>&1 | grep DELETE_CACHE; done
  "${SSH[@]}" 'pkill -f "tp2_arch3a_v2 --" 2>/dev/null; cd ~/tp2/review_bin && for p in '"${PB[*]}"'; do ./tp2_arch3a_v2 --delete-cache ~/tp2/arch3a_4l/libcoreai_del.dylib $p 2>&1 | grep DELETE_CACHE; done'
  if (( FORGE_STOPPED )); then
    cd $SRV && nohup ./start_dual.sh > $O/forge_launcher.out 2>&1 &
    for i in {1..90}; do lsof -nP -iTCP:8765 -sTCP:LISTEN >/dev/null 2>&1 && break; sleep 2; done
    np=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN | head -1); say "forge back: pid $np"
    nohup $WD $np 1024 /Volumes/SSD4TB/anemll-forge-research/coreai_seg_logs/watchdog_v8_server.log >/dev/null 2>&1 &
  fi
  $S/replica.sh start claude
  $S/lock.sh release m6b-ane claude; $S/lock.sh release 8765 claude
}
trap restore EXIT
$S/gate_8765.sh 5 || { say "ABORT: gate (re-check)"; exit 2; }
p=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN | head -1); say "stopping forge pid $p"; kill -TERM $p
for i in {1..60}; do kill -0 $p 2>/dev/null || break; sleep 1; done; FORGE_STOPPED=1; sleep 2
$S/replica.sh stop claude
A6=($($PY $R/jr_m6.py attempt $BIN/tp2_arch3a_v2 claude_tp2_rdma "${P6[@]}"))
AB=($("${SSH[@]}" "JRNL_PY=/Users/anemll/tp2/review_bin/tp2_arch3a_v2 $PY ~/pp2/tools/jrnl.py attempt claude_tp2_rdma ${PB[*]}"))
ok=ok
for T in 8; do
  PORT=$((18610 + T))
  say "T=$T: rank 1 listening on m6b port $PORT"
  "${SSH[@]}" "cd ~/tp2/review_bin && MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 CAI_DYLIB=~/tp2_mlp/src/build/libcoreai_bridge.dylib \
    ./tp2_arch3a_v2 --rdma-tp2 tp2_mix_v2.metal $DB $TAG 1 rdma_en2 listen $PORT $T 80" > $O/rank1_T${T}_m6b.log 2>&1 &
  R1=$!; sleep 3
  MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 CAI_DYLIB=$M6CAI $BIN/tp2_arch3a_v2 --rdma-tp2 $BIN/tp2_mix_v2.metal $D6 $TAG 0 rdma_en3 10.1.12.62 $PORT $T 80 \
    > $O/rank0_T${T}_m6.log 2>&1 &
  R0=$!; $WD $R0 1024 $O/rank0_T${T}_wd.log >/dev/null 2>&1 &
  for i in {1..480}; do kill -0 $R0 2>/dev/null || break; sleep 1; done
  if kill -0 $R0 2>/dev/null; then say "rank 0 still running after 8 min: killing"; kill -TERM $R0; ok=failed; fi
  wait $R0; rc0=$?
  for i in {1..30}; do kill -0 $R1 2>/dev/null || break; sleep 1; done
  kill -0 $R1 2>/dev/null && { say "rank 1 left running: killing"; "${SSH[@]}" 'pkill -f "tp2_arch3a_v2 --"'; kill $R1 2>/dev/null; }
  say "T=$T done: rank 0 exit $rc0"; (( rc0 == 0 )) || ok=failed
  tail -3 $O/rank0_T${T}_m6.log
done
say "bench-single sa_4k on m6 and m6b at the same time"
MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 CAI_DYLIB=$M6CAI $BIN/tp2_arch3a_v2 --bench-single $BIN/tp2_mix_v2.metal $D6 $TAG 60 > $O/bench_single_m6.log 2>&1 &
B6=$!; $WD $B6 1024 $O/bench_single_m6_wd.log >/dev/null 2>&1 &
"${SSH[@]}" "cd ~/tp2/review_bin && MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 CAI_DYLIB=~/tp2_mlp/src/build/libcoreai_bridge.dylib \
  ./tp2_arch3a_v2 --bench-single tp2_mix_v2.metal $DB $TAG 60" > $O/bench_single_m6b.log 2>&1 &
BB=$!
for i in {1..300}; do kill -0 $B6 2>/dev/null || break; sleep 1; done; kill -0 $B6 2>/dev/null && { say "m6 bench still running at 5 min: killing"; kill $B6; ok=failed; }
for i in {1..120}; do kill -0 $BB 2>/dev/null || break; sleep 1; done; kill -0 $BB 2>/dev/null && { say "m6b bench still running: killing"; "${SSH[@]}" 'pkill -f "tp2_arch3a_v2 --"'; ok=failed; }
say "benches done"
i=1; for p in "${P6[@]}"; do $PY $R/jr_m6.py result $BIN/tp2_arch3a_v2 claude_tp2_rdma $ok ${A6[$i]} $p; i=$((i+1)); done
"${SSH[@]}" "i=1; ids=(${AB[*]}); for p in ${PB[*]}; do JRNL_PY=/Users/anemll/tp2/review_bin/tp2_arch3a_v2 $PY ~/pp2/tools/jrnl.py result claude_tp2_rdma $ok \${ids[\$i]} \$p; i=\$((i+1)); done"
say "runs: $ok"
