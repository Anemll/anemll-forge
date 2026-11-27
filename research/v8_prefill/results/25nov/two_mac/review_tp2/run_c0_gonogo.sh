#!/bin/zsh
# Chunk-0 (8-layer) 2-Mac TB4 RDMA prefill go/no-go (Neon, 26 Nov 2026, commit c4511de).
# Follows Claude's 08:55 runbook + Anemll's 08:30 rules:
#   - gate + locks (8765 + m6b-ane)
#   - journals every Core AI load on both m6 and m6b
#   - tests 4 splits (--layers 8 --bench-pf 1792,8192,28416, TP2_PROFILE=2) in one short window
#   - ALWAYS restores C/tp2srv served build + verifies 30s liveness + smoke checksum 56bff81f2fcd1d89.
set -u
S=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/scripts
V=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill
R=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/review_tp2
O=$R/c0_gonogo; mkdir -p $O
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
SLOG=/Volumes/SSD4TB/anemll-forge-research/coreai_seg_logs/v8_server.log
C=/Users/anemll/Documents/Codex/ios-prefill-20261030; D=$C/tp2srv/tp2; DO=$C/tp2osrv/tp2
RB=/Users/anemll/tp2/deploy_pf64
JR=$R/jr_m6.py
M6CAI=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/coreai/swift_bridge/libcoreai_bridge.dylib
SSH=(ssh -o BatchMode=yes -o HostKeyAlias=m6b.local 10.1.12.62)
PORT=19622; MSG=$((5120 * 8 * 2)); SH0=/tp2o_c0_r0; SH1=/tp2o_c0_r1

say() { echo "$(date +%T) $*"; }
stop_forge() {
  local p=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN | head -1)
  [ -n "$p" ] || return 0
  say "stopping forge pid $p"; kill -TERM $p
  for i in {1..60}; do kill -0 $p 2>/dev/null || break; sleep 1; done; sleep 1
}
start_forge() {
  local tag=$1 dir=$2 launcher=$3
  $PY -c "import subprocess; f=open('$O/launcher_$tag.out','wb'); subprocess.Popen(['./$launcher'], cwd='$dir', stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)"
  for i in {1..120}; do lsof -nP -iTCP:8765 -sTCP:LISTEN >/dev/null 2>&1 && break; sleep 2; done; sleep 30
  local np=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN | head -1)
  say "forge pid ${np:-NONE} ($tag, verified 30s)"
  [ -n "$np" ] && grep -qE 'tp2: connected|tp2: BANNER.*connected=True' $SLOG
}
kill_c0_workers() {
  pkill -f "tp2_worker --rank 0" 2>/dev/null || true
  pkill -f "tp2_rdma_helper $SH0" 2>/dev/null || true
  "${SSH[@]}" "pkill -f 'tp2_worker --rank 1' 2>/dev/null || true; pkill -f 'tp2_rdma_helper $SH1' 2>/dev/null || true"
  sleep 1
}
restore() {
  say "=== restore: served TP2 build (C/tp2srv) ==="
  kill_c0_workers
  stop_forge; $DO/stop_workers.sh >/dev/null 2>&1 || true; $D/stop_workers.sh >/dev/null 2>&1 || true
  $D/start_workers.sh > $O/start_workers_restore.log 2>&1 || { say "served workers failed -> rollback"; $R/rollback_tp2.sh $O; return 1; }
  start_forge served $C/tp2srv start_tp2.sh || { say "served forge failed -> rollback"; $R/rollback_tp2.sh $O; return 1; }
  if $S/gate_8765.sh 0 >/dev/null; then
    (cd $V && $PY bench_tree/tree_bench.py --prompts bench_tree/smoke_2k_v1.json --rungs 2k --tasks 1,8 --label restore_smoke \
      --out $O/restore_smoke.json --log $SLOG --idle-s 5) > $O/restore_smoke.log 2>&1
    local c=$(grep -o 'output checksum [0-9a-f]*' $O/restore_smoke.log | awk '{print $3}')
    [ "$c" = 56bff81f2fcd1d89 ] && say "restore smoke PASS ($c)" || say "restore smoke MISMATCH: ${c:-none} (expected 56bff81f2fcd1d89)"
  fi
}

run_split() {
  local tag=$1 m6_dir=$2 m6b_dir=$3
  local p6="$m6_dir/ane/tp0_ffn4k_L00-07.aimodel"
  local pb="$m6b_dir/ane/tp1_ffn5k_L00-07.aimodel"
  say "=== split $tag: R0=$m6_dir | R1=$m6b_dir ==="
  kill_c0_workers

  local a6=$($PY $JR attempt $DO/bin/tp2_worker tp2o "$p6")
  local ab=$("${SSH[@]}" "JRNL_PY=$RB/tp2_worker $PY ~/pp2/tools/jrnl.py attempt tp2o $pb")
  say "journal attempt $tag: m6=$a6 m6b=$ab"

  # Launch Rank 1 on m6b
  "${SSH[@]}" "mkdir -p $RB/logs && cd $RB && $PY - <<PYEOF
import os, subprocess
env = dict(os.environ, TP2_HELPER_TIMEOUT_S='0', TP2_PROFILE='2', MPSGRAPH_ANE_BONDED_COMPILE_MODE='2',
           CAI_DYLIB=os.path.expanduser('~/tp2_mlp/src/build/libcoreai_bridge.dylib'))
w = '$RB'
hp = subprocess.Popen([w + '/tp2_rdma_helper', '$SH1', 'rdma_en2', 'listen', '$PORT', '$MSG'],
                      stdout=open(w + '/logs/c0_h1_$tag.log', 'w'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env)
wp = subprocess.Popen([w + '/tp2_worker', '--rank', '1', '--metal', w + '/tp2_mix_v2.metal', '--model', '$m6b_dir', '--shm', '$SH1',
                       '--T', '8', '--layers', '8', '--Lmax', '98304', '--bench-pf', '1792,8192,28416'],
                      stdout=open(w + '/logs/c0_w1_$tag.log', 'w'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env)
open(w + '/logs/c0_$tag.pids', 'w').write(f'{hp.pid} {wp.pid}\n')
PYEOF"
  sleep 1

  # Launch Rank 0 on m6 and wait for completion (max 180s to allow cold 1-chunk ANE compile ~15s + 10s bench)
  local ok=failed
  TP2_HELPER_TIMEOUT_S=0 TP2_PROFILE=2 MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 CAI_DYLIB=$M6CAI \
    $DO/bin/tp2_rdma_helper $SH0 rdma_en3 10.1.12.62 $PORT $MSG > $O/${tag}_h0.log 2>&1 &
  local hp0=$!
  sleep 1
  TP2_PROFILE=2 MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 CAI_DYLIB=$M6CAI \
    $DO/bin/tp2_worker --rank 0 --metal $DO/bin/tp2_mix_v2.metal --model $m6_dir --shm $SH0 \
      --T 8 --layers 8 --Lmax 98304 --bench-pf 1792,8192,28416 > $O/${tag}_r0.log 2>&1 &
  local wp0=$!
  for i in {1..180}; do
    kill -0 $wp0 2>/dev/null || break
    sleep 1
  done
  wait $wp0; local rc0=$?
  sleep 1
  kill $hp0 2>/dev/null || true; wait $hp0 2>/dev/null || true
  "${SSH[@]}" "cat $RB/logs/c0_w1_$tag.log" > $O/${tag}_r1.log 2>&1
  [ $rc0 -eq 0 ] && grep -q "PROF R0 PF256" $O/${tag}_r0.log && ok=ok

  $PY $JR result $DO/bin/tp2_worker tp2o $ok $a6 "$p6"
  "${SSH[@]}" "JRNL_PY=$RB/tp2_worker $PY ~/pp2/tools/jrnl.py result tp2o $ok $ab $pb"
  kill_c0_workers

  say "$tag -> $ok (rc=$rc0)"
  grep -E 'WORKER LOAD|PROF R0' $O/${tag}_r0.log || tail -n 10 $O/${tag}_r0.log
  grep -E 'WORKER LOAD|PROF R1' $O/${tag}_r1.log || tail -n 10 $O/${tag}_r1.log
}

$S/gate_8765.sh ${GATE_MIN:-5} || { say "ABORT: gate"; exit 2; }
$S/lock.sh acquire 8765 neon "chunk-0 8L prefill go/no-go (c4511de)" || exit 3
$S/lock.sh acquire m6b-ane neon "chunk-0 8L prefill go/no-go (c4511de)" || { $S/lock.sh release 8765 neon; exit 3; }
trap 'restore; $S/lock.sh release m6b-ane neon; $S/lock.sh release 8765 neon' EXIT

say "=== Stopping served forge + workers for chunk-0 8L go/no-go ==="
$S/gate_8765.sh 0 || { say "ABORT: Pi active"; exit 2; }
stop_forge; $D/stop_workers.sh

run_split 8k9k /Users/anemll/tp2deploy/c0_r0_8k/tp0 /Users/anemll/tp2/c0_r1_9k/tp1
run_split 7k8k /Users/anemll/tp2deploy/c0_r0_7k/tp0 /Users/anemll/tp2/c0_r1_8k/tp1
run_split 6k7k /Users/anemll/tp2deploy/c0_r0_6k/tp0 /Users/anemll/tp2/c0_r1_7k/tp1
run_split 7k7k /Users/anemll/tp2deploy/c0_r0_7k/tp0 /Users/anemll/tp2/c0_r1_7k/tp1
run_split 4k5k /Users/anemll/tp2deploy/tp0_pf64 /Users/anemll/tp2/model64_sa_4k_pf64/tp1

say "=== ALL CHUNK-0 8L SPLITS DONE (restoring via trap) ==="
