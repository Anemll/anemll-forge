#!/bin/zsh
# Window 27, 27 Nov 2026 (Neon): Live test of Forge C1 (R_LR=32 MLP, R_LR=64 Attn) + Job B LUT4 GPTQ primary drafter
# (+ Job D LUT4 QAT 2K comparison) on our archived 100.8 tok/s + 1,112 tok/s TP2_ONLY runtime!
#   - Rank 0 (m6):  /Users/anemll/tp2deploy/model64_c1/tp0 (3K+5K dec / 8K Ffn8_1io pf)
#   - Rank 1 (m6b): ~/tp2/model64_c1/tp1                   (4K+5K dec / 9K Ffn8_1io pf)
#   - Primary drafter:    c1_jobB_gptq (Job B LUT4 GPTQ, NO_HEAD=1, 2-ANE TP2_OP_DRAFT_HEAD)
#   - Comparison drafter: c1_jobD_qat  (Job D LUT4 QAT, NO_HEAD=1, 2-ANE TP2_OP_DRAFT_HEAD)
#   - Journals ALL Core AI loads (9 pkgs m6 + 9 pkgs m6b + both drafters on m6)!
#   - ALWAYS restores served build C/tp2srv + verifies 30s liveness + smoke checksum 56bff81f2fcd1d89!
set -u
S=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/scripts
V=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill
R=${0:A:h}; O=$R/window27_c1; mkdir -p $O
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
JR=$R/jr_m6.py
SLOG=/Volumes/SSD4TB/anemll-forge-research/coreai_seg_logs/v8_server.log
C=/Users/anemll/Documents/Codex/ios-prefill-20261030; D=$C/tp2srv/tp2; DO=$C/tp2osrv/tp2
B=/Users/anemll/Models/anemll-forge-qwen3.8-27B-192K
SSH=(ssh -o BatchMode=yes -o HostKeyAlias=m6b.local 10.1.12.62)
say() { echo "$(date +%T) $*"; }
mem() {
  say "MEM $1: $(sysctl -n vm.swapusage) | $(memory_pressure | tail -1)"
  for pp in $(lsof -nP -t -iTCP:8765 -sTCP:LISTEN | head -1) $(pgrep -f "tp2_worker --rank 0"); do
    echo "  pid $pp $(ps -o comm= -p $pp | xargs basename) $(footprint -p $pp 2>/dev/null | grep -E 'Footprint:' | sed 's/.*Footprint/Footprint/') | $(footprint -p $pp 2>/dev/null | grep -E 'neural_peak' | xargs)"; done
  "${SSH[@]}" 'p=$(pgrep -f "tp2_worker --rank 1"); [ -n "$p" ] && echo "  m6b worker $p $(footprint -p $p 2>/dev/null | grep -E "Footprint:" | sed "s/.*Footprint/Footprint/") | $(memory_pressure | tail -1)"'
}
stop_forge() { local p=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN | head -1); [ -n "$p" ] || return 0; say "stopping forge pid $p"; kill -TERM $p
  for i in {1..60}; do kill -0 $p 2>/dev/null || break; sleep 1; done; sleep 1; }
start_forge() {
  local tag=$1 dir=$2 launcher=$3 ws=${4:-30} ddir=${5:-}
  DRAFTER_DIR="$ddir" $PY -c "import os, subprocess; f=open('$O/launcher_$tag.out','wb'); env=dict(os.environ); (env.pop('DRAFTER_DIR',None) if not env.get('DRAFTER_DIR') else None); subprocess.Popen(['./$launcher'], cwd='$dir', stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True, env=env)"
  for i in {1..180}; do lsof -nP -iTCP:8765 -sTCP:LISTEN >/dev/null 2>&1 && break; sleep 2; done; sleep $ws
  local np=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN | head -1); say "forge pid ${np:-NONE} ($tag, verified ${ws}s)"; [ -n "$np" ] && grep -qE 'tp2: connected|tp2: BANNER.*connected=True' $SLOG; }
last_tp2() { grep -E 'tp2: [0-9]+ cycles' $SLOG | tail -${1:-1} | cut -c1-220; }
bench() {
  local tag=$1 pr=$2 rg=$3 tk=$4; shift 4
  $S/gate_8765.sh 0 >/dev/null || { say "Pi active: stop"; return 9; }
  rm -f $O/$tag.json
  (cd $V && $PY bench_tree/tree_bench.py --prompts bench_tree/$pr --rungs $rg --tasks $tk --label $tag --out $O/$tag.json \
    --log $SLOG --idle-s 5 "$@") > $O/$tag.log 2>&1
  local rc=$?; say "$tag rc=$rc"; grep -E 'tok/s|checksum' $O/$tag.log | grep -v BANNER | cut -c1-220; return $rc
}
restore() {
  say "=== restore: the served TP2 build (tp2srv) ==="
  cp $SLOG $O/server_c1_last.log 2>/dev/null
  stop_forge; $DO/stop_workers.sh; $D/stop_workers.sh >/dev/null 2>&1; sleep 2
  $D/start_workers.sh > $O/start_workers_restore.log 2>&1 || { say "served workers failed: rollback to dual"; $R/rollback_tp2.sh $O; return 1; }
  start_forge served $C/tp2srv start_tp2.sh 30 || { say "served forge failed: rollback to dual"; $R/rollback_tp2.sh $O; return 1; }
  if $S/gate_8765.sh 0 >/dev/null; then
    rm -f $O/restore_smoke.json
    (cd $V && $PY bench_tree/tree_bench.py --prompts bench_tree/smoke_2k_v1.json --rungs 2k --tasks 1,8 --label restore_smoke \
      --out $O/restore_smoke.json --log $SLOG --idle-s 5) > $O/restore_smoke.log 2>&1
    c=$(grep -o 'output checksum [0-9a-f]*' $O/restore_smoke.log | awk '{print $3}')
    [ "$c" = 56bff81f2fcd1d89 ] && say "restore smoke PASS ($c)" || say "restore smoke: checksum ${c:-none} (expected 56bff81f2fcd1d89)"
    last_tp2 1
  fi
  mem restored
}
fail() { say "FAILED: $*"; exit 5; }

$S/gate_8765.sh ${GATE_MIN:-0} || { say "ABORT: gate"; exit 2; }
$S/lock.sh acquire 8765 neon "Forge C1 + Job B GPTQ / Job D QAT live test (window 27)" || exit 3
$S/lock.sh acquire m6b-ane neon "Forge C1 + Job B GPTQ / Job D QAT live test (window 27)" || { $S/lock.sh release 8765 neon; exit 3; }
trap 'restore; $S/lock.sh release m6b-ane neon; $S/lock.sh release 8765 neon' EXIT
mem before

say "=== 1. Switch to TP2_ONLY Forge C1 (cold ANE compile ~90s on m6 + m6b) ==="
$S/gate_8765.sh 0 || { say "ABORT: Pi active"; exit 2; }
stop_forge; $D/stop_workers.sh; sleep 2
TP2_PROFILE=${TP2_PROFILE:-0} TP2O_T=16 \
TP2O_M6_MODEL=/Users/anemll/tp2deploy/model64_c1/tp0 \
TP2O_M6B_MODEL=/Users/anemll/tp2/model64_c1/tp1 \
  $DO/start_workers.sh > $O/start_workers.log 2>&1; wrc=$?
grep -v Warning $O/start_workers.log | grep -E 'LOAD|MEM|READY|ready|journal|rank 0|zero-copy' | cut -c1-180
(( wrc == 0 )) || fail "C1 TP2 workers failed (see $O/start_workers.log)"
r1=0; for i in {1..300}; do "${SSH[@]}" 'grep -q "WORKER R1: ready (" ~/tp2/deploy_pf64/logs/worker_r1.log' && { r1=1; break; }; "${SSH[@]}" 'pgrep -f "tp2_worker --rank 1" >/dev/null' || break; sleep 1; done; say "rank 1 ready check: $r1 after ${i} s"
(( r1 )) || fail "rank 1 not ready"
mem workers

say "=== 2. Start Forge C1 + Primary Drafter: Job B LUT4 GPTQ ==="
DB_PKG=$B/drafter/c1_jobB_gptq/dflash2_lut4_gptq_nohead.aimodel
AID_B=$($PY $JR attempt $PY c1_drafter_jobB "$DB_PKG")
start_forge c1_jobB $C/tp2osrv start_tp2_c1.sh 15 "$B/drafter/c1_jobB_gptq"
rc_f=$?
$PY $JR result $PY c1_drafter_jobB $([ $rc_f = 0 ] && echo ok || echo failed) "$AID_B" "$DB_PKG" >/dev/null
(( rc_f == 0 )) || fail "C1 + Job B forge did not come up / connect"
grep -E 'TP2_ONLY|tp2_only|tp2:' $SLOG | head -8 | cut -c1-220

say "=== 3. C1 + Job B GPTQ: Cold 32K prefill + full 320-tok decode (realistic_v1.json 32k 1) ==="
n0=$(wc -l < $SLOG | tr -d ' ')
bench C1_jobB_32k realistic_v1.json 32k 1; rc=$?; (( rc == 9 )) && exit 0; (( rc == 0 )) || fail "C1 32K"
tail -n +$n0 $SLOG | grep -E 'tp2_pf|prefill:|prompt [0-9]+ \(cached|tp2: [0-9]+ cycles|ms/cycle' | cut -c1-220

say "=== 4. C1 + Job B GPTQ: 2K smoke (smoke_2k_v1.json 2k 1,8 -- code + chat) ==="
n1=$(wc -l < $SLOG | tr -d ' ')
bench C1_jobB_2k smoke_2k_v1.json 2k 1,8; rc=$?; (( rc == 9 )) && exit 0; (( rc == 0 )) || say "C1 Job B 2K rc=$rc"
tail -n +$n1 $SLOG | grep -E 'tp2_pf|prefill:|tp2: [0-9]+ cycles|ms/cycle' | cut -c1-220

say "=== 5. C1 + Job B GPTQ: 2K code warm repeat ==="
n2=$(wc -l < $SLOG | tr -d ' ')
bench C1_jobB_2k_warm smoke_2k_v1.json 2k 1; rc=$?; (( rc == 9 )) && exit 0; (( rc == 0 )) || say "C1 Job B 2K warm rc=$rc"
tail -n +$n2 $SLOG | grep -E 'tp2_pf|prefill:|tp2: [0-9]+ cycles|ms/cycle' | cut -c1-220
cp $SLOG $O/server_c1_jobB.log 2>/dev/null

say "=== 6. Swap drafter ONLY -> C1 + Comparison Drafter: Job D LUT4 QAT (workers stay warm!) ==="
stop_forge
DD_PKG=$B/drafter/c1_jobD_qat/dflash2_lut4_gptq_nohead.aimodel
AID_D=$($PY $JR attempt $PY c1_drafter_jobD "$DD_PKG")
start_forge c1_jobD $C/tp2osrv start_tp2_c1.sh 15 "$B/drafter/c1_jobD_qat"
rc_d=$?
$PY $JR result $PY c1_drafter_jobD $([ $rc_d = 0 ] && echo ok || echo failed) "$AID_D" "$DD_PKG" >/dev/null
if (( rc_d == 0 )); then
  n3=$(wc -l < $SLOG | tr -d ' ')
  bench C1_jobD_2k smoke_2k_v1.json 2k 1,8; rc=$?; (( rc == 9 )) && exit 0; (( rc == 0 )) || say "C1 Job D 2K rc=$rc"
  tail -n +$n3 $SLOG | grep -E 'tp2_pf|prefill:|tp2: [0-9]+ cycles|ms/cycle' | cut -c1-220
  n4=$(wc -l < $SLOG | tr -d ' ')
  bench C1_jobD_2k_warm smoke_2k_v1.json 2k 1; rc=$?; (( rc == 9 )) && exit 0; (( rc == 0 )) || say "C1 Job D 2K warm rc=$rc"
  tail -n +$n4 $SLOG | grep -E 'tp2_pf|prefill:|tp2: [0-9]+ cycles|ms/cycle' | cut -c1-220
else
  say "WARNING: C1 + Job D forge failed to start (continuing to restore)"
fi

mem after
say "window 27 done (restoring served build via trap)"
