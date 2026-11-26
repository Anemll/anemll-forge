#!/bin/zsh
# Window 13, 26 Nov 2026 (loop): Neon's 79678d3 (full-ANE T128 prefill FFN, 0K GPU FFN in prefill; FP16-rate attn_pv8d),
# packages model64_sa_4k_pf128 (exported on m6b by ~/tp2/export_pf128/run.sh), TP2_PROFILE=1 on both ranks in TP2_ONLY mode; one cold 32K prefill, then restore.
# Was window 10: live test of Option B (Neon's ac183d5, pinned in C/tp2osrv + my drop-path fix): forge in
# TP2_ONLY mode (no single-Mac target, no V8 prefill), prefill at T=64 and decode at T=8 on the two-Mac TP2 workers.
# Same benches as window 9b (A + B), then the current served TP2 build (tp2srv) is restored and smoked.
# Any failure -> straight to the restore.
set -u
S=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/scripts
V=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill
R=${0:A:h}; O=$R/window13; mkdir -p $O
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
SLOG=/Volumes/SSD4TB/anemll-forge-research/coreai_seg_logs/v8_server.log
C=/Users/anemll/Documents/Codex/ios-prefill-20261030; D=$C/tp2srv/tp2; DO=$C/tp2osrv/tp2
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
start_forge() {   # start_forge <tag> <dir> <launcher>
  $PY -c "import subprocess; f=open('$O/launcher_$1.out','wb'); subprocess.Popen(['./$3'], cwd='$2', stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)"
  for i in {1..120}; do lsof -nP -iTCP:8765 -sTCP:LISTEN >/dev/null 2>&1 && break; sleep 2; done; sleep 15
  local np=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN | head -1); say "forge pid ${np:-NONE} ($1)"; [ -n "$np" ] && grep -qE 'tp2: connected|tp2: BANNER.*connected=True' $SLOG; }
last_tp2() { grep -E 'tp2: [0-9]+ cycles' $SLOG | tail -${1:-1} | cut -c1-200; }
tp2_used() { grep -E 'tp2: [0-9]+ cycles' $SLOG | tail -3 | grep -qE '\(([1-9][0-9]*) tp2'; }
bench() {
  local tag=$1 pr=$2 rg=$3 tk=$4; shift 4
  $S/gate_8765.sh 0 >/dev/null || { say "Pi active: stop"; return 9; }
  (cd $V && $PY bench_tree/tree_bench.py --prompts bench_tree/$pr --rungs $rg --tasks $tk --label $tag --out $O/$tag.json \
    --log $SLOG --idle-s 5 "$@") > $O/$tag.log 2>&1
  local rc=$?; say "$tag rc=$rc"; grep -E 'tok/s' $O/$tag.log | grep -v BANNER | cut -c1-200; return $rc
}
restore() {
  say "=== restore: the served TP2 build (tp2srv) ==="
  cp $SLOG $O/server_tp2only.log 2>/dev/null
  stop_forge; $DO/stop_workers.sh; $D/stop_workers.sh >/dev/null 2>&1
  $D/start_workers.sh > $O/start_workers_restore.log 2>&1 || { say "served workers failed: rollback to dual"; $R/rollback_tp2.sh $O; return 1; }
  start_forge served $C/tp2srv start_tp2.sh || { say "served forge failed: rollback to dual"; $R/rollback_tp2.sh $O; return 1; }
  if $S/gate_8765.sh 0 >/dev/null; then
    (cd $V && $PY bench_tree/tree_bench.py --prompts bench_tree/smoke_2k_v1.json --rungs 2k --tasks 1,8 --label restore_smoke \
      --out $O/restore_smoke.json --log $SLOG --idle-s 5) > $O/restore_smoke.log 2>&1
    c=$(grep -o 'output checksum [0-9a-f]*' $O/restore_smoke.log | awk '{print $3}')
    [ "$c" = 56bff81f2fcd1d89 ] && say "restore smoke PASS ($c)" || say "restore smoke: checksum ${c:-none} (served build reference 56bff81f2fcd1d89)"
    last_tp2 1
  fi
  mem restored
}
fail() { say "FAILED: $*"; restore; exit 5; }

$S/gate_8765.sh ${GATE_MIN:-5} || { say "ABORT: gate"; exit 2; }
$S/lock.sh acquire 8765 claude "Option B TP2_ONLY live test (window 13)" || exit 3
$S/lock.sh status | grep -q '^m6b-ane: HELD by claude |' || $S/lock.sh acquire m6b-ane claude "Option B TP2_ONLY live test (window 13)" || { $S/lock.sh release 8765 claude; exit 3; }
trap '$S/lock.sh release m6b-ane claude; $S/lock.sh release 8765 claude' EXIT
mem before

say "=== 1. switch to TP2_ONLY (Option B) ==="
$S/gate_8765.sh 0 || { say "ABORT: Pi active"; exit 2; }
stop_forge; $D/stop_workers.sh
TP2_PROFILE=1 TP2O_M6_MODEL=/Users/anemll/tp2deploy/tp0_pf128 TP2O_M6B_MODEL=/Users/anemll/tp2/model64_sa_4k_pf128/tp1 $DO/start_workers.sh > $O/start_workers.log 2>&1; wrc=$?
grep -v Warning $O/start_workers.log | grep -E 'LOAD|MEM|READY|ready|journal|rank 0' | cut -c1-170
(( wrc == 0 )) || fail "Option B workers"
r1=0; for i in {1..120}; do "${SSH[@]}" 'grep -q "WORKER R1: ready (pf64=1" ~/tp2/deploy_pf64/logs/worker_r1.log' && { r1=1; break; }; sleep 1; done; say "rank 1 ready check: $r1 after ${i} s"
(( r1 )) || fail "rank 1 not ready with pf64=1: $("${SSH[@]}" 'tail -2 ~/tp2/deploy_pf64/logs/worker_r1.log')"
grep -q 'pf64=1' $DO/logs/worker_r0.log || fail "rank 0 without pf64"
mem workers
start_forge tp2only $C/tp2osrv start_tp2_only.sh || fail "TP2_ONLY forge did not come up / connect"
grep -E 'TP2_ONLY|tp2_only|tp2:' $SLOG | head -6 | cut -c1-200

say "=== 2. prefill only (Anemll): one cold 32K, max_tokens 1, TP2_PROFILE=1 ==="
grep -E 'pf128|PF128|fast_c|topk_rdma|async_cm|BANNER' $SLOG | head -4 | cut -c1-230
n0=$(wc -l < $SLOG | tr -d ' ')
bench W_32k realistic_v1.json 32k 1 --max-tokens 1; rc=$?; (( rc == 9 )) && { restore; exit 0; }; (( rc == 0 )) || fail "32K"
tail -n +$n0 $SLOG | grep -E 'tp2_pf|prefill:|prompt [0-9]+ \(cached|tp2: [0-9]+ cycles' | cut -c1-200
grep -E 'PROF' $DO/logs/worker_r0.log > $O/prof_r0.log; "${SSH[@]}" 'grep -E PROF ~/tp2/deploy_pf64/logs/worker_r1.log' > $O/prof_r1.log
say "profile lines: r0 $(wc -l < $O/prof_r0.log | tr -d ' '), r1 $(wc -l < $O/prof_r1.log | tr -d ' ')"; head -3 $O/prof_r0.log | cut -c1-230; tail -3 $O/prof_r0.log | cut -c1-230; tail -3 $O/prof_r1.log | cut -c1-230
mem after
restore
say "window 13 done"
