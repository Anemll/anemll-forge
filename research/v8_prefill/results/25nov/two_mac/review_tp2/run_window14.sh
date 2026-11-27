#!/bin/zsh
# Window 14, 26 Nov 2026 (Neon): commit 876aa9e
#   - Single-fused T=64 ANE FFN with per-layer hybrid split (GDN=7K+1K / 8K+1K, Attn=8K+0K / 9K+0K)
#   - 8-slot lock-free ring AneWorker + interleaved 4-stream T=64 runPrefill256 (0 bubbles)
#   - Native 48-TG matmul2d(half P*VS*4096, int8 V8) + TK=2048 FlashAttention + on-chip ytg LR + skip unused h16
#   - Full 64L t8,pf64 packages: model64_hyb/tp0 (m6 internal) + model64_hyb/tp1 (m6b)
#   - Tests: (1) cold 32K prefill (realistic_v1.json 32k 1, full 320-tok decode to verify exact checksum 1681b92d273f64ad!)
#            (2) cold 2K smoke (smoke_2k_v1.json 2k 1,8 to verify 56bff81f2fcd1d89!)
#   - ALWAYS restores served build C/tp2srv + verifies 30s liveness + smoke checksum 56bff81f2fcd1d89!
set -u
S=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/scripts
V=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill
R=${0:A:h}; O=$R/window14; mkdir -p $O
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
start_forge() {   # start_forge <tag> <dir> <launcher> <wait_s>
  local tag=$1 dir=$2 launcher=$3 ws=${4:-30}
  $PY -c "import subprocess; f=open('$O/launcher_$tag.out','wb'); subprocess.Popen(['./$launcher'], cwd='$dir', stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)"
  for i in {1..120}; do lsof -nP -iTCP:8765 -sTCP:LISTEN >/dev/null 2>&1 && break; sleep 2; done; sleep $ws
  local np=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN | head -1); say "forge pid ${np:-NONE} ($tag, verified ${ws}s)"; [ -n "$np" ] && grep -qE 'tp2: connected|tp2: BANNER.*connected=True' $SLOG; }
last_tp2() { grep -E 'tp2: [0-9]+ cycles' $SLOG | tail -${1:-1} | cut -c1-200; }
bench() {
  local tag=$1 pr=$2 rg=$3 tk=$4; shift 4
  $S/gate_8765.sh 0 >/dev/null || { say "Pi active: stop"; return 9; }
  (cd $V && $PY bench_tree/tree_bench.py --prompts bench_tree/$pr --rungs $rg --tasks $tk --label $tag --out $O/$tag.json \
    --log $SLOG --idle-s 5 "$@") > $O/$tag.log 2>&1
  local rc=$?; say "$tag rc=$rc"; grep -E 'tok/s|checksum' $O/$tag.log | grep -v BANNER | cut -c1-200; return $rc
}
restore() {
  say "=== restore: the served TP2 build (tp2srv) ==="
  cp $SLOG $O/server_tp2only.log 2>/dev/null
  stop_forge; $DO/stop_workers.sh; $D/stop_workers.sh >/dev/null 2>&1
  $D/start_workers.sh > $O/start_workers_restore.log 2>&1 || { say "served workers failed: rollback to dual"; $R/rollback_tp2.sh $O; return 1; }
  start_forge served $C/tp2srv start_tp2.sh 30 || { say "served forge failed: rollback to dual"; $R/rollback_tp2.sh $O; return 1; }
  if $S/gate_8765.sh 0 >/dev/null; then
    (cd $V && $PY bench_tree/tree_bench.py --prompts bench_tree/smoke_2k_v1.json --rungs 2k --tasks 1,8 --label restore_smoke \
      --out $O/restore_smoke.json --log $SLOG --idle-s 5) > $O/restore_smoke.log 2>&1
    c=$(grep -o 'output checksum [0-9a-f]*' $O/restore_smoke.log | awk '{print $3}')
    [ "$c" = 56bff81f2fcd1d89 ] && say "restore smoke PASS ($c)" || say "restore smoke: checksum ${c:-none} (expected 56bff81f2fcd1d89)"
    last_tp2 1
  fi
  mem restored
}
fail() { say "FAILED: $*"; exit 5; }

$S/gate_8765.sh ${GATE_MIN:-5} || { say "ABORT: gate"; exit 2; }
$S/lock.sh acquire 8765 neon "TP2_ONLY 64L hybrid prefill live test (window 14, 876aa9e)" || exit 3
$S/lock.sh acquire m6b-ane neon "TP2_ONLY 64L hybrid prefill live test (window 14, 876aa9e)" || { $S/lock.sh release 8765 neon; exit 3; }
trap 'restore; $S/lock.sh release m6b-ane neon; $S/lock.sh release 8765 neon' EXIT
mem before

say "=== 1. switch to TP2_ONLY (876aa9e, model64_hyb: GDN=7K+1K/8K+1K, Attn=8K+0K/9K+0K, TK=2048) ==="
$S/gate_8765.sh 0 || { say "ABORT: Pi active"; exit 2; }
stop_forge; $D/stop_workers.sh
TP2_PROFILE=1 TP2O_M6_MODEL=/Users/anemll/tp2deploy/model64_hyb/tp0 TP2O_M6B_MODEL=/Users/anemll/tp2/model64_hyb/tp1 \
  $DO/start_workers.sh > $O/start_workers.log 2>&1; wrc=$?
grep -v Warning $O/start_workers.log | grep -E 'LOAD|MEM|READY|ready|journal|rank 0' | cut -c1-170
(( wrc == 0 )) || fail "Option B workers"
r1=0; for i in {1..120}; do "${SSH[@]}" 'grep -q "WORKER R1: ready (pf64=1" ~/tp2/deploy_pf64/logs/worker_r1.log' && { r1=1; break; }; sleep 1; done; say "rank 1 ready check: $r1 after ${i} s"
(( r1 )) || fail "rank 1 not ready with pf64=1: $("${SSH[@]}" 'tail -2 ~/tp2/deploy_pf64/logs/worker_r1.log')"
grep -q 'pf64=1' $DO/logs/worker_r0.log || fail "rank 0 without pf64"
mem workers
start_forge tp2only $C/tp2osrv start_tp2_only.sh 15 || fail "TP2_ONLY forge did not come up / connect"
grep -E 'TP2_ONLY|tp2_only|tp2:' $SLOG | head -6 | cut -c1-200

say "=== 2. Cold 32K prefill + full 320-tok decode parity (realistic_v1.json 32k 1, TP2_PROFILE=1) ==="
grep -E 'pf256|PF256|fast_c|topk_rdma|async_cm|BANNER' $SLOG | head -4 | cut -c1-230
n0=$(wc -l < $SLOG | tr -d ' ')
bench W_32k realistic_v1.json 32k 1; rc=$?; (( rc == 9 )) && exit 0; (( rc == 0 )) || fail "32K"
tail -n +$n0 $SLOG | grep -E 'tp2_pf|prefill:|prompt [0-9]+ \(cached|tp2: [0-9]+ cycles' | cut -c1-200
grep -E 'PROF' $DO/logs/worker_r0.log > $O/prof_r0.log; "${SSH[@]}" 'grep -E PROF ~/tp2/deploy_pf64/logs/worker_r1.log' > $O/prof_r1.log
say "profile lines: r0 $(wc -l < $O/prof_r0.log | tr -d ' '), r1 $(wc -l < $O/prof_r1.log | tr -d ' ')"
head -3 $O/prof_r0.log | cut -c1-230; tail -3 $O/prof_r0.log | cut -c1-230; tail -3 $O/prof_r1.log | cut -c1-230

say "=== 3. 2K smoke checksum check (smoke_2k_v1.json 2k 1,8) ==="
bench W_2k smoke_2k_v1.json 2k 1,8; rc=$?; (( rc == 9 )) && exit 0; (( rc == 0 )) || say "2K smoke rc=$rc"
mem after
say "window 14 done (restoring served build via trap)"
