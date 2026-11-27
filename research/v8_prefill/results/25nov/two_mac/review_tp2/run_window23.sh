#!/bin/zsh
# Window 23, 26 Nov 2026 (Neon): Full 64L TP2_ONLY 32K prefill >= 1,100 tok/s + Decode >= 100 tok/s + Dynamic T=8/T=16:
#   - Prefill: PF4096 (NP8=8, D=4 / NP8=7, D=3) + zero-copy mmap token-ID emb gather + zero-copy taps
#   - Decode:  Dynamic T=8 / T=16 per-cycle (T=8 on confident chain, T=16 on branching tree / >7 lookup),
#              TP2_DRAFT_GAP_MS=0, dec_attn ck=2048 at >4K, fused 1-barrier Kronecker H32xH32
#   - ALWAYS restores served build C/tp2srv + verifies 30s liveness + smoke checksum 56bff81f2fcd1d89!
set -u
S=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/scripts
V=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill
R=${0:A:h}; O=$R/window23; mkdir -p $O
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
start_forge() {
  local tag=$1 dir=$2 launcher=$3 ws=${4:-30}
  $PY -c "import subprocess; f=open('$O/launcher_$tag.out','wb'); subprocess.Popen(['./$launcher'], cwd='$dir', stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)"
  for i in {1..120}; do lsof -nP -iTCP:8765 -sTCP:LISTEN >/dev/null 2>&1 && break; sleep 2; done; sleep $ws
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
  cp $SLOG $O/server_tp2only.log 2>/dev/null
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
$S/lock.sh acquire 8765 neon "TP2_ONLY 64L PF4096 + emb_ids + dyn T=8/T=16 (window 23)" || exit 3
$S/lock.sh acquire m6b-ane neon "TP2_ONLY 64L PF4096 + dyn T=8/T=16 (window 23)" || { $S/lock.sh release 8765 neon; exit 3; }
trap 'restore; $S/lock.sh release m6b-ane neon; $S/lock.sh release 8765 neon' EXIT
mem before

say "=== 1. switch to TP2_ONLY (window 23: model64_pf2048, PF4096 + emb_ids + dyn T=8/T=16) ==="
$S/gate_8765.sh 0 || { say "ABORT: Pi active"; exit 2; }
stop_forge; $D/stop_workers.sh
TP2_PROFILE=1 TP2O_T=${TP2O_T:-16} TP2O_M6_MODEL=/Users/anemll/tp2deploy/model64_pf2048/tp0 TP2O_M6B_MODEL=/Users/anemll/tp2/model64_pf2048/tp1 \
  $DO/start_workers.sh > $O/start_workers.log 2>&1; wrc=$?
grep -v Warning $O/start_workers.log | grep -E 'LOAD|MEM|READY|ready|journal|rank 0|zero-copy' | cut -c1-180
(( wrc == 0 )) || fail "Option B workers"
r1=0; for i in {1..240}; do "${SSH[@]}" 'grep -q "WORKER R1: ready (" ~/tp2/deploy_pf64/logs/worker_r1.log' && { r1=1; break; }; sleep 1; done; say "rank 1 ready check: $r1 after ${i} s"
(( r1 )) || fail "rank 1 not ready"
mem workers
start_forge tp2only $C/tp2osrv start_tp2_only.sh 15 || fail "TP2_ONLY forge did not come up / connect"
grep -E 'TP2_ONLY|tp2_only|tp2:' $SLOG | head -8 | cut -c1-220

say "=== 2. Cold 32K prefill + full 320-tok decode (realistic_v1.json 32k 1, TP2_PROFILE=1) ==="
n0=$(wc -l < $SLOG | tr -d ' ')
bench W_32k realistic_v1.json 32k 1; rc=$?; (( rc == 9 )) && exit 0; (( rc == 0 )) || fail "32K"
tail -n +$n0 $SLOG | grep -E 'tp2_pf|prefill:|prompt [0-9]+ \(cached|tp2: [0-9]+ cycles' | cut -c1-220
grep -E 'PROF' $DO/logs/worker_r0.log > $O/prof_r0.log; "${SSH[@]}" 'grep -E PROF ~/tp2/deploy_pf64/logs/worker_r1.log' > $O/prof_r1.log
say "profile lines: r0 $(wc -l < $O/prof_r0.log | tr -d ' '), r1 $(wc -l < $O/prof_r1.log | tr -d ' ')"
cat $O/prof_r0.log | head -14 | cut -c1-230; echo "--- R1 ---"; cat $O/prof_r1.log | head -14 | cut -c1-230

say "=== 3. 2K smoke (smoke_2k_v1.json 2k 1,8) — testing Dynamic T=8 (code) & Dynamic T=16 (chat)! ==="
n1=$(wc -l < $SLOG | tr -d ' ')
bench W_2k smoke_2k_v1.json 2k 1,8; rc=$?; (( rc == 9 )) && exit 0; (( rc == 0 )) || say "2K smoke rc=$rc"
tail -n +$n1 $SLOG | grep -E 'tp2_pf|prefill:|tp2: [0-9]+ cycles' | cut -c1-220
mem after
say "window 23 done (restoring served build via trap)"
