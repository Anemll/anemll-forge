#!/bin/zsh
# Window 10, 26 Nov 2026: live test of Option B (Neon's ac183d5, pinned in C/tp2osrv + my drop-path fix): forge in
# TP2_ONLY mode (no single-Mac target, no V8 prefill), prefill at T=64 and decode at T=8 on the two-Mac TP2 workers.
# Same benches as window 9b (A + B), then the current served TP2 build (tp2srv) is restored and smoked.
# Any failure -> straight to the restore.
set -u
S=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/scripts
V=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill
R=${0:A:h}; O=$R/window10; mkdir -p $O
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

$S/gate_8765.sh 5 || { say "ABORT: gate"; exit 2; }
$S/lock.sh acquire 8765 claude "Option B TP2_ONLY live test (window 10)" || exit 3
$S/lock.sh status | grep -q '^m6b-ane: HELD by claude |' || $S/lock.sh acquire m6b-ane claude "Option B TP2_ONLY live test (window 10)" || { $S/lock.sh release 8765 claude; exit 3; }
trap '$S/lock.sh release m6b-ane claude; $S/lock.sh release 8765 claude' EXIT
mem before

say "=== 1. switch to TP2_ONLY (Option B) ==="
$S/gate_8765.sh 0 || { say "ABORT: Pi active"; exit 2; }
stop_forge; $D/stop_workers.sh
$DO/start_workers.sh > $O/start_workers.log 2>&1; wrc=$?
grep -v Warning $O/start_workers.log | grep -E 'LOAD|MEM|READY|ready|journal|rank 0' | cut -c1-170
(( wrc == 0 )) || fail "Option B workers"
sleep 3; "${SSH[@]}" 'grep -q "WORKER R1: ready (pf64=1)" ~/tp2/deploy_pf64/logs/worker_r1.log' || fail "rank 1 not ready with pf64=1: $("${SSH[@]}" 'tail -2 ~/tp2/deploy_pf64/logs/worker_r1.log')"
grep -q 'pf64=1' $DO/logs/worker_r0.log || fail "rank 0 without pf64"
mem workers
start_forge tp2only $C/tp2osrv start_tp2_only.sh || fail "TP2_ONLY forge did not come up / connect"
grep -E 'TP2_ONLY|tp2_only|tp2:' $SLOG | head -6 | cut -c1-200

say "=== 2. benches (as window 9b) ==="
bench T_smoke smoke_2k_v1.json 2k 1,8 || fail "smoke"
tp2_used || fail "smoke without TP2 cycles: $(last_tp2 2)"; last_tp2 2
bench T_sampled smoke_2k_v1.json 2k 1,8 --temp 1.0 --think 1 --seed 7; rc=$?; (( rc == 9 )) && { restore; exit 0; }; (( rc == 0 )) || fail "sampled"
bench T_long long_agent_v1.json long 0,1,2; rc=$?; (( rc == 9 )) && { restore; exit 0; }; (( rc == 0 )) || fail "long 0-2"
$S/gate_8765.sh 0 >/dev/null && $PY - > $O/T_short_feed.log 2>&1 <<'PYEOF'
import json, time, urllib.request
def chat(msgs, n):
    body = {"model": "qwen38-27b-ane-tp2", "messages": msgs, "max_tokens": n, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    t = time.time()
    r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8765/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"}), timeout=300)
    j = json.load(r); return j["choices"][0]["message"]["content"], time.time() - t, j.get("usage")
m = [{"role": "system", "content": "You are a concise coding assistant."},
     {"role": "user", "content": "Write a Python function that reverses a string, then explain it in two sentences."}]
for q in ["Now make it handle None input.", "Add a one-line docstring.", None]:
    a, dt, u = chat(m, 160); print(f"--- {dt:.1f}s {u}\n{a}\n", flush=True)
    if q: m += [{"role": "assistant", "content": a}, {"role": "user", "content": q}]
PYEOF
say "short-feed chat rc=$?"; grep -E '^---' $O/T_short_feed.log
bench T_cold realistic_v1.json 8k,32k,64k 1; rc=$?; (( rc == 9 )) && { restore; exit 0; }; (( rc == 0 )) || fail "cold 8K/32K/64K"
bench T_long7 long_agent_v1.json long 0,1,2,3,4,5,6; rc=$?; (( rc == 9 )) && { restore; exit 0; }; (( rc == 0 )) || fail "long 0-6"
grep -oE 'prompt [0-9]+ \(cached [0-9]+, prefill [0-9]+ in [0-9.]+s' $SLOG | tail -14
grep -E 'tp2: [0-9]+ cycles' $SLOG | awk '{print}' | tail -4 | cut -c1-200
mem after
restore
say "window 10 done"
