#!/bin/zsh
# Roll the served forge on 8765 back from TP2 (tp2srv) to the dual-tree server (pp2srv/start_dual.sh + replica),
# 26 Nov 2026. Needs the 8765 and m6b-ane locks held by claude (taken here if free). Refuses while a request is in flight.
set -u
S=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/scripts
V=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill
R=${0:A:h}; O=${1:-$R/window8}; mkdir -p $O
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
SLOG=/Volumes/SSD4TB/anemll-forge-research/coreai_seg_logs/v8_server.log
C=/Users/anemll/Documents/Codex/ios-prefill-20261030
say() { echo "$(date +%T) rollback: $*"; }
for l in 8765 m6b-ane; do $S/lock.sh status | grep -q "^$l: HELD by claude |" || $S/lock.sh acquire $l claude "rollback TP2 -> dual" || exit 3; done
$S/gate_8765.sh 0 >/dev/null || { say "request in flight on 8765: not stopping forge"; exit 2; }
p=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN | head -1)
[ -n "$p" ] && { say "stopping forge pid $p"; kill -TERM $p; for i in {1..60}; do kill -0 $p 2>/dev/null || break; sleep 1; done; }
$C/tp2srv/tp2/stop_workers.sh
$PY -c "import subprocess; f=open('$O/rollback_launcher.out','wb'); subprocess.Popen(['./start_dual.sh'], cwd='$C/pp2srv', stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)"
for i in {1..90}; do lsof -nP -iTCP:8765 -sTCP:LISTEN >/dev/null 2>&1 && break; sleep 2; done
sleep 20; np=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN | head -1); say "dual forge pid ${np:-NONE}"
$S/replica.sh start claude
if $S/gate_8765.sh 0 >/dev/null; then
  (cd $V && $PY bench_tree/tree_bench.py --prompts bench_tree/smoke_2k_v1.json --rungs 2k --tasks 1,8 --label rollback_smoke \
    --out $O/rollback_smoke.json --log $SLOG --idle-s 5) > $O/rollback_smoke.log 2>&1
  c=$(grep -o 'output checksum [0-9a-f]*' $O/rollback_smoke.log | awk '{print $3}')
  [ "$c" = 291cfc5007e94fe6 ] && say "smoke PASS ($c)" || say "smoke FAIL (${c:-none})"
fi
$S/lock.sh release m6b-ane claude; $S/lock.sh release 8765 claude
