#!/bin/zsh
# Window 8, 26 Nov 2026: replace the dual replica with the two-Mac TP2 verifier behind forge on 8765 (Anemll: "review,
# replace"). Neon's 3328ab1 shim and workers, pinned in C/tp2srv. Steps:
#   1. baseline benches on the served dual-tree forge (same prompts as step 3);
#   2. stop forge + replica, start the TP2 workers (journaled), start forge from tp2srv/start_tp2.sh;
#   3. the same benches on TP2 (greedy 2K smoke, sampled Pi-like 2K, realistic 32K, long-agent turns 0-2) + memory.
# Bring-up or bench failure -> rollback_tp2.sh. Success leaves TP2 serving with both locks held for my decision.
set -u
S=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/scripts
V=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill
R=${0:A:h}; O=$R/window8; mkdir -p $O
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
SLOG=/Volumes/SSD4TB/anemll-forge-research/coreai_seg_logs/v8_server.log
C=/Users/anemll/Documents/Codex/ios-prefill-20261030
say() { echo "$(date +%T) $*"; }
mem() {
  say "MEM $1: $(sysctl -n vm.swapusage)"
  vm_stat | awk -v ps=16384 '/Pages free/{f=$3} /Pages wired/{w=$4} /occupied by compressor/{c=$5} END{printf "  free %.2f GiB wired %.2f GiB compressor %.2f GiB\n", f*ps/2^30, w*ps/2^30, c*ps/2^30}'
  for pp in $(lsof -nP -t -iTCP:8765 -sTCP:LISTEN | head -1) $(pgrep -f "tp2_worker --rank 0"); do
    echo "  pid $pp $(ps -o comm= -p $pp | xargs basename) rss $(( $(ps -o rss= -p $pp) / 1024 )) MB $(footprint -p $pp 2>/dev/null | grep -i 'phys_footprint:' | head -1)"; done
}
bench() {   # bench <tag> <prompts> <rungs> <tasks> [extra args]
  local tag=$1 pr=$2 rg=$3 tk=$4; shift 4
  $S/gate_8765.sh 0 >/dev/null || { say "Pi active: stop benching"; return 9; }
  (cd $V && $PY bench_tree/tree_bench.py --prompts bench_tree/$pr --rungs $rg --tasks $tk --label $tag --out $O/$tag.json \
    --log $SLOG --idle-s 5 "$@") > $O/$tag.log 2>&1
  local rc=$?; say "$tag rc=$rc"; grep -E 'SUMMARY|tok/s' $O/$tag.log | grep -v BANNER | cut -c1-200; return $rc
}
suite() {   # suite <prefix>
  bench ${1}_smoke smoke_2k_v1.json 2k 1,8 || return $?
  bench ${1}_sampled smoke_2k_v1.json 2k 1,8 --temp 1.0 --think 1 --seed 7 || return $?
  bench ${1}_r32k realistic_v1.json 32k 1 || return $?
  bench ${1}_long long_agent_v1.json long 0,1,2 || return $?
}

$S/gate_8765.sh 5 || { say "ABORT: gate"; exit 2; }
$S/lock.sh acquire 8765 claude "replace dual replica with TP2 (window 8)" || exit 3
$S/lock.sh acquire m6b-ane claude "replace dual replica with TP2 (window 8)" || { $S/lock.sh release 8765 claude; exit 3; }
say "=== 1. baseline on the served dual forge ==="
mem dual
suite dual; rc=$?
if (( rc != 0 )); then say "baseline incomplete (rc=$rc): nothing changed, releasing locks"; $S/lock.sh release m6b-ane claude; $S/lock.sh release 8765 claude; exit 4; fi
c=$(grep -o 'output checksum [0-9a-f]*' $O/dual_smoke.log | awk '{print $3}'); say "dual smoke checksum $c"

say "=== 2. switch: forge + replica down, TP2 workers up, forge from tp2srv ==="
$S/gate_8765.sh 0 || { say "ABORT before switch: Pi active"; $S/lock.sh release m6b-ane claude; $S/lock.sh release 8765 claude; exit 2; }
p=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN | head -1); say "stopping forge pid $p"; kill -TERM $p
for i in {1..60}; do kill -0 $p 2>/dev/null || break; sleep 1; done; sleep 2
$S/replica.sh stop claude
$C/tp2srv/tp2/start_workers.sh > $O/start_workers.log 2>&1; wrc=$?; cat $O/start_workers.log
if (( wrc != 0 )); then say "workers failed: rollback"; $R/rollback_tp2.sh $O; exit 5; fi
mem workers
$PY -c "import subprocess; f=open('$O/tp2_launcher.out','wb'); subprocess.Popen(['./start_tp2.sh'], cwd='$C/tp2srv', stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)"
for i in {1..90}; do lsof -nP -iTCP:8765 -sTCP:LISTEN >/dev/null 2>&1 && break; sleep 2; done
sleep 20; np=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN | head -1); say "TP2 forge pid ${np:-NONE}"
grep -E 'tp2:|Traceback|Error' $SLOG | head -8 | cut -c1-220
if [ -z "$np" ] || ! grep -q 'tp2: connected' $SLOG; then say "TP2 forge bring-up failed: rollback"; cp $SLOG $O/tp2_server_failed.log; $R/rollback_tp2.sh $O; exit 6; fi

say "=== 3. the same benches on TP2 ==="
suite tp2; rc=$?
grep -E '^\[.*\] tp2:|tp2: (WARNING|disconnected)' $SLOG | tail -12 | cut -c1-240
cp $SLOG $O/tp2_server.log
mem tp2_after
if (( rc == 9 )); then say "Pi became active: TP2 keeps serving; benches incomplete"; exit 0; fi
if (( rc != 0 )); then say "TP2 bench failed (rc=$rc): rollback"; $R/rollback_tp2.sh $O; exit 7; fi
say "TP2 serving; locks held for the keep / rollback decision"
