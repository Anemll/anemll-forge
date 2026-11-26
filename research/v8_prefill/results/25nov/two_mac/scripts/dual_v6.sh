#!/bin/zsh
V=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill
R=$V/results/25nov/two_mac/dual_v6; mkdir -p $R
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
SLOG=/Volumes/SSD4TB/anemll-forge-research/coreai_seg_logs/v8_server.log
SRV=/Users/anemll/Documents/Codex/ios-prefill-20261030/pp2srv
say() { echo "$(date +%T) $*"; }
gate() { local l=$(grep -E '^\[[0-9:]{8}\] (request:|prompt [0-9]+ \(cached)' $SLOG | tail -1); [[ "$l" == *request:* ]] && { say "ABORT: request in flight"; exit 2; }; say "gate ok"; }
stop_forge() { local p=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN 2>/dev/null | head -1); [ -n "$p" ] && { say "stopping pid $p"; kill -TERM $p; for i in {1..60}; do kill -0 $p 2>/dev/null || break; sleep 1; done; }; sleep 2; }
wait_listen() { for i in {1..120}; do lsof -nP -iTCP:8765 -sTCP:LISTEN >/dev/null 2>&1 && { say "listening"; return 0; }; sleep 2; done; say "NOT LISTENING"; return 1; }
tb() { cd $V && $PY bench_tree/tree_bench.py --log $SLOG --idle-s 5 "$@"; }
gate; stop_forge; say "v6: dual (forced-think hook)"; cd $SRV && nohup ./start_dual.sh > $R/launcher.out 2>&1 & wait_listen
tb --prompts bench_tree/u1_code_agent.json --rungs code,agent --tasks 0,1 --temp 1.0 --think 1 --seed 1000 --label dual_su1 --out $R/dual_su1.json > $R/dual_su1.log 2>&1; grep SUMMARY $R/dual_su1.log
cp $SLOG $R/dual_server.log
say "done; dual server left serving"
