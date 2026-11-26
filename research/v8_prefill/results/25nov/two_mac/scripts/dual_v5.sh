#!/bin/zsh
# Dual-tree fix check (25 Nov 2026): (1) DUAL_DEBUG on the cases that mismatched, (2) DUAL_TEST=same_b invariant
# (outputs must equal the single-Mac checksums), (3) normal dual server left serving.
V=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill
R=$V/results/25nov/two_mac/dual_v5; mkdir -p $R
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
SLOG=/Volumes/SSD4TB/anemll-forge-research/coreai_seg_logs/v8_server.log
SRV=/Users/anemll/Documents/Codex/ios-prefill-20261030/pp2srv
say() { echo "$(date +%T) $*"; }
gate() {   # abort if a request is in flight (a request line after the last completion line) or one ended < QUIET_S ago
  local l=$(grep -E '^\[[0-9:]{8}\] (request:|prompt [0-9]+ \(cached)' $SLOG | tail -1)
  [[ "$l" == *request:* ]] && { say "ABORT: request in flight: ${l:0:90}"; exit 2; }
  local t=${l:1:8} age=999999; [ -n "$t" ] && age=$(( $(date +%s) - $(date -j -f "%H:%M:%S" "$t" +%s) ))
  say "gate: nothing in flight, last completion ${age}s ago"; [ "$age" -lt ${QUIET_S:-20} ] && { say "ABORT: too recent"; exit 2; }
}
stop_forge() {
  local p=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN 2>/dev/null | head -1)
  [ -n "$p" ] && { say "stopping pid $p"; kill -TERM $p; for i in {1..60}; do kill -0 $p 2>/dev/null || break; sleep 1; done; }
  sleep 2
}
wait_listen() { for i in {1..120}; do lsof -nP -iTCP:8765 -sTCP:LISTEN >/dev/null 2>&1 && { say "listening"; return 0; }; sleep 2; done; say "NOT LISTENING"; return 1; }
tb() { cd $V && $PY bench_tree/tree_bench.py --log $SLOG --idle-s 5 "$@"; }
start_dual() { cd $SRV && env "$@" nohup ./start_dual.sh > $R/launcher_$(date +%H%M%S).out 2>&1 & wait_listen; }
gate; stop_forge; say "phase 1: same_b + debug (split give path)"; start_dual DUAL_TEST=same_b DUAL_DEBUG=1
tb --prompts bench_tree/smoke_2k_v1.json --rungs 2k --tasks 1,8 --label p1_smoke --out $R/p1_smoke.json > $R/p1_smoke.log 2>&1; grep SUMMARY $R/p1_smoke.log
cp $SLOG $R/p1_server.log
QUIET_S=0 gate; stop_forge; say "phase 2: dual v5, debug off, diverse set"; start_dual DUAL_DEBUG=0
L=dual
tb --prompts bench_tree/smoke_2k_v1.json --rungs 2k --tasks 1,8 --label ${L}_smoke --out $R/${L}_smoke.json > $R/${L}_smoke.log 2>&1; grep SUMMARY $R/${L}_smoke.log
tb --prompts bench_tree/realistic_v1.json --rungs 2k --tasks 0,3,6 --label ${L}_r2k --out $R/${L}_r2k.json > $R/${L}_r2k.log 2>&1; grep SUMMARY $R/${L}_r2k.log
tb --prompts bench_tree/realistic_v1.json --rungs 8k --tasks 0,3,6 --label ${L}_r8k --out $R/${L}_r8k.json > $R/${L}_r8k.log 2>&1; grep SUMMARY $R/${L}_r8k.log
tb --prompts bench_tree/u1_code_agent.json --rungs code,agent --tasks 0,1,2 --label ${L}_u1 --out $R/${L}_u1.json > $R/${L}_u1.log 2>&1; grep SUMMARY $R/${L}_u1.log
tb --prompts bench_tree/long_agent_v1.json --rungs long --tasks 0,1,2 --label ${L}_long --out $R/${L}_long.json > $R/${L}_long.log 2>&1; grep SUMMARY $R/${L}_long.log
tb --prompts bench_tree/realistic_v1.json --rungs 2k --tasks 0,3,6 --temp 1.0 --think 1 --seed 1000 --label ${L}_s2k --out $R/${L}_s2k.json > $R/${L}_s2k.log 2>&1; grep SUMMARY $R/${L}_s2k.log
tb --prompts bench_tree/u1_code_agent.json --rungs code,agent --tasks 0,1 --temp 1.0 --think 1 --seed 1000 --label ${L}_su1 --out $R/${L}_su1.json > $R/${L}_su1.log 2>&1; grep SUMMARY $R/${L}_su1.log
cp $SLOG $R/dual_server.log
say "done; dual server left serving"
