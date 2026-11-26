#!/bin/zsh
# Dual-branch tree, diverse content (25 Nov 2026): dual v2, then single-Mac, then dual again (left serving).
V=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill
R=$V/results/25nov/two_mac/dual_div; mkdir -p $R
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
SLOG=/Volumes/SSD4TB/anemll-forge-research/coreai_seg_logs/v8_server.log
SRV=/Users/anemll/Documents/Codex/ios-prefill-20261030/pp2srv
say() { echo "$(date +%T) $*"; }
gate() { local est=$(lsof -nP -iTCP:8765 -sTCP:ESTABLISHED 2>/dev/null | grep -vc COMMAND); say "gate: $est established"; [ "$est" -gt 0 ] && { say "ABORT: client connected"; exit 2; }; }
stop_forge() {
  local p=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN 2>/dev/null | head -1)
  [ -n "$p" ] && { say "stopping pid $p"; kill -TERM $p; for i in {1..60}; do kill -0 $p 2>/dev/null || break; sleep 1; done; }
  sleep 2
}
wait_listen() { for i in {1..120}; do lsof -nP -iTCP:8765 -sTCP:LISTEN >/dev/null 2>&1 && { say "listening"; return 0; }; sleep 2; done; say "NOT LISTENING"; return 1; }
tb() { $PY bench_tree/tree_bench.py --log $SLOG --idle-s 5 "$@"; }
benches() {   # $1 label
  cd $V
  tb --prompts bench_tree/smoke_2k_v1.json --rungs 2k --tasks 1,8 --label $1_smoke --out $R/$1_smoke.json > $R/$1_smoke.log 2>&1; grep SUMMARY $R/$1_smoke.log
  tb --prompts bench_tree/realistic_v1.json --rungs 2k --tasks 0,3,6 --label $1_r2k --out $R/$1_r2k.json > $R/$1_r2k.log 2>&1; grep SUMMARY $R/$1_r2k.log
  tb --prompts bench_tree/realistic_v1.json --rungs 8k --tasks 0,3,6 --label $1_r8k --out $R/$1_r8k.json > $R/$1_r8k.log 2>&1; grep SUMMARY $R/$1_r8k.log
  tb --prompts bench_tree/u1_code_agent.json --rungs code,agent --tasks 0,1,2 --label $1_u1 --out $R/$1_u1.json > $R/$1_u1.log 2>&1; grep SUMMARY $R/$1_u1.log
  tb --prompts bench_tree/long_agent_v1.json --rungs long --tasks 0,1,2 --label $1_long --out $R/$1_long.json > $R/$1_long.log 2>&1; grep SUMMARY $R/$1_long.log
  tb --prompts bench_tree/realistic_v1.json --rungs 2k --tasks 0,3,6 --temp 1.0 --think 1 --seed 1000 --label $1_s2k --out $R/$1_s2k.json > $R/$1_s2k.log 2>&1; grep SUMMARY $R/$1_s2k.log
  tb --prompts bench_tree/u1_code_agent.json --rungs code,agent --tasks 0,1 --temp 1.0 --think 1 --seed 1000 --label $1_su1 --out $R/$1_su1.json > $R/$1_su1.log 2>&1; grep SUMMARY $R/$1_su1.log
  cp $SLOG $R/$1_server.log
}
start_dual() { cd $SRV && nohup ./start_dual.sh > $R/$1_launcher.out 2>&1 & wait_listen; }
start_single() { cd $V/pipe && env BUILD=/Volumes/SSD4TB/anemll-forge-research/v8_dec8ts_sa GM=/Volumes/SSD4TB/anemll-forge-research/v8_dec8ts_sa_w/manifest_best.json V8_SRV_DYLIB=libgpu_v8_f8q_uwlr.dylib DEC_DYLIB=libdec_gpu_tree_uw.dylib nohup ./v8_server_dec8_qk.sh > $R/single_launcher.out 2>&1 & wait_listen; }
gate; stop_forge; say "dual v2"; start_dual dual; benches dual
gate; stop_forge; say "single"; start_single; benches single
gate; stop_forge; say "dual (left serving)"; start_dual dual_final
say "window done; dual server left serving"
