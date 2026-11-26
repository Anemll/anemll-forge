#!/bin/zsh
# PP2 end-to-end window (25 Nov 2026): fresh PP2 server vs fresh served single-Mac server, same requests.
V=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill
R=$V/results/25nov/two_mac/e2e_fix; mkdir -p $R
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
SRV=/private/tmp/claude-501/-Users-anemll-SourceRelease-GITHUB-ML-playground-anemll-forge/e4e29b3c-8360-4ddd-8f48-0762d3ef8250/scratchpad/pp2srv
SLOG=/Volumes/SSD4TB/anemll-forge-research/coreai_seg_logs/v8_server.log
say() { echo "$(date +%T) $*"; }
stop_forge() {
  local p=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN 2>/dev/null | head -1)
  [ -n "$p" ] && { say "stopping pid $p"; kill -TERM $p; for i in {1..60}; do kill -0 $p 2>/dev/null || break; sleep 1; done; }
  sleep 2
}
wait_listen() { for i in {1..120}; do lsof -nP -iTCP:8765 -sTCP:LISTEN >/dev/null 2>&1 && { say "listening"; return 0; }; sleep 2; done; say "NOT LISTENING"; return 1; }
benches() {  # $1 label prefix
  cd $V
  $PY bench_tree/tree_bench.py --prompts bench_tree/smoke_2k_v1.json --rungs 2k --tasks 1,8 --label $1_smoke --out $R/$1_smoke.json --log $SLOG --idle-s 5 > $R/$1_smoke.log 2>&1; grep SUMMARY $R/$1_smoke.log
  $PY bench_tree/tree_bench.py --prompts bench_tree/realistic_v1.json --rungs 8k,32k --tasks 0 --label $1_real --out $R/$1_real.json --log $SLOG --idle-s 5 > $R/$1_real.log 2>&1; grep SUMMARY $R/$1_real.log
  $PY bench_tree/tree_bench.py --prompts bench_tree/long_agent_v1.json --rungs long --tasks 0,1,2,3,4 --label $1_long --out $R/$1_long.json --log $SLOG --idle-s 5 > $R/$1_long.log 2>&1; grep SUMMARY $R/$1_long.log
  cp $SLOG $R/$1_server.log
}
served_env() { env PORT=8765 BUILD=/Volumes/SSD4TB/anemll-forge-research/v8_dec8ts_sa GM=/Volumes/SSD4TB/anemll-forge-research/v8_dec8ts_sa_w/manifest_best.json V8_SRV_DYLIB=libgpu_v8_f8q_uwlr.dylib DEC_DYLIB=libdec_gpu_tree_uw.dylib "$@"; }
say "idle check: $(lsof -nP -iTCP:8765 -sTCP:ESTABLISHED | wc -l | tr -d ' ') established; last request: $(grep 'prompt [0-9]' $SLOG | tail -1 | cut -c1-12)"
stop_forge
say "start PP2 server"
cd $SRV && served_env QKE=tg NGRAM_DRAFT=0 DRAFT_RING_SNAP=fix RUNG_SLICE=24,40,48,56 TREE=1 TREE_SAMPLED=1 PP2_PEER=10.1.12.62 PP2_PORT=18765 PP2_MIN=1024 PP2_CHECK=1 nohup ./v8_server_tree_pp2.sh > $R/pp2_launcher.out 2>&1 &
wait_listen || { stop_forge; }
grep -E "pp2:|v8: prefill engine ready" $SLOG | head -3
benches pp2
stop_forge
say "start served server"
cd $V/pipe && served_env nohup ./v8_server_dec8_qk.sh > $R/single_launcher.out 2>&1 &
wait_listen
benches single
say "window done; served server left running"
