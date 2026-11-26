#!/bin/zsh
# Window 9, 26 Nov 2026: gated redeploy of the served TP2 (Neon's 4d90740: file-backed mmap GPU weights, short feeds on
# TP2, drop invalidation; plus my cycle() drop-path fix and rank 0's model on m6's internal disk).
# Failure -> the previous TP2 build (*.prev-0428), and dual (rollback_tp2.sh) only if that fails too.
set -u
S=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/scripts
V=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill
R=${0:A:h}; O=$R/window9; mkdir -p $O
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
SLOG=/Volumes/SSD4TB/anemll-forge-research/coreai_seg_logs/v8_server.log
C=/Users/anemll/Documents/Codex/ios-prefill-20261030; D=$C/tp2srv/tp2
SSH=(ssh -o BatchMode=yes -o HostKeyAlias=m6b.local 10.1.12.62)
say() { echo "$(date +%T) $*"; }
mem() {
  say "MEM $1: $(sysctl -n vm.swapusage) | $(memory_pressure | tail -1)"
  for pp in $(lsof -nP -t -iTCP:8765 -sTCP:LISTEN | head -1) $(pgrep -f "tp2_worker --rank 0"); do
    echo "  pid $pp $(ps -o comm= -p $pp | xargs basename) $(footprint -p $pp 2>/dev/null | grep -E 'Footprint:' | sed 's/.*Footprint/Footprint/')"; done
  "${SSH[@]}" 'p=$(pgrep -f "tp2_worker --rank 1"); [ -n "$p" ] && echo "  m6b worker $p $(footprint -p $p 2>/dev/null | grep -E "Footprint:" | sed "s/.*Footprint/Footprint/") | $(memory_pressure | tail -1)"'
}
stop_forge() { local p=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN | head -1); [ -n "$p" ] || return 0; say "stopping forge pid $p"; kill -TERM $p
  for i in {1..60}; do kill -0 $p 2>/dev/null || break; sleep 1; done; sleep 1; }
start_forge() {
  $PY -c "import subprocess; f=open('$O/tp2_launcher_$1.out','wb'); subprocess.Popen(['./start_tp2.sh'], cwd='$C/tp2srv', stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)"
  for i in {1..90}; do lsof -nP -iTCP:8765 -sTCP:LISTEN >/dev/null 2>&1 && break; sleep 2; done; sleep 15
  local np=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN | head -1); say "forge pid ${np:-NONE}"; [ -n "$np" ] && grep -q 'tp2: connected' $SLOG; }
prev_build() {
  say "=== restoring the previous TP2 build (0428) ==="; stop_forge; $D/stop_workers.sh
  rm -rf $D/src $D/bin; cp -a $D/src.prev-0428 $D/src; cp -a $D/bin.prev-0428 $D/bin; cp -p $D/tp2_verify.py.prev-0428 $D/tp2_verify.py
  "${SSH[@]}" 'cp -p ~/tp2/deploy.prev-0428/tp2_worker ~/tp2/deploy.prev-0428/tp2_rdma_helper ~/tp2/deploy/'
  $D/start_workers.sh > $O/start_workers_prev.log 2>&1 && start_forge prev && { say "previous TP2 build serving"; return 0; }
  say "previous build failed too: rollback to dual"; $R/rollback_tp2.sh $O; return 1
}
bench() {
  local tag=$1 pr=$2 rg=$3 tk=$4; shift 4
  $S/gate_8765.sh 0 >/dev/null || { say "Pi active: stop benching"; return 9; }
  (cd $V && $PY bench_tree/tree_bench.py --prompts bench_tree/$pr --rungs $rg --tasks $tk --label $tag --out $O/$tag.json \
    --log $SLOG --idle-s 5 "$@") > $O/$tag.log 2>&1
  local rc=$?; say "$tag rc=$rc"; grep -E 'tok/s' $O/$tag.log | grep -v BANNER | cut -c1-200; return $rc
}

$S/gate_8765.sh 5 || { say "ABORT: gate"; exit 2; }
$S/lock.sh acquire 8765 claude "TP2 redeploy 4d90740 (window 9)" || exit 3
$S/lock.sh acquire m6b-ane claude "TP2 redeploy 4d90740 (window 9)" || { $S/lock.sh release 8765 claude; exit 3; }
trap '$S/lock.sh release m6b-ane claude; $S/lock.sh release 8765 claude' EXIT
mem before
$S/gate_8765.sh 0 || { say "ABORT: Pi active"; exit 2; }
stop_forge; $D/stop_workers.sh
"${SSH[@]}" 'cd ~/tp2/deploy && mv tp2_worker.new tp2_worker && mv tp2_rdma_helper.new tp2_rdma_helper && cp -p src_4d90740/tp2_mix_v2.metal . && shasum -a 256 tp2_worker | cut -c1-12'
$D/start_workers.sh > $O/start_workers.log 2>&1; wrc=$?; grep -v Warning $O/start_workers.log | tail -8
if (( wrc != 0 )); then say "new workers failed"; prev_build; exit 5; fi
mem workers
start_forge new || { say "new forge bring-up failed"; cp $SLOG $O/server_failed.log; prev_build; exit 6; }
grep -E 'tp2:' $SLOG | head -3 | cut -c1-200

bench tp2c_smoke smoke_2k_v1.json 2k 1,8; rc=$?
(( rc == 0 )) && { bench tp2c_sampled smoke_2k_v1.json 2k 1,8 --temp 1.0 --think 1 --seed 7; rc=$?; }
(( rc == 0 )) && { bench tp2c_long long_agent_v1.json long 0,1,2; rc=$?; }
if (( rc == 0 )) && $S/gate_8765.sh 0 >/dev/null; then
  say "short-feed test: three chat turns"
  $PY - > $O/short_feed.log 2>&1 <<'PYEOF'
import json, time, urllib.request
def chat(msgs, n):
    body = {"model": "qwen38-27b-ane-tp2", "messages": msgs, "max_tokens": n, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    t = time.time()
    r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8765/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"}), timeout=300)
    j = json.load(r); return j["choices"][0]["message"]["content"], time.time() - t, j.get("usage")
m = [{"role": "system", "content": "You are a concise coding assistant."},
     {"role": "user", "content": "Write a Python function that reverses a string, then explain it in two sentences."}]
for q in ["Now make it handle None input.", "Add a one-line docstring."]:
    a, dt, u = chat(m, 160); print(f"--- {dt:.1f}s {u}\n{a}\n"); m += [{"role": "assistant", "content": a}, {"role": "user", "content": q}]
a, dt, u = chat(m, 160); print(f"--- {dt:.1f}s {u}\n{a}\n")
PYEOF
  say "short-feed test rc=$?"; head -c 1500 $O/short_feed.log; echo
fi
grep -E 'tp2:|request:' $SLOG | tail -30 | cut -c1-220
cp $SLOG $O/tp2_server.log
mem after
if (( rc == 9 )); then say "Pi became active: new build keeps serving"; exit 0; fi
if (( rc != 0 )); then say "bench failed (rc=$rc)"; prev_build; exit 7; fi
grep -q 'fallback) ' $SLOG && grep -E 'tp2: [0-9]+ cycles' $SLOG | grep -vq ' 0 fallback' && say "WARNING: some cycles fell back (see log)"
say "new TP2 build serving"
