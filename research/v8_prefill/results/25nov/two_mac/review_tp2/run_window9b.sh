#!/bin/zsh
# Window 9b, 26 Nov 2026: redeploy Neon's 4d90740 (+ my cycle() drop-path fix) with the m6b worker linked as
# tp2_worker (window 9 failed: an ad-hoc signature "tp2_worker.new" gave Core AI nilError), then:
#   A. validation: smoke greedy, sampled 2K, long-agent turns 0-2, three-turn short-feed chat;
#   B. baseline for full TP2 (Option B): realistic 8K / 32K / 64K cold prefill, long-agent turns 0-6;
#   C. failure tests: kill the m6b worker mid-request (then fallback smoke, restart, TP2 smoke);
#      forced slow-ANE guard (TP2_SLOW_MS=1: TP2 -> forge state handover mid-request and back).
# New build unhealthy -> the previous build (*.prev-0428). Any step aborts if Pi becomes active.
set -u
S=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/scripts
V=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill
R=${0:A:h}; O=$R/window9b; mkdir -p $O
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
start_forge() {   # start_forge <tag> [extra env, e.g. TP2_SLOW_MS=1]
  local tag=$1; shift; local envs="$*"
  $PY -c "import os, subprocess; env=dict(os.environ); env.update(dict(x.split('=',1) for x in '$envs'.split())); f=open('$O/launcher_$tag.out','wb'); subprocess.Popen(['./start_tp2.sh'], cwd='$C/tp2srv', env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)"
  for i in {1..90}; do lsof -nP -iTCP:8765 -sTCP:LISTEN >/dev/null 2>&1 && break; sleep 2; done; sleep 15
  local np=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN | head -1); say "forge pid ${np:-NONE} ($tag${envs:+, $envs})"; [ -n "$np" ] && grep -q 'tp2: connected' $SLOG; }
rank1_ok() { "${SSH[@]}" 'grep -q "WORKER R1: ready" ~/tp2/deploy/logs/worker_r1.log && pgrep -f "tp2_worker --rank 1" >/dev/null'; }
last_tp2() { grep -E 'tp2: [0-9]+ cycles' $SLOG | tail -${1:-1} | cut -c1-200; }
tp2_used() { grep -E 'tp2: [0-9]+ cycles' $SLOG | tail -3 | grep -qE '\(([1-9][0-9]*) tp2'; }
bench() {
  local tag=$1 pr=$2 rg=$3 tk=$4; shift 4
  $S/gate_8765.sh 0 >/dev/null || { say "Pi active: stop"; return 9; }
  (cd $V && $PY bench_tree/tree_bench.py --prompts bench_tree/$pr --rungs $rg --tasks $tk --label $tag --out $O/$tag.json \
    --log $SLOG --idle-s 5 "$@") > $O/$tag.log 2>&1
  local rc=$?; say "$tag rc=$rc"; grep -E 'tok/s' $O/$tag.log | grep -v BANNER | cut -c1-200; return $rc
}
prev_build() {
  say "=== restoring the previous TP2 build (0428) ==="; stop_forge; $D/stop_workers.sh
  rm -rf $D/src $D/bin; cp -a $D/src.prev-0428 $D/src; cp -a $D/bin.prev-0428 $D/bin; cp -p $D/tp2_verify.py.prev-0428 $D/tp2_verify.py
  "${SSH[@]}" 'cp -p ~/tp2/deploy.prev-0428/tp2_worker ~/tp2/deploy.prev-0428/tp2_rdma_helper ~/tp2/deploy/'
  $D/start_workers.sh > $O/start_workers_prev.log 2>&1 && start_forge prev && { say "previous TP2 build serving"; return 0; }
  say "previous build failed too: rollback to dual"; $R/rollback_tp2.sh $O; return 1
}
fail() { say "FAILED: $*"; cp $SLOG $O/server_at_failure.log; prev_build; exit 5; }

$S/gate_8765.sh 5 || { say "ABORT: gate"; exit 2; }
$S/lock.sh acquire 8765 claude "TP2 redeploy 4d90740 + tests (window 9b)" || exit 3
$S/lock.sh acquire m6b-ane claude "TP2 redeploy 4d90740 + tests (window 9b)" || { $S/lock.sh release 8765 claude; exit 3; }
trap '$S/lock.sh release m6b-ane claude; $S/lock.sh release 8765 claude' EXIT
mem before

say "=== 0. redeploy ==="
$S/gate_8765.sh 0 || { say "ABORT: Pi active"; exit 2; }
stop_forge; $D/stop_workers.sh
rm -rf $D/src $D/bin; cp -a $D/src.4d90740 $D/src; cp -a $D/bin.4d90740 $D/bin; cp -p $D/src.4d90740/tp2_verify.py $D/tp2_verify.py
"${SSH[@]}" 'cd ~/tp2/deploy && cp -p src_4d90740/tp2_worker src_4d90740/tp2_rdma_helper src_4d90740/tp2_mix_v2.metal . && codesign -dv tp2_worker 2>&1 | grep Identifier'
$D/start_workers.sh > $O/start_workers.log 2>&1 || fail "workers"
sleep 3; rank1_ok || fail "rank 1 not ready: $("${SSH[@]}" 'tail -2 ~/tp2/deploy/logs/worker_r1.log')"
grep -v Warning $O/start_workers.log | grep -E 'LOAD|MEM|READY|ready' | cut -c1-160; mem workers
start_forge new || fail "forge did not connect to the worker"

say "=== A. validation ==="
bench A_smoke smoke_2k_v1.json 2k 1,8 || fail "smoke"
tp2_used || fail "smoke ran without TP2 cycles: $(last_tp2 2)"
last_tp2 2
bench A_sampled smoke_2k_v1.json 2k 1,8 --temp 1.0 --think 1 --seed 7 || fail "sampled"
bench A_long long_agent_v1.json long 0,1,2 || fail "long"
$S/gate_8765.sh 0 >/dev/null || { say "Pi active: stop"; exit 0; }
$PY - > $O/A_short_feed.log 2>&1 <<'PYEOF'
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
say "short-feed chat rc=$?"; grep -E '^---' $O/A_short_feed.log; grep -E 'short feed|request:' $SLOG | tail -6 | cut -c1-170
mem after_A

say "=== B. baseline for full TP2 ==="
bench B_cold realistic_v1.json 8k,32k,64k 1 || { [ $? = 9 ] && exit 0; fail "cold set"; }
bench B_long7 long_agent_v1.json long 0,1,2,3,4,5,6 || { [ $? = 9 ] && exit 0; fail "long 0-6"; }
grep -oE 'prompt [0-9]+ \(cached [0-9]+, prefill [0-9]+ in [0-9.]+s' $SLOG | tail -10
mem after_B

say "=== C1. kill the m6b worker mid-request ==="
$S/gate_8765.sh 0 >/dev/null || { say "Pi active: skip failure tests"; exit 0; }
$PY - > $O/C1_kill_request.log 2>&1 <<'PYEOF' &
import json, time, urllib.request
body = {"model": "qwen38-27b-ane-tp2", "stream": True, "max_tokens": 600, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": "Write a detailed, step by step explanation of how a hash map works, with a Python implementation."}]}
t, text, err, fin = time.time(), "", None, None
try:
    r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8765/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"}), timeout=300)
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data:") or line == "data: [DONE]": continue
        j = json.loads(line[5:]); ch = j.get("choices") or [{}]
        text += (ch[0].get("delta") or {}).get("content") or ""; fin = ch[0].get("finish_reason") or fin
except Exception as e:
    err = f"{type(e).__name__}: {e}"
print(f"elapsed {time.time() - t:.1f}s chars {len(text)} finish {fin} error {err}\n--- tail ---\n{text[-600:]}")
PYEOF
KP=$!; sleep 12
say "killing the m6b worker"; "${SSH[@]}" 'pkill -f "tp2_worker --rank 1"; sleep 1; pgrep -fl "tp2_worker --rank 1" || echo "m6b worker gone"'
wait $KP; head -3 $O/C1_kill_request.log
grep -E 'tp2: (disconnected|connect failed|WARNING)|invalidated' $SLOG | tail -4 | cut -c1-200
bench C1_fallback_smoke smoke_2k_v1.json 2k 1,8 || fail "fallback smoke after the kill"
last_tp2 2
$D/stop_workers.sh; $D/start_workers.sh > $O/start_workers_C1.log 2>&1 || fail "worker restart after the kill"
sleep 3; rank1_ok || fail "rank 1 not ready after restart"; sleep 30
bench C1_tp2_smoke smoke_2k_v1.json 2k 1,8 || fail "TP2 smoke after restart"
tp2_used || fail "TP2 not used after worker restart: $(last_tp2 2)"; last_tp2 2

say "=== C2. forced slow-ANE guard (TP2_SLOW_MS=1) ==="
$S/gate_8765.sh 0 >/dev/null || { say "Pi active: skip C2"; exit 0; }
stop_forge; start_forge slow TP2_SLOW_MS=1 TP2_RETRY_S=5 || fail "forge (slow guard) bring-up"
bench C2_slow_smoke smoke_2k_v1.json 2k 1,8 || fail "slow-guard smoke"
grep -cE 'tp2: WARNING slow-ANE' $SLOG | xargs -I{} echo "$(date +%T) slow-ANE warnings: {}"; last_tp2 3
grep -E 'tp2: (disconnected|connected)' $SLOG | tail -4 | cut -c1-160
stop_forge; start_forge normal || fail "forge (normal) bring-up after C2"
bench C2_final_smoke smoke_2k_v1.json 2k 1,8 || fail "final smoke"
tp2_used || fail "final smoke without TP2: $(last_tp2 2)"; last_tp2 2
cp $SLOG $O/server_final.log
mem final
say "new TP2 build serving; all tests done"
