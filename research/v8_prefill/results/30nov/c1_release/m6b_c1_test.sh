#!/bin/zsh
# 30 Nov 2026, runs ON m6b (copied to ~/c1test/): the anemll/anemll-forge-qwen3.8-27B-96K-C1 repo as downloaded
# (~/Models/anemll-forge-qwen3.8-27B-96K-C1, staged from m6 with every symlink resolved) on a second Mac.
#  A. ANE only, main branch (~/c1test/anemll-forge-main = c1-ane 57c4fe6): bridge, forge.py compile --ctx 16K,
#     KL-512 at 8K (same trace as m6), server smoke on port 8767 (same three prompts as m6), stop.
#  B. hybrid prerequisite: forge.py compile of every entry with the repo's own code snapshot (v8-gpu-ane-prefill).
# Lock m6b-ane held by claude-c1 (taken on m6). Every Core AI load journaled in ~/pp2/deployment_journal/m6b.jsonl.
# Swap watchdog (+1024 MB) on compile, KL and server; internal floor 25 GiB; the Bonsai server on 8766 is not touched.
set -u
T=~/c1test; REPO=~/Models/anemll-forge-qwen3.8-27B-96K-C1; MAIN=$T/anemll-forge-main; HYB=$REPO/code/anemll-forge
PY=~/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
BUILD=$REPO/coreai/m6-96k-dec8ts-c1; DD=$REPO/drafter/c1_jobB_gptq; D=$DD/dflash2_lut4_gptq_nohead.aimodel
WD=$T/tools/swap_watchdog.sh; L=$T/run.log; PORT=8767
export ANEMLL_FORGE_STATE=$T/state MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 MODEL=$REPO/model EMBED_NPY=$REPO/model/embed_tokens_fp16.npy
log() { echo "$(date '+%F %T') $*" | tee -a $L; }
J() {  # J attempt|result <aid> <path> <label> [outcome]
  $PY - "$@" <<'EOF'
import datetime, json, os, subprocess, sys
ev, aid, path, label = sys.argv[1:5]
dev = {"kind": "m6b", "host": os.uname().nodename, "python": sys.executable, "cache_client": "python",
       "os_build": subprocess.run(["sw_vers", "-buildVersion"], capture_output=True, text=True).stdout.strip(),
       "cleanup": {"how": f"{sys.executable} <anemll-forge>/scripts/coreai_cache_delete.py --delete <package>"}}
rec = {"schema": "coreai_deploy_journal/1", "ts": datetime.datetime.now().astimezone().isoformat(timespec="milliseconds"),
       "device": dev, "event": ev, "attempt_id": aid, "run": {"mode": "c1_repo_test_m6b", "driver_sha256": "m6b_c1_test.sh"},
       "package": {"path": path, "label": label}}
if ev == "result":
    rec["outcome"] = sys.argv[5]
fd = os.open(os.path.expanduser("~/pp2/deployment_journal/m6b.jsonl"), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
os.write(fd, (json.dumps(rec, sort_keys=True) + "\n").encode()); os.fsync(fd); os.close(fd)
print(aid)
EOF
}
guard() {
  local free=$(df -g / | awk 'NR==2 {print $4}') sw=$(sysctl -n vm.swapusage | awk '{print int($6)}')
  (( free >= 25 )) || { log "STOP: internal disk ${free} GiB free"; exit 3; }
  (( sw < 2000 )) || { log "STOP: swap ${sw} MB used"; exit 3; }
}
watch() { $WD $1 1024 $2 > /dev/null 2>&1 & echo $!; }
mkdir -p $ANEMLL_FORGE_STATE
log "start on $(hostname) $(sw_vers -buildVersion): repo $REPO ($(du -sh $REPO | cut -f1)), main $(cat $MAIN/.c1_commit 2>/dev/null)"
guard

# A. ANE only (main)
cd $MAIN && bash coreai/swift_bridge/build.sh > $T/bridge_main.log 2>&1 || { log "main bridge build failed"; exit 1; }
AID=$(J attempt m6b-c1-$$:1 $BUILD "C1 repo: forge.py compile --ctx 16K (main, target-only copy) + Job B drafter")
cd $MAIN && $PY forge.py compile --ctx 16K --build $BUILD --draft $D > $T/compile16k.log 2>&1 &
P=$!; W=$(watch $P $T/compile16k.watchdog); wait $P; rc=$?; kill $W 2>/dev/null
J result $AID $BUILD "C1 repo: forge.py compile --ctx 16K" $([ $rc = 0 ] && echo ok || echo failed) > /dev/null
log "A compile rc $rc: $(grep -E 'ready in|done in' $T/compile16k.log | tr '\n' ' ' | cut -c1-300)"
(( rc == 0 )) || exit 1
CAP=$(ls -d $ANEMLL_FORGE_STATE/builds/m6-96k-dec8ts-c1-ctx16k-* | head -1); guard
AID=$(J attempt m6b-c1-$$:2 $CAP "C1 16K copy: KL-512 (v8_8k)")
cd $MAIN && $PY scripts/m6_kl512_eval.py run --build $CAP --format kv8 --ref-dir $T/ref --out $T/kl512_8k --ctx 8192 > $T/kl512.log 2>&1 &
P=$!; W=$(watch $P $T/kl512.watchdog); wait $P; rc=$?; kill $W 2>/dev/null
J result $AID $CAP "C1 16K copy: KL-512" $([ $rc = 0 ] && echo ok || echo failed) > /dev/null
(( rc == 0 )) || { log "A KL failed: $(tail -3 $T/kl512.log)"; exit 1; }
log "A KL-512: $($PY -c "import json; s=json.load(open('$T/kl512_8k/summary.json')); print(f\"mean {s['mean_kl']:.4f} median {s['median_kl']:.4f} top1 {s['top1_agree']:.4f} ppl {s['ppl']:.4f}\")")"
log "A KL arrays sha256: $(shasum -a 256 $T/kl512_8k/kl.npy $T/kl512_8k/q_top512_lp.npy | awk '{print substr($1,1,16)}' | tr '\n' ' ')"
guard
AID=$(J attempt m6b-c1-$$:3 $CAP "C1 ANE-only server (main, port $PORT, CTX 16K)")
cd $MAIN && PI_SYNC=0 PORT=$PORT CTX=16K BUILD=$BUILD DRAFT=$D DRAFTER=$DD PY=$PY bash scripts/qwen38_server.sh start > $T/server_start.log 2>&1
rc=$?; J result $AID $CAP "C1 ANE-only server start" $([ $rc = 0 ] && echo ok || echo failed) > /dev/null
log "A server start rc $rc"
if (( rc == 0 )); then
  SP=$(cat $ANEMLL_FORGE_STATE/server.pid 2>/dev/null); W=$( [ -n "$SP" ] && watch $SP $T/server.watchdog )
  for p in "What is the capital of France? Answer in one word." \
           "Write a Python function fib(n) that returns the n-th Fibonacci number iteratively." \
           "Compute 37 * 43 step by step."; do
    $PY - "$p" $PORT >> $T/smoke.jsonl <<'EOF'
import json, sys, time, urllib.request
p, port = sys.argv[1], sys.argv[2]
body = {"model": "qwen38-27b-ane", "messages": [{"role": "user", "content": p}], "max_tokens": 300, "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False}}
t = time.time()
r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
    json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600))
print(json.dumps({"prompt": p, "wall_s": round(time.time() - t, 2), "usage": r.get("usage"),
                  "reply": r["choices"][0]["message"]["content"]}))
EOF
  done
  grep -E 'prompt [0-9]+ \(cached' $ANEMLL_FORGE_STATE/server.log | sed -E 's/.*gen ([0-9]+) in ([0-9.]+s) \(([0-9.]+ tok\/s), ([0-9.]+ tok\/verify).*/gen \1 \3 \4/' | tee -a $L
  [ -n "${W:-}" ] && kill $W 2>/dev/null
  PORT=$PORT PY=$PY bash $MAIN/scripts/qwen38_server.sh stop >> $T/server_start.log 2>&1; log "A server stopped"
fi
guard

# B. hybrid: compile every entry (the repo's code snapshot = v8-gpu-ane-prefill)
AID=$(J attempt m6b-c1-$$:4 $BUILD "C1 repo: forge.py compile, every entry (hybrid code snapshot) + Job B drafter")
cd $HYB && bash coreai/swift_bridge/build.sh > $T/bridge_hyb.log 2>&1 || { log "hybrid bridge build failed"; exit 1; }
cd $HYB && $PY forge.py compile --build $BUILD --draft $D > $T/compile_full.log 2>&1 &
P=$!; W=$(watch $P $T/compile_full.watchdog); wait $P; rc=$?; kill $W 2>/dev/null
J result $AID $BUILD "C1 repo: forge.py compile, every entry" $([ $rc = 0 ] && echo ok || echo failed) > /dev/null
log "B compile rc $rc: $(grep 'done in' $T/compile_full.log | tail -1 | cut -c1-200); internal free $(df -g / | awk 'NR==2 {print $4}') GiB"
log "done"
