#!/bin/zsh
# 30 Nov 2026: ANE-only Forge C1 on the main branch (worktree anemll-forge-c1main, branch c1-ane) from the SAME Core AI
# packages as the hybrid build (v8_dec8ts_c1: 8-layer packages, two logical chunks each, manifest "alias").
#  1. forge.py compile --ctx 16K: derive the target-only copy (v8_/p64_ entries 8K + 16K, no V8 entries) and compile it
#  2. KL-512 at the 8K entry (same trace and reference as gate_kl512_tierA_s600 / gate_kl512_sa8k)
#  3. server smoke on port 8767 (scripts/qwen38_server.sh, CTX=16K, Job B drafter), PI_SYNC=0, then stop
# Derived copy + server state on the SSD (ANEMLL_FORGE_STATE); every Core AI load journaled (C/deployment_journal/m6);
# swap watchdog (+1024 MB) on the compile and the KL eval; port 8765 and the Bonsai server on 8766 are not touched.
set -u
R=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/30nov/c1_release
CODE=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-c1main
T=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-hybrid/research/v8_prefill/tools
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
WD=/Users/anemll/Models/vq27b/tools/swap_watchdog.sh
S=/Volumes/SSD4TB/anemll-forge-research
B=$S/v8_dec8ts_c1
M=/Users/anemll/Models/anemll-forge-qwen3.8-27B-192K
DD=$M/drafter/c1_jobB_gptq; D=$DD/dflash2_lut4_gptq_nohead.aimodel
KL=$S/gate_kl512_c1_8k_main; BASE=$S/gate_kl512_tierA_s600; SA=$S/gate_kl512_sa8k
REF=$S/moved_internal_20261112/gate/ref
export ANEMLL_FORGE_STATE=$S/forge_state_c1test MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
export MODEL=$M/model EMBED_NPY=$M/model/embed_tokens_fp16.npy
PORT=8767; L=$R/ane_only_c1_test.log
log() { echo "$(date '+%F %T') $*" | tee -a $L; }
J() { DEPLOY_JOURNAL_ROOT=/Users/anemll/Documents/Codex/ios-prefill-20261030 PYTHONPATH=$T $PY - "$@" <<'EOF'
import sys, deploy_journal as dj
ev, aid, path, label = sys.argv[1:5]
pkg = {"path": path, "label": label}
j = dj.Journal({"mode": "c1_ane_only_test", "out": path, "driver_sha256": "ane_only_c1_test.sh"}, aid.split(":")[0])
print(j.attempt(dj.m6_device(), pkg) if ev == "attempt" else j.result(dj.m6_device(), aid, pkg, sys.argv[5]))
EOF
}
guard() {
  local free=$(df -g / | awk 'NR==2 {print $4}') sw=$(sysctl -n vm.swapusage | awk '{print int($6)}')
  (( free >= ${FLOOR:-22} )) || { log "STOP: internal disk ${free} GiB free (< ${FLOOR:-22})"; exit 3; }
  (( sw < 2500 )) || { log "STOP: swap ${sw} MB used"; exit 3; }
  lsof -nP -iTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1 && { log "STOP: port $PORT busy"; exit 4; }
  return 0
}
mkdir -p $ANEMLL_FORGE_STATE
log "start: code $(git -C $CODE rev-parse --short HEAD)+wt, build $B, state $ANEMLL_FORGE_STATE"; guard

# 1. derive + compile the 16K target-only copy and the drafter (SKIP_COMPILE=1: already done; resume at 2)
if [ -z "${SKIP_COMPILE:-}" ]; then
AID=$(J attempt c1main-compile-$$:1 $B "C1 shared build: forge.py compile --ctx 16K (target-only copy) + Job B drafter")
cd $CODE && $PY forge.py compile --ctx 16K --build $B --draft $D > $R/compile16k.log 2>&1 &
CP=$!; $WD $CP 1024 $R/compile16k.watchdog > /dev/null 2>&1 & W=$!
wait $CP; rc=$?; kill $W 2>/dev/null
J result $AID $B "C1 shared build: forge.py compile --ctx 16K" $([ $rc = 0 ] && echo ok || echo failed) > /dev/null
log "compile rc $rc: $(grep -E 'done in|deriv|ready in' $R/compile16k.log | tail -3 | tr '\n' ' ' | cut -c1-400)"
(( rc == 0 )) || exit 1
fi
CAP=$(ls -d $ANEMLL_FORGE_STATE/builds/v8_dec8ts_c1-ctx16k-* | head -1); log "capped build: $CAP ($(du -sh $CAP | cut -f1))"
guard

# 2. KL-512 at 8K on the capped copy (runtime = this branch's CoreAIQwenBridge)
AID=$(J attempt c1main-kl-$$:1 $CAP "C1 16K target-only copy: KL-512 eval (v8_8k entries)")
cd $CODE && $PY scripts/m6_kl512_eval.py run --build $CAP --format kv8 --ref-dir $REF --out $KL --ctx 8192 > $R/kl512_c1_8k.log 2>&1 &
KP=$!; $WD $KP 1024 $R/kl512.watchdog > /dev/null 2>&1 & W=$!
wait $KP; rc=$?; kill $W 2>/dev/null
J result $AID $CAP "C1 16K target-only copy: KL-512 eval" $([ $rc = 0 ] && echo ok || echo failed) > /dev/null
(( rc == 0 )) || { log "KL eval failed ($rc): $(tail -3 $R/kl512_c1_8k.log)"; exit 1; }
cp $KL/summary.json $R/kl512_c1_8k_summary.json
$PY - $KL/summary.json $BASE/summary.json $SA/summary.json <<'EOF' | tee -a $L
import json, sys
c, b, s = (json.load(open(p)) for p in sys.argv[1:4])
f = lambda n, x: f"{n}: mean {x['mean_kl']:.4f} median {x['median_kl']:.4f} p99 {x['p99_kl']:.3f} top1 {x['top1_agree']:.4f} ppl {x['ppl']:.4f}"
print("KL-512 vs BF16, 8K entry, 64 seqs / 40,023 positions |", f("C1 (main, ANE-only)", c), "|", f("release base", b), "|", f("SA side paths", s))
EOF

# 3. server smoke (port 8767, 16K, Job B drafter), then stop
guard
AID=$(J attempt c1main-srv-$$:1 $CAP "C1 ANE-only server (main, port $PORT, CTX 16K) + Job B drafter")
cd $CODE && PI_SYNC=0 PORT=$PORT CTX=16K BUILD=$B DRAFT=$D DRAFTER=$DD PY=$PY bash scripts/qwen38_server.sh start > $R/server_start.log 2>&1
rc=$?; J result $AID $CAP "C1 ANE-only server start" $([ $rc = 0 ] && echo ok || echo failed) > /dev/null
log "server start rc $rc: $(tail -2 $R/server_start.log | tr '\n' ' ' | cut -c1-300)"
if (( rc == 0 )); then
  for p in "What is the capital of France? Answer in one word." \
           "Write a Python function fib(n) that returns the n-th Fibonacci number iteratively." \
           "Compute 37 * 43 step by step."; do
    $PY - "$p" $PORT >> $R/smoke.jsonl <<'EOF'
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
  grep -E 'tok/s|accept' $ANEMLL_FORGE_STATE/server.log | tail -4 | tee -a $L
  PORT=$PORT PY=$PY bash $CODE/scripts/qwen38_server.sh stop >> $R/server_start.log 2>&1
  log "server stopped"
fi
log "done"
