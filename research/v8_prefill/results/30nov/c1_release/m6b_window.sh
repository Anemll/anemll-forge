#!/bin/zsh
# 30 Nov 2026, runs ON m6b (~/c1test/). Anemll: "Stop it, test, restart" for the Bonsai-2.5 ane-only server on
# m6b:8766 (another agent's, started 07:54 from m6). Never mid-request:
#  1. gate: wait until 8766 has no ESTABLISHED connection and its log has been quiet 5 min (poll 30 s, give up 3 h);
#  2. lock m6b-ane (claude-c1), re-check the gate, stop the server (TERM, wait);
#  3. ~/c1test/m6b_c1_test.sh (ANE-only KL resume + smoke on 8767, full compile for the hybrid);
#  4. if aned's cache is readable: hybrid stages of the repo (kit pack, engines, tables, serve 8767, smoke, short bench);
#  5. ALWAYS restart the Bonsai server with its recorded environment and command (log appended), wait for /v1/models;
#  6. release the lock.
set -u
T=~/c1test; L=$T/window.log; REPO=~/Models/anemll-forge-qwen3.8-27B-96K-C1; V=$REPO/code/anemll-forge/research/v8_prefill
PY=~/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
SPID=$(lsof -tnP -iTCP:8766 -sTCP:LISTEN | head -1); [ -n "$SPID" ] || { echo "nothing listens on 8766"; exit 5; }; SLOG=/Users/anemll/Models/bonsai25/logs_g4_7_ane_only/server_8766.log; LOCK=~/pp2/locks/ane.lock
log() { echo "$(date '+%F %T') $*" | tee -a $L; }
idle() { ! lsof -nP -a -p $SPID -iTCP -sTCP:ESTABLISHED >/dev/null 2>&1 && (( $(date +%s) - $(stat -f %m $SLOG) >= ${IDLE_S:-300} )); }

restart_bonsai() {
  lsof -nP -iTCP:8766 -sTCP:LISTEN >/dev/null 2>&1 && { log "8766 already listening: no restart"; return 0; }
  cd /Users/anemll
  nohup env -i LANG=en_US.UTF-8 USER=anemll LOGNAME=anemll HOME=/Users/anemll PATH=/usr/bin:/bin:/usr/sbin:/sbin \
    SHELL=/bin/zsh TMPDIR=/var/folders/bc/g3vcy18j0t7bqy6_7m_6v7r80000gn/T/ \
    BASE=/Users/anemll/Models/bonsai25 MODEL_DIR=/Users/anemll/Models/bonsai25/model_g4_7 \
    BUILD=/Users/anemll/Models/bonsai25/v8_g4_7_96k_no_att_int8mm DRAFTER_DIR=/Users/anemll/Models/bonsai25/drafter_g4_7_m6_lut4_gptq \
    DRAFT_PKG=/Users/anemll/Models/bonsai25/drafter_g4_7_m6_lut4_gptq/dflash2_lut4_gptq_nohead.aimodel \
    LOG_DIR=/Users/anemll/Models/bonsai25/logs_g4_7_ane_only PORT=8766 BIND_HOST=0.0.0.0 \
    V8_V02=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-bonsai-2.5 MODEL=/Users/anemll/Models/bonsai25/model_g4_7 \
    EMBED_NPY=/Users/anemll/Models/bonsai25/model_g4_7/embed_tokens_fp16.npy SILU=tanh MLP_SILU=tanh GDN_SQ=16 GDN_SV=64 \
    MLP_DS=1 MLP_DS_DYN=0 V3_KV_IN=1 V3_PREFILL=0 RUNTIME=coreai DRAFTER=/Users/anemll/Models/bonsai25/drafter_g4_7_m6_lut4_gptq \
    COREAI_DRAFTER_COMPUTE=ane MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 ANE_ONLY=1 TREE=1 TREE_SAMPLED=1 RUNG_SLICE=24,40,48,56 \
    NGRAM_DRAFT=0 DRAFT_RING_SNAP=fix \
    /Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python \
    /Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-bonsai-2.5/research/v8_prefill/pipe/v8_server.py --ane-only \
    --hf /Users/anemll/Models/bonsai25/model_g4_7 --model-dir /Users/anemll/Models/bonsai25/v8_g4_7_96k_no_att_int8mm \
    --ctx 98304 --host 0.0.0.0 --port 8766 --runtime coreai --kv-cache-dtype auto \
    --draft /Users/anemll/Models/bonsai25/drafter_g4_7_m6_lut4_gptq/dflash2_lut4_gptq_nohead.aimodel \
    --drafter /Users/anemll/Models/bonsai25/drafter_g4_7_m6_lut4_gptq < /dev/null >> $SLOG 2>&1 &
  local np=$! i
  log "Bonsai server restarted: pid $np"
  for i in $(seq 1 120); do
    curl -s -m 3 http://127.0.0.1:8766/v1/models 2>/dev/null | grep -q '"data"' && { log "8766 answers /v1/models after $((i * 5)) s"; return 0; }
    kill -0 $np 2>/dev/null || { log "RESTART FAILED: pid $np exited ($(tail -3 $SLOG | tr '\n' ' ' | cut -c1-300))"; return 1; }
    sleep 5
  done
  log "RESTART: 8766 not answering after 600 s (pid $np alive); see $SLOG"; return 1
}

log "window start: waiting for the Bonsai server (pid $SPID) to be idle"
t0=$(date +%s)
until idle; do
  (( $(date +%s) - t0 > 10800 )) && { log "gave up: not idle within 3 h; nothing stopped"; exit 2; }
  sleep 30
done
mkdir -p ${LOCK:h} && mkdir $LOCK 2>/dev/null || { log "lock m6b-ane held by: $(cat $LOCK/owner 2>/dev/null); nothing stopped"; exit 3; }
printf '%s\n' "claude-c1 | C1 repo test window (Bonsai 8766 stopped, restarted after) | $(date +%s) | $(date -u +%FT%TZ)" > $LOCK/owner
idle || { rm -rf $LOCK; log "a request arrived during the lock: abort, nothing stopped"; exit 2; }
log "no connection and log quiet ${IDLE_S:-300} s: stopping the Bonsai server (pid $SPID)"
kill -TERM $SPID
for i in $(seq 1 60); do kill -0 $SPID 2>/dev/null || break; sleep 1; done
kill -0 $SPID 2>/dev/null && { log "pid $SPID still alive 60 s after TERM: not killing harder; lock released, test not run"; rm -rf $LOCK; exit 4; }
log "Bonsai server stopped"

trap 'restart_bonsai; rm -rf $LOCK; log "lock released"' EXIT

if [ -z "${HYBRID_ONLY:-}" ]; then   # HYBRID_ONLY=1: the ANE-only test and the full compile are done
  zsh $T/m6b_c1_test.sh; log "C1 test rc $?: $(tail -2 $T/run.log | tr '\n' ' ' | cut -c1-300)"
fi

if ls /Library/Caches/com.apple.aned >/dev/null 2>&1; then
  A=$V/hf/agent_deploy.sh; export VARIANT=c1 REPO PY PORT=8767 LOGDIR=$T/hyb_logs; mkdir -p $LOGDIR
  log "hybrid: pack the GPU-table kit from the 27 Nov tables and this Mac's compiled programs"
  $PY $V/pipe/gpu_tables_kit.py pack $T/v8_dec8ts_c1_w $REPO/coreai/m6-96k-dec8ts-c1 $REPO/gpu/w_dec8ts_c1 > $T/kit_pack.log 2>&1
  log "kit pack rc $?: $(tail -2 $T/kit_pack.log | tr '\n' ' ' | cut -c1-250)"
  for s in engines tables serve smoke; do
    zsh $A $s > $T/hyb_$s.log 2>&1; rc=$?; log "hybrid stage $s rc $rc: $(grep '^STAGE\|SUMMARY' $T/hyb_$s.log | tail -2 | tr '\n' ' ' | cut -c1-300)"
    [[ $s == smoke ]] || (( rc == 0 )) || break
  done
  if lsof -nP -iTCP:8767 -sTCP:LISTEN >/dev/null 2>&1; then
    $PY $V/bench_tree/tree_bench.py --prompts $V/bench_tree/realistic_v1.json --port 8767 --rungs 2k,32k --label c1_hyb_m6b \
      --out $T/hyb_bench.json --log $LOGDIR/v8_server.log --idle-s 5 --no-power > $T/hyb_bench.log 2>&1
    log "hybrid bench rc $?: $(grep -E 'SUMMARY|tok/s' $T/hyb_bench.log | tail -4 | tr '\n' ' ' | cut -c1-400)"
    zsh $A stop > $T/hyb_stop.log 2>&1; log "hybrid server stopped"
  fi
else
  log "aned cache not readable on m6b: hybrid stages skipped (needs the sudo chmod +a grant)"
fi
