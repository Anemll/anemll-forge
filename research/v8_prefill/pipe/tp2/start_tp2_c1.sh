#!/bin/zsh
# Launch Forge TP2_ONLY on port 8765 for Forge C1 + configurable drafter (Job B GPTQ primary or Job D QAT comparison)
set -u
L=/Volumes/SSD4TB/anemll-forge-research/coreai_seg_logs
P=/Users/anemll/Documents/Codex/ios-prefill-20261030/tp2osrv
B=/Users/anemll/Models/anemll-forge-qwen3.8-27B-192K
PORT=${PORT:-8765}
BUILD=${BUILD:-/Volumes/SSD4TB/anemll-forge-research/v8_dec8ts_sa}
DRAFTER_DIR=${DRAFTER_DIR:-$B/drafter/c1_jobB_gptq}
DRAFT_PKG=${DRAFT_PKG:-$DRAFTER_DIR/dflash2_lut4_gptq_nohead.aimodel}

lsof -nP -iTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1 && { echo "port $PORT in use"; exit 1; }
[ -s $L/v8_server.log ] && mv $L/v8_server.log $L/v8_server.$(date -r $L/v8_server.log +%Y%m%d-%H%M%S).log

env MODEL=$B/model SILU=tanh MLP_SILU=tanh GDN_SQ=16 GDN_SV=64 MLP_DS=1 MLP_DS_DYN=0 V3_KV_IN=1 V3_PREFILL=0 \
    EMBED_NPY=$B/model/embed_tokens_fp16.npy RUNTIME=coreai DRAFTER="$DRAFTER_DIR" COREAI_DRAFTER_COMPUTE=ane \
    MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 F8=x QKE=tg TREE=1 TREE_SAMPLED=1 NGRAM_DRAFT=0 DRAFT_RING_SNAP=fix \
    RUNG_SLICE=24,40,48,56 TP2_ONLY=1 TP2_VERIFY=1 TP2_SOCK=/tmp/tp2o_r0.sock TP2_CTRL_SHM=/tp2o_ctrl_r0 \
  /Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python "$P/v8_server.py" \
    --hf "$B/model" --model-dir "$BUILD" --ctx ${CTX:-98304} --host 127.0.0.1 --port "$PORT" \
    --runtime coreai --kv-cache-dtype auto --draft "$DRAFT_PKG" --drafter "$DRAFTER_DIR" "$@" \
    > "$L/v8_server.log" 2>&1 &
G=$!
echo "server pid $G (port $PORT, drafter $DRAFTER_DIR, log $L/v8_server.log)"
/Volumes/SSD4TB/anemll-forge-research/tools/forge_watchdog.sh $G ${FORGE_FP_MAX_MB:-12288} "$L/watchdog_v8_server.log" >/dev/null 2>&1 &
wait $G
