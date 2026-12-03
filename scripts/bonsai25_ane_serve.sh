#!/bin/zsh
# Launch PURE-ANE (no GPU V8 prefill, no GPU DecSplit) server for Ternary-Bonsai-2.5-27B using the exact same
# compiled ANE .aimodel packages (p64 prefill + t8/t8s/v8 decode verify + DFlash2 ANE drafter).
#
# Usage:
#   BUNDLE=/path/to/downloaded-bundle PORT=8766 scripts/bonsai25_ane_serve.sh [extra v8_server.py flags]
#   PORT=8766 BIND_HOST=0.0.0.0 scripts/bonsai25_ane_serve.sh [extra v8_server.py flags]
set -euo pipefail

ROOT=${ROOT:-${0:a:h:h}}
if [ -n "${BUNDLE:-}" ]; then
  MODEL_DIR=${MODEL_DIR:-$BUNDLE/model}
  BUILD=${BUILD:-$BUNDLE/coreai}
  DRAFTER_DIR=${DRAFTER_DIR:-$BUNDLE/drafter}
  LOG_DIR=${LOG_DIR:-$BUNDLE/logs}
fi
BASE=${BASE:-/Volumes/SSD4TB/anemll-forge-research/bonsai25}
MODEL_DIR=${MODEL_DIR:-$BASE/model_g4_8}
BUILD=${BUILD:-$BASE/v8_g4_8_96k_no_att_int8mm}
DRAFTER_VARIANT=${DRAFTER_VARIANT:-g4_9_m6_all3_gptq}
DRAFTER_DIR=${DRAFTER_DIR:-$BASE/drafter_${DRAFTER_VARIANT}}
if [ -z "${DRAFT_PKG:-}" ]; then
  if [ -d "$DRAFTER_DIR/dflash2_lut4_gptq.aimodel" ]; then
    DRAFT_PKG="$DRAFTER_DIR/dflash2_lut4_gptq.aimodel"
  else
    DRAFT_PKG="$DRAFTER_DIR/dflash2_lut4_gptq_nohead.aimodel"
  fi
fi
LOG_DIR=${LOG_DIR:-$BASE/logs_g4_8_ane_only}
PORT=${PORT:-8768}
PY=${PY:-$(command -v python3)}
if [ -x "$ROOT/.venv/bin/python" ]; then
  PY=${PY_OVERRIDE:-$ROOT/.venv/bin/python}
elif [ -x /Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python ]; then
  PY=${PY_OVERRIDE:-/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python}
fi
if [ -z "${CTX:-}" ] && [ -f "$BUILD/manifest.json" ]; then
  CTX=$("$PY" -c 'import json,sys; print(max(json.load(open(sys.argv[1]))["ctxs"]))' "$BUILD/manifest.json")
fi
CTX=${CTX:-98304}
P=$ROOT/research/v8_prefill/pipe

mkdir -p "$LOG_DIR"
lsof -nP -iTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1 && { echo "port $PORT already in use"; exit 1; }

DRAFT_ARGS=()
if [ "${PLAIN:-0}" = 1 ]; then
  DRAFT_ARGS=(--plain)
else
  DRAFT_ARGS=(--draft "$DRAFT_PKG" --drafter "$DRAFTER_DIR")
fi

exec env V8_V02="$ROOT" MODEL="$MODEL_DIR" EMBED_NPY="$MODEL_DIR/embed_tokens_fp16.npy" \
  SILU=tanh MLP_SILU=tanh GDN_SQ=16 GDN_SV=64 MLP_DS=1 MLP_DS_DYN=0 V3_KV_IN=1 V3_PREFILL=0 \
  RUNTIME=coreai DRAFTER="$DRAFTER_DIR" COREAI_DRAFTER_COMPUTE=ane \
  MPSGRAPH_ANE_BONDED_COMPILE_MODE="${MPSGRAPH_ANE_BONDED_COMPILE_MODE:-2}" \
  ANE_ONLY=1 TREE="${TREE-1}" TREE_SAMPLED="${TREE_SAMPLED:-1}" \
  RUNG_SLICE="${RUNG_SLICE-24,40,48,56}" \
  NGRAM_DRAFT="${NGRAM_DRAFT:-0}" DRAFT_RING_SNAP="${DRAFT_RING_SNAP:-fix}" \
  "$PY" "$P/v8_server.py" --ane-only \
    --hf "$MODEL_DIR" --model-dir "$BUILD" --ctx "${CTX:-98304}" \
    --host "${BIND_HOST:-127.0.0.1}" --port "$PORT" \
    --runtime coreai --kv-cache-dtype auto \
    "${DRAFT_ARGS[@]}" "$@"
