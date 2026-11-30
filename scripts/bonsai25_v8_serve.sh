#!/bin/zsh
# Launch single-Mac V8 ANE+GPU hybrid server for Ternary-Bonsai-2.5-27B (default: G4-8 loftq400_r32 96K ATT_INT8MM off + DFlash2).
# Defaults to PORT=8766 so any live server on port 8765 is untouched.
#
# Usage:
#   PORT=8766 scripts/bonsai25_v8_serve.sh [extra v8_server.py flags]
set -euo pipefail

ROOT=${ROOT:-${0:a:h:h}}
BASE=${BASE:-/Volumes/SSD4TB/anemll-forge-research/bonsai25}
MODEL_DIR=${MODEL_DIR:-$BASE/model_g4_8}
BUILD=${BUILD:-$BASE/v8_g4_8_96k_no_att_int8mm}
GM=${GM:-$BASE/v8_g4_8_96k_no_att_int8mm_w/manifest.json}
DRAFTER_VARIANT=${DRAFTER_VARIANT:-g4_8_m6_lut4_gptq}
DRAFTER_DIR=${DRAFTER_DIR:-$BASE/drafter_${DRAFTER_VARIANT}}
if [ -z "${DRAFT_PKG:-}" ]; then
  if [ -d "$DRAFTER_DIR/dflash2_lut4_gptq.aimodel" ]; then
    DRAFT_PKG="$DRAFTER_DIR/dflash2_lut4_gptq.aimodel"
  else
    DRAFT_PKG="$DRAFTER_DIR/dflash2_lut4_gptq_nohead.aimodel"
  fi
fi
LOG_DIR=${LOG_DIR:-$BASE/logs_g4_8_96k}
PORT=${PORT:-8766}
PY=${PY:-/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python}
P=$ROOT/research/v8_prefill/pipe

mkdir -p "$LOG_DIR"
lsof -nP -iTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1 && { echo "port $PORT already in use"; exit 1; }

DRAFT_ARGS=()
if [ "${PLAIN:-0}" = 1 ]; then
  DRAFT_ARGS=(--plain)
else
  DRAFT_ARGS=(--draft "$DRAFT_PKG" --drafter "$DRAFTER_DIR")
fi

# Note: I8KV=0 because Bonsai 2.5 attention k/v are 2x16 dequantized to exact FP16 in prep_engine.py (no int8 w8 files).
exec env V8_V02="$ROOT" MODEL="$MODEL_DIR" EMBED_NPY="$MODEL_DIR/embed_tokens_fp16.npy" \
  SILU=tanh MLP_SILU=tanh GDN_SQ=16 GDN_SV=64 MLP_DS=1 MLP_DS_DYN=0 V3_KV_IN=1 V3_PREFILL=0 \
  RUNTIME=coreai DRAFTER="$DRAFTER_DIR" COREAI_DRAFTER_COMPUTE=ane \
  MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 \
  V8_SRV_DYLIB="${V8_SRV_DYLIB:-libgpu_v8_f8q_uw.dylib}" \
  DEC_DYLIB="${DEC_DYLIB:-libdec_gpu_tree_uw.dylib}" \
  DEC_METAL="${DEC_METAL:-dec_kernels_tree.metal}" \
  F8="${V8_F8-x}" QKE="${QKE-tg}" TREE="${TREE-1}" TREE_SAMPLED="${TREE_SAMPLED:-1}" \
  RUNG_SLICE="${RUNG_SLICE-24,40,48,56}" \
  NGRAM_DRAFT="${NGRAM_DRAFT:-0}" DRAFT_RING_SNAP="${DRAFT_RING_SNAP:-fix}" \
  FUSE=all I8=1 I8T=1 I8TV=_k256 LUTC=1 I8A=1 I8KV=0 LRM="${LRM:-1}" QK8=1 TKV=2048 \
  "$PY" "$P/v8_server.py" --v8-dec8 1 \
    --v8-gpu-manifest "$GM" --v8-dylib "${V8_SRV_DYLIB:-libgpu_v8_f8q_uw.dylib}" \
    --hf "$MODEL_DIR" --model-dir "$BUILD" --ctx "${CTX:-98304}" \
    --host "${BIND_HOST:-127.0.0.1}" --port "$PORT" \
    --runtime coreai --kv-cache-dtype auto \
    "${DRAFT_ARGS[@]}" "$@"
