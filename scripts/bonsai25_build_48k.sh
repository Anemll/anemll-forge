#!/bin/zsh
# Internal re-export script: export (and optionally compile) a Ternary-Bonsai-2.5-27B G4-8 Core AI
# build with a native 48K KV segment (requires internal non-Core-AI G4-8 weights; end users downloading
# anemll/anemll-forge-bonsai-2.5-27B-64K from HF already get the native 48K segment and can simply run
# `python forge.py compile --build ~/Models/bonsai25-64k/coreai --ctx 48K`).
#
# By default, builds a standalone 48K target (4 KV segments: 8K+8K+16K+16K = 48K, no 64K scratch).
# Set INCLUDE_64K=1 to build a 64K target with a native 48K segment (5 KV segments: 8K+8K+16K+16K+16K = 64K),
# which lets 16 GB users run `python forge.py compile --build <OUT> --ctx 48K` or `--ctx 32K`.
# Set EXPORT_ONLY=1 to only export the 8 MLIR chunks + manifests (skipping unstripped ANE compile/GPU prep).
#
# Usage:
#   scripts/bonsai25_build_48k.sh --dry-run
#   BASE=/Volumes/SSD4TB/anemll-forge-research/bonsai25 scripts/bonsai25_build_48k.sh
#   INCLUDE_64K=1 scripts/bonsai25_build_48k.sh
set -euo pipefail

ROOT=${ROOT:-${0:a:h:h}}
BASE=${BASE:-/Volumes/SSD4TB/anemll-forge-research/bonsai25}
INCLUDE_64K=${INCLUDE_64K:-0}
EXPORT_ONLY=${EXPORT_ONLY:-0}
DRY_RUN=0

for arg in "$@"; do
  case "$arg" in
    --dry-run|-n) DRY_RUN=1 ;;
    --include-64k) INCLUDE_64K=1 ;;
    --export-only) EXPORT_ONLY=1 ;;
    --help|-h)
      sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg (use --dry-run, --include-64k, --export-only, or --help)" >&2
      exit 2
      ;;
  esac
done

export MODEL_DIR=${MODEL_DIR:-$BASE/model_g4_8}
export EXP_DIR=${EXP_DIR:-$BASE/export/bonsai25_g4_8_loftq400_s260}
export DRAFTER_VARIANT=${DRAFTER_VARIANT:-m6_all3_gptq}
export DRAFTER_NO_HEAD=${DRAFTER_NO_HEAD:-1}
export DRAFTER_SRC_BF16=${DRAFTER_SRC_BF16:-$BASE/g4_9/drafter_bf16_best}
export DRAFTER_SRC_Q=${DRAFTER_SRC_Q:-$BASE/g4_9/drafter_${DRAFTER_VARIANT}}
export HEAD_NORMW_SRC=${HEAD_NORMW_SRC:-$DRAFTER_SRC_Q/head_normw_fp16.npy}
export DRAFTER_OUT=${DRAFTER_OUT:-$BASE/drafter_g4_9_${DRAFTER_VARIANT}}
export ATT_INT8MM=${ATT_INT8MM-}

if [ "$INCLUDE_64K" = "1" ]; then
  export V8_CTXS=${V8_CTXS:-8192,16384,32768,49152,65536}
  export TREE_CTXS=${TREE_CTXS:-8192,16384,32768,49152,65536}
  export TREE_SLICED=${TREE_SLICED:-24576,40960,57344}
  export KV_SEG=${KV_SEG:-8192,8192,16384,16384,16384}
  export OUT=${OUT:-$BASE/v8_g4_8_64k_with_48k_no_att_int8mm}
  export GW=${GW:-$BASE/v8_g4_8_64k_with_48k_no_att_int8mm_w}
  export LOG_DIR=${LOG_DIR:-$BASE/logs_g4_8_64k_with_48k}
else
  export V8_CTXS=${V8_CTXS:-8192,16384,32768,49152}
  export TREE_CTXS=${TREE_CTXS:-8192,16384,32768,49152}
  export TREE_SLICED=${TREE_SLICED:-24576,40960}
  export KV_SEG=${KV_SEG:-8192,8192,16384,16384}
  export OUT=${OUT:-$BASE/v8_g4_8_48k_no_att_int8mm}
  export GW=${GW:-$BASE/v8_g4_8_48k_no_att_int8mm_w}
  export LOG_DIR=${LOG_DIR:-$BASE/logs_g4_8_48k}
fi

if [ "$DRY_RUN" = "1" ]; then
  cat <<EOF
Bonsai 2.5 G4-8 48K export configuration (INCLUDE_64K=$INCLUDE_64K, EXPORT_ONLY=$EXPORT_ONLY):
  MODEL_DIR   = $MODEL_DIR
  EXP_DIR     = $EXP_DIR
  OUT         = $OUT
  GW          = $GW
  DRAFTER_OUT = $DRAFTER_OUT (variant=$DRAFTER_VARIANT, NO_HEAD=$DRAFTER_NO_HEAD)
  V8_CTXS     = $V8_CTXS
  TREE_CTXS   = $TREE_CTXS
  TREE_SLICED = $TREE_SLICED
  KV_SEG      = $KV_SEG
  ATT_INT8MM  = '$ATT_INT8MM'
  LOG_DIR     = $LOG_DIR
EOF
  exit 0
fi

if [ "$EXPORT_ONLY" = "1" ]; then
  PY=${PY:-/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python}
  BPY=${BPY:-/Users/anemll/SourceRelease/GITHUB/ML_playground/ane-vector-lut/coreai/.venv/bin/python}
  mkdir -p "$OUT" "$LOG_DIR"
  if [ ! -f "$OUT/head_T8.aimodel/main.hash" ] && [ -f "$BASE/v8_g4_8_96k_no_att_int8mm/head_T8.aimodel/main.hash" ]; then
    cp -R "$BASE/v8_g4_8_96k_no_att_int8mm/head_T8.aimodel" "$OUT/head_T8.aimodel"
  fi
  export V8_V02="$ROOT" MODEL="$MODEL_DIR" EMBED_NPY="$MODEL_DIR/embed_tokens_fp16.npy" EXPORT_DIR="$EXP_DIR"
  export KV_CACHE_DTYPE=kv8 KV_KEYS_T=1 ATT_S8_UNIT=0.25 ATT_S8B_UNIT=0.25 ATT_PF8_UNIT=0.015625
  export ATT_BLOCK=2048 ATT_BLOCK_PREFILL=4096 ATT_BLOCK_LONG=4096 ATT_LONG_FROM=131072
  export TPS=64 TPS_LONG=32 PREFILL_LONG_FROM=98304 ATT_BLOCK_PREFILL_LONG=8192
  export GDN_FAST=1 QCONV_INT8=0 V8_SPLIT=8192,9216 V8_ATTPROJ=1 TREE_FORM=${TREE_FORM:-corrx0}
  for f in $(seq ${FIRST:-0} ${LAST:-7}); do
    a=$((8 * f))
    n=$(printf "chunk_L%02d-%02d.aimodel" $a $((a + 7)))
    [ -f "$OUT/$n.info.json" ] && continue
    echo "$(date +%T) exporting chunk $f ($n) ..."
    "$BPY" -u "$ROOT/research/v8_prefill/v8/build_dec8t_chunk.py" "$OUT" $a 5,19,33,47,61 > "$LOG_DIR/build_chunk_${f}.log" 2>&1
    echo "$(date +%T) done chunk $f: $(tail -1 "$LOG_DIR/build_chunk_${f}.log")"
  done
  EXPORT_DIR="$EXP_DIR" HEAD_FILE="$OUT/head_T8.aimodel" "$PY" "$ROOT/research/v8_prefill/v8/dec8_manifest.py" "$OUT"
  "$PY" "$ROOT/research/v8_prefill/v8/dec8_srv_manifest.py" "$OUT"
  exit 0
fi

exec "$ROOT/scripts/bonsai25_v8_build.sh"
