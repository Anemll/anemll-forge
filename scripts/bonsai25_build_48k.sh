#!/bin/zsh
# Export and compile a Ternary-Bonsai-2.5-27B G4-8 Core AI build with a native 48K KV segment
# (for Apple M6 16 GB testing alongside --ctx 32K and full 64K).
#
# By default, builds a standalone 48K target (4 KV segments: 8K+8K+16K+16K = 48K, no 64K scratch).
# Set INCLUDE_64K=1 to build a 64K target with a native 48K segment (5 KV segments: 8K+8K+16K+16K+16K = 64K),
# which lets 16 GB users run `python forge.py compile --build <OUT> --ctx 48K` or `--ctx 32K`.
#
# Usage:
#   scripts/bonsai25_build_48k.sh --dry-run
#   BASE=/Volumes/SSD4TB/anemll-forge-research/bonsai25 scripts/bonsai25_build_48k.sh
#   INCLUDE_64K=1 scripts/bonsai25_build_48k.sh
set -euo pipefail

ROOT=${ROOT:-${0:a:h:h}}
BASE=${BASE:-/Volumes/SSD4TB/anemll-forge-research/bonsai25}
INCLUDE_64K=${INCLUDE_64K:-0}
DRY_RUN=0

for arg in "$@"; do
  case "$arg" in
    --dry-run|-n) DRY_RUN=1 ;;
    --include-64k) INCLUDE_64K=1 ;;
    --help|-h)
      sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg (use --dry-run, --include-64k, or --help)" >&2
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
Bonsai 2.5 G4-8 48K export configuration (INCLUDE_64K=$INCLUDE_64K):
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

exec "$ROOT/scripts/bonsai25_v8_build.sh"
