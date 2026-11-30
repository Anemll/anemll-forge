#!/bin/zsh
# Single-Mac V8 ANE+GPU hybrid build for Ternary-Bonsai-2.5-27B (G4-1 manifest_B_5.14GiB + G4-2 QAT overlay + G4-3 DFlash2 drafter).
# Everything (build packages, GPU tables, drafter, logs) stays on /Volumes/SSD4TB; internal disk is guarded >= GUARD GiB
# (default 15 GiB) before and during every ANE compile. Never touches live port 8765.
#
# Usage:
#   BASE=/Volumes/SSD4TB/anemll-forge-research/bonsai25 scripts/bonsai25_v8_build.sh
set -euo pipefail

ROOT=${ROOT:-${0:a:h:h}}
BASE=${BASE:-/Volumes/SSD4TB/anemll-forge-research/bonsai25}
MODEL_DIR=${MODEL_DIR:-$BASE/model}
EXP_DIR=${EXP_DIR:-$BASE/export/bonsai25_mB_s600}
OUT=${OUT:-$BASE/v8_dec8ts}
GW=${GW:-$BASE/v8_dec8ts_w}
DRAFTER_VARIANT=${DRAFTER_VARIANT:-m6_all3_gptq}
DRAFTER_NO_HEAD=${DRAFTER_NO_HEAD:-0}
DRAFTER_SRC_BF16=${DRAFTER_SRC_BF16:-$BASE/g4_3/drafter_bf16_best}
DRAFTER_SRC_Q=${DRAFTER_SRC_Q:-$BASE/g4_3/drafter_${DRAFTER_VARIANT}}
HEAD_NORMW_SRC=${HEAD_NORMW_SRC:-$DRAFTER_SRC_Q/head_normw_fp16.npy}
DRAFTER_OUT=${DRAFTER_OUT:-$BASE/drafter_${DRAFTER_VARIANT}}
LOG_DIR=${LOG_DIR:-$BASE/logs}
GUARD=${GUARD:-15}
NEED=$((GUARD + 3))

PY=${PY:-/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python}
BPY=${BPY:-/Users/anemll/SourceRelease/GITHUB/ML_playground/ane-vector-lut/coreai/.venv/bin/python}
WD=${WD:-/Volumes/SSD4TB/anemll-forge-research/tools/swap_watchdog.sh}
HWX_PARSING=${HWX_PARSING:-/Users/anemll/Documents/Codex/ios-prefill-20261030/v8_work/hwx/src/hwx_dump/hwx_parsing}

export V8_V02=$ROOT
export MODEL=$MODEL_DIR
export EMBED_NPY=$MODEL_DIR/embed_tokens_fp16.npy
export EXPORT_DIR=$EXP_DIR
export TREE_FORM=${TREE_FORM:-corrx0}
export V8_CTXS=${V8_CTXS:-8192,16384,32768,65536,98304}
export TREE_CTXS=${TREE_CTXS:-8192,16384,32768,65536}
export TREE_SLICED=${TREE_SLICED:-24576,40960,49152,57344}
export KV_SEG=${KV_SEG:-8192,8192,16384,32768,32768}
export ATT_INT8MM=${ATT_INT8MM-s8,s8b,sm8,pvf8}
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2

mkdir -p "$OUT" "$GW" "$DRAFTER_OUT" "$LOG_DIR"
GL=$LOG_DIR/build_v8.log
STOPF=$LOG_DIR/guard.stop
rm -f "$STOPF"

free_gib() { df -k / | tail -1 | awk '{printf "%.1f", $4 / 1048576}'; }
glog() { echo "$(date +%T) internal free $(free_gib) GiB | $*" | tee -a "$GL"; }
check_guard() {
  local need=${1:-$NEED}
  local fg=$(free_gib)
  awk -v f="$fg" -v n="$need" 'BEGIN { exit !(f >= n) }'
}

glog "start Bonsai 2.5 single-Mac V8 build: OUT=$OUT GW=$GW EXP=$EXP_DIR MODEL=$MODEL_DIR DRAFTER=$DRAFTER_VARIANT"

# 1. Build head_T8.aimodel (2x16 vector LUT + Prism online input rotation)
if [ ! -f "$OUT/head_T8.aimodel/main.hash" ]; then
  glog "exporting head_T8.aimodel ..."
  env MODEL="$MODEL_DIR" EXPORT_DIR="$EXP_DIR" OUT="$OUT" KV_CACHE_DTYPE=fp16 \
    nice -n 10 "$BPY" -u "$ROOT/coreai/qwen38_coreai_build.py" head --kv-cache-dtype fp16 \
    > "$LOG_DIR/build_head.log" 2>&1
  # qwen38_coreai_build.py writes into $OUT/<export_name>/head_T8.aimodel when OUT is parent; relocate if needed
  if [ ! -f "$OUT/head_T8.aimodel/main.hash" ] && [ -f "$OUT/${EXP_DIR:t}/head_T8.aimodel/main.hash" ]; then
    mv "$OUT/${EXP_DIR:t}/head_T8.aimodel" "$OUT/head_T8.aimodel"
    rmdir "$OUT/${EXP_DIR:t}" 2>/dev/null || true
  fi
  [ -f "$OUT/head_T8.aimodel/main.hash" ] || { glog "ERROR: head_T8.aimodel missing"; exit 1; }
  glog "head_T8.aimodel exported ($(du -sh "$OUT/head_T8.aimodel" | cut -f1))"
fi

# 2. Export & compile the 8 chunks (layers 0..63, 8 layers per package)
for f in $(seq ${FIRST:-0} ${LAST:-7}); do
  a=$((8 * f))
  n=$(printf "chunk_L%02d-%02d.aimodel" $a $((a + 7)))
  if [ ! -f "$OUT/$n.info.json" ]; then
    glog "exporting chunk $f ($n) ..."
    env V8_V02="$ROOT" KV_CACHE_DTYPE=kv8 KV_KEYS_T=1 ATT_INT8MM="$ATT_INT8MM" \
      ATT_S8_UNIT=0.25 ATT_S8B_UNIT=0.25 ATT_PF8_UNIT=0.015625 \
      ATT_BLOCK=2048 ATT_BLOCK_PREFILL=4096 ATT_BLOCK_LONG=4096 ATT_LONG_FROM=131072 \
      TPS=64 TPS_LONG=32 PREFILL_LONG_FROM=98304 ATT_BLOCK_PREFILL_LONG=8192 \
      GDN_FAST=1 QCONV_INT8=0 KV_SEG="$KV_SEG" \
      V8_CTXS="$V8_CTXS" TREE_CTXS="$TREE_CTXS" \
      V8_SPLIT=8192,9216 V8_ATTPROJ=1 TREE_FORM="$TREE_FORM" TREE_SLICED="$TREE_SLICED" \
      EXPORT_DIR="$EXP_DIR" MODEL="$MODEL_DIR" \
      nice -n 10 "$BPY" -u "$ROOT/research/v8_prefill/v8/build_dec8t_chunk.py" "$OUT" $a 5,19,33,47,61 \
      > "$LOG_DIR/build_chunk_${f}.log" 2>&1 &
    BP=$!
    [ -x "$WD" ] && "$WD" $BP 2048 "$LOG_DIR/wd_build_chunk_${f}.log" >/dev/null 2>&1 &
    wait $BP || { glog "ERROR: export chunk $f failed (see $LOG_DIR/build_chunk_${f}.log)"; exit 1; }
    glog "exported chunk $f: $(tail -1 "$LOG_DIR/build_chunk_${f}.log")"
  fi

  if ! check_guard "$NEED"; then
    glog "PAUSED before compile $f: free $(free_gib) GiB < ${NEED} GiB guard"
    exit 3
  fi
  env EXPORT_DIR="$EXP_DIR" HEAD_FILE="$OUT/head_T8.aimodel" \
    "$PY" "$ROOT/research/v8_prefill/v8/dec8_manifest.py" "$OUT" >> "$GL" 2>&1
  glog "compiling packages 0..$f ..."
  env MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 \
    nice -n 10 "$PY" "$ROOT/forge.py" compile --build "$OUT" \
    > "$LOG_DIR/compile_chunk_${f}.log" 2>&1 &
  CP=$!
  [ -x "$WD" ] && "$WD" $CP 2048 "$LOG_DIR/wd_compile_chunk_${f}.log" >/dev/null 2>&1 &
  while kill -0 $CP 2>/dev/null; do
    if ! check_guard "$GUARD"; then
      glog "BELOW ${GUARD} GiB guard during compile $f: stopping pid $CP"
      touch "$STOPF"
      kill -TERM $CP 2>/dev/null || true
      wait $CP 2>/dev/null || true
      exit 3
    fi
    sleep 15
  done
  wait $CP || { glog "ERROR: compile $f failed (see $LOG_DIR/compile_chunk_${f}.log)"; exit 1; }
  glog "compiled packages 0..$f: $(grep -E 'done in|compiled|cached' "$LOG_DIR/compile_chunk_${f}.log" | tail -1 | cut -c1-120)"
done

# 3. Extract V8 GPU mixer tables from compiled HWX (PREP_NO_FFN=1, explicit rotation_signs, FP16 k/v from 2x16)
glog "building V8 GPU mixer tables -> $GW ..."
env V8_V02="$ROOT" PREP_NO_FFN=1 EXPORT_DIR="$EXP_DIR" MODEL="$MODEL_DIR" HWX_PARSING="$HWX_PARSING" \
  nice -n 10 "$BPY" -u "$ROOT/research/v8_prefill/pipe/prep_engine_par.py" "$OUT" "$GW" 2048 4 \
  > "$LOG_DIR/prep_gpu_tables.log" 2>&1
"$PY" - "$GW/manifest.json" <<'PY'
import json, os, re, sys
p = sys.argv[1]
s = open(p).read()
hwx = sorted(set(re.findall(r'"(/[^"]*model\.hwx)"', s)))
missing = [x for x in hwx if not os.path.exists(x)]
print(f"{p}: {len(hwx)} HWX files referenced, missing {len(missing)}")
assert len(hwx) == 8 and not missing, (len(hwx), missing)
PY

# 4. Write server manifest (16 logical 4-layer chunks over 8 packages)
"$PY" "$ROOT/research/v8_prefill/v8/dec8_srv_manifest.py" "$OUT" | tee -a "$GL"

# 5. Build & compile G4-3 DFlash2 drafter (MASK_SCALE=1.0, DRAFTER_NO_HEAD=0 fused or 1 shared head_T8)
if [ "$DRAFTER_NO_HEAD" = 1 ]; then
  DRAFTER_PKG_NAME="dflash2_lut4_gptq_nohead.aimodel"
else
  DRAFTER_PKG_NAME="dflash2_lut4_gptq.aimodel"
fi
glog "building G4-3 DFlash2 drafter ($DRAFTER_VARIANT, NO_HEAD=$DRAFTER_NO_HEAD, MASK_SCALE=1.0) -> $DRAFTER_OUT ..."
cp -f "$DRAFTER_SRC_Q/config.json" "$DRAFTER_OUT/config.json"
cp -f "$HEAD_NORMW_SRC" "$DRAFTER_OUT/head_normw_fp16.npy"
# Compact 2-key selector.safetensors (required by hf_release.check_selector)
"$PY" - "$DRAFTER_SRC_Q/selector_bf16.safetensors" "$DRAFTER_OUT/selector.safetensors" <<'PY'
import sys
from safetensors.torch import load_file, save_file
src, dst = sys.argv[1], sys.argv[2]
sd = load_file(src)
keep = {k: sd[k].contiguous() for k in (
    "candidate_selector.predecessor_codebook",
    "candidate_selector.successor_codebook",
)}
assert len(keep) == 2, list(sd.keys())
save_file(keep, dst)
print(f"wrote compact 2-key {dst} ({ {k: (tuple(v.shape), str(v.dtype)) for k, v in keep.items()} })")
PY

if [ ! -f "$DRAFTER_OUT/$DRAFTER_PKG_NAME/main.hash" ]; then
  env DRAFTER="$DRAFTER_SRC_BF16" DRAFT_EXPORT="$DRAFTER_SRC_Q" \
    TARGET_EXPORT="$EXP_DIR" HEAD_EXPORT="$EXP_DIR/lm_head.safetensors" \
    EXPORT_DIR="$EXP_DIR" MODEL="$MODEL_DIR" \
    OUT="$DRAFTER_OUT" NO_HEAD="$DRAFTER_NO_HEAD" MASK_SCALE=1.0 \
    nice -n 10 "$BPY" -u "$ROOT/coreai/dflash2_coreai_build.py" \
    > "$LOG_DIR/build_drafter_${DRAFTER_VARIANT}.log" 2>&1
  glog "drafter exported: $(tail -1 "$LOG_DIR/build_drafter_${DRAFTER_VARIANT}.log")"
fi

if ! check_guard "$NEED"; then
  glog "PAUSED before drafter compile: free $(free_gib) GiB < ${NEED} GiB guard"
  exit 3
fi
glog "compiling drafter $DRAFTER_OUT/$DRAFTER_PKG_NAME ..."
env MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 \
  nice -n 10 "$PY" "$ROOT/forge.py" compile --build "$OUT" \
  --draft "$DRAFTER_OUT/$DRAFTER_PKG_NAME" \
  > "$LOG_DIR/compile_drafter_${DRAFTER_VARIANT}.log" 2>&1
glog "Bonsai 2.5 single-Mac V8 build COMPLETE! build=$(du -sh "$OUT" | cut -f1) gw=$(du -sh "$GW" | cut -f1) drafter=$(du -sh "$DRAFTER_OUT" | cut -f1)"
