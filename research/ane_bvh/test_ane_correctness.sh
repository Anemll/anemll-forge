#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

DEPTH=${DEPTH:-3}
RAYS_LIST=${RAYS_LIST:-${RAYS:-"4 8 16"}}
PATTERNS=${PATTERNS:-"vertical oblique root-miss"}
REPEATS=${REPEATS:-7}
TRAVERSAL=${TRAVERSAL:-masked}
PURGE_MODEL_CACHE=${PURGE_MODEL_CACHE:-1}

if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
  echo "ANE correctness suite requires Apple Silicon macOS; current host: $(uname -s)/$(uname -m)" >&2
  exit 2
fi
./build.sh

run_case() {
  local model=$1 rays=$2 pattern=$3 mode=$4
  local log
  log=$(mktemp)
  local status=0
  if [[ "$PURGE_MODEL_CACHE" == "1" ]]; then
    ANE_BVH_PURGE_MODEL_CACHE=1 ANE_BVH_RAY_PATTERN="$pattern" ./ane_bvh "$model" "$DEPTH" ane 1 "$REPEATS" "$mode" 1 >"$log" 2>&1 || status=$?
  else
    ANE_BVH_RAY_PATTERN="$pattern" ./ane_bvh "$model" "$DEPTH" ane 1 "$REPEATS" "$mode" 1 >"$log" 2>&1 || status=$?
  fi
  if (( status == 0 )); then
    if ! rg -q 'parity=true' "$log"; then
      cat "$log" >&2
      rm -f "$log"
    echo "ANE correctness case did not report parity=true: rays=$rays pattern=$pattern mode=$mode" >&2
      return 1
    fi
    cat "$log"
  else
    cat "$log" >&2
    rm -f "$log"
    echo "ANE correctness case failed (exit=$status): depth=$DEPTH rays_per_task=$rays pattern=$pattern mode=$mode traversal=$TRAVERSAL" >&2
    return "$status"
  fi
  rm -f "$log"
}

failures=0
passed=0
for rays in $RAYS_LIST; do
  model=${MODEL:-artifacts/ane_bvh_d${DEPTH}_r${rays}_${TRAVERSAL}.aimodel}
  if [[ ! -f "$model" ]]; then
    ../../.venv-bvh313/bin/python build.py --depth "$DEPTH" --rays "$rays" --traversal "$TRAVERSAL" --out "$model"
  fi
  echo "ANE correctness cases: depth=$DEPTH rays_per_task=$rays traversal=$TRAVERSAL model=$model"
  for pattern in $PATTERNS; do
    for mode in single dual multi:4; do
      if run_case "$model" "$rays" "$pattern" "$mode"; then
        passed=$((passed + 1))
      else
        failures=$((failures + 1))
      fi
    done
  done
done
echo "ANE correctness matrix summary: passed=$passed failed=$failures (rays_per_task: $RAYS_LIST; patterns: $PATTERNS; modes: single, dual, multi:4; purge_model_cache=$PURGE_MODEL_CACHE)"
if (( failures > 0 )); then exit 1; fi
echo "Every CoreAI result matched the independent Swift scalar oracle."
