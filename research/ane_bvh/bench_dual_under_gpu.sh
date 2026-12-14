#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ $# -lt 4 ]]; then
  echo "usage: bench_dual_under_gpu.sh <gpu-model.aimodel> <gpu-depth> <ane-model.aimodel> <ane-depth>" >&2
  exit 2
fi

GPU_MODEL=$1
GPU_DEPTH=$2
ANE_MODEL=$3
ANE_DEPTH=$4
GPU_WORKERS=${GPU_WORKERS:-12}
GPU_REPEATS=${GPU_REPEATS:-3000}
ANE_REPEATS=${ANE_REPEATS:-100}
WARMUP=${WARMUP:-5}

[[ -x ./ane_bvh ]] || ./build.sh
gpu_pids=()
cleanup() {
  for pid in "${gpu_pids[@]}"; do kill "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT INT TERM

for (( worker=0; worker<GPU_WORKERS; worker++ )); do
  ./ane_bvh "$GPU_MODEL" "$GPU_DEPTH" gpu "$WARMUP" "$GPU_REPEATS" single 0 >/dev/null 2>&1 &
  gpu_pids+=("$!")
done

echo "GPU CoreAI workers=$GPU_WORKERS repeats_each=$GPU_REPEATS depth=$GPU_DEPTH"
./ane_bvh "$ANE_MODEL" "$ANE_DEPTH" ane "$WARMUP" "$ANE_REPEATS" dual

for pid in "${gpu_pids[@]}"; do wait "$pid"; done
echo "GPU workers finished; GPU parity should be checked once separately before load runs"
