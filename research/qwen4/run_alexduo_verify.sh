#!/usr/bin/env bash
set -euo pipefail

DEV="${IOS_DEVICE_UDID:?Set IOS_DEVICE_UDID to your A20 Pro iPhone UDID}"
BUNDLE="com.anemll.qwen4phoneverify"
OUT="/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/results/alexduo_real"
mkdir -p "$OUT"

run_case() {
  local name="$1"
  shift
  echo "================ ALEXDUO CASE: $name ================"
  xcrun devicectl device process launch --device "$DEV" --console --terminate-existing "$BUNDLE" -- "$@" -autoexit \
    2>&1 | tee "$OUT/${name}.log"
}

# 1. Pure -cmoe baseline (moe_cache_mib=0, mmap, minimal footprint)
run_case "c1_cmoe_nocache_mmap" -n 32 -c 1024 -t 4 -cpu_moe 1 -cpu_embd 1 -moe_cache_mib 0 -runs 2

# 2. Upstream llama.cpp GPU MoE Cache 2600 MiB + iOS F_NOCACHE direct I/O
run_case "c2_cache2600_fnocache" -n 48 -c 1024 -t 4 -cpu_moe 1 -cpu_embd 1 -moe_cache_mib 2600 -direct_io 1 -runs 2

# 3. Apples-to-apples comparison: GPU MoE Cache 2600 MiB + mmap (direct_io=0)
run_case "c3_cache2600_mmap" -n 48 -c 1024 -t 4 -cpu_moe 1 -cpu_embd 1 -moe_cache_mib 2600 -direct_io 0 -runs 2

# 4. Sustained 128-token decode at safe 3200 MiB GPU MoE Cache + iOS F_NOCACHE
run_case "c4_cache3200_fnocache_128tok" -n 128 -c 2048 -t 4 -cpu_moe 1 -cpu_embd 1 -moe_cache_mib 3200 -direct_io 1 -runs 2
