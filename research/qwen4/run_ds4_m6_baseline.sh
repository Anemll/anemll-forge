#!/usr/bin/env zsh
# Run upstream ds4 Qwen4-35B-A3B M6 baseline:
#   1. Inspect GGUF & run decode-consistency parity check
#   2. Capture real routed-expert locality / cache-simulation JSON (--expert-profile)
#   3. Benchmark resident vs --ssd-streaming (2GB / 3GB / 4GB wired expert cache budgets)
#   4. Save full next-token logits reference (--dump-logits) for future 2-bit/VQ KL comparison
set -euo pipefail

DS4_DIR="/Users/anemll/SourceRelease/GITHUB/ML_playground/ds4"
MODEL="/Volumes/SSD4TB/Qwen4-35B-A3B/ds4/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf"
OUT_DIR="/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/results/ds4_m6"
mkdir -p "$OUT_DIR"

if [[ ! -f "$MODEL" ]]; then
  echo "Model not found yet: $MODEL" >&2
  exit 1
fi

echo "=== 1. Model inspect ==="
"$DS4_DIR/ds4" -m "$MODEL" --inspect | tee "$OUT_DIR/inspect.txt"

echo "\n=== 2. Decode consistency (8 tokens) + reference logits ==="
"$DS4_DIR/ds4" -m "$MODEL" -p "Write a C function for binary search on a sorted int array:" \
  --temp 0 --presence-penalty 0 --decode-consistency 8 \
  --dump-logits "$OUT_DIR/ref_logits_code.json" | tee "$OUT_DIR/consistency.txt"

echo "\n=== 3. Real routed-expert locality profile (--expert-profile, coding + chat + reasoning) ==="
"$DS4_DIR/ds4" -m "$MODEL" \
  -p "Implement a lock-free SPSC ring buffer in C11 with acquire/release atomics, then explain memory ordering guarantees and test edge cases." \
  -n 256 --temp 0 --presence-penalty 0 \
  --expert-profile "$OUT_DIR/expert_profile_code256.json" | tee "$OUT_DIR/gen_code256.txt"

echo "\n=== 4. Throughput sweep: Resident vs SSD-Streaming (2GB / 3GB / 4GB expert cache) ==="
for MODE in "resident" "ssd_3gb" "ssd_2gb" "ssd_3gb_cold"; do
  echo "--- Mode: $MODE ---" | tee -a "$OUT_DIR/bench_sweep.txt"
  case "$MODE" in
    resident)
      "$DS4_DIR/ds4-bench" -m "$MODEL" --prompt-file "$DS4_DIR/speed-bench/promessi_sposi.txt" \
        --ctx-start 512 --ctx-max 2048 --gen-tokens 64 | tee -a "$OUT_DIR/bench_sweep.txt"
      ;;
    ssd_3gb)
      "$DS4_DIR/ds4-bench" -m "$MODEL" --ssd-streaming --ssd-streaming-cache-experts 3GB \
        --prompt-file "$DS4_DIR/speed-bench/promessi_sposi.txt" \
        --ctx-start 512 --ctx-max 2048 --gen-tokens 64 | tee -a "$OUT_DIR/bench_sweep.txt"
      ;;
    ssd_2gb)
      "$DS4_DIR/ds4-bench" -m "$MODEL" --ssd-streaming --ssd-streaming-cache-experts 2GB \
        --prompt-file "$DS4_DIR/speed-bench/promessi_sposi.txt" \
        --ctx-start 512 --ctx-max 2048 --gen-tokens 64 | tee -a "$OUT_DIR/bench_sweep.txt"
      ;;
    ssd_3gb_cold)
      "$DS4_DIR/ds4-bench" -m "$MODEL" --ssd-streaming --ssd-streaming-cold --ssd-streaming-cache-experts 3GB \
        --prompt-file "$DS4_DIR/speed-bench/promessi_sposi.txt" \
        --ctx-start 512 --ctx-max 2048 --gen-tokens 64 | tee -a "$OUT_DIR/bench_sweep.txt"
      ;;
  esac
done

echo "\nDone. Results in $OUT_DIR"
