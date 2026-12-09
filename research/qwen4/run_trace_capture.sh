#!/usr/bin/env bash
set -euo pipefail

DS4_DIR="/Users/anemll/SourceRelease/GITHUB/ML_playground/ds4"
MODEL="/Volumes/SSD4TB/Qwen4-35B-A3B/ds4/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf"
OUT="/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/results/ds4_m6"
mkdir -p "$OUT"

cd "$DS4_DIR"

echo "=== [1/3] Code trace (--nothink, 256 tok) ==="
DS4_METAL_STREAMING_EXPERT_TIMING_SUMMARY=1 \
DS4_QWEN4_ROUTER_TRACE="$OUT/trace_code256.bin" \
./ds4 -m "$MODEL" --ssd-streaming --ssd-streaming-cache-experts 6GB -c 4096 \
  --nothink --temp 0 --presence-penalty 0 -n 256 \
  -p "Implement a lock-free SPSC ring buffer in C11 with acquire/release atomics, cache-line padding, push/pop API, and unit tests for wraparound and full/empty edge cases." \
  > "$OUT/gen_code256_nothink.txt" 2> "$OUT/timing_code256.log"
tail -n 25 "$OUT/timing_code256.log"

echo "=== [2/3] Prose/Technical trace (--nothink, 256 tok) ==="
DS4_METAL_STREAMING_EXPERT_TIMING_SUMMARY=1 \
DS4_QWEN4_ROUTER_TRACE="$OUT/trace_prose256.bin" \
./ds4 -m "$MODEL" --ssd-streaming --ssd-streaming-cache-experts 6GB -c 4096 \
  --nothink --temp 0 --presence-penalty 0 -n 256 \
  -p "In three detailed paragraphs, explain why a B+ tree reduces the number of NVMe SSD reads compared to a binary search tree, include a concrete numerical example with 100 million keys and 16 KiB pages, and compare with LSM trees for write-heavy workloads." \
  > "$OUT/gen_prose256.txt" 2> "$OUT/timing_prose256.log"
tail -n 25 "$OUT/timing_prose256.log"

echo "=== [3/3] Reasoning/Math+Tool trace (thinking, 256 tok) ==="
DS4_METAL_STREAMING_EXPERT_TIMING_SUMMARY=1 \
DS4_QWEN4_ROUTER_TRACE="$OUT/trace_think256.bin" \
./ds4 -m "$MODEL" --ssd-streaming --ssd-streaming-cache-experts 6GB -c 4096 \
  --temp 0 --presence-penalty 0 -n 256 \
  -p "Design a memory-mapped SSD expert cache for a 40-layer MoE transformer with 256 experts per layer and top-8 routing under a strict 3.2 GB wired RAM cap. Derive the exact slot budget for 800 KiB vs 1.16 MiB experts, analyze Belady vs LRU eviction, and output a structured JSON config." \
  > "$OUT/gen_think256.txt" 2> "$OUT/timing_think256.log"
tail -n 25 "$OUT/timing_think256.log"

ls -lh "$OUT"/trace_*.bin
