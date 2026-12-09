#!/usr/bin/env bash
set -u

LLAMA_BIN="/Volumes/SSD4TB/src/llama.cpp/build/bin"
MODEL="/Volumes/SSD4TB/Qwen4-35B-A3B/ista_iq2s/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
PLE="/Volumes/SSD4TB/Qwen4-35B-A3B/engram/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"
MTP="/Volumes/SSD4TB/Qwen4-35B-A3B/mtp/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf"
OUT="/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/results/ista_m6"
mkdir -p "$OUT"

PROMPT_CODE="Implement a lock-free SPSC ring buffer in C11 with acquire/release atomics, cache-line padding, push/pop API, and unit tests for wraparound and full/empty edge cases."
PROMPT_PROSE="In three detailed paragraphs, explain why a B+ tree reduces the number of NVMe SSD reads compared to a binary search tree, include a concrete numerical example with 100 million keys and 16 KiB pages, and compare with LSM trees for write-heavy workloads."

echo "=== [1/4] ISTA 2.75b + IQ4_NL PLE (Code, 256 tok, NO MTP, solo) ==="
"$LLAMA_BIN/llama-cli" \
  -m "$MODEL" --ple "$PLE" -lzm on \
  -ngl 999 -fa on -c 4096 -ot 'per_layer_token_embd=CPU' \
  -st --reasoning off --temp 0 --repeat-penalty 1.0 --presence-penalty 0.0 \
  --no-display-prompt -n 256 -p "$PROMPT_CODE" \
  > "$OUT/code_nomtp.txt" 2> "$OUT/code_nomtp.err"
grep -E "Prompt:|Generation:|draft|accept" "$OUT/code_nomtp.txt" "$OUT/code_nomtp.err" || true

echo "=== [2/4] ISTA 2.75b + IQ4_NL PLE + Dec 7 MTP Q4_K (Code, 256 tok, draft=3) ==="
"$LLAMA_BIN/llama-cli" \
  -m "$MODEL" --ple "$PLE" -lzm on -md "$MTP" \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  -ngl 999 -fa on -c 4096 -ot 'per_layer_token_embd=CPU' \
  -st --reasoning off --temp 0 --repeat-penalty 1.0 --presence-penalty 0.0 \
  --no-display-prompt --verbose -n 256 -p "$PROMPT_CODE" \
  > "$OUT/code_mtp3_dec7.txt" 2> "$OUT/code_mtp3_dec7.err"
grep -iE "Prompt:|Generation:|draft|accept|specul|eval time" "$OUT/code_mtp3_dec7.txt" "$OUT/code_mtp3_dec7.err" | tail -n 25 || true

echo "=== [3/4] ISTA 2.75b + IQ4_NL PLE (Prose, 256 tok, NO MTP, solo) ==="
"$LLAMA_BIN/llama-cli" \
  -m "$MODEL" --ple "$PLE" -lzm on \
  -ngl 999 -fa on -c 4096 -ot 'per_layer_token_embd=CPU' \
  -st --reasoning off --temp 0 --repeat-penalty 1.0 --presence-penalty 0.0 \
  --no-display-prompt -n 256 -p "$PROMPT_PROSE" \
  > "$OUT/prose_nomtp.txt" 2> "$OUT/prose_nomtp.err"
grep -E "Prompt:|Generation:|draft|accept" "$OUT/prose_nomtp.txt" "$OUT/prose_nomtp.err" || true

echo "=== [4/4] ISTA 2.75b + IQ4_NL PLE + Dec 7 MTP Q4_K (Prose, 256 tok, draft=3) ==="
"$LLAMA_BIN/llama-cli" \
  -m "$MODEL" --ple "$PLE" -lzm on -md "$MTP" \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  -ngl 999 -fa on -c 4096 -ot 'per_layer_token_embd=CPU' \
  -st --reasoning off --temp 0 --repeat-penalty 1.0 --presence-penalty 0.0 \
  --no-display-prompt --verbose -n 256 -p "$PROMPT_PROSE" \
  > "$OUT/prose_mtp3_dec7.txt" 2> "$OUT/prose_mtp3_dec7.err"
grep -iE "Prompt:|Generation:|draft|accept|specul|eval time" "$OUT/prose_mtp3_dec7.txt" "$OUT/prose_mtp3_dec7.err" | tail -n 25 || true
