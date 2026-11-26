#!/bin/zsh
# Option B (Unified Two-Mac TP2 Prefill T=64 + TP2 Decode): starts v8_server.py in TP2_ONLY=1 mode.
# Skips loading build_sa (11.6 GiB) and V8Prefill (2.5 GiB + 3.0 GiB KV) on m6; requires workers
# started with T=64 shared-weight .aimodel packages (model64_sa_4k_pf64).
# Rollback: stop this server and run start_tp2.sh (side-by-side) or start_dual.sh.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PIPE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
# Default to internal SSD served checkpoint & drafter (avoids exFAT SSD4TB mmap SIGBUS, de4d9fd)
B="${B:-/Users/anemll/Models/anemll-forge-qwen3.8-27B-192K}"
BUILD="${BUILD:-$B/coreai/m6-192k}"
PY="${PY:-/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python}"

exec env \
  TP2_ONLY=1 \
  TP2_VERIFY=1 \
  TP2_TREE="${TP2_TREE:-1}" \
  TP2_SAMPLED="${TP2_SAMPLED:-1}" \
  TP2_SOCK="${TP2_SOCK:-/tmp/tp2_worker_r0.sock}" \
  TP2_CTRL_SHM="${TP2_CTRL_SHM:-/tp2_ctrl_r0}" \
  DRAFT_RING_SNAP="${DRAFT_RING_SNAP:-fix}" \
  NGRAM_DRAFT="${NGRAM_DRAFT:-0}" \
  "$PY" "$PIPE_DIR/v8_server.py" \
  --hf "$B/model" \
  --model-dir "$BUILD" \
  --ctx "${CTX:-98304}" \
  --host 127.0.0.1 \
  --port "${PORT:-8765}" \
  --runtime coreai \
  --kv-cache-dtype auto \
  --draft "$B/drafter/all3/dflash2_lut4_gptq_nohead.aimodel" \
  --drafter "$B/drafter/all3" \
  "$@"
