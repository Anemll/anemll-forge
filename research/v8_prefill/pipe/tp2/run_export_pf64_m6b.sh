#!/bin/zsh
# Option B (Unified TP2 Prefill T=64 + Decode T=8/T=16) shared-weight ANE FFN re-export on m6b.
# Exports ONLY the 16 ANE FFN .aimodel packages (with shared-weight ffn_L{i}_T8, T16, T64)
# into a separate output directory (default: ~/tp2/model64_sa_4k_pf64) and symlinks unchanged
# gpu/ weights + head_tp{0,1}_half.aimodel from ~/tp2/model64_sa_4k.
# NEVER modifies live ~/tp2/model64_sa_4k!
set -euo pipefail

OUT="${1:-$HOME/tp2/model64_sa_4k_pf64}"
SRC="${2:-$HOME/tp2/model64_sa_4k}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-$HOME/tp2_mlp/venv/bin/python}"
if [ ! -x "$PY" ]; then PY="$(which python3)"; fi

echo "[export_pf64] OUT=$OUT  SRC=$SRC  PY=$PY"
"$PY" "$SCRIPT_DIR/export_tp2_64l.py" --out "$OUT" --link-from "$SRC"

for c in 0 1 2 3 4 5 6 7; do
    echo "[export_pf64] === chunk $c / 7 ==="
    "$PY" "$SCRIPT_DIR/export_tp2_64l.py" --out "$OUT" --chunk "$c" --with-t64 --ane-only
done

"$PY" "$SCRIPT_DIR/export_tp2_64l.py" --out "$OUT" --finalize
echo "[export_pf64] DONE -> $OUT"
ls -lh "$OUT/tp0/ane/" "$OUT/tp1/ane/" | head -n 40
