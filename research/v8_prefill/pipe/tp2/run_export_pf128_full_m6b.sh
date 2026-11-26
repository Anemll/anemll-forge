#!/bin/zsh
# Full-ANE Prefill (8K R0 + 9K R1 at T=128 & T=64; 0K GPU FFN during prefill!) shared-weight re-export on m6b.
# Keeps decode T=8/T=16 (4K R0 + 5K R1 ANE || 4K GPU) 100% identical and shares m_lo weights inside each .aimodel!
# Symlinks unchanged gpu/ weights + head_tp{0,1}_half.aimodel from ~/tp2/model64_sa_4k.
set -euo pipefail

OUT="${1:-$HOME/tp2/model64_sa_4k_pf128}"
SRC="${2:-$HOME/tp2/model64_sa_4k}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-$HOME/tp2_mlp/venv/bin/python}"
if [ ! -x "$PY" ]; then PY="$(which python3)"; fi

echo "[export_pf128_full] OUT=$OUT  SRC=$SRC  PY=$PY"
"$PY" "$SCRIPT_DIR/export_tp2_64l.py" --out "$OUT" --link-from "$SRC"

for c in 0 1 2 3 4 5 6 7; do
    echo "[export_pf128_full] === chunk $c / 7 ==="
    "$PY" "$SCRIPT_DIR/export_tp2_64l.py" --out "$OUT" --chunk "$c" --with-pf128-full --ane-only
done

"$PY" "$SCRIPT_DIR/export_tp2_64l.py" --out "$OUT" --finalize
echo "[export_pf128_full] DONE -> $OUT"
ls -lh "$OUT/tp0/ane/" "$OUT/tp1/ane/" | head -n 40
