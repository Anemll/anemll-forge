#!/bin/zsh
# Build & compile all 8 shared-weight 8-layer packages (L00-63) for m6-batch-c1.
# Sequential (PAR=1) to stay comfortably within 32 GiB RAM with zero swap.
# Defaults: BATCH_SIZES=2,4 INCLUDE_TREE=1 INCLUDE_PREFILL=0 (10 entries/chunk, ~1 min trace + ~20s compile).
set -euo pipefail

ROOT=${0:a:h:h:h:h}
OUT=${OUT:-/Volumes/SSD4TB/anemll-forge-research/m6-batch-c1}
EXPORT_DIR=${EXPORT_DIR:-/Volumes/SSD4TB/anemll-forge-research/exports/release_vq3pA_c1}
MODEL=${MODEL:-/Volumes/SSD4TB/Qwen3.8-27B}
TAPS=${TAPS:-5,19,33,47,61}
BATCH_SIZES=${BATCH_SIZES:-2,4}
INCLUDE_TREE=${INCLUDE_TREE:-1}
INCLUDE_PREFILL=${INCLUDE_PREFILL:-0}
GUARD=${GUARD:-20}

BPY=/Users/anemll/SourceRelease/GITHUB/ML_playground/ane-vector-lut/coreai/.venv/bin/python
PY=$ROOT/.venv/bin/python
BUILDER=$ROOT/research/v8_prefill/v8/build_dec_batch_chunk.py

mkdir -p "$OUT/logs"

free_gib() { df -k / | tail -1 | awk '{printf "%d", $4 / 1048576}'; }

export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2
export ANE_BONDED_GUARD=/Users/anemll/SourceRelease/GITHUB/ML_playground/ane-bonded-guard

echo "[$(date +%T)] m6-batch-c1 build start -> $OUT (BATCH_SIZES=$BATCH_SIZES TREE=$INCLUDE_TREE PREFILL=$INCLUDE_PREFILL, free $(free_gib) GiB)"

for f in 0 1 2 3 4 5 6 7; do
  a=$((8 * f))
  name=$(printf "chunk_L%02d-%02d.aimodel" $a $((a + 7)))
  if [ ! -f "$OUT/$name.info.json" ]; then
    echo "[$(date +%T)] [$((f+1))/8] tracing $name ..."
    EXPORT_DIR="$EXPORT_DIR" MODEL="$MODEL" \
      BATCH_SIZES="$BATCH_SIZES" INCLUDE_TREE="$INCLUDE_TREE" INCLUDE_PREFILL="$INCLUDE_PREFILL" \
      "$BPY" -u "$BUILDER" "$OUT" "$a" "$TAPS" > "$OUT/logs/trace_$f.log" 2>&1
    echo "[$(date +%T)] [$((f+1))/8] traced: $(tail -n 1 "$OUT/logs/trace_$f.log")"
  else
    echo "[$(date +%T)] [$((f+1))/8] skip trace $name (already exists)"
  fi

  avail=$(free_gib)
  if [ "$avail" -lt "$GUARD" ]; then
    echo "[$(date +%T)] ABORT: internal free ${avail} GiB < guard ${GUARD} GiB"
    exit 3
  fi
  "$PY" -u - "$ROOT" "$OUT/$name" <<'PYEOF'
import sys, time
from pathlib import Path
root, pkg = Path(sys.argv[1]), Path(sys.argv[2])
sys.path[:0] = [str(root / "coreai"), str(root / "scripts"), str(root / "coreai/swift_bridge")]
import ane_guard
ane_guard.ensure(2, print)
import coreai_bridge as CB
t0 = time.time()
m = CB.Model(pkg, compute="ane")
fn = m.function("dva_B4")
ins = {k: fn.buffer("input", k) for k in fn.input_names}
outs = {k: fn.buffer("output", k) for k in fn.output_names}
p = CB.Plan([fn.bind(ins, outs)])
p.run()
t1 = time.perf_counter()
p.run()
ms = (time.perf_counter() - t1) * 1e3
assert ms < 50.0, f"{pkg.name} dva_B4 fell back to CPU ({ms:.1f} ms)!"
print(f"  [{pkg.name}] ANE compiled/loaded in {time.time()-t0:.1f}s | dva_B4={ms:.2f} ms [ANE OK]", flush=True)
PYEOF
done

"$PY" -u - "$OUT" "$EXPORT_DIR" "$TAPS" <<'PYEOF'
import json, sys
from pathlib import Path
out, exp, taps = Path(sys.argv[1]), sys.argv[2], [int(x) for x in sys.argv[3].split(",") if x]
files = []
for f in range(8):
    a = 8 * f
    nm = f"chunk_L{a:02d}-{a+7:02d}.aimodel"
    info = json.loads((out / f"{nm}.info.json").read_text())
    files.append(info)
common_bs = sorted(set.intersection(*(set(x["batch_sizes"]) for x in files)))
man = {
    "version": "m6_batch_v1",
    "export": exp,
    "taps": taps,
    "batch_sizes": common_bs,
    "include_tree": all(x.get("include_tree", False) for x in files),
    "include_prefill": all(x.get("include_prefill", False) for x in files),
    "n_layers": 64,
    "chunks": [{"layers": [4 * ci, 4 * ci + 3]} for ci in range(16)],
    "packages": files,
}
(out / "manifest.json").write_text(json.dumps(man, indent=2))
print(f"wrote {out / 'manifest.json'} ({len(files)} packages, batch_sizes={common_bs}, {sum(x['mb'] for x in files)} MB total)")
PYEOF
echo "[$(date +%T)] m6-batch-c1 build COMPLETE (internal free $(free_gib) GiB)"
