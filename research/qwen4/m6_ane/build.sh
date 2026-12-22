#!/usr/bin/env bash
# Build self-contained Qwen4-35B-A3B Hybrid ANE + Metal 4 engine
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

echo "[build] Validating & embedding standalone Metal 4 shaders (q4_moe_kernels + q4_dense_kernels)..."
if xcrun -sdk macosx metal --version >/dev/null 2>&1; then
  xcrun -sdk macosx metal -O3 -c "$SCRIPT_DIR/q4_moe_kernels.metal" -o "$SCRIPT_DIR/.q4_moe_check.air"
  xcrun -sdk macosx metal -O3 -c "$SCRIPT_DIR/q4_dense_kernels.metal" -o "$SCRIPT_DIR/.q4_dense_check.air"
  rm -f "$SCRIPT_DIR/.q4_moe_check.air" "$SCRIPT_DIR/.q4_dense_check.air"
else
  echo "[build] Note: offline 'metal' CLI toolchain not installed; skipping offline .air check (runtime Metal compiler will validate)."
fi

python3 - "$SCRIPT_DIR" <<'EOF'
import sys
from pathlib import Path
d = Path(sys.argv[1])
for metal_name, hdr_name, var_name, delim in [
    ("q4_moe_kernels.metal",   "q4_moe_kernels_src.h",   "kQ4MoeMetalSource",   "Q4MOE"),
    ("q4_dense_kernels.metal", "q4_dense_kernels_src.h", "kQ4DenseMetalSource", "Q4DENSE"),
    ("q4_i8_prefill.metal",    "q4_i8_prefill_src.h",    "kQ4I8PrefillSource",  "Q4I8"),
]:
    src = (d / metal_name).read_text()
    (d / hdr_name).write_text(
        f"#pragma once\n"
        f"// Auto-generated embedded Metal 4 shader source from {metal_name}\n"
        f'static const char {var_name}[] = R"{delim}(\n'
        + src
        + f'\n){delim}";\n'
    )
EOF

echo "[build] Compiling libqwen4_m6_hybrid.dylib (Apple frameworks only)..."
clang++ -std=c++17 -O3 -ObjC++ -fobjc-arc -shared \
  -I"$SCRIPT_DIR" \
  -install_name "$SCRIPT_DIR/libqwen4_m6_hybrid.dylib" \
  "$SCRIPT_DIR/qwen4_m6_hybrid_engine.mm" \
  -framework Foundation -framework Metal -framework MetalPerformanceShaders -framework Accelerate \
  -o "$SCRIPT_DIR/libqwen4_m6_hybrid.dylib.tmp"
mv -f "$SCRIPT_DIR/libqwen4_m6_hybrid.dylib.tmp" "$SCRIPT_DIR/libqwen4_m6_hybrid.dylib"

if [[ -x "$REPO_ROOT/coreai/swift_bridge/build.sh" ]] && [[ ! -f "$REPO_ROOT/coreai/swift_bridge/libcoreai_bridge.dylib" ]]; then
  echo "[build] Building coreai/swift_bridge/libcoreai_bridge.dylib..."
  (cd "$REPO_ROOT/coreai/swift_bridge" && bash ./build.sh)
fi

echo "[build] Verifying shared library dependencies (otool -L):"
otool -L "$SCRIPT_DIR/libqwen4_m6_hybrid.dylib"
echo "[build] Done: $SCRIPT_DIR/libqwen4_m6_hybrid.dylib"
