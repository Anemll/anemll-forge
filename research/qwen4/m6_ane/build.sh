#!/usr/bin/env bash
# Build self-contained Qwen4-35B-A3B Hybrid ANE + Metal 4 engine (ZERO llama.cpp / ggml dependencies!)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

echo "[build] Validating & embedding standalone Metal 4 MoE shader (q4_moe_kernels.metal)..."
xcrun -sdk macosx metal -O3 -c "$SCRIPT_DIR/q4_moe_kernels.metal" -o "$SCRIPT_DIR/.q4_moe_check.air"
rm -f "$SCRIPT_DIR/.q4_moe_check.air"

python3 - "$SCRIPT_DIR" <<'EOF'
import sys
from pathlib import Path
d = Path(sys.argv[1])
src = (d / "q4_moe_kernels.metal").read_text()
(d / "q4_moe_kernels_src.h").write_text(
    "#pragma once\n"
    "// Auto-generated embedded Metal 4 MoE shader source from q4_moe_kernels.metal\n"
    'static const char kQ4MoeMetalSource[] = R"Q4MOE(\n'
    + src
    + '\n)Q4MOE";\n'
)
EOF

echo "[build] Compiling libqwen4_m6_hybrid.dylib (Apple frameworks only, ZERO llama.cpp)..."
clang++ -std=c++17 -O3 -ObjC++ -fobjc-arc -shared \
  -I"$SCRIPT_DIR" \
  "$SCRIPT_DIR/qwen4_m6_hybrid_engine.mm" \
  -framework Foundation -framework Metal -framework Accelerate \
  -o "$SCRIPT_DIR/libqwen4_m6_hybrid.dylib"

if [[ -x "$REPO_ROOT/coreai/swift_bridge/build.sh" ]] && [[ ! -f "$REPO_ROOT/coreai/swift_bridge/libcoreai_bridge.dylib" ]]; then
  echo "[build] Building coreai/swift_bridge/libcoreai_bridge.dylib..."
  (cd "$REPO_ROOT/coreai/swift_bridge" && bash ./build.sh)
fi

echo "[build] Verifying shared library dependencies (otool -L):"
otool -L "$SCRIPT_DIR/libqwen4_m6_hybrid.dylib"
echo "[build] Done: $SCRIPT_DIR/libqwen4_m6_hybrid.dylib"
