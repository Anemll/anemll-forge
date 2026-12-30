#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-../../.venv-bvh313/bin/python}
if [[ ! -x "$PYTHON" ]]; then
  echo "Missing supported converter: $PYTHON" >&2
  echo "Create it with Python 3.13 and requirements-conversion.txt; Python 3.15 is unsupported for this exporter." >&2
  exit 1
fi
exec "$PYTHON" build.py "$@"
