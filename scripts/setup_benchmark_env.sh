#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON_BIN="${PYTHON_BIN:-python}"
# AlphaCLIP still uses pkg_resources.
"$PYTHON_BIN" -m pip install 'setuptools<82' wheel
exec "$PYTHON_BIN" -m pip install --no-build-isolation -r requirements-benchmark.txt "$@"
