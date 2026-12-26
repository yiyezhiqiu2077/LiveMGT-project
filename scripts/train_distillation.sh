#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec accelerate launch -m livemgt.distillation.trainer --config configs/cbc_distillation.yaml "$@"
