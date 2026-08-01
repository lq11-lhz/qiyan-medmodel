#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=runtime_env.sh
source "$SCRIPT_DIR/runtime_env.sh"
load_qiyan_runtime
print_qiyan_runtime_config "worker-once"

"$QIYAN_PYTHON_BIN" -m school_worker.worker \
  --once
