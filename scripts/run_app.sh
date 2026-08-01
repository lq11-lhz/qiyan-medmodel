#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=runtime_env.sh
source "$SCRIPT_DIR/runtime_env.sh"
load_qiyan_runtime
print_qiyan_runtime_config "app"

HOST="${STREAMLIT_HOST:-127.0.0.1}"
PORT="${STREAMLIT_PORT:-8501}"

"$QIYAN_PYTHON_BIN" -m streamlit run app.py \
  --server.headless=true \
  --server.address "$HOST" \
  --server.port "$PORT"
