#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

export APP_ENV="${APP_ENV:-development}"
export STORAGE_BACKEND="${STORAGE_BACKEND:-local}"
export LOCAL_STORAGE_ROOT="${LOCAL_STORAGE_ROOT:-outputs/storage}"
export DATABASE_URL="${DATABASE_URL:-sqlite:///outputs/storage/qiyan_medmodel.db}"

mkdir -p "$LOCAL_STORAGE_ROOT"

HOST="${STREAMLIT_HOST:-127.0.0.1}"
PORT="${STREAMLIT_PORT:-8501}"

python -m streamlit run app.py \
  --server.headless=true \
  --server.address "$HOST" \
  --server.port "$PORT"
