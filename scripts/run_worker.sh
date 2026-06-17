#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

export APP_ENV="${APP_ENV:-development}"
export STORAGE_BACKEND="${STORAGE_BACKEND:-local}"
export LOCAL_STORAGE_ROOT="${LOCAL_STORAGE_ROOT:-outputs/storage}"
export DATABASE_URL="${DATABASE_URL:-sqlite:///outputs/storage/qiyan_medmodel.db}"
export WORKER_POLL_INTERVAL="${WORKER_POLL_INTERVAL:-5}"
export WORKER_STALE_RUNNING_MINUTES="${WORKER_STALE_RUNNING_MINUTES:-30}"

mkdir -p "$LOCAL_STORAGE_ROOT"

python -m school_worker.worker \
  --sleep "$WORKER_POLL_INTERVAL" \
  --stale-minutes "$WORKER_STALE_RUNNING_MINUTES"
