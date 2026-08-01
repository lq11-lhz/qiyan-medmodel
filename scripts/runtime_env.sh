#!/usr/bin/env bash

load_qiyan_runtime() {
  local script_dir
  script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  export QIYAN_PROJECT_ROOT="$(cd -- "$script_dir/.." && pwd)"
  export QIYAN_ENV_FILE="${QIYAN_ENV_FILE:-$QIYAN_PROJECT_ROOT/.env}"

  if [[ ! -f "$QIYAN_ENV_FILE" ]]; then
    echo "Missing shared environment file: $QIYAN_ENV_FILE" >&2
    echo "Create it from $QIYAN_PROJECT_ROOT/.env.example before starting App or Worker." >&2
    return 1
  fi

  cd "$QIYAN_PROJECT_ROOT"

  if [[ -z "${QIYAN_PYTHON_BIN:-}" ]]; then
    QIYAN_PYTHON_BIN="$(
      sed -n 's/^[[:space:]]*QIYAN_PYTHON_BIN[[:space:]]*=[[:space:]]*//p' "$QIYAN_ENV_FILE" \
        | tail -n 1
    )"
    QIYAN_PYTHON_BIN="${QIYAN_PYTHON_BIN%\"}"
    QIYAN_PYTHON_BIN="${QIYAN_PYTHON_BIN#\"}"
    QIYAN_PYTHON_BIN="${QIYAN_PYTHON_BIN%\'}"
    QIYAN_PYTHON_BIN="${QIYAN_PYTHON_BIN#\'}"
  fi

  if [[ -z "$QIYAN_PYTHON_BIN" ]]; then
    echo "Missing required QIYAN_PYTHON_BIN in $QIYAN_ENV_FILE or the service environment." >&2
    echo "Set it to the absolute Python executable shared by App and Worker." >&2
    return 1
  fi
  if [[ "$QIYAN_PYTHON_BIN" != /* ]]; then
    echo "QIYAN_PYTHON_BIN must be an absolute path: $QIYAN_PYTHON_BIN" >&2
    return 1
  fi
  if [[ ! -x "$QIYAN_PYTHON_BIN" ]]; then
    echo "QIYAN_PYTHON_BIN is not executable: $QIYAN_PYTHON_BIN" >&2
    return 1
  fi
  export QIYAN_PYTHON_BIN
}

print_qiyan_runtime_config() {
  local component="$1"
  QIYAN_COMPONENT="$component" "$QIYAN_PYTHON_BIN" -m services.runtime_config
}
