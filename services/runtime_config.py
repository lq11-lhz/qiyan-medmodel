from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"
DEFAULT_APP_ENV = "development"
DEFAULT_LOCAL_STORAGE_ROOT = "outputs/storage"
DEVELOPMENT_AUTH_CODE_SECRET = "local-dev-auth-code-secret"
_ENABLED_VALUES = {"1", "true", "yes", "on"}
_UNSET = object()


class RuntimeConfigError(RuntimeError):
    """A safe, user-facing runtime configuration failure."""


def project_root() -> Path:
    return PROJECT_ROOT


def env_file_path() -> Path:
    configured = os.getenv("QIYAN_ENV_FILE")
    path = Path(configured).expanduser() if configured else DEFAULT_ENV_FILE
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def load_env_file(path: str | Path | None = None) -> Path:
    env_path = Path(path).expanduser() if path is not None else env_file_path()
    if not env_path.is_absolute():
        env_path = PROJECT_ROOT / env_path
    env_path = env_path.resolve()
    if not env_path.is_file():
        return env_path
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
    return env_path


load_env_file()


def _required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeConfigError(f"Missing required runtime setting: {name}.")
    return value


def is_production(app_env: str | None = None) -> bool:
    value = app_env if app_env is not None else os.getenv("APP_ENV", DEFAULT_APP_ENV)
    return str(value or DEFAULT_APP_ENV).strip().lower() == "production"


def _enabled(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in _ENABLED_VALUES


def _normalized_default_value(value: str) -> str:
    return "".join(char for char in value.casefold() if char.isalnum())


def _validate_optional_app_password(value: str | None) -> None:
    password = str(value or "").strip()
    if not password:
        return
    obvious_defaults = {
        "123456",
        "admin",
        "admin123",
        "changeme",
        "changeme123",
        "dev",
        "development",
        "password",
        "password123",
        "qiyan",
        "qiyan123",
    }
    if len(password) < 12 or _normalized_default_value(password) in obvious_defaults:
        raise RuntimeConfigError(
            "APP_PASSWORD must be at least 12 characters and must not use a development default."
        )


def validate_production_config(*, app_password: str | None | object = _UNSET) -> None:
    """Fail closed for production without exposing configured values or paths.

    ``APP_PASSWORD`` is validated only when the caller supplies its resolved value.
    The App does this after applying the existing Streamlit-secrets-first priority;
    early process checks cannot safely infer that value from the environment alone.
    """
    if not is_production():
        return

    missing = [
        name
        for name in ("DATABASE_URL", "QIYAN_PYTHON_BIN", "AUTH_CODE_SECRET")
        if not os.getenv(name, "").strip()
    ]
    if missing:
        raise RuntimeConfigError(
            "Missing required production settings: " + ", ".join(missing) + "."
        )

    database_url = os.getenv("DATABASE_URL", "").strip()
    if not database_url.startswith("sqlite:///") or database_url == "sqlite:///:memory:":
        raise RuntimeConfigError(
            "DATABASE_URL must select a persistent SQLite database."
        )

    auth_secret = os.getenv("AUTH_CODE_SECRET", "").strip()
    if auth_secret == DEVELOPMENT_AUTH_CODE_SECRET:
        raise RuntimeConfigError("AUTH_CODE_SECRET must not use the development default.")
    if len(auth_secret) < 32:
        raise RuntimeConfigError("AUTH_CODE_SECRET must be at least 32 characters.")

    enabled_debug = [
        name for name in ("QIYAN_PERF_DEBUG", "QIYAN_WF_DEBUG") if _enabled(name)
    ]
    if enabled_debug:
        raise RuntimeConfigError(
            "Production debug settings must be disabled: " + ", ".join(enabled_debug) + "."
        )

    if app_password is not _UNSET:
        _validate_optional_app_password(app_password)


def get_auth_code_secret() -> str:
    """Return the single authentication-code secret source for all environments."""
    if is_production():
        validate_production_config()
        return os.getenv("AUTH_CODE_SECRET", "").strip()
    return os.getenv("AUTH_CODE_SECRET", "").strip() or DEVELOPMENT_AUTH_CODE_SECRET


def _absolute_project_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def resolved_database_path(database_url: str | None = None) -> Path:
    url = database_url or _required("DATABASE_URL")
    prefix = "sqlite:///"
    if not url.startswith(prefix):
        raise RuntimeConfigError("DATABASE_URL must select a persistent SQLite database.")
    raw_path = url[len(prefix) :]
    if not raw_path or raw_path == ":memory:":
        raise RuntimeConfigError("DATABASE_URL must select a persistent SQLite database.")
    return _absolute_project_path(raw_path)


def normalized_database_url() -> str:
    path = resolved_database_path()
    return f"sqlite:///{path.as_posix()}"


def resolved_storage_root() -> Path:
    value = os.getenv("LOCAL_STORAGE_ROOT", DEFAULT_LOCAL_STORAGE_ROOT).strip()
    if not value:
        raise RuntimeConfigError("LOCAL_STORAGE_ROOT cannot be empty.")
    return _absolute_project_path(value)


@dataclass(frozen=True)
class RuntimeConfig:
    app_env: str
    database_url: str
    database_path: Path
    storage_root: Path
    python_executable: Path
    project_root: Path
    environment_file: Path


def get_runtime_config() -> RuntimeConfig:
    validate_production_config()
    return RuntimeConfig(
        app_env=os.getenv("APP_ENV", DEFAULT_APP_ENV).strip() or DEFAULT_APP_ENV,
        database_url=normalized_database_url(),
        database_path=resolved_database_path(),
        storage_root=resolved_storage_root(),
        python_executable=Path(sys.executable).resolve(),
        project_root=project_root(),
        environment_file=env_file_path(),
    )


def get_safe_runtime_config_summary() -> dict[str, str]:
    validate_production_config()
    return {
        "APP_ENV": os.getenv("APP_ENV", DEFAULT_APP_ENV).strip() or DEFAULT_APP_ENV,
        "DATABASE_CONFIGURED": "yes" if os.getenv("DATABASE_URL", "").strip() else "no",
        "STORAGE_CONFIGURED": "yes" if os.getenv("LOCAL_STORAGE_ROOT", "").strip() else "no",
        "PYTHON_CONFIGURED": "yes" if os.getenv("QIYAN_PYTHON_BIN", "").strip() else "no",
        "AUTH_SECRET_CONFIGURED": "yes" if os.getenv("AUTH_CODE_SECRET", "").strip() else "no",
        "DEBUG_ENABLED": "yes" if _enabled("QIYAN_PERF_DEBUG") or _enabled("QIYAN_WF_DEBUG") else "no",
        "CONFIG_VALID": "yes",
    }


def print_runtime_config_summary(*, component: str = "runtime") -> RuntimeConfig:
    config = get_runtime_config()
    prefix = f"[RUNTIME_CONFIG] component={component}"
    for name, value in get_safe_runtime_config_summary().items():
        print(f"{prefix} {name}={value}")
    return config


def main() -> None:
    component = os.getenv("QIYAN_COMPONENT", "runtime")
    try:
        print_runtime_config_summary(component=component)
    except RuntimeConfigError as exc:
        print(f"[RUNTIME_CONFIG] CONFIG_VALID=no error={exc}", file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
