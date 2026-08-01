from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"
DEFAULT_APP_ENV = "development"
DEFAULT_LOCAL_STORAGE_ROOT = "outputs/storage"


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
        raise RuntimeError(
            f"Missing required runtime setting {name}. "
            f"Set it in the shared environment file: {env_file_path()}"
        )
    return value


def _absolute_project_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def resolved_database_path(database_url: str | None = None) -> Path:
    url = database_url or _required("DATABASE_URL")
    prefix = "sqlite:///"
    if not url.startswith(prefix):
        raise ValueError("The local Job service requires a sqlite:/// DATABASE_URL.")
    raw_path = url[len(prefix) :]
    if not raw_path or raw_path == ":memory:":
        raise ValueError("The App/Worker Job database must be a persistent SQLite file.")
    return _absolute_project_path(raw_path)


def normalized_database_url() -> str:
    path = resolved_database_path()
    return f"sqlite:///{path.as_posix()}"


def resolved_storage_root() -> Path:
    value = os.getenv("LOCAL_STORAGE_ROOT", DEFAULT_LOCAL_STORAGE_ROOT).strip()
    if not value:
        raise RuntimeError("LOCAL_STORAGE_ROOT cannot be empty.")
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
    return RuntimeConfig(
        app_env=os.getenv("APP_ENV", DEFAULT_APP_ENV).strip() or DEFAULT_APP_ENV,
        database_url=normalized_database_url(),
        database_path=resolved_database_path(),
        storage_root=resolved_storage_root(),
        python_executable=Path(sys.executable).resolve(),
        project_root=project_root(),
        environment_file=env_file_path(),
    )


def print_runtime_config_summary(*, component: str = "runtime") -> RuntimeConfig:
    config = get_runtime_config()
    prefix = f"[RUNTIME_CONFIG] component={component}"
    print(f"{prefix} APP_ENV={config.app_env}")
    print(f"{prefix} DATABASE_PATH={config.database_path}")
    print(f"{prefix} LOCAL_STORAGE_ROOT={config.storage_root}")
    print(f"{prefix} PYTHON_EXECUTABLE={config.python_executable}")
    print(f"{prefix} PROJECT_ROOT={config.project_root}")
    print(f"{prefix} ENV_FILE={config.environment_file}")
    return config


def main() -> None:
    component = os.getenv("QIYAN_COMPONENT", "runtime")
    print_runtime_config_summary(component=component)


if __name__ == "__main__":
    main()
