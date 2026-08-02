from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_KEYS = {
    "APP_ENV",
    "APP_PASSWORD",
    "AUTH_CODE_SECRET",
    "DATABASE_URL",
    "DEV_AUTH_CODE",
    "LOCAL_STORAGE_ROOT",
    "QIYAN_ENV_FILE",
    "QIYAN_PERF_DEBUG",
    "QIYAN_PYTHON_BIN",
    "QIYAN_WF_DEBUG",
}


def isolated_environment(tmp_path: Path, **overrides: str | None) -> dict[str, str]:
    env = os.environ.copy()
    for name in CONFIG_KEYS:
        env.pop(name, None)
    env.update(
        {
            "APP_ENV": "production",
            "DATABASE_URL": f"sqlite:///{(tmp_path / 'runtime.db').as_posix()}",
            "LOCAL_STORAGE_ROOT": str(tmp_path / "storage"),
            "QIYAN_ENV_FILE": str(tmp_path / "missing.env"),
            "QIYAN_PERF_DEBUG": "false",
            "QIYAN_PYTHON_BIN": sys.executable,
            "QIYAN_WF_DEBUG": "false",
            "PYTHONPATH": str(ROOT),
        }
    )
    for name, value in overrides.items():
        if value is None:
            env.pop(name, None)
        else:
            env[name] = value
    return env


def run_python(code: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def assert_pass(result: subprocess.CompletedProcess[str], label: str) -> None:
    assert result.returncode == 0, f"{label}: {result.stdout}\n{result.stderr}"


def assert_fail(
    result: subprocess.CompletedProcess[str],
    label: str,
    expected_error: str,
    env: dict[str, str],
) -> None:
    assert result.returncode != 0, f"{label}: unexpectedly passed"
    output = result.stdout + result.stderr
    assert expected_error in output, f"{label}: missing safe error {expected_error!r}: {output}"
    sensitive_values = {
        str(ROOT),
        env.get("APP_PASSWORD", ""),
        env.get("AUTH_CODE_SECRET", ""),
        env.get("DATABASE_URL", ""),
        env.get("LOCAL_STORAGE_ROOT", ""),
        env.get("QIYAN_ENV_FILE", ""),
        env.get("QIYAN_PYTHON_BIN", ""),
    }
    database_url = env.get("DATABASE_URL", "")
    if database_url.startswith("sqlite:///"):
        sensitive_values.add(database_url.removeprefix("sqlite:///"))
    for value in sensitive_values - {""}:
        assert value not in output, f"{label}: exposed sensitive value {value!r}"


def validation_result(
    env: dict[str, str], *, resolve_app_password: bool = False
) -> subprocess.CompletedProcess[str]:
    call = (
        "validate_production_config(app_password=os.getenv('APP_PASSWORD'))"
        if resolve_app_password
        else "validate_production_config()"
    )
    return run_python(
        "import os, sys; "
        "from services.runtime_config import RuntimeConfigError, validate_production_config; "
        "\ntry:\n "
        f" {call}\n"
        "except RuntimeConfigError as exc:\n"
        " print(f'Runtime configuration invalid: {exc}', file=sys.stderr)\n"
        " raise SystemExit(2) from None\n"
        "print('validated')",
        env,
    )


def test_production_rules(tmp_path: Path) -> None:
    valid_secret = "production-auth-secret-0123456789abcdef"
    valid = isolated_environment(tmp_path, AUTH_CODE_SECRET=valid_secret)

    development = isolated_environment(
        tmp_path,
        APP_ENV="development",
        AUTH_CODE_SECRET=None,
        DATABASE_URL=f"sqlite:///{(tmp_path / 'development.db').as_posix()}",
    )
    result = run_python(
        "from services.runtime_config import DEVELOPMENT_AUTH_CODE_SECRET, get_auth_code_secret; "
        "assert get_auth_code_secret() == DEVELOPMENT_AUTH_CODE_SECRET",
        development,
    )
    assert_pass(result, "development auth-secret fallback")

    missing_auth_secret = isolated_environment(tmp_path, AUTH_CODE_SECRET=None)
    assert_fail(
        validation_result(missing_auth_secret),
        "missing auth secret",
        "Missing required production settings: AUTH_CODE_SECRET.",
        missing_auth_secret,
    )
    missing_database = isolated_environment(tmp_path, AUTH_CODE_SECRET=valid_secret, DATABASE_URL=None)
    assert_fail(
        validation_result(missing_database),
        "missing database URL",
        "Missing required production settings: DATABASE_URL.",
        missing_database,
    )
    missing_python = isolated_environment(tmp_path, AUTH_CODE_SECRET=valid_secret, QIYAN_PYTHON_BIN=None)
    assert_fail(
        validation_result(missing_python),
        "missing Python configuration",
        "Missing required production settings: QIYAN_PYTHON_BIN.",
        missing_python,
    )
    development_secret = isolated_environment(
        tmp_path, AUTH_CODE_SECRET="local-dev-auth-code-secret"
    )
    assert_fail(
        validation_result(development_secret),
        "development auth secret in production",
        "AUTH_CODE_SECRET must not use the development default.",
        development_secret,
    )
    short_secret = isolated_environment(tmp_path, AUTH_CODE_SECRET="too-short")
    assert_fail(
        validation_result(short_secret),
        "short auth secret",
        "AUTH_CODE_SECRET must be at least 32 characters.",
        short_secret,
    )
    for value in ("true", "1", "yes", "on", " TRUE ", " YeS "):
        perf_debug = {**valid, "QIYAN_PERF_DEBUG": value}
        assert_fail(
            validation_result(perf_debug),
            f"production perf debug value {value!r}",
            "Production debug settings must be disabled: QIYAN_PERF_DEBUG.",
            perf_debug,
        )
    for value in ("false", "0", "no", "off", " FALSE ", " Off ", ""):
        assert_pass(
            validation_result({**valid, "QIYAN_PERF_DEBUG": value}),
            f"disabled perf debug value {value!r}",
        )
    workflow_debug = {**valid, "QIYAN_WF_DEBUG": "1"}
    assert_fail(
        validation_result(workflow_debug),
        "production workflow debug",
        "Production debug settings must be disabled: QIYAN_WF_DEBUG.",
        workflow_debug,
    )

    without_app_password = dict(valid)
    without_app_password.pop("APP_PASSWORD", None)
    assert_pass(validation_result(without_app_password), "optional APP_PASSWORD")
    weak_app_password = {**valid, "APP_PASSWORD": "ChangeMe123!"}
    assert_fail(
        validation_result(weak_app_password, resolve_app_password=True),
        "default APP_PASSWORD",
        "APP_PASSWORD must be at least 12 characters and must not use a development default.",
        weak_app_password,
    )
    assert_pass(
        validation_result(
            {**valid, "APP_PASSWORD": "A-strong-outer-password-2026"},
            resolve_app_password=True,
        ),
        "valid production configuration",
    )

    weak_environment_password = {**valid, "APP_PASSWORD": "ChangeMe123!"}
    assert_pass(
        validation_result(weak_environment_password),
        "early gate defers unresolved Streamlit password",
    )
    result = run_python(
        "from services.runtime_config import validate_production_config; "
        "validate_production_config(app_password='A-strong-streamlit-secret-2026')",
        weak_environment_password,
    )
    assert_pass(result, "Streamlit secret preserves priority over environment")


def test_safe_summary_and_failure_side_effects(tmp_path: Path) -> None:
    secret = "summary-secret-0123456789-abcdefghi"
    database_path = tmp_path / "private-database-marker.sqlite3"
    storage_path = tmp_path / "private-storage-marker"
    python_marker = "/private/python-marker/bin/python"
    env_file = tmp_path / "private-env-marker.env"
    env = isolated_environment(
        tmp_path,
        AUTH_CODE_SECRET=secret,
        DATABASE_URL=f"sqlite:///{database_path.as_posix()}",
        LOCAL_STORAGE_ROOT=str(storage_path),
        QIYAN_ENV_FILE=str(env_file),
        QIYAN_PYTHON_BIN=python_marker,
    )
    result = run_python(
        "from services.runtime_config import print_runtime_config_summary; "
        "print_runtime_config_summary(component='offline-check')",
        env,
    )
    assert_pass(result, "safe runtime summary")
    output = result.stdout + result.stderr
    for forbidden in (secret, str(database_path), str(storage_path), python_marker, str(env_file), str(ROOT)):
        assert forbidden not in output, f"safe summary exposed {forbidden}"
    for expected in (
        "APP_ENV=production",
        "DATABASE_CONFIGURED=yes",
        "STORAGE_CONFIGURED=yes",
        "PYTHON_CONFIGURED=yes",
        "AUTH_SECRET_CONFIGURED=yes",
        "DEBUG_ENABLED=no",
        "CONFIG_VALID=yes",
    ):
        assert expected in result.stdout

    commands = {
        "runtime": [sys.executable, "-m", "services.runtime_config"],
        "app": [sys.executable, "app.py"],
        "worker": [sys.executable, "-m", "school_worker.worker", "--once"],
    }
    for label, command in commands.items():
        invalid_root = tmp_path / f"invalid-{label}"
        invalid_database = invalid_root / "jobs.sqlite3"
        invalid_storage = invalid_root / "storage"
        invalid_env = isolated_environment(
            tmp_path,
            AUTH_CODE_SECRET=None,
            DATABASE_URL=f"sqlite:///{invalid_database.as_posix()}",
            LOCAL_STORAGE_ROOT=str(invalid_storage),
        )
        result = subprocess.run(
            command,
            cwd=ROOT,
            env=invalid_env,
            text=True,
            capture_output=True,
            check=False,
        )
        assert result.returncode == 2, f"{label}: {result.stdout}\n{result.stderr}"
        output = result.stdout + result.stderr
        assert str(invalid_database) not in output
        assert str(invalid_storage) not in output
        assert str(invalid_env["QIYAN_ENV_FILE"]) not in output
        assert str(ROOT) not in output
        assert not invalid_database.exists()
        assert not invalid_storage.exists()
        assert not invalid_root.exists()


def _called_names(function: ast.FunctionDef) -> list[str]:
    calls = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    calls.sort(key=lambda node: (node.lineno, node.col_offset))
    return [node.func.id for node in calls]


def test_shared_startup_gate() -> None:
    app_tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
    worker_tree = ast.parse((ROOT / "school_worker" / "worker.py").read_text(encoding="utf-8"))
    app_main = next(node for node in app_tree.body if isinstance(node, ast.FunctionDef) and node.name == "_main_impl")
    worker_main = next(node for node in worker_tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    app_calls = _called_names(app_main)
    worker_calls = _called_names(worker_main)
    assert "validate_production_config" in app_calls
    assert "validate_production_config" in worker_calls
    assert app_calls.index("validate_production_config") < app_calls.index("_perf_call")
    assert worker_calls.index("validate_production_config") < worker_calls.index("WorkerHeartbeat")

    auth_source = (ROOT / "services" / "auth_service.py").read_text(encoding="utf-8")
    platform_source = (ROOT / "src" / "platform_services.py").read_text(encoding="utf-8")
    assert "secret = get_auth_code_secret()" in auth_source
    assert "secret = auth_service.get_auth_code_secret()" in platform_source
    assert 'os.getenv("AUTH_CODE_SECRET") or "local-dev-auth-code-secret"' not in auth_source
    assert 'os.getenv("AUTH_CODE_SECRET") or "local-dev-auth-code-secret"' not in platform_source


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="qiyan_batch7a1a_", dir="/tmp") as tmp:
        tmp_path = Path(tmp)
        test_production_rules(tmp_path)
        test_safe_summary_and_failure_side_effects(tmp_path)
        test_shared_startup_gate()
    print("Batch 7A-1A production configuration checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
