"""Low-cost safety checks for Batch 6 initialization and performance logging."""

from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services import auth_service, job_service, perf_service
from src import platform_services


def check_once_per_database(temp_root: Path) -> None:
    cases = (
        (job_service, "init_jobs_db", "_initialize_jobs_db"),
        (platform_services, "initialize_database", "_initialize_platform_database"),
    )
    for index, (module, entrypoint_name, initializer_name) in enumerate(cases):
        database_path = (temp_root / f"once-{index}.db").resolve()
        calls = 0
        original_db_path = module.db_path
        original_initializer = getattr(module, initializer_name)
        original_initialized = set(module._INITIALIZED_DATABASES)

        def initialize():
            nonlocal calls
            calls += 1

        try:
            module._INITIALIZED_DATABASES.clear()
            module.db_path = lambda: database_path
            setattr(module, initializer_name, initialize)
            getattr(module, entrypoint_name)()
            getattr(module, entrypoint_name)()
            assert calls == 1, f"{module.__name__} initialized {calls} times"
        finally:
            module.db_path = original_db_path
            setattr(module, initializer_name, original_initializer)
            module._INITIALIZED_DATABASES.clear()
            module._INITIALIZED_DATABASES.update(original_initialized)


def check_auth_initialization_once() -> None:
    key = "sqlite:///batch6-controlled-auth.db"
    calls = 0
    original_database_url = auth_service.database_url
    original_initializer = auth_service._initialize_database_schema
    original_initialized = set(auth_service._INITIALIZED_DATABASES)

    def initialize():
        nonlocal calls
        calls += 1

    try:
        auth_service._INITIALIZED_DATABASES.clear()
        auth_service.database_url = lambda: key
        auth_service._initialize_database_schema = initialize
        auth_service.init_database()
        auth_service.init_database()
        assert calls == 1
    finally:
        auth_service.database_url = original_database_url
        auth_service._initialize_database_schema = original_initializer
        auth_service._INITIALIZED_DATABASES.clear()
        auth_service._INITIALIZED_DATABASES.update(original_initialized)


def check_concurrent_first_initialization(temp_root: Path) -> None:
    database_path = (temp_root / "concurrent.db").resolve()
    calls = 0
    counter_lock = threading.Lock()
    original_db_path = job_service.db_path
    original_initializer = job_service._initialize_jobs_db
    original_initialized = set(job_service._INITIALIZED_DATABASES)

    def initialize():
        nonlocal calls
        with counter_lock:
            calls += 1
        time.sleep(0.02)

    try:
        job_service._INITIALIZED_DATABASES.clear()
        job_service.db_path = lambda: database_path
        job_service._initialize_jobs_db = initialize
        with ThreadPoolExecutor(max_workers=8) as executor:
            list(executor.map(lambda _: job_service.init_jobs_db(), range(24)))
        assert calls == 1, f"concurrent initializer ran {calls} times"
    finally:
        job_service.db_path = original_db_path
        job_service._initialize_jobs_db = original_initializer
        job_service._INITIALIZED_DATABASES.clear()
        job_service._INITIALIZED_DATABASES.update(original_initialized)


def check_failed_initialization_retries(temp_root: Path) -> None:
    database_path = (temp_root / "retry.db").resolve()
    calls = 0
    original_db_path = job_service.db_path
    original_initializer = job_service._initialize_jobs_db
    original_initialized = set(job_service._INITIALIZED_DATABASES)

    def initialize():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("controlled initialization failure")

    try:
        job_service._INITIALIZED_DATABASES.clear()
        job_service.db_path = lambda: database_path
        job_service._initialize_jobs_db = initialize
        try:
            job_service.init_jobs_db()
        except RuntimeError as exc:
            assert str(exc) == "controlled initialization failure"
        else:
            raise AssertionError("initialization failure did not propagate")
        job_service.init_jobs_db()
        assert calls == 2
        assert database_path in job_service._INITIALIZED_DATABASES
    finally:
        job_service.db_path = original_db_path
        job_service._initialize_jobs_db = original_initializer
        job_service._INITIALIZED_DATABASES.clear()
        job_service._INITIALIZED_DATABASES.update(original_initialized)


def check_perf_logging_default_off(temp_root: Path) -> None:
    original_debug = os.environ.pop("QIYAN_PERF_DEBUG", None)
    original_log_path = os.environ.pop("QIYAN_PERF_LOG_PATH", None)
    log_path = temp_root / "disabled-perf.log"
    try:
        os.environ["QIYAN_PERF_LOG_PATH"] = str(log_path)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            perf_service.log_elapsed("disabled.section", time.perf_counter(), run_id="disabled")
            perf_service.log_event("disabled.event", "disabled.widget", run_id="disabled")
        assert output.getvalue() == ""
        assert not log_path.exists()
    finally:
        if original_debug is not None:
            os.environ["QIYAN_PERF_DEBUG"] = original_debug
        else:
            os.environ.pop("QIYAN_PERF_DEBUG", None)
        if original_log_path is not None:
            os.environ["QIYAN_PERF_LOG_PATH"] = original_log_path
        else:
            os.environ.pop("QIYAN_PERF_LOG_PATH", None)


def main() -> int:
    output_root = PROJECT_ROOT / "test_outputs"
    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="batch6-safety-", dir=output_root) as temp_dir:
        temp_root = Path(temp_dir)
        check_once_per_database(temp_root)
        check_auth_initialization_once()
        check_concurrent_first_initialization(temp_root)
        check_failed_initialization_retries(temp_root)
        check_perf_logging_default_off(temp_root)
    print("Batch 6 performance safety checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
