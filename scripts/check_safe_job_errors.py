from __future__ import annotations

import ast
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import app
from cloud_app import jobs as cloud_jobs
from school_worker import executor, worker
from services import error_service, job_service, storage_service


ROOT = Path(__file__).resolve().parents[1]
ERROR_ID_RE = re.compile(r"ERR-[A-F0-9]{12}")


def _function_node(path: Path, name: str) -> ast.FunctionDef:
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    return next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _call_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def _configure(monkeypatch, tmp_path: Path) -> tuple[Path, Path]:
    database_path = tmp_path / "jobs.db"
    storage_root = tmp_path / "storage"
    monkeypatch.setattr(job_service, "resolved_database_path", lambda: database_path)
    monkeypatch.setattr(storage_service, "resolved_storage_root", lambda: storage_root)
    monkeypatch.setenv(storage_service.LEGACY_STORAGE_ROOTS_ENV, "")
    return database_path, storage_root


def _error_id_from_message(message: str) -> str:
    match = ERROR_ID_RE.search(message)
    assert match is not None
    return match.group(0)


def test_error_id_and_safe_message_contract() -> None:
    first = error_service.new_error_id()
    second = error_service.new_error_id()
    assert ERROR_ID_RE.fullmatch(first)
    assert ERROR_ID_RE.fullmatch(second)
    assert first != second

    message_id = "ERR-ABCDEFABCDEF"
    message = error_service.safe_error_message(scenario="async_job", error_id=message_id)
    assert message_id in message
    for forbidden in (
        "provider-secret",
        "/private/database.sqlite3",
        "SELECT * FROM users",
        "Traceback",
        str(os.getpid()),
    ):
        assert forbidden not in message


def test_log_exception_keeps_traceback_and_safe_correlation(caplog) -> None:
    error_id = error_service.new_error_id()
    logger = logging.getLogger("qiyan.safe-error-test")
    with caplog.at_level(logging.ERROR, logger=logger.name):
        try:
            raise RuntimeError("controlled worker failure")
        except RuntimeError:
            error_service.log_exception(
                logger,
                error_id=error_id,
                job_id="JOB-safe-1",
                workflow_run_id="workflow-safe-1",
                stage="training",
            )

    record = caplog.records[-1]
    assert record.exc_info is not None
    assert error_id in caplog.text
    assert "job_id=JOB-safe-1" in caplog.text
    assert "workflow_run_id=workflow-safe-1" in caplog.text
    assert "stage=training" in caplog.text
    assert "controlled worker failure" in caplog.text


def test_safe_error_context_is_strictly_whitelisted() -> None:
    error_id = error_service.new_error_id()
    context = error_service.safe_error_context(
        error_id=error_id,
        error_type="validation_error",
        stage="training",
        job_id="JOB-safe-2",
    )
    assert context == {
        "error_id": error_id,
        "error_type": "validation_error",
        "stage": "training",
        "job_id": "JOB-safe-2",
    }


@pytest.mark.parametrize(
    ("task_type", "mode", "handler_name", "stage"),
    [
        ("training", "quick_modeling", "execute_training_job", "training"),
        ("training", "standard_modeling", "execute_training_job", "training"),
        (
            "external_validation",
            None,
            "execute_external_validation_job",
            "external_validation",
        ),
        (
            "report_generation",
            None,
            "execute_report_generation_job",
            "report_generation",
        ),
        ("save_model", None, "execute_save_model_job", "save_model"),
    ],
)
def test_async_job_types_share_safe_failure_chain(
    monkeypatch,
    tmp_path,
    caplog,
    task_type: str,
    mode: str | None,
    handler_name: str,
    stage: str,
) -> None:
    _configure(monkeypatch, tmp_path)
    workflow_run_id = "workflow-safe-chain"
    job = job_service.create_job(
        user_id=1,
        task_type=task_type,
        config={"mode": mode, "workflow_run_id": workflow_run_id},
    )

    called: list[str] = []

    def controlled_failure(_job):
        called.append(_job["job_id"])
        raise RuntimeError("controlled internal failure detail")

    monkeypatch.setattr(executor, handler_name, controlled_failure)
    with caplog.at_level(logging.ERROR):
        result = worker.run_once([task_type])

    assert called == [job["job_id"]]
    assert result.claimed is True and result.succeeded is False
    stored = job_service.get_job_internal(job["job_id"])
    assert stored["status"] == "failed"
    assert stored["progress"] == 100
    assert stored["started_at"]
    assert stored["finished_at"]
    assert "controlled internal failure detail" not in stored["error_message"]
    assert "Traceback" not in stored["error_message"]
    assert str(tmp_path) not in stored["error_message"]

    error_id = _error_id_from_message(stored["error_message"])
    output_dir = storage_service.resolve_storage_reference(stored["output_dir"])
    assert (output_dir / "error.txt").read_text(encoding="utf-8") == stored["error_message"]
    context = json.loads((output_dir / "error_context.json").read_text(encoding="utf-8"))
    assert set(context) == {"error_id", "error_type", "stage", "job_id"}
    assert context["error_id"] == error_id
    assert context["stage"] == stage
    assert context["job_id"] == job["job_id"]
    assert context["error_type"] == "execution_error"
    assert not (output_dir / "result.json").exists()
    assert error_id in caplog.text
    assert f"job_id={job['job_id']}" in caplog.text
    assert f"workflow_run_id={workflow_run_id}" in caplog.text
    assert f"stage={stage}" in caplog.text


@pytest.mark.parametrize(
    "historical_message",
    [
        "database /private/jobs.db failed: SELECT * FROM users",
        '{"error_message":"raw provider response","traceback":"secret"}',
        "Traceback (most recent call last): RuntimeError: leaked detail",
        None,
    ],
)
def test_historical_job_errors_are_downgraded(historical_message) -> None:
    displayed = error_service.public_job_error_message(historical_message)
    assert displayed == error_service.SAFE_JOB_ERROR_TEXT
    assert str(historical_message) not in displayed


def test_new_safe_job_error_is_preserved_for_users() -> None:
    error_id = error_service.new_error_id()
    stored = error_service.safe_error_message(scenario="async_job", error_id=error_id)
    assert error_service.public_job_error_message(stored) == stored


def test_running_error_message_is_a_controlled_progress_stage(monkeypatch, tmp_path) -> None:
    updates: list[dict[str, object]] = []
    controlled_stage = "正在训练模型 1/2：Random Forest Classifier"

    class ProgressObserved(RuntimeError):
        pass

    def controlled_training_mode(_df, _config, progress_callback):
        progress_callback(1, 2, controlled_stage)
        raise ProgressObserved

    monkeypatch.setattr(executor, "_load_dataframe", lambda _path: object())
    monkeypatch.setattr(executor.job_service, "file_sha256", lambda _path: "safe-hash")
    monkeypatch.setattr(
        executor.storage_service,
        "resolve_storage_reference",
        lambda *_args, **_kwargs: tmp_path / "output",
    )
    monkeypatch.setattr(executor, "execute_training_mode", controlled_training_mode)
    monkeypatch.setattr(
        executor.cloud_jobs,
        "update_job_status",
        lambda _job_id, **values: updates.append(values),
    )

    with pytest.raises(ProgressObserved):
        executor.execute_training_job(
            {
                "job_id": "JOB-progress",
                "user_id": 1,
                "input_file_path": "local://synthetic/input.csv",
                "output_dir": "local://users/1/jobs/JOB-progress",
                "config": {
                    "feature_columns": ["x1"],
                    "target_column": "target",
                    "model_names": ["Random Forest Classifier"],
                },
            }
        )

    progress_update = next(update for update in updates if "error_message" in update)
    assert progress_update == {
        "status": "running",
        "progress": 42,
        "error_message": controlled_stage,
    }
    for forbidden in ("Traceback", "SELECT ", "provider", str(tmp_path)):
        assert forbidden not in str(progress_update["error_message"])


def test_render_job_status_never_exposes_historical_error(monkeypatch) -> None:
    rendered: list[str] = []

    class Column:
        def metric(self, *_args, **_kwargs):
            return None

    class FakeStreamlit:
        def columns(self, count):
            return [Column() for _ in range(count)]

        def progress(self, *_args, **_kwargs):
            return None

        def caption(self, message):
            rendered.append(str(message))

        def error(self, message):
            rendered.append(str(message))

    historical = "Traceback: secret SQL /private/jobs.db"
    monkeypatch.setattr(app, "st", FakeStreamlit())
    monkeypatch.setattr(app, "current_user", lambda: {"id": 1})
    monkeypatch.setattr(
        app.cloud_jobs,
        "get_job_for_user",
        lambda *_args: {
            "job_id": "JOB-history",
            "status": "failed",
            "progress": 100,
            "error_message": historical,
        },
    )

    app.render_job_status("JOB-history")

    assert rendered
    assert all(message == error_service.SAFE_JOB_ERROR_TEXT for message in rendered)
    assert all(historical not in message for message in rendered)


def test_worker_continues_after_one_failed_job(monkeypatch, tmp_path) -> None:
    _configure(monkeypatch, tmp_path)
    first_job = job_service.create_job(
        user_id=1, task_type="training", config={"workflow_run_id": "continue-1"}
    )
    second_job = job_service.create_job(
        user_id=1, task_type="training", config={"workflow_run_id": "continue-2"}
    )
    with job_service.connect() as conn:
        conn.execute(
            "UPDATE jobs SET created_at=? WHERE job_id=?",
            ("2026-01-01T00:00:00+00:00", first_job["job_id"]),
        )
        conn.execute(
            "UPDATE jobs SET created_at=? WHERE job_id=?",
            ("2026-01-01T00:00:01+00:00", second_job["job_id"]),
        )

    def controlled_training(job):
        if job["job_id"] == first_job["job_id"]:
            raise RuntimeError("isolated failure")
        cloud_jobs.register_result_internal(job["job_id"])
        return {"job_id": job["job_id"], "status": "success"}

    monkeypatch.setattr(executor, "execute_training_job", controlled_training)
    first_result = worker.run_once(["training"])
    second_result = worker.run_once(["training"])

    assert first_result.succeeded is False
    assert second_result.succeeded is True
    assert job_service.get_job_internal(first_job["job_id"])["status"] == "failed"
    assert job_service.get_job_internal(second_job["job_id"])["status"] == "success"


def test_worker_once_failure_remains_nonzero(monkeypatch, tmp_path) -> None:
    database_path, storage_root = _configure(monkeypatch, tmp_path)
    job = job_service.create_job(
        user_id=1,
        task_type="training",
        config={
            "mode": "quick_modeling",
            "workflow_run_id": "once-failure",
            "feature_columns": ["x1"],
            "target_column": "target",
        },
    )
    env = os.environ.copy()
    for name in ("APP_ENV", "APP_PASSWORD", "AUTH_CODE_SECRET", "DEV_AUTH_CODE", "PYTHONPATH"):
        env.pop(name, None)
    env.update(
        {
            "DATABASE_URL": f"sqlite:///{database_path.as_posix()}",
            "LOCAL_STORAGE_ROOT": str(storage_root),
            "QIYAN_ENV_FILE": str(tmp_path / "missing.env"),
            "QIYAN_PYTHON_BIN": sys.executable,
            "QIYAN_PERF_DEBUG": "false",
            "QIYAN_WF_DEBUG": "false",
            "WORKER_HEARTBEAT_SECONDS": "1",
        }
    )

    completed = subprocess.run(
        [sys.executable, "-m", "school_worker.worker", "--once", "--task-type", "training"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert completed.returncode != 0
    stored = job_service.get_job_internal(job["job_id"])
    assert stored["status"] == "failed"
    assert ERROR_ID_RE.search(stored["error_message"])
    assert str(tmp_path) not in stored["error_message"]


def test_executor_failure_persistence_has_no_raw_exception_fallback() -> None:
    execute_job = _function_node(ROOT / "school_worker" / "executor.py", "execute_job")
    handler = next(
        node
        for node in execute_job.body
        if isinstance(node, ast.Try)
        for node in node.handlers
        if isinstance(node.type, ast.Name) and node.type.id == "Exception"
    )
    handler_source = ast.unparse(handler)
    forbidden_calls = [
        node
        for node in ast.walk(handler)
        if isinstance(node, ast.Call)
        and _call_name(node) in {"str", "repr", "format_exc"}
    ]
    assert forbidden_calls == []
    assert "json.dumps(exc" not in handler_source
    assert "traceback" not in handler_source.casefold()

    failure_updates = [
        node
        for node in ast.walk(handler)
        if isinstance(node, ast.Call) and _call_name(node) == "update_job_status"
    ]
    assert len(failure_updates) == 1
    keywords = {item.arg: item.value for item in failure_updates[0].keywords}
    assert isinstance(keywords["error_message"], ast.Name)
    assert keywords["error_message"].id == "safe_message"

    error_writes = [
        node
        for node in ast.walk(handler)
        if isinstance(node, ast.Call)
        and _call_name(node) == "write_text"
        and "error.txt" in ast.unparse(node.func)
    ]
    assert len(error_writes) == 1
    assert isinstance(error_writes[0].args[0], ast.Name)
    assert error_writes[0].args[0].id == "safe_message"


def test_failed_user_renderers_use_public_formatter() -> None:
    app_path = ROOT / "app.py"
    for function_name in (
        "render_job_status",
        "render_quick_job_details",
        "render_quick_auto_training_page",
    ):
        function = _function_node(app_path, function_name)
        formatter_calls = [
            node
            for node in ast.walk(function)
            if isinstance(node, ast.Call)
            and _call_name(node) == "public_job_error_message"
        ]
        assert formatter_calls, f"{function_name} bypasses the failed-job formatter"


def test_safe_error_message_cannot_accept_exception_text() -> None:
    function = _function_node(ROOT / "services" / "error_service.py", "safe_error_message")
    argument_names = [arg.arg for arg in function.args.kwonlyargs]
    assert argument_names == ["scenario", "error_id"]
    assert not {
        node.id
        for node in ast.walk(function)
        if isinstance(node, ast.Name)
    } & {"exc", "exception", "message", "raw_error", "traceback"}
