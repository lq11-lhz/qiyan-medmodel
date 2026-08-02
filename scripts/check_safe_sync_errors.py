from __future__ import annotations

import ast
import logging
import re
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import app
from qiyan_ui.pages import history
from services import auth_service, error_service
from src import platform_services as platform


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


def _configure_platform_db(monkeypatch, tmp_path: Path) -> int:
    database_path = tmp_path / "sync-errors.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{database_path.as_posix()}")
    monkeypatch.setenv("LOCAL_STORAGE_ROOT", str(tmp_path / "storage"))
    monkeypatch.setenv("QIYAN_ENV_FILE", str(tmp_path / "missing.env"))
    platform._INITIALIZED_DATABASES.discard(database_path.resolve())
    platform.initialize_database()
    with platform.connect() as conn:
        cursor = conn.execute(
            """INSERT INTO users
               (username, email, phone, password_hash, email_verified, phone_verified,
                role, created_at, is_active)
               VALUES (?, ?, ?, ?, 1, 0, 'user', ?, 1)""",
            ("safe-sync-user", "safe-sync@example.invalid", None, "unused", platform.dt_text()),
        )
        user_id = int(cursor.lastrowid)
    return user_id


@pytest.mark.parametrize("scenario", ["async_job", "sync_task", "user_operation"])
def test_safe_messages_share_error_id_contract(scenario: str) -> None:
    error_id = error_service.new_error_id()
    message = error_service.safe_error_message(scenario=scenario, error_id=error_id)
    assert ERROR_ID_RE.fullmatch(error_id)
    assert error_id in message
    for forbidden in (
        "Traceback",
        "SELECT * FROM users",
        "/private/model.joblib",
        "provider-secret",
    ):
        assert forbidden not in message


def test_app_log_keeps_traceback_and_controlled_fields(caplog) -> None:
    error_id = error_service.new_error_id()
    logger = logging.getLogger("qiyan.safe-sync-test")
    with caplog.at_level(logging.ERROR, logger=logger.name):
        try:
            raise RuntimeError("internal sync failure detail")
        except RuntimeError:
            error_service.log_app_exception(
                logger,
                error_id=error_id,
                task_id=42,
                user_id=7,
                stage="training",
            )

    record = caplog.records[-1]
    assert record.exc_info is not None
    assert error_id in caplog.text
    assert "task_id=42" in caplog.text
    assert "user_id=7" in caplog.text
    assert "stage=training" in caplog.text
    assert "internal sync failure detail" in caplog.text


def test_reachable_sync_stage_failure_uses_one_error_id_without_finalizing_task(
    monkeypatch, tmp_path: Path, caplog
) -> None:
    user_id = _configure_platform_db(monkeypatch, tmp_path)
    task_id = platform.create_task(user_id, task_name="synthetic sync task")
    monkeypatch.setattr(
        app,
        "st",
        SimpleNamespace(
            session_state={
                "authenticated_user": {"id": user_id},
                "active_platform_task_id": task_id,
            }
        ),
    )
    monkeypatch.setattr(app, "current_user", lambda: {"id": user_id})
    monkeypatch.setattr(app, "current_task_id", lambda: task_id)

    with caplog.at_level(logging.ERROR, logger=app.logger.name):
        try:
            raise RuntimeError("secret SQL /private/sync.db")
        except RuntimeError:
            displayed = app.record_sync_stage_failure(
                stage="external_validation", event_type="外部验证失败"
            )

    task = platform.get_task_for_user(task_id, user_id)
    events = platform.list_task_events_for_user(task_id, user_id)
    stage_event = events[-1]
    error_id = ERROR_ID_RE.search(displayed).group(0)

    assert task["status"] == "pending"
    assert task["progress"] == 0
    assert task["finished_at"] is None
    assert task["error_message"] is None
    assert stage_event["event_type"] == "外部验证失败"
    assert stage_event["message"] == displayed
    assert error_id in stage_event["message"]
    assert error_id in caplog.text
    assert "secret SQL /private/sync.db" not in stage_event["message"]
    assert "secret SQL /private/sync.db" in caplog.text
    assert len([record for record in caplog.records if error_id in record.getMessage()]) == 1
    assert set(ERROR_ID_RE.findall(displayed + stage_event["message"])) == {error_id}


@pytest.mark.parametrize(
    "historical",
    [
        "Traceback: RuntimeError provider-secret",
        "SELECT * FROM users; database=/private/app.db",
        '{"traceback":"secret","path":"/private/model.joblib"}',
        None,
    ],
)
def test_historical_sync_errors_are_downgraded(historical) -> None:
    displayed = error_service.public_sync_error_message(historical)
    assert displayed == error_service.SAFE_SYNC_TASK_ERROR_TEXT
    assert str(historical) not in displayed


def test_new_sync_error_is_preserved_and_normal_event_is_unchanged() -> None:
    error_id = error_service.new_error_id()
    stored = error_service.safe_error_message(scenario="sync_task", error_id=error_id)
    assert error_service.public_sync_error_message(stored) == stored
    assert error_service.public_task_event_message("任务失败", stored) == stored
    assert (
        error_service.public_task_event_message("模型训练进度", "正在训练 2/5")
        == "正在训练 2/5"
    )
    assert (
        error_service.public_task_event_message("部分模型失败", "2 个候选模型失败")
        == "2 个候选模型失败"
    )
    assert error_service.public_task_error_message("failed", stored) == stored
    assert (
        error_service.public_task_error_message("running", "受控运行阶段")
        == "受控运行阶段"
    )


@pytest.mark.parametrize(
    "forged",
    [
        f"prefix {error_service.SAFE_SYNC_TASK_ERROR_TEXT}\n错误编号：ERR-ABCDEFABCDEF",
        f"{error_service.SAFE_SYNC_TASK_ERROR_TEXT}\n错误编号：ERR-ABCDEFABCDEF suffix",
        '{"message":"任务处理失败，请稍后重试或联系管理员。\\n错误编号：ERR-ABCDEFABCDEF"}',
        "任务执行失败，请稍后重试或联系管理员。\n错误编号：ERR-ABCDEFABCDEF",
    ],
)
def test_forged_or_wrapped_sync_message_is_downgraded(forged: str) -> None:
    assert (
        error_service.public_sync_error_message(forged)
        == error_service.SAFE_SYNC_TASK_ERROR_TEXT
    )


def test_user_history_never_renders_historical_failure(monkeypatch) -> None:
    rendered: list[str] = []

    class FakeStreamlit:
        def markdown(self, value, **_kwargs):
            rendered.append(str(value))

        def html(self, value):
            rendered.append(str(value))

    monkeypatch.setattr(history, "st", FakeStreamlit())
    historical = "Traceback: SELECT secret FROM users /private/app.db"
    events = pd.DataFrame(
        [
            {
                "event_type": "任务失败",
                "message": historical,
                "created_at": "2026-08-02T00:00:00+00:00",
                "progress": 100,
                "阶段耗时（秒）": 1.0,
            }
        ]
    )

    history._render_event_timeline(events)

    output = "\n".join(rendered)
    assert historical not in output
    assert error_service.SAFE_SYNC_TASK_ERROR_TEXT in output


def test_expected_auth_error_semantics_are_preserved(monkeypatch) -> None:
    fake_st = SimpleNamespace(
        session_state={"auth_login_name": "user", "auth_login_password": "bad"}
    )
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_perf_event", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        app.platform,
        "authenticate",
        lambda *_args: (_ for _ in ()).throw(
            auth_service.AuthBusinessError("invalid_credentials")
        ),
    )

    app.password_login_callback()

    assert fake_st.session_state["auth_login_error"] == "账号或密码错误。"


def test_auth_business_error_uses_controlled_code_mapping() -> None:
    error = auth_service.AuthBusinessError("code_invalid")
    assert error.code == "code_invalid"
    assert error.public_message == "验证码错误。"
    with pytest.raises(ValueError, match="Unknown authentication business error code"):
        auth_service.AuthBusinessError("provider-secret")


@pytest.mark.parametrize(
    "unexpected",
    [RuntimeError("provider-secret"), ValueError("invalid SMTP port /private/config")],
)
def test_unexpected_auth_error_is_sanitized(monkeypatch, unexpected: Exception) -> None:
    fake_st = SimpleNamespace(
        session_state={"auth_login_name": "user", "auth_login_password": "bad"}
    )
    safe = error_service.safe_error_message(
        scenario="user_operation", error_id="ERR-ABCDEFABCDEF"
    )
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_perf_event", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        app.platform,
        "authenticate",
        lambda *_args: (_ for _ in ()).throw(unexpected),
    )
    monkeypatch.setattr(app, "safe_app_error_message", lambda **_kwargs: safe)

    app.password_login_callback()

    assert fake_st.session_state["auth_login_error"] == safe
    assert str(unexpected) not in fake_st.session_state["auth_login_error"]


@pytest.mark.parametrize(
    "unexpected",
    [
        RuntimeError("SMS provider-secret response"),
        ValueError("database path /private/auth.db"),
        sqlite3.OperationalError("unable to open /private/auth.db"),
    ],
)
def test_auth_system_failure_logs_once_and_returns_one_error_id(
    monkeypatch, caplog, unexpected: Exception
) -> None:
    monkeypatch.setattr(
        app,
        "st",
        SimpleNamespace(session_state={"authenticated_user": {"id": 9}}),
    )
    with caplog.at_level(logging.ERROR, logger=app.logger.name):
        try:
            raise unexpected
        except Exception as exc:
            displayed = app.public_auth_exception_message(exc, stage="authentication")

    error_ids = ERROR_ID_RE.findall(displayed)
    assert len(error_ids) == 1
    assert str(unexpected) not in displayed
    assert str(unexpected) in caplog.text
    assert len([record for record in caplog.records if error_ids[0] in record.getMessage()]) == 1


@pytest.mark.parametrize(
    "function_name",
    [
        "render_upload_page",
        "render_omics_upload_page",
        "render_omics_preprocess_page",
        "render_omics_prefilter_page",
        "render_omics_lasso_page",
        "render_clinical_metabolomics_preprocess_page",
        "render_clinical_metabolomics_feature_screening_page",
        "render_clinical_metabolomics_external_page",
        "render_qc_page",
        "render_missing_page",
        "render_feature_selection_page",
        "render_external_page",
        "render_current_step_safely",
    ],
)
def test_processed_user_functions_do_not_render_raw_exceptions(function_name: str) -> None:
    function = _function_node(ROOT / "app.py", function_name)
    forbidden_calls = []
    for node in ast.walk(function):
        if not isinstance(node, ast.Call):
            continue
        name = _call_name(node)
        source = ast.unparse(node)
        if name == "exception":
            forbidden_calls.append(source)
        if name in {"error", "warning"} and ("str(exc)" in source or "{exc}" in source):
            forbidden_calls.append(source)
    assert forbidden_calls == []


def test_sync_stage_persistence_never_receives_exception_text_or_final_state() -> None:
    function = _function_node(ROOT / "app.py", "record_sync_stage_failure")
    source = ast.unparse(function)
    assert "str(exc)" not in source
    assert "repr(exc)" not in source
    task_stage_calls = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and _call_name(node) == "task_stage"
    ]
    assert len(task_stage_calls) == 1
    call = task_stage_calls[0]
    assert isinstance(call.args[1], ast.Name) and call.args[1].id == "safe_message"
    keywords = {item.arg: item.value for item in call.keywords}
    assert "error_message" not in keywords
    assert "status" not in keywords
    assert len(call.args) == 3
    assert isinstance(call.args[2], ast.Constant) and call.args[2].value is None


def test_current_async_job_boundary_and_admin_page_remain_unchanged() -> None:
    app_path = ROOT / "app.py"
    admin = _function_node(app_path, "render_admin_page")
    assert not any(
        isinstance(node, ast.Call)
        and _call_name(node) in {"public_sync_error_message", "public_task_event_message"}
        for node in ast.walk(admin)
    )
    for function_name, creator in (
        ("render_standard_training_page", "create_training_job_from_session"),
        ("render_saved_model_external_validation", "create_external_validation_job"),
        ("render_export_page", "create_report_generation_job"),
    ):
        function = _function_node(app_path, function_name)
        assert any(
            isinstance(node, ast.Call) and _call_name(node) == creator
            for node in ast.walk(function)
        )


def test_async_job_error_contract_is_unchanged() -> None:
    error_id = "ERR-123456ABCDEF"
    message = error_service.safe_error_message(
        scenario="async_job", error_id=error_id
    )
    assert message == f"{error_service.SAFE_JOB_ERROR_TEXT}\n错误编号：{error_id}"
    assert error_service.public_job_error_message(message) == message
