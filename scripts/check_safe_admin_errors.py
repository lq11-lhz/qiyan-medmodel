from __future__ import annotations

import ast
import logging
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

import app
from services import error_service


ROOT = Path(__file__).resolve().parents[1]
ERROR_ID_RE = re.compile(r"ERR-[A-F0-9]{12}")


@pytest.fixture(autouse=True)
def _isolated_runtime(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'admin-errors.db'}")
    monkeypatch.setenv("LOCAL_STORAGE_ROOT", str(tmp_path / "storage"))
    monkeypatch.setenv("QIYAN_ENV_FILE", str(tmp_path / "missing.env"))


class FakeStreamlit:
    def __init__(self, session_state=None):
        self.session_state = session_state or {}
        self.errors: list[str] = []

    def error(self, message):
        self.errors.append(str(message))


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


def test_admin_system_exception_generates_one_error_id_and_one_log(
    monkeypatch, caplog
) -> None:
    monkeypatch.setattr(app, "current_user", lambda: {"id": 17, "role": "admin"})
    with caplog.at_level(logging.ERROR, logger=app.logger.name):
        try:
            raise RuntimeError("SELECT token FROM secrets /private/admin.db")
        except RuntimeError:
            displayed = app.safe_admin_error_message(
                stage="admin_tasks_query", task_id=42, job_id="JOB-7"
            )

    error_ids = ERROR_ID_RE.findall(displayed)
    assert len(error_ids) == 1
    assert "SELECT token" not in displayed
    assert "/private/admin.db" not in displayed
    assert "admin_user_id=17" in caplog.text
    assert "task_id=42" in caplog.text
    assert "job_id=JOB-7" in caplog.text
    assert "SELECT token FROM secrets /private/admin.db" in caplog.text
    assert len([r for r in caplog.records if error_ids[0] in r.getMessage()]) == 1


@pytest.mark.parametrize(
    ("scenario", "message_scenario", "expected_summary"),
    [
        (
            "async_job",
            "async_job",
            error_service.SAFE_ADMIN_ASYNC_JOB_FAILURE_SUMMARY,
        ),
        (
            "sync_task",
            "sync_task",
            error_service.SAFE_ADMIN_SYNC_TASK_FAILURE_SUMMARY,
        ),
        (
            "sync_stage",
            "sync_task",
            error_service.SAFE_ADMIN_SYNC_STAGE_FAILURE_SUMMARY,
        ),
    ],
)
def test_new_safe_failures_preserve_error_id_for_admin(
    scenario: str, message_scenario: str, expected_summary: str
) -> None:
    error_id = error_service.new_error_id()
    stored = error_service.safe_error_message(
        scenario=message_scenario, error_id=error_id
    )
    details = error_service.public_admin_error_details(
        stored,
        scenario=scenario,
        error_type="execution_error",
        stage="training",
        job_id="JOB-123",
        task_id=9,
        workflow_run_id="WF-2",
        status="failed",
        progress=100,
        created_at="2026-08-02T00:00:00+00:00",
        user_id=7,
    )

    assert details["error_id"] == error_id
    assert details["summary"] == expected_summary
    assert details["server_log_available"] is True
    assert details["error_type"] == "execution_error"
    assert details["stage"] == "training"
    assert details["job_id"] == "JOB-123"
    assert details["task_id"] == "9"
    assert details["workflow_run_id"] == "WF-2"
    assert details["user_id"] == 7


@pytest.mark.parametrize(
    "historical",
    [
        "Traceback (most recent call last): RuntimeError secret-token",
        "SELECT * FROM users; database=/private/app.db",
        '{"error":"provider response","path":"/root/model.joblib"}',
        "任务执行失败，请稍后重试或联系管理员。 prefix ERR-ABCDEFABCDEF",
        None,
    ],
)
def test_historical_admin_errors_are_hidden_without_fake_error_id(historical) -> None:
    details = error_service.public_admin_error_details(
        historical,
        scenario="async_job",
        stage="training",
        job_id="JOB-1",
    )
    assert details == {
        "summary": error_service.SAFE_ADMIN_HISTORICAL_ERROR_TEXT,
        "server_log_available": False,
    }
    assert "error_id" not in details


def test_admin_context_omits_uncontrolled_values() -> None:
    stored = error_service.safe_error_message(
        scenario="sync_task", error_id="ERR-ABCDEFABCDEF"
    )
    details = error_service.public_admin_error_details(
        stored,
        scenario="sync_task",
        error_type="provider-secret",
        stage="../../private",
        job_id="JOB-1 token=secret",
        task_id="9 OR 1=1",
        workflow_run_id='{"traceback":"secret"}',
        status="internal-error",
        progress=999,
        created_at="/private/app.db",
        user_id="admin@example.invalid",
    )
    assert details == {
        "summary": error_service.SAFE_ADMIN_SYNC_TASK_FAILURE_SUMMARY,
        "error_id": "ERR-ABCDEFABCDEF",
        "server_log_available": True,
    }


def test_admin_user_rows_are_an_explicit_sensitive_field_whitelist() -> None:
    source = {
        "id": 7,
        "account_id": "QY-7",
        "username": "doctor",
        "email": "private@example.invalid",
        "phone": "13800000000",
        "email_verified": True,
        "phone_verified": True,
        "role": "user",
        "is_active": True,
        "task_count": 2,
        "created_at": "2026-08-02T00:00:00+00:00",
        "updated_at": "2026-08-03T00:00:00+00:00",
        "last_login_at": "2026-08-04T00:00:00+00:00",
        "password_hash": "hash-secret",
        "verification_code": "123456",
        "reset_token": "reset-secret",
        "auth_token": "auth-secret",
        "provider_secret": "provider-secret",
        "future_auth_metadata": {"secret": "new-field"},
    }

    rows = app.admin_user_rows([source])

    assert list(rows[0]) == [
        "id",
        "account_id",
        "username",
        "role",
        "is_active",
        "task_count",
        "created_at",
        "updated_at",
        "last_login_at",
    ]
    output = repr(rows)
    for sensitive_value in (
        "private@example.invalid",
        "13800000000",
        "hash-secret",
        "123456",
        "reset-secret",
        "auth-secret",
        "provider-secret",
        "new-field",
    ):
        assert sensitive_value not in output


def test_render_admin_rows_displays_and_returns_transformed_rows(monkeypatch) -> None:
    raw_rows = [{"id": 1, "password_hash": "hash-secret"}]
    safe_rows = [{"id": 1}]
    rendered = []
    monkeypatch.setattr(
        app,
        "render_dataframe",
        lambda frame, **_kwargs: rendered.append(frame.to_dict("records")),
    )

    returned = app.render_admin_rows(
        loader=lambda: raw_rows,
        stage="admin_users_query",
        key="admin-users-test",
        height=200,
        transform=lambda _rows: safe_rows,
    )

    assert rendered == [safe_rows]
    assert returned is safe_rows


def test_render_admin_rows_default_identity_contract_is_unchanged(monkeypatch) -> None:
    rows = [{"id": 1, "status": "ok"}]
    monkeypatch.setattr(app, "render_dataframe", lambda *_args, **_kwargs: None)

    returned = app.render_admin_rows(
        loader=lambda: rows,
        stage="admin-feedback-query",
        key="admin-feedback-test",
        height=200,
    )

    assert returned is rows


def test_admin_user_table_selectbox_and_json_share_whitelisted_rows() -> None:
    function = _function_node(ROOT / "app.py", "render_admin_page")
    source = ast.unparse(function)

    assert "transform=admin_user_rows" in source
    assert "st.selectbox('用户详情', users" in source
    assert "st.json(selected_user)" in source
    assert "password_hash" not in source


def test_admin_task_rows_hide_raw_error_and_paths() -> None:
    stored = error_service.safe_error_message(
        scenario="sync_task", error_id="ERR-123456ABCDEF"
    )
    rows = app.admin_task_rows(
        [
            {
                "id": 3,
                "user_id": 8,
                "status": "failed",
                "progress": 100,
                "created_at": "2026-08-02T00:00:00+00:00",
                "finished_at": "2026-08-02T00:01:00+00:00",
                "error_message": stored,
                "result_dir": "/private/storage/user-8",
                "original_filename": "patient-secret.csv",
                "result_summary_json": '{"input":"secret"}',
            }
        ]
    )
    output = repr(rows)
    assert rows[0]["error_id"] == "ERR-123456ABCDEF"
    assert "error_message" not in rows[0]
    assert "/private/storage" not in output
    assert "patient-secret.csv" not in output
    assert '"input":"secret"' not in output


def test_admin_job_rows_preserve_safe_error_id_and_hide_internal_paths() -> None:
    stored = error_service.safe_error_message(
        scenario="async_job", error_id="ERR-123456ABCDEF"
    )
    rows = app.admin_job_rows(
        [
            {
                "job_id": "JOB-7",
                "user_id": 8,
                "task_type": "training",
                "status": "failed",
                "progress": 100,
                "created_at": "2026-08-02T00:00:00+00:00",
                "error_message": stored,
                "input_file_path": "/private/storage/patient.csv",
                "output_dir": "/private/storage/JOB-7",
                "config_json": '{"token":"secret"}',
            }
        ]
    )
    output = repr(rows)
    assert rows[0]["error_id"] == "ERR-123456ABCDEF"
    assert rows[0]["stage"] == "training"
    assert "error_message" not in rows[0]
    assert "/private/storage" not in output
    assert "patient.csv" not in output
    assert "token" not in output


def test_admin_event_rows_hide_failure_and_preserve_normal_progress() -> None:
    historical = "Traceback SELECT secret FROM users /private/app.db"
    events = [
        {
            "id": 1,
            "task_id": 4,
            "user_id": 8,
            "event_type": "任务失败",
            "message": historical,
            "progress": 100,
            "created_at": "2026-08-02T00:00:00+00:00",
        },
        {
            "id": 2,
            "task_id": 4,
            "user_id": 8,
            "event_type": "部分模型失败",
            "message": "2 个候选模型失败，继续训练",
            "progress": 60,
            "created_at": "2026-08-02T00:00:30+00:00",
        },
    ]
    rows = app.admin_event_rows(events, failures_only=False)
    assert rows[0]["summary"] == error_service.SAFE_ADMIN_HISTORICAL_ERROR_TEXT
    assert historical not in repr(rows[0])
    assert rows[1]["message"] == "2 个候选模型失败，继续训练"
    assert "summary" not in rows[1]


def test_admin_stage_failure_has_stage_summary_and_preserves_error_id() -> None:
    stored = error_service.safe_error_message(
        scenario="sync_task", error_id="ERR-123456ABCDEF"
    )
    rows = app.admin_event_rows(
        [
            {
                "id": 1,
                "task_id": 4,
                "user_id": 8,
                "event_type": "外部验证失败",
                "message": stored,
                "progress": 80,
                "created_at": "2026-08-02T00:00:00+00:00",
            }
        ]
    )

    assert rows[0]["summary"] == error_service.SAFE_ADMIN_SYNC_STAGE_FAILURE_SUMMARY
    assert rows[0]["error_id"] == "ERR-123456ABCDEF"
    assert "任务执行失败" not in rows[0]["summary"]


def test_admin_job_and_failed_task_keep_distinct_summaries() -> None:
    job_message = error_service.safe_error_message(
        scenario="async_job", error_id="ERR-111111ABCDEF"
    )
    task_message = error_service.safe_error_message(
        scenario="sync_task", error_id="ERR-222222ABCDEF"
    )

    job = app.admin_job_rows(
        [{"job_id": "JOB-1", "status": "failed", "error_message": job_message}]
    )[0]
    task = app.admin_task_rows(
        [{"id": 2, "status": "failed", "error_message": task_message}]
    )[0]

    assert job["summary"] == error_service.SAFE_ADMIN_ASYNC_JOB_FAILURE_SUMMARY
    assert job["error_id"] == "ERR-111111ABCDEF"
    assert task["summary"] == error_service.SAFE_ADMIN_SYNC_TASK_FAILURE_SUMMARY
    assert task["error_id"] == "ERR-222222ABCDEF"


def test_admin_model_and_usage_rows_remove_sensitive_free_form_fields() -> None:
    model_rows = app.admin_model_rows(
        [
            {
                "id": 1,
                "model_id": "MODEL-1",
                "user_id": 7,
                "model_artifact_path": "/private/storage/model.joblib",
                "metadata_path": "/private/storage/model.json",
                "feature_columns_json": '["patient-secret"]',
            }
        ]
    )
    usage_rows = app.admin_usage_rows(
        [
            {
                "id": 2,
                "user_id": 7,
                "task_id": 3,
                "feature_name": "训练",
                "metadata_json": '{"token":"secret"}',
                "username": "private-account",
            }
        ]
    )
    assert "/private/storage" not in repr(model_rows)
    assert "patient-secret" not in repr(model_rows)
    assert "token" not in repr(usage_rows)
    assert "private-account" not in repr(usage_rows)


def test_update_admin_feedback_system_failure_is_safe(monkeypatch, caplog) -> None:
    fake_st = FakeStreamlit(
        {
            "admin_feedback_row": {"id": 5, "task_id": 12},
            "admin_feedback_status": "已处理",
            "admin_feedback_note": "controlled note",
        }
    )
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "current_user", lambda: {"id": 17, "role": "admin"})
    monkeypatch.setattr(
        app.platform,
        "update_feedback",
        lambda *_args: (_ for _ in ()).throw(
            RuntimeError("SQL token secret /private/feedback.db")
        ),
    )

    with caplog.at_level(logging.ERROR, logger=app.logger.name):
        app.update_admin_feedback_callback()

    displayed = fake_st.session_state["admin_feedback_error"]
    error_ids = ERROR_ID_RE.findall(displayed)
    assert len(error_ids) == 1
    assert "SQL token secret" not in displayed
    assert "task_id=12" in caplog.text
    assert len([r for r in caplog.records if error_ids[0] in r.getMessage()]) == 1


def test_expected_feedback_status_validation_is_not_system_error(monkeypatch) -> None:
    fake_st = FakeStreamlit(
        {
            "admin_feedback_row": {"id": 5},
            "admin_feedback_status": "tampered-status",
            "admin_feedback_note": "",
        }
    )
    called = []
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app.platform, "update_feedback", lambda *_args: called.append(True))

    app.update_admin_feedback_callback()

    assert called == []
    assert fake_st.session_state["admin_feedback_error"] == "反馈状态无效。"
    assert ERROR_ID_RE.search(fake_st.session_state["admin_feedback_error"]) is None


def test_admin_query_failure_is_safely_rendered_once(monkeypatch, caplog) -> None:
    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "current_user", lambda: {"id": 17, "role": "admin"})
    with caplog.at_level(logging.ERROR, logger=app.logger.name):
        rows = app.render_admin_rows(
            loader=lambda: (_ for _ in ()).throw(
                RuntimeError("sqlite /private/admin.db token-secret")
            ),
            stage="admin_events_query",
            key="admin-test",
            height=200,
        )

    assert rows == []
    assert len(fake_st.errors) == 1
    error_ids = ERROR_ID_RE.findall(fake_st.errors[0])
    assert len(error_ids) == 1
    assert "/private/admin.db" not in fake_st.errors[0]
    assert len([r for r in caplog.records if error_ids[0] in r.getMessage()]) == 1


def test_admin_permission_guard_is_unchanged(monkeypatch) -> None:
    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "current_user", lambda: {"id": 4, "role": "user"})
    app.render_admin_page()
    assert len(fake_st.errors) == 1
    assert "权限" in fake_st.errors[0]


@pytest.mark.parametrize(
    "function_name",
    [
        "render_admin_page",
        "render_admin_rows",
        "update_admin_feedback_callback",
        "safe_admin_error_message",
    ],
)
def test_admin_error_functions_do_not_render_raw_exceptions(function_name: str) -> None:
    function = _function_node(ROOT / "app.py", function_name)
    forbidden = []
    for node in ast.walk(function):
        if isinstance(node, ast.Call):
            source = ast.unparse(node)
            if _call_name(node) == "exception":
                forbidden.append(source)
            if _call_name(node) in {"error", "warning", "write", "json"} and (
                "str(exc)" in source or "repr(exc)" in source or "{exc}" in source
            ):
                forbidden.append(source)
    assert forbidden == []


def test_existing_public_formatter_contracts_remain_strict() -> None:
    job_id = "ERR-123456ABCDEF"
    sync_id = "ERR-ABCDEF123456"
    job_message = error_service.safe_error_message(
        scenario="async_job", error_id=job_id
    )
    sync_message = error_service.safe_error_message(
        scenario="sync_task", error_id=sync_id
    )
    assert error_service.public_job_error_message(job_message) == job_message
    assert error_service.public_sync_error_message(sync_message) == sync_message
    assert error_service.public_job_error_message(f"prefix {job_message}") == error_service.SAFE_JOB_ERROR_TEXT
    assert error_service.public_sync_error_message(f'{{"message":"{sync_message}"}}') == error_service.SAFE_SYNC_TASK_ERROR_TEXT
