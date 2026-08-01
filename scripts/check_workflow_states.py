from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

import app
from services import job_service, quick_job_service, storage_service


def _install_state(monkeypatch, **overrides):
    state = {}
    monkeypatch.setattr(
        app,
        "st",
        SimpleNamespace(session_state=state, info=lambda *_args, **_kwargs: None),
    )
    app.init_session_state()
    state.update(overrides)
    monkeypatch.setattr(app, "request_scroll_to_top", lambda: None)
    return state


def _configure_jobs(monkeypatch, tmp_path):
    database_path = tmp_path / "jobs.db"
    storage_root = tmp_path / "storage"
    monkeypatch.setattr(job_service, "resolved_database_path", lambda: database_path)
    monkeypatch.setattr(storage_service, "resolved_storage_root", lambda: storage_root)
    monkeypatch.setenv(storage_service.LEGACY_STORAGE_ROOTS_ENV, "")
    return database_path, storage_root


def _quick_job(job_id="job-1", status="queued", user_id=1, workflow_run_id="run-1"):
    return {
        "job_id": job_id,
        "user_id": user_id,
        "task_type": "training",
        "status": status,
        "config": {
            "mode": "quick_modeling",
            "workflow_run_id": workflow_run_id,
            "platform_task_id": None,
        },
    }


def test_start_new_modeling_enters_first_task_and_rotates_run_id(monkeypatch):
    state = _install_state(
        monkeypatch,
        current_view="dashboard",
        page_mode="home",
        current_step_idx=5,
        workflow_run_id="old-run",
        active_training_job_id="old-job",
        completed_steps={"task", "upload"},
    )

    app.start_new_modeling_callback()

    assert state["current_view"] == "modeling"
    assert state["page_mode"] == "workflow"
    assert app.current_step()["id"] == "task"
    assert state["workflow_run_id"] != "old-run"
    assert state["active_training_job_id"] is None
    assert state["completed_steps"] == set()


def test_new_workflow_does_not_delete_old_background_job(monkeypatch, tmp_path):
    _configure_jobs(monkeypatch, tmp_path)
    old_job = job_service.create_job(user_id=1, task_type="training", config={"mode": "quick_modeling"})
    state = _install_state(monkeypatch, active_training_job_id=old_job["job_id"])

    app.start_new_modeling_callback()

    assert state["active_training_job_id"] is None
    assert job_service.get_job_internal(old_job["job_id"])["status"] == "queued"


@pytest.mark.parametrize("status", ["queued", "running"])
def test_continue_pending_quick_job_restores_training_state(monkeypatch, status):
    state = _install_state(
        monkeypatch,
        completed_steps={"stale"},
        skipped_steps={"stale"},
        step_errors={"stale": "error"},
    )
    job = _quick_job(status=status)
    monkeypatch.setattr(app, "current_user", lambda: {"id": 1})
    monkeypatch.setattr(app.cloud_jobs, "get_job_for_user", lambda job_id, user_id: job)

    app.continue_active_task_callback(job["job_id"], status)

    assert state["current_view"] == "modeling"
    assert state["page_mode"] == "workflow"
    assert state["quick_execution_path"] == "auto"
    assert state["task_locked"] is True
    assert app.current_step()["id"] == "training"
    assert state["completed_steps"] == {"task", "upload", "medical_config", "missing"}
    assert state["skipped_steps"] == set()
    assert state["step_errors"] == {}


def test_quick_auto_and_manual_are_mutually_exclusive(monkeypatch):
    state = _install_state(monkeypatch, quick_execution_path="auto")
    pending = _quick_job(status="running")
    monkeypatch.setattr(app, "get_active_quick_training_job", lambda: pending)

    app.quick_manual_path_callback()
    assert state["quick_execution_path"] == "auto"

    monkeypatch.setattr(app, "get_active_quick_training_job", lambda: _quick_job(status="failed"))
    app.quick_manual_path_callback()
    assert state["quick_execution_path"] == "manual"
    assert state["active_training_job_id"] is None
    assert app.current_step()["id"] == "medical_config"


def test_worker_offline_does_not_create_or_advance_quick_job():
    state = {
        "current_step_idx": 1,
        "active_training_job_id": None,
        "quick_execution_path": None,
        "completed_steps": {"task"},
    }
    original = {key: value.copy() if isinstance(value, set) else value for key, value in state.items()}
    created = []

    result = quick_job_service.submit_quick_job(
        state,
        lambda: created.append(True),
        worker_status={"available": False},
    )

    assert result is None
    assert created == []
    for key, value in original.items():
        assert state[key] == value


def test_quick_auto_submission_completes_automatic_steps(monkeypatch):
    df = pd.DataFrame({"x1": range(20), "x2": range(20, 40), "target": [0, 1] * 10})
    state = _install_state(
        monkeypatch,
        current_step_idx=1,
        raw_df=df,
        working_df=df,
        uploaded_filename="tiny.csv",
        workflow_run_id="run-submit",
    )
    job = _quick_job(job_id="job-new", status="queued", workflow_run_id="run-submit")
    job["_created"] = True
    monkeypatch.setattr(app, "current_user", lambda: {"id": 1})
    monkeypatch.setattr(app, "get_active_quick_training_job", lambda: None)
    monkeypatch.setattr(app.quick_job_service, "worker_is_ready_for_quick_job", lambda _state: True)
    monkeypatch.setattr(app, "validate_target_column", lambda *_args: (True, "", {}))
    monkeypatch.setattr(app.cloud_jobs, "get_job_by_idempotency_for_user", lambda *_args: None)
    monkeypatch.setattr(app, "ensure_platform_task", lambda **_kwargs: None)
    monkeypatch.setattr(app, "create_training_job_from_session", lambda *_args, **_kwargs: job)
    monkeypatch.setattr(app, "task_stage", lambda *_args, **_kwargs: None)

    submitted = app.run_quick_medical_analysis("target")

    assert submitted["job_id"] == "job-new"
    assert state["quick_execution_path"] == "auto"
    assert {"upload", "medical_config", "missing"}.issubset(state["completed_steps"])
    assert app.current_step()["id"] == "training"


@pytest.mark.parametrize("status", ["queued", "running"])
def test_pending_quick_job_hides_generic_navigation(monkeypatch, status):
    state = _install_state(
        monkeypatch,
        current_step_idx=app.TASK_MODES["quick"]["steps"].index("training"),
        quick_execution_path="auto",
        task_mode="quick",
        completed_steps={"task", "upload", "medical_config", "missing"},
    )
    captured = {}
    monkeypatch.setattr(app, "get_active_quick_training_job", lambda: _quick_job(status=status))
    monkeypatch.setattr(app, "render_workflow_shell", lambda **kwargs: captured.update(kwargs))
    monkeypatch.setattr(app, "mascot_img_html", lambda *_args, **_kwargs: "")
    monkeypatch.setattr(app, "render_active_task_dock", lambda: None)
    monkeypatch.setattr(app, "render_privacy_notice", lambda: None)
    monkeypatch.setattr(app, "render_current_step_page", lambda *_args: None)

    app.render_workflow_page()

    assert state["quick_execution_path"] == "auto"
    assert captured["show_prev"] is False
    assert captured["show_primary"] is False
    assert captured["reset_disabled"] is True


def test_successful_continue_loads_results_and_enters_report(monkeypatch):
    state = _install_state(monkeypatch)
    job = _quick_job(status="success")
    monkeypatch.setattr(app, "current_user", lambda: {"id": 1})
    monkeypatch.setattr(app.cloud_jobs, "get_job_for_user", lambda *_args: job)

    def load_result(resolved_job):
        assert resolved_job is job
        state["training_completed"] = True
        state["completed_steps"].add("training")
        return True

    monkeypatch.setattr(app, "load_training_job_result_into_session", load_result)

    app.continue_active_task_callback(job["job_id"], "success")

    assert state["training_completed"] is True
    assert app.current_step()["id"] == "report"
    assert "external" in state["skipped_steps"]


def test_failed_job_can_return_to_upload_and_resubmit(monkeypatch):
    state = _install_state(monkeypatch)
    failed = _quick_job(status="failed")
    monkeypatch.setattr(app, "current_user", lambda: {"id": 1})
    monkeypatch.setattr(app.cloud_jobs, "get_job_for_user", lambda *_args: failed)
    monkeypatch.setattr(app, "get_active_quick_training_job", lambda: failed)

    app.continue_active_task_callback(failed["job_id"], "failed")
    assert app.current_step()["id"] == "training"

    app.quick_retry_after_failure_callback()
    assert state["quick_execution_path"] is None
    assert state["active_training_job_id"] is None
    assert app.current_step()["id"] == "upload"


def test_reset_rotates_workflow_run_id(monkeypatch):
    state = _install_state(monkeypatch, workflow_run_id="before", quick_execution_path="manual")
    app.workflow_reset_callback()
    assert state["workflow_run_id"] != "before"
    assert state["active_training_job_id"] is None


def test_task_mode_change_clears_old_step_state(monkeypatch):
    state = _install_state(
        monkeypatch,
        task_mode="quick",
        task_mode_label=app.TASK_MODES["standard"]["name"],
        quick_execution_path="manual",
        completed_steps={"task", "upload", "training"},
        skipped_steps={"external"},
        step_errors={"training": "old"},
        active_training_job_id="old-job",
        workflow_run_id="old-run",
    )

    app.handle_task_mode_change()

    assert state["task_mode"] == "standard"
    assert state["completed_steps"] == set()
    assert state["skipped_steps"] == set()
    assert state["step_errors"] == {}
    assert state["active_training_job_id"] is None
    assert state["workflow_run_id"] != "old-run"
    assert app.current_step()["id"] == "task"


def test_forward_jump_cannot_bypass_prerequisites(monkeypatch):
    state = _install_state(monkeypatch, current_step_idx=0, completed_steps=set(), skipped_steps=set())
    target = app.active_step_index_by_id("training")
    ok, message = app.can_jump_to(target)
    assert ok is False
    assert "前置步骤" in message

    app.workflow_jump_callback(target)
    assert state["current_step_idx"] == 0
    assert "task" in state["step_errors"]


def test_session_loss_recovers_exact_active_job_for_owner_only(monkeypatch, tmp_path):
    _configure_jobs(monkeypatch, tmp_path)
    user_a_job = job_service.create_job(
        user_id=1,
        task_type="training",
        config={"mode": "quick_modeling", "workflow_run_id": "run-a"},
    )
    job_service.create_job(
        user_id=2,
        task_type="training",
        config={"mode": "quick_modeling", "workflow_run_id": "run-b"},
    )
    _install_state(monkeypatch, active_training_job_id=None, workflow_run_id=None)
    monkeypatch.setattr(app, "current_user", lambda: {"id": 1})

    recovered = app.query_dashboard_active_quick_job()

    assert recovered["job_id"] == user_a_job["job_id"]
    assert recovered["user_id"] == 1
    assert job_service.get_job_for_user(user_a_job["job_id"], 2) is None

