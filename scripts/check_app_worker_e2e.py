from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd

import app
from school_worker import worker
from services import job_service, storage_service


def _configure(monkeypatch, tmp_path):
    database_path = tmp_path / "jobs.db"
    storage_root = tmp_path / "storage"
    monkeypatch.setattr(job_service, "resolved_database_path", lambda: database_path)
    monkeypatch.setattr(storage_service, "resolved_storage_root", lambda: storage_root)
    monkeypatch.setenv(storage_service.LEGACY_STORAGE_ROOTS_ENV, "")
    return database_path, storage_root


def _tiny_df():
    rng = np.random.default_rng(17)
    x1 = rng.normal(size=48)
    x2 = rng.normal(size=48)
    target = (x1 + 0.35 * x2 > 0).astype(int)
    return pd.DataFrame({"x1": x1, "x2": x2, "target": target})


def test_app_worker_once_success_and_local_storage(monkeypatch, tmp_path):
    _, storage_root = _configure(monkeypatch, tmp_path)
    input_path = storage_root / "seed" / "tiny.joblib"
    input_path.parent.mkdir(parents=True)
    joblib.dump(_tiny_df(), input_path)
    job = job_service.create_job(
        user_id=1,
        task_type="training",
        input_file_path=str(input_path),
        config={
            "mode": "quick_modeling",
            "workflow_run_id": "e2e-success",
            "feature_columns": ["x1", "x2"],
            "target_column": "target",
            "model_task_type": "分类",
            "model_names": ["Logistic Regression"],
            "test_size": 0.25,
            "speed_mode": "快速模式",
            "auto_save_model": False,
        },
    )

    assert job["input_file_path"].startswith("local://")
    assert job["output_dir"].startswith("local://")
    run = worker.run_once(["training"])
    assert run.claimed is True and run.succeeded is True

    completed = job_service.get_job_internal(job["job_id"])
    assert completed["status"] == "success"
    for field in ("input_file_path", "output_dir", "result_json_path", "model_artifact_path"):
        assert completed[field] is None or completed[field].startswith("local://")
        assert str(tmp_path) not in str(completed[field])

    summary_path = storage_service.resolve_storage_reference(completed["result_json_path"])
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for key in ("result_bundle_path", "metrics_csv", "feature_importance_csv"):
        assert summary[key] is None or summary[key].startswith("local://")
        if summary[key]:
            assert storage_service.resolve_storage_reference(summary[key]).exists()

    state = {"completed_steps": set(), "step_errors": {}}
    monkeypatch.setattr(app, "st", SimpleNamespace(session_state=state, info=lambda *_args, **_kwargs: None))
    monkeypatch.setattr(app, "current_user", lambda: {"id": 1})
    monkeypatch.setattr(app, "plot_confusion_matrix", lambda *_args, **_kwargs: "confusion")
    monkeypatch.setattr(app, "plot_feature_importance", lambda *_args, **_kwargs: "importance")
    assert app.load_training_job_result_into_session(completed) is True
    assert state["training_completed"] is True
    assert state["active_training_job_id"] == job["job_id"]
    assert state["best_model_name"] == summary["best_model_name"]
    assert state["report_ready"] is True


def test_worker_once_failure_exit_and_safe_error(monkeypatch, tmp_path):
    database_path, storage_root = _configure(monkeypatch, tmp_path)
    failed_job = job_service.create_job(
        user_id=1,
        task_type="training",
        config={
            "mode": "quick_modeling",
            "workflow_run_id": "e2e-failure",
            "feature_columns": ["x1", "x2"],
            "target_column": "target",
            "model_names": ["Logistic Regression"],
            "auto_save_model": False,
        },
    )
    env = os.environ.copy()
    env.update(
        {
            "DATABASE_URL": f"sqlite:///{database_path.as_posix()}",
            "LOCAL_STORAGE_ROOT": str(storage_root),
            "LEGACY_STORAGE_ROOTS": "",
            "WORKER_HEARTBEAT_SECONDS": "1",
        }
    )
    result = subprocess.run(
        [sys.executable, "-m", "school_worker.worker", "--once", "--task-type", "training"],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode != 0
    stored = job_service.get_job_internal(failed_job["job_id"])
    assert stored["status"] == "failed"
    assert str(tmp_path) not in (stored["error_message"] or "")
    assert "Traceback" not in (stored["error_message"] or "")
    assert stored["error_message"].startswith("任务执行失败，请稍后重试或联系管理员。\n错误编号：ERR-")
    error_path = storage_service.resolve_storage_reference(stored["output_dir"]) / "error.txt"
    assert error_path.read_text(encoding="utf-8") == stored["error_message"]
    error_context = json.loads(
        (error_path.parent / "error_context.json").read_text(encoding="utf-8")
    )
    assert set(error_context) == {"error_id", "error_type", "stage", "job_id"}
