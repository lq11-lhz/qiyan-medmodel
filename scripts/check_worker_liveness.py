from __future__ import annotations

from datetime import timedelta

from cloud_app import jobs as cloud_jobs
from school_worker import executor, worker
from services import job_service, quick_job_service, storage_service


def _use_temp_db(monkeypatch, tmp_path):
    database_path = tmp_path / "jobs.db"
    monkeypatch.setattr(job_service, "resolved_database_path", lambda: database_path)
    monkeypatch.setattr(storage_service, "resolved_storage_root", lambda: tmp_path)
    return database_path


def test_heartbeat_fresh_then_stale(monkeypatch, tmp_path):
    _use_temp_db(monkeypatch, tmp_path)
    job_service.update_worker_heartbeat(
        worker_id="worker-test",
        hostname="test-host",
        pid=123,
        status="idle",
        python_executable="python",
        project_root=str(tmp_path),
    )

    fresh = job_service.is_worker_available(max_age_seconds=30)
    assert fresh["available"] is True
    assert fresh["worker_id"] == "worker-test"
    assert fresh["status"] == "idle"

    stale_at = job_service.dt_text(job_service.utc_now() - timedelta(seconds=31))
    with job_service.connect() as conn:
        conn.execute(
            "UPDATE worker_heartbeats SET last_heartbeat_at=?, updated_at=? WHERE worker_id=?",
            (stale_at, stale_at, "worker-test"),
        )

    stale = job_service.is_worker_available(max_age_seconds=30)
    assert stale["available"] is False
    assert stale["age_seconds"] >= 30


def test_failed_job_isolated_and_next_job_succeeds(monkeypatch, tmp_path):
    _use_temp_db(monkeypatch, tmp_path)
    job_a = job_service.create_job(
        user_id=1,
        task_type="training",
        config={"mode": "test"},
        output_dir=str(tmp_path / "job-a"),
    )
    job_b = job_service.create_job(
        user_id=1,
        task_type="training",
        config={"mode": "test"},
        output_dir=str(tmp_path / "job-b"),
    )
    with job_service.connect() as conn:
        conn.execute(
            "UPDATE jobs SET created_at=? WHERE job_id=?",
            ("2026-01-01T00:00:00+00:00", job_a["job_id"]),
        )
        conn.execute(
            "UPDATE jobs SET created_at=? WHERE job_id=?",
            ("2026-01-01T00:00:01+00:00", job_b["job_id"]),
        )

    def controlled_training(job):
        if job["job_id"] == job_a["job_id"]:
            raise ValueError("controlled failure")
        cloud_jobs.register_result_internal(job["job_id"])
        return {"job_id": job["job_id"], "status": "success"}

    monkeypatch.setattr(executor, "execute_training_job", controlled_training)

    first = worker.run_once()
    second = worker.run_once()

    assert first.claimed is True and first.succeeded is False
    assert job_service.get_job_internal(job_a["job_id"])["status"] == "failed"
    assert second.claimed is True and second.succeeded is True
    assert job_service.get_job_internal(job_b["job_id"])["status"] == "success"


def test_quick_submission_is_blocked_when_worker_offline():
    state = {
        "active_training_job_id": None,
        "quick_execution_path": None,
        "completed_steps": ["upload"],
    }
    original_state = dict(state)
    created = []

    result = quick_job_service.submit_quick_job(
        state,
        lambda: created.append("created") or {"job_id": "should-not-exist"},
        worker_status={"available": False},
    )

    assert result is None
    assert created == []
    assert state["active_training_job_id"] is original_state["active_training_job_id"]
    assert state["quick_execution_path"] is original_state["quick_execution_path"]
    assert state["completed_steps"] == original_state["completed_steps"]
    assert state["quick_worker_error"] == quick_job_service.QUICK_WORKER_ERROR_MESSAGE
