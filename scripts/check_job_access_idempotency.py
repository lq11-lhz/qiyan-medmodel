from __future__ import annotations

import sqlite3

from services import job_service, storage_service


def _use_temp_db(monkeypatch, tmp_path):
    database_path = tmp_path / "jobs.db"
    monkeypatch.setattr(job_service, "resolved_database_path", lambda: database_path)
    monkeypatch.setattr(storage_service, "resolved_storage_root", lambda: tmp_path)
    return database_path


def _create_job(tmp_path, user_id, name, **values):
    return job_service.create_job(
        user_id=user_id,
        task_type=values.pop("task_type", "training"),
        output_dir=str(tmp_path / name),
        config=values.pop("config", {"mode": "quick_modeling"}),
        **values,
    )


def test_cross_user_query_cancel_and_result_access(monkeypatch, tmp_path):
    _use_temp_db(monkeypatch, tmp_path)
    queued_job = _create_job(tmp_path, 101, "user-a-queued")
    result_job = _create_job(tmp_path, 101, "user-a-result", status="success")
    result_path = tmp_path / "user-a-result" / "result.json"
    result_path.write_text("{}", encoding="utf-8")
    job_service.update_job_internal(result_job["job_id"], result_json_path=str(result_path))

    assert job_service.get_job_for_user(queued_job["job_id"], 101)["job_id"] == queued_job["job_id"]
    assert job_service.get_job_for_user(queued_job["job_id"], 202) is None
    assert job_service.cancel_job_for_user(queued_job["job_id"], 202) is False
    assert job_service.get_job_result_for_user(result_job["job_id"], 202) is None
    assert job_service.get_job_result_for_user(result_job["job_id"], 101)["job_id"] == result_job["job_id"]
    assert job_service.get_job_internal(queued_job["job_id"])["status"] == "queued"


def test_idempotent_create_returns_original_job(monkeypatch, tmp_path):
    _use_temp_db(monkeypatch, tmp_path)
    key = "quick:101:workflow-one"
    first = _create_job(tmp_path, 101, "first", idempotency_key=key)
    second = _create_job(tmp_path, 101, "second", idempotency_key=key)

    assert first["job_id"] == second["job_id"]
    assert first["_created"] is True
    assert second["_created"] is False
    assert not (tmp_path / "second").exists()
    with job_service.connect() as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM jobs WHERE user_id=? AND idempotency_key=?",
            (101, key),
        ).fetchone()[0]
    assert count == 1


def test_different_workflows_create_different_jobs(monkeypatch, tmp_path):
    _use_temp_db(monkeypatch, tmp_path)
    first = _create_job(
        tmp_path, 101, "workflow-one", idempotency_key="quick:101:workflow-one"
    )
    second = _create_job(
        tmp_path, 101, "workflow-two", idempotency_key="quick:101:workflow-two"
    )

    assert first["job_id"] != second["job_id"]


def test_find_active_job_filters_user_status_mode_and_order(monkeypatch, tmp_path):
    _use_temp_db(monkeypatch, tmp_path)
    _create_job(tmp_path, 101, "success", status="success")
    _create_job(tmp_path, 101, "failed", status="failed")
    older = _create_job(tmp_path, 101, "older", status="queued")
    newest = _create_job(tmp_path, 101, "newest", status="running")
    _create_job(tmp_path, 202, "other-user", status="running")
    _create_job(
        tmp_path,
        101,
        "other-mode",
        status="running",
        config={"mode": "standard_modeling"},
    )
    with job_service.connect() as conn:
        conn.execute(
            "UPDATE jobs SET created_at=? WHERE job_id=?",
            ("2026-01-01T00:00:00+00:00", older["job_id"]),
        )
        conn.execute(
            "UPDATE jobs SET created_at=? WHERE job_id=?",
            ("2026-01-01T00:00:01+00:00", newest["job_id"]),
        )

    active = job_service.find_active_job_for_user(
        101,
        job_type="training",
        statuses=("queued", "running"),
        mode="quick_modeling",
    )

    assert active["job_id"] == newest["job_id"]
    assert active["user_id"] == 101
    assert active["status"] in {"queued", "running"}
    assert active["config"]["mode"] == "quick_modeling"


def test_legacy_null_idempotency_jobs_survive_repeated_init(monkeypatch, tmp_path):
    database_path = _use_temp_db(monkeypatch, tmp_path)
    with sqlite3.connect(database_path) as conn:
        conn.execute(
            """
            CREATE TABLE jobs (
                job_id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                task_type TEXT NOT NULL,
                status TEXT NOT NULL,
                progress INTEGER NOT NULL DEFAULT 0,
                input_file_path TEXT,
                output_dir TEXT,
                result_json_path TEXT,
                report_path TEXT,
                model_artifact_path TEXT,
                error_message TEXT,
                created_at TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                config_json TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO jobs (job_id,user_id,task_type,status,progress,created_at,config_json) "
            "VALUES ('legacy-job',101,'training','success',100,?, '{}')",
            ("2025-01-01T00:00:00+00:00",),
        )

    job_service.init_jobs_db()
    job_service.init_jobs_db()
    legacy = job_service.get_job_for_user("legacy-job", 101)
    another = _create_job(tmp_path, 101, "new-null-key")

    assert legacy is not None
    assert legacy["idempotency_key"] is None
    assert another["idempotency_key"] is None
    with job_service.connect() as conn:
        null_count = conn.execute(
            "SELECT COUNT(*) FROM jobs WHERE user_id=? AND idempotency_key IS NULL", (101,)
        ).fetchone()[0]
    assert null_count == 2
