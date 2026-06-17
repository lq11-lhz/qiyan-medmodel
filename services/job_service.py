from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from database.db import database_url
from services import storage_service


JOB_STATUSES = {"created", "uploaded", "queued", "running", "success", "failed", "cancelled"}
JOB_TYPES = {"training", "external_validation", "report_generation", "save_model"}
JOB_ROOT = Path("outputs/jobs")


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def dt_text(value: datetime | None = None) -> str:
    return (value or utc_now()).isoformat()


def db_path() -> Path:
    url = database_url()
    if url.startswith("sqlite:///"):
        return Path(url.replace("sqlite:///", "", 1))
    return Path("data/qiyan_medmodel.db")


def connect() -> sqlite3.Connection:
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


def init_jobs_db() -> None:
    with connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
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
        conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_status_created ON jobs(status, created_at)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_user_created ON jobs(user_id, created_at)")


def row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    data = dict(row)
    try:
        data["config"] = json.loads(data.get("config_json") or "{}")
    except Exception:
        data["config"] = {}
    return data


def job_dir(user_id: int, job_id: str) -> Path:
    return JOB_ROOT / str(user_id) / job_id


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_job(
    *,
    user_id: int,
    task_type: str,
    input_file_path: str | None = None,
    config: dict[str, Any] | None = None,
    status: str = "queued",
    output_dir: str | None = None,
) -> dict[str, Any]:
    if task_type not in JOB_TYPES:
        raise ValueError(f"Unsupported job task_type: {task_type}")
    if status not in JOB_STATUSES:
        raise ValueError(f"Unsupported job status: {status}")
    init_jobs_db()
    job_id = f"JOB{utc_now().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:8]}"
    out_dir = Path(output_dir) if output_dir else Path(storage_service.build_job_output_dir(user_id=user_id, job_id=job_id)["local_path"])
    out_dir.mkdir(parents=True, exist_ok=True)
    created = dt_text()
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO jobs
            (job_id, user_id, task_type, status, progress, input_file_path, output_dir,
             created_at, config_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                user_id,
                task_type,
                status,
                0 if status in {"created", "uploaded", "queued"} else 1,
                input_file_path,
                str(out_dir),
                created,
                json.dumps(config or {}, ensure_ascii=False, default=str),
            ),
        )
    return get_job(job_id) or {"job_id": job_id, "user_id": user_id, "task_type": task_type}


def get_job(job_id: str) -> dict[str, Any] | None:
    init_jobs_db()
    with connect() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
    return row_to_dict(row)


def list_jobs(user_id: int | None = None, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    init_jobs_db()
    clauses = []
    params: list[Any] = []
    if user_id is not None:
        clauses.append("user_id=?")
        params.append(user_id)
    if status is not None:
        clauses.append("status=?")
        params.append(status)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(int(limit))
    with connect() as conn:
        rows = conn.execute(f"SELECT * FROM jobs {where} ORDER BY created_at DESC LIMIT ?", params).fetchall()
    return [row_to_dict(row) for row in rows]


def claim_next_queued_job(task_types: list[str] | None = None) -> dict[str, Any] | None:
    init_jobs_db()
    now = dt_text()
    type_clause = ""
    params: list[Any] = []
    if task_types:
        placeholders = ",".join("?" for _ in task_types)
        type_clause = f" AND task_type IN ({placeholders})"
        params.extend(task_types)
    with connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            f"SELECT * FROM jobs WHERE status='queued'{type_clause} ORDER BY created_at ASC LIMIT 1",
            params,
        ).fetchone()
        if row is None:
            conn.commit()
            return None
        conn.execute(
            "UPDATE jobs SET status='running', progress=1, started_at=COALESCE(started_at, ?) WHERE job_id=?",
            (now, row["job_id"]),
        )
        conn.commit()
    return get_job(row["job_id"])


def recover_stale_running_jobs(timeout_minutes: int = 240) -> int:
    init_jobs_db()
    with connect() as conn:
        cursor = conn.execute(
            """
            UPDATE jobs
               SET status='queued',
                   progress=0,
                   started_at=NULL,
                   error_message='Recovered stale running job after worker interruption.'
             WHERE status='running'
               AND started_at IS NOT NULL
               AND datetime(started_at) < datetime('now', ?)
            """,
            (f"-{int(timeout_minutes)} minutes",),
        )
    return cursor.rowcount


def update_job(job_id: str, **values: Any) -> dict[str, Any] | None:
    init_jobs_db()
    allowed = {
        "status",
        "progress",
        "input_file_path",
        "output_dir",
        "result_json_path",
        "report_path",
        "model_artifact_path",
        "error_message",
        "started_at",
        "finished_at",
        "config_json",
    }
    updates = []
    params: list[Any] = []
    now = dt_text()
    status = values.get("status")
    if status is not None and status not in JOB_STATUSES:
        raise ValueError(f"Unsupported job status: {status}")
    for key, value in values.items():
        if key not in allowed:
            continue
        if key == "progress" and value is not None:
            value = max(0, min(100, int(value)))
        if key == "config_json" and not isinstance(value, str):
            value = json.dumps(value or {}, ensure_ascii=False, default=str)
        updates.append(f"{key}=?")
        params.append(value)
    if status == "running" and "started_at" not in values:
        updates.append("started_at=COALESCE(started_at, ?)")
        params.append(now)
    if status in {"success", "failed", "cancelled"} and "finished_at" not in values:
        updates.append("finished_at=?")
        params.append(now)
    if not updates:
        return get_job(job_id)
    params.append(job_id)
    with connect() as conn:
        conn.execute(f"UPDATE jobs SET {', '.join(updates)} WHERE job_id=?", params)
    return get_job(job_id)


def cancel_job(job_id: str, user_id: int | None = None) -> bool:
    init_jobs_db()
    params: list[Any] = [dt_text(), job_id]
    user_clause = ""
    if user_id is not None:
        user_clause = " AND user_id=?"
        params.append(user_id)
    with connect() as conn:
        cursor = conn.execute(
            f"UPDATE jobs SET status='cancelled', finished_at=? WHERE job_id=?{user_clause} AND status IN ('created','uploaded','queued')",
            params,
        )
    return cursor.rowcount > 0
