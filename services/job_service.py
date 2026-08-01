from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from services import storage_service
from services.runtime_config import resolved_database_path


JOB_STATUSES = {"created", "uploaded", "queued", "running", "success", "failed", "cancelled"}
JOB_TYPES = {"training", "external_validation", "report_generation", "save_model"}
JOB_ROOT = Path("outputs/jobs")
DEFAULT_WORKER_OFFLINE_AFTER_SECONDS = 30
_INIT_LOCK = threading.Lock()
_INITIALIZED_DATABASES: set[Path] = set()


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def dt_text(value: datetime | None = None) -> str:
    return (value or utc_now()).isoformat()


def db_path() -> Path:
    return resolved_database_path()


def connect() -> sqlite3.Connection:
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


def init_jobs_db() -> None:
    database_path = db_path().resolve()
    if database_path in _INITIALIZED_DATABASES:
        return
    with _INIT_LOCK:
        if database_path in _INITIALIZED_DATABASES:
            return
        _initialize_jobs_db()
        _INITIALIZED_DATABASES.add(database_path)


def _initialize_jobs_db() -> None:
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
                config_json TEXT,
                idempotency_key TEXT NULL
            )
            """
        )
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()}
        if "idempotency_key" not in columns:
            try:
                conn.execute("ALTER TABLE jobs ADD COLUMN idempotency_key TEXT NULL")
            except sqlite3.OperationalError as exc:
                if "duplicate column name" not in str(exc).lower():
                    raise
        conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_status_created ON jobs(status, created_at)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_user_created ON jobs(user_id, created_at)")
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_user_idempotency "
            "ON jobs(user_id, idempotency_key)"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS worker_heartbeats (
                worker_id TEXT PRIMARY KEY,
                hostname TEXT NOT NULL,
                pid INTEGER NOT NULL,
                status TEXT NOT NULL,
                started_at TEXT NOT NULL,
                last_heartbeat_at TEXT NOT NULL,
                current_job_id TEXT,
                python_executable TEXT NOT NULL,
                project_root TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_worker_heartbeats_last_seen "
            "ON worker_heartbeats(last_heartbeat_at DESC)"
        )


def update_worker_heartbeat(
    *,
    worker_id: str,
    hostname: str,
    pid: int,
    status: str,
    python_executable: str,
    project_root: str,
    current_job_id: str | None = None,
    started_at: str | None = None,
) -> dict[str, Any]:
    if status not in {"idle", "busy", "stopped"}:
        raise ValueError(f"Unsupported worker status: {status}")
    init_jobs_db()
    now = dt_text()
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO worker_heartbeats
                (worker_id, hostname, pid, status, started_at, last_heartbeat_at,
                 current_job_id, python_executable, project_root, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(worker_id) DO UPDATE SET
                hostname=excluded.hostname,
                pid=excluded.pid,
                status=excluded.status,
                last_heartbeat_at=excluded.last_heartbeat_at,
                current_job_id=excluded.current_job_id,
                python_executable=excluded.python_executable,
                project_root=excluded.project_root,
                updated_at=excluded.updated_at
            """,
            (
                worker_id,
                hostname,
                int(pid),
                status,
                started_at or now,
                now,
                current_job_id,
                python_executable,
                project_root,
                now,
            ),
        )
    return get_worker_status(worker_id) or {"worker_id": worker_id, "status": status}


def get_worker_status(worker_id: str) -> dict[str, Any] | None:
    init_jobs_db()
    with connect() as conn:
        row = conn.execute(
            "SELECT * FROM worker_heartbeats WHERE worker_id=?", (worker_id,)
        ).fetchone()
    return dict(row) if row else None


def get_latest_worker_status() -> dict[str, Any] | None:
    init_jobs_db()
    with connect() as conn:
        row = conn.execute(
            "SELECT * FROM worker_heartbeats ORDER BY last_heartbeat_at DESC LIMIT 1"
        ).fetchone()
    return dict(row) if row else None


def _heartbeat_age_seconds(value: str, now: datetime | None = None) -> float:
    heartbeat_at = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if heartbeat_at.tzinfo is None:
        heartbeat_at = heartbeat_at.replace(tzinfo=timezone.utc)
    return max(0.0, ((now or utc_now()) - heartbeat_at.astimezone(timezone.utc)).total_seconds())


def is_worker_available(max_age_seconds: int | float | None = None) -> dict[str, Any]:
    max_age = float(
        max_age_seconds
        if max_age_seconds is not None
        else os.getenv("WORKER_OFFLINE_AFTER_SECONDS", str(DEFAULT_WORKER_OFFLINE_AFTER_SECONDS))
    )
    init_jobs_db()
    with connect() as conn:
        workers = [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM worker_heartbeats ORDER BY last_heartbeat_at DESC"
            ).fetchall()
        ]
    if not workers:
        return {
            "available": False,
            "worker_id": None,
            "status": None,
            "current_job_id": None,
            "last_heartbeat_at": None,
            "age_seconds": None,
        }
    for worker in workers:
        age_seconds = _heartbeat_age_seconds(worker["last_heartbeat_at"])
        if worker["status"] != "stopped" and age_seconds <= max_age:
            return {
                "available": True,
                "worker_id": worker["worker_id"],
                "status": worker["status"],
                "current_job_id": worker.get("current_job_id"),
                "last_heartbeat_at": worker["last_heartbeat_at"],
                "age_seconds": age_seconds,
            }
    latest = workers[0]
    age_seconds = _heartbeat_age_seconds(latest["last_heartbeat_at"])
    return {
        "available": False,
        "worker_id": latest["worker_id"],
        "status": latest["status"],
        "current_job_id": latest.get("current_job_id"),
        "last_heartbeat_at": latest["last_heartbeat_at"],
        "age_seconds": age_seconds,
    }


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
    resolved = storage_service.resolve_storage_reference(path)
    with resolved.open("rb") as handle:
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
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    if task_type not in JOB_TYPES:
        raise ValueError(f"Unsupported job task_type: {task_type}")
    if status not in JOB_STATUSES:
        raise ValueError(f"Unsupported job status: {status}")
    init_jobs_db()
    normalized_key = str(idempotency_key).strip() if idempotency_key else None
    stored_input = storage_service.to_storage_uri(input_file_path) if input_file_path else None
    job_id = f"JOB{utc_now().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:8]}"
    created = dt_text()
    with connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        if normalized_key:
            existing = conn.execute(
                "SELECT * FROM jobs WHERE user_id=? AND idempotency_key=?",
                (int(user_id), normalized_key),
            ).fetchone()
            if existing:
                conn.commit()
                result = row_to_dict(existing) or {}
                result["_created"] = False
                return result
        if output_dir:
            out_dir = storage_service.resolve_storage_reference(output_dir, must_exist=False)
            stored_output_dir = storage_service.to_storage_uri(out_dir)
        else:
            output_info = storage_service.build_job_output_dir(user_id=user_id, job_id=job_id)
            out_dir = Path(output_info["local_path"])
            stored_output_dir = output_info["storage_uri"]
        out_dir.mkdir(parents=True, exist_ok=True)
        conn.execute(
            """
            INSERT INTO jobs
            (job_id, user_id, task_type, status, progress, input_file_path, output_dir,
             created_at, config_json, idempotency_key)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                user_id,
                task_type,
                status,
                0 if status in {"created", "uploaded", "queued"} else 1,
                stored_input,
                stored_output_dir,
                created,
                json.dumps(config or {}, ensure_ascii=False, default=str),
                normalized_key,
            ),
        )
        conn.commit()
    result = get_job_internal(job_id) or {
        "job_id": job_id,
        "user_id": user_id,
        "task_type": task_type,
    }
    result["_created"] = True
    return result


def get_job_internal(job_id: str) -> dict[str, Any] | None:
    init_jobs_db()
    with connect() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
    return row_to_dict(row)


def get_job_for_user(job_id: str, user_id: int) -> dict[str, Any] | None:
    init_jobs_db()
    with connect() as conn:
        row = conn.execute(
            "SELECT * FROM jobs WHERE job_id=? AND user_id=?",
            (job_id, int(user_id)),
        ).fetchone()
    return row_to_dict(row)


def get_job_result_for_user(job_id: str, user_id: int) -> dict[str, Any] | None:
    job = get_job_for_user(job_id, user_id)
    if not job or job.get("status") != "success" or not job.get("result_json_path"):
        return None
    return job


def get_job_by_idempotency_for_user(
    user_id: int, idempotency_key: str
) -> dict[str, Any] | None:
    init_jobs_db()
    with connect() as conn:
        row = conn.execute(
            "SELECT * FROM jobs WHERE user_id=? AND idempotency_key=?",
            (int(user_id), idempotency_key),
        ).fetchone()
    return row_to_dict(row)


def list_jobs_internal(status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    init_jobs_db()
    clauses = []
    params: list[Any] = []
    if status is not None:
        clauses.append("status=?")
        params.append(status)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(int(limit))
    with connect() as conn:
        rows = conn.execute(f"SELECT * FROM jobs {where} ORDER BY created_at DESC LIMIT ?", params).fetchall()
    return [row_to_dict(row) for row in rows]


def list_jobs_for_user(
    user_id: int,
    *,
    status: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[dict[str, Any]]:
    init_jobs_db()
    clauses = ["user_id=?"]
    params: list[Any] = [int(user_id)]
    if status is not None:
        clauses.append("status=?")
        params.append(status)
    params.extend([int(limit), int(offset)])
    with connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM jobs WHERE {' AND '.join(clauses)} "
            "ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
            params,
        ).fetchall()
    return [row_to_dict(row) for row in rows]


def find_active_job_for_user(
    user_id: int,
    *,
    job_type: str | None = None,
    statuses: tuple[str, ...] = ("queued", "running"),
    mode: str | None = None,
) -> dict[str, Any] | None:
    if not statuses:
        return None
    invalid_statuses = set(statuses) - JOB_STATUSES
    if invalid_statuses:
        raise ValueError(f"Unsupported job statuses: {sorted(invalid_statuses)}")
    clauses = ["user_id=?", f"status IN ({','.join('?' for _ in statuses)})"]
    params: list[Any] = [int(user_id), *statuses]
    if job_type:
        clauses.append("task_type=?")
        params.append(job_type)
    if mode:
        clauses.append("json_extract(config_json, '$.mode')=?")
        params.append(mode)
    init_jobs_db()
    with connect() as conn:
        row = conn.execute(
            f"SELECT * FROM jobs WHERE {' AND '.join(clauses)} "
            "ORDER BY created_at DESC, rowid DESC LIMIT 1",
            params,
        ).fetchone()
    return row_to_dict(row)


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
    return get_job_internal(row["job_id"])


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


def update_job_internal(job_id: str, **values: Any) -> dict[str, Any] | None:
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
        if key in {
            "input_file_path",
            "output_dir",
            "result_json_path",
            "report_path",
            "model_artifact_path",
        } and value is not None:
            value = storage_service.to_storage_uri(value)
        updates.append(f"{key}=?")
        params.append(value)
    if status == "running" and "started_at" not in values:
        updates.append("started_at=COALESCE(started_at, ?)")
        params.append(now)
    if status in {"success", "failed", "cancelled"} and "finished_at" not in values:
        updates.append("finished_at=?")
        params.append(now)
    if not updates:
        return get_job_internal(job_id)
    params.append(job_id)
    with connect() as conn:
        conn.execute(f"UPDATE jobs SET {', '.join(updates)} WHERE job_id=?", params)
    return get_job_internal(job_id)


def cancel_job_for_user(job_id: str, user_id: int) -> bool:
    init_jobs_db()
    params: list[Any] = [dt_text(), job_id, int(user_id)]
    with connect() as conn:
        cursor = conn.execute(
            "UPDATE jobs SET status='cancelled', finished_at=? "
            "WHERE job_id=? AND user_id=? AND status IN ('created','uploaded','queued')",
            params,
        )
    return cursor.rowcount > 0
