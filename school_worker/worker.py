from __future__ import annotations

import argparse
import logging
import os
import socket
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from services.runtime_config import RuntimeConfigError, validate_production_config


if __name__ == "__main__":
    try:
        validate_production_config()
    except RuntimeConfigError as exc:
        print(f"Runtime configuration invalid: {exc}", file=sys.stderr)
        raise SystemExit(2) from None

from cloud_app import jobs as cloud_jobs
from services import job_service
from school_worker.executor import JobExecutionError, execute_job


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunResult:
    claimed: bool
    succeeded: bool | None
    job_id: str | None = None


class WorkerHeartbeat:
    def __init__(self, interval_seconds: float) -> None:
        self.interval_seconds = max(1.0, float(interval_seconds))
        self.worker_id = os.getenv("WORKER_ID") or (
            f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"
        )
        self.hostname = socket.gethostname()
        self.pid = os.getpid()
        self.python_executable = sys.executable
        self.project_root = str(Path(__file__).resolve().parents[1])
        self.started_at = job_service.dt_text()
        self._status = "idle"
        self._current_job_id: str | None = None
        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._heartbeat_loop,
            name="worker-heartbeat",
            daemon=True,
        )

    def _write(self) -> None:
        with self._state_lock:
            status = self._status
            current_job_id = self._current_job_id
        job_service.update_worker_heartbeat(
            worker_id=self.worker_id,
            hostname=self.hostname,
            pid=self.pid,
            status=status,
            started_at=self.started_at,
            current_job_id=current_job_id,
            python_executable=self.python_executable,
            project_root=self.project_root,
        )

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.wait(self.interval_seconds):
            try:
                self._write()
            except Exception:
                logger.exception("Worker heartbeat update failed: worker_id=%s", self.worker_id)

    def start(self) -> None:
        self._write()
        logger.info("Worker heartbeat registered: worker_id=%s", self.worker_id)
        self._thread.start()

    def set_job(self, job_id: str | None) -> None:
        with self._state_lock:
            self._status = "busy" if job_id else "idle"
            self._current_job_id = job_id
        self._write()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=min(self.interval_seconds, 5.0))
        with self._state_lock:
            self._status = "stopped"
            self._current_job_id = None
        try:
            self._write()
        except Exception:
            logger.exception("Failed to persist worker stop: worker_id=%s", self.worker_id)
        logger.info("Worker stopped: worker_id=%s", self.worker_id)


def run_once(
    task_types: list[str] | None = None,
    heartbeat: WorkerHeartbeat | None = None,
) -> RunResult:
    job = cloud_jobs.claim_job(task_types=task_types)
    if not job:
        return RunResult(claimed=False, succeeded=None)
    job_id = job["job_id"]
    logger.info("Job claimed: worker_id=%s job_id=%s task_type=%s", getattr(heartbeat, "worker_id", None), job_id, job["task_type"])
    if heartbeat:
        heartbeat.set_job(job_id)
    try:
        logger.info("Job started: worker_id=%s job_id=%s", getattr(heartbeat, "worker_id", None), job_id)
        execute_job(job)
    except JobExecutionError:
        logger.error(
            "Job failed; worker will continue: worker_id=%s job_id=%s",
            getattr(heartbeat, "worker_id", None),
            job_id,
        )
        return RunResult(claimed=True, succeeded=False, job_id=job_id)
    finally:
        if heartbeat:
            heartbeat.set_job(None)
    logger.info("Job succeeded: worker_id=%s job_id=%s", getattr(heartbeat, "worker_id", None), job_id)
    return RunResult(claimed=True, succeeded=True, job_id=job_id)


def main() -> None:
    try:
        validate_production_config()
    except RuntimeConfigError as exc:
        print(f"Runtime configuration invalid: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    parser = argparse.ArgumentParser(description="Local school worker for QiYan async jobs.")
    parser.add_argument("--once", action="store_true", help="Process one queued job and exit.")
    parser.add_argument("--sleep", type=float, default=float(os.getenv("WORKER_POLL_INTERVAL", "3")), help="Polling interval in seconds.")
    parser.add_argument("--stale-minutes", type=int, default=int(os.getenv("WORKER_STALE_RUNNING_MINUTES", "240")), help="Recover running jobs older than this many minutes.")
    parser.add_argument(
        "--task-type",
        action="append",
        choices=sorted(job_service.JOB_TYPES),
        help="Limit worker to one or more task types.",
    )
    args = parser.parse_args()

    job_service.init_jobs_db()
    heartbeat = WorkerHeartbeat(float(os.getenv("WORKER_HEARTBEAT_SECONDS", "10")))
    heartbeat.start()
    try:
        recovered = job_service.recover_stale_running_jobs(timeout_minutes=args.stale_minutes)
        if recovered:
            logger.info("Recovered stale running jobs: count=%s", recovered)
        if args.once:
            result = run_once(args.task_type, heartbeat)
            if not result.claimed:
                logger.info("No queued job: worker_id=%s", heartbeat.worker_id)
            if result.succeeded is False:
                raise SystemExit(1)
            return
        logger.info("Worker polling started: worker_id=%s", heartbeat.worker_id)
        while True:
            result = run_once(args.task_type, heartbeat)
            if not result.claimed:
                time.sleep(args.sleep)
    finally:
        heartbeat.stop()


if __name__ == "__main__":
    main()
