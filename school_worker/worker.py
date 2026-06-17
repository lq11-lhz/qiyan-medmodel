from __future__ import annotations

import argparse
import os
import time

from cloud_app import jobs as cloud_jobs
from services import job_service
from school_worker.executor import execute_job


def run_once(task_types: list[str] | None = None) -> bool:
    job = cloud_jobs.claim_job(task_types=task_types)
    if not job:
        return False
    print(f"claimed {job['job_id']} ({job['task_type']})")
    execute_job(job)
    print(f"finished {job['job_id']}")
    return True


def main() -> None:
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
    recovered = job_service.recover_stale_running_jobs(timeout_minutes=args.stale_minutes)
    if recovered:
        print(f"recovered stale running jobs: {recovered}")
    if args.once:
        if not run_once(args.task_type):
            print("no queued job")
        return
    print("school_worker started; polling queued jobs")
    while True:
        processed = run_once(args.task_type)
        if not processed:
            time.sleep(args.sleep)


if __name__ == "__main__":
    main()
