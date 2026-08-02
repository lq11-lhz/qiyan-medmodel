"""Repeatable, browser-free Streamlit rerun sampling for Release Batch 6."""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import statistics
import sys
import tempfile
import time
from pathlib import Path


PERF_RE = re.compile(r"^\[PERF\] run_id=(\S+) section=(\S+) elapsed_ms=([0-9.]+)$")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int((len(ordered) - 1) * fraction + 0.999999)))
    return ordered[index]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("baseline", "after"), required=True)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    raw_log = args.output.with_suffix(".perf.log")
    raw_log.unlink(missing_ok=True)

    with tempfile.TemporaryDirectory(
        prefix=f"qiyan-batch6-{args.phase}-",
        ignore_cleanup_errors=True,
    ) as temp_dir:
        temp_root = Path(temp_dir)
        os.environ["APP_DB_PATH"] = str(temp_root / "app.db")
        os.environ["DATABASE_URL"] = f"sqlite:///{(temp_root / 'app.db').as_posix()}"
        os.environ["LOCAL_STORAGE_ROOT"] = str(temp_root / "storage")
        os.environ["QIYAN_PERF_DEBUG"] = "1"
        os.environ["QIYAN_WF_DEBUG"] = "0"
        os.environ["QIYAN_PERF_LOG_PATH"] = str(raw_log)

        from streamlit.testing.v1 import AppTest
        from services import job_service
        from src import platform_services as platform

        platform.initialize_database()
        password = "Batch6-test-password"
        with platform.connect() as conn:
            conn.execute(
                """INSERT INTO users
                   (account_id, username, email, password_hash, email_verified,
                    phone_verified, role, created_at, updated_at, is_active)
                   VALUES (?, ?, ?, ?, 1, 0, 'user', ?, ?, 1)""",
                (
                    "QYBATCH6001",
                    "batch6-perf-user",
                    "batch6-perf@example.invalid",
                    platform.password_hash(password),
                    platform.dt_text(),
                    platform.dt_text(),
                ),
            )
            user_id = int(conn.execute("SELECT id FROM users WHERE account_id=?", ("QYBATCH6001",)).fetchone()[0])

        active_job = job_service.create_job(
            user_id=user_id,
            task_type="training",
            status="queued",
            config={"mode": "quick_modeling", "workflow_run_id": "batch6-perf-active"},
            idempotency_key="batch6-perf-active",
        )

        samples: dict[str, list[dict]] = {}

        def read_lines() -> list[str]:
            return raw_log.read_text(encoding="utf-8").splitlines() if raw_log.exists() else []

        def measure(name: str, action) -> None:
            before = len(read_lines())
            started = time.perf_counter()
            action()
            wall_ms = (time.perf_counter() - started) * 1000
            delta = read_lines()[before:]
            perf_rows = []
            for line in delta:
                match = PERF_RE.match(line)
                if match:
                    perf_rows.append(
                        {"run_id": match.group(1), "section": match.group(2), "elapsed_ms": float(match.group(3))}
                    )
            totals = [row for row in perf_rows if row["section"] == "MAIN_TOTAL"]
            samples.setdefault(name, []).append(
                {
                    "wall_ms": round(wall_ms, 1),
                    "main_total_count": len(totals),
                    "main_total_ms": round(sum(row["elapsed_ms"] for row in totals), 1),
                    "sections": perf_rows,
                }
            )

        def prep(at, **state) -> None:
            for key, value in state.items():
                at.session_state[key] = value
            at.session_state["_perf_next_run_id"] = f"prep-{time.time_ns()}"
            at.run()
            if at.exception:
                raise RuntimeError(at.exception[0].message)

        for iteration in range(args.iterations):
            at = AppTest.from_file("app.py", default_timeout=45)
            at.run()
            if at.exception:
                raise RuntimeError(at.exception[0].message)

            at.text_input(key="auth_login_name").input("QYBATCH6001")
            at.text_input(key="auth_login_password").input(password)
            measure("login_submit", lambda: at.button(key="FormSubmitter:auth_login_form-登录平台").click().run())

            authenticated_user = {
                "id": user_id,
                "account_id": "QYBATCH6001",
                "username": "batch6-perf-user",
                "role": "user",
            }
            prep(
                at,
                authenticated_user=authenticated_user,
                user=authenticated_user,
                authenticated=True,
                is_authenticated=True,
                current_view="dashboard",
                page_mode="home",
            )
            measure("dashboard_hot", lambda: at.run())
            measure("start_new_modeling", lambda: at.button(key="hero_start_new_modeling").click().run())

            prep(at, current_view="dashboard", page_mode="home")
            measure("continue_active_task", lambda: at.button(key="hero_continue_active_task").click().run())

            prep(
                at,
                current_view="modeling",
                page_mode="workflow",
                current_step_idx=0,
                task_mode="quick",
                task_mode_label="快速医学建模",
                task_locked=False,
                active_training_job_id=None,
                active_platform_task_id=None,
                quick_execution_path=None,
                completed_steps=set(),
                skipped_steps=set(),
                step_errors={},
            )
            measure(
                "quick_standard_switch",
                lambda: at.radio(key="task_mode_label").set_value("标准医学预测模型").run(),
            )

            prep(
                at,
                current_step_idx=0,
                task_mode="quick",
                task_mode_label="快速医学建模",
                task_locked=False,
                quick_execution_path=None,
                completed_steps=set(),
                skipped_steps=set(),
                step_errors={},
            )
            measure("task_to_upload", lambda: at.button(key="action_next").click().run())
            measure("upload_to_task", lambda: at.button(key="step_nav_0").click().run())

            prep(at, current_step_idx=1, completed_steps={"task", "upload"}, skipped_steps=set(), step_errors={})
            measure("stage_navigation", lambda: at.button(key="step_nav_0").click().run())
            measure("return_workbench", lambda: at.button(key="workflow_return_home").click().run())
            measure("open_guide", lambda: at.button(key="dashboard_onboarding_guide").click().run())
            measure("open_history", lambda: at.button(key="sidebar_nav_tasks").click().run())
            measure("return_home", lambda: at.button(key="sidebar_nav_workbench").click().run())
            measure("open_models", lambda: at.button(key="sidebar_nav_models").click().run())
            measure("models_return_home", lambda: at.button(key="sidebar_nav_workbench").click().run())

            if at.exception:
                raise RuntimeError(f"iteration {iteration}: {at.exception[0].message}")

        scenario_summary = {}
        for name, rows in samples.items():
            totals = [row["main_total_ms"] for row in rows]
            section_totals: dict[str, float] = {}
            for row in rows:
                for section in row["sections"]:
                    if section["section"] != "MAIN_TOTAL":
                        section_totals[section["section"]] = section_totals.get(section["section"], 0.0) + section["elapsed_ms"]
            scenario_summary[name] = {
                "runs": len(rows),
                "median_ms": round(statistics.median(totals), 1),
                "p95_ms": round(percentile(totals, 0.95), 1),
                "max_ms": round(max(totals), 1),
                "main_total_counts": [row["main_total_count"] for row in rows],
                "slowest_sections": sorted(section_totals.items(), key=lambda item: item[1], reverse=True)[:3],
            }

        payload = {
            "phase": args.phase,
            "iterations": args.iterations,
            "active_job_id": active_job["job_id"],
            "scenarios": scenario_summary,
            "samples": samples,
        }
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(scenario_summary, ensure_ascii=False, indent=2))
        del at
        gc.collect()
        from database.db import engine

        engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
