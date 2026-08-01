from __future__ import annotations

from collections.abc import Callable, MutableMapping
from typing import Any

from services import job_service


QUICK_WORKER_ERROR_MESSAGE = (
    "后台计算服务暂不可用，当前无法提交一键快速建模任务。"
    "请稍后重试，或选择手动配置后建模。"
)


def worker_is_ready_for_quick_job(
    session_state: MutableMapping[str, Any],
    *,
    worker_status: dict[str, Any] | None = None,
) -> bool:
    status = worker_status or job_service.is_worker_available()
    if status.get("available"):
        session_state.pop("quick_worker_error", None)
        return True
    session_state["quick_worker_error"] = QUICK_WORKER_ERROR_MESSAGE
    return False


def submit_quick_job(
    session_state: MutableMapping[str, Any],
    create_job: Callable[[], dict[str, Any]],
    *,
    worker_status: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if not worker_is_ready_for_quick_job(session_state, worker_status=worker_status):
        return None
    return create_job()
