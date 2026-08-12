from __future__ import annotations

import logging
import re
import uuid
from typing import Any


ERROR_ID_PATTERN = re.compile(r"ERR-[A-F0-9]{12}")
SAFE_JOB_ERROR_TEXT = "任务执行失败，请稍后重试或联系管理员。"
SAFE_SYNC_TASK_ERROR_TEXT = "任务处理失败，请稍后重试或联系管理员。"
SAFE_USER_OPERATION_ERROR_TEXT = "操作未完成，请稍后重试。"
SAFE_ADMIN_OPERATION_ERROR_TEXT = "管理员操作未完成，请通过错误编号查询服务端日志。"
SAFE_ADMIN_ASYNC_JOB_FAILURE_SUMMARY = "异步任务执行失败，请通过错误编号查询服务端日志。"
SAFE_ADMIN_SYNC_TASK_FAILURE_SUMMARY = "任务处理失败，请通过错误编号查询服务端日志。"
SAFE_ADMIN_SYNC_STAGE_FAILURE_SUMMARY = "任务阶段处理失败，请通过错误编号查询服务端日志。"
SAFE_ADMIN_HISTORICAL_ERROR_TEXT = "历史错误记录已隐藏详细信息。"
_SAFE_ERROR_TEXTS = {
    "async_job": SAFE_JOB_ERROR_TEXT,
    "sync_task": SAFE_SYNC_TASK_ERROR_TEXT,
    "user_operation": SAFE_USER_OPERATION_ERROR_TEXT,
}
_SAFE_MESSAGE_PATTERNS = {
    scenario: re.compile(
        rf"{re.escape(message)}\n错误编号：(ERR-[A-F0-9]{{12}})"
    )
    for scenario, message in _SAFE_ERROR_TEXTS.items()
}
_ERROR_TYPES = {
    "configuration_error",
    "execution_error",
    "storage_error",
    "validation_error",
}
_JOB_STAGES = {
    "external_validation",
    "report_generation",
    "save_model",
    "training",
}
_SYNC_FAILURE_EVENT_TYPES = {
    "任务失败",
    "外部验证失败",
    "报告生成失败",
    "模型保存失败",
    "模型加载失败",
}
_SAFE_IDENTIFIER_PATTERN = re.compile(r"[A-Za-z0-9_.:-]{1,100}")
_SAFE_TIMESTAMP_PATTERN = re.compile(r"[0-9T:+.\- Z]{10,40}")
_ADMIN_STATUS_VALUES = {
    "pending",
    "queued",
    "running",
    "success",
    "succeeded",
    "failed",
    "cancelled",
}
_ADMIN_FAILURE_SUMMARIES = {
    "async_job": SAFE_ADMIN_ASYNC_JOB_FAILURE_SUMMARY,
    "sync_task": SAFE_ADMIN_SYNC_TASK_FAILURE_SUMMARY,
    "sync_stage": SAFE_ADMIN_SYNC_STAGE_FAILURE_SUMMARY,
}


def new_error_id() -> str:
    """Return an opaque, unpredictable identifier for one final failure."""
    return f"ERR-{uuid.uuid4().hex[:12].upper()}"


def safe_error_message(*, scenario: str, error_id: str) -> str:
    """Build a fixed user-facing message without accepting exception text."""
    if scenario not in _SAFE_ERROR_TEXTS:
        raise ValueError("Unsupported safe error scenario.")
    if ERROR_ID_PATTERN.fullmatch(error_id) is None:
        raise ValueError("Invalid error identifier.")
    return f"{_SAFE_ERROR_TEXTS[scenario]}\n错误编号：{error_id}"


def public_job_error_message(stored_message: Any) -> str:
    """Expose only a new safe message; downgrade every historical format."""
    return _public_error_message(stored_message, scenario="async_job")


def public_sync_error_message(stored_message: Any) -> str:
    """Preserve safe sync-task errors and downgrade every historical format."""
    return _public_error_message(stored_message, scenario="sync_task")


def public_task_error_message(status: Any, stored_message: Any) -> str:
    """Sanitize failed task errors while leaving non-failure task state untouched."""
    value = stored_message if isinstance(stored_message, str) else ""
    if status == "failed":
        return public_sync_error_message(value)
    return value


def public_task_event_message(event_type: Any, stored_message: Any) -> str:
    """Sanitize failure events while preserving normal progress messages."""
    value = stored_message if isinstance(stored_message, str) else ""
    if event_type in _SYNC_FAILURE_EVENT_TYPES:
        return public_sync_error_message(value)
    return value


def is_sync_failure_event_type(event_type: Any) -> bool:
    """Return whether an event type is one of the controlled sync failure types."""
    return event_type in _SYNC_FAILURE_EVENT_TYPES


def safe_admin_operation_message(*, error_id: str) -> str:
    """Build a fixed administrator operation error without exception text."""
    if ERROR_ID_PATTERN.fullmatch(error_id) is None:
        raise ValueError("Invalid error identifier.")
    return f"{SAFE_ADMIN_OPERATION_ERROR_TEXT}\n错误编号：{error_id}"


def public_admin_error_details(
    stored_message: Any,
    *,
    scenario: str,
    error_type: Any = None,
    stage: Any = None,
    job_id: Any = None,
    task_id: Any = None,
    workflow_run_id: Any = None,
    status: Any = None,
    progress: Any = None,
    created_at: Any = None,
    started_at: Any = None,
    finished_at: Any = None,
    user_id: Any = None,
) -> dict[str, Any]:
    """Return strict administrator diagnostics from a safe message and whitelist only."""
    if scenario not in _ADMIN_FAILURE_SUMMARIES:
        raise ValueError("Unsupported administrator error scenario.")
    value = stored_message if isinstance(stored_message, str) else ""
    message_scenario = "sync_task" if scenario == "sync_stage" else scenario
    match = _SAFE_MESSAGE_PATTERNS[message_scenario].fullmatch(value)
    if not match or ERROR_ID_PATTERN.fullmatch(match.group(1)) is None:
        return {
            "summary": SAFE_ADMIN_HISTORICAL_ERROR_TEXT,
            "server_log_available": False,
        }

    details: dict[str, Any] = {
        "summary": _ADMIN_FAILURE_SUMMARIES[scenario],
        "error_id": match.group(1),
        "server_log_available": True,
    }
    if error_type in _ERROR_TYPES:
        details["error_type"] = error_type
    if stage in _JOB_STAGES | {"execution", "error_persistence"}:
        details["stage"] = stage
    for key, value_item in (
        ("job_id", job_id),
        ("task_id", task_id),
        ("workflow_run_id", workflow_run_id),
    ):
        safe_value = _safe_identifier_or_none(value_item)
        if safe_value is not None:
            details[key] = safe_value
    safe_user_id = _safe_numeric_identifier(user_id)
    if safe_user_id is not None:
        details["user_id"] = safe_user_id
    if status in _ADMIN_STATUS_VALUES:
        details["status"] = status
    if isinstance(progress, int) and not isinstance(progress, bool) and 0 <= progress <= 100:
        details["progress"] = progress
    for key, timestamp in (
        ("created_at", created_at),
        ("started_at", started_at),
        ("finished_at", finished_at),
    ):
        safe_timestamp = _safe_timestamp(timestamp)
        if safe_timestamp is not None:
            details[key] = safe_timestamp
    return details


def _public_error_message(stored_message: Any, *, scenario: str) -> str:
    value = stored_message if isinstance(stored_message, str) else ""
    match = _SAFE_MESSAGE_PATTERNS[scenario].fullmatch(value)
    if match and ERROR_ID_PATTERN.fullmatch(match.group(1)):
        return value
    return _SAFE_ERROR_TEXTS[scenario]


def classify_exception(exc: Exception) -> str:
    """Map exceptions to a small controlled taxonomy without reading their text."""
    if isinstance(exc, (FileNotFoundError, PermissionError, OSError)):
        return "storage_error"
    if isinstance(exc, (KeyError, TypeError, ValueError)):
        return "validation_error"
    return "execution_error"


def job_error_stage(task_type: Any) -> str:
    value = str(task_type or "")
    return value if value in _JOB_STAGES else "execution"


def _safe_identifier(value: Any, *, fallback: str) -> str:
    candidate = str(value or "")
    return candidate if _SAFE_IDENTIFIER_PATTERN.fullmatch(candidate) else fallback


def _safe_identifier_or_none(value: Any) -> str | None:
    candidate = str(value or "")
    return candidate if _SAFE_IDENTIFIER_PATTERN.fullmatch(candidate) else None


def _safe_numeric_identifier(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        candidate = int(value)
    except (TypeError, ValueError):
        return None
    return candidate if candidate >= 0 else None


def _safe_timestamp(value: Any) -> str | None:
    candidate = str(value or "")
    return candidate if _SAFE_TIMESTAMP_PATTERN.fullmatch(candidate) else None


def safe_error_context(
    *, error_id: str, error_type: str, stage: str, job_id: Any
) -> dict[str, str]:
    """Return the complete whitelist for persisted async error context."""
    if ERROR_ID_PATTERN.fullmatch(error_id) is None:
        raise ValueError("Invalid error identifier.")
    controlled_type = error_type if error_type in _ERROR_TYPES else "execution_error"
    controlled_stage = stage if stage in _JOB_STAGES else "execution"
    return {
        "error_id": error_id,
        "error_type": controlled_type,
        "stage": controlled_stage,
        "job_id": _safe_identifier(job_id, fallback="unknown"),
    }


def log_exception(
    logger: logging.Logger,
    *,
    error_id: str,
    job_id: Any,
    workflow_run_id: Any,
    stage: str,
) -> None:
    """Log the active exception with safe correlation fields and full traceback."""
    logger.exception(
        "Async job exception: error_id=%s job_id=%s workflow_run_id=%s stage=%s",
        error_id,
        _safe_identifier(job_id, fallback="unknown"),
        _safe_identifier(workflow_run_id, fallback="none"),
        stage if stage in _JOB_STAGES | {"error_persistence"} else "execution",
    )


def log_app_exception(
    logger: logging.Logger,
    *,
    error_id: str,
    task_id: Any,
    user_id: Any,
    stage: str,
) -> None:
    """Log an active App exception with controlled correlation identifiers."""
    logger.exception(
        "App exception: error_id=%s task_id=%s user_id=%s stage=%s",
        error_id,
        _safe_identifier(task_id, fallback="none"),
        _safe_identifier(user_id, fallback="anonymous"),
        _safe_identifier(stage, fallback="operation"),
    )


def log_admin_exception(
    logger: logging.Logger,
    *,
    error_id: str,
    admin_user_id: Any,
    stage: str,
    task_id: Any = None,
    job_id: Any = None,
    workflow_run_id: Any = None,
) -> None:
    """Log an active admin exception with controlled correlation identifiers."""
    logger.exception(
        "Admin exception: error_id=%s admin_user_id=%s stage=%s task_id=%s job_id=%s workflow_run_id=%s",
        error_id,
        _safe_identifier(admin_user_id, fallback="anonymous"),
        _safe_identifier(stage, fallback="admin_operation"),
        _safe_identifier(task_id, fallback="none"),
        _safe_identifier(job_id, fallback="none"),
        _safe_identifier(workflow_run_id, fallback="none"),
    )
