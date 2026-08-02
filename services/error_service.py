from __future__ import annotations

import logging
import re
import uuid
from typing import Any


ERROR_ID_PATTERN = re.compile(r"ERR-[A-F0-9]{12}")
SAFE_JOB_ERROR_TEXT = "任务执行失败，请稍后重试或联系管理员。"
SAFE_SYNC_TASK_ERROR_TEXT = "任务处理失败，请稍后重试或联系管理员。"
SAFE_USER_OPERATION_ERROR_TEXT = "操作未完成，请稍后重试。"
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
