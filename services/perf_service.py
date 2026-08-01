from __future__ import annotations

import os
import threading
import time
from contextvars import ContextVar, Token
from typing import Any, Callable, TypeVar


_T = TypeVar("_T")
_RUN_ID: ContextVar[str | None] = ContextVar("qiyan_perf_run_id", default=None)
_ENABLED_VALUES = {"1", "true", "yes", "on"}
_LOG_LOCK = threading.Lock()


def _emit(message: str) -> None:
    print(message)
    log_path = os.getenv("QIYAN_PERF_LOG_PATH", "").strip()
    if not log_path:
        return
    with _LOG_LOCK:
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(message + "\n")


def perf_enabled() -> bool:
    return os.getenv("QIYAN_PERF_DEBUG", "").strip().lower() in _ENABLED_VALUES


def workflow_debug_enabled() -> bool:
    return os.getenv("QIYAN_WF_DEBUG", "").strip().lower() in _ENABLED_VALUES


def current_run_id() -> str | None:
    return _RUN_ID.get()


def set_run_id(run_id: str) -> Token:
    return _RUN_ID.set(run_id)


def reset_run_id(token: Token) -> None:
    _RUN_ID.reset(token)


def log_elapsed(section: str, started_at: float, *, run_id: str | None = None) -> None:
    if not perf_enabled():
        return
    resolved_run_id = run_id or current_run_id() or "unknown"
    elapsed_ms = (time.perf_counter() - started_at) * 1000
    _emit(f"[PERF] run_id={resolved_run_id} section={section} elapsed_ms={elapsed_ms:.1f}")


def timed_call(section: str, func: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
    if not perf_enabled():
        return func(*args, **kwargs)
    started_at = time.perf_counter()
    try:
        return func(*args, **kwargs)
    finally:
        log_elapsed(section, started_at)


def log_event(event: str, widget_key: str, *, run_id: str | None = None) -> None:
    if not perf_enabled():
        return
    resolved_run_id = run_id or current_run_id() or "unknown"
    _emit(f"[PERF_EVENT] run_id={resolved_run_id} event={event} widget_key={widget_key}")
