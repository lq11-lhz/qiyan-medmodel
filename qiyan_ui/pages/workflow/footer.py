"""Presentation-only footer actions for the modeling workflow."""

import streamlit as st

from services import perf_service


def _workflow_footer_debug(event: str, **data) -> None:
    if not perf_service.workflow_debug_enabled():
        return
    import time

    timestamp = time.strftime("%H:%M:%S")
    details = {
        "task_mode": st.session_state.get("task_mode"),
        "task_mode_label": st.session_state.get("task_mode_label"),
        "current_step_idx": st.session_state.get("current_step_idx"),
        "step_id": data.pop("step_id", None),
        "task_locked": st.session_state.get("task_locked"),
        "page_mode": st.session_state.get("page_mode"),
        "current_view": st.session_state.get("current_view"),
        **data,
    }
    rendered_details = " ".join(f"{key}={value!r}" for key, value in details.items())
    print(f"[WF_DEBUG {timestamp}] {event} {rendered_details}")


def render_workflow_footer(
    *,
    on_prev,
    on_primary,
    on_reset,
    prev_disabled,
    primary_disabled,
    reset_disabled,
    show_prev=True,
    show_primary=True,
    show_restart=True,
    primary_label="下一步",
    primary_uses_on_click: bool = False,
):
    """Render the unified workflow action dock."""
    if not any((show_prev, show_restart, show_primary)):
        return
    try:
        action_container = st.container(border=False, key="qiyan_workflow_footer")
    except TypeError:
        action_container = st.container()
    with action_container:
        prev_col, reset_col, primary_col = st.columns(3, gap="large")
        with prev_col:
            if show_prev:
                st.button(
                    "上一步",
                    key="action_prev",
                    disabled=prev_disabled,
                    use_container_width=True,
                    on_click=on_prev,
                )
        with reset_col:
            if show_restart:
                st.button(
                    "重新开始分析",
                    key="action_reset",
                    disabled=reset_disabled,
                    use_container_width=True,
                    on_click=on_reset,
                )
        with primary_col:
            if show_primary:
                st.button(
                    primary_label,
                    key="action_next",
                    disabled=primary_disabled,
                    type="primary",
                    use_container_width=True,
                    on_click=on_primary,
                )
