"""Composition shell for the modeling workflow."""

import streamlit as st

from services import perf_service
from .footer import render_workflow_footer
from .header import render_workflow_header
from .stepper import render_workflow_stepper


def _workflow_shell_debug(event: str, **data) -> None:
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


def render_workflow_shell(
    *,
    brand_logo_html,
    brand_name,
    brand_english_name,
    data_status,
    model_status,
    report_status,
    steps,
    current_step_idx,
    completed_steps,
    skipped_steps,
    step_can_jump,
    step_labels,
    on_return_home,
    on_step_click,
    render_active_task_dock_func,
    render_privacy_notice_func,
    render_current_step_func,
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
    """Compose the workflow shell from presentation data and injected callbacks."""
    resolved_step_id = steps[current_step_idx]["id"] if steps else None
    _workflow_shell_debug("WORKFLOW_SHELL_START", step_id=resolved_step_id)
    st.html('<div class="qiyan-workflow-page-marker" aria-hidden="true"></div>')
    with st.container(key="qiyan_workflow_shell"):
        render_workflow_header(
            brand_logo_html=brand_logo_html,
            brand_name=brand_name,
            brand_english_name=brand_english_name,
            data_status=data_status,
            model_status=model_status,
            report_status=report_status,
            on_return_home=on_return_home,
        )
        render_workflow_stepper(
            steps=steps,
            current_step_idx=current_step_idx,
            completed_steps=completed_steps,
            skipped_steps=skipped_steps,
            step_can_jump=step_can_jump,
            step_labels=step_labels,
            on_step_click=on_step_click,
        )
        try:
            content_container = st.container(border=False, key="qiyan_workflow_main_panel")
        except TypeError:
            content_container = st.container()
        with content_container:
            current_step = steps[current_step_idx]
            try:
                step_header = st.container(border=False, key="qiyan_workflow_step_header")
            except TypeError:
                step_header = st.container()
            with step_header:
                st.markdown(
                    f"""
<div class="workflow-current-step-intro">
  <span>当前步骤 · {current_step_idx + 1:02d}</span>
  <h1>{current_step["title"]}</h1>
  <p>{current_step["desc"]}</p>
</div>
                    """,
                    unsafe_allow_html=True,
                )
            try:
                workspace_content = st.container(border=False, key="qiyan_workflow_workspace_content")
            except TypeError:
                workspace_content = st.container()
            with workspace_content:
                if render_privacy_notice_func is not None:
                    render_privacy_notice_func()
                _workflow_shell_debug("BEFORE_CURRENT_STEP_RENDER", step_id=resolved_step_id)
                render_current_step_func()
                _workflow_shell_debug("AFTER_CURRENT_STEP_RENDER", step_id=resolved_step_id)
            if render_active_task_dock_func is not None:
                render_active_task_dock_func()
            _workflow_shell_debug("BEFORE_FOOTER", step_id=resolved_step_id)
            render_workflow_footer(
                on_prev=on_prev,
                on_primary=on_primary,
                on_reset=on_reset,
                prev_disabled=prev_disabled,
                primary_disabled=primary_disabled,
                reset_disabled=reset_disabled,
                show_prev=show_prev,
                show_primary=show_primary,
                show_restart=show_restart,
                primary_label=primary_label,
                primary_uses_on_click=primary_uses_on_click,
            )
            _workflow_shell_debug("AFTER_FOOTER", step_id=resolved_step_id)
    _workflow_shell_debug("WORKFLOW_SHELL_END", step_id=resolved_step_id)
