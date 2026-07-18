"""Composition shell for the modeling workflow."""

import streamlit as st

from .footer import render_workflow_footer
from .header import render_workflow_header
from .stepper import render_workflow_stepper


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
    render_active_task_status_func,
    render_privacy_notice_func,
    render_current_step_func,
    on_prev,
    on_save,
    on_next,
    on_reset,
    prev_disabled,
    save_disabled,
    next_disabled,
    reset_disabled,
    show_prev=True,
    show_save=True,
    show_next=True,
    show_restart=True,
):
    """Compose the workflow shell from presentation data and injected callbacks."""
    st.html('<div class="qiyan-workflow-page-marker" aria-hidden="true"></div>')
    render_workflow_header(
        brand_logo_html=brand_logo_html,
        brand_name=brand_name,
        brand_english_name=brand_english_name,
        data_status=data_status,
        model_status=model_status,
        report_status=report_status,
        on_return_home=on_return_home,
    )
    render_active_task_status_func()
    render_workflow_stepper(
        steps=steps,
        current_step_idx=current_step_idx,
        completed_steps=completed_steps,
        skipped_steps=skipped_steps,
        step_can_jump=step_can_jump,
        step_labels=step_labels,
        on_step_click=on_step_click,
    )
    if render_privacy_notice_func is not None:
        render_privacy_notice_func()
    try:
        with st.container(border=True):
            render_current_step_func()
    except TypeError:
        render_current_step_func()
    render_workflow_footer(
        on_prev=on_prev,
        on_save=on_save,
        on_next=on_next,
        on_reset=on_reset,
        prev_disabled=prev_disabled,
        save_disabled=save_disabled,
        next_disabled=next_disabled,
        reset_disabled=reset_disabled,
        show_prev=show_prev,
        show_save=show_save,
        show_next=show_next,
        show_restart=show_restart,
    )
