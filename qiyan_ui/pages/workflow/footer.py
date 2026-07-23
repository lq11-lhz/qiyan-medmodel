"""Presentation-only footer actions for the modeling workflow."""

import streamlit as st


def render_workflow_footer(
    *,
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
    """Render the existing four workflow actions with injected callbacks."""
    try:
        action_container = st.container(border=False, key="qiyan_workflow_footer")
    except TypeError:
        action_container = st.container()
    with action_container:
        col1, col2, col3, col4 = st.columns([1.0, 1.0, 1.0, 1.0], gap="medium")
        with col1:
            if st.button("上一步", key="action_prev", disabled=(not show_prev) or prev_disabled, use_container_width=True):
                on_prev()
        with col2:
            if st.button("保存并继续", key="action_save", disabled=(not show_save) or save_disabled, use_container_width=True):
                on_save()
        with col3:
            if st.button(
                "下一步",
                key="action_next",
                disabled=(not show_next) or next_disabled,
                type="primary",
                use_container_width=True,
            ):
                on_next()
        with col4:
            if st.button("重新开始分析", key="action_reset", disabled=(not show_restart) or reset_disabled, use_container_width=True):
                on_reset()
