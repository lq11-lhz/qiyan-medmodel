"""Presentation-only step navigation for the modeling workflow."""

import streamlit as st


def render_workflow_stepper(
    *,
    steps,
    current_step_idx,
    completed_steps,
    skipped_steps,
    step_can_jump,
    step_labels,
    on_step_click,
):
    """Render dynamic step states and the existing Streamlit step buttons."""
    step_states = []
    for idx, step in enumerate(steps):
        if idx == current_step_idx:
            state = "active"
        elif step["id"] in completed_steps:
            state = "done"
        elif step["id"] in skipped_steps:
            state = "skipped"
        else:
            state = "pending"
        if not step_can_jump[idx] and idx != current_step_idx:
            state = f"{state}_disabled"
        step_states.append(state)

    with st.container(key="qiyan_workflow_stepper"):
        track_key = "qiyan_workflow_step_track_short" if len(steps) <= 7 else "qiyan_workflow_step_track_long"
        with st.container(key=track_key):
            step_cols = st.columns(len(steps), gap="small")
            for step_idx, step_col in enumerate(step_cols):
                state = step_states[step_idx]
                with step_col:
                    with st.container(key=f"qiyan_workflow_step_node_{state}_{step_idx}"):
                        st.markdown(
                            f'<span class="workflow-step-index">{step_idx + 1:02d}</span>',
                            unsafe_allow_html=True,
                        )
                        if st.button(
                            step_labels[step_idx],
                            key=f"step_nav_{step_idx}",
                            disabled=(step_idx == current_step_idx) or (not step_can_jump[step_idx]),
                            use_container_width=True,
                        ):
                            on_step_click(step_idx)
