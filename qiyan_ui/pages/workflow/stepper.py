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
    chips = ['<div class="stepper">']
    for idx, step in enumerate(steps):
        state_class = ""
        if idx == current_step_idx:
            state_class = " active"
        elif step["id"] in completed_steps:
            state_class = " done"
        elif step["id"] in skipped_steps:
            state_class = " skipped"
        disabled_class = "" if step_can_jump[idx] else " disabled"
        chips.append(
            f'<span class="step-chip{state_class}{disabled_class}">{idx + 1} {step_labels[idx]}</span>'
        )
    chips.append("</div>")
    st.markdown("\n".join(chips), unsafe_allow_html=True)

    step_cols = st.columns(min(len(steps), 6))
    for idx, _step in enumerate(steps):
        if not step_can_jump[idx] or idx == current_step_idx:
            continue
        with step_cols[idx % len(step_cols)]:
            if st.button(step_labels[idx], key=f"step_nav_{idx}", use_container_width=True):
                on_step_click(idx)
