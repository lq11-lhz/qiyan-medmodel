"""Presentation-only step navigation for the modeling workflow."""

import streamlit as st


PHASE_LABELS = (
    "任务选择",
    "数据准备",
    "特征与建模",
    "模型评估",
    "验证与报告",
)

PHASE_RANGES = {
    12: ((0, 0), (1, 5), (6, 8), (9, 9), (10, 11)),
    14: ((0, 0), (1, 4), (5, 9), (10, 11), (12, 13)),
}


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
    """Render the quick workflow or the long-workflow stage navigation."""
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

    step_count = len(steps)
    with st.container(key="qiyan_workflow_stage_nav"):
        if step_count == 7:
            st.html('<span class="workflow-nav-mode workflow-nav-mode-quick" aria-hidden="true"></span>')
            with st.container(key="qiyan_workflow_quick_step_row"):
                step_cols = st.columns(7, gap="small")
                for step_idx, step_col in enumerate(step_cols):
                    state = step_states[step_idx]
                    with step_col:
                        with st.container(key=f"qiyan_workflow_quick_step_node_{state}_{step_idx}"):
                            st.markdown(
                                (
                                    '<span class="workflow-nav-marker" aria-hidden="true">'
                                    f'<span class="workflow-nav-index">{step_idx + 1:02d}</span>'
                                    "</span>"
                                ),
                                unsafe_allow_html=True,
                            )
                            st.button(
                                step_labels[step_idx],
                                key=f"step_nav_{step_idx}",
                                disabled=(step_idx == current_step_idx) or (not step_can_jump[step_idx]),
                                use_container_width=True,
                                on_click=on_step_click,
                                args=(step_idx,),
                            )
            return

        phase_ranges = PHASE_RANGES.get(step_count)
        if phase_ranges is None:
            phase_ranges = tuple(
                (round(phase_idx * step_count / 5), round((phase_idx + 1) * step_count / 5) - 1)
                for phase_idx in range(5)
            )

        st.html('<span class="workflow-nav-mode workflow-nav-mode-phases" aria-hidden="true"></span>')
        with st.container(key="qiyan_workflow_phase_row"):
            phase_cols = st.columns(5, gap="small")
            for phase_idx, (phase_col, phase_range) in enumerate(zip(phase_cols, phase_ranges)):
                start_idx, end_idx = phase_range
                is_active = start_idx <= current_step_idx <= end_idx
                is_done = end_idx < current_step_idx
                phase_can_jump = start_idx == current_step_idx or step_can_jump[start_idx]
                state = "active" if is_active else "done" if is_done else "pending"
                if not phase_can_jump and not is_active:
                    state = f"{state}_disabled"
                with phase_col:
                    with st.container(key=f"qiyan_workflow_phase_node_{state}_{phase_idx}"):
                        st.markdown(
                            (
                                '<span class="workflow-nav-marker" aria-hidden="true">'
                                f'<span class="workflow-nav-index">{phase_idx + 1:02d}</span>'
                                "</span>"
                            ),
                            unsafe_allow_html=True,
                        )
                        st.button(
                            PHASE_LABELS[phase_idx],
                            key=f"workflow_phase_nav_{phase_idx}",
                            disabled=is_active or (not phase_can_jump),
                            use_container_width=True,
                            on_click=on_step_click,
                            args=(start_idx,),
                        )
