"""Presentation-only header for the modeling workflow."""

import streamlit as st


def render_workflow_header(
    *,
    brand_logo_html,
    brand_name,
    brand_english_name,
    data_status,
    model_status,
    report_status,
    on_return_home,
):
    """Render workflow branding, status summaries, and the home action."""
    status_strip = (
        f'<div class="status-compact"><span class="status-dot"></span><span class="status-label">数据</span><strong>{data_status}</strong></div>'
        f'<div class="status-compact"><span class="status-dot"></span><span class="status-label">模型</span><strong>{model_status}</strong></div>'
        f'<div class="status-compact"><span class="status-dot"></span><span class="status-label">报告</span><strong>{report_status}</strong></div>'
    )
    with st.container(key="qiyan_workflow_header"):
        brand_col, status_col, action_col = st.columns(
            [1.18, 1.14, 0.28],
            gap="small",
            vertical_alignment="center",
        )
        with brand_col:
            st.markdown(
                f"""
<div class="brand-lockup">
  <div class="brand-mark">{brand_logo_html}</div>
  <div class="brand-copy">
    <div class="brand-name">{brand_name}</div>
    <div class="brand-en">{brand_english_name}</div>
  </div>
</div>
                """,
                unsafe_allow_html=True,
            )
        with status_col:
            st.markdown(f'<div class="status-strip">{status_strip}</div>', unsafe_allow_html=True)
        with action_col:
            st.button(
                "返回首页",
                key="workflow_return_home",
                use_container_width=True,
                on_click=on_return_home,
            )
