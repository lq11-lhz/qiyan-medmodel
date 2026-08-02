"""User feedback page rendering for QiYan MedModel."""

from pathlib import Path

import streamlit as st


def _inject_feedback_styles():
    """Load the feedback-only stylesheet without changing global style registration."""
    st.html(Path(__file__).resolve().parents[1] / "styles" / "feedback.css")


def render_feedback_page_ui(
    *,
    current_user_func,
    current_task_id_func,
    submit_feedback_func,
    record_feature_use_func,
    safe_error_message_func,
    log_warning_func,
):
    _inject_feedback_styles()
    st.html('<div class="qiyan-feedback-page-marker" aria-hidden="true"></div>')
    st.html(
        """
        <header class="qiyan-feedback-header">
            <span class="qiyan-feedback-kicker">QiYan MedModel / 用户反馈</span>
            <h1>反馈与建议</h1>
            <p>告诉我们在数据建模、结果理解或平台使用中遇到的问题。</p>
        </header>
        """
    )

    with st.container(key="feedback_main_panel"):
        st.html(
            """
            <div class="qiyan-feedback-panel-heading">
                <div class="qiyan-feedback-panel-title">
                    <h2>提交反馈</h2>
                    <p>请尽量说明问题发生的步骤、预期结果和实际表现。</p>
                </div>
                <div class="qiyan-feedback-privacy-note">
                    <span aria-hidden="true">i</span>
                    <p>联系方式仅用于必要时进一步了解问题，可以留空。</p>
                </div>
            </div>
            """
        )

        type_col, contact_col = st.columns([1, 1], gap="large")
        with type_col:
            feedback_type = st.selectbox(
                "反馈类型",
                ["使用问题", "功能建议", "结果解释疑问", "其他"],
                key="feedback_type",
            )
        with contact_col:
            contact = st.text_input(
                "联系方式（选填）",
                key="feedback_contact",
                placeholder="如邮箱、手机号或其他联系方式",
            )

        content = st.text_area(
            "问题描述",
            key="feedback_content",
            height=160,
            placeholder="请详细描述问题发生的具体步骤、预期结果和实际表现……",
        )

        with st.container(key="feedback_task_link_row"):
            linked = st.checkbox(
                "关联当前建模任务",
                value=bool(current_task_id_func()),
                key="feedback_link_task",
            )
            st.html(
                '<p class="qiyan-feedback-task-note">关联后，管理员可结合当前任务信息更快定位问题。</p>'
            )

        status_placeholder = st.empty()
        st.html('<div class="qiyan-feedback-divider" aria-hidden="true"></div>')

        note_col, button_col = st.columns([4, 1], gap="large", vertical_alignment="center")
        with note_col:
            st.html(
                """
                <div class="qiyan-feedback-submit-note">
                    <span aria-hidden="true">i</span>
                    <p>提交后，管理员可在后台查看并处理该条反馈。</p>
                </div>
                """
            )
        with button_col:
            submitted = st.button(
                "提交反馈",
                type="primary",
                key="submit_feedback",
                use_container_width=True,
            )

        if submitted:
            try:
                feedback_id = submit_feedback_func(
                    current_user_func()["id"],
                    feedback_type,
                    content,
                    contact,
                    st.session_state.get("page_mode"),
                    current_task_id_func() if linked else None,
                )
            except Exception:
                status_placeholder.error(
                    safe_error_message_func("feedback_submission")
                )
                return

            try:
                record_feature_use_func("反馈", "提交反馈", "反馈")
            except Exception:
                log_warning_func(
                    "Failed to record feature use for feedback %s.",
                    feedback_id,
                    exc_info=True,
                )

            status_placeholder.success("反馈已提交，管理员可在后台查看处理状态。")
