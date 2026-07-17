"""User feedback page rendering for QiYan MedModel."""

import streamlit as st


def render_feedback_page_ui(
    *,
    current_user_func,
    current_task_id_func,
    submit_feedback_func,
    record_feature_use_func,
    log_exception_func,
    log_warning_func,
):
    st.markdown("## 反馈 / 留言 / 问题建议")
    feedback_type = st.selectbox(
        "反馈类型",
        ["使用问题", "功能建议", "结果解释疑问", "其他"],
        key="feedback_type",
    )
    content = st.text_area("问题描述", height=160, key="feedback_content")
    contact = st.text_input("联系方式（选填）", key="feedback_contact")
    linked = st.checkbox(
        "关联当前建模任务",
        value=bool(current_task_id_func()),
        key="feedback_link_task",
    )
    if st.button("提交反馈", type="primary", key="submit_feedback"):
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
            log_exception_func("Failed to submit feedback.")
            st.error("反馈提交失败，请稍后重试。")
            return

        try:
            record_feature_use_func("反馈", "提交反馈", "反馈")
        except Exception:
            log_warning_func(
                "Failed to record feature use for feedback %s.",
                feedback_id,
                exc_info=True,
            )

        st.success("反馈已提交，管理员可在后台查看处理状态。")
