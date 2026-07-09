"""New-user guide page rendering for QiYan MedModel."""

import html

import streamlit as st

from qiyan_ui.config import DASHBOARD_ONBOARDING_PATH, GUIDE_PRECHECK_PATH


def qiyan_guide_process_step(number, title, text, tag):
    return f"""
<article class="qiyan-guide-step">
  <div class="qiyan-guide-step-meta">
    <span class="qiyan-guide-step-number">{html.escape(str(number))}</span>
    <span class="qiyan-guide-step-tag">{html.escape(tag)}</span>
  </div>
  <div class="qiyan-guide-step-copy">
    <h3>{html.escape(title)}</h3>
    <p>{html.escape(text)}</p>
  </div>
</article>
    """


def render_new_user_guide(navigate_to_func):
    if not DASHBOARD_ONBOARDING_PATH.exists():
        st.error(f"缺少新手引导说明图片：{DASHBOARD_ONBOARDING_PATH}")
        return

    flow_items = ["上传数据", "数据质控", "特征筛选", "模型训练", "外部验证", "报告导出"]
    tag_html = "".join(f"<span>{html.escape(item)}</span>" for item in flow_items)

    st.markdown('<div class="qiyan-guide-shell-marker"></div>', unsafe_allow_html=True)

    with st.container(key="guide_shell"):
        with st.container(key="guide_intro"):
            copy_col, visual_col = st.columns([1.1, 0.36], gap="large")
            with copy_col:
                st.markdown(
                    f"""
<section class="qiyan-guide-intro-copy">
  <div class="qiyan-guide-badge">QiYan MedModel / 新手引导</div>
  <h1>新手上手指引</h1>
  <p>按照六个医学科研建模环节，完成一次可复核的建模分析。</p>
  <div class="qiyan-guide-tags">{tag_html}</div>
</section>
                    """,
                    unsafe_allow_html=True,
                )
                with st.container(key="guide_intro_actions"):
                    start_col, back_col, spacer_col = st.columns([0.38, 0.38, 0.24], gap="medium")
                    with start_col:
                        if st.button("开始建模", key="guide_start_modeling", type="primary", use_container_width=True):
                            navigate_to_func("modeling")
                    with back_col:
                        if st.button("返回工作台", key="guide_back_dashboard", use_container_width=True):
                            navigate_to_func("dashboard")
            with visual_col:
                with st.container(key="guide_intro_visual"):
                    st.image(str(DASHBOARD_ONBOARDING_PATH), use_container_width=True)

        steps = [
            ("01", "上传数据", "上传 Excel / CSV 数据表，确认样本、变量和结局字段。", "数据入口"),
            ("02", "数据质控", "检查缺失值、变量类型和异常分布，确认数据可建模。", "质量检查"),
            ("03", "特征筛选", "根据研究任务选择候选变量，形成可解释的特征集合。", "变量选择"),
            ("04", "模型训练", "选择建模模式和算法，完成训练、评估和模型比较。", "模型构建"),
            ("05", "外部验证", "如有外部数据，可验证模型在新数据上的泛化表现。", "泛化验证"),
            ("06", "报告导出", "导出结果图表和分析报告，便于复核、归档和交流。", "结果沉淀"),
        ]
        with st.container(key="guide_process"):
            st.markdown(
                '<section class="qiyan-guide-process-head"><h2>六步完成一次医学建模分析</h2><p>从数据上传到报告导出，每一步都围绕可解释、可追溯和可复核展开。</p></section>'
                '<div class="qiyan-guide-step-grid">'
                + "".join(
                    qiyan_guide_process_step(number, title, text, tag) for number, title, text, tag in steps
                )
                + "</div>",
                unsafe_allow_html=True,
            )

        with st.container(key="guide_action_grid"):
            left_card, right_card = st.columns([1.1, 0.9], gap="large")
            with left_card:
                with st.container(key="guide_prepare_card"):
                    st.markdown(
                        """
<section class="qiyan-guide-card-head">
  <h2>开始前的检查清单</h2>
  <p>建议先确认数据结构和研究目标，避免后续建模中断。</p>
</section>
                        """,
                        unsafe_allow_html=True,
                    )
                    check_copy, check_visual = st.columns([0.78, 0.22], gap="medium")
                    with check_copy:
                        checklist_left = ["数据表已准备就绪", "结局变量已经明确", "分类变量编码确认"]
                        checklist_right = ["缺失值处理策略确认", "外部验证数据可选", "不包含可识别身份信息"]
                        left_html = "".join(f"<li>{html.escape(item)}</li>" for item in checklist_left)
                        right_html = "".join(f"<li>{html.escape(item)}</li>" for item in checklist_right)
                        st.markdown(
                            f'<div class="qiyan-guide-checklist-grid"><ul>{left_html}</ul><ul>{right_html}</ul></div>',
                            unsafe_allow_html=True,
                        )
                    with check_visual:
                        if GUIDE_PRECHECK_PATH.exists():
                            st.image(str(GUIDE_PRECHECK_PATH), use_container_width=True)
            with right_card:
                with st.container(key="guide_next_card"):
                    st.markdown(
                        """
<section class="qiyan-guide-card-head">
  <h2>下一步操作</h2>
</section>
<div class="qiyan-guide-action-list">
  <div class="qiyan-guide-action-item"><strong>已有数据</strong><span>直接进入建模流程，上传表格并完成质控。</span></div>
  <div class="qiyan-guide-action-item"><strong>还在准备数据</strong><span>先按检查清单整理变量、结局和外部验证数据。</span></div>
  <div class="qiyan-guide-action-item"><strong>需要反馈</strong><span>如果流程中遇到问题，可以提交反馈留言。</span></div>
</div>
                        """,
                        unsafe_allow_html=True,
                    )
                    with st.container(key="guide_next_actions"):
                        model_col, feedback_col = st.columns([1, 1], gap="medium")
                        with model_col:
                            if st.button("开始建模", key="guide_next_start_modeling", type="primary", use_container_width=True):
                                navigate_to_func("modeling")
                        with feedback_col:
                            if st.button("反馈留言", key="guide_feedback", use_container_width=True):
                                navigate_to_func("feedback")
