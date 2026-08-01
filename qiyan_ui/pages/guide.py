"""New-user guide page rendering for QiYan MedModel."""

import html

import streamlit as st

from qiyan_ui.assets import image_data_uri
from qiyan_ui.config import DASHBOARD_ONBOARDING_PATH


def _render_step(item):
    optional_html = ""
    if item.get("optional"):
        optional_html = (
            f'<span class="qiyan-guide-optional">{html.escape(item["optional"])}</span>'
        )

    return (
        '<div class="qiyan-guide-step">'
        f'<div class="qiyan-guide-step-number">{html.escape(item["number"])}</div>'
        '<div class="qiyan-guide-step-copy">'
        '<div class="qiyan-guide-step-title-row">'
        f'<div class="qiyan-guide-step-title">{html.escape(item["title"])}</div>'
        f"{optional_html}"
        "</div>"
        f'<div class="qiyan-guide-step-description">{html.escape(item["desc"])}</div>'
        "</div>"
        "</div>"
    )


def _render_workflow_board(groups):
    stage_markers = []
    stage_sections = []

    for group in groups:
        stage_markers.append(
            '<div class="qiyan-guide-stage-marker">'
            f'<span class="qiyan-guide-stage-index">{html.escape(group["phase"])}</span>'
            f'<span class="qiyan-guide-stage-name">{html.escape(group["title"])}</span>'
            "</div>"
        )
        steps_html = "".join(_render_step(item) for item in group["items"])
        stage_sections.append(
            '<section class="qiyan-guide-stage-section">'
            f"{steps_html}"
            "</section>"
        )

    return (
        '<div class="qiyan-guide-workflow-board">'
        f'<div class="qiyan-guide-stage-rail">{"".join(stage_markers)}</div>'
        f'<div class="qiyan-guide-stage-sections">{"".join(stage_sections)}</div>'
        "</div>"
    )


def render_new_user_guide(navigate_to_func):
    groups = [
        {
            "phase": "01",
            "title": "数据准备",
            "items": [
                {
                    "number": "01",
                    "title": "上传数据",
                    "desc": "上传 Excel / CSV 数据表，确认样本、变量和结局字段。",
                },
                {
                    "number": "02",
                    "title": "数据质控",
                    "desc": "检查缺失值、变量类型和异常分布，确认数据可进入建模。",
                },
            ],
        },
        {
            "phase": "02",
            "title": "建模分析",
            "items": [
                {
                    "number": "03",
                    "title": "特征筛选",
                    "desc": "根据研究任务选择候选变量，形成可解释的特征集合。",
                },
                {
                    "number": "04",
                    "title": "模型训练",
                    "desc": "选择建模模式和算法，完成训练、评估和模型比较。",
                },
            ],
        },
        {
            "phase": "03",
            "title": "验证沉淀",
            "items": [
                {
                    "number": "05",
                    "title": "外部验证",
                    "desc": "如有外部数据，可验证模型在新数据上的泛化表现。",
                    "optional": "可选",
                },
                {
                    "number": "06",
                    "title": "报告导出",
                    "desc": "导出结果图表和医学分析报告，便于复核、归档和交流。",
                },
            ],
        },
    ]

    onboarding_image_html = ""
    if DASHBOARD_ONBOARDING_PATH.exists():
        onboarding_uri = image_data_uri(str(DASHBOARD_ONBOARDING_PATH))
        if onboarding_uri:
            onboarding_image_html = (
                '<img class="qiyan-guide-header-image" '
                f'src="{onboarding_uri}" alt="{html.escape("新手建模流程辅助图")}" />'
            )

    st.markdown('<div class="qiyan-guide-shell-marker"></div>', unsafe_allow_html=True)

    with st.container(key="guide_shell"):
        with st.container(key="guide_panel"):
            with st.container(key="guide_header"):
                header_copy, header_visual = st.columns([0.63, 0.37], gap="large")

                with header_copy:
                    st.markdown(
                        (
                            '<div class="qiyan-guide-header-copy">'
                            f'<div class="qiyan-guide-badge">{html.escape("QiYan MedModel / 新手引导")}</div>'
                            f'<h1>{html.escape("新手上手指引")}</h1>'
                            '<p class="qiyan-guide-lead">'
                            f'{html.escape("按六个医学科研建模环节，完成一次可复核、可追溯的建模分析。")}'
                            "</p>"
                            "</div>"
                        ),
                        unsafe_allow_html=True,
                    )
                    with st.container(key="guide_primary_action"):
                        button_column, _ = st.columns([0.32, 0.68], gap="medium")
                        with button_column:
                            st.button(
                                "开始建模",
                                key="guide_start_modeling",
                                type="primary",
                                use_container_width=True,
                                on_click=navigate_to_func,
                                args=("modeling",),
                            )

                with header_visual:
                    st.markdown(
                        (
                            '<div class="qiyan-guide-header-visual" aria-hidden="true">'
                            f"{onboarding_image_html}"
                            "</div>"
                        ),
                        unsafe_allow_html=True,
                    )

            st.markdown(_render_workflow_board(groups), unsafe_allow_html=True)
