"""Dashboard page rendering for QiYan MedModel."""

import streamlit as st

from qiyan_ui.assets import image_data_uri
from qiyan_ui.config import (
    DASHBOARD_BRAND_LOCKUP_PATH,
    DASHBOARD_HERO_STATIC_URL,
    DASHBOARD_ONBOARDING_PATH,
)


def render_app_shell(inner_html):
    st.markdown(
        f"""
<div class="qiyan-dashboard-marker"></div>
<main class="qiyan-main">
  <div class="qiyan-dashboard">
    {inner_html}
  </div>
</main>
        """,
        unsafe_allow_html=True,
    )


def qiyan_brand_html(image_data_uri_func=image_data_uri):
    lockup_uri = image_data_uri_func(str(DASHBOARD_BRAND_LOCKUP_PATH))
    if lockup_uri:
        return f'<img class="qiyan-hero-brand-image" src="{lockup_uri}" alt="启研智模" />'
    return (
        '<div class="qiyan-hero-brand-fallback">'
        '<span class="qiyan-molecule-mark"></span>'
        '<span class="qiyan-hero-brand-name">启研智模</span>'
        '</div>'
    )


def render_dashboard_onboarding_card(image_data_uri_func=image_data_uri):
    onboarding_uri = image_data_uri_func(str(DASHBOARD_ONBOARDING_PATH))
    onboarding_image = f'<img class="qiyan-onboarding-image" src="{onboarding_uri}" alt="新手引导流程" />' if onboarding_uri else ""
    return f"""
<section class="qiyan-onboarding-card">
  <div>{onboarding_image}</div>
  <div class="qiyan-onboarding-copy">
    <h2>第一次使用平台？</h2>
    <p>先用 1 分钟了解上传数据、建模分析和报告导出流程。</p>
  </div>
  <div class="qiyan-onboarding-action">
    <span class="qiyan-action-button qiyan-action-secondary">
      <span>查看新手引导</span>
      <svg viewBox="0 0 24 24"><path d="M5 12h14"/><path d="m13 6 6 6-6 6"/></svg>
    </span>
  </div>
</section>
    """


def render_dashboard_home(image_data_uri_func=image_data_uri):
    return render_dashboard_onboarding_card(image_data_uri_func)


def render_dashboard_hero_native(
    navigate_to_func,
    start_new_modeling_callback,
    continue_active_task_callback,
    active_job=None,
    image_data_uri_func=image_data_uri,
):
    with st.container(key="dashboard_hero_card_native"):
        copy_col, visual_col = st.columns([0.95, 1.05], gap="large")
        with copy_col:
            st.markdown(
                f"""
<div class="qiyan-hero-brand">{qiyan_brand_html(image_data_uri_func)}</div>
<div class="qiyan-hero-pill">数据建模与验证中心</div>
<h1 class="qiyan-hero-title">医学数据智能建模与验证平台</h1>
<div class="qiyan-hero-subtitle">数据质控 · 多模型比较 · 外部验证</div>
<div class="qiyan-hero-description">
  <p>启研智模致力于为医学研究者提供一站式数据建模与验证服务，覆盖数据质控、特征构建、模型训练、多模型比较与外部验证全流程。</p>
  <p>平台内置多种先进机器学习算法与可视化工具，助力科研人员高效构建稳健、可解释、可复现的医学预测模型。</p>
</div>
                """,
                unsafe_allow_html=True,
            )
            with st.container(key="dashboard_hero_actions"):
                if active_job and active_job.get("status") in {"queued", "running"}:
                    btn_col1, btn_col2 = st.columns([196, 180], gap="medium")
                    with btn_col1:
                        st.button(
                            "继续当前任务",
                            key="hero_continue_active_task",
                            type="primary",
                            on_click=continue_active_task_callback,
                            args=(
                                active_job.get("job_id"),
                                active_job.get("status"),
                                (active_job.get("config") or {}).get("platform_task_id"),
                            ),
                        )
                    with btn_col2:
                        st.button(
                            "开始新的建模",
                            key="hero_start_new_modeling",
                            on_click=start_new_modeling_callback,
                        )
                else:
                    st.button(
                        "▷  开始建模",
                        key="hero_start_modeling",
                        type="primary",
                        on_click=start_new_modeling_callback,
                    )
        with visual_col:
            st.markdown(
                f"""
<div class="qiyan-hero-visual">
  <img class="qiyan-hero-image"
       src="{DASHBOARD_HERO_STATIC_URL}"
       alt="启研智模工作台"
       width="654"
       height="585"
       fetchpriority="high"
       decoding="async" />
</div>
                """,
                unsafe_allow_html=True,
            )


def render_onboarding_navigation_button(navigate_to_func):
    with st.container(key="onboarding_navigation_button"):
        st.button(
            "查看新手引导",
            key="dashboard_onboarding_guide",
            use_container_width=True,
            on_click=navigate_to_func,
            args=("guide",),
        )


def render_home_page(
    navigate_to_func,
    start_new_modeling_callback,
    continue_active_task_callback,
    active_job=None,
    image_data_uri_func=image_data_uri,
):
    st.markdown('<div class="qiyan-dashboard-marker"></div>', unsafe_allow_html=True)
    with st.container(key="dashboard_home_native"):
        render_dashboard_hero_native(
            navigate_to_func,
            start_new_modeling_callback,
            continue_active_task_callback,
            active_job=active_job,
            image_data_uri_func=image_data_uri_func,
        )
        st.markdown(render_dashboard_home(image_data_uri_func), unsafe_allow_html=True)
        render_onboarding_navigation_button(navigate_to_func)
