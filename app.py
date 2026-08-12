import os
import time
import json
import html
import inspect
import importlib
import logging
import uuid
import contextlib
import sys
from io import BytesIO
from pathlib import Path

from services.runtime_config import RuntimeConfigError, get_runtime_config, validate_production_config


if __name__ == "__main__":
    try:
        validate_production_config()
    except RuntimeConfigError as exc:
        print(f"Runtime configuration invalid: {exc}", file=sys.stderr)
        raise SystemExit(2) from None

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from sklearn.metrics import accuracy_score, average_precision_score, precision_score, recall_score, f1_score, roc_auc_score, r2_score
from sklearn.feature_selection import f_classif
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from src.data_loader import (
    get_common_columns,
    get_excel_sheet_names,
    get_unique_columns_by_file,
    load_uploaded_file,
    merge_tables_by_common_columns,
    merge_tables_by_key,
    normalize_column_names,
    summarize_dataframe,
    transpose_dataframe,
)
from src.dca import calculate_net_benefit, plot_dca_curve
from src.export_utils import export_results_to_excel, generate_word_report, save_plotly_figures
from src.medical_metrics import (
    compute_binary_clinical_metrics,
    find_best_threshold_by_youden,
    find_threshold_by_target_sensitivity,
    find_threshold_by_target_specificity,
    generate_threshold_table,
    sample_size_risk_summary,
)
from src.medical_visualization import (
    plot_calibration_curve,
    plot_pr_curve,
    plot_roc_curve_medical,
    plot_threshold_ppv_npv,
    plot_threshold_sens_spec,
)
from src.medical_workflow import (
    ROLE_OPTIONS,
    build_variable_role_table,
    compare_train_external_distribution,
    get_model_features_from_roles,
)
from src.feature_selection import (
    candidate_feature_options,
    extract_candidates_from_univariate_table,
    match_uploaded_univariate_table,
    run_forward_selection,
    run_rfe_selection,
    summarize_feature_selection_results,
    univariate_screening,
)
from src.metrics import evaluate_binary_classifier
from src.modeling import (
    CLASSIFICATION_MODELS,
    REGRESSION_MODELS,
    align_external_test_data,
    compare_initial_and_topk_results,
    compare_models_cv,
    cross_validate_model,
    evaluate_on_external_test,
    export_external_predictions,
    predict_external_test,
    retrain_with_topk_features,
    train_multiple_models,
    validate_external_test_columns,
)
from src.plots import (
    plot_confusion_matrix as plot_standard_confusion_matrix,
    plot_feature_importance as plot_standard_feature_importance,
    plot_feature_selection_heatmap,
    plot_feature_selection_trend,
    plot_metric_bars,
    plot_multi_confusion_matrices,
    plot_multi_model_roc,
    plot_roc_curve as plot_standard_roc_curve,
)
from src.preprocessing import analyze_missing_values, apply_missing_value_strategy
from src.standard_modeling import (
    build_model_pipeline as build_standard_model_pipeline,
    compare_models as compare_standard_models,
    evaluate_external_with_pipeline as evaluate_standard_external,
    get_feature_importance as get_standard_feature_importance,
    get_model_pool as get_standard_model_pool,
)
from src.visualization import plot_confusion_matrix, plot_feature_importance, plot_model_comparison, plot_probability_distribution, plot_topk_trend
from src.chart_style import BASELINE_COLOR, color_for_metric, color_for_model, color_for_trace, configure_matplotlib_chinese_font
from src import platform_services as platform
from services import auth_service, model_service
from services import error_service, job_service, quick_job_service, storage_service
from services import perf_service
from services.error_service import public_job_error_message
from cloud_app import jobs as cloud_jobs
from qiyan_ui.assets import image_data_uri, mascot_img_html
from qiyan_ui.config import (
    APP_NAME,
    APP_ENGLISH_NAME,
    APP_SUBTITLE,
    FULL_APP_NAME,
    APP_DESCRIPTION,
    EXPORT_PREFIX,
    BASE_DIR,
    BRAND_DIR,
    LOGIN_ASSET_DIR,
    DASHBOARD_ASSET_DIR,
    MASCOT_PATH,
    MASCOT_LOGO_PATH,
    LOGIN_BG_PATH,
    DASHBOARD_HERO_STATIC_URL,
    DASHBOARD_ONBOARDING_PATH,
    DASHBOARD_BRAND_LOCKUP_PATH,
    GUIDE_ASSET_DIR,
    GUIDE_PRECHECK_PATH,
)
from qiyan_ui.styles import inject_qiyan_styles
from qiyan_ui.pages import dashboard as dashboard_page
from qiyan_ui.pages.dashboard import render_home_page as render_dashboard_home_page
from qiyan_ui.pages.feedback import render_feedback_page_ui
from qiyan_ui.pages.guide import render_new_user_guide as render_guide_page
from qiyan_ui.pages.history import render_task_history_page
from qiyan_ui.pages.model_library import render_model_library_page_ui
from qiyan_ui.pages.workflow import render_workflow_shell


logger = logging.getLogger(__name__)

def _perf_debug(section: str, started_at: float, *, run_id=None) -> None:
    perf_service.log_elapsed(section, started_at, run_id=run_id)


def _perf_call(section: str, func, *args, **kwargs):
    return perf_service.timed_call(section, func, *args, **kwargs)


def _perf_event(event: str, widget_key: str) -> None:
    """Associate a user action with the Streamlit run it triggers."""
    if not perf_service.perf_enabled():
        return
    run_id = uuid.uuid4().hex[:12]
    st.session_state["_perf_next_run_id"] = run_id
    perf_service.log_event(event, widget_key, run_id=run_id)


def _workflow_debug(event: str, **data) -> None:
    if not perf_service.workflow_debug_enabled():
        return
    timestamp = time.strftime("%H:%M:%S")
    details = {
        "task_mode": st.session_state.get("task_mode"),
        "task_mode_label": st.session_state.get("task_mode_label"),
        "current_step_idx": st.session_state.get("current_step_idx"),
        "step_id": data.pop("step_id", None),
        "task_locked": st.session_state.get("task_locked"),
        "page_mode": st.session_state.get("page_mode"),
        "current_view": st.session_state.get("current_view"),
        **data,
    }
    rendered_details = " ".join(f"{key}={value!r}" for key, value in details.items())
    print(f"[WF_DEBUG {timestamp}] {event} {rendered_details}")


REPORT_TITLE = "启研智模｜QiYan MedModel 医学数据智能建模分析报告"

STEPS = [
    {"id": "task", "title": "研究任务", "short": "任务", "optional": False, "desc": "选择本次分析目标，系统会收起不相关步骤。"},
    {"id": "upload", "title": "数据上传", "short": "数据上传", "optional": False, "desc": "上传单表、多中心表或多表数据，并完成初步读取。"},
    {"id": "qc", "title": "数据质控", "short": "数据质控", "optional": False, "desc": "检查样本量、变量类型、缺失值和潜在高风险变量。"},
    {"id": "medical_config", "title": "医学变量配置", "short": "医学变量", "optional": False, "desc": "确认结局变量、研究设计、变量角色和建模变量。"},
    {"id": "missing", "title": "缺失值处理", "short": "缺失值", "optional": False, "desc": "设置缺失值处理策略并生成 clean_df。"},
    {"id": "candidate_features", "title": "候选特征集构建", "short": "候选特征", "optional": False, "desc": "手动选择、单因素筛选或导入单因素/多因素结果表，生成论文级候选特征集。"},
    {"id": "model_config", "title": "建模配置", "short": "建模", "optional": False, "desc": "选择模型、交叉验证和训练参数。"},
    {"id": "training", "title": "模型训练与对比", "short": "训练对比", "optional": False, "desc": "训练候选模型、对比性能并选择最佳模型。"},
    {"id": "model_compare", "title": "模型对比", "short": "模型对比", "optional": False, "desc": "对比候选模型性能、过拟合风险和综合评分。"},
    {"id": "best_model", "title": "最佳模型选择", "short": "最佳模型", "optional": False, "desc": "按指定指标确认最终推荐模型，并查看过拟合风险。"},
    {"id": "feature_selection", "title": "最优特征集筛选", "short": "特征筛选", "optional": False, "desc": "基于推荐模型执行 RFE 与前向选择，筛选最终特征子集。"},
    {"id": "interpretation", "title": "模型解释", "short": "模型解释", "optional": True, "desc": "查看当前最佳模型的特征重要性和解释结果。"},
    {"id": "topk", "title": "特征重要性与 Top-K", "short": "Top-K", "optional": True, "desc": "查看特征重要性，并可基于 Top-K 特征进行二次训练。"},
    {"id": "clinical_eval", "title": "阈值评估", "short": "阈值评估", "optional": True, "desc": "查看临床指标、阈值决策、校准曲线和 DCA。"},
    {"id": "external", "title": "可选外部验证", "short": "外部验证", "optional": True, "desc": "选择是否使用外部验证集，不使用也可继续生成报告。"},
    {"id": "report", "title": "报告导出", "short": "报告", "optional": False, "desc": "导出 Excel 结果和 Word 医学分析报告。"},
    {"id": "omics_upload", "title": "组学数据上传", "short": "组学上传", "optional": False, "desc": "上传蛋白组、代谢组或其他高维组学宽表数据，每行一个样本，每列一个特征。"},
    {"id": "omics_qc", "title": "组学数据质控", "short": "组学质控", "optional": False, "desc": "检查高缺失、低方差、常量特征、重复样本和目标变量分布。"},
    {"id": "omics_outcome", "title": "分组与结局变量", "short": "分组结局", "optional": False, "desc": "选择结局变量、样本 ID、临床协变量和蛋白/组学特征列。"},
    {"id": "omics_preprocess", "title": "标准化处理", "short": "标准化", "optional": False, "desc": "配置 Log2 转换、缺失值填充、Z-score 标准化和批次字段入口。"},
    {"id": "omics_prefilter", "title": "特征预筛选", "short": "预筛选", "optional": False, "desc": "按缺失率、低方差和单因素检验筛选高维候选特征。"},
    {"id": "omics_lasso", "title": "LASSO / Elastic Net", "short": "LASSO", "optional": False, "desc": "使用 LASSO 与 Elastic Net 稀疏 Logistic 模型筛选候选标志物，并估计入选稳定性。"},
    {"id": "omics_training", "title": "候选模型训练", "short": "候选训练", "optional": False, "desc": "基于筛选后的候选标志物训练 Logistic L1、Elastic Net、SVM、Random Forest、Extra Trees 等模型。"},
    {"id": "omics_compare", "title": "模型比较与过拟合", "short": "过拟合", "optional": False, "desc": "对比候选模型性能，并评估过拟合风险。"},
    {"id": "omics_interpretation", "title": "标志物解释", "short": "标志物", "optional": True, "desc": "展示最终 Top 20 蛋白/组学标志物、方向、重要性和稳定入选情况。"},
    {"id": "cm_partition", "title": "变量分区", "short": "分区", "optional": False, "desc": "按样本 ID、结局变量、固定临床特征、候选临床特征和候选组学特征划分数据。"},
    {"id": "cm_fixed", "title": "固定临床特征", "short": "固定特征", "optional": False, "desc": "确认会强制保留在所有联合模型中的临床基础模型特征。"},
    {"id": "cm_outcome", "title": "结局变量", "short": "结局", "optional": False, "desc": "定义二分类结局和阳性类别，支持 W0_NR/W0_R 自动映射。"},
    {"id": "cm_preprocess", "title": "预处理", "short": "预处理", "optional": False, "desc": "对临床变量和代谢组/组学变量分别执行填充、编码、过滤和标准化。"},
    {"id": "cm_screening", "title": "组学特征筛选", "short": "筛选", "optional": False, "desc": "仅从候选组学特征中进行单因素、LASSO/Elastic Net 和 RF 重要性筛选。"},
    {"id": "cm_modeling", "title": "LASSO + RF 建模", "short": "建模", "optional": False, "desc": "训练临床基础模型、临床+LASSO、临床+RF 和联合候选池模型。"},
    {"id": "cm_feature_count", "title": "特征数目比较", "short": "特征数", "optional": False, "desc": "比较总特征数 5-10 的联合模型表现，选择性能和过拟合风险更平衡的组合。"},
    {"id": "cm_best_model", "title": "最佳联合模型", "short": "最佳模型", "optional": False, "desc": "锁定最佳联合模型，展示固定临床特征、新增组学特征、性能和特征重要性。"},
]

TASK_MODES = {
    "quick": {
        "name": "快速医学建模",
        "desc": "适合快速完成数据上传、变量配置、缺失值处理、模型训练、模型对比和报告导出。",
        "steps": ["task", "upload", "medical_config", "missing", "training", "external", "report"],
    },
    "standard": {
        "name": "标准医学预测模型",
        "desc": "适合正式医学研究建模，包含数据质控、变量配置、模型训练、模型比较、最佳模型选择、阈值评估、模型解释、外部验证和报告导出。",
        "steps": ["task", "upload", "qc", "medical_config", "missing", "candidate_features", "training", "model_compare", "best_model", "feature_selection", "clinical_eval", "interpretation", "external", "report"],
    },
    "omics_biomarker_modeling": {
        "name": "蛋白组/组学标志物建模",
        "desc": "适合蛋白组、代谢组或高维生物标志物数据，支持高维特征质控、标准化、LASSO/Elastic Net 筛选、稳定性评估、候选模型训练、外部验证和标志物报告导出。",
        "steps": ["task", "omics_upload", "omics_qc", "omics_outcome", "omics_preprocess", "omics_prefilter", "omics_lasso", "omics_training", "omics_compare", "omics_interpretation", "external", "report"],
    },
    "clinical_metabolomics_modeling": {
        "name": "临床+代谢组联合建模",
        "desc": "适合已有临床基础模型，并希望进一步纳入代谢组、蛋白组或其他高维组学特征进行联合预测建模的研究。系统会将指定临床特征作为固定特征，再从组学特征中筛选候选标志物，比较不同特征数量模型的性能，并输出最佳联合模型和特征重要性。",
        "steps": ["task", "upload", "cm_partition", "cm_fixed", "cm_outcome", "cm_preprocess", "cm_screening", "cm_modeling", "cm_feature_count", "cm_best_model", "external", "report"],
    },
}

STEP_BY_ID = {step["id"]: step for step in STEPS}

PHASES = [
    ("研究任务", ["task"]),
    ("数据与变量", ["upload", "qc", "medical_config", "missing", "cm_partition", "cm_fixed", "cm_outcome", "cm_preprocess"]),
    ("建模与解释", ["candidate_features", "model_config", "training", "model_compare", "best_model", "feature_selection", "interpretation", "topk", "clinical_eval", "cm_screening", "cm_modeling", "cm_feature_count", "cm_best_model"]),
    ("验证与报告", ["external", "report"]),
]

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "text.color": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
})

st.set_page_config(page_title=FULL_APP_NAME, layout="wide")



AUTH_ICONS = {
    "table": '<svg viewBox="0 0 24 24"><rect x="4" y="3.5" width="16" height="17" rx="2"/><path d="M8 8h8M8 12h8M8 16h8M12 8v8"/></svg>',
    "model": '<svg viewBox="0 0 24 24"><path d="M12 2.8 20 7v10l-8 4.2L4 17V7z"/><path d="m4 7 8 4.3L20 7M12 11.3v9.9"/></svg>',
    "verify": '<svg viewBox="0 0 24 24"><path d="M12 3 20 6v5.8c0 4.2-2.8 7.2-8 9.2-5.2-2-8-5-8-9.2V6z"/><path d="m9 12 2 2 4-4"/></svg>',
    "report": '<svg viewBox="0 0 24 24"><rect x="5" y="3.2" width="14" height="17.6" rx="2"/><path d="M9 8h6M9 12h6M9 16h4"/></svg>',
    "upload": '<svg viewBox="0 0 24 24"><path d="M12 16V4M7.5 8.5 12 4l4.5 4.5M4 16v4h16v-4"/></svg>',
    "target": '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="4"/><path d="M12 1.8v4M12 18.2v4M1.8 12h4M18.2 12h4"/></svg>',
    "flow": '<svg viewBox="0 0 24 24"><circle cx="12" cy="4" r="2.2"/><circle cx="6" cy="19" r="2.2"/><circle cx="18" cy="19" r="2.2"/><path d="M12 6.2v5M12 11.2 6 16.8M12 11.2l6 5.6"/></svg>',
    "chart": '<svg viewBox="0 0 24 24"><path d="M4 20h17"/><path d="M7 18v-6h3v6M12 18V7h3v11M17 18V4h3v14"/></svg>',
}


def auth_icon_html(icon_name, class_name):
    return f'<span class="{class_name}">{AUTH_ICONS[icon_name]}</span>'


def render_auth_background_layer():
    background_uri = image_data_uri(str(LOGIN_BG_PATH))
    background_rule = ""
    if background_uri:
        background_rule = (
            f'.auth-background-layer {{ background-image:url("{background_uri}") !important; '
            'background-size:cover !important; background-position:center center !important; '
            'background-repeat:no-repeat !important; }}'
        )
    st.markdown(
        f'<style>{background_rule}</style><div class="auth-page-marker auth-background-layer" aria-hidden="true"></div>',
        unsafe_allow_html=True,
    )


def get_configured_app_password():
    """Read the optional app password from Streamlit secrets first, then env."""
    try:
        secret_password = st.secrets.get("APP_PASSWORD")
    except Exception:
        secret_password = None
    return secret_password or os.getenv("APP_PASSWORD")


def render_auth_brand_panel():
    highlights = [
        ("table", "中文数据表兼容", "支持中文表格上传", "便捷上传与解析"),
        ("model", "多模型训练比较", "内置主流建模算法", "快速训练与性能对比"),
        ("verify", "外部验证分析", "支持外部数据验证", "评估模型泛化能力"),
        ("report", "结果与报告导出", "可视化结果展示", "一键导出分析报告"),
    ]
    chips = "".join(
        f'<article class="auth-feature-chip qiyan-feature-card">{auth_icon_html(icon, "auth-feature-icon")}'
        f'<div class="auth-feature-title">{title}</div>'
        f'<div class="auth-feature-copy">{line_one}<br>{line_two}</div></article>'
        for icon, title, line_one, line_two in highlights
    )
    st.markdown(
        f"""
<section class="auth-brand-panel auth-hero-left qiyan-left-hero">
  <div class="auth-brand-lockup">
    <div class="auth-logo">{mascot_img_html("auth-logo-img", path=MASCOT_LOGO_PATH)}</div>
    <div>
      <div class="auth-name-cn">启研智模</div>
      <div class="auth-name-en">QiYan MedModel</div>
    </div>
  </div>
  <div class="auth-kicker">医学科研数据建模平台</div>
  <h1 class="auth-title">面向医学科研场景的<br>数据建模与验证平台</h1>
  <p class="auth-description">支持中文表格上传、特征筛选、多模型比较、外部验证与报告导出，帮助研究者更高效地完成医学数据分析流程。</p>
  <div class="auth-feature-grid qiyan-feature-grid">{chips}</div>
</section>
        """,
        unsafe_allow_html=True,
    )


def render_auth_card_header(title="欢迎使用启研智模", description=None):
    description = description or "请登录后进入平台。首次使用可先注册账号并完成邮箱或短信验证。"
    st.markdown(
        f"""
<div class="auth-card-marker auth-hero-right-marker qiyan-login-card-marker"></div>
<header class="auth-card-header">
  <div class="auth-card-brand">
    <div class="auth-card-logo">{mascot_img_html("auth-card-logo-img", path=MASCOT_LOGO_PATH)}</div>
    <div>
      <div class="auth-card-overline">启研智模</div>
      <div class="auth-card-brand-en">QiYan MedModel</div>
    </div>
  </div>
  <div class="auth-card-title">{title}</div>
  <div class="auth-card-copy">{description}</div>
</header>
        """,
        unsafe_allow_html=True,
    )


def render_auth_card_footer(copy="首次使用请先注册，完成验证后即可使用建模、外部验证与报告导出功能。"):
    st.markdown(
        f"""
<div class="auth-card-footer">
  <div class="auth-shield-dot">i</div>
  <div>{copy}</div>
</div>
        """,
        unsafe_allow_html=True,
    )


def app_password_callback(expected_password):
    _perf_event("authentication", "app_access_btn")
    entered_password = st.session_state.get("app_access_password", "")
    if entered_password == expected_password:
        st.session_state["app_authenticated"] = True
        st.session_state.pop("app_access_error", None)
    elif entered_password:
        st.session_state["app_access_error"] = "访问密码不正确。"


def require_app_password():
    app_password = get_configured_app_password()
    if not app_password:
        return
    if st.session_state.get("app_authenticated"):
        return

    with st.container(key="auth_page_root"):
        render_auth_background_layer()
        brand_col, spacer_col, auth_col = st.columns([660, 130, 570], gap="small")
        with brand_col:
            render_auth_brand_panel()
        with spacer_col:
            st.markdown('<div class="qiyan-home-spacer" aria-hidden="true"></div>', unsafe_allow_html=True)
        with auth_col:
            with st.container(key="auth_card"):
                render_auth_card_header("访问启研智模", "当前部署启用了平台访问保护。请输入访问密码后继续登录。")
                st.text_input("访问密码", type="password", key="app_access_password", placeholder="请输入访问密码")
                st.button(
                    "继续",
                    type="primary",
                    key="app_access_btn",
                    use_container_width=True,
                    on_click=app_password_callback,
                    args=(app_password,),
                )
                if st.session_state.get("app_access_error"):
                    st.error(st.session_state["app_access_error"])
                render_auth_card_footer("通过访问保护后，您可继续登录账号并使用医学数据建模功能。")
    st.stop()


def set_authenticated_session(user):
    session_user = {
        "id": user.get("id"),
        "account_id": user.get("account_id"),
        "username": user.get("username") or user.get("account_id") or "用户",
        "role": user.get("role") or "user",
    }
    st.session_state["authenticated_user"] = user
    st.session_state["user"] = session_user
    st.session_state["user_id"] = session_user["id"]
    st.session_state["account_id"] = session_user["account_id"]
    st.session_state["username"] = session_user["username"]
    st.session_state["role"] = session_user["role"]
    st.session_state["authenticated"] = True
    st.session_state["is_authenticated"] = True
    st.session_state["current_view"] = "dashboard"
    st.session_state["page_mode"] = "home"


def clear_authenticated_session():
    for key in [
        "authenticated_user",
        "user",
        "active_platform_task_id",
        "user_id",
        "account_id",
        "username",
        "role",
        "is_authenticated",
    ]:
        st.session_state.pop(key, None)
    st.session_state["authenticated"] = False
    st.session_state["current_view"] = "dashboard"
    st.session_state["page_mode"] = "home"


def safe_app_error_message(*, scenario, stage, task_id=None, user_id=None):
    """Return a public error while logging the active exception server-side."""
    error_id = error_service.new_error_id()
    resolved_user_id = user_id
    if resolved_user_id is None:
        user = st.session_state.get("authenticated_user") or st.session_state.get("user") or {}
        resolved_user_id = user.get("id")
    resolved_task_id = task_id if task_id is not None else st.session_state.get("active_platform_task_id")
    error_service.log_app_exception(
        logger,
        error_id=error_id,
        task_id=resolved_task_id,
        user_id=resolved_user_id,
        stage=stage,
    )
    return error_service.safe_error_message(scenario=scenario, error_id=error_id)


def public_auth_exception_message(exc, *, stage):
    """Preserve only explicit authentication outcomes; sanitize system failures."""
    if isinstance(exc, auth_service.AuthBusinessError):
        return exc.public_message
    return safe_app_error_message(scenario="user_operation", stage=stage)


def record_sync_stage_failure(*, stage, event_type):
    """Record a safe stage failure without changing the task status or progress."""
    safe_message = safe_app_error_message(scenario="sync_task", stage=stage)
    task_stage(event_type, safe_message, None)
    return safe_message


def password_login_callback():
    _perf_event("authentication", "auth_login_form")
    st.session_state.pop("auth_login_error", None)
    try:
        logged_in = platform.authenticate(
            st.session_state.get("auth_login_name", ""),
            st.session_state.get("auth_login_password", ""),
        )
        set_authenticated_session(logged_in)
    except Exception as exc:
        st.session_state["auth_login_error"] = public_auth_exception_message(
            exc, stage="password_login"
        )


def phone_login_callback():
    _perf_event("authentication", "phone_login_btn")
    st.session_state.pop("auth_login_error", None)
    try:
        logged_in = platform.authenticate_phone_code(
            st.session_state.get("phone_login_phone", ""),
            st.session_state.get("phone_login_code", ""),
        )
        set_authenticated_session(logged_in)
    except Exception as exc:
        st.session_state["auth_login_error"] = public_auth_exception_message(
            exc, stage="phone_login"
        )


def register_verify_callback(target_type):
    _perf_event("registration", "register_verify_create_btn")
    st.session_state.pop("registration_error", None)
    try:
        created_user = platform.verify_register_code_and_create_user(
            target_type,
            st.session_state.get(f"register_{target_type}_target", ""),
            st.session_state.get(f"register_{target_type}_code", ""),
        )
        st.session_state["registration_pending_user"] = created_user
    except Exception as exc:
        st.session_state["registration_error"] = public_auth_exception_message(
            exc, stage="registration_verification"
        )


def register_complete_callback():
    _perf_event("registration", "register_complete_btn")
    st.session_state.pop("registration_error", None)
    pending_user = st.session_state.get("registration_pending_user") or {}
    try:
        completed = platform.complete_registration(
            pending_user.get("id"),
            st.session_state.get("register_profile_username", ""),
            st.session_state.get("register_profile_password", ""),
            st.session_state.get("register_profile_confirm", ""),
        )
        st.session_state.pop("registration_pending_user", None)
        set_authenticated_session(completed)
    except Exception as exc:
        st.session_state["registration_error"] = public_auth_exception_message(
            exc, stage="registration_completion"
        )


def logout_callback():
    _perf_event("authentication", "logout_btn")
    clear_authenticated_session()


def navigate_to(view_name):
    _perf_event("navigation", f"navigate.{view_name}")
    view_aliases = {
        "workbench": "dashboard",
        "home": "dashboard",
        "workflow": "modeling",
        "tasks": "history",
        "history": "history",
        "models": "models",
        "guide": "guide",
        "feedback": "feedback",
        "admin": "admin",
    }
    target_view = view_aliases.get(view_name, view_name)
    st.session_state["current_view"] = target_view
    st.session_state["page_mode"] = "workflow" if target_view == "modeling" else "home"


def require_user_login():
    user = st.session_state.get("authenticated_user") or st.session_state.get("user")
    if user:
        if "user" not in st.session_state:
            set_authenticated_session(user)
        st.session_state["authenticated"] = True
        st.session_state["is_authenticated"] = True
        return user
    sms_available = platform.sms_enabled()
    with st.container(key="auth_page_root"):
        render_auth_background_layer()
        brand_col, spacer_col, auth_col = st.columns([660, 130, 570], gap="small")
        with brand_col:
            render_auth_brand_panel()
        with spacer_col:
            st.markdown('<div class="qiyan-home-spacer" aria-hidden="true"></div>', unsafe_allow_html=True)
        with auth_col:
            with st.container(key="auth_card"):
                render_auth_card_header(
                    "欢迎使用启研智模",
                    "登录或注册后进入平台。首次使用请先完成邮箱验证，系统会为你生成专属启研账号。",
                )
                login_tab, register_tab = st.tabs(["登录", "注册"])
                with login_tab:
                    login_modes = ["账号密码登录"] + (["手机验证码登录"] if sms_available else [])
                    login_mode = login_modes[0]
                    if sms_available:
                        login_mode = st.radio("登录方式", login_modes, horizontal=True, key="auth_login_mode")
                    if login_mode == "账号密码登录":
                        with st.form("auth_login_form", clear_on_submit=False):
                            login_name = st.text_input(
                                "启研账号 / 邮箱",
                                key="auth_login_name",
                                placeholder="输入启研账号或邮箱",
                            )
                            password = st.text_input(
                                "密码",
                                type="password",
                                key="auth_login_password",
                                placeholder="输入登录密码",
                            )
                            st.form_submit_button(
                                "登录平台",
                                type="primary",
                                use_container_width=True,
                                on_click=password_login_callback,
                            )
                        if st.session_state.get("auth_login_error"):
                            st.error(st.session_state["auth_login_error"])
                    else:
                        phone = st.text_input("手机号", key="phone_login_phone", placeholder="输入已注册并认证的手机号")
                        send_col, code_col = st.columns([0.48, 0.52], gap="small")
                        with send_col:
                            if st.button("发送验证码", key="phone_login_send_code", use_container_width=True):
                                try:
                                    result = platform.send_phone_login_code(phone)
                                    if result.get("development_code"):
                                        st.info(f"开发环境验证码：{result['development_code']}（仅 APP_ENV=development 可见）")
                                    else:
                                        st.success("短信验证码已发送，请检查手机。")
                                except Exception as exc:
                                    st.error(
                                        public_auth_exception_message(
                                            exc, stage="phone_code_send"
                                        )
                                    )
                        with code_col:
                            code = st.text_input("验证码", key="phone_login_code", placeholder="输入短信验证码")
                        st.button(
                            "登录平台",
                            type="primary",
                            key="phone_login_btn",
                            use_container_width=True,
                            on_click=phone_login_callback,
                        )
                        if st.session_state.get("auth_login_error"):
                            st.error(st.session_state["auth_login_error"])
                with register_tab:
                    pending_user = st.session_state.get("registration_pending_user")
                    if not pending_user:
                        st.markdown(
                            '<div class="auth-step-title">创建启研智模账号</div>'
                            '<div class="auth-step-copy">使用邮箱完成验证后，系统会为你生成专属启研账号。</div>',
                            unsafe_allow_html=True,
                        )
                        register_options = ["邮箱注册"] + (["手机号注册"] if sms_available else [])
                        register_method = register_options[0]
                        if sms_available:
                            register_method = st.radio("注册方式", register_options, horizontal=True, key="register_method")
                        target_type = "email" if register_method == "邮箱注册" else "phone"
                        target_label = "邮箱" if target_type == "email" else "手机号"
                        target_placeholder = "输入用于注册的邮箱" if target_type == "email" else "输入手机号"
                        if target_type == "email":
                            email_col, send_col = st.columns([1, 0.36], gap="small")
                            with email_col:
                                target_value = st.text_input(target_label, key=f"register_{target_type}_target", placeholder=target_placeholder)
                            with send_col:
                                st.markdown('<div class="auth-inline-button-spacer"></div>', unsafe_allow_html=True)
                                if st.button("发送验证码", key=f"register_send_{target_type}", use_container_width=True):
                                    try:
                                        result = platform.send_register_code(target_type, target_value)
                                        if result.get("development_code"):
                                            st.info(f"开发环境验证码：{result['development_code']}（仅 APP_ENV=development 可见）")
                                        else:
                                            st.success("验证码已发送至邮箱，请注意查收。")
                                    except Exception as exc:
                                        st.error(
                                            public_auth_exception_message(
                                                exc, stage="email_code_send"
                                            )
                                        )
                            code = st.text_input("邮箱验证码", key=f"register_{target_type}_code", placeholder="输入收到的验证码")
                        else:
                            target_value = st.text_input(target_label, key=f"register_{target_type}_target", placeholder=target_placeholder)
                            send_label = "发送验证码" if target_type == "email" else "发送短信验证码"
                            if st.button(send_label, key=f"register_send_{target_type}", use_container_width=True):
                                try:
                                    result = platform.send_register_code(target_type, target_value)
                                    if result.get("development_code"):
                                        st.info(f"开发环境验证码：{result['development_code']}（仅 APP_ENV=development 可见）")
                                    else:
                                        st.success("验证码已发送至邮箱，请注意查收。" if target_type == "email" else "短信验证码已发送，请注意查收。")
                                except Exception as exc:
                                    st.error(
                                        public_auth_exception_message(
                                            exc,
                                            stage="phone_registration_code_send",
                                        )
                                    )
                            code = st.text_input("邮箱验证码" if target_type == "email" else "验证码", key=f"register_{target_type}_code", placeholder="输入收到的验证码")
                        st.button(
                            "验证并创建账号",
                            key="register_verify_create_btn",
                            type="primary",
                            use_container_width=True,
                            on_click=register_verify_callback,
                            args=(target_type,),
                        )
                        if st.session_state.get("registration_error"):
                            st.error(st.session_state["registration_error"])
                    else:
                        st.markdown(
                            f"""
<div class="auth-step-title">完善账号信息</div>
<div class="auth-account-id">您的启研账号：<strong>{pending_user['account_id'].upper()}</strong></div>
<div class="auth-step-copy">该账号可用于后续登录，请妥善保存。</div>
                            """,
                            unsafe_allow_html=True,
                        )
                        username = st.text_input("用户名 / 昵称", key="register_profile_username", placeholder="设置用户名或昵称")
                        register_password = st.text_input("设置密码", type="password", key="register_profile_password", placeholder="至少 8 位")
                        confirm_password = st.text_input("确认密码", type="password", key="register_profile_confirm", placeholder="再次输入密码")
                        st.button(
                            "完成注册",
                            key="register_complete_btn",
                            type="primary",
                            use_container_width=True,
                            on_click=register_complete_callback,
                        )
                        if st.session_state.get("registration_error"):
                            st.error(st.session_state["registration_error"])
                render_auth_card_footer("首次使用请先注册并完成邮箱验证。注册成功后，系统会生成专属启研账号，可用于后续登录。")
    st.stop()

def current_user():
    return st.session_state.get("user") or st.session_state.get("authenticated_user") or {}


def current_task_id():
    return st.session_state.get("active_platform_task_id")


def metric_summary_from_row(row, prefix=None):
    row = row or {}
    keys = ["Accuracy", "ACC", "ROC-AUC", "AUC", "F1", "Sensitivity", "Specificity", "test_auc", "test_ACC", "test_F1"]
    if prefix:
        keys = [f"{prefix}_{key}" for key in ["auc", "acc", "f1", "sen", "spe"]] + keys
    return {key: row.get(key) for key in keys if key in row and pd.notna(row.get(key))}


def save_best_model_if_requested():
    if not st.session_state.get("auto_save_trained_model", True):
        return None
    user = current_user()
    user_id = user.get("id")
    task_id = current_task_id()
    model_name = st.session_state.get("best_model_name")
    pipeline = st.session_state.get("best_model")
    feature_columns = st.session_state.get("feature_columns") or st.session_state.get("final_model_features") or []
    if not (user_id and pipeline is not None and model_name and feature_columns):
        return None
    artifacts = (st.session_state.get("training_artifacts") or {}).get(model_name, {})
    metrics = artifacts.get("metrics") or st.session_state.get("best_model_result") or {}
    label_mapping = original_binary_label_map()
    class_names = [label_mapping.get(0, "0"), label_mapping.get(1, "1")] if label_mapping else []
    saved = model_service.save_trained_model(
        user_id=user_id,
        task_id=task_id,
        pipeline=pipeline,
        model_name=model_name,
        model_type=model_name,
        feature_columns=list(feature_columns),
        target_column=st.session_state.get("original_target_column") or st.session_state.get("target_column"),
        positive_label=st.session_state.get("positive_class") or st.session_state.get("omics_lasso_positive_class"),
        class_names=class_names,
        label_mapping=label_mapping,
        preprocessing_summary=st.session_state.get("preprocessing_summary"),
        train_metrics=metric_summary_from_row(metrics, "train"),
        test_metrics=metric_summary_from_row(metrics, "test"),
        original_filename=st.session_state.get("uploaded_filename"),
        selected_sheet_name=st.session_state.get("selected_sheet_name"),
        task_name=task_mode_label(),
        note="训练完成后自动保存，可用于后续外部验证。",
    )
    st.session_state["saved_model_id"] = saved["model_id"]
    if task_id:
        try:
            platform.update_task(
                task_id,
                user_id,
                saved_model_id=saved["model_id"],
                event_type="训练模型已保存",
                message="训练模型已保存，可用于后续外部验证。",
            )
        except Exception:
            pass
    return saved


def task_mode_label():
    mode = st.session_state.get("task_mode", "quick")
    return {"quick": "快速建模", "standard": "标准建模"}.get(mode, TASK_MODES.get(mode, {}).get("name", mode))


def target_labels_summary(df, target_col):
    if df is None or not target_col or target_col not in df.columns:
        return None
    counts = df[target_col].dropna().astype(str).value_counts().head(20)
    return "；".join(f"{label}: {int(count)}" for label, count in counts.items())


def ensure_platform_task(target_col=None, features=None, models=None):
    task_id = current_task_id()
    if task_id:
        return task_id
    user = current_user()
    df = st.session_state.get("raw_df")
    task_id = platform.create_task(
        user["id"],
        task_name=f"{task_mode_label()} - {st.session_state.get('uploaded_filename') or '未命名数据'}",
        task_type=task_mode_label(),
        original_filename=st.session_state.get("uploaded_filename"),
        safe_storage_filename=st.session_state.get("safe_storage_filename"),
        selected_sheet_name=st.session_state.get("selected_sheet_name"),
        target_column=target_col,
        target_labels_summary=target_labels_summary(df, target_col),
        feature_count=len(features or []),
        model_candidates=models or [],
    )
    st.session_state["active_platform_task_id"] = task_id
    return task_id


def task_stage(event_type, message, progress, status=None, **values):
    task_id = current_task_id()
    user = current_user()
    if task_id and user:
        platform.update_task(task_id, user["id"], status=status, progress=progress,
                             event_type=event_type, message=message, **values)


def record_feature_use(feature_name, action_name, page_name=None, metadata=None):
    user = current_user()
    if user:
        platform.log_feature_use(user["id"], feature_name, page_name or st.session_state.get("page_mode"),
                                 action_name, current_task_id(), metadata)


def render_new_user_guide():
    return render_guide_page(navigate_to)


def render_task_history():
    user_id = current_user().get("id")
    try:
        return render_task_history_page(
            current_user_func=current_user,
            list_tasks_func=platform.list_tasks,
            list_task_events_func=lambda task_id: platform.list_task_events_for_user(task_id, user_id),
            render_dataframe_func=render_dataframe,
        )
    except Exception:
        st.error(
            safe_app_error_message(
                scenario="user_operation", stage="task_history", user_id=user_id
            )
        )


def render_active_task_status():
    started_at = time.perf_counter()
    try:
        task_id = current_task_id()
        if not task_id or not current_user():
            return
        task = _perf_call(
            "active_task_dock.query",
            platform.get_task_for_user,
            task_id,
            current_user()["id"],
        )
        if not task:
            return
        status_text = {"pending": "待运行", "running": "运行中", "succeeded": "已完成",
                       "failed": "失败", "cancelled": "已取消"}.get(task["status"], task["status"])
        st.markdown(f"**任务 #{task_id}：{status_text}**　进度 {task.get('progress', 0)}%")
        st.progress(int(task.get("progress", 0)) / 100)
        events = _perf_call(
            "task_events.query",
            platform.list_task_events_for_user,
            task_id,
            current_user()["id"],
        )
        if events:
            safe_events = [
                {
                    **event,
                    "message": error_service.public_task_event_message(
                        event.get("event_type"), event.get("message")
                    ),
                }
                for event in events
            ]
            latest = safe_events[-1]
            st.caption(f"当前阶段：{latest['event_type']} | {latest.get('message') or ''}")
            with st.expander("查看阶段耗时", expanded=False):
                event_df = pd.DataFrame(safe_events)
                timestamps = pd.to_datetime(event_df["created_at"], errors="coerce")
                event_df["阶段耗时（秒）"] = timestamps.diff().dt.total_seconds().fillna(0).round(2)
                render_dataframe(event_df[["event_type", "message", "progress", "created_at", "阶段耗时（秒）"]],
                                 key=f"active_task_events_{task_id}", height=240, hide_index=True)
    finally:
        _perf_debug("active_task_dock.total", started_at)


def render_active_task_dock():
    task_id = current_task_id()
    job = get_active_quick_training_job()
    if not job or job.get("status") not in {"queued", "running"}:
        return

    task = None
    user = current_user()
    if task_id and user:
        task = platform.get_task_for_user(task_id, user["id"])
    if job.get("status") == "queued":
        status_label = "快速建模任务正在等待执行"
        status_message = "当前阶段：等待 Worker 处理"
    else:
        status_label = "快速建模任务正在执行"
        status_message = f"当前阶段：{job.get('error_message') or '后台任务正在训练'}"
    task_name = (task or {}).get("task_name") or status_label

    try:
        dock = st.container(border=True, key="qiyan_workflow_task_dock")
    except TypeError:
        dock = st.container()
    with dock:
        name_col, stage_col, action_col = st.columns([3, 5, 2], vertical_alignment="center")
        with name_col:
            st.markdown(f"● **{task_name}**")
        with stage_col:
            st.markdown(f"**{status_label}** · {status_message}")
        with action_col:
            st.button(
                "继续任务",
                key="active_task_dock_continue",
                use_container_width=True,
                on_click=quick_continue_task_callback,
            )


def render_feedback_page():
    return render_feedback_page_ui(
        current_user_func=current_user,
        current_task_id_func=current_task_id,
        submit_feedback_func=platform.submit_feedback,
        record_feature_use_func=record_feature_use,
        safe_error_message_func=lambda stage: safe_app_error_message(
            scenario="user_operation", stage=stage
        ),
        log_warning_func=logger.warning,
    )


def safe_admin_error_message(*, stage, task_id=None, job_id=None, workflow_run_id=None):
    """Return one safe admin error and log the active exception once."""
    error_id = error_service.new_error_id()
    admin_user = current_user() or {}
    error_service.log_admin_exception(
        logger,
        error_id=error_id,
        admin_user_id=admin_user.get("id"),
        stage=stage,
        task_id=task_id,
        job_id=job_id,
        workflow_run_id=workflow_run_id,
    )
    return error_service.safe_admin_operation_message(error_id=error_id)


PUBLIC_JOB_METRIC_FIELDS = (
    "ACC",
    "Accuracy",
    "AUC",
    "ROC-AUC",
    "F1",
    "F1-score",
    "Precision",
    "Recall",
    "Sen",
    "Spe",
    "R2",
    "MAE",
    "RMSE",
    "test_acc",
    "test_auc",
)


def public_job_result_summary(payload, *, job=None):
    """Return a controlled successful-job summary without storage references."""
    payload = payload or {}
    job = job or {}
    fields = (
        "job_id",
        "task_type",
        "mode",
        "status",
        "best_model_name",
        "model_count",
        "model_id",
        "training_job_id",
        "feature_order_enforced",
    )
    summary = {
        key: payload.get(key, job.get(key))
        for key in fields
        if payload.get(key, job.get(key)) is not None
    }
    metrics = payload.get("metrics")
    if isinstance(metrics, dict):
        safe_metrics = {
            key: metrics.get(key)
            for key in PUBLIC_JOB_METRIC_FIELDS
            if isinstance(metrics.get(key), (int, float, bool))
        }
        if safe_metrics:
            summary["metrics"] = safe_metrics
    return summary


def public_failure_dataframe(frame):
    """Hide raw historical exceptions in user-visible model diagnostics."""
    safe_frame = frame.copy()
    if "error" in safe_frame.columns:
        has_error = safe_frame["error"].notna() & safe_frame["error"].astype(str).ne("")
        safe_frame.loc[has_error, "error"] = "处理失败，详细信息已隐藏。"
    return safe_frame


def public_training_log(lines):
    """Hide exception suffixes from historical failed-model log lines."""
    safe_lines = []
    for line in lines or []:
        text = str(line)
        if text.startswith("失败:"):
            prefix, separator, _detail = text.partition(" - ")
            text = f"{prefix} - 失败详情已隐藏。" if separator else "失败详情已隐藏。"
        safe_lines.append(text)
    return safe_lines


def admin_task_rows(tasks):
    """Return the administrator task diagnostic whitelist."""
    rows = []
    for task in tasks or []:
        row = {
            "task_id": task.get("id"),
            "user_id": task.get("user_id"),
            "status": task.get("status"),
            "progress": task.get("progress"),
            "created_at": task.get("created_at"),
            "started_at": task.get("started_at"),
            "finished_at": task.get("finished_at"),
        }
        if task.get("status") == "failed":
            row.update(
                error_service.public_admin_error_details(
                    task.get("error_message"),
                    scenario="sync_task",
                    task_id=task.get("id"),
                    user_id=task.get("user_id"),
                    status=task.get("status"),
                    progress=task.get("progress"),
                    created_at=task.get("created_at"),
                    started_at=task.get("started_at"),
                    finished_at=task.get("finished_at"),
                )
            )
        rows.append(row)
    return rows


def admin_user_rows(users):
    """Return only fields required by administrator user-list workflows."""
    fields = (
        "id",
        "account_id",
        "username",
        "role",
        "is_active",
        "task_count",
        "created_at",
        "updated_at",
        "last_login_at",
    )
    return [{key: user.get(key) for key in fields} for user in users or []]


def admin_job_rows(jobs):
    """Return the administrator async-job diagnostic whitelist."""
    rows = []
    for job in jobs or []:
        row = {
            "job_id": job.get("job_id"),
            "user_id": job.get("user_id"),
            "status": job.get("status"),
            "progress": job.get("progress"),
            "created_at": job.get("created_at"),
            "started_at": job.get("started_at"),
            "finished_at": job.get("finished_at"),
        }
        if job.get("status") == "failed":
            row.update(
                error_service.public_admin_error_details(
                    job.get("error_message"),
                    scenario="async_job",
                    stage=error_service.job_error_stage(job.get("task_type")),
                    job_id=job.get("job_id"),
                    user_id=job.get("user_id"),
                    status=job.get("status"),
                    progress=job.get("progress"),
                    created_at=job.get("created_at"),
                    started_at=job.get("started_at"),
                    finished_at=job.get("finished_at"),
                )
            )
        rows.append(row)
    return rows


def admin_event_rows(events, *, failures_only=True):
    """Sanitize controlled failure events and preserve normal progress messages."""
    rows = []
    for event in events or []:
        is_failure = error_service.is_sync_failure_event_type(event.get("event_type"))
        if failures_only and not is_failure:
            continue
        row = {
            "event_id": event.get("id"),
            "task_id": event.get("task_id"),
            "user_id": event.get("user_id"),
            "event_type": event.get("event_type"),
            "progress": event.get("progress"),
            "created_at": event.get("created_at"),
        }
        if is_failure:
            row.update(
                error_service.public_admin_error_details(
                    event.get("message"),
                    scenario="sync_stage",
                    task_id=event.get("task_id"),
                    user_id=event.get("user_id"),
                    progress=event.get("progress"),
                    created_at=event.get("created_at"),
                )
            )
        else:
            row["message"] = event.get("message")
        rows.append(row)
    return rows


def admin_model_rows(models):
    """Remove artifact paths and model-input metadata from the administrator table."""
    fields = (
        "id",
        "model_id",
        "user_id",
        "task_id",
        "training_job_id",
        "model_name",
        "model_type",
        "algorithm_name",
        "training_time_seconds",
        "created_at",
        "updated_at",
        "is_active",
    )
    return [{key: model.get(key) for key in fields} for model in models or []]


def admin_usage_rows(logs):
    """Exclude free-form metadata and account names from administrator diagnostics."""
    fields = ("id", "user_id", "task_id", "feature_name", "page_name", "action_name", "created_at")
    return [{key: row.get(key) for key in fields} for row in logs or []]


def admin_feedback_rows(feedback):
    """Return only fields required by administrator feedback workflows."""
    fields = (
        "id",
        "user_id",
        "username",
        "task_id",
        "feedback_type",
        "content",
        "contact",
        "current_page",
        "status",
        "created_at",
        "admin_note",
    )
    return [{key: row.get(key) for key in fields} for row in feedback or []]


def render_admin_rows(*, loader, stage, key, height, transform=lambda rows: rows):
    """Load and render one administrator table behind a single safe boundary."""
    try:
        rows = loader()
        transformed_rows = transform(rows)
        render_dataframe(
            pd.DataFrame(transformed_rows), key=key, height=height, hide_index=True
        )
        return transformed_rows
    except Exception:
        st.error(safe_admin_error_message(stage=stage))
        return []


def update_admin_feedback_callback():
    selected = st.session_state.get("admin_feedback_row") or {}
    st.session_state.pop("admin_feedback_error", None)
    st.session_state.pop("admin_feedback_message", None)
    status = st.session_state.get("admin_feedback_status")
    if status not in platform.FEEDBACK_STATUS_VALUES:
        st.session_state["admin_feedback_error"] = "反馈状态无效。"
        return
    try:
        platform.update_feedback(
            selected.get("id"),
            status,
            st.session_state.get("admin_feedback_note", ""),
        )
        st.session_state["admin_feedback_message"] = "反馈状态已更新。"
    except Exception:
        st.session_state["admin_feedback_error"] = safe_admin_error_message(
            stage="admin_feedback_update", task_id=selected.get("task_id")
        )


def render_admin_page():
    if current_user().get("role") != "admin":
        st.error("无权限访问。")
        return
    st.markdown("## 后台管理")
    users_tab, tasks_tab, models_tab, events_tab, usage_tab, feedback_tab = st.tabs(
        ["用户列表", "任务状态", "保存模型", "任务错误日志", "功能使用日志", "反馈列表"]
    )
    with users_tab:
        users = render_admin_rows(
            loader=platform.list_users,
            stage="admin_users_query",
            key="admin_users",
            height=330,
            transform=admin_user_rows,
        )
        if users:
            selected_user = st.selectbox("用户详情", users, format_func=lambda row: f"#{row['id']} {row['username']}", key="admin_selected_user")
            st.json(selected_user)
            render_admin_rows(
                loader=lambda: platform.list_tasks(selected_user["id"]),
                stage="admin_user_tasks_query",
                key="admin_user_tasks",
                height=240,
                transform=admin_task_rows,
            )
    with tasks_tab:
        st.markdown("### 异步 Job")
        render_admin_rows(
            loader=cloud_jobs.list_jobs_internal,
            stage="admin_jobs_query",
            key="admin_jobs",
            height=300,
            transform=admin_job_rows,
        )
        st.markdown("### 同步任务")
        render_admin_rows(
            loader=lambda: platform.list_tasks(is_admin=True),
            stage="admin_tasks_query",
            key="admin_tasks",
            height=400,
            transform=admin_task_rows,
        )
    with models_tab:
        render_admin_rows(
            loader=lambda: model_service.list_models(is_admin=True),
            stage="admin_models_query",
            key="admin_trained_models",
            height=360,
            transform=admin_model_rows,
        )
    with events_tab:
        render_admin_rows(
            loader=platform.list_task_events,
            stage="admin_events_query",
            key="admin_errors",
            height=350,
            transform=admin_event_rows,
        )
    with usage_tab:
        render_admin_rows(
            loader=platform.list_usage_logs,
            stage="admin_usage_query",
            key="admin_usage",
            height=360,
            transform=admin_usage_rows,
        )
    with feedback_tab:
        feedback_rows = render_admin_rows(
            loader=platform.list_feedback,
            stage="admin_feedback_query",
            key="admin_feedback",
            height=330,
            transform=admin_feedback_rows,
        )
        if feedback_rows:
            selected = st.selectbox("选择反馈", feedback_rows, format_func=lambda row: f"#{row['id']} {row['username']} - {row['status']}", key="admin_feedback_row")
            new_status = st.selectbox("处理状态", ["未读", "已读", "已处理"], index=["未读", "已读", "已处理"].index(selected["status"]), key="admin_feedback_status")
            note = st.text_area("管理员备注", value=selected.get("admin_note") or "", key="admin_feedback_note")
            st.button(
                "更新反馈状态",
                key="admin_update_feedback",
                on_click=update_admin_feedback_callback,
            )
            if st.session_state.get("admin_feedback_message"):
                st.success(st.session_state["admin_feedback_message"])
            if st.session_state.get("admin_feedback_error"):
                st.error(st.session_state["admin_feedback_error"])


def open_saved_model_external_validation(model_id):
    st.session_state["current_step_idx"] = next((idx for idx, step in enumerate(active_steps()) if step["id"] == "external"), st.session_state.get("current_step_idx", 0))
    st.session_state["external_model_source"] = "使用已保存模型进行外部验证"
    st.session_state["selected_saved_model_id"] = model_id
    navigate_to("modeling")


def render_model_library_page():
    try:
        return render_model_library_page_ui(
            current_user_func=current_user,
            list_models_func=model_service.list_models,
            deactivate_model_func=model_service.deactivate_model,
            render_dataframe_func=render_dataframe,
            open_external_validation_func=open_saved_model_external_validation,
        )
    except Exception:
        st.error(
            safe_app_error_message(
                scenario="user_operation", stage="model_library"
            )
        )



SIDEBAR_NAV_ITEMS = [
    ("workbench", "建模工作台", "home"),
    ("tasks", "我的任务历史", "history"),
    ("models", "我的模型库", "layers"),
    ("guide", "新手上手指引", "book"),
    ("feedback", "反馈留言", "message"),
    ("admin", "后台管理", "shield"),
]

SIDEBAR_VIEW_LABELS = {item_id: label for item_id, label, _ in SIDEBAR_NAV_ITEMS}
SIDEBAR_LABEL_IDS = {label: item_id for item_id, label, _ in SIDEBAR_NAV_ITEMS}
SIDEBAR_VIEW_TO_CURRENT = {
    "workbench": "dashboard",
    "tasks": "history",
    "models": "models",
    "guide": "guide",
    "feedback": "feedback",
    "admin": "admin",
}
CURRENT_VIEW_TO_SIDEBAR = {view: item_id for item_id, view in SIDEBAR_VIEW_TO_CURRENT.items()}
CURRENT_VIEW_TO_SIDEBAR["modeling"] = "workbench"

SIDEBAR_ICONS = {
    "home": '<svg viewBox="0 0 24 24"><path d="m3 11 9-8 9 8"/><path d="M5 10v10h14V10"/><path d="M10 20v-6h4v6"/></svg>',
    "history": '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 7v6l4 2"/></svg>',
    "layers": '<svg viewBox="0 0 24 24"><path d="m12 3 9 5-9 5-9-5z"/><path d="m3 12 9 5 9-5"/><path d="m3 16 9 5 9-5"/></svg>',
    "book": '<svg viewBox="0 0 24 24"><path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H20v16H7a3 3 0 0 0-3 3z"/><path d="M4 5.5V22"/><path d="M8 7h8"/></svg>',
    "message": '<svg viewBox="0 0 24 24"><path d="M21 11.5a8 8 0 0 1-8 8H7l-4 2 1.4-4.2A8 8 0 1 1 21 11.5z"/><path d="M8 12h.01M12 12h.01M16 12h.01"/></svg>',
    "shield": '<svg viewBox="0 0 24 24"><path d="M12 3 20 6v6c0 4.5-3 7.5-8 9-5-1.5-8-4.5-8-9V6z"/><path d="M12 8v5"/><path d="M12 16h.01"/></svg>',
    "leaf": '<svg viewBox="0 0 24 24"><path d="M20 4c-7 0-12 4-12 11 0 3 2 5 5 5 7 0 9-8 7-16Z"/><path d="M4 20c3-6 7-9 13-11"/></svg>',
}


def get_platform_view_from_query():
    return None


def render_sidebar_item(item_id, label, icon_name, active_id):
    active_class = " qiyan-sidebar-item-active" if item_id == active_id else ""
    return (
        f'<span class="qiyan-sidebar-item{active_class}">'
        f'{SIDEBAR_ICONS[icon_name]}<span>{label}</span></span>'
    )


def render_sidebar(user, active_id, *, include_logout=True, use_sidebar_context=True):
    role_label = "管理员" if user.get("role") == "admin" else "普通用户"
    username = html.escape(str(user.get("username") or user.get("account_id") or "用户"))
    avatar_uri = image_data_uri(str(MASCOT_PATH))
    avatar_html = f'<img class="qiyan-sidebar-avatar" src="{avatar_uri}" alt="QiYan mascot" />' if avatar_uri else ""
    sidebar_context = st.sidebar if use_sidebar_context else contextlib.nullcontext()
    with sidebar_context:
        st.markdown(
            f"""
<style>
div[class*="st-key-sidebar_nav_"] {{
    height:0 !important; margin:0 !important; padding:0 !important; overflow:visible !important;
}}
div[class*="st-key-sidebar_nav_"] div.stButton {{
    height:0 !important; margin:0 !important; padding:0 !important;
}}
div[class*="st-key-sidebar_nav_"] div.stButton > button {{
    min-height:58px !important; height:58px !important; width:100% !important;
    margin-top:-58px !important; padding:0 !important; opacity:0 !important;
    border:0 !important; background:transparent !important; box-shadow:none !important;
    cursor:pointer !important;
}}
</style>
<div class="qiyan-sidebar-marker"></div>
<div class="qiyan-sidebar-user">
  {avatar_html}
  <div class="qiyan-sidebar-user-copy">
    <div class="qiyan-sidebar-name">{username}</div>
    <div class="qiyan-sidebar-role">角色：{role_label}</div>
  </div>
  <div class="qiyan-sidebar-arrow">⌄</div>
</div>
            """,
            unsafe_allow_html=True,
        )
        for item_id, label, icon_name in SIDEBAR_NAV_ITEMS:
            if item_id == "admin" and user.get("role") != "admin":
                continue
            st.markdown(render_sidebar_item(item_id, label, icon_name, active_id), unsafe_allow_html=True)
            st.button(
                label,
                key=f"sidebar_nav_{item_id}",
                use_container_width=True,
                on_click=navigate_to,
                args=(SIDEBAR_VIEW_TO_CURRENT[item_id],),
            )
        if include_logout:
            render_logout_control()


def render_logout_control():
    st.button(
        "退出登录",
        key="logout_btn",
        use_container_width=True,
        on_click=logout_callback,
    )


def render_platform_sidebar(*, include_logout=True, use_sidebar_context=True):
    user = current_user()
    current_view = st.session_state.get("current_view", "dashboard")
    active_id = CURRENT_VIEW_TO_SIDEBAR.get(current_view, "workbench")
    st.session_state["platform_view"] = SIDEBAR_VIEW_LABELS.get(active_id, "建模工作台")
    _workflow_debug("BEFORE_RENDER_SIDEBAR", route=current_view, active_id=active_id)
    _perf_call(
        "render_sidebar",
        render_sidebar,
        user,
        active_id,
        include_logout=include_logout,
        use_sidebar_context=use_sidebar_context,
    )
    _workflow_debug("AFTER_RENDER_SIDEBAR", route=current_view, active_id=active_id)
    return current_view


def render_platform_content(current_view=None):
    current_view = current_view or st.session_state.get("current_view", "dashboard")
    _workflow_debug("PLATFORM_CONTENT_START", route=current_view)
    return _render_platform_content_routes(current_view)


def render_platform_navigation():
    _workflow_debug("PLATFORM_NAV_START")
    current_view = render_platform_sidebar()
    return render_platform_content(current_view)


def _render_platform_content_routes(current_view):
    if current_view == "history":
        render_task_history()
        _workflow_debug("PLATFORM_NAV_END", route=current_view, handled=True)
        return True
    if current_view == "models":
        render_model_library_page()
        _workflow_debug("PLATFORM_NAV_END", route=current_view, handled=True)
        return True
    if current_view == "guide":
        render_new_user_guide()
        _workflow_debug("PLATFORM_NAV_END", route=current_view, handled=True)
        return True
    if current_view == "feedback":
        render_feedback_page()
        _workflow_debug("PLATFORM_NAV_END", route=current_view, handled=True)
        return True
    if current_view == "admin":
        render_admin_page()
        _workflow_debug("PLATFORM_NAV_END", route=current_view, handled=True)
        return True
    _workflow_debug("PLATFORM_NAV_END", route=current_view, handled=False)
    return False


def inject_css():
    inject_qiyan_styles()


def preload_global_static_assets():
    st.markdown(
        f'<link rel="preload" as="image" href="{DASHBOARD_HERO_STATIC_URL}" '
        'type="image/png" fetchpriority="high">',
        unsafe_allow_html=True,
    )


def init_session_state():
    defaults = {
        "authenticated": False,
        "current_view": "dashboard",
        "page_mode": "home",
        "uploaded_filename": None,
        "safe_storage_filename": None,
        "selected_sheet_name": None,
        "source_encoding": None,
        "active_platform_task_id": None,
        "active_training_job_id": None,
        "workflow_run_id": None,
        "quick_execution_path": None,
        "quick_auto_preprocessing_config": None,
        "quick_auto_show_results": False,
        "quick_job_details_expanded": False,
        "quick_job_refresh_count": 0,
        "quick_job_action_message": None,
        "quick_worker_error": None,
        "last_training_signature": None,
        "external_event_recorded": False,
        "uploaded_files_data": [],
        "task_mode": "quick",
        "task_locked": False,
        "raw_df": None,
        "current_df": None,
        "working_df": None,
        "clean_df": None,
        "missing_summary": None,
        "preprocessing_applied": False,
        "preprocessing_summary": None,
        "data_source_label": "未上传",
        "data_source_status": "not_uploaded",
        "original_uploaded_df": None,
        "pre_transpose_df": None,
        "transpose_applied": False,
        "transpose_config": None,
        "column_cleaning_report": None,
        "numeric_columns": [],
        "categorical_columns": [],
        "feature_candidates": [],
        "confirmed_feature_pool": [],
        "confirmed_feature_excluded_summary": None,
        "final_model_features": [],
        "feature_flow_issues": [],
        "candidate_features": [],
        "candidate_feature_set": [],
        "candidate_feature_excluded_df": None,
        "candidate_univariate_df": None,
        "candidate_source": None,
        "candidate_feature_ready": False,
        "standard_modeling_result": None,
        "standard_split": None,
        "standard_optional_model_messages": [],
        "recommendation_strategy": "敏感度优先",
        "feature_selection_result": None,
        "final_feature_selection": None,
        "target_candidates": [],
        "medical_context": {},
        "variable_role_df": None,
        "trained_models": {},
        "best_model": None,
        "best_model_name": None,
        "model_metrics": None,
        "metrics": None,
        "result_df": None,
        "confusion_matrix_df": None,
        "feature_importance_df": None,
        "selected_features": [],
        "target_column": None,
        "feature_columns": [],
        "selected_best_model_name": None,
        "selected_best_model": None,
        "best_model_selection_metric": None,
        "best_model_selection_reason": None,
        "best_model_result": None,
        "train_config": {},
        "cv_summary_df": None,
        "cv_result_df": None,
        "compare_result_df": None,
        "model_results": None,
        "best_model_info": None,
        "dataset_info": None,
        "task_info": None,
        "figures_dict": {},
        "clinical_metrics": None,
        "threshold_table": None,
        "selected_threshold": None,
        "selected_threshold_source": None,
        "applied_threshold": None,
        "applied_threshold_source": None,
        "final_threshold": None,
        "final_threshold_strategy": None,
        "threshold_metrics": None,
        "threshold_confusion_matrix_df": None,
        "threshold_comparison_df": None,
        "threshold_compare_table": None,
        "sample_risk": None,
        "has_results": False,
        "training_completed": False,
        "training_log": [],
        "failed_models": [],
        "current_task_type": None,
        "last_config": None,
        "training_time": 0,
        "auto_save_trained_model": True,
        "saved_model_id": None,
        "topk_retrain_result": None,
        "topk_compare_df": None,
        "topk_search_result_df": None,
        "topk_delta_df": None,
        "topk_best_summary": None,
        "final_feature_columns": [],
        "final_model_name": None,
        "final_model": None,
        "final_topk": None,
        "final_selection_reason": None,
        "external_predictions_df": None,
        "external_metrics": None,
        "external_confusion_matrix_df": None,
        "external_labeled_result_df": None,
        "external_distribution_df": None,
        "external_validation_choice": "暂不使用，仅基于当前训练/测试数据生成报告",
        "external_validation_result": None,
        "result_view_split": "自动推荐",
        "excel_report_path": None,
        "excel_report_meta": None,
        "word_report_path": None,
        "word_report_meta": None,
        "report_ready": False,
        "current_step_idx": 0,
        "completed_steps": set(),
        "skipped_steps": set(),
        "step_errors": {},
        "pending_train_config": {},
        "qc_numeric_columns": [],
        "qc_completed": False,
        "omics_qc_summary": None,
        "omics_config": {},
        "omics_processed_df": None,
        "omics_prefilter_df": None,
        "omics_prefilter_features": [],
        "omics_lasso_features": [],
        "omics_lasso_model": None,
        "omics_lasso_coef_df": None,
        "omics_lasso_positive_class": None,
        "omics_lasso_summary": None,
        "omics_biomarker_table": None,
        "omics_stability_df": None,
        "cm_config": {},
        "cm_target_col": None,
        "cm_positive_class": None,
        "cm_y_binary": None,
        "cm_fixed_features": [],
        "cm_candidate_clinical_features": [],
        "cm_omics_features": [],
        "cm_filtered_omics_features": [],
        "cm_preprocess_ready": False,
        "cm_model_df": None,
        "cm_fixed_model_features": [],
        "cm_lasso_features": [],
        "cm_rf_features": [],
        "cm_candidate_omics_pool": [],
        "cm_screening_df": None,
        "cm_modeling_results": None,
        "cm_feature_count_results": None,
        "cm_best_feature_count": None,
        "cm_best_features": [],
        "cm_best_model": None,
        "cm_best_model_result": None,
        "cm_best_model_name": None,
        "cm_feature_importance_df": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if st.session_state.get("task_mode") not in TASK_MODES:
        st.session_state["task_mode"] = "quick"
        st.session_state["current_step_idx"] = 0


def render_dataframe(df, key=None, height=320, hide_index=False):
    if df is None:
        st.info("暂无数据")
        return
    try:
        st.dataframe(df, use_container_width=True, height=height, hide_index=hide_index, key=key)
    except TypeError:
        st.dataframe(df, height=height, hide_index=hide_index, key=key)


def polish_plotly_figure(fig, title=None, height=420, narrow=False):
    if fig is None:
        return None
    try:
        fig.update_layout(
            template="plotly_white",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFFFF",
            font=dict(color="#1F2A37", size=13),
            title=dict(text=title or getattr(fig.layout.title, "text", None), font=dict(size=16, color="#1F2A37"), x=0.02),
            margin=dict(l=62, r=36, t=58, b=62),
            height=height,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        fig.update_xaxes(gridcolor="rgba(102,112,133,0.16)", zerolinecolor="rgba(102,112,133,0.22)")
        fig.update_yaxes(gridcolor="rgba(102,112,133,0.16)", zerolinecolor="rgba(102,112,133,0.22)")
        for idx, trace in enumerate(fig.data):
            trace_name = getattr(trace, "name", None)
            color = color_for_trace(trace_name, idx)
            if hasattr(trace, "line") and trace.line is not None and not getattr(trace.line, "color", None):
                trace.line.color = color
            if hasattr(trace, "marker") and trace.marker is not None and not getattr(trace.marker, "color", None):
                trace.marker.color = color
            trace_label = str(trace_name or "")
            if "reference" in trace_label.lower() or "random" in trace_label.lower() or "参考线" in trace_label:
                if hasattr(trace, "line") and trace.line is not None:
                    trace.line.color = BASELINE_COLOR
                    trace.line.dash = "dash"
    except Exception:
        pass
    return fig


def render_plotly_chart_card(fig, title, description, key, note=None, narrow=False, height=420):
    if fig is None:
        return
    container = st.container(border=True)
    with container:
        st.markdown(f'<div class="chart-card-title">{title}</div>', unsafe_allow_html=True)
        if description:
            st.markdown(f'<div class="chart-card-copy">{description}</div>', unsafe_allow_html=True)
        fig = polish_plotly_figure(fig, title=title, height=height, narrow=narrow)
        if narrow:
            left, center, right = st.columns([0.16, 0.68, 0.16])
            with center:
                st.plotly_chart(fig, use_container_width=True, key=key, config={"displayModeBar": False})
        else:
            st.plotly_chart(fig, use_container_width=True, key=key, config={"displayModeBar": False})
        if note:
            st.markdown(f'<div class="chart-card-note">{note}</div>', unsafe_allow_html=True)


def render_data_editor(df, key, height=360):
    try:
        return st.data_editor(df, use_container_width=True, height=height, key=key)
    except TypeError:
        return st.data_editor(df, height=height, key=key)


def safe_display_df(df):
    if df is None or len(df) == 0:
        return df
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == "object":
            out[col] = out[col].astype(str)
    return out


def refresh_dataframe_metadata(df, source_label=None):
    if df is None:
        st.session_state["numeric_columns"] = []
        st.session_state["categorical_columns"] = []
        st.session_state["feature_candidates"] = []
        st.session_state["target_candidates"] = []
        return
    numeric_columns = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = [col for col in df.columns if col not in numeric_columns]
    roles = infer_column_roles(df)
    st.session_state["numeric_columns"] = numeric_columns
    st.session_state["categorical_columns"] = categorical_columns
    st.session_state["feature_candidates"] = roles["numeric_feature_cols"] + roles["categorical_feature_cols"]
    st.session_state["target_candidates"] = roles["possible_target_cols"]
    if source_label:
        st.session_state["data_source_label"] = source_label
        if "转置" in source_label or "transposed" in source_label:
            st.session_state["data_source_status"] = "transposed_df"
        elif "合并" in source_label or "merged" in source_label:
            st.session_state["data_source_status"] = "merged_df"
        elif "缺失值" in source_label or "clean_df" in source_label:
            st.session_state["data_source_status"] = "clean_df"
        elif "原始" in source_label or "raw_df" in source_label:
            st.session_state["data_source_status"] = "raw_df"


def coerce_numeric_columns(df):
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == "object":
            converted = pd.to_numeric(out[col], errors="coerce")
            if converted.notna().sum() >= max(1, out[col].notna().sum() * 0.6):
                out[col] = converted
    return out


TARGET_KEYWORDS = [
    "label", "target", "outcome", "response", "group", "class", "status", "y",
    "result", "diagnosis", "disease", "event", "endpoint",
]
TARGET_CN_KEYWORDS = ["标签", "结局", "分组", "疗效", "有效", "是否有效", "诊断", "疾病", "是否患病", "复发", "死亡", "事件"]
ID_KEYWORDS = ["sample_id", "sampleid", "sample", "subject_id", "patient_id", "id", "编号", "样本编号", "患者编号", "受试者编号"]
BATCH_KEYWORDS = ["batch", "center", "center_id", "site", "cohort", "platform", "批次", "中心", "队列", "平台"]
LIKELY_NON_FEATURE_NAMES = TARGET_KEYWORDS + ["sample_id", "patient_id", "subject_id", "id", "标签", "结局", "分组", "样本编号", "患者编号"]


def normalized_column_name(name):
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def column_matches(name, keywords):
    raw = str(name).lower()
    compact = normalized_column_name(name)
    for key in keywords:
        key_raw = str(key).lower()
        key_compact = normalized_column_name(key)
        if len(key_compact) <= 2:
            if key_compact == compact:
                return True
            continue
        if key_raw in raw or key_compact == compact or key_compact in compact:
            return True
    return False


def is_likely_id_col(series, col_name):
    if column_matches(col_name, ID_KEYWORDS):
        return True
    non_null = pd.Series(series).dropna()
    if len(non_null) == 0:
        return False
    unique_ratio = non_null.nunique(dropna=True) / len(non_null)
    return unique_ratio > 0.95 and non_null.nunique(dropna=True) > 20 and not pd.api.types.is_numeric_dtype(non_null)


def is_likely_batch_col(col_name):
    return column_matches(col_name, BATCH_KEYWORDS)


def is_likely_target_name(col_name):
    return column_matches(col_name, TARGET_KEYWORDS + TARGET_CN_KEYWORDS)


def looks_like_continuous_feature(df, col_name):
    if df is None or col_name not in df.columns:
        return False
    series = df[col_name].dropna()
    if series.empty or not pd.api.types.is_numeric_dtype(series):
        return False
    unique_count = series.nunique(dropna=True)
    unique_ratio = unique_count / max(len(series), 1)
    return unique_count > 10 and unique_ratio > 0.3 and not is_likely_target_name(col_name) and not is_likely_id_col(series, col_name)


def infer_column_roles(df):
    if df is None:
        return {
            "all_columns": [],
            "possible_target_cols": [],
            "possible_id_cols": [],
            "possible_batch_cols": [],
            "numeric_feature_cols": [],
            "categorical_feature_cols": [],
            "likely_non_feature_cols": [],
        }
    all_columns = list(df.columns)
    possible_id_cols = [c for c in all_columns if is_likely_id_col(df[c], c)]
    possible_batch_cols = [c for c in all_columns if is_likely_batch_col(c)]
    likely_non_feature_cols = []
    possible_target_cols = []
    for col in all_columns:
        series = df[col]
        non_null = series.dropna()
        unique_count = non_null.nunique(dropna=True)
        if col in possible_id_cols or col in possible_batch_cols or is_likely_target_name(col):
            likely_non_feature_cols.append(col)
        if is_likely_target_name(col):
            possible_target_cols.append(col)
        elif 2 <= unique_count <= 10 and not is_likely_id_col(series, col) and not looks_like_continuous_feature(df, col):
            possible_target_cols.append(col)
    possible_target_cols = list(dict.fromkeys(possible_target_cols + all_columns))
    numeric_feature_cols = [
        c for c in all_columns
        if pd.api.types.is_numeric_dtype(df[c]) and c not in likely_non_feature_cols
    ]
    categorical_feature_cols = [
        c for c in all_columns
        if not pd.api.types.is_numeric_dtype(df[c]) and c not in likely_non_feature_cols
    ]
    return {
        "all_columns": all_columns,
        "possible_target_cols": possible_target_cols,
        "possible_id_cols": possible_id_cols,
        "possible_batch_cols": possible_batch_cols,
        "numeric_feature_cols": numeric_feature_cols,
        "categorical_feature_cols": categorical_feature_cols,
        "likely_non_feature_cols": list(dict.fromkeys(likely_non_feature_cols)),
    }


def suggest_default_target_col(df):
    if df is None or df.empty:
        return None
    roles = infer_column_roles(df)
    all_columns = roles["all_columns"]
    for col in all_columns:
        compact = normalized_column_name(col)
        if compact in [normalized_column_name(k) for k in TARGET_KEYWORDS]:
            return col
    for col in all_columns:
        if any(key in str(col) for key in TARGET_CN_KEYWORDS):
            return col
    for col in all_columns:
        if is_likely_target_name(col):
            return col
    for col in roles["possible_target_cols"]:
        if col in all_columns and not looks_like_continuous_feature(df, col) and not is_likely_id_col(df[col], col):
            return col
    return all_columns[0] if all_columns else None


def suggest_default_id_col(df):
    roles = infer_column_roles(df)
    return roles["possible_id_cols"][0] if roles["possible_id_cols"] else "无"


def suggest_default_batch_col(df):
    roles = infer_column_roles(df)
    return roles["possible_batch_cols"][0] if roles["possible_batch_cols"] else "无"


def target_column_profile(df, target_col):
    if df is None or not target_col or target_col not in df.columns:
        return {"kind": "未选择", "non_null": 0, "unique_count": 0, "distribution": pd.Series(dtype=int), "message": "请先选择结局变量。"}
    series = df[target_col]
    non_null = series.dropna()
    unique_count = non_null.nunique(dropna=True)
    if unique_count < 2:
        kind = "无效"
        message = "目标变量至少需要包含 2 个不同取值。"
    elif unique_count == 2:
        kind = "二分类"
        message = ""
    elif unique_count <= 10:
        kind = "多分类"
        message = "当前结局变量包含 3-10 个类别，可按多分类或 one-vs-rest 处理。"
    elif pd.api.types.is_numeric_dtype(series):
        kind = "连续型疑似"
        message = "当前选择的结局变量可能是连续型特征列，请确认是否应选择结局/分组/疗效标签列。"
    else:
        kind = "高基数字符列"
        message = "当前列类别较多，可能不适合作为二分类结局。"
    if looks_like_continuous_feature(df, target_col):
        message = "当前选择的结局变量可能是连续型特征列，请确认是否应选择结局/分组/疗效标签列。"
    return {
        "kind": kind,
        "non_null": int(non_null.shape[0]),
        "unique_count": int(unique_count),
        "distribution": series.value_counts(dropna=False).head(20),
        "message": message,
    }


def validate_target_column(df, target_col, task_type=None):
    profile = target_column_profile(df, target_col)
    if not target_col:
        return False, "请先选择结局变量。", profile
    if profile["non_null"] == 0:
        return False, "结局变量为空，无法建模。", profile
    if profile["unique_count"] < 2:
        return False, "结局变量至少需要包含 2 个不同取值。", profile
    if profile["message"]:
        return True, profile["message"], profile
    return True, "", profile


def infer_positive_class(values):
    positives = {"w0_r", "w0r", "r", "responder", "response", "有效", "是", "yes", "case", "disease", "positive", "患病", "复发", "死亡"}
    classes = pd.Series(values).dropna().unique().tolist()
    for value in classes:
        if normalized_column_name(value) in positives or str(value).strip().lower() in positives:
            return value
    if set(classes) <= {0, 1}:
        return 1
    return sorted(classes, key=lambda x: str(x))[-1] if classes else None


def encode_binary_target(y, positive_class=None):
    series = pd.Series(y)
    non_null = series.dropna()
    classes = non_null.unique().tolist()
    if len(classes) < 2:
        return None, None, "目标变量至少需要包含 2 个类别。"
    if set(classes) <= {0, 1}:
        return series.astype(float).astype("Int64"), 1, ""
    negative_tokens = {"w0_nr", "w0nr", "nr", "nonresponder", "non_responder", "无效", "否", "no", "control", "healthy", "negative", "未患病"}
    if len(classes) == 2 and positive_class is None:
        positive_class = infer_positive_class(classes)
    if positive_class is None or positive_class not in classes:
        return None, None, "请选择阳性类别用于 one-vs-rest 二分类编码。"
    encoded = (series == positive_class).astype(int)
    for value in classes:
        token = normalized_column_name(value)
        if token in negative_tokens or str(value).strip().lower() in negative_tokens:
            encoded = (series == positive_class).astype(int)
            break
    return encoded, positive_class, ""


def feature_candidates_after_exclusion(df, target_col=None, id_col=None, batch_col=None, numeric_only=False, exclude_likely_non_feature=True):
    if df is None:
        return []
    excluded = {target_col}
    if id_col and id_col != "无":
        excluded.add(id_col)
    if batch_col and batch_col != "无":
        excluded.add(batch_col)
    roles = infer_column_roles(df)
    if exclude_likely_non_feature:
        excluded.update(roles["likely_non_feature_cols"])
    excluded.discard(None)
    cols = [c for c in df.columns if c not in excluded]
    if numeric_only:
        cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    return cols


def render_variable_recognition_summary(df, target_col, id_col="无", batch_col="无", feature_cols=None):
    ok, message, profile = validate_target_column(df, target_col)
    st.markdown("### 变量识别结果")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("当前结局变量", target_col or "未选择")
    c2.metric("结局变量类型", profile["kind"])
    c3.metric("非空样本数", profile["non_null"])
    c4.metric("当前默认特征数", len(feature_cols or []))
    st.caption(f"样本 ID 列：{id_col or '无'} | 批次列：{batch_col or '无'}")
    if message:
        st.info(message)
    dist = profile.get("distribution")
    if dist is not None and len(dist) > 0:
        render_dataframe(pd.DataFrame({"取值": dist.index.astype(str), "样本数": dist.values}), key=f"target_profile_{target_col}", height=180, hide_index=True)


def prepare_classification_target(df, target_col, positive_class=None, encoded_col="__encoded_target_binary__"):
    encoded, positive, message = encode_binary_target(df[target_col], positive_class)
    if encoded is None:
        return df, target_col, positive, message
    out = df.copy()
    out[encoded_col] = encoded
    return out, encoded_col, positive, message


def original_binary_label_map():
    df = st.session_state.get("raw_df")
    target = st.session_state.get("original_target_column")
    positive = st.session_state.get("positive_class")
    if df is None or not target or target not in df.columns or positive is None:
        return {}
    labels = df[target].dropna().unique().tolist()
    if len(labels) != 2 or positive not in labels:
        return {}
    negative = next(value for value in labels if value != positive)
    return {0: str(negative), 1: str(positive)}


def restore_original_class_labels(artifact):
    label_map = original_binary_label_map()
    if not label_map or not artifact:
        return artifact
    for result_key in ["result_df", "train_result_df"]:
        result = artifact.get(result_key)
        if result is not None:
            result = result.copy()
            if "y_true" in result.columns:
                result["真实标签"] = result["y_true"].map(label_map)
            if "y_pred" in result.columns:
                result["预测标签"] = result["y_pred"].map(label_map)
            artifact[result_key] = result
    cm = artifact.get("confusion_matrix_df")
    if cm is not None and cm.shape == (2, 2):
        cm = cm.copy()
        cm.index = [f"真实_{label_map.get(idx, idx)}" for idx in range(len(cm.index))]
        cm.columns = [f"预测_{label_map.get(idx, idx)}" for idx in range(len(cm.columns))]
        artifact["confusion_matrix_df"] = cm
    return artifact


def reset_model_outputs():
    for key in [
        "clean_df", "trained_models", "best_model", "best_model_name", "model_metrics", "metrics",
        "result_df", "confusion_matrix_df", "feature_importance_df", "cv_summary_df", "cv_result_df",
        "compare_result_df", "best_model_info", "figures_dict", "clinical_metrics", "threshold_table",
        "selected_threshold", "selected_threshold_source", "applied_threshold", "applied_threshold_source",
        "final_threshold", "final_threshold_strategy", "threshold_metrics", "threshold_confusion_matrix_df",
        "threshold_comparison_df", "threshold_compare_table", "sample_risk",
        "topk_retrain_result", "topk_compare_df", "topk_search_result_df", "topk_delta_df",
        "topk_best_summary", "external_predictions_df", "external_metrics", "external_confusion_matrix_df", "external_labeled_result_df",
        "external_distribution_df", "omics_processed_df", "omics_prefilter_df", "omics_lasso_summary",
        "omics_biomarker_table", "omics_stability_df", "omics_lasso_model", "omics_lasso_coef_df",
        "candidate_feature_excluded_df", "candidate_univariate_df", "standard_modeling_result",
        "standard_split", "feature_selection_result", "final_feature_selection",
        "confirmed_feature_excluded_summary",
    ]:
        st.session_state[key] = {} if key in ["trained_models", "figures_dict"] else None
    st.session_state["final_feature_columns"] = []
    st.session_state["final_model_name"] = None
    st.session_state["final_topk"] = None
    st.session_state["omics_prefilter_features"] = []
    st.session_state["omics_lasso_features"] = []
    st.session_state["omics_lasso_positive_class"] = None
    st.session_state["has_results"] = False
    st.session_state["training_completed"] = False
    st.session_state["training_log"] = []
    st.session_state["failed_models"] = []
    st.session_state["candidate_feature_set"] = []
    st.session_state["candidate_features"] = []
    st.session_state["confirmed_feature_pool"] = []
    st.session_state["final_model_features"] = []
    st.session_state["feature_flow_issues"] = []
    st.session_state["candidate_feature_ready"] = False
    st.session_state["candidate_source"] = None
    st.session_state["standard_optional_model_messages"] = []
    st.session_state["preprocessing_applied"] = False
    st.session_state["preprocessing_summary"] = None


def current_training_dataframe():
    if st.session_state.get("clean_df") is not None and st.session_state.get("preprocessing_applied"):
        return st.session_state["clean_df"], "clean_df"
    if st.session_state.get("current_df") is not None:
        return st.session_state["current_df"], st.session_state.get("data_source_label", "current_df")
    return st.session_state.get("working_df"), "working_df"


def render_data_source_status():
    training_df, training_source = current_training_dataframe()
    if training_df is None:
        st.info("当前尚未形成可建模数据。")
        return
    st.info(f"当前训练数据来源：{training_source}，shape={training_df.shape}")


def format_shape(shape):
    return f"{shape[0]} 行 {shape[1]} 列" if shape else "未记录"


def round_numeric_df(df, digits=3):
    if df is None:
        return df
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].round(digits)
    return out


def simplify_model_metric_tables(metrics_df):
    if metrics_df is None or metrics_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    core_map = {
        "model_name": "模型",
        "Accuracy": "Accuracy",
        "Precision": "Precision",
        "Recall": "Recall/Sensitivity",
        "Sensitivity": "Recall/Sensitivity",
        "Specificity": "Specificity",
        "F1": "F1",
        "F1-score": "F1",
        "ROC-AUC": "ROC-AUC",
        "AUPRC": "AUPRC",
    }
    overfit_map = {
        "model_name": "模型",
        "train_auc": "Train AUC",
        "valid_auc": "Valid/Test AUC",
        "test_auc": "Valid/Test AUC",
        "auc_gap": "AUC Gap",
        "overfit_risk": "Overfit Risk",
        "overfit_note": "Recommendation",
    }
    sample_map = {
        "train_samples": "Train Samples",
        "test_samples": "Test Samples",
        "selected_feature_count": "Features",
        "feature_count": "Features",
        "positive_rate": "Positive Rate",
        "missing_rate": "Missing Rate",
    }

    def select_and_rename(mapping):
        cols = []
        renamed = {}
        used_labels = set()
        for src, dst in mapping.items():
            if src in metrics_df.columns and dst not in used_labels:
                cols.append(src)
                renamed[src] = dst
                used_labels.add(dst)
        return metrics_df[cols].rename(columns=renamed) if cols else pd.DataFrame()

    core = select_and_rename(core_map)
    overfit = select_and_rename(overfit_map)
    sample = select_and_rename(sample_map)
    if "Features" not in sample.columns:
        sample["Features"] = len(st.session_state.get("feature_columns") or [])
    if "Positive Rate" not in sample.columns:
        df_for_summary = st.session_state.get("clean_df") if st.session_state.get("clean_df") is not None else st.session_state.get("raw_df")
        _, _, _, positive_rate = summary_values(df_for_summary, st.session_state.get("target_column"))
        sample["Positive Rate"] = positive_rate
    if "Missing Rate" not in sample.columns:
        df_for_summary = st.session_state.get("clean_df") if st.session_state.get("clean_df") is not None else st.session_state.get("raw_df")
        _, _, missing_rate, _ = summary_values(df_for_summary, st.session_state.get("target_column"))
        sample["Missing Rate"] = missing_rate
    return round_numeric_df(core, 4), round_numeric_df(overfit, 4), round_numeric_df(sample, 4)


def render_preprocessing_status_card(summary):
    if not st.session_state.get("preprocessing_applied") or st.session_state.get("clean_df") is None or not summary:
        return
    deleted = summary.get("deleted_columns", [])
    deleted_text = ", ".join(map(str, deleted)) if deleted else "无"
    st.success(
        "缺失值处理完成\n\n"
        "当前建模数据：clean_df\n\n"
        f"处理前：{format_shape(summary.get('before_shape'))}\n\n"
        f"处理后：{format_shape(summary.get('after_shape'))}\n\n"
        f"删除列：{deleted_text}\n\n"
        f"剩余缺失值：{summary.get('remaining_missing', '未记录')}"
    )


def metrics_to_table(metrics):
    if not metrics:
        return pd.DataFrame()
    return pd.DataFrame([{"指标": key, "值": value} for key, value in metrics.items()])


def enforce_target_role(role_df, target_col):
    if role_df is None or role_df.empty or not target_col or "列名" not in role_df.columns:
        return role_df
    out = role_df.copy()
    mask = out["列名"] == target_col
    if mask.any():
        out.loc[mask, "推荐角色"] = "结局变量"
        out.loc[mask, "用户确认角色"] = "结局变量"
        out.loc[mask, "是否纳入模型"] = False
    id_mask = out["列名"].astype(str).str.lower().str.contains(r"(^id$|patient_id|sample_id|subject_id|编号|name|姓名)", regex=True, na=False)
    if id_mask.any():
        out.loc[id_mask, "用户确认角色"] = "患者 ID"
        out.loc[id_mask, "是否纳入模型"] = False
    return out


def sanitize_feature_columns(features, target_col):
    return [col for col in (features or []) if col != target_col]


def normalize_include_value(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if pd.isna(value):
        return False
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(int(value))
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y", "是", "纳入", "include", "included"}:
        return True
    if text in {"false", "0", "no", "n", "否", "排除", "不纳入", "exclude", "excluded"}:
        return False
    return False


def normalized_role_key(value):
    return str(value).strip().lower()


def leakage_warning_for_feature(column_name):
    keywords = ["response", "outcome", "result", "label", "diagnosis", "target", "status"]
    lower = str(column_name).lower()
    hits = [kw for kw in keywords if kw in lower]
    if not hits:
        return ""
    return "该变量名称可能与结局相关，请确认是否适合作为预测变量。"


def build_confirmed_feature_pool(df, target_col, role_df, excluded_cols=None):
    excluded_cols = set(excluded_cols or [])
    confirmed = []
    rows = []
    if df is None:
        return confirmed, pd.DataFrame(columns=["列名", "是否纳入", "排除原因", "泄露风险提示"])

    role_lookup = {}
    unmatched_role_cols = []
    if role_df is not None and not role_df.empty and "列名" in role_df.columns:
        df_key_to_col = {normalized_role_key(col): col for col in df.columns}
        for _, role_row in role_df.iterrows():
            role_col = role_row.get("列名")
            matched_col = role_col if role_col in df.columns else df_key_to_col.get(normalized_role_key(role_col))
            if matched_col is None:
                unmatched_role_cols.append(role_col)
                continue
            role_lookup[matched_col] = role_row

    for col in df.columns:
        include = False
        reason = ""
        if col == target_col:
            reason = "结局变量/标签列"
        elif col in excluded_cols:
            reason = "用户明确指定的 ID/姓名/编号/分组/备注列"
        elif col not in role_lookup:
            reason = "变量角色确认表中未找到该列"
        else:
            include = normalize_include_value(role_lookup[col].get("是否纳入模型"))
            if not include:
                reason = "用户在变量角色确认表中取消纳入"

        if include:
            confirmed.append(col)
        rows.append({
            "列名": col,
            "是否纳入": include,
            "排除原因": "" if include else reason,
            "泄露风险提示": leakage_warning_for_feature(col),
        })

    summary = pd.DataFrame(rows)
    if unmatched_role_cols:
        summary = pd.concat([
            summary,
            pd.DataFrame([{
                "列名": col,
                "是否纳入": False,
                "排除原因": "变量角色确认表列名无法匹配当前数据列",
                "泄露风险提示": "",
            } for col in unmatched_role_cols]),
        ], ignore_index=True)
    return list(dict.fromkeys(confirmed)), summary


def build_candidate_features(confirmed_feature_pool, source_method, screening_results=None, user_selected=None):
    confirmed_set = set(confirmed_feature_pool or [])
    if source_method == "手动选择候选特征":
        raw = list(user_selected or confirmed_feature_pool or [])
    else:
        raw = list(screening_results or [])
    candidates = [col for col in raw if col in confirmed_set]
    unmatched = [col for col in raw if col not in confirmed_set]
    return list(dict.fromkeys(candidates)), list(dict.fromkeys(unmatched))


def get_final_model_features():
    candidates = st.session_state.get("candidate_features") or st.session_state.get("candidate_feature_set") or []
    if candidates:
        return list(dict.fromkeys(candidates))
    confirmed = st.session_state.get("confirmed_feature_pool") or []
    return list(dict.fromkeys(confirmed))


def validate_feature_flow_consistency(df, target_col, confirmed_feature_pool, candidate_features, final_model_features):
    issues = []
    confirmed = list(dict.fromkeys(confirmed_feature_pool or []))
    candidates = list(dict.fromkeys(candidate_features or []))
    final_features = list(dict.fromkeys(final_model_features or []))
    df_cols = set(df.columns) if df is not None else set()

    if not final_features:
        issues.append("最终建模特征为空，请先确认变量角色和候选特征。")
    if len(final_model_features or []) != len(final_features):
        issues.append("最终建模特征中存在重复列，已阻止训练。")
    if target_col in final_features:
        issues.append("最终建模特征包含结局变量，已阻止训练。")
    missing_final = [col for col in final_features if col not in df_cols]
    if missing_final:
        issues.append(f"最终建模特征在当前数据中不存在：{missing_final}")
    final_not_confirmed = [col for col in final_features if col not in confirmed]
    if final_not_confirmed:
        issues.append(f"最终建模特征不是 confirmed_feature_pool 的子集：{final_not_confirmed}")
    candidate_not_confirmed = [col for col in candidates if col not in confirmed]
    if candidate_not_confirmed:
        issues.append(f"候选特征不是 confirmed_feature_pool 的子集：{candidate_not_confirmed}")

    missing_from_candidate = [col for col in confirmed if col not in candidates] if candidates else []
    details = pd.DataFrame({
        "用户确认纳入但未进入候选池的变量": missing_from_candidate,
        "原因": ["用户未在候选特征最终编辑器中保留，或筛选阈值未选中"] * len(missing_from_candidate),
    })
    return len(issues) == 0, issues, details


def normalize_feature_importance_df(fi, source_model=None, method=None):
    """Return a stable feature-importance schema for display, TopK, and export."""
    required_cols = ["feature", "importance", "abs_importance", "rank", "source_model", "importance_method"]
    if fi is None:
        return pd.DataFrame(columns=required_cols)
    df = pd.DataFrame(fi).copy()
    if df.empty:
        return pd.DataFrame(columns=required_cols)

    if "feature" not in df.columns:
        for candidate in ["变量", "特征", "Feature", "variable"]:
            if candidate in df.columns:
                df["feature"] = df[candidate]
                break
    if "importance" not in df.columns:
        for candidate in ["abs_importance", "coefficient", "coef", "重要性"]:
            if candidate in df.columns:
                df["importance"] = df[candidate]
                break
    if "feature" not in df.columns or "importance" not in df.columns:
        return pd.DataFrame(columns=required_cols)

    df["feature"] = df["feature"].astype(str)
    df["importance"] = pd.to_numeric(df["importance"], errors="coerce").fillna(0.0)
    df["abs_importance"] = pd.to_numeric(df.get("abs_importance", df["importance"].abs()), errors="coerce").fillna(0.0)

    resolved_model = source_model
    if not resolved_model and "source_model" in df.columns and df["source_model"].notna().any():
        resolved_model = df["source_model"].dropna().astype(str).iloc[0]
    if not resolved_model:
        resolved_model = st.session_state.get("final_model_name") or st.session_state.get("selected_best_model_name") or st.session_state.get("best_model_name") or "Unknown Model"
    if source_model:
        df["source_model"] = resolved_model
    else:
        df["source_model"] = df.get("source_model", resolved_model)
        df["source_model"] = df["source_model"].fillna(resolved_model).replace("", resolved_model)

    resolved_method = method
    if not resolved_method and "importance_method" in df.columns and df["importance_method"].notna().any():
        resolved_method = df["importance_method"].dropna().astype(str).iloc[0]
    if not resolved_method and "source" in df.columns and df["source"].notna().any():
        resolved_method = df["source"].dropna().astype(str).iloc[0]
    if not resolved_method:
        resolved_method = "model_importance"
    if method:
        df["importance_method"] = resolved_method
    else:
        df["importance_method"] = df.get("importance_method", resolved_method)
        df["importance_method"] = df["importance_method"].fillna(resolved_method).replace("", resolved_method)

    df = df.sort_values("abs_importance", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    leading = required_cols
    return df[leading + [col for col in df.columns if col not in leading]]


def build_safe_topk_candidates(n_features, preferred=(5, 10, 20, 30, 50)):
    n = int(n_features or 0)
    if n <= 0:
        return []
    if n <= 5:
        return list(range(1, n + 1))
    candidates = [int(k) for k in preferred if 1 <= int(k) <= n]
    if n not in candidates:
        candidates.append(n)
    return sorted(set(candidates))


def sync_confirmed_feature_pool_from_roles(df, target_col, role_df, excluded_cols=None):
    confirmed, summary = build_confirmed_feature_pool(df, target_col, role_df, excluded_cols)
    st.session_state["confirmed_feature_pool"] = confirmed
    st.session_state["confirmed_feature_excluded_summary"] = summary
    return confirmed, summary


def build_confusion_matrix_df(y_true, y_pred):
    y_true = pd.Series(y_true).astype(int).reset_index(drop=True)
    y_pred = pd.Series(y_pred).astype(int).reset_index(drop=True)
    labels = sorted(pd.unique(pd.concat([y_true, y_pred])))
    matrix = []
    for actual in labels:
        row = []
        for pred in labels:
            row.append(int(((y_true == actual) & (y_pred == pred)).sum()))
        matrix.append(row)
    return pd.DataFrame(matrix, index=[f"True_{x}" for x in labels], columns=[f"Pred_{x}" for x in labels])


def threshold_row(threshold, y_true, y_prob):
    y_pred = (pd.Series(y_prob).astype(float) >= float(threshold)).astype(int)
    metrics = compute_binary_clinical_metrics(y_true, y_pred, y_prob)
    return {
        "threshold": float(threshold),
        "sensitivity": metrics.get("Sensitivity"),
        "specificity": metrics.get("Specificity"),
        "PPV": metrics.get("PPV"),
        "NPV": metrics.get("NPV"),
        "F1": metrics.get("F1-score"),
        "Youden Index": metrics.get("Youden Index"),
        "TP": metrics.get("TP"),
        "TN": metrics.get("TN"),
        "FP": metrics.get("FP"),
        "FN": metrics.get("FN"),
    }


def report_threshold_selection():
    applied = st.session_state.get("final_threshold") or st.session_state.get("applied_threshold")
    if applied is None:
        return {"threshold": 0.5, "source": "用户未应用自定义阈值，默认使用 0.5"}
    result_df = st.session_state.get("result_df")
    y_prob = get_probability_from_result(result_df)
    selection = {
        "threshold": applied,
        "source": st.session_state.get("final_threshold_strategy") or st.session_state.get("applied_threshold_source"),
    }
    if result_df is not None and y_prob is not None:
        selection.update(threshold_row(applied, result_df["y_true"], y_prob))
    return selection


def report_meta(path, figure_paths=None):
    return {
        "filename": os.path.basename(path),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "chapter_count": 14,
        "figure_count": len(figure_paths or {}),
        "has_external_validation": st.session_state.get("external_metrics") is not None,
        "has_topk_search": st.session_state.get("topk_search_result_df") is not None,
    }


def create_report_output_dir(label="report"):
    user_id = current_user().get("id")
    if not user_id:
        raise ValueError("请先登录后再生成报告。")
    info = storage_service.build_job_output_dir(
        user_id=user_id, job_id=f"{label}_{uuid.uuid4().hex}"
    )
    return Path(info["local_path"])


def persist_training_dataframe_for_job(df, user_id, job_prefix="training"):
    temp_job_id = f"{job_prefix}_{uuid.uuid4().hex}"
    folder = Path(storage_service.build_job_output_dir(user_id=user_id, job_id=temp_job_id)["local_path"])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "input_df.joblib"
    joblib.dump(df, path)
    return str(path)


def ensure_workflow_run_id():
    workflow_run_id = st.session_state.get("workflow_run_id")
    if not workflow_run_id:
        workflow_run_id = str(uuid.uuid4())
        st.session_state["workflow_run_id"] = workflow_run_id
    return workflow_run_id


def quick_idempotency_key(user_id, workflow_run_id):
    return f"quick:{int(user_id)}:{workflow_run_id}"


def cleanup_unclaimed_training_input(input_path):
    path = Path(input_path)
    try:
        if path.name == "input_df.joblib" and path.parent.name.startswith("training_"):
            path.unlink(missing_ok=True)
            path.parent.rmdir()
    except OSError:
        logger.warning("Could not clean unclaimed training input: %s", path)


def create_training_job_from_session(
    df,
    selected_features,
    target_col,
    model_task_type,
    selected_model_names,
    test_size,
    mode,
    **extra_config,
):
    user = current_user()
    user_id = user.get("id")
    if not user_id:
        raise ValueError("请先登录后再提交训练任务。")
    if mode == "quick_modeling" and not quick_job_service.worker_is_ready_for_quick_job(
        st.session_state
    ):
        return None
    platform_task_id = current_task_id()
    if platform_task_id and not platform.task_belongs_to_user(platform_task_id, user_id):
        raise ValueError("任务不存在或无权访问。")
    workflow_run_id = ensure_workflow_run_id()
    idempotency_key = (
        quick_idempotency_key(user_id, workflow_run_id)
        if mode == "quick_modeling"
        else None
    )
    if idempotency_key:
        existing = cloud_jobs.get_job_by_idempotency_for_user(user_id, idempotency_key)
        if existing:
            existing["_created"] = False
            st.session_state["active_training_job_id"] = existing["job_id"]
            return existing
    input_path = persist_training_dataframe_for_job(df, user_id)
    config = {
        "mode": mode,
        "feature_columns": list(selected_features or []),
        "target_column": target_col,
        "model_task_type": model_task_type,
        "model_names": list(selected_model_names or []),
        "test_size": float(test_size),
        "auto_save_model": bool(st.session_state.get("auto_save_trained_model", True)),
        "platform_task_id": platform_task_id,
        "original_filename": st.session_state.get("uploaded_filename"),
        "selected_sheet_name": st.session_state.get("selected_sheet_name"),
        "positive_label": st.session_state.get("positive_class") or st.session_state.get("omics_lasso_positive_class"),
        "label_mapping": original_binary_label_map(),
        "preprocessing_summary": st.session_state.get("preprocessing_summary"),
        "task_name": task_mode_label(),
        "workflow_run_id": workflow_run_id,
        "feature_selection_config": {
            "selected_features": list(selected_features or []),
            "final_feature_columns": st.session_state.get("final_feature_columns") or list(selected_features or []),
            "candidate_features": st.session_state.get("candidate_features") or [],
        },
    }
    config.update(extra_config)
    job = cloud_jobs.create_training_job(
        user_id=user_id,
        input_file_path=input_path,
        config=config,
        idempotency_key=idempotency_key,
    )
    if not job.get("_created") and job.get("input_file_path") != input_path:
        cleanup_unclaimed_training_input(input_path)
    st.session_state["active_training_job_id"] = job["job_id"]
    st.session_state["training_completed"] = False
    st.session_state["has_results"] = False
    return job


def get_active_training_job():
    job_id = st.session_state.get("active_training_job_id")
    user_id = current_user().get("id")
    return cloud_jobs.get_job_for_user(job_id, user_id) if job_id and user_id else None


def get_active_quick_training_job():
    job = get_active_training_job()
    if not job:
        user_id = current_user().get("id")
        workflow_run_id = st.session_state.get("workflow_run_id")
        if user_id and workflow_run_id:
            job = cloud_jobs.get_job_by_idempotency_for_user(
                user_id, quick_idempotency_key(user_id, workflow_run_id)
            )
    if not job or (job.get("config") or {}).get("mode") != "quick_modeling":
        return None
    return job


def active_training_job_is_pending(job=None):
    resolved_job = job if job is not None else get_active_training_job()
    return bool(resolved_job and resolved_job.get("status") in {"queued", "running"})


def _load_training_job_result_into_session(job):
    user_id = current_user().get("id")
    job_id = job.get("job_id") if isinstance(job, dict) else job
    job = cloud_jobs.get_job_result_for_user(job_id, user_id) if job_id and user_id else None
    if not job:
        st.info("任务不存在或无权访问。")
        return False
    platform_task_id = (job.get("config") or {}).get("platform_task_id")
    if platform_task_id and not platform.task_belongs_to_user(platform_task_id, user_id):
        st.info("任务不存在或无权访问。")
        return False
    result_reference = job.get("result_json_path")
    if not result_reference:
        st.info("训练 job 已完成，但结果摘要文件暂未找到。")
        return False
    try:
        result_path = storage_service.resolve_storage_reference(result_reference)
    except storage_service.StorageReferenceError as exc:
        st.info(str(exc))
        return False
    summary = json.loads(Path(result_path).read_text(encoding="utf-8"))
    bundle_reference = summary.get("result_bundle_path")
    if not bundle_reference:
        st.info("训练 job 已完成，但结果 bundle 暂未找到。")
        return False
    try:
        bundle_path = storage_service.resolve_storage_reference(bundle_reference)
    except storage_service.StorageReferenceError as exc:
        st.info(str(exc))
        return False
    bundle = joblib.load(bundle_path)
    result = bundle["result"]
    config = bundle.get("config") or {}
    metrics_df = result.get("model_metrics")
    best_model_name = summary.get("best_model_name") or result.get("best_model_name")
    artifacts = result.get("artifacts") or {}
    best_artifacts = artifacts.get(best_model_name, result.get("best_artifacts", {}))
    main_fi = result.get("feature_importance_df") if result.get("feature_importance_df") is not None else best_artifacts.get("feature_importance_df")
    main_fi = normalize_feature_importance_df(main_fi, source_model=best_model_name)
    figures = {}
    if best_artifacts.get("confusion_matrix_df") is not None:
        figures["confusion_matrix"] = plot_confusion_matrix(best_artifacts["confusion_matrix_df"])
    if main_fi is not None:
        figures["feature_importance"] = plot_feature_importance(main_fi, 20)
    if config.get("mode") in {"standard", "standard_modeling", "model_comparison"}:
        figures["standard_multi_roc"] = plot_multi_model_roc(artifacts, split="test", title="多模型测试集 ROC 曲线对比")
        figures["standard_multi_cm"] = plot_multi_confusion_matrices(artifacts, title="多模型测试集混淆矩阵对比")
        figures["standard_metric_bars"] = plot_metric_bars(metrics_df, title="多模型测试集性能对比")
        st.session_state["standard_modeling_result"] = result
        st.session_state["standard_split"] = result.get("split")
    if result.get("feature_selection_result"):
        st.session_state["feature_selection_result"] = result.get("feature_selection_result")
        st.session_state["final_feature_selection"] = result.get("final_feature_selection")
        st.session_state["final_selection_reason"] = result.get("final_selection_reason")
        st.session_state["final_feature_columns"] = result.get("selected_features") or config.get("feature_columns") or []
    if result.get("topk_search_result_df") is not None:
        st.session_state["topk_search_result_df"] = result.get("topk_search_result_df")
        st.session_state["topk_best_summary"] = result.get("advanced_feature_search")
    if result.get("topk_selection"):
        st.session_state["topk_retrain_result"] = result
    if result.get("sparse_selection_df") is not None:
        st.session_state["omics_biomarker_table"] = result.get("sparse_selection_df")
        st.session_state["omics_lasso_features"] = result.get("selected_features") or []
    if result.get("cm_screening_df") is not None:
        st.session_state["cm_screening_df"] = result.get("cm_screening_df")
        st.session_state["cm_candidate_omics_pool"] = result.get("selected_features") or []
    if result.get("cm_feature_count_results") is not None:
        st.session_state["cm_feature_count_results"] = result.get("cm_feature_count_results")
    st.session_state["trained_models"] = result.get("trained_models") or {}
    st.session_state["failed_models"] = result.get("failed_models", [])
    st.session_state["model_metrics"] = metrics_df
    st.session_state["model_results"] = metrics_df
    st.session_state["training_artifacts"] = artifacts
    st.session_state["best_model"] = st.session_state["trained_models"].get(best_model_name)
    st.session_state["best_model_name"] = best_model_name
    st.session_state["selected_best_model_name"] = best_model_name
    st.session_state["selected_best_model"] = st.session_state["best_model"]
    st.session_state["best_model_result"] = summary.get("metrics") or {}
    st.session_state["metrics"] = best_artifacts.get("metrics") or summary.get("metrics")
    st.session_state["result_df"] = best_artifacts.get("result_df")
    st.session_state["confusion_matrix_df"] = best_artifacts.get("confusion_matrix_df")
    st.session_state["feature_importance_df"] = main_fi
    st.session_state["feature_columns"] = config.get("feature_columns") or []
    st.session_state["selected_features"] = config.get("feature_columns") or []
    st.session_state["train_config"] = config
    st.session_state["figures_dict"] = figures
    st.session_state["training_log"] = bundle.get("training_log") or []
    st.session_state["training_completed"] = True
    st.session_state["has_results"] = True
    st.session_state["report_ready"] = True
    st.session_state["saved_model_id"] = ((summary.get("saved_model") or {}).get("model_id"))
    st.session_state["active_training_job_id"] = job["job_id"]
    mark_step_completed("training")
    return True


def load_training_job_result_into_session(job):
    return _perf_call("result.load", _load_training_job_result_into_session, job)


def render_job_status(job_id, load_training_result=False):
    if not job_id:
        return
    user_id = current_user().get("id")
    job = cloud_jobs.get_job_for_user(job_id, user_id) if user_id else None
    if not job:
        st.info("任务不存在或无权访问。")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Job ID", job["job_id"])
    c2.metric("状态", job["status"])
    c3.metric("进度", f"{job.get('progress', 0)}%")
    st.progress(clamp_progress_value((job.get("progress") or 0) / 100))
    if job.get("error_message") and job["status"] == "running":
        st.caption(job["error_message"])
    elif job["status"] == "failed":
        st.caption(public_job_error_message(job.get("error_message")))
    if job["status"] == "queued":
        st.info("任务已入队。请启动 school_worker，页面无需保持打开。")
    elif job["status"] == "running":
        st.info("学校服务器 worker 正在执行计算。")
    elif job["status"] == "success":
        st.success("任务执行成功。")
        if job.get("result_json_path"):
            with st.expander("查看任务结果摘要", expanded=False):
                try:
                    result_path = storage_service.resolve_storage_reference(job["result_json_path"])
                    result_payload = json.loads(result_path.read_text(encoding="utf-8"))
                    st.json(public_job_result_summary(result_payload, job=job))
                except (storage_service.StorageReferenceError, OSError, ValueError, json.JSONDecodeError):
                    result_payload = {}
                    st.info("任务结果文件不可用。")
            word_path = result_payload.get("word_report_path") or job.get("report_path")
            excel_path = result_payload.get("excel_report_path")
            d1, d2 = st.columns(2)
            try:
                resolved_word = storage_service.resolve_storage_reference(word_path) if word_path else None
            except storage_service.StorageReferenceError:
                resolved_word = None
            try:
                resolved_excel = storage_service.resolve_storage_reference(excel_path) if excel_path else None
            except storage_service.StorageReferenceError:
                resolved_excel = None
            if resolved_word:
                with resolved_word.open("rb") as file:
                    d1.download_button("下载 Word 报告", data=file, file_name=resolved_word.name, mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document", use_container_width=True, key=f"download_word_{job_id}")
            if resolved_excel:
                with resolved_excel.open("rb") as file:
                    d2.download_button("下载 Excel 结果", data=file, file_name=resolved_excel.name, mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True, key=f"download_excel_{job_id}")
        if load_training_result and not st.session_state.get("training_completed"):
            if load_training_job_result_into_session(job):
                st.rerun()
    elif job["status"] == "failed":
        st.error(public_job_error_message(job.get("error_message")))


def parse_topk_candidates(text, max_features):
    values = []
    for part in str(text).replace("，", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            value = int(part)
        except ValueError:
            continue
        if value > 0:
            values.append(min(value, max_features))
    return sorted(set(values))


def recommend_topk_result(result_df, metric):
    if result_df is None or result_df.empty:
        return None
    df = result_df.copy()
    if metric == "Sensitivity 和 Specificity 平衡":
        df["_score"] = 1 - (df["Sensitivity"] - df["Specificity"]).abs()
        sort_cols = ["_score", "F1", "ROC-AUC", "n_features"]
        ascending = [False, False, False, True]
    elif metric == "特征更少优先":
        df["_score"] = df["ROC-AUC"].fillna(df["F1"])
        sort_cols = ["_score", "n_features"]
        ascending = [False, True]
    else:
        sort_cols = [metric, "n_features"]
        ascending = [False, True]
    return df.sort_values(sort_cols, ascending=ascending).iloc[0].to_dict()


def plot_topk_search_metric(result_df, metrics):
    if result_df is None or result_df.empty:
        return None
    fig = go.Figure()
    for idx, metric in enumerate(metrics):
        if metric not in result_df.columns:
            continue
        grouped = result_df.groupby("top_k", as_index=False)[metric].max().sort_values("top_k")
        fig.add_trace(go.Scatter(
            x=grouped["top_k"],
            y=grouped[metric],
            mode="lines+markers",
            name=metric,
            line=dict(color=color_for_metric(metric, idx), width=2.3),
            marker=dict(color=color_for_metric(metric, idx), size=7),
        ))
    fig.update_layout(
        title="TopK Performance Trend",
        xaxis_title="TopK",
        yaxis_title="Metric",
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="black"),
    )
    return fig


def plot_topk_reduction_delta(delta_df):
    if delta_df is None or delta_df.empty or "delta_AUC" not in delta_df.columns:
        return None
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=delta_df["feature_reduction_ratio"],
        y=delta_df["delta_AUC"],
        mode="markers",
        name="Delta ROC-AUC",
        text=delta_df["top_k"].astype(str),
        marker=dict(color=color_for_metric("AUC"), size=8),
    ))
    fig.add_trace(go.Scatter(
        x=delta_df["feature_reduction_ratio"],
        y=delta_df["delta_F1"],
        mode="markers",
        name="Delta F1",
        text=delta_df["top_k"].astype(str),
        marker=dict(color=color_for_metric("F1"), size=8),
    ))
    fig.update_layout(
        title="Feature Reduction Ratio vs Performance Change",
        xaxis_title="Feature Reduction Ratio",
        yaxis_title="Metric Delta",
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="black"),
    )
    return fig


def build_topk_summary_table(result_df, delta_df, best):
    if result_df is None or result_df.empty:
        return None
    cols = [c for c in ["top_k", "model_name", "ROC-AUC", "F1", "AUPRC", "Sensitivity", "Specificity"] if c in result_df.columns]
    summary = result_df[cols].copy()
    if delta_df is not None and not delta_df.empty:
        summary = summary.merge(
            delta_df[["top_k", "model_name", "delta_AUC", "delta_F1", "feature_reduction_ratio"]],
            on=["top_k", "model_name"],
            how="left",
        )
    if best:
        summary["recommendation"] = np.where(
            (summary["top_k"] == best.get("top_k")) & (summary["model_name"] == best.get("model_name")),
            "推荐",
            "",
        )
    sort_cols = [c for c in ["top_k", "ROC-AUC"] if c in summary.columns]
    ascending = [True, False][:len(sort_cols)]
    if sort_cols:
        summary = summary.sort_values(sort_cols, ascending=ascending)
    return round_numeric_df(summary, 3)


BEST_MODEL_CRITERIA = [
    "敏感度优先",
    "AUC 优先",
    "F1 优先",
    "Accuracy 优先",
    "平衡性能优先",
    "低过拟合优先",
    "AUC 最高",
    "F1 最高",
    "Recall / Sensitivity 最高",
    "Specificity 最高",
    "Accuracy 最高",
    "Precision 最高",
    "Balanced Accuracy 最高",
    "AUPRC 最高",
    "过拟合差距最小",
    "综合评分推荐",
]


def default_best_model_criterion():
    if st.session_state.get("task_mode") == "standard":
        return "敏感度优先"
    if st.session_state.get("task_mode") in {"omics_biomarker_modeling", "clinical_metabolomics_modeling"}:
        return "综合评分推荐"
    return "AUC 最高"


def _row_metric(row, names, default=np.nan):
    for name in names:
        if name in row and pd.notna(row.get(name)):
            return row.get(name)
    return default


def pick_first_existing_column(df, candidates):
    if df is None:
        return None
    for col in candidates:
        if col in df.columns:
            return col
    return None


def overfit_risk_label(gap):
    if pd.isna(gap):
        return "无法判断", "缺少训练集或验证集指标，暂无法判断过拟合风险。"
    if gap < 0:
        return "低", "验证集表现未低于训练集，暂未发现过拟合迹象。"
    if gap <= 0.05:
        return "低", "训练集与验证集表现接近，暂未发现明显过拟合。"
    if gap <= 0.10:
        return "中", "训练集表现略高于验证集，存在一定过拟合风险。"
    return "高", "训练集表现明显优于验证集，可能存在过拟合，建议考虑正则化、减少特征或增加样本。"


def binary_confusion_metrics(y_true, y_pred):
    y_true = pd.Series(y_true).astype(int).reset_index(drop=True)
    y_pred = pd.Series(y_pred).astype(int).reset_index(drop=True)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return {
        "Sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "Specificity": tn / (tn + fp) if tn + fp else np.nan,
    }


def validate_metric_consistency(result):
    issues = []
    if not result:
        return issues
    acc = _row_metric(result, ["Accuracy", "test_accuracy"])
    sens = _row_metric(result, ["Sensitivity"])
    spec = _row_metric(result, ["Specificity"])
    auc = _row_metric(result, ["ROC-AUC", "valid_auc", "test_auc"])
    auprc = _row_metric(result, ["AUPRC"])
    train_auc = _row_metric(result, ["train_auc"])
    valid_auc = _row_metric(result, ["valid_auc", "ROC-AUC", "test_auc"])
    test_n = _row_metric(result, ["test_samples"], np.nan)
    if pd.notna(acc) and acc >= 0.999 and ((pd.notna(sens) and sens < 0.99) or (pd.notna(spec) and spec < 0.99)):
        issues.append("Accuracy 为 1，但 Sensitivity 或 Specificity 不是完美结果，疑似评估集混用或 y_true/y_pred 对齐错误。")
    if all(pd.notna(x) and x >= 0.999 for x in [auc, auprc, train_auc, valid_auc]):
        issues.append("训练集和验证集 AUC/AUPRC 均接近 1，请检查是否存在目标泄漏或验证集过小。")
    if pd.notna(valid_auc) and valid_auc > 0.99 and pd.notna(test_n) and test_n < 50:
        issues.append("验证集 AUC 接近 1 且样本量较小，结果需要谨慎解释。")
    if pd.notna(train_auc) and pd.notna(valid_auc) and train_auc - valid_auc > 0.10:
        issues.append("训练-验证 AUC 差距超过 0.10，存在较高过拟合风险。")
    y_test_counts = result.get("y_test_counts")
    if isinstance(y_test_counts, dict) and len(y_test_counts) < 2:
        issues.append("验证集只有一个类别，AUC/AUPRC 不应作为有效指标。")
    return issues


def validate_metrics_dataframe_consistency(metrics_df):
    issues = []
    if metrics_df is None or metrics_df.empty:
        return issues
    for _, row in metrics_df.iterrows():
        model_name = row.get("model_name", "模型")
        for issue in validate_metric_consistency(row.to_dict()):
            issues.append(f"{model_name}: {issue}")
    return issues


def validate_no_target_leakage(df, feature_cols, target_col, id_cols=None):
    if df is None or not target_col or target_col not in df.columns:
        return False, [], ["目标变量不存在，无法训练。"]
    id_cols = set(id_cols or [])
    feature_cols = list(dict.fromkeys(feature_cols or []))
    if target_col in feature_cols:
        return False, [c for c in feature_cols if c != target_col], ["目标变量出现在建模特征中，已阻止训练。"]

    roles = infer_column_roles(df)
    likely_non_feature = set(roles.get("likely_non_feature_cols", []))
    target_like = {c for c in feature_cols if c != target_col and is_likely_target_name(c)}
    id_like = {c for c in feature_cols if c in id_cols or is_likely_id_col(df[c], c)}
    removed = sorted((target_like | id_like) - {target_col})
    cleaned = [c for c in feature_cols if c not in removed]

    y = pd.Series(df[target_col]).dropna()
    suspected = []
    encoded_y = None
    try:
        encoded_y, _, _ = encode_binary_target(df.loc[y.index, target_col])
        encoded_y = pd.Series(encoded_y).reset_index(drop=True)
    except Exception:
        encoded_y = None

    for col in cleaned:
        if col not in df.columns:
            continue
        series = df.loc[y.index, col]
        if series.isna().all():
            continue
        if encoded_y is not None:
            try:
                encoded_col, _, _ = encode_binary_target(series)
                encoded_col = pd.Series(encoded_col).reset_index(drop=True)
                if len(encoded_col) == len(encoded_y) and encoded_col.equals(encoded_y):
                    suspected.append(col)
                    continue
            except Exception:
                pass
        if pd.api.types.is_numeric_dtype(series) and encoded_y is not None:
            numeric = pd.to_numeric(series, errors="coerce")
            valid = numeric.notna()
            if valid.sum() >= 10:
                corr = abs(pd.Series(numeric[valid]).reset_index(drop=True).corr(encoded_y[valid.to_numpy()].reset_index(drop=True)))
                if pd.notna(corr) and corr > 0.995:
                    suspected.append(col)

    messages = []
    if removed:
        messages.append(f"已从特征中排除疑似非建模列：{', '.join(map(str, removed[:10]))}")
    if suspected:
        messages.append(f"发现与结局几乎完全一致的疑似泄漏列：{', '.join(map(str, suspected[:10]))}。已默认排除。")
        cleaned = [c for c in cleaned if c not in suspected]
    if target_col in likely_non_feature and target_col in cleaned:
        cleaned = [c for c in cleaned if c != target_col]
    return bool(cleaned), cleaned, messages


def compute_training_performance(model, df, feature_cols, target_col, task_type):
    if model is None or df is None or not feature_cols or not target_col or target_col not in df.columns:
        return {}
    valid_features = [col for col in feature_cols if col in df.columns]
    if not valid_features:
        return {}
    data = df[valid_features + [target_col]].dropna(subset=[target_col]).copy()
    if data.empty:
        return {}
    X = data[valid_features]
    y_true = data[target_col]
    try:
        y_pred = model.predict(X)
    except Exception:
        return {}
    if task_type == "分类":
        y_true_int = pd.Series(y_true).astype(int)
        unique_classes = np.unique(y_true_int)
        avg_strategy = "binary" if len(unique_classes) == 2 else "weighted"
        result = {
            "train_accuracy": accuracy_score(y_true_int, y_pred),
            "train_precision": precision_score(y_true_int, y_pred, average=avg_strategy, zero_division=0),
            "train_recall": recall_score(y_true_int, y_pred, average=avg_strategy, zero_division=0),
            "train_f1": f1_score(y_true_int, y_pred, average=avg_strategy, zero_division=0),
        }
        if len(unique_classes) == 2:
            clinical = binary_confusion_metrics(y_true_int, pd.Series(y_pred).astype(int))
            result["train_specificity"] = clinical.get("Specificity")
            try:
                if hasattr(model, "predict_proba"):
                    y_prob = model.predict_proba(X)[:, 1]
                    result["train_auc"] = roc_auc_score(y_true_int, y_prob)
                    result["train_auprc"] = average_precision_score(y_true_int, y_prob)
                elif hasattr(model, "decision_function"):
                    y_score = model.decision_function(X)
                    result["train_auc"] = roc_auc_score(y_true_int, y_score)
                    result["train_auprc"] = average_precision_score(y_true_int, y_score)
            except Exception:
                pass
        return result
    try:
        return {"train_r2": r2_score(y_true, y_pred)}
    except Exception:
        return {}


def enrich_model_metrics(metrics_df, trained_models=None, df=None, feature_cols=None, target_col=None, task_type=None):
    if metrics_df is None or metrics_df.empty:
        return metrics_df
    out = metrics_df.copy()
    trained_models = trained_models or {}
    for idx, row in out.iterrows():
        model_name = row.get("model_name")
        train_perf = {}
        if not any(col in row and pd.notna(row.get(col)) for col in ["train_auc", "train_accuracy", "train_f1", "train_r2"]):
            train_perf = compute_training_performance(trained_models.get(model_name), df, feature_cols, target_col, task_type)
            for key, value in train_perf.items():
                if key not in out.columns or pd.isna(out.loc[idx, key]):
                    out.loc[idx, key] = value
        valid_auc = _row_metric(row, ["ROC-AUC", "AUC", "valid_auc", "test_auc"])
        train_auc = _row_metric(out.loc[idx], ["train_auc"], train_perf.get("train_auc", np.nan))
        if pd.notna(train_auc):
            gap = train_auc - valid_auc if pd.notna(valid_auc) else np.nan
            train_metric = train_auc
            valid_metric = valid_auc
        else:
            train_metric = train_perf.get("train_f1", train_perf.get("train_accuracy", train_perf.get("train_r2", np.nan)))
            valid_metric = _row_metric(row, ["F1", "F1-score", "Accuracy", "R2"])
            gap = train_metric - valid_metric if pd.notna(train_metric) and pd.notna(valid_metric) else np.nan
        risk, note = overfit_risk_label(gap)
        out.loc[idx, "train_auc"] = train_auc
        out.loc[idx, "valid_auc"] = valid_auc
        out.loc[idx, "test_auc"] = valid_auc
        out.loc[idx, "auc_gap"] = gap
        out.loc[idx, "overfit_risk"] = risk
        out.loc[idx, "overfit_note"] = note
        if {"Sensitivity", "Specificity"}.issubset(out.columns):
            sens = _row_metric(out.loc[idx], ["Sensitivity", "Recall"])
            spec = _row_metric(out.loc[idx], ["Specificity"])
            if pd.notna(sens) and pd.notna(spec):
                out.loc[idx, "Balanced Accuracy"] = (sens + spec) / 2
        auc = _row_metric(out.loc[idx], ["ROC-AUC", "valid_auc"], 0)
        f1_val = _row_metric(out.loc[idx], ["F1", "F1-score"], 0)
        recall_val = _row_metric(out.loc[idx], ["Recall", "Sensitivity"], 0)
        spec_val = _row_metric(out.loc[idx], ["Specificity"], 0)
        overfit_score = max(0, 1 - max(gap, 0) / 0.15) if pd.notna(gap) else 0.5
        out.loc[idx, "comprehensive_score"] = 0.35 * auc + 0.20 * f1_val + 0.15 * recall_val + 0.15 * spec_val + 0.15 * overfit_score
    return out


def recommend_best_model(metrics_df, criterion="AUC 最高"):
    if metrics_df is None or metrics_df.empty:
        return None, ""
    def col(name):
        use_cv = "cv_sen_mean" in metrics_df.columns and metrics_df["cv_sen_mean"].notna().any()
        aliases = {
            "Sensitivity": (["cv_sen_mean", "test_sen", "test_Sen", "Sensitivity", "Sen", "Recall"] if use_cv else ["test_sen", "test_Sen", "Sensitivity", "Sen", "Recall"]),
            "Specificity": (["cv_spe_mean", "test_spe", "test_Spe", "Specificity", "Spe"] if use_cv else ["test_spe", "test_Spe", "Specificity", "Spe"]),
            "AUC": (["cv_auc_mean", "test_auc", "test_AUC", "AUC", "ROC-AUC", "valid_auc"] if use_cv else ["test_auc", "test_AUC", "AUC", "ROC-AUC", "valid_auc"]),
            "F1": (["cv_f1_mean", "test_f1", "test_F1", "F1", "F1-score"] if use_cv else ["test_f1", "test_F1", "F1", "F1-score"]),
            "ACC": ["test_ACC", "ACC", "Accuracy"],
            "gap": ["gap_AUC", "auc_gap"],
        }.get(name, [name])
        for alias in aliases:
            if alias in metrics_df.columns:
                return alias
        return aliases[0]

    if criterion in {"敏感度优先", "AUC 优先", "F1 优先", "Accuracy 优先", "平衡性能优先", "低过拟合优先"}:
        df = metrics_df.copy()
        sens_col, spec_col, auc_col, f1_col, acc_col, gap_col = col("Sensitivity"), col("Specificity"), col("AUC"), col("F1"), col("ACC"), col("gap")
        for c in [sens_col, spec_col, auc_col, f1_col, acc_col, gap_col]:
            if c not in df.columns:
                df[c] = np.nan
        if criterion == "敏感度优先":
            max_sens = df[sens_col].max()
            near = df[df[sens_col] >= max_sens - 0.02]
            sort_cols = [spec_col, auc_col, f1_col]
            ascending = [False, False, False]
            if "cv_auc_std" in near.columns and near["cv_auc_std"].notna().any():
                sort_cols.append("cv_auc_std")
                ascending.append(True)
            sort_cols.append("_abs_gap")
            ascending.append(True)
            row = near.assign(_abs_gap=near[gap_col].abs()).sort_values(sort_cols, ascending=ascending).iloc[0]
            if sens_col == "cv_sen_mean":
                fold_count = int(row.get("cv_fold_count", 0)) if pd.notna(row.get("cv_fold_count", np.nan)) else 0
                reason = f"推荐 {row.get('model_name', row.get('model', '当前模型'))}：其 {fold_count} 折交叉验证平均敏感度最高，AUC 均值较高且标准差较小；在独立测试集上表现稳定。"
            else:
                reason = "测试集敏感度最高；若敏感度差异小于 0.02，则依次比较特异度、AUC、F1 和训练-测试 AUC 差距"
            return row.to_dict(), reason
        if criterion == "AUC 优先":
            row = df.assign(_abs_gap=df[gap_col].abs()).sort_values([auc_col, sens_col, f1_col, "_abs_gap"], ascending=[False, False, False, True]).iloc[0]
            return row.to_dict(), "测试集 AUC 最优，并结合敏感度和过拟合差距校验"
        if criterion == "F1 优先":
            row = df.assign(_abs_gap=df[gap_col].abs()).sort_values([f1_col, sens_col, auc_col, "_abs_gap"], ascending=[False, False, False, True]).iloc[0]
            return row.to_dict(), "测试集 F1 最优，并结合敏感度、AUC 和过拟合差距校验"
        if criterion == "Accuracy 优先":
            row = df.assign(_abs_gap=df[gap_col].abs()).sort_values([acc_col, sens_col, auc_col, "_abs_gap"], ascending=[False, False, False, True]).iloc[0]
            return row.to_dict(), "测试集 Accuracy 最优；医学场景仍需同时检查敏感度和特异度"
        if criterion == "平衡性能优先":
            df["_balanced"] = (df[sens_col].fillna(0) + df[spec_col].fillna(0)) / 2
            row = df.assign(_abs_gap=df[gap_col].abs()).sort_values(["_balanced", auc_col, f1_col, "_abs_gap"], ascending=[False, False, False, True]).iloc[0]
            return row.to_dict(), "优先选择敏感度与特异度更均衡且 AUC 较高的模型"
        df["_abs_gap"] = df[gap_col].abs()
        row = df.sort_values(["_abs_gap", auc_col, sens_col], ascending=[True, False, False]).iloc[0]
        return row.to_dict(), "优先选择训练-测试 AUC 差距更小且性能不低的模型"
    metric_map = {
        "AUC 最高": "ROC-AUC",
        "ROC-AUC 最高": "ROC-AUC",
        "AUPRC 最高": "AUPRC",
        "F1 最高": "F1",
        "Recall / Sensitivity 最高": "Recall",
        "Sensitivity 优先": "Sensitivity",
        "Specificity 优先": "Specificity",
        "Specificity 最高": "Specificity",
        "Accuracy 最高": "Accuracy",
        "Precision 最高": "Precision",
        "Balanced Accuracy 最高": "Balanced Accuracy",
    }
    df = metrics_df.copy()
    if criterion == "过拟合差距最小":
        gap_col = "auc_gap" if "auc_gap" in df.columns else None
        if gap_col:
            df["_abs_gap"] = df[gap_col].abs()
            perf_col = "ROC-AUC" if "ROC-AUC" in df.columns else ("F1" if "F1" in df.columns else None)
            if perf_col:
                viable = df[df[perf_col].fillna(0) >= 0.60]
                target = viable if not viable.empty else df
                row = target.sort_values(["_abs_gap", perf_col], ascending=[True, False]).iloc[0]
                reason = f"过拟合差距最小；{perf_col} 低于 0.60 的模型不会被优先推荐" if not viable.empty else "过拟合差距最小，但所有模型性能均偏低，请谨慎解释"
                return row.to_dict(), reason
    if criterion == "综合评分推荐" and "comprehensive_score" in df.columns:
        row = df.sort_values("comprehensive_score", ascending=False).iloc[0]
        return row.to_dict(), "综合考虑验证集 AUC、F1、Recall/Sensitivity、Specificity 和过拟合差距"
    if criterion == "Sensitivity/Specificity 平衡" and {"Sensitivity", "Specificity"}.issubset(df.columns):
        df["_score"] = 1 - (df["Sensitivity"] - df["Specificity"]).abs()
        row = df.sort_values(["_score", "ROC-AUC"], ascending=[False, False]).iloc[0]
        return row.to_dict(), "Sensitivity 与 Specificity 更均衡"
    if criterion == "模型更简单优先":
        priority = ["Logistic Regression", "Ridge Regression", "Decision Tree Classifier", "Random Forest Classifier", "Extra Trees Classifier"]
        df["_priority"] = df["model_name"].apply(lambda x: priority.index(x) if x in priority else len(priority))
        row = df.sort_values(["_priority", "ROC-AUC"], ascending=[True, False]).iloc[0]
        return row.to_dict(), "优先选择更易解释或更简单的模型"
    metric = metric_map.get(criterion, "ROC-AUC")
    if metric not in df.columns:
        if metric == "Recall" and "Sensitivity" in df.columns:
            metric = "Sensitivity"
        else:
            metric = "F1" if "F1" in df.columns else df.select_dtypes(include=["number"]).columns[0]
    row = df.sort_values(metric, ascending=False).iloc[0]
    return row.to_dict(), f"{metric} 表现最佳"


def apply_best_model_selection(model_name, criterion, reason, best_row=None):
    trained = st.session_state.get("trained_models") or {}
    st.session_state["selected_best_model_name"] = model_name
    st.session_state["selected_best_model"] = trained.get(model_name)
    st.session_state["best_model_name"] = model_name
    st.session_state["best_model"] = trained.get(model_name)
    st.session_state["best_model_selection_metric"] = criterion
    st.session_state["best_model_selection_reason"] = reason
    st.session_state["best_model_result"] = best_row or {}
    st.session_state["best_model_info"] = {
        "model_name": model_name,
        "criterion": criterion,
        "reason": reason,
        "metrics": best_row or {},
    }
    artifacts = (st.session_state.get("training_artifacts") or {}).get(model_name, {})
    if artifacts.get("metrics") is not None:
        st.session_state["metrics"] = artifacts["metrics"]
    if artifacts.get("result_df") is not None:
        st.session_state["result_df"] = artifacts["result_df"]
    if artifacts.get("confusion_matrix_df") is not None:
        st.session_state["confusion_matrix_df"] = artifacts["confusion_matrix_df"]
    if artifacts.get("feature_importance_df") is not None:
        fi = normalize_feature_importance_df(artifacts["feature_importance_df"], source_model=model_name)
        st.session_state["feature_importance_df"] = fi
        st.session_state.setdefault("figures_dict", {})["feature_importance"] = plot_feature_importance(fi, 20)
    update_medical_outputs()


def finalize_training_state(result, df, selected_features, target_col, task_type, selected_model_names, test_size, speed_mode, enable_cv, cv_folds, training_source, figures, training_log, start_time):
    metrics_df = enrich_model_metrics(
        result["model_metrics"],
        result.get("trained_models"),
        df,
        selected_features,
        target_col,
        task_type,
    )
    consistency_issues = validate_metrics_dataframe_consistency(metrics_df)
    criterion = st.session_state.get("best_model_selection_metric") or default_best_model_criterion()
    rec, reason = recommend_best_model(metrics_df, criterion)
    best_model_name = rec.get("model_name") if rec else result.get("best_model_name")
    if task_type == "分类":
        result["artifacts"] = {
            name: restore_original_class_labels(artifact)
            for name, artifact in (result.get("artifacts") or {}).items()
        }
        result["best_artifacts"] = restore_original_class_labels(result.get("best_artifacts", {}))
    best_artifacts = result.get("artifacts", {}).get(best_model_name, result.get("best_artifacts", {}))

    st.session_state["trained_models"] = result["trained_models"]
    st.session_state["failed_models"] = result.get("failed_models", [])
    st.session_state["model_metrics"] = metrics_df
    st.session_state["model_results"] = metrics_df
    result_key = {
        "quick": "quick_model_results",
        "standard": "standard_model_results",
        "omics_biomarker_modeling": "omics_model_results",
        "clinical_metabolomics_modeling": "cm_model_results",
    }.get(st.session_state.get("task_mode"), "model_results")
    st.session_state[result_key] = metrics_df
    st.session_state["model_results_task_mode"] = st.session_state.get("task_mode")
    st.session_state["training_artifacts"] = result.get("artifacts", {})
    st.session_state["feature_importance_df"] = normalize_feature_importance_df(
        result.get("feature_importance_df") if result.get("feature_importance_df") is not None else best_artifacts.get("feature_importance_df"),
        source_model=best_model_name,
    )
    st.session_state["train_config"] = {"model_names": selected_model_names, "task_type": task_type, "test_size": test_size, "speed_mode": speed_mode, "cv_folds": cv_folds, "enable_cv": enable_cv}
    display_target = st.session_state.get("original_target_column") or target_col
    st.session_state["dataset_info"] = {"filename": st.session_state.get("uploaded_filename"), "sheet_name": st.session_state.get("selected_sheet_name"), "sample_count": df.shape[0], "feature_count": len(selected_features), "target": display_target}
    st.session_state["task_info"] = {"task_type": task_type, **st.session_state.get("medical_context", {})}
    st.session_state["figures_dict"] = figures
    st.session_state["has_results"] = bool(result.get("trained_models")) and metrics_df is not None and not metrics_df.empty
    st.session_state["report_ready"] = st.session_state["has_results"]
    st.session_state["training_completed"] = st.session_state["has_results"]
    st.session_state["training_log"] = training_log
    st.session_state["metric_consistency_issues"] = consistency_issues
    st.session_state["training_debug_info"] = {
        "task_mode": st.session_state.get("task_mode"),
        "task_type": task_type,
        "target_col": target_col,
        "feature_count": len(selected_features),
        "target_in_features": target_col in selected_features,
        "train_config": {"test_size": test_size, "random_state": 42, "stratify": task_type == "分类"},
        "models": {
            name: {
                "train_samples": (artifact.get("metrics") or {}).get("train_samples"),
                "test_samples": (artifact.get("metrics") or {}).get("test_samples"),
                "y_train_counts": (artifact.get("metrics") or {}).get("y_train_counts"),
                "y_test_counts": (artifact.get("metrics") or {}).get("y_test_counts"),
                "eval_y_true_len": (artifact.get("metrics") or {}).get("eval_y_true_len"),
                "eval_y_pred_len": (artifact.get("metrics") or {}).get("eval_y_pred_len"),
            }
            for name, artifact in (result.get("artifacts") or {}).items()
        },
    }
    st.session_state["last_training_data_source"] = training_source
    st.session_state["last_training_shape"] = df.shape
    st.session_state["training_time"] = round(time.time() - start_time, 2)
    apply_best_model_selection(best_model_name, criterion, reason, rec)
    save_best_model_if_requested()
    mark_step_completed("training")


def render_overfit_diagnostics(metrics_df, location_key="main"):
    if metrics_df is None or metrics_df.empty:
        return
    st.markdown("### 过拟合诊断")
    with st.expander("调试信息：模型指标字段", expanded=False):
        st.write(metrics_df.columns.tolist())

    work = metrics_df.copy()
    model_col = pick_first_existing_column(work, ["model_name", "model"])
    train_auc_col = pick_first_existing_column(work, ["train_auc", "train_AUC"])
    test_auc_col = pick_first_existing_column(work, ["test_auc", "test_AUC", "valid_auc", "external_auc", "AUC", "ROC-AUC"])
    gap_col = pick_first_existing_column(work, ["auc_gap", "train_test_auc_gap", "gap_AUC", "auc_diff"])
    eval_auc_col = pick_first_existing_column(work, ["valid_auc", "test_auc", "test_AUC", "external_auc", "eval_auc", "AUC", "ROC-AUC"])

    if gap_col is None and train_auc_col and test_auc_col:
        work["auc_gap"] = pd.to_numeric(work[train_auc_col], errors="coerce") - pd.to_numeric(work[test_auc_col], errors="coerce")
        gap_col = "auc_gap"

    cols = [c for c in [model_col, train_auc_col, eval_auc_col, gap_col, "overfit_risk", "overfit_note", "comprehensive_score"] if c and c in work.columns]
    if cols:
        render_dataframe(round_numeric_df(work[cols], 4), key=f"overfit_diagnostics_table_{location_key}", height=260, hide_index=True)

    if eval_auc_col is None:
        st.caption("当前结果中未找到可用于稳定性排序的 AUC 列，已跳过稳定模型推荐。")
        return
    if gap_col is None:
        st.caption("当前结果中未找到训练-验证差距列，已跳过过拟合差距排序。")
        return

    valid = work.dropna(subset=[gap_col]).copy()
    if valid.empty:
        st.caption("当前训练-验证差距列为空，已跳过过拟合差距排序。")
        return
    high = valid.sort_values(gap_col, ascending=False).iloc[0]
    stable = (
        valid.assign(_abs_gap=pd.to_numeric(valid[gap_col], errors="coerce").abs())
        .sort_values(["_abs_gap", eval_auc_col], ascending=[True, False])
        .iloc[0]
    )
    high_name = high.get(model_col, "模型") if model_col else "模型"
    stable_name = stable.get(model_col, "模型") if model_col else "模型"
    c1, c2 = st.columns(2)
    c1.info(f"最高风险模型：{high_name}，gap={high.get(gap_col, np.nan):.3f}，风险={high.get('overfit_risk', '无法判断')}。")
    c2.info(f"最稳健模型：{stable_name}，gap={stable.get(gap_col, np.nan):.3f}，验证 AUC={stable.get(eval_auc_col, np.nan):.3f}。")


def render_metric_consistency_and_debug():
    issues = st.session_state.get("metric_consistency_issues") or []
    if issues:
        st.error("检测到指标不一致，可能存在评估集混用或目标泄漏，请检查训练流程。")
        with st.expander("查看指标一致性问题", expanded=False):
            for issue in issues:
                st.write(f"- {issue}")
    debug = st.session_state.get("training_debug_info") or {}
    if debug:
        with st.expander("调试信息 / 数据划分检查", expanded=False):
            st.write(f"task_type: {debug.get('task_type')}")
            st.write(f"target_col: {debug.get('target_col')}")
            st.write(f"feature_count: {debug.get('feature_count')}")
            st.write(f"target_col in feature_cols: {debug.get('target_in_features')}")
            st.write(f"train_config: {debug.get('train_config')}")
            rows = []
            for model_name, payload in (debug.get("models") or {}).items():
                row = {"model_name": model_name, **payload}
                rows.append(row)
            if rows:
                render_dataframe(pd.DataFrame(rows), key="training_debug_split_table", height=260, hide_index=True)


RESULT_VIEW_OPTIONS = ["自动推荐", "训练集", "测试集 / 验证集", "外部验证集"]


def ensure_result_view_split_default(available_options, preferred=None):
    available_options = list(available_options or [])
    if not available_options:
        return
    if preferred is None or preferred not in available_options:
        preferred = available_options[0]
    if (
        "result_view_split" not in st.session_state
        or st.session_state["result_view_split"] not in available_options
    ):
        st.session_state["result_view_split"] = preferred


def safe_selectbox(label, options, key, default=None, **kwargs):
    options = list(options or [])
    if not options:
        st.info(f"{label} 暂无可选项")
        return None
    if default is None or default not in options:
        default = options[0]
    if key not in st.session_state or st.session_state[key] not in options:
        st.session_state[key] = default
    return st.selectbox(
        label,
        options=options,
        index=options.index(st.session_state[key]),
        key=key,
        **kwargs,
    )


def has_labeled_external_result():
    result = st.session_state.get("external_validation_result") or {}
    return result.get("status") == "completed" and st.session_state.get("external_metrics") is not None


def resolve_result_view_split(context="main"):
    selected = st.session_state.get("result_view_split", "自动推荐")
    if selected == "自动推荐":
        if context == "external" and has_labeled_external_result():
            return "外部验证集"
        if st.session_state.get("model_metrics") is not None:
            return "测试集 / 验证集"
        return "训练集"
    if selected == "外部验证集" and not has_labeled_external_result():
        return "测试集 / 验证集" if st.session_state.get("model_metrics") is not None else "训练集"
    return selected


def render_result_view_selector(context="main"):
    options = RESULT_VIEW_OPTIONS.copy()
    if not has_labeled_external_result() and "外部验证集" in options:
        options.remove("外部验证集")
    preferred = "测试集 / 验证集"
    if st.session_state.pop("pending_reset_result_view_split", False):
        preferred = "自动推荐"
        st.session_state["result_view_split"] = preferred
    if st.session_state.pop("_prefer_external_result_view", False) and "外部验证集" in options:
        preferred = "外部验证集"
    elif st.session_state.pop("_prefer_default_result_view", False):
        preferred = "自动推荐"
    ensure_result_view_split_default(options, preferred)
    safe_selectbox(
        "结果来源",
        options,
        key="result_view_split",
        default=preferred,
        help="推荐优先查看测试集/外部验证集结果，而不是仅查看训练集结果。",
    )
    split = resolve_result_view_split(context)
    st.caption(f"当前展示结果来源：{split}")
    if split == "训练集":
        st.info("训练集表现仅用于参考，不建议仅依据训练集判断模型泛化能力。")
    return split


def selected_model_artifacts():
    model_name = st.session_state.get("best_model_name")
    return (st.session_state.get("training_artifacts") or {}).get(model_name, {})


def split_result_df(split):
    if split == "训练集":
        return selected_model_artifacts().get("train_result_df")
    if split == "外部验证集":
        return st.session_state.get("external_labeled_result_df")
    result_df = selected_model_artifacts().get("result_df")
    return result_df if result_df is not None else st.session_state.get("result_df")


def split_confusion_matrix(split):
    if split == "训练集":
        result_df = split_result_df(split)
        if result_df is not None and {"y_true", "y_pred"}.issubset(result_df.columns):
            return build_confusion_matrix_df(result_df["y_true"], result_df["y_pred"])
        return None
    if split == "外部验证集":
        return st.session_state.get("external_confusion_matrix_df")
    cm_df = selected_model_artifacts().get("confusion_matrix_df")
    return cm_df if cm_df is not None else st.session_state.get("confusion_matrix_df")


def build_split_metrics_table(metrics_df, split):
    metric_cols = ["model_name", "Accuracy", "Precision", "Recall", "Sensitivity", "Specificity", "F1", "ROC-AUC", "AUPRC", "Balanced Accuracy"]
    if split == "外部验证集":
        metrics = st.session_state.get("external_metrics") or {}
        if not metrics:
            return pd.DataFrame()
        row = {"model_name": st.session_state.get("best_model_name", "当前最终模型")}
        row.update(metrics)
        if "F1-score" in row and "F1" not in row:
            row["F1"] = row["F1-score"]
        return pd.DataFrame([row])[[c for c in metric_cols if c in row]]
    if metrics_df is None or metrics_df.empty:
        return pd.DataFrame()
    if split == "训练集":
        rows = []
        for _, row in metrics_df.iterrows():
            rows.append({
                "model_name": row.get("model_name"),
                "Accuracy": row.get("train_accuracy"),
                "Precision": row.get("train_precision"),
                "Recall": row.get("train_recall"),
                "Sensitivity": row.get("train_sensitivity", row.get("train_recall")),
                "Specificity": row.get("train_specificity"),
                "F1": row.get("train_f1"),
                "ROC-AUC": row.get("train_auc"),
                "AUPRC": row.get("train_auprc"),
                "Balanced Accuracy": row.get("train_balanced_accuracy"),
            })
        return pd.DataFrame(rows)
    return metrics_df[[c for c in metric_cols if c in metrics_df.columns]].copy()


def render_split_metrics_and_figures(split, key_prefix):
    metrics_table = build_split_metrics_table(st.session_state.get("model_metrics"), split)
    if metrics_table.empty:
        st.info(f"当前没有可用于“{split}”的指标。")
    else:
        render_dataframe(round_numeric_df(metrics_table, 4), key=f"{key_prefix}_split_metrics", height=240, hide_index=True)
    result_df = split_result_df(split)
    cm_df = split_confusion_matrix(split)
    if result_df is None:
        return
    y_prob = get_probability_from_result(result_df)
    if cm_df is not None:
        render_plotly_chart_card(
            plot_confusion_matrix(cm_df),
            "混淆矩阵",
            "混淆矩阵展示不同真实类别被模型预测为各类别的数量。",
            f"{key_prefix}_cm",
            narrow=True,
            height=420,
        )
    if y_prob is not None and "y_true" in result_df.columns:
        c1, c2 = st.columns(2)
        with c1:
            render_plotly_chart_card(
                plot_roc_curve_medical(result_df["y_true"], y_prob),
                "ROC 曲线",
                "ROC 曲线用于观察模型区分阳性与阴性样本的能力，AUC 越接近 1 表示区分能力越强。",
                f"{key_prefix}_roc",
            )
        with c2:
            render_plotly_chart_card(
                plot_pr_curve(result_df["y_true"], y_prob),
                "Precision-Recall 曲线",
                "PR 曲线更关注阳性样本识别表现，适合类别不平衡数据参考。",
                f"{key_prefix}_pr",
            )
        render_plotly_chart_card(plot_probability_distribution(result_df), "预测概率分布", "展示模型输出概率的分布情况，可辅助判断阈值选择是否稳定。", f"{key_prefix}_prob")


def render_best_model_selection_panel(location_key="main", show_tables=True):
    metrics_df = st.session_state.get("model_metrics")
    if metrics_df is None or metrics_df.empty:
        st.info("模型训练完成后将在这里显示最佳模型选择。")
        return
    st.markdown("### 最佳模型选择方式")
    st.caption("请选择系统推荐最佳模型时优先参考的指标。医学预测任务中通常优先关注 AUC、灵敏度、特异度和过拟合风险。")
    current = st.session_state.get("best_model_selection_metric") or default_best_model_criterion()
    criterion = st.selectbox(
        "最佳模型选择方式",
        BEST_MODEL_CRITERIA,
        index=BEST_MODEL_CRITERIA.index(current) if current in BEST_MODEL_CRITERIA else 0,
        key=f"best_model_selection_metric_ui_{location_key}",
    )
    rec, reason = recommend_best_model(metrics_df, criterion)
    if rec:
        model_name = rec["model_name"]
        apply_best_model_selection(model_name, criterion, reason, rec)
        valid_auc = rec.get("valid_auc", rec.get("ROC-AUC", np.nan))
        auprc = rec.get("AUPRC", np.nan)
        auc_gap = rec.get("auc_gap", np.nan)
        risk = rec.get("overfit_risk", "无法判断")
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("当前最佳模型", model_name)
        s2.metric("推荐依据", criterion)
        s3.metric("验证 AUC", "N/A" if pd.isna(valid_auc) else f"{valid_auc:.3f}")
        s4.metric("AUPRC", "N/A" if pd.isna(auprc) else f"{auprc:.3f}")
        s5.metric("过拟合风险", risk)
        st.caption(f"训练-验证 AUC 差距：{'N/A' if pd.isna(auc_gap) else f'{auc_gap:.3f}'}；{reason}")
        if criterion == "过拟合差距最小" and pd.notna(valid_auc) and valid_auc < 0.60:
            st.info("当前模型验证集 AUC 低于 0.60，不建议仅因过拟合差距小而选择。")
    if show_tables:
        display_cols = [
            "model_name", "Accuracy", "Precision", "Recall", "Sensitivity", "Specificity", "F1",
            "ROC-AUC", "AUPRC", "Balanced Accuracy", "train_auc", "valid_auc", "auc_gap",
            "overfit_risk", "comprehensive_score",
        ]
        display_cols = [c for c in display_cols if c in metrics_df.columns]
        render_dataframe(round_numeric_df(metrics_df[display_cols], 4), key=f"best_model_compare_{location_key}", height=300, hide_index=True)
        render_overfit_diagnostics(metrics_df, location_key)


def clear_analysis_results():
    keep_data_keys = {"raw_df", "current_df", "working_df", "clean_df", "uploaded_filename", "uploaded_files_data", "medical_context", "variable_role_df", "missing_summary", "column_cleaning_report", "data_source_label", "data_source_status", "preprocessing_applied", "preprocessing_summary", "original_uploaded_df", "pre_transpose_df", "transpose_applied", "transpose_config"}
    for key in list(st.session_state.keys()):
        if key in keep_data_keys:
            continue
    for key in [
        "trained_models", "best_model", "best_model_name", "model_metrics", "metrics", "result_df",
        "confusion_matrix_df", "feature_importance_df", "selected_features", "target_column", "feature_columns",
        "train_config", "cv_summary_df", "cv_result_df", "compare_result_df", "model_results", "best_model_info", "best_model_result", "dataset_info",
        "quick_model_results", "standard_model_results", "omics_model_results", "cm_model_results", "model_results_task_mode",
        "metric_consistency_issues", "training_debug_info",
        "task_info", "figures_dict", "clinical_metrics", "threshold_table", "selected_threshold", "selected_threshold_source",
        "applied_threshold", "applied_threshold_source", "final_threshold", "final_threshold_strategy", "threshold_metrics", "threshold_confusion_matrix_df", "threshold_comparison_df", "threshold_compare_table",
        "sample_risk", "topk_retrain_result", "topk_compare_df", "external_predictions_df", "external_metrics",
        "external_confusion_matrix_df", "external_labeled_result_df", "external_distribution_df", "external_validation_result", "topk_search_result_df", "topk_delta_df", "topk_best_summary",
        "final_feature_columns", "final_model_name", "final_topk",
        "omics_qc_summary", "omics_config", "omics_processed_df", "omics_prefilter_df",
        "omics_lasso_summary", "omics_biomarker_table", "omics_stability_df",
        "omics_lasso_model", "omics_lasso_coef_df", "omics_lasso_positive_class",
        "excel_report_path", "excel_report_meta", "word_report_path", "word_report_meta",
    ]:
        st.session_state[key] = {} if key in ["trained_models", "figures_dict"] else None
    st.session_state["selected_features"] = []
    st.session_state["feature_columns"] = []
    st.session_state["final_feature_columns"] = []
    st.session_state["final_model_name"] = None
    st.session_state["final_topk"] = None
    st.session_state["omics_prefilter_features"] = []
    st.session_state["omics_lasso_features"] = []
    st.session_state["omics_lasso_positive_class"] = None
    st.session_state["has_results"] = False
    st.session_state["report_ready"] = False
    st.session_state["external_validation_choice"] = "暂不使用，仅基于当前训练/测试数据生成报告"
    st.session_state["pending_reset_result_view_split"] = True
    st.session_state["training_completed"] = False
    st.session_state["training_log"] = []
    st.session_state["failed_models"] = []
    st.session_state["current_task_type"] = None
    st.session_state["last_config"] = None
    st.session_state["training_time"] = 0
    st.session_state["quick_execution_path"] = None
    st.session_state["quick_auto_preprocessing_config"] = None
    st.session_state["quick_auto_show_results"] = False
    st.session_state["quick_job_details_expanded"] = False
    st.session_state["quick_job_action_message"] = None


def clear_all_data():
    clear_analysis_results()
    st.session_state["uploaded_filename"] = None
    st.session_state["uploaded_files_data"] = []
    st.session_state["raw_df"] = None
    st.session_state["current_df"] = None
    st.session_state["working_df"] = None
    st.session_state["clean_df"] = None
    st.session_state["missing_summary"] = None
    st.session_state["preprocessing_applied"] = False
    st.session_state["preprocessing_summary"] = None
    st.session_state["data_source_label"] = "未上传"
    st.session_state["data_source_status"] = "not_uploaded"
    st.session_state["column_cleaning_report"] = None
    st.session_state["original_uploaded_df"] = None
    st.session_state["pre_transpose_df"] = None
    st.session_state["transpose_applied"] = False
    st.session_state["transpose_config"] = None
    st.session_state["variable_role_df"] = None
    st.session_state["current_step_idx"] = 0
    st.session_state["completed_steps"] = set()
    st.session_state["skipped_steps"] = set()
    st.session_state["step_errors"] = {}
    st.session_state["pending_train_config"] = {}
    st.session_state["qc_numeric_columns"] = []
    st.session_state["qc_completed"] = False
    st.session_state["omics_qc_summary"] = None
    st.session_state["omics_config"] = {}
    st.session_state["omics_prefilter_features"] = []
    st.session_state["omics_lasso_features"] = []
    st.session_state["omics_lasso_model"] = None
    st.session_state["omics_lasso_coef_df"] = None
    st.session_state["omics_lasso_positive_class"] = None


def reset_workflow_session_state():
    """Reset only the in-memory Workflow session; persisted tasks and jobs are untouched."""
    clear_all_data()
    for key in (
        "safe_storage_filename",
        "selected_sheet_name",
        "source_encoding",
        "quick_target_column",
    ):
        st.session_state.pop(key, None)
    st.session_state["active_training_job_id"] = None
    st.session_state["active_platform_task_id"] = None
    st.session_state["current_step_idx"] = 0
    st.session_state["task_locked"] = False
    st.session_state["quick_execution_path"] = None
    st.session_state["workflow_run_id"] = str(uuid.uuid4())


def start_new_modeling_callback():
    _perf_event("workflow_start", "dashboard.start_new_modeling")
    reset_workflow_session_state()
    st.session_state["current_view"] = "modeling"
    st.session_state["page_mode"] = "workflow"


def continue_active_task_callback(job_id, status, platform_task_id=None):
    _perf_event("workflow_continue", "dashboard.continue_active_task")
    user_id = current_user().get("id")
    job = cloud_jobs.get_job_for_user(job_id, user_id) if user_id else None
    if not job:
        st.session_state["quick_worker_error"] = "任务不存在或无权访问。"
        return
    config = job.get("config") or {}
    status = job.get("status")
    platform_task_id = config.get("platform_task_id")
    if platform_task_id and not platform.task_belongs_to_user(platform_task_id, user_id):
        st.session_state["quick_worker_error"] = "任务不存在或无权访问。"
        return
    clear_all_data()
    st.session_state["active_training_job_id"] = job_id
    st.session_state["active_platform_task_id"] = platform_task_id
    st.session_state["workflow_run_id"] = config.get("workflow_run_id") or str(uuid.uuid4())
    st.session_state["task_mode"] = "quick"
    st.session_state["task_mode_label"] = TASK_MODES["quick"]["name"]
    st.session_state["task_locked"] = True
    st.session_state["quick_execution_path"] = "auto"
    st.session_state["current_view"] = "modeling"
    st.session_state["page_mode"] = "workflow"
    st.session_state["completed_steps"].update(
        {"task", "upload", "medical_config", "missing"}
    )
    target_step = "training"
    if status == "success" and load_training_job_result_into_session(job):
        st.session_state["skipped_steps"].add("external")
        st.session_state["external_validation_choice"] = "暂不使用，仅基于当前训练/测试数据生成报告"
        target_step = "report"
    quick_step_ids = TASK_MODES["quick"]["steps"]
    st.session_state["current_step_idx"] = quick_step_ids.index(target_step)


def set_current_dataframe(df, filename, source_label="原始数据 raw_df"):
    clear_analysis_results()
    existing_report = df.attrs.get("column_cleaning_report")
    if existing_report is None:
        df = normalize_column_names(df)
        existing_report = df.attrs.get("column_cleaning_report")
    st.session_state["uploaded_filename"] = filename
    st.session_state["selected_sheet_name"] = df.attrs.get("selected_sheet_name")
    st.session_state["source_encoding"] = df.attrs.get("source_encoding")
    st.session_state["external_event_recorded"] = False
    st.session_state["last_training_signature"] = None
    st.session_state["raw_df"] = df
    st.session_state["original_uploaded_df"] = df.copy()
    st.session_state["current_df"] = df.copy()
    st.session_state["working_df"] = df.copy()
    st.session_state["clean_df"] = df.copy()
    st.session_state["column_cleaning_report"] = existing_report
    st.session_state["data_source_label"] = source_label
    st.session_state["variable_role_df"] = None
    refresh_dataframe_metadata(df, source_label)


def init_wizard_state():
    if "current_step_idx" not in st.session_state:
        st.session_state["current_step_idx"] = 0
    if "completed_steps" not in st.session_state or st.session_state["completed_steps"] is None:
        st.session_state["completed_steps"] = set()
    if "skipped_steps" not in st.session_state or st.session_state["skipped_steps"] is None:
        st.session_state["skipped_steps"] = set()
    if "step_errors" not in st.session_state or st.session_state["step_errors"] is None:
        st.session_state["step_errors"] = {}


def get_steps_for_task(task_type):
    cfg = TASK_MODES.get(task_type, TASK_MODES["quick"])
    return [STEP_BY_ID[step_id] for step_id in cfg["steps"] if step_id in STEP_BY_ID]


def active_steps():
    mode = st.session_state.get("task_mode", "quick")
    return get_steps_for_task(mode)


def active_step_ids():
    return [step["id"] for step in active_steps()]


def active_step_index_by_id(step_id):
    ids = active_step_ids()
    return ids.index(step_id) if step_id in ids else 0


def step_short_label(step):
    mode = st.session_state.get("task_mode", "quick")
    overrides = {
        ("quick", "training"): "训练对比",
        ("standard", "training"): "建模",
        ("omics_biomarker_modeling", "external"): "外部验证",
        ("clinical_metabolomics_modeling", "upload"): "上传",
        ("clinical_metabolomics_modeling", "external"): "外部验证",
    }
    return overrides.get((mode, step["id"]), step["short"])


def clamp_progress_value(value):
    try:
        progress_value = float(value)
    except (TypeError, ValueError):
        progress_value = 0.0
    return min(max(progress_value, 0.0), 1.0)


def stepped_progress_value(step, total):
    return clamp_progress_value(step / max(total, 1))


def format_elapsed_seconds(seconds):
    seconds = max(int(seconds or 0), 0)
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def estimate_feature_selection_units(n_features, min_features, max_features, cv_folds):
    n_features = int(n_features)
    min_features = int(min_features)
    max_features = min(int(max_features), n_features)
    cv_units = max(int(cv_folds or 0), 1)
    rfe_steps = max(max_features - min_features + 1, 0)
    forward_trials = 0
    selected_count = 0
    remaining_count = n_features
    while selected_count < max_features and remaining_count > 0:
        forward_trials += remaining_count
        selected_count += 1
        remaining_count -= 1
    return max((rfe_steps + forward_trials) * cv_units, 1), rfe_steps, max(max_features - min_features + 1, 0)


def build_feature_selection_progress_callback(progress_bar, stage_bar, status_box, detail_box, log_box, total_units):
    state = {
        "start_time": time.time(),
        "total_units": max(int(total_units), 1),
        "completed_units": 0,
        "best": None,
        "logs": [],
        "last_error": None,
    }

    def metric_value(metrics, name):
        if not metrics:
            return np.nan
        return metrics.get(name, metrics.get(name.upper(), np.nan))

    def render(event):
        elapsed = time.time() - state["start_time"]
        completed = min(state["completed_units"], state["total_units"])
        progress = stepped_progress_value(completed, state["total_units"])
        eta = (elapsed / completed * (state["total_units"] - completed)) if completed else np.nan
        stage = event.get("stage") or "特征筛选"
        step_idx = event.get("step_idx") or 0
        total_steps = event.get("total_steps") or 0
        feature_count = event.get("current_feature_count")
        fold_idx = event.get("fold_idx")
        fold_total = event.get("fold_total")
        candidate = event.get("candidate_feature")
        progress_bar.progress(progress)
        stage_progress = stepped_progress_value(step_idx, total_steps) if total_steps else progress
        stage_bar.progress(stage_progress)
        fold_text = f"｜CV 第 {fold_idx}/{fold_total} 折" if fold_idx and fold_total else ""
        candidate_text = f"｜候选变量：{candidate}" if candidate else ""
        status_box.info(
            f"当前阶段：{stage} ｜ 步骤 {step_idx}/{total_steps} ｜ 特征数：{feature_count}{fold_text}{candidate_text}"
        )
        best = state.get("best")
        best_text = "当前最佳：暂无"
        if best:
            best_text = (
                f"当前最佳：{best.get('stage')} ｜ 特征数={best.get('n_features')} ｜ "
                f"Sen={best.get('Sen', np.nan):.3f} ｜ AUC={best.get('AUC', np.nan):.3f}"
            )
        detail_box.caption(
            f"总进度：{progress:.0%} ｜ 已耗时：{format_elapsed_seconds(elapsed)} ｜ "
            f"预计剩余：{format_elapsed_seconds(eta) if pd.notna(eta) else '计算中'} ｜ {best_text}"
        )
        if state["logs"]:
            log_box.code("\n".join(state["logs"][-30:]), language="text")

    def callback(event):
        event = event or {}
        if event.get("event") == "fold_complete":
            state["completed_units"] += 1
        elif event.get("event") == "step_complete":
            metrics = event.get("metrics") or {}
            score = metric_value(metrics, "AUC")
            current = {
                "stage": event.get("stage"),
                "n_features": event.get("current_feature_count"),
                "Sen": metric_value(metrics, "Sen"),
                "AUC": metric_value(metrics, "AUC"),
                "F1": metric_value(metrics, "F1"),
                "score": score if pd.notna(score) else metric_value(metrics, "Sen"),
            }
            best = state.get("best")
            if best is None or (pd.notna(current["score"]) and current["score"] > best.get("score", -np.inf)):
                state["best"] = current
            state["logs"].append(
                f"[{event.get('stage')}] 特征数={event.get('current_feature_count')}, "
                f"Sen={current['Sen']:.3f}, AUC={current['AUC']:.3f}, F1={current['F1']:.3f}"
            )
        elif event.get("event") == "error":
            state["last_error"] = event
            state["logs"].append(
                f"[错误] {event.get('stage')} 步骤 {event.get('step_idx')}/{event.get('total_steps')} "
                f"特征数={event.get('current_feature_count')}：{event.get('error', '未知错误')}"
            )
        render(event)

    return state, callback


def request_scroll_to_top():
    st.session_state["_scroll_to_top"] = True
    st.session_state["_scroll_token"] = time.time()


def request_scroll_to_workflow():
    st.session_state["_scroll_to_workflow"] = True
    st.session_state["_scroll_workflow_token"] = time.time()


def scroll_to_top_if_needed():
    if not st.session_state.pop("_scroll_to_top", False):
        return

    token = st.session_state.get("_scroll_token", time.time())

    components.html(
        f"""
        <script>
        const token = "{token}";

        function scrollToTopOnce() {{
            try {{
                const doc = window.parent.document;

                doc.documentElement.style.scrollBehavior = "auto";
                doc.body.style.scrollBehavior = "auto";

                window.parent.scrollTo(0, 0);
                doc.documentElement.scrollTop = 0;
                doc.body.scrollTop = 0;

                const candidates = [
                    doc.querySelector('[data-testid="stAppViewContainer"]'),
                    doc.querySelector('[data-testid="stMain"]'),
                    doc.querySelector('[data-testid="stMainBlockContainer"]'),
                    doc.querySelector('section.main'),
                    doc.querySelector('.block-container')
                ];

                for (const el of candidates) {{
                    if (el) {{
                        el.scrollTop = 0;
                    }}
                }}

                const anchor = doc.getElementById("app-top-anchor");
                if (anchor) {{
                    anchor.scrollIntoView({{ block: "start", behavior: "auto" }});
                }}
            }} catch(e) {{}}
        }}

        setTimeout(scrollToTopOnce, 120);
        </script>
        """,
        height=0,
    )


def scroll_to_workflow_if_needed():
    if not st.session_state.pop("_scroll_to_workflow", False):
        return

    token = st.session_state.get("_scroll_workflow_token", time.time())
    components.html(
        f"""
        <script>
        const token = "{token}";
        setTimeout(function() {{
            try {{
                const doc = window.parent.document;
                const anchor = doc.getElementById("workflow-anchor");
                if (anchor) {{
                    anchor.scrollIntoView({{ block: "start", behavior: "smooth" }});
                }}
            }} catch(e) {{}}
        }}, 140);
        </script>
        """,
        height=0,
    )


def normalize_current_step_idx(steps=None):
    steps = steps or active_steps()
    total_steps = max(len(steps), 1)
    idx = st.session_state.get("current_step_idx", 0)
    try:
        idx = int(idx)
    except (TypeError, ValueError):
        idx = 0
    safe_idx = min(max(idx, 0), total_steps - 1)
    st.session_state["current_step_idx"] = safe_idx
    return safe_idx


def current_step():
    steps = active_steps()
    idx = normalize_current_step_idx(steps)
    return steps[idx]


def set_current_step_state(step_idx, validate_prior=True):
    if validate_prior:
        ok, message = can_jump_to(step_idx)
        if not ok:
            if message:
                st.info(message)
            return False
    steps = active_steps()
    st.session_state["current_step_idx"] = min(max(int(step_idx), 0), max(len(steps) - 1, 0))
    request_scroll_to_top()
    return True


def go_to_step(step_idx, validate_prior=True):
    old_idx = st.session_state.get("current_step_idx")
    _workflow_debug(
        "GO_TO_STEP_START",
        requested_index=step_idx,
        validate_prior=validate_prior,
        old_index=old_idx,
    )
    state_set = set_current_step_state(step_idx, validate_prior=validate_prior)
    if not state_set:
        return
    steps = active_steps()
    new_idx = st.session_state.get("current_step_idx")
    target_step_id = steps[new_idx]["id"] if steps else None
    _workflow_debug(
        "GO_TO_STEP_AFTER_INDEX_SET",
        step_id=target_step_id,
        requested_index=step_idx,
        validate_prior=validate_prior,
        old_index=old_idx,
        new_index=new_idx,
    )


def handle_step_query_param():
    return


def handle_page_query_param():
    return


def enter_workflow():
    st.session_state["page_mode"] = "workflow"
    st.session_state["current_view"] = "modeling"


def return_home():
    st.session_state["page_mode"] = "home"
    st.session_state["current_view"] = "dashboard"


def workflow_return_home_callback():
    _perf_event("navigation", "workflow.return_home")
    st.session_state["current_view"] = "dashboard"
    st.session_state["page_mode"] = "home"


def mark_step_completed(step_id):
    st.session_state["completed_steps"].add(step_id)
    st.session_state["step_errors"].pop(step_id, None)


def validate_step(step_id):
    raw_df = st.session_state.get("raw_df")
    clean_df = st.session_state.get("clean_df")
    feature_cols = st.session_state.get("feature_columns") or st.session_state.get("selected_features") or []
    target_col = st.session_state.get("target_column")

    if step_id == "upload":
        ok = raw_df is not None and raw_df.shape[0] > 0 and raw_df.shape[1] >= 2
        return ok, "" if ok else "请先上传 Excel 或 CSV 数据。"
    if step_id == "task":
        return bool(st.session_state.get("task_mode")), "" if st.session_state.get("task_mode") else "请先选择研究任务。"
    if step_id == "qc":
        ok = st.session_state.get("qc_completed") and len(st.session_state.get("qc_numeric_columns", [])) > 0 and st.session_state.get("missing_summary") is not None
        return ok, "" if ok else "数据质控尚未完成，请检查数据是否成功读取。"
    if step_id == "medical_config":
        if st.session_state.get("task_mode") == "standard":
            if not target_col:
                return False, "请先选择结局变量。"
            return True, ""
        if not target_col or len(feature_cols) < 2:
            return False, "请先选择结局变量和至少 2 个建模特征。"
        role_df = st.session_state.get("variable_role_df")
        if role_df is not None and not st.session_state.get("force_include_id", False):
            id_included = role_df[(role_df["用户确认角色"] == "患者 ID") & (role_df["是否纳入模型"] == True)]
            if len(id_included) > 0:
                return False, "ID 列不应纳入模型；如确需纳入，请勾选强制确认。"
        return True, ""
    if step_id == "missing":
        ok = clean_df is not None and clean_df.shape[0] > 0 and clean_df.shape[1] > 1
        return ok, "" if ok else "缺失值处理后数据为空，请调整处理策略。"
    if step_id == "candidate_features":
        candidates = st.session_state.get("candidate_features") or st.session_state.get("candidate_feature_set") or []
        ok = len(candidates) >= 2
        return ok, "" if ok else "请先构建至少 2 个候选特征。"
    if step_id == "model_config":
        cfg = st.session_state.get("pending_train_config") or {}
        models = cfg.get("model_names") or st.session_state.get("train_model_names") or []
        cv_folds = int(cfg.get("cv_folds") or st.session_state.get("cv_folds", 3))
        ok = len(models) >= 1 and cv_folds >= 2 and len(feature_cols) > 0 and bool(target_col)
        return ok, "" if ok else "请至少选择 1 个模型，并确认 CV 折数、建模变量和目标变量。"
    if step_id == "training":
        trained = st.session_state.get("trained_models") or {}
        metrics = st.session_state.get("model_metrics")
        ok = bool(trained) and metrics is not None and len(metrics) > 0
        return ok, "" if ok else "请先完成模型训练，确保至少一个模型训练成功。"
    if step_id == "model_compare":
        metrics = st.session_state.get("model_metrics")
        ok = metrics is not None and len(metrics) > 0
        return ok, "" if ok else "请先完成模型训练，生成模型对比结果。"
    if step_id == "best_model":
        ok = bool(st.session_state.get("best_model_name")) and st.session_state.get("model_metrics") is not None
        return ok, "" if ok else "请先完成模型训练并确认最佳模型。"
    if step_id == "feature_selection":
        final_selection = st.session_state.get("final_feature_selection")
        ok = bool(final_selection and final_selection.get("features"))
        return ok, "" if ok else "请先完成 RFE 或前向选择，形成最终特征子集。"
    if step_id == "interpretation":
        fi = st.session_state.get("feature_importance_df")
        ok = fi is not None and len(fi) > 0
        return ok, "" if ok else "当前模型暂未生成特征重要性，可跳过此步。"
    if step_id == "topk":
        fi = st.session_state.get("feature_importance_df")
        ok = fi is not None and len(fi) > 0
        return ok, "" if ok else "当前模型暂未生成特征重要性，可跳过此步。"
    if step_id == "clinical_eval":
        result_df = st.session_state.get("result_df")
        y_prob = get_probability_from_result(result_df)
        ok = result_df is not None and "y_true" in result_df and y_prob is not None
        return ok, "" if ok else "当前模型没有可用概率输出，可跳过此步。"
    if step_id == "external":
        choice = st.session_state.get("external_validation_choice")
        ok = (
            choice == "暂不使用，仅基于当前训练/测试数据生成报告"
            or st.session_state.get("external_predictions_df") is not None
            or "external" in st.session_state.get("skipped_steps", set())
        )
        return ok, "" if ok else "请选择是否使用外部验证集；如使用，请完成外部验证后继续。"
    if step_id == "report":
        metrics = st.session_state.get("model_results")
        if metrics is None:
            metrics = st.session_state.get("model_metrics")
        ok = metrics is not None and len(metrics) > 0 and bool(st.session_state.get("best_model_name"))
        return ok, "" if ok else "至少需要模型性能结果才能导出报告。"
    if step_id == "omics_upload":
        ok = raw_df is not None and raw_df.shape[0] > 0 and raw_df.shape[1] >= 3
        return ok, "" if ok else "请先上传包含样本、结局和组学特征的宽表。"
    if step_id == "omics_qc":
        ok = st.session_state.get("omics_qc_summary") is not None
        return ok, "" if ok else "请先完成组学数据质控。"
    if step_id == "omics_outcome":
        cfg = st.session_state.get("omics_config") or {}
        ok = bool(cfg.get("target_col")) and len(cfg.get("feature_cols") or []) >= 2
        return ok, "" if ok else "请先选择结局变量和至少 2 个蛋白/组学特征。"
    if step_id == "omics_preprocess":
        ok = st.session_state.get("omics_processed_df") is not None
        return ok, "" if ok else "请先应用组学标准化处理。"
    if step_id == "omics_prefilter":
        ok = len(st.session_state.get("omics_prefilter_features") or []) >= 2
        return ok, "" if ok else "请先完成特征预筛选，至少保留 2 个候选特征。"
    if step_id == "omics_lasso":
        ok = len(st.session_state.get("omics_lasso_features") or []) >= 1
        return ok, "" if ok else "请先运行 LASSO / Elastic Net，生成候选标志物。"
    if step_id == "omics_training":
        trained = st.session_state.get("trained_models") or {}
        metrics = st.session_state.get("model_metrics")
        ok = bool(trained) and metrics is not None and len(metrics) > 0
        return ok, "" if ok else "请先完成组学候选模型训练。"
    if step_id == "omics_compare":
        metrics = st.session_state.get("model_metrics")
        ok = metrics is not None and len(metrics) > 0
        return ok, "" if ok else "请先完成候选模型训练，生成过拟合诊断。"
    if step_id == "omics_interpretation":
        ok = st.session_state.get("omics_biomarker_table") is not None or st.session_state.get("feature_importance_df") is not None
        return ok, "" if ok else "当前尚未生成标志物解释结果，可跳过此步。"
    if step_id == "cm_partition":
        cfg = st.session_state.get("cm_config") or {}
        ok = bool(cfg.get("target_col")) and bool(cfg.get("fixed_features")) and bool(cfg.get("omics_features"))
        return ok, "" if ok else "请先完成变量分区，至少需要结局变量、固定临床特征和候选组学特征。"
    if step_id == "cm_fixed":
        ok = len(st.session_state.get("cm_fixed_features") or []) > 0
        return ok, "" if ok else "请至少确认 1 个固定临床特征。"
    if step_id == "cm_outcome":
        ok = st.session_state.get("cm_y_binary") is not None and st.session_state.get("cm_target_col")
        return ok, "" if ok else "请先完成二分类结局变量定义。"
    if step_id == "cm_preprocess":
        ok = st.session_state.get("cm_preprocess_ready") and st.session_state.get("cm_model_df") is not None
        return ok, "" if ok else "请先完成临床+组学预处理。"
    if step_id == "cm_screening":
        ok = len(st.session_state.get("cm_candidate_omics_pool") or []) > 0
        return ok, "" if ok else "请先完成组学特征筛选，生成候选组学特征池。"
    if step_id == "cm_modeling":
        ok = st.session_state.get("cm_modeling_results") is not None
        return ok, "" if ok else "请先完成临床基础模型与联合模型训练。"
    if step_id == "cm_feature_count":
        ok = st.session_state.get("cm_feature_count_results") is not None and st.session_state.get("cm_best_features")
        return ok, "" if ok else "请先完成总特征数 5-10 的模型比较。"
    if step_id == "cm_best_model":
        ok = st.session_state.get("cm_best_model") is not None and st.session_state.get("cm_best_features")
        return ok, "" if ok else "请先锁定最佳联合模型。"
    return True, ""


def workflow_next_callback():
    _perf_event("workflow_navigation", "workflow.next")
    step = current_step()
    step_id = step["id"]
    ok, message = validate_step(step_id)
    if not ok:
        st.session_state["step_errors"][step_id] = message
        return
    st.session_state["step_errors"].pop(step_id, None)
    mark_step_completed(step_id)
    current_index = st.session_state.get("current_step_idx", 0)
    if current_index < len(active_steps()) - 1:
        set_current_step_state(current_index + 1, validate_prior=False)


def workflow_prev_callback():
    _perf_event("workflow_navigation", "workflow.previous")
    if st.session_state.get("task_mode") == "quick" and st.session_state.get("quick_execution_path") == "auto":
        return
    current_index = st.session_state.get("current_step_idx", 0)
    if current_index <= 0:
        return
    set_current_step_state(current_index - 1, validate_prior=False)


def workflow_jump_callback(target_idx):
    _perf_event("workflow_navigation", "workflow.jump")
    if st.session_state.get("task_mode") == "quick" and st.session_state.get("quick_execution_path") == "auto":
        target_step_id = active_steps()[target_idx]["id"]
        job = get_active_quick_training_job()
        if target_step_id in {"upload", "medical_config", "missing"}:
            return
        if active_training_job_is_pending(job) and target_step_id != "training":
            return
    ok, message = can_jump_to(target_idx)
    if not ok:
        source_step_id = current_step()["id"]
        st.session_state["step_errors"][source_step_id] = message
        return
    set_current_step_state(target_idx, validate_prior=False)


def workflow_skip_callback():
    _perf_event("workflow_navigation", "workflow.skip")
    step = current_step()
    step_id = step["id"]
    if not step.get("optional"):
        st.session_state["step_errors"][step_id] = "当前步骤不可跳过。"
        return
    st.session_state["skipped_steps"].add(step_id)
    st.session_state["step_errors"].pop(step_id, None)
    current_index = st.session_state.get("current_step_idx", 0)
    if current_index < len(active_steps()) - 1:
        set_current_step_state(current_index + 1, validate_prior=False)


def workflow_reset_callback():
    _perf_event("workflow_reset", "workflow.reset")
    if (
        st.session_state.get("task_mode") == "quick"
        and st.session_state.get("quick_execution_path") == "auto"
        and active_training_job_is_pending(get_active_quick_training_job())
    ):
        return
    clear_all_data()
    st.session_state["workflow_run_id"] = str(uuid.uuid4())
    st.session_state["active_training_job_id"] = None
    st.session_state["active_platform_task_id"] = None
    st.session_state["task_locked"] = False
    request_scroll_to_top()


def workflow_return_task_callback():
    _perf_event("workflow_navigation", "workflow.return_task")
    st.session_state["task_locked"] = False
    set_current_step_state(
        active_step_index_by_id("task"),
        validate_prior=False,
    )


def go_next():
    _workflow_debug("GO_NEXT_START")
    step = current_step()
    _workflow_debug("GO_NEXT_CURRENT_STEP", step_id=step["id"])
    ok, message = validate_step(step["id"])
    _workflow_debug("GO_NEXT_AFTER_VALIDATE", step_id=step["id"], validation_ok=ok, validation_message=message)
    if not ok:
        st.session_state["step_errors"][step["id"]] = message
        if message:
            st.info(message)
        return
    mark_step_completed(step["id"])
    _workflow_debug("GO_NEXT_AFTER_MARK_COMPLETED", step_id=step["id"])
    if st.session_state["current_step_idx"] < len(active_steps()) - 1:
        _workflow_debug(
            "GO_NEXT_BEFORE_GO_TO_STEP",
            step_id=step["id"],
            target_index=st.session_state["current_step_idx"] + 1,
        )
        go_to_step(st.session_state["current_step_idx"] + 1, validate_prior=False)


def go_prev():
    if st.session_state["current_step_idx"] > 0:
        go_to_step(st.session_state["current_step_idx"] - 1, validate_prior=False)


def skip_step():
    workflow_skip_callback()


def reset_analysis():
    workflow_reset_callback()


def can_jump_to(idx):
    if idx <= st.session_state["current_step_idx"]:
        return True, ""
    for prior_idx in range(idx):
        step = active_steps()[prior_idx]
        if step["id"] in st.session_state["completed_steps"] or step["id"] in st.session_state["skipped_steps"]:
            continue
        return False, f"请先完成前置步骤：{step['title']}"
    return True, ""


def jump_to_step(idx):
    go_to_step(idx)


def render_main_progress_bar():
    steps = active_steps()
    if not steps:
        return
    idx = normalize_current_step_idx(steps)
    total = len(steps)
    progress = stepped_progress_value(idx + 1, total)
    percent = int(round(progress * 100))
    st.markdown(
        f"""
<div class="main-progress-wrap">
  <div class="main-progress-meta">
    <span>当前进度 {idx + 1} / {total}</span>
    <span>{percent}%</span>
  </div>
  <div class="main-progress-track">
    <div class="main-progress-fill" style="width:{percent}%;"></div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_workflow_overview():
    steps = active_steps()
    if not steps:
        return
    idx = normalize_current_step_idx(steps)
    total = len(steps)
    progress = stepped_progress_value(idx + 1, total)
    percent = int(round(progress * 100))
    chips = ['<div class="stepper">']
    for step_idx, step in enumerate(steps):
        prefix = f"{step_idx + 1}"
        state_class = ""
        if step_idx == idx:
            state_class = " active"
        elif step["id"] in st.session_state["completed_steps"]:
            state_class = " done"
        elif step["id"] in st.session_state["skipped_steps"]:
            state_class = " skipped"
        can_go, _ = can_jump_to(step_idx)
        disabled_class = "" if can_go else " disabled"
        chips.append(f'<span class="step-chip{state_class}{disabled_class}">{prefix} {step_short_label(step)}</span>')
    chips.append("</div>")
    st.markdown(
        f"""
<div class="workflow-card">
  <div class="workflow-head">
    <div>
      <div class="workflow-title">建模流程</div>
      <div class="workflow-meta">按医学数据分析流程逐步完成配置、训练、验证与导出。</div>
    </div>
    <div class="workflow-meta">当前进度 {idx + 1} / {total} · {percent}%</div>
  </div>
  {"".join(chips)}
  <div class="main-progress-track">
    <div class="main-progress-fill" style="width:{percent}%;"></div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )


def metric_from_row(row, aliases):
    for name in aliases:
        if name in row and pd.notna(row.get(name)):
            return row.get(name)
    return np.nan


def format_metric_value(value):
    if pd.isna(value):
        return "N/A"
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return str(value)
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return str(value)


def render_dashboard_metric_cards(metrics_df=None, metrics=None, key_prefix="dashboard"):
    row = {}
    if metrics:
        row.update(metrics)
    if metrics_df is not None and not metrics_df.empty:
        best_name = st.session_state.get("best_model_name")
        work = metrics_df
        if best_name and "model_name" in work.columns and (work["model_name"] == best_name).any():
            row.update(work[work["model_name"] == best_name].iloc[0].to_dict())
        else:
            row.update(work.iloc[0].to_dict())
    specs = [
        ("AUROC", ["ROC-AUC", "AUC", "test_auc", "test_AUC", "valid_auc", "external_auc"]),
        ("AUPRC", ["AUPRC", "test_auprc", "test_AUPRC"]),
        ("Accuracy", ["Accuracy", "ACC", "test_ACC", "test_accuracy"]),
        ("F1", ["F1", "F1-score", "test_F1", "test_f1"]),
        ("Sensitivity", ["Sensitivity", "Recall", "Sen", "test_Sen", "test_sen"]),
        ("Specificity", ["Specificity", "Spe", "test_Spe", "test_spe"]),
    ]
    cols = st.columns(6)
    for col, (label, aliases) in zip(cols, specs):
        col.metric(label, format_metric_value(metric_from_row(row, aliases)))


STEP_HELP_TEXT = {
    "omics_lasso": "用于从大量蛋白或代谢物中筛出少量与结局最相关的候选标志物。LASSO 倾向于得到更少特征，Elastic Net 在特征相关性较强时更稳定。",
    "omics_training": "候选模型训练会在已经筛选出的标志物上比较多种算法，避免直接把全部高维特征放入模型造成明显过拟合。",
    "omics_compare": "候选模型需要同时看验证集表现和训练-验证差距。如果训练集明显好于验证集，模型可能只是记住了训练数据。",
    "omics_interpretation": "标志物解释用于查看最终入选特征的重要性、方向和稳定性，帮助判断结果是否具有医学解释价值。",
    "cm_screening": "联合建模会固定临床基础特征，只从组学特征中筛选新增信息，用于评估组学数据是否带来增益。",
    "cm_modeling": "这里会比较临床基础模型和临床+组学模型，观察新增组学特征是否真正提高预测能力。",
    "cm_feature_count": "特征数目比较用于控制最终模型复杂度。医学研究中 5-10 个总特征通常更利于解释和验证。",
    "cm_best_model": "最佳联合模型会同时展示固定临床特征和新增组学特征，便于形成论文中的最终模型说明。",
    "model_compare": "模型比较用于查看不同算法在同一数据拆分下的表现。医学预测模型通常不能只看 Accuracy，还要结合敏感度、特异度和 AUC。",
    "best_model": "最佳模型选择不是固定规则。可以按 AUC、F1、敏感度、特异度或综合评分选择，更贴近不同研究问题。",
    "clinical_eval": "阈值评估用于观察不同判定阈值下敏感度和特异度的变化，适合需要强调漏诊或误诊代价的临床场景。",
    "external": "外部验证使用另一批独立数据测试模型，更接近论文中对泛化能力的要求。没有外部队列时也可以生成报告，但需要在结论中说明限制。",
    "report": "报告汇总数据处理、模型性能、过拟合诊断和解释结果。用于论文或答辩时，建议补充数据来源和验证方案说明。",
}


STEP_METHOD_TIPS = {
    "omics_lasso": "推荐：先同时运行 LASSO 与 Elastic Net；如果入选特征过少，可适当放宽预筛选条件或优先查看 Elastic Net 结果。",
    "omics_training": "推荐：候选模型先从 Logistic、Elastic Net、线性 SVM 和树模型开始，暂不优先使用深度学习。",
    "omics_compare": "推荐：组学模型优先关注 AUC、AUPRC、Sensitivity、Specificity 和训练-验证 AUC 差距。",
    "cm_screening": "推荐：先用 LASSO 与 RF 并集形成候选池，再在特征数比较页压缩到 5-10 个总特征。",
    "cm_feature_count": "推荐：优先选择综合评分较高且过拟合风险不高的特征数，而不是单纯追求最高 AUC。",
    "model_compare": "推荐：医学预测模型不建议只看 Accuracy，应结合 AUC、Sensitivity、Specificity 与过拟合风险。",
    "best_model": "推荐：正式研究中优先选择性能稳定、过拟合风险较低且解释性较好的模型。",
    "external": "推荐：如准备论文投稿，尽量补充独立外部验证或清晰说明暂未验证的原因。",
    "report": "推荐：导出报告后补充研究背景、纳排标准和统计分析细节，便于形成论文方法部分。",
}


def render_step_help_and_tip(step_id):
    help_text = STEP_HELP_TEXT.get(step_id)
    if help_text:
        with st.expander("这一步是什么意思？", expanded=False):
            st.write(help_text)
    tip = STEP_METHOD_TIPS.get(step_id)
    if tip:
        st.markdown(f'<div class="method-tip">{tip}</div>', unsafe_allow_html=True)


def calculate_total_tasks(enable_cv=False, cv_folds=3, enable_model_compare=False, compare_model_names=None, compare_feature_selection_methods=None, top_k_list=None, selected_model_names=None):
    total_tasks = max(len(selected_model_names or []), 1)
    if enable_cv:
        total_tasks += int(cv_folds)
    if enable_model_compare:
        compare_model_names = compare_model_names or []
        compare_feature_selection_methods = compare_feature_selection_methods or []
        top_k_list = top_k_list or []
        combo_count = 0
        for method in compare_feature_selection_methods:
            combo_count += len(compare_model_names) * (max(len(top_k_list), 1) if method == "单因素TopK" else 1)
        total_tasks += combo_count * int(cv_folds)
    return max(total_tasks, 1)


def summary_values(df, target_col=None):
    if df is None:
        return 0, 0, 0.0, np.nan
    missing_rate = float(df.isna().sum().sum() / (df.shape[0] * max(df.shape[1], 1))) if df.size else 0
    positive_rate = np.nan
    if target_col and target_col in df.columns:
        y = df[target_col].dropna()
        if set(y.unique()).issubset({0, 1}):
            positive_rate = float((y == 1).mean())
    return df.shape[0], max(df.shape[1] - 1, 0), missing_rate, positive_rate


def query_dashboard_active_quick_job():
    user_id = current_user().get("id")
    if not user_id:
        return None
    return cloud_jobs.find_active_job_for_user(
        user_id,
        job_type="training",
        statuses=("queued", "running"),
        mode="quick_modeling",
    )


def timed_dashboard_image_data_uri(path_str):
    asset_name = Path(path_str).name or "unknown"
    return _perf_call(f"dashboard.image.{asset_name}", image_data_uri, path_str)


def render_home_page():
    active_job = _perf_call("dashboard.active_job_query", query_dashboard_active_quick_job)
    dashboard_renderer = render_dashboard_home_page
    dashboard_parameters = inspect.signature(dashboard_renderer).parameters
    if "active_job" not in dashboard_parameters:
        dashboard_renderer = importlib.reload(dashboard_page).render_home_page
        dashboard_parameters = inspect.signature(dashboard_renderer).parameters
    if "active_job" not in dashboard_parameters:
        return dashboard_renderer(navigate_to)
    return dashboard_renderer(
        navigate_to,
        start_new_modeling_callback,
        continue_active_task_callback,
        active_job=active_job,
        image_data_uri_func=timed_dashboard_image_data_uri,
    )


def handle_task_mode_change():
    _perf_event("task_mode_change", "task_mode_label")
    selected_label = st.session_state.get("task_mode_label")
    labels = [cfg["name"] for cfg in TASK_MODES.values()]
    keys = list(TASK_MODES.keys())
    if selected_label not in labels:
        return
    selected_key = keys[labels.index(selected_label)]
    _workflow_debug(
        "TASK_MODE_CALLBACK",
        step_id="task",
        selected_label=selected_label,
        mapped_task_mode=selected_key,
        previous_task_mode=st.session_state.get("task_mode"),
    )
    if selected_key == st.session_state.get("task_mode"):
        return
    if (
        st.session_state.get("task_mode") == "quick"
        and st.session_state.get("quick_execution_path") == "auto"
        and active_training_job_is_pending(get_active_quick_training_job())
    ):
        st.session_state["task_mode_label"] = TASK_MODES["quick"]["name"]
        st.session_state["step_errors"]["task"] = "快速建模任务正在执行，当前不能切换任务模式。"
        return
    _workflow_debug("TASK_MODE_CHANGE_DETECTED", step_id="task", mapped_task_mode=selected_key)
    _workflow_debug("BEFORE_CLEAR_ANALYSIS_RESULTS", step_id="task", mapped_task_mode=selected_key)
    clear_analysis_results()
    _workflow_debug("AFTER_CLEAR_ANALYSIS_RESULTS", step_id="task", mapped_task_mode=selected_key)
    st.session_state["completed_steps"] = set()
    st.session_state["skipped_steps"] = set()
    st.session_state["step_errors"] = {}
    st.session_state["active_training_job_id"] = None
    st.session_state["active_platform_task_id"] = None
    st.session_state["task_locked"] = False
    st.session_state["workflow_run_id"] = str(uuid.uuid4())
    st.session_state["task_mode"] = selected_key
    _workflow_debug("BEFORE_TASK_GO_TO_STEP", step_id="task", requested_index=0)
    set_current_step_state(0, validate_prior=False)


def confirm_task_and_continue():
    _perf_event("workflow_navigation", "task.confirm")
    step = current_step()
    _workflow_debug("TASK_CONFIRM_CALLBACK", step_id=step["id"])
    _workflow_debug("CONFIRM_TASK_START", step_id=step["id"])
    ok, message = validate_step(step["id"])
    if not ok:
        st.session_state["step_errors"][step["id"]] = message
        return
    st.session_state["task_locked"] = True
    _workflow_debug("AFTER_TASK_LOCKED", step_id="task")
    mark_step_completed("task")
    _workflow_debug("AFTER_TASK_COMPLETED", step_id="task")
    target_index = st.session_state["current_step_idx"] + 1
    _workflow_debug("BEFORE_GO_NEXT", step_id="task", target_index=target_index)
    set_current_step_state(target_index, validate_prior=False)


def confirm_upload_and_continue():
    _perf_event("workflow_navigation", "upload.confirm")
    ok, message = validate_step("upload")
    if not ok:
        st.session_state["step_errors"]["upload"] = message
        return
    st.session_state["step_errors"].pop("upload", None)
    mark_step_completed("upload")
    set_current_step_state(
        st.session_state["current_step_idx"] + 1,
        validate_prior=False,
    )


def quick_manual_path_callback():
    _perf_event("quick_path_change", "quick.manual")
    quick_job = get_active_quick_training_job()
    if active_training_job_is_pending(quick_job):
        st.session_state["step_errors"]["upload"] = "快速建模任务已提交，执行期间不能切换到手动配置。"
        return
    if quick_job and quick_job.get("status") in {"success", "failed", "cancelled"}:
        st.session_state["active_training_job_id"] = None
    st.session_state["quick_execution_path"] = "manual"
    st.session_state["step_errors"].pop("upload", None)
    mark_step_completed("upload")
    set_current_step_state(active_step_index_by_id("medical_config"), validate_prior=False)


def quick_return_dashboard_callback():
    _perf_event("navigation", "quick.return_dashboard")
    st.session_state["current_view"] = "dashboard"
    st.session_state["page_mode"] = "home"


def quick_refresh_job_status_callback():
    st.session_state["quick_job_refresh_count"] = st.session_state.get("quick_job_refresh_count", 0) + 1


def quick_show_job_details_callback():
    st.session_state["quick_job_details_expanded"] = True


def quick_cancel_queued_job_and_configure_callback():
    job = get_active_quick_training_job()
    if not job or job.get("status") != "queued":
        st.session_state["quick_job_action_message"] = "任务已被 Worker 领取，当前不能取消；可返回工作台让任务继续执行。"
        return
    user = current_user()
    if not user or not user.get("id"):
        return
    cancelled = cloud_jobs.cancel_job_for_user(job["job_id"], user["id"])
    if not cancelled:
        st.session_state["quick_job_action_message"] = "任务状态已变化，取消未成功。请刷新状态后重试。"
        return
    st.session_state["active_training_job_id"] = None
    st.session_state["quick_execution_path"] = "manual"
    st.session_state["quick_job_details_expanded"] = False
    st.session_state["quick_job_action_message"] = None
    mark_step_completed("upload")
    set_current_step_state(active_step_index_by_id("medical_config"), validate_prior=False)


def quick_continue_task_callback():
    job = get_active_quick_training_job()
    status = job.get("status") if job else None
    if st.session_state.get("quick_execution_path") == "auto":
        if status in {"queued", "running"}:
            set_current_step_state(active_step_index_by_id("training"), validate_prior=False)
        elif status == "success":
            target_step = "report" if st.session_state.get("training_completed") else "training"
            set_current_step_state(active_step_index_by_id(target_step), validate_prior=False)
        elif status in {"failed", "cancelled"}:
            st.session_state["quick_execution_path"] = None
            st.session_state["quick_auto_show_results"] = False
            set_current_step_state(active_step_index_by_id("upload"), validate_prior=False)


def quick_view_results_callback():
    job = get_active_quick_training_job()
    if not job or job.get("status") != "success":
        return
    results_ready = st.session_state.get("training_completed") or load_training_job_result_into_session(job)
    if not results_ready:
        return
    st.session_state["quick_auto_show_results"] = True
    set_current_step_state(active_step_index_by_id("training"), validate_prior=False)


def quick_open_report_callback():
    job = get_active_quick_training_job()
    if not job or job.get("status") != "success":
        return
    results_ready = st.session_state.get("training_completed") or load_training_job_result_into_session(job)
    if not results_ready:
        return
    set_current_step_state(active_step_index_by_id("report"), validate_prior=False)


def quick_retry_after_failure_callback():
    job = get_active_quick_training_job()
    if job and job.get("status") in {"queued", "running"}:
        return
    st.session_state["quick_execution_path"] = None
    st.session_state["quick_auto_show_results"] = False
    st.session_state["quick_job_details_expanded"] = False
    st.session_state["active_training_job_id"] = None
    set_current_step_state(active_step_index_by_id("upload"), validate_prior=False)


def render_workflow_page():
    _workflow_debug("WORKFLOW_PAGE_START")
    steps = active_steps()
    current_step_idx = normalize_current_step_idx(steps)
    completed_steps = st.session_state["completed_steps"]
    skipped_steps = st.session_state["skipped_steps"]
    step_can_jump = [can_jump_to(idx)[0] for idx in range(len(steps))]
    step_labels = [step_short_label(step) for step in steps]
    data_status = "数据已上传" if st.session_state["raw_df"] is not None else "未上传"
    model_status = "已训练" if st.session_state.get("training_completed") else "未训练"
    report_status = "已完成" if st.session_state.get("word_report_path") or st.session_state.get("excel_report_path") else "未完成"
    step_id = current_step()["id"]
    is_task_step = step_id == "task"
    is_upload_step = step_id == "upload"
    is_quick_mode = st.session_state.get("task_mode") == "quick"
    quick_execution_path = st.session_state.get("quick_execution_path")
    is_quick_upload = is_quick_mode and is_upload_step
    is_quick_auto = is_quick_mode and quick_execution_path == "auto"
    is_quick_auto_training = is_quick_auto and step_id == "training"
    quick_job = get_active_quick_training_job() if is_quick_mode and quick_execution_path == "auto" else None
    quick_job_pending = active_training_job_is_pending(quick_job)
    if is_quick_mode and quick_execution_path == "auto":
        for idx, step in enumerate(steps):
            if step["id"] in {"upload", "medical_config", "missing"}:
                step_can_jump[idx] = False
            elif quick_job_pending and step["id"] != "training":
                step_can_jump[idx] = False
    upload_step_ready = validate_step("upload")[0] if is_upload_step else True
    primary_action = (
        confirm_task_and_continue
        if is_task_step
        else confirm_upload_and_continue
        if is_upload_step
        else workflow_next_callback
    )
    shell_parameters = inspect.signature(render_workflow_shell).parameters
    active_task_dock_renderer = None if is_quick_auto_training else render_active_task_dock
    active_task_renderer_kwargs = (
        {"render_active_task_dock_func": active_task_dock_renderer}
        if "render_active_task_dock_func" in shell_parameters
        else {"render_active_task_status_func": lambda: None}
    )
    _workflow_debug(
        "WORKFLOW_PAGE_RESOLVED_STEP",
        step_id=step_id,
        resolved_current_step_idx=current_step_idx,
        active_step_ids=[step["id"] for step in steps],
    )
    _workflow_debug("BEFORE_WORKFLOW_SHELL", step_id=step_id)
    _perf_call(
        "workflow.shell",
        render_workflow_shell,
        brand_logo_html=mascot_img_html("mascot-logo"),
        brand_name=APP_NAME,
        brand_english_name=APP_ENGLISH_NAME,
        data_status=data_status,
        model_status=model_status,
        report_status=report_status,
        steps=steps,
        current_step_idx=current_step_idx,
        completed_steps=completed_steps,
        skipped_steps=skipped_steps,
        step_can_jump=step_can_jump,
        step_labels=step_labels,
        on_return_home=workflow_return_home_callback,
        on_step_click=workflow_jump_callback,
        **active_task_renderer_kwargs,
        render_privacy_notice_func=render_privacy_notice if step_id == "omics_upload" else None,
        render_current_step_func=lambda: render_current_step_safely(
            lambda: _perf_call("workflow.current_step", render_current_step_page, step_id)
        ),
        on_prev=workflow_prev_callback,
        on_primary=primary_action,
        on_reset=workflow_reset_callback,
        prev_disabled=current_step_idx == 0,
        primary_disabled=(current_step_idx == len(steps) - 1) or (not upload_step_ready),
        reset_disabled=quick_job_pending,
        show_prev=not is_quick_auto,
        show_primary=not is_quick_upload and not is_quick_auto,
        show_restart=not is_quick_auto_training,
        primary_label="确认任务并继续" if is_task_step else "下一步",
        primary_uses_on_click=True,
    )
    _workflow_debug("AFTER_WORKFLOW_SHELL", step_id=step_id)
    _workflow_debug("WORKFLOW_PAGE_END", step_id=step_id)


def render_current_task_card():
    steps = active_steps()
    idx = normalize_current_step_idx(steps)
    current = steps[idx] if steps else {"title": "研究任务", "desc": "按医学数据分析流程完成配置、训练、验证与导出。"}
    task_cfg = TASK_MODES.get(st.session_state.get("task_mode", "quick"), TASK_MODES["quick"])
    st.markdown(
        f"""
<div class="workbench-panel">
  <div class="workbench-panel-head">
    <div>
      <div class="workbench-title">本次建模流程</div>
      <div class="workbench-desc">按医学数据分析流程完成配置、训练、验证与导出。</div>
    </div>
    <div class="workbench-progress">当前步骤 {idx + 1} / {len(steps)}</div>
  </div>
  <div class="workbench-meta">
    <div class="meta-cell">
      <div class="meta-label">当前任务</div>
      <div class="meta-value">{task_cfg["name"]}</div>
    </div>
    <div class="meta-cell">
      <div class="meta-label">当前步骤</div>
      <div class="meta-value">{current["title"]}</div>
    </div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )

def render_privacy_notice():
    st.markdown(
        f"""
<div class="privacy-notice">
  <div class="privacy-icon">盾</div>
  <div>
    <strong>隐私提示：</strong>请勿上传姓名、身份证号、住院号、手机号等可识别个人身份的信息，建议完成本地脱敏后再使用。
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_summary_cards(df):
    target_col = st.session_state.get("target_column")
    n, p, missing_rate, positive_rate = summary_values(df, target_col)
    cols = st.columns(4)
    cols[0].metric("样本量", n)
    cols[1].metric("特征数", p)
    cols[2].metric("缺失率", f"{missing_rate:.1%}")
    cols[3].metric("目标变量阳性率", "N/A" if pd.isna(positive_rate) else f"{positive_rate:.1%}")


def render_column_cleaning_report():
    report = st.session_state.get("column_cleaning_report")
    if report is None or len(report) == 0:
        return
    st.markdown("### 列名清洗结果")
    summary_cols = st.columns(5)
    summary_cols[0].metric("总列数", len(report))
    summary_cols[1].metric("修改列数", int(report["changed"].sum()))
    summary_cols[2].metric("去除空格列数", int((report["has_leading_space"] | report["has_trailing_space"]).sum()))
    summary_cols[3].metric("重复列处理数", int(report["is_duplicate_after_cleaning"].sum()))
    summary_cols[4].metric("中文列名保留数", int(report["is_chinese_preserved"].sum()))

    if bool(report["is_duplicate_after_cleaning"].any()):
        st.info("清洗后存在重复列名，已自动添加 __dup 后缀。")
    if not bool((report["has_leading_space"] | report["has_trailing_space"] | report["is_duplicate_after_cleaning"]).any()):
        st.info("当前文件未检测到前后空格或重复列。")

    c1, c2, c3, c4 = st.columns([1, 1, 1, 2])
    only_changed = c1.checkbox("只看发生变化的列", key="col_report_changed")
    only_spaces = c2.checkbox("只看有空格的列", key="col_report_spaces")
    only_dupes = c3.checkbox("只看重复列", key="col_report_dupes")
    query = c4.text_input("搜索列名", key="col_report_search")

    filtered = report.copy()
    if only_changed:
        filtered = filtered[filtered["changed"]]
    if only_spaces:
        filtered = filtered[filtered["has_leading_space"] | filtered["has_trailing_space"]]
    if only_dupes:
        filtered = filtered[filtered["is_duplicate_after_cleaning"]]
    if query:
        mask = filtered["original_column"].str.contains(query, case=False, na=False) | filtered["final_column"].str.contains(query, case=False, na=False)
        filtered = filtered[mask]
    render_dataframe(safe_display_df(filtered), key="column_cleaning_report", height=300, hide_index=True)

    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        report.to_excel(writer, sheet_name="column_cleaning_report", index=False)
    st.download_button(
        "下载列名清洗映射表 Excel",
        data=buffer.getvalue(),
        file_name=f"{EXPORT_PREFIX}_column_cleaning_report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key="download_column_cleaning_report",
    )


def preview_dataframe(df, label, key_prefix):
    if df is None:
        return
    cols = df.columns.tolist()
    if len(cols) > 30:
        st.info("当前为高维数据，默认仅展示部分列，不影响后续建模。")
        default_cols = cols[:20]
        state_key = f"{key_prefix}_preview_cols"
        if state_key not in st.session_state:
            st.session_state[state_key] = default_cols
        b1, b2, b3, b4 = st.columns(4)
        if b1.button("显示前 20 列", key=f"{key_prefix}_first20"):
            st.session_state[state_key] = cols[:20]
        if b2.button("显示数值列", key=f"{key_prefix}_numeric"):
            st.session_state[state_key] = df.select_dtypes(include=["number"]).columns.tolist()[:30]
        target_col = st.session_state.get("target_column")
        feature_cols = [col for col in (st.session_state.get("feature_columns") or st.session_state.get("selected_features") or cols) if col in cols and col != target_col]
        if b3.button("目标列 + 前 20 个特征", key=f"{key_prefix}_target_features"):
            st.session_state[state_key] = ([target_col] if target_col in cols else []) + feature_cols[:20]
        if b4.button("清空选择", key=f"{key_prefix}_clear"):
            st.session_state[state_key] = []
        selected_cols = st.multiselect("选择预览列", options=cols, key=state_key)
        if not selected_cols:
            st.caption("未选择预览列。")
            return
    else:
        selected_cols = cols
    st.caption(label)
    render_dataframe(safe_display_df(df[selected_cols].head(10)), key=f"{key_prefix}_preview_table", height=300)


def infer_task_type(df, target_col, task_option):
    if task_option == "分类任务":
        return "分类"
    if task_option == "回归任务":
        return "回归"
    y = df[target_col].dropna()
    return "分类" if y.nunique() <= 10 and y.nunique() < len(y) * 0.5 else "回归"


def get_probability_from_result(result_df):
    if result_df is None:
        return None
    if "y_proba" in result_df.columns:
        return result_df["y_proba"]
    return None


def update_medical_outputs():
    result_df = st.session_state.get("result_df")
    task_type = st.session_state.get("current_task_type")
    if task_type != "分类" or result_df is None or "y_true" not in result_df or "y_pred" not in result_df:
        return
    y_prob = get_probability_from_result(result_df)
    clinical = compute_binary_clinical_metrics(result_df["y_true"], result_df["y_pred"], y_prob)
    st.session_state["clinical_metrics"] = clinical
    if y_prob is not None:
        threshold_df = generate_threshold_table(result_df["y_true"], y_prob)
        st.session_state["threshold_table"] = threshold_df
        if st.session_state.get("applied_threshold") is None:
            default_threshold = 0.5
            y_pred_threshold = (pd.Series(y_prob).astype(float) >= default_threshold).astype(int)
            st.session_state["applied_threshold"] = default_threshold
            st.session_state["applied_threshold_source"] = "默认 0.5"
            st.session_state["selected_threshold"] = default_threshold
            st.session_state["selected_threshold_source"] = "默认 0.5"
            st.session_state["threshold_metrics"] = compute_binary_clinical_metrics(result_df["y_true"], y_pred_threshold, y_prob)
            st.session_state["threshold_confusion_matrix_df"] = build_confusion_matrix_df(result_df["y_true"], y_pred_threshold)
            st.session_state["threshold_comparison_df"] = pd.DataFrame([
                threshold_row(0.5, result_df["y_true"], y_prob),
                threshold_row(default_threshold, result_df["y_true"], y_prob),
            ])
        st.session_state["figures_dict"]["roc_curve_medical"] = plot_roc_curve_medical(result_df["y_true"], y_prob)
        st.session_state["figures_dict"]["pr_curve"] = plot_pr_curve(result_df["y_true"], y_prob)
        st.session_state["figures_dict"]["calibration_curve"] = plot_calibration_curve(result_df["y_true"], y_prob)
        thresholds = np.round(np.arange(0.01, 1.0, 0.01), 2)
        dca_df = calculate_net_benefit(result_df["y_true"], y_prob, thresholds)
        st.session_state["figures_dict"]["dca_curve"] = plot_dca_curve(dca_df)


def auto_detect_target_column(df):
    return suggest_default_target_col(df)


def run_quick_medical_analysis(target_col):
    existing_job = get_active_quick_training_job()
    if active_training_job_is_pending(existing_job):
        st.session_state["quick_execution_path"] = "auto"
        set_current_step_state(active_step_index_by_id("training"), validate_prior=False)
        return existing_job
    if not quick_job_service.worker_is_ready_for_quick_job(st.session_state):
        return
    user_id = current_user().get("id")
    if not user_id:
        st.session_state["quick_worker_error"] = "请先登录后再提交训练任务。"
        return
    workflow_run_id = ensure_workflow_run_id()
    df = st.session_state.get("working_df")
    if df is None:
        df = st.session_state.get("raw_df")
    if df is None or target_col not in df.columns:
        st.info("无法执行快速分析：请先上传数据并确认目标变量。")
        return
    target_ok, target_message, _ = validate_target_column(df, target_col, "quick")
    if not target_ok:
        st.info(target_message)
        return
    idempotency_key = quick_idempotency_key(user_id, workflow_run_id)
    existing_job = cloud_jobs.get_job_by_idempotency_for_user(user_id, idempotency_key)
    if existing_job:
        continue_active_task_callback(existing_job["job_id"], existing_job["status"])
        return existing_job
    numeric_columns = df.select_dtypes(include=["number"]).columns.tolist()
    quick_features = [col for col in numeric_columns if col != target_col]
    if len(quick_features) >= 2:
        platform_task_id = ensure_platform_task(target_col=target_col)
        quick_task_type = "分类" if df[target_col].dropna().nunique() <= 10 else "回归"
        quick_models = ["Random Forest Classifier"] if quick_task_type == "分类" else ["Random Forest Regressor"]
        st.session_state["selected_features"] = quick_features
        st.session_state["feature_columns"] = quick_features
        st.session_state["target_column"] = target_col
        st.session_state["current_task_type"] = quick_task_type
        st.session_state["quick_auto_preprocessing_config"] = {
            "numeric_missing": "median",
            "categorical_missing": "most_frequent",
            "feature_selection": "none",
            "training_source": "raw_df",
        }
        job = create_training_job_from_session(
            df,
            quick_features,
            target_col,
            quick_task_type,
            quick_models,
            0.2,
            mode="quick_modeling",
            speed_mode="快速模式",
            enable_cv=True,
            cv_folds=5,
            feature_selection_method="不筛选",
            top_k=min(20, len(quick_features)),
            training_source="raw_df",
        )
        if job is None:
            return
        if job.get("_created"):
            task_stage("模型训练已入队", f"快速建模训练任务已创建：{job['job_id']}。", 45, status="pending",
                       feature_count=len(quick_features), model_candidates=quick_models)
        st.session_state["quick_execution_path"] = "auto"
        st.session_state["active_training_job_id"] = job["job_id"]
        st.session_state["active_platform_task_id"] = (
            (job.get("config") or {}).get("platform_task_id") or platform_task_id
        )
        st.session_state["quick_auto_show_results"] = False
        for completed_step_id in ("upload", "medical_config", "missing"):
            mark_step_completed(completed_step_id)
        set_current_step_state(active_step_index_by_id("training"), validate_prior=False)
        return job
    st.info("可用数值型建模特征不足，无法提交快速建模任务。")
    return
    try:
        clean_df, missing_summary = apply_missing_value_strategy(df, "中位数填充", "众数填充", 0.4)
        task_stage("数据预处理完成", "缺失值处理完成，准备确认目标变量与特征。", 25, target_column=target_col,
                   target_labels_summary=target_labels_summary(df, target_col))
        ok, message, profile = validate_target_column(clean_df, target_col, "quick")
        if not ok:
            st.info(message)
            return
        modeling_target = target_col
        if profile["kind"] in ["二分类", "多分类"] or not pd.api.types.is_numeric_dtype(clean_df[target_col]):
            clean_df, modeling_target, positive_class, encode_message = prepare_classification_target(
                clean_df,
                target_col,
                infer_positive_class(clean_df[target_col]),
                "__quick_target_binary__",
            )
            if encode_message:
                st.info(encode_message)
                return
            st.session_state["original_target_column"] = target_col
            st.session_state["positive_class"] = positive_class
        numeric_columns = clean_df.select_dtypes(include=["number"]).columns.tolist()
        excluded = {target_col, modeling_target, *infer_column_roles(clean_df)["likely_non_feature_cols"]}
        features = [c for c in numeric_columns if c not in excluded]
        if len(features) < 2:
            st.info("可用数值型建模特征不足，无法执行快速分析。")
            return
        ok, features, leakage_messages = validate_no_target_leakage(clean_df, features, modeling_target, infer_column_roles(clean_df).get("possible_id_cols", []))
        for leak_message in leakage_messages:
            st.info(leak_message)
        if not ok:
            st.error("检测到目标泄漏或没有可用建模特征，快速建模已停止。")
            return
        y = clean_df[modeling_target].dropna()
        task_type = "分类" if y.nunique() <= 10 and y.nunique() < len(y) * 0.5 else "回归"
        model_names = ["Random Forest Classifier"] if task_type == "分类" else ["Random Forest Regressor"]
        task_stage("模型训练开始", f"快速建模开始，候选模型 {len(model_names)} 个。", 45, status="running",
                   feature_count=len(features), model_candidates=model_names)
        record_feature_use("快速建模", "开始训练", "模型训练", {"feature_count": len(features)})
        with st.spinner("正在执行一键快速医学建模..."):
            start_time = time.time()
            result = train_multiple_models(clean_df, features, modeling_target, task_type, model_names, test_size=0.2, speed_mode="快速模式")
            if not result.get("trained_models") or result.get("model_metrics") is None or result["model_metrics"].empty:
                st.session_state["failed_models"] = result.get("failed_models", [])
                st.session_state["model_results"] = None
                st.session_state["report_ready"] = False
                st.error("快速建模未生成有效模型结果，请检查目标变量、特征列和样本量。")
                return
            best_artifacts = restore_original_class_labels(result["best_artifacts"])
            result["best_artifacts"] = best_artifacts
            cv_result_df, cv_summary_df = cross_validate_model(clean_df, features, modeling_target, task_type, result["best_model_name"], cv_folds=5, speed_mode="快速模式")
            main_fi = result.get("feature_importance_df") if result.get("feature_importance_df") is not None else best_artifacts.get("feature_importance_df")
            figures = {}
            if best_artifacts.get("confusion_matrix_df") is not None:
                figures["confusion_matrix"] = plot_confusion_matrix(best_artifacts["confusion_matrix_df"])
            if main_fi is not None:
                figures["feature_importance"] = plot_feature_importance(main_fi, 20)

            st.session_state["clean_df"] = clean_df
            st.session_state["missing_summary"] = missing_summary
            st.session_state["preprocessing_applied"] = True
            st.session_state["preprocessing_summary"] = {**missing_summary, "numeric_strategy": "中位数填充", "categorical_strategy": "众数填充", "missing_threshold": 0.4}
            refresh_dataframe_metadata(clean_df, "缺失值处理后数据 clean_df")
            st.session_state["target_column"] = modeling_target
            st.session_state["original_target_column"] = target_col
            st.session_state["positive_class"] = positive_class if "positive_class" in locals() else None
            st.session_state["selected_features"] = features
            st.session_state["feature_columns"] = features
            st.session_state["current_task_type"] = task_type
            st.session_state["cv_result_df"] = cv_result_df
            st.session_state["cv_summary_df"] = cv_summary_df
            train_config = {"model_names": model_names, "task_type": task_type, "test_size": 0.2, "speed_mode": "快速模式", "cv_folds": 5, "enable_cv": True}
            st.session_state["pending_train_config"] = train_config.copy()
            st.session_state["sample_risk"] = sample_size_risk_summary(clean_df, modeling_target, features) if task_type == "分类" and set(clean_df[modeling_target].dropna().unique()).issubset({0, 1}) else None
            st.session_state["best_model_selection_metric"] = "AUC 最高"
            finalize_training_state(
                result,
                clean_df,
                features,
                modeling_target,
                task_type,
                model_names,
                train_config["test_size"],
                train_config["speed_mode"],
                train_config["enable_cv"],
                train_config["cv_folds"],
                "clean_df",
                figures,
                [f"本次训练使用数据：clean_df，shape={clean_df.shape}"] + result.get("training_log", []),
                start_time,
            )
            metrics_summary = st.session_state.get("best_model_result") or {}
            task_stage("模型训练完成", "快速建模模型训练完成。", 75,
                       selected_model=st.session_state.get("best_model_name"), result_summary_json=metrics_summary)
            st.session_state["cv_result_df"] = cv_result_df
            st.session_state["cv_summary_df"] = cv_summary_df
            st.session_state["completed_steps"].update(["upload", "qc", "medical_config", "missing", "model_config", "training"])
            st.session_state["skipped_steps"].add("external")
            st.session_state["external_validation_choice"] = "暂不使用，仅基于当前训练/测试数据生成报告"
            st.session_state["external_validation_result"] = {"status": "skipped", "message": "快速建模默认不使用外部验证集。"}

            output_dir = create_report_output_dir("quick_report")
            doc_path = os.path.join(output_dir, f"{EXPORT_PREFIX}_Report_{time.strftime('%Y%m%d_%H%M')}.docx")
            try:
                generate_word_report(
                    doc_path,
                    dataset_info=st.session_state.get("dataset_info"),
                    task_info=st.session_state.get("task_info"),
                    metrics=st.session_state.get("clinical_metrics") or st.session_state.get("metrics"),
                    cv_summary_df=cv_summary_df,
                    feature_importance_df=main_fi,
                    medical_context=st.session_state.get("medical_context"),
                    missing_summary=st.session_state.get("preprocessing_summary") or missing_summary,
                    sample_risk=st.session_state.get("sample_risk"),
                    report_title=REPORT_TITLE,
                    logo_path=str(MASCOT_PATH) if MASCOT_PATH.exists() else None,
                )
                word_report_uri = storage_service.to_storage_uri(doc_path)
                st.session_state["word_report_path"] = word_report_uri
                task_stage("报告生成完成", "快速建模 Word 报告已生成。", 100, status="succeeded",
                           report_path=word_report_uri, result_dir=storage_service.to_storage_uri(output_dir), exported_report=1)
                record_feature_use("报告导出", "生成 Word 报告", "报告导出")
                st.success(f"一键快速医学建模完成，已生成 Word 报告：{Path(doc_path).name}")
            except Exception as report_exc:
                task_stage("模型训练完成", f"模型已完成，Word 报告暂未生成：{report_exc}", 90, status="succeeded",
                           result_dir=storage_service.to_storage_uri(output_dir))
                st.success("一键快速医学建模完成。")
                st.info(f"Word 报告暂未生成: {report_exc}")
            go_to_step(active_step_index_by_id("report"), validate_prior=False)
            st.rerun()
    except Exception as exc:
        task_stage("任务失败", str(exc)[:300], 100, status="failed", error_message=str(exc)[:500])
        st.error(f"一键快速医学建模失败: {exc}")
        st.exception(exc)


def render_step_intro(step_id, show_step_error=True):
    step = next(s for s in STEPS if s["id"] == step_id)
    st.markdown(
        f"""
<div class="step-section-header">
  <div class="step-title">{st.session_state['current_step_idx'] + 1:02d} {step['title']}</div>
  <div class="step-desc">{step['desc']}</div>
</div>
        """,
        unsafe_allow_html=True,
    )
    if show_step_error and step_id in st.session_state.get("step_errors", {}):
        message = st.session_state["step_errors"].get(step_id)
        if message:
            st.info(message)
    render_step_help_and_tip(step_id)


def render_task_page():
    _workflow_debug("TASK_PAGE_START", step_id="task")
    render_step_intro("task")

    with st.container(key="workflow_task_stage"):
        if st.session_state.get("task_locked"):
            st.button(
                "返回任务选择",
                key="btn_return_task_selection",
                on_click=workflow_return_task_callback,
            )
            return

        st.markdown(
            """
<div class="guide-card">
  <strong>本步要做什么？</strong>
  <span>选择本次医学建模任务，系统会收起不相关步骤。</span>
</div>
            """,
            unsafe_allow_html=True,
        )
        labels = [cfg["name"] for cfg in TASK_MODES.values()]
        keys = list(TASK_MODES.keys())
        task_captions = [
            "快速完成变量配置、模型训练、模型比较与报告导出。",
            "完成规范质控、建模评估、模型解释与外部验证。",
            "面向高维组学数据完成筛选、训练和标志物解释。",
            "固定临床特征并评估新增组学变量的预测增益。",
        ]
        current = st.session_state.get("task_mode", "quick")
        _workflow_debug("TASK_RADIO_BEFORE", step_id="task", radio_current_mode=current)
        selected_label = st.radio(
            "选择任务类型",
            labels,
            index=keys.index(current) if current in keys else 0,
            key="task_mode_label",
            captions=task_captions,
            on_change=handle_task_mode_change,
        )
        selected_key = keys[labels.index(selected_label)]
        _workflow_debug(
            "TASK_RADIO_AFTER",
            step_id="task",
            radio_returned_label=selected_label,
            current_task_mode=st.session_state.get("task_mode"),
            mapped_task_mode=selected_key,
            mode_changed=selected_key != st.session_state.get("task_mode"),
        )


def render_upload_page():
    _workflow_debug("UPLOAD_PAGE_START", step_id="upload")
    render_step_intro("upload", show_step_error=False)
    upload_step_ready, upload_validation_message = validate_step("upload")
    with st.container(key="workflow_upload_stage"):
        render_privacy_notice()
        tabs = st.tabs(["单文件建模", "多文件合并"])
        _workflow_debug("UPLOAD_TABS_CREATED", step_id="upload")

    with tabs[0]:
        single_upload_col, single_info_col = st.columns([5, 3], gap="large")
        with single_upload_col:
            with st.container(key="workflow_single_upload_panel"):
                st.markdown(
                    """
<div class="workflow-upload-lead">
  <div class="workflow-upload-lead-icon" aria-hidden="true">⇧</div>
  <div>
    <div class="workflow-upload-lead-title">拖拽文件到此处</div>
    <div class="workflow-upload-lead-copy">或点击选择文件</div>
  </div>
</div>
                    """,
                    unsafe_allow_html=True,
                )
                uploaded_file = st.file_uploader(
                    "上传单个 Excel 或 CSV 文件",
                    type=["xlsx", "xls", "csv"],
                    accept_multiple_files=False,
                    key="single_file_uploader",
                    label_visibility="collapsed",
                )
        with single_info_col:
            single_status = (
                "数据已读取，可进入下一步"
                if upload_step_ready
                else f"已选择：{uploaded_file.name}"
                if uploaded_file is not None
                else upload_validation_message
            )
            with st.container(key="workflow_single_upload_info"):
                st.markdown(
                    f"""
<div class="workflow-upload-info-title">上传状态</div>
<div class="workflow-upload-info-list">
  <div><span>隐私处理</span><strong>上传前移除个人身份信息</strong></div>
  <div><span>当前模式</span><strong>单文件建模</strong></div>
  <div class="workflow-upload-status"><span>上传状态</span><strong>{html.escape(single_status)}</strong></div>
</div>
                    """,
                    unsafe_allow_html=True,
                )
        if uploaded_file is not None:
            try:
                selected_sheet = None
                if uploaded_file.name.lower().endswith((".xlsx", ".xls")):
                    sheets = get_excel_sheet_names(uploaded_file)
                    selected_sheet = st.selectbox("选择工作表 sheet", sheets, key="single_selected_sheet")
                if st.button("上传并读取数据", key="btn_read_single"):
                    df = load_uploaded_file(uploaded_file, sheet_name=selected_sheet)
                    _, safe_name = platform.store_upload(uploaded_file.getvalue(), current_user()["id"], uploaded_file.name)
                    st.session_state["safe_storage_filename"] = safe_name
                    st.session_state["active_platform_task_id"] = None
                    set_current_dataframe(df, uploaded_file.name)
                    task_id = ensure_platform_task()
                    task_stage("文件读取完成", f"已读取文件 {uploaded_file.name}" + (f"，sheet={selected_sheet}" if selected_sheet else ""), 10)
                    record_feature_use("数据上传", "读取文件", "数据上传", {"filename": uploaded_file.name, "sheet": selected_sheet})
                    encoding_note = f"，编码 {df.attrs.get('source_encoding')}" if df.attrs.get("source_encoding") else ""
                    st.success(f"已读取 {uploaded_file.name}" + (f" / {selected_sheet}" if selected_sheet else "") + encoding_note)
            except Exception:
                st.error(
                    safe_app_error_message(
                        scenario="user_operation", stage="single_file_upload"
                    )
                )

    with tabs[1]:
        multi_upload_col, multi_info_col = st.columns([5, 3], gap="large")
        with multi_upload_col:
            with st.container(key="workflow_multi_upload_panel"):
                st.markdown(
                    """
<div class="workflow-upload-lead">
  <div class="workflow-upload-lead-icon" aria-hidden="true">⇧</div>
  <div>
    <div class="workflow-upload-lead-title">拖拽多个文件到此处</div>
    <div class="workflow-upload-lead-copy">或点击选择文件</div>
  </div>
</div>
                    """,
                    unsafe_allow_html=True,
                )
                uploaded_files = st.file_uploader(
                    "上传多个 Excel 或 CSV 文件",
                    type=["xlsx", "xls", "csv"],
                    accept_multiple_files=True,
                    key="multi_file_uploader",
                    label_visibility="collapsed",
                )
        with multi_info_col:
            multi_status = (
                "数据已读取，可进入下一步"
                if upload_step_ready
                else f"已选择：{len(uploaded_files)} 个文件"
                if uploaded_files
                else upload_validation_message
            )
            with st.container(key="workflow_multi_upload_info"):
                st.markdown(
                    f"""
<div class="workflow-upload-info-title">上传状态</div>
<div class="workflow-upload-info-list">
  <div><span>隐私处理</span><strong>上传前移除个人身份信息</strong></div>
  <div><span>当前模式</span><strong>多文件合并</strong></div>
  <div class="workflow-upload-status"><span>上传状态</span><strong>{html.escape(multi_status)}</strong></div>
</div>
                    """,
                    unsafe_allow_html=True,
                )
        if uploaded_files:
            if len(uploaded_files) < 2:
                st.info("多文件模式建议一次选择至少两个文件。")
            dataframes, file_names = [], []
            try:
                rows = []
                selected_sheets = {}
                for idx, uploaded in enumerate(uploaded_files):
                    sheet = None
                    if uploaded.name.lower().endswith((".xlsx", ".xls")):
                        sheet_names = get_excel_sheet_names(uploaded)
                        sheet = st.selectbox(f"{uploaded.name} 的工作表", sheet_names, key=f"multi_sheet_{idx}")
                    selected_sheets[uploaded.name] = sheet
                    df_file = load_uploaded_file(uploaded, sheet_name=sheet)
                    dataframes.append(df_file)
                    file_names.append(uploaded.name)
                    summary = summarize_dataframe(df_file)
                    rows.append({"文件名": uploaded.name, "工作表": sheet or "CSV", **summary})
                render_dataframe(pd.DataFrame(rows), key="multi_file_summary", height=220, hide_index=True)

                common_cols = get_common_columns(dataframes)
                unique_cols = get_unique_columns_by_file(dataframes, file_names)
                st.markdown("**共同变量**")
                st.write(common_cols if common_cols else "无共同变量")
                with st.expander("查看各文件独有变量", expanded=False):
                    for file_name, cols in unique_cols.items():
                        st.write(f"**{file_name}**: {cols if cols else '无'}")

                merge_tabs = st.tabs(["纵向合并", "横向合并"])
                with merge_tabs[0]:
                    st.caption("默认只保留所有表格共有列，并保留 source_file 字段，适合多中心队列纵向整合。")
                    if st.button("按共同变量纵向合并", key="btn_vertical_merge"):
                        if not common_cols:
                            st.info("多个表格没有共同变量，无法纵向合并。")
                        else:
                            merged_df = merge_tables_by_common_columns(dataframes, file_names)
                            merged_sheet_summary = "；".join(f"{name}:{selected_sheets.get(name) or 'CSV'}" for name in file_names)
                            st.session_state["safe_storage_filename"] = "；".join(
                                platform.store_upload(item.getvalue(), current_user()["id"], item.name)[1] for item in uploaded_files
                            )
                            st.session_state["active_platform_task_id"] = None
                            set_current_dataframe(merged_df, "multi_files_common_merge", "多表合并数据 merged_df")
                            st.session_state["selected_sheet_name"] = merged_sheet_summary
                            ensure_platform_task()
                            task_stage("文件读取完成", f"已纵向合并 {len(uploaded_files)} 个文件。", 10)
                            st.success("纵向合并完成。")
                with merge_tabs[1]:
                    key_columns = st.multiselect("选择 key column", options=common_cols, key="horizontal_key_columns")
                    if st.button("按 key column 横向合并", key="btn_horizontal_merge"):
                        if not key_columns:
                            st.info("请先选择一个或多个 key column。")
                        else:
                            merged_df = merge_tables_by_key(dataframes, key_columns)
                            merged_sheet_summary = "；".join(f"{name}:{selected_sheets.get(name) or 'CSV'}" for name in file_names)
                            st.session_state["safe_storage_filename"] = "；".join(
                                platform.store_upload(item.getvalue(), current_user()["id"], item.name)[1] for item in uploaded_files
                            )
                            st.session_state["active_platform_task_id"] = None
                            set_current_dataframe(merged_df, "multi_files_key_merge", "多表合并数据 merged_df")
                            st.session_state["selected_sheet_name"] = merged_sheet_summary
                            ensure_platform_task()
                            task_stage("文件读取完成", f"已按键合并 {len(uploaded_files)} 个文件。", 10)
                            st.success("横向合并完成。")
            except Exception:
                st.error(
                    safe_app_error_message(
                        scenario="user_operation", stage="multi_file_upload"
                    )
                )

    if st.session_state["raw_df"] is not None:
        render_summary_cards(st.session_state["raw_df"])
        preview_dataframe(st.session_state["raw_df"], "当前数据预览", "upload_current")
        if st.session_state.get("task_mode") == "quick":
            st.markdown("### 选择建模方式")
            st.caption("请选择直接提交自动训练，或进入医学变量与缺失值的手动配置流程。")
            target_guess = auto_detect_target_column(st.session_state["raw_df"])
            all_cols = st.session_state["raw_df"].columns.tolist()
            target_col = None
            if target_guess is None:
                st.info("无法自动识别目标变量，请先进入医学变量配置手动选择。")
            else:
                target_col = st.selectbox(
                    "确认快速分析目标变量",
                    options=all_cols,
                    index=all_cols.index(target_guess) if target_guess in all_cols else 0,
                    key="quick_target_column",
                )
                render_variable_recognition_summary(st.session_state["raw_df"], target_col)
            quick_job = get_active_quick_training_job()
            quick_job_pending = active_training_job_is_pending(quick_job)
            auto_col, manual_col = st.columns(2)
            with auto_col:
                st.button(
                    "任务已提交" if quick_job_pending else "一键快速医学建模",
                    key="btn_quick_medical_analysis",
                    type="primary",
                    use_container_width=True,
                    disabled=quick_job_pending or target_col is None,
                    on_click=run_quick_medical_analysis,
                    args=(target_col,),
                )
            with manual_col:
                st.button(
                    "手动配置后建模",
                    key="btn_quick_manual_modeling",
                    use_container_width=True,
                    disabled=quick_job_pending,
                    on_click=quick_manual_path_callback,
                )
            if st.session_state.get("quick_worker_error"):
                st.info(st.session_state["quick_worker_error"])
            if quick_job_pending:
                st.info("快速建模任务正在等待或执行中，不能同时进入手动配置。如需重新配置，请等待任务结束；本轮不会自动取消后台任务。")
                st.button(
                    "继续任务",
                    key="btn_quick_continue_job",
                    use_container_width=True,
                    on_click=quick_continue_task_callback,
                )
    _workflow_debug("UPLOAD_PAGE_BODY_DONE", step_id="upload")
    _workflow_debug("UPLOAD_PAGE_END", step_id="upload")


def render_omics_upload_page():
    render_step_intro("omics_upload")
    st.info("上传宽表 CSV / Excel：每行一个样本，每列一个蛋白、代谢物或其他组学特征；表中可同时包含分组变量、结局变量和临床协变量。")
    uploaded_file = st.file_uploader(
        "上传组学宽表",
        type=["xlsx", "xls", "csv"],
        accept_multiple_files=False,
        key="omics_file_uploader",
    )
    selected_sheet = None
    if uploaded_file is not None and uploaded_file.name.lower().endswith((".xlsx", ".xls")):
        selected_sheet = st.selectbox("选择工作表 sheet", get_excel_sheet_names(uploaded_file), key="omics_selected_sheet")
    if uploaded_file is not None and st.button("上传并读取组学数据", key="btn_read_omics", type="primary"):
        try:
            df = load_uploaded_file(uploaded_file, sheet_name=selected_sheet)
            _, safe_name = platform.store_upload(uploaded_file.getvalue(), current_user()["id"], uploaded_file.name)
            st.session_state["safe_storage_filename"] = safe_name
            st.session_state["active_platform_task_id"] = None
            set_current_dataframe(coerce_numeric_columns(df), uploaded_file.name, "组学原始数据 raw_df")
            ensure_platform_task()
            task_stage("文件读取完成", f"已读取组学文件 {uploaded_file.name}。", 10)
            mark_step_completed("omics_upload")
            st.success(f"已读取 {uploaded_file.name}")
            request_scroll_to_top()
        except Exception:
            st.error(
                safe_app_error_message(
                    scenario="user_operation", stage="omics_file_upload"
                )
            )
    if st.session_state.get("raw_df") is not None:
        render_summary_cards(st.session_state["raw_df"])
        preview_dataframe(st.session_state["raw_df"], "组学数据预览", "omics_upload_preview")


def compute_omics_qc_summary(df, target_col=None):
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    feature_like = [c for c in numeric_cols if c != target_col]
    missing_rate = df[feature_like].isna().mean() if feature_like else pd.Series(dtype=float)
    variance = df[feature_like].var(numeric_only=True) if feature_like else pd.Series(dtype=float)
    target_dist = {}
    positive_rate = np.nan
    negative_rate = np.nan
    if target_col and target_col in df.columns:
        target_dist = df[target_col].value_counts(dropna=False).to_dict()
        y = df[target_col].dropna()
        if set(y.unique()).issubset({0, 1}) and len(y) > 0:
            positive_rate = float((y == 1).mean())
            negative_rate = float((y == 0).mean())
    return {
        "样本量": int(df.shape[0]),
        "总特征数": int(len(feature_like)),
        "高缺失特征数": int((missing_rate > 0.3).sum()) if len(missing_rate) else 0,
        "低方差特征数": int((variance <= 1e-8).sum()) if len(variance) else 0,
        "常量特征数": int(sum(df[c].nunique(dropna=True) <= 1 for c in feature_like)),
        "重复样本数": int(df.duplicated().sum()),
        "目标变量分布": target_dist,
        "阳性比例": positive_rate,
        "阴性比例": negative_rate,
    }


def render_omics_qc_page():
    render_step_intro("omics_qc")
    df = st.session_state.get("raw_df")
    if df is None:
        st.info("请先上传组学数据。")
        return
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    target_guess = st.session_state.get("target_column") if st.session_state.get("target_column") in df.columns else suggest_default_target_col(df)
    target_col = st.selectbox("用于质控展示的目标变量", options=["暂不选择"] + df.columns.tolist(), index=(df.columns.tolist().index(target_guess) + 1 if target_guess in df.columns else 0), key="omics_qc_target")
    target_col = None if target_col == "暂不选择" else target_col
    summary = compute_omics_qc_summary(df, target_col)
    st.session_state["omics_qc_summary"] = summary
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("样本量", summary["样本量"])
    c2.metric("总特征数", summary["总特征数"])
    c3.metric("高缺失特征数", summary["高缺失特征数"])
    c4.metric("低方差/常量", summary["低方差特征数"] + summary["常量特征数"])
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("重复样本数", summary["重复样本数"])
    c6.metric("阳性比例", "N/A" if pd.isna(summary["阳性比例"]) else f"{summary['阳性比例']:.1%}")
    c7.metric("阴性比例", "N/A" if pd.isna(summary["阴性比例"]) else f"{summary['阴性比例']:.1%}")
    c8.metric("数值列", len(numeric_cols))
    missing = df[numeric_cols].isna().mean().sort_values(ascending=False).reset_index()
    missing.columns = ["特征", "缺失率"]
    render_dataframe(round_numeric_df(missing.head(30), 4), key="omics_qc_missing", height=260, hide_index=True)
    if target_col:
        st.markdown("### 目标变量分布")
        render_dataframe(pd.DataFrame(list(summary["目标变量分布"].items()), columns=["取值", "样本数"]), key="omics_target_dist", height=180, hide_index=True)
    mark_step_completed("omics_qc")


def render_omics_outcome_page():
    render_step_intro("omics_outcome")
    df = st.session_state.get("raw_df")
    if df is None:
        st.info("请先上传组学数据。")
        return
    all_cols = df.columns.tolist()
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    target_guess = st.session_state.get("target_column") if st.session_state.get("target_column") in all_cols else suggest_default_target_col(df)
    target_col = st.selectbox("结局变量 / 分组变量", options=all_cols, index=all_cols.index(target_guess) if target_guess in all_cols else 0, key="omics_target_col")
    id_options = ["无"] + all_cols
    default_id = suggest_default_id_col(df)
    default_batch = suggest_default_batch_col(df)
    sample_id_col = st.selectbox("样本 ID 列（可选）", options=id_options, index=id_options.index(default_id) if default_id in id_options else 0, key="omics_sample_id_col")
    batch_col = st.selectbox("批次效应字段（可选，当前仅记录入口）", options=id_options, index=id_options.index(default_batch) if default_batch in id_options else 0, key="omics_batch_col")
    include_clinical = st.checkbox("包含临床协变量", value=False, key="omics_include_clinical")
    non_feature_defaults = [target_col]
    if sample_id_col != "无":
        non_feature_defaults.append(sample_id_col)
    if batch_col != "无":
        non_feature_defaults.append(batch_col)
    roles = infer_column_roles(df)
    likely_non_feature = [c for c in roles["likely_non_feature_cols"] if c not in non_feature_defaults]
    exclude_cols = st.multiselect("排除非组学特征列", options=all_cols, default=list(dict.fromkeys(non_feature_defaults + likely_non_feature)), key="omics_exclude_cols")
    feature_options = [c for c in numeric_cols if c not in exclude_cols and c != target_col]
    default_features = feature_options[: min(len(feature_options), 500)]
    feature_cols = st.multiselect("蛋白/组学特征列", options=feature_options, default=default_features, key="omics_feature_cols")
    clinical_covariates = []
    if include_clinical:
        clinical_covariates = st.multiselect("临床协变量（将与组学特征一起建模）", options=[c for c in all_cols if c not in feature_cols and c not in exclude_cols and c != target_col], key="omics_clinical_covariates")
    st.session_state["omics_config"] = {
        "target_col": target_col,
        "sample_id_col": None if sample_id_col == "无" else sample_id_col,
        "batch_col": None if batch_col == "无" else batch_col,
        "include_clinical": include_clinical,
        "exclude_cols": exclude_cols,
        "feature_cols": sanitize_feature_columns(feature_cols + clinical_covariates, target_col),
        "clinical_covariates": clinical_covariates,
    }
    st.session_state["target_column"] = target_col
    st.session_state["selected_features"] = st.session_state["omics_config"]["feature_cols"]
    st.session_state["feature_columns"] = st.session_state["omics_config"]["feature_cols"]
    st.session_state["current_task_type"] = "分类"
    render_variable_recognition_summary(df, target_col, sample_id_col, batch_col, st.session_state["omics_config"]["feature_cols"])
    c1, c2, c3 = st.columns(3)
    c1.metric("候选组学特征", len(feature_cols))
    c2.metric("临床协变量", len(clinical_covariates))
    c3.metric("总建模特征", len(st.session_state["feature_columns"]))
    mark_step_completed("omics_outcome")


def apply_omics_preprocessing(df, feature_cols, target_col, log2_transform, zscore, impute_method):
    out = df.copy()
    X = out[feature_cols].apply(pd.to_numeric, errors="coerce")
    if log2_transform:
        min_val = X.min().min()
        shift = abs(min_val) + 1 if pd.notna(min_val) and min_val <= 0 else 1
        X = np.log2(X + shift)
    if impute_method == "KNN":
        imputed = KNNImputer(n_neighbors=5).fit_transform(X)
    elif impute_method == "最小值一半":
        X = X.copy()
        for col in X.columns:
            non_na = X[col].dropna()
            fill_val = (non_na.min() / 2) if len(non_na) else 0
            X[col] = X[col].fillna(fill_val)
        imputed = X.values
    else:
        imputed = SimpleImputer(strategy="median").fit_transform(X)
    X_processed = pd.DataFrame(imputed, columns=feature_cols, index=out.index)
    if zscore:
        X_processed = pd.DataFrame(StandardScaler().fit_transform(X_processed), columns=feature_cols, index=out.index)
    out.loc[:, feature_cols] = X_processed
    out = out.dropna(subset=[target_col]).copy()
    return out


def render_omics_preprocess_page():
    render_step_intro("omics_preprocess")
    df = st.session_state.get("raw_df")
    cfg = st.session_state.get("omics_config") or {}
    feature_cols = cfg.get("feature_cols") or []
    target_col = cfg.get("target_col")
    if df is None or not target_col or not feature_cols:
        st.info("请先完成分组与结局变量配置。")
        return
    c1, c2, c3, c4 = st.columns(4)
    log2_transform = c1.checkbox("Log2 转换", value=False, key="omics_log2")
    zscore = c2.checkbox("Z-score 标准化", value=True, key="omics_zscore")
    impute_method = c3.selectbox("缺失值填充", ["中位数", "KNN", "最小值一半"], key="omics_impute_method")
    c4.selectbox("批次效应处理", ["仅记录批次字段", "本版暂不校正"], key="omics_batch_method")
    if st.button("应用组学标准化处理", key="btn_apply_omics_preprocess", type="primary"):
        try:
            processed = apply_omics_preprocessing(df, feature_cols, target_col, log2_transform, zscore, impute_method)
            encoded, positive_class, encode_message = encode_binary_target(processed[target_col], infer_positive_class(processed[target_col]))
            modeling_target = target_col
            if encoded is not None:
                modeling_target = "__omics_target_binary__"
                processed[modeling_target] = encoded
                cfg["original_target_col"] = target_col
                cfg["target_col"] = modeling_target
                cfg["positive_class"] = positive_class
                st.session_state["omics_config"] = cfg
            elif encode_message:
                st.info(encode_message)
                return
            st.session_state["omics_processed_df"] = processed
            st.session_state["clean_df"] = processed
            st.session_state["current_df"] = processed.copy()
            st.session_state["preprocessing_applied"] = True
            st.session_state["target_column"] = modeling_target
            st.session_state["preprocessing_summary"] = {
                "before_shape": df.shape,
                "after_shape": processed.shape,
                "deleted_columns": [],
                "deleted_rows": int(df.shape[0] - processed.shape[0]),
                "remaining_missing": int(processed[feature_cols].isna().sum().sum()),
                "numeric_strategy": impute_method,
                "categorical_strategy": "不适用",
                "omics_log2": log2_transform,
                "omics_zscore": zscore,
                "batch_col": cfg.get("batch_col"),
            }
            mark_step_completed("omics_preprocess")
            st.success("组学标准化处理完成。")
        except Exception:
            st.error(
                safe_app_error_message(
                    scenario="user_operation", stage="omics_preprocessing"
                )
            )
    processed = st.session_state.get("omics_processed_df")
    if processed is not None:
        render_summary_cards(processed)
        preview_dataframe(processed[[target_col] + feature_cols[: min(10, len(feature_cols))]], "标准化后预览", "omics_processed_preview")


def benjamini_hochberg(p_values):
    p = pd.Series(p_values, dtype=float)
    ranked = p.rank(method="first")
    adjusted = p * len(p) / ranked
    return adjusted.clip(upper=1.0)


def render_omics_prefilter_page():
    render_step_intro("omics_prefilter")
    df = st.session_state.get("omics_processed_df")
    cfg = st.session_state.get("omics_config") or {}
    target_col = cfg.get("target_col")
    feature_cols = cfg.get("feature_cols") or []
    if df is None or not target_col or not feature_cols:
        st.info("请先完成组学标准化处理。")
        return
    c1, c2, c3, c4 = st.columns(4)
    missing_threshold = c1.slider("缺失率过滤阈值", 0.05, 0.80, 0.30, 0.05, key="omics_missing_filter")
    low_var_filter = c2.checkbox("低方差过滤", value=True, key="omics_low_var_filter")
    test_method = c3.selectbox("单因素检验", ["不使用", "ANOVA/F-test"], key="omics_univariate_test")
    use_fdr = c4.checkbox("FDR 校正", value=True, key="omics_use_fdr")
    top_n = st.slider("保留 Top N 特征", 20, max(20, min(1000, len(feature_cols))), min(200, max(20, len(feature_cols))), 10, key="omics_prefilter_top_n")
    if st.button("运行特征预筛选", key="btn_omics_prefilter", type="primary"):
        try:
            original = st.session_state.get("raw_df")
            missing_rate = original[feature_cols].isna().mean() if original is not None else df[feature_cols].isna().mean()
            kept = [c for c in feature_cols if missing_rate.get(c, 0) <= missing_threshold]
            if low_var_filter:
                variances = df[kept].var()
                kept = [c for c in kept if variances.get(c, 0) > 1e-8]
            score_rows = []
            if test_method != "不使用" and kept:
                y = df[target_col].astype(int)
                scores, p_values = f_classif(df[kept], y)
                adjusted = benjamini_hochberg(p_values) if use_fdr else pd.Series(p_values)
                for feature, score, p_value, fdr in zip(kept, scores, p_values, adjusted):
                    score_rows.append({"feature": feature, "f_score": score, "p_value": p_value, "fdr": fdr, "missing_rate": missing_rate.get(feature, 0)})
                score_df = pd.DataFrame(score_rows).sort_values(["fdr" if use_fdr else "p_value", "missing_rate"], ascending=[True, True])
                selected = score_df.head(top_n)["feature"].tolist()
            else:
                score_df = pd.DataFrame({"feature": kept, "missing_rate": [missing_rate.get(c, 0) for c in kept]})
                selected = kept[:top_n]
            st.session_state["omics_prefilter_df"] = score_df
            st.session_state["omics_prefilter_features"] = selected
            st.session_state["selected_features"] = selected
            st.session_state["feature_columns"] = selected
            mark_step_completed("omics_prefilter")
            st.success(f"预筛选完成，保留 {len(selected)} 个候选特征。")
        except Exception:
            st.error(
                safe_app_error_message(
                    scenario="user_operation", stage="omics_prefilter"
                )
            )
    if st.session_state.get("omics_prefilter_df") is not None:
        render_dataframe(round_numeric_df(st.session_state["omics_prefilter_df"].head(100), 4), key="omics_prefilter_table", height=320, hide_index=True)


def fit_sparse_logistic(df, feature_cols, target_col, penalty="l1", l1_ratio=None, positive_class=None, show_multiclass_selector=True):
    work_df = df[feature_cols + [target_col]].copy()
    work_df = work_df.dropna(subset=[target_col])

    y_raw = work_df[target_col]
    X = work_df[feature_cols].copy()
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    X = X.dropna(axis=1, how="all")
    selected_feature_cols = list(X.columns)

    if not selected_feature_cols:
        st.error("没有可用于 LASSO / Elastic Net 的数值型组学特征。")
        return None, pd.DataFrame()

    classes = pd.Series(y_raw).dropna().unique().tolist()
    if len(classes) < 2:
        st.error("目标变量至少需要包含 2 个类别，当前无法进行 LASSO / Elastic Net 筛选。")
        return None, pd.DataFrame()

    y_series = pd.Series(y_raw, index=work_df.index)
    if len(classes) == 2:
        if set(classes) <= {0, 1}:
            y = y_series.astype(int)
            positive_class = 1
        else:
            classes_sorted = sorted(classes, key=lambda x: str(x))
            positive_class = classes_sorted[-1] if positive_class is None else positive_class
            y = (y_series == positive_class).astype(int)
    else:
        if show_multiclass_selector:
            st.info("检测到当前目标变量包含多个类别。当前蛋白组标志物建模默认按二分类任务进行，请选择一个阳性类别进行 one-vs-rest 分析。")
            positive_class = st.selectbox(
                "选择阳性类别用于 one-vs-rest LASSO",
                options=classes,
                index=classes.index(st.session_state.get("omics_lasso_positive_class")) if st.session_state.get("omics_lasso_positive_class") in classes else 0,
                key="omics_lasso_positive_class_select",
            )
        elif positive_class is None:
            positive_class = classes[0]
        y = (y_series == positive_class).astype(int)

    st.session_state["omics_lasso_positive_class"] = positive_class
    if y.nunique() < 2:
        st.error("当前阳性类别选择后无法形成有效二分类，请重新选择阳性类别。")
        return None, pd.DataFrame()

    class_counts = y.value_counts()
    min_class_count = int(class_counts.min())
    cv_folds = min(5, min_class_count)
    if cv_folds < 2:
        st.error("阳性或阴性类别样本数过少，无法进行交叉验证 LASSO。请检查目标变量分组。")
        return None, pd.DataFrame()

    l1_ratios = None
    if penalty == "elasticnet":
        l1_ratios = [l1_ratio] if l1_ratio is not None else [0.1, 0.5, 0.9]

    model = LogisticRegressionCV(
        Cs=10,
        cv=cv_folds,
        penalty=penalty,
        solver="saga",
        scoring="roc_auc",
        class_weight="balanced",
        max_iter=5000,
        l1_ratios=l1_ratios,
        random_state=42,
        n_jobs=-1,
        refit=True,
    )
    from sklearn.pipeline import Pipeline
    pipe_steps = [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", model)]
    pipe = Pipeline(pipe_steps)
    pipe.fit(X[selected_feature_cols], y)
    coefs = pipe.named_steps["model"].coef_
    coef = coefs[0] if getattr(coefs, "ndim", 1) == 2 else coefs
    rows = []
    for feature, value in zip(selected_feature_cols, coef):
        if abs(value) > 1e-8:
            rows.append({
                "feature": feature,
                "coefficient": value,
                "abs_coefficient": abs(value),
                "importance": abs(value),
                "direction": "正相关" if value > 0 else "负相关",
                "positive_class": positive_class,
                "source_model": "LASSO Logistic" if penalty == "l1" else "Elastic Net Logistic",
            })
    coef_df = pd.DataFrame(rows)
    if coef_df.empty:
        st.info("LASSO / Elastic Net 当前未筛选出非零系数特征。可以尝试放宽预筛选条件、增加样本量，或改用 Elastic Net。")
        return pipe, coef_df
    coef_df = coef_df.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)
    coef_df["rank"] = range(1, len(coef_df) + 1)
    return pipe, coef_df


def estimate_sparse_stability(df, feature_cols, target_col, repeats, sample_fraction, positive_class=None):
    counts = pd.Series(0, index=feature_cols, dtype=float)
    usable_repeats = 0
    for idx in range(int(repeats)):
        sample = df.sample(frac=sample_fraction, replace=True, random_state=100 + idx)
        if sample[target_col].nunique(dropna=True) < 2:
            continue
        try:
            _, selected = fit_sparse_logistic(sample, feature_cols, target_col, "l1", positive_class=positive_class, show_multiclass_selector=False)
            for feature in selected.get("feature", []):
                counts.loc[feature] += 1
            usable_repeats += 1
        except Exception:
            continue
    denom = max(usable_repeats, 1)
    return pd.DataFrame({"feature": counts.index, "selection_frequency": counts.values / denom}).sort_values("selection_frequency", ascending=False)


def render_omics_lasso_page():
    render_step_intro("omics_lasso")
    df = st.session_state.get("omics_processed_df")
    target_col = (st.session_state.get("omics_config") or {}).get("target_col")
    feature_cols = st.session_state.get("omics_prefilter_features") or []
    if df is None or not target_col or not feature_cols:
        st.info("请先完成特征预筛选。")
        return
    target_classes = pd.Series(df[target_col]).dropna().unique().tolist()
    class_text = " / ".join(map(str, target_classes[:6]))
    if len(target_classes) > 6:
        class_text += " ..."
    st.markdown(
        f'<div class="compact-info">结局变量：{len(target_classes)} 类 · 类别：{class_text}</div>',
        unsafe_allow_html=True,
    )
    selected_positive_class = None
    if len(target_classes) > 2:
        st.markdown(
            '<div class="method-tip">检测到多分类结局。当前步骤将按 one-vs-rest 方式选择一个阳性类别进行筛选。</div>',
            unsafe_allow_html=True,
        )
        selected_positive_class = st.selectbox(
            "选择阳性类别用于 one-vs-rest LASSO",
            options=target_classes,
            index=target_classes.index(st.session_state.get("omics_lasso_positive_class")) if st.session_state.get("omics_lasso_positive_class") in target_classes else 0,
            key="omics_lasso_positive_class_select",
        )
        st.session_state["omics_lasso_positive_class"] = selected_positive_class
    c1, c2, c3 = st.columns(3)
    use_lasso = c1.checkbox("LASSO Logistic Regression", value=True, key="omics_use_lasso")
    use_enet = c2.checkbox("Elastic Net Logistic Regression", value=True, key="omics_use_enet")
    repeats = c3.slider("稳定性 bootstrap 次数", 5, 50, 15, 5, key="omics_stability_repeats")
    if st.button("运行 LASSO / Elastic Net 筛选", key="btn_omics_lasso", type="primary"):
        mode = "elasticnet_selection" if use_enet and not use_lasso else "lasso_selection"
        job = create_training_job_from_session(
            df,
            feature_cols,
            target_col,
            "分类",
            ["Random Forest Classifier"],
            0.2,
            mode=mode,
            use_lasso=bool(use_lasso),
            use_elasticnet=bool(use_enet),
            l1_ratio=0.5,
            max_selected_features=50,
            positive_class=selected_positive_class,
            stability_repeats=int(repeats),
            training_source="omics_lasso",
        )
        st.success(f"LASSO / ElasticNet 筛选任务已提交，Job ID：{job['job_id']}。")
        render_job_status(job["job_id"], load_training_result=True)
        return
        try:
            selected_tables = []
            fitted_model = None
            if use_lasso:
                lasso_model, lasso_df = fit_sparse_logistic(df, feature_cols, target_col, "l1", positive_class=selected_positive_class, show_multiclass_selector=False)
                if lasso_model is not None and lasso_df is not None and not lasso_df.empty:
                    fitted_model = lasso_model
                    selected_tables.append(lasso_df)
            if use_enet:
                enet_model, enet_df = fit_sparse_logistic(df, feature_cols, target_col, "elasticnet", l1_ratio=0.5, positive_class=selected_positive_class, show_multiclass_selector=False)
                if enet_model is not None and enet_df is not None and not enet_df.empty:
                    fitted_model = fitted_model or enet_model
                    selected_tables.append(enet_df)
            biomarker_df = pd.concat([x for x in selected_tables if x is not None and not x.empty], ignore_index=True) if selected_tables else pd.DataFrame()
            if biomarker_df.empty:
                st.session_state["omics_lasso_model"] = None
                st.session_state["omics_lasso_features"] = []
                st.session_state["omics_lasso_coef_df"] = None
                st.session_state["omics_biomarker_table"] = None
                st.session_state["step_errors"]["omics_lasso"] = "LASSO / Elastic Net 未筛选出非零系数特征，请调整参数后重新运行。"
                st.markdown(
                    '<div class="method-tip">LASSO 未筛选出可用标志物。后续训练不会默认使用全部高维特征，避免运行过慢或明显过拟合。</div>',
                    unsafe_allow_html=True,
                )
                return
            positive_class = st.session_state.get("omics_lasso_positive_class")
            stability_df = estimate_sparse_stability(df, feature_cols, target_col, repeats, 0.8, positive_class=positive_class)
            biomarker_df = biomarker_df.merge(stability_df, on="feature", how="left")
            biomarker_df["stable_selected"] = biomarker_df["selection_frequency"].fillna(0) >= 0.5
            biomarker_df = biomarker_df.sort_values(["stable_selected", "selection_frequency", "importance"], ascending=[False, False, False]).reset_index(drop=True)
            biomarker_df["rank"] = range(1, len(biomarker_df) + 1)
            selected_features = biomarker_df["feature"].drop_duplicates().head(50).tolist()
            st.session_state["omics_lasso_model"] = fitted_model
            st.session_state["omics_lasso_coef_df"] = biomarker_df
            st.session_state["omics_biomarker_table"] = biomarker_df
            st.session_state["omics_stability_df"] = stability_df
            st.session_state["omics_lasso_features"] = selected_features
            st.session_state["selected_features"] = selected_features
            st.session_state["feature_columns"] = selected_features
            st.session_state["omics_lasso_summary"] = {
                "prefilter_features": len(feature_cols),
                "selected_features": len(selected_features),
                "stable_features": int(biomarker_df["stable_selected"].sum()),
                "method": "LASSO / Elastic Net Logistic Regression with CV",
                "positive_class": positive_class,
                "target_class_count": len(target_classes),
            }
            mark_step_completed("omics_lasso")
            if len(selected_features) > 50:
                st.info("当前候选标志物数量较多，建议进一步压缩特征或使用外部验证确认稳定性。")
            st.success(f"筛选完成，进入候选模型训练的标志物数：{len(selected_features)}。当前阳性类别：{positive_class}")
        except Exception:
            st.error(
                safe_app_error_message(
                    scenario="user_operation", stage="omics_sparse_selection"
                )
            )
    if st.session_state.get("omics_biomarker_table") is not None:
        summary = st.session_state.get("omics_lasso_summary") or {}
        st.markdown(
            f'<div class="compact-info">LASSO 筛选状态：已生成候选标志物 · '
            f'目标类别数：{summary.get("target_class_count", len(target_classes))} · '
            f'阳性类别：{summary.get("positive_class", st.session_state.get("omics_lasso_positive_class"))}</div>',
            unsafe_allow_html=True,
        )
        show_cols = [c for c in ["rank", "feature", "coefficient", "importance", "direction", "selection_frequency", "stable_selected", "source_model"] if c in st.session_state["omics_biomarker_table"].columns]
        render_dataframe(round_numeric_df(st.session_state["omics_biomarker_table"][show_cols].head(50), 4), key="omics_lasso_table", height=360, hide_index=True)


def render_omics_training_page():
    render_step_intro("omics_training")
    df = st.session_state.get("omics_processed_df")
    target_col = (st.session_state.get("omics_config") or {}).get("target_col")
    selected_features = st.session_state.get("omics_lasso_features") or []
    if df is None or not target_col or not selected_features:
        st.info("请先完成 LASSO / Elastic Net 标志物筛选。为避免高维过拟合，本步骤不会默认使用全部预筛选特征直接训练。")
        return
    st.session_state["current_task_type"] = "分类"
    st.session_state["selected_features"] = selected_features
    st.session_state["feature_columns"] = selected_features
    model_defaults = ["Random Forest Classifier"]
    selected_model_names = st.multiselect("候选模型", CLASSIFICATION_MODELS, default=[m for m in model_defaults if m in CLASSIFICATION_MODELS], key="omics_model_names")
    c1, c2, c3 = st.columns(3)
    test_size = c1.slider("验证/测试集比例", 0.1, 0.4, 0.2, 0.05, key="omics_test_size")
    cv_folds = c2.selectbox("CV 折数", [3, 5, 10], index=1, key="omics_cv_folds")
    speed_mode = c3.selectbox("运行模式", ["快速模式", "标准模式"], key="omics_speed_mode")
    st.markdown(
        '<div class="method-tip">推荐：组学任务优先使用稀疏 Logistic、线性 SVM 和树模型；小样本高维数据默认不启用 MLP。</div>',
        unsafe_allow_html=True,
    )
    if st.button("开始组学候选模型训练", key="btn_train_omics", type="primary"):
        if not selected_model_names:
            st.error("请至少选择一个候选模型。")
        else:
            execute_training_job(df, selected_features, target_col, "分类", selected_model_names, test_size, speed_mode, True, cv_folds, "不筛选", min(20, len(selected_features)), 20, "omics_processed_df")
            if st.session_state.get("model_metrics") is not None:
                metrics_df = st.session_state["model_metrics"].copy()
                metrics_df["selected_feature_count"] = len(selected_features)
                if "comprehensive_score" in metrics_df.columns:
                    feature_penalty = min(len(selected_features) / 50, 1) * 0.05
                    metrics_df["comprehensive_score"] = metrics_df["comprehensive_score"] - feature_penalty
                st.session_state["model_metrics"] = metrics_df
                st.session_state["model_results"] = metrics_df
                st.session_state["task_info"] = {
                    "task_type": "蛋白组/组学标志物建模",
                    "target_description": target_col,
                    "omics_method": "高维质控、标准化、LASSO / Elastic Net、稳定性评估、候选模型训练",
                }
            mark_step_completed("omics_training")
    if st.session_state.get("model_metrics") is not None:
        display_cols = [c for c in ["model_name", "Accuracy", "Precision", "Recall", "Sensitivity", "Specificity", "F1", "ROC-AUC", "AUPRC", "train_auc", "valid_auc", "auc_gap", "overfit_risk", "comprehensive_score", "selected_feature_count"] if c in st.session_state["model_metrics"].columns]
        render_dataframe(round_numeric_df(st.session_state["model_metrics"][display_cols], 4), key="omics_training_metrics", height=280, hide_index=True)


def render_omics_compare_page():
    render_step_intro("omics_compare")
    metrics_df = st.session_state.get("model_metrics")
    if metrics_df is None or metrics_df.empty:
        st.info("请先完成组学候选模型训练。")
        return
    st.markdown("### 候选模型比较")
    display_cols = [c for c in ["model_name", "Accuracy", "Precision", "Recall", "Sensitivity", "Specificity", "F1", "ROC-AUC", "AUPRC", "train_auc", "valid_auc", "auc_gap", "overfit_risk", "comprehensive_score", "selected_feature_count"] if c in metrics_df.columns]
    render_dataframe(round_numeric_df(metrics_df[display_cols], 4), key="omics_compare_metrics", height=300, hide_index=True)
    render_overfit_diagnostics(metrics_df, "omics_compare")
    render_best_model_selection_panel("omics_compare_selection", show_tables=False)
    rec = st.session_state.get("best_model_result") or {}
    if rec and pd.notna(rec.get("auc_gap", np.nan)) and rec.get("auc_gap", 0) > 0.10:
        st.info("该模型验证表现较高但训练-验证 AUC 差距偏大，存在过拟合风险，建议优先查看外部验证。")
    if len(st.session_state.get("feature_columns") or []) > 50:
        st.info("当前候选标志物数量较多，建议进一步压缩特征或使用外部验证确认稳定性。")
    mark_step_completed("omics_compare")


def render_omics_interpretation_page():
    render_step_intro("omics_interpretation")
    biomarker_df = st.session_state.get("omics_biomarker_table")
    fi = st.session_state.get("feature_importance_df")
    final_model = st.session_state.get("best_model_name") or "未选择"
    c1, c2, c3 = st.columns(3)
    c1.metric("最终模型", final_model)
    c2.metric("最终入选特征数", len(st.session_state.get("feature_columns") or []))
    stable_count = int(biomarker_df["stable_selected"].sum()) if biomarker_df is not None and "stable_selected" in biomarker_df else 0
    c3.metric("稳定入选标志物", stable_count)
    if biomarker_df is not None and not biomarker_df.empty:
        show_cols = [c for c in ["rank", "feature", "importance", "coefficient", "direction", "selection_frequency", "stable_selected", "source_model"] if c in biomarker_df.columns]
        top20 = round_numeric_df(biomarker_df[show_cols].head(20), 4)
        render_dataframe(top20, key="omics_top20_biomarkers", height=360, hide_index=True)
        fig = go.Figure()
        plot_df = biomarker_df.head(20).iloc[::-1]
        fig.add_trace(go.Bar(x=plot_df["importance"].fillna(plot_df.get("selection_frequency", 0)), y=plot_df["feature"], orientation="h", marker_color=color_for_metric("AUC")))
        fig.update_layout(title="Top 20 Omics Biomarkers", xaxis_title="Importance / Stability", yaxis_title="Feature", template="plotly_white", height=520)
        render_plotly_chart_card(fig, "特征重要性", "展示当前模型中对预测贡献较高的组学标志物，可用于后续医学解释与特征筛选参考。", "omics_biomarker_bar", height=520)
    elif fi is not None:
        render_dataframe(round_numeric_df(fi.head(20), 4), key="omics_fallback_fi", height=330, hide_index=True)
    else:
        st.info("暂无可展示的标志物解释结果。")


def excel_col_to_index(col_name):
    col = str(col_name).strip().upper()
    if not col or not col.isalpha():
        raise ValueError(f"无效 Excel 列号: {col_name}")
    idx = 0
    for char in col:
        idx = idx * 26 + (ord(char) - ord("A") + 1)
    return idx - 1


def get_columns_by_excel_range(df, start_col, end_col):
    if df is None or df.empty:
        return []
    start_idx = excel_col_to_index(start_col)
    end_idx = excel_col_to_index(end_col)
    if start_idx > end_idx:
        start_idx, end_idx = end_idx, start_idx
    if start_idx >= len(df.columns):
        st.info(f"起始列 {start_col} 超出数据列数，已返回空列表。")
        return []
    if end_idx >= len(df.columns):
        st.info(f"结束列 {end_col} 超出实际列数，已自动截断到最后一列。")
        end_idx = len(df.columns) - 1
    return df.columns[start_idx:end_idx + 1].tolist()


def infer_cm_target_column(df):
    return suggest_default_target_col(df)


def encode_cm_binary_target(series, positive_class=None):
    return encode_binary_target(series, positive_class)


def render_clinical_metabolomics_partition_page():
    render_step_intro("cm_partition")
    df = st.session_state.get("raw_df")
    if df is None:
        st.info("请先上传包含临床和代谢组/组学特征的数据表。")
        return
    preview_dataframe(df, "当前数据预览", "cm_partition_preview")
    columns = df.columns.tolist()
    default_target = infer_cm_target_column(df)
    id_options = ["无"] + columns
    default_id = suggest_default_id_col(df)
    default_batch = suggest_default_batch_col(df)
    sample_id = st.selectbox("样本 ID 列（可选）", id_options, index=id_options.index(default_id) if default_id in id_options else 0, key="cm_sample_id_col")
    batch_col = st.selectbox("批次列（可选）", id_options, index=id_options.index(default_batch) if default_batch in id_options else 0, key="cm_batch_col")
    target_col = st.selectbox("结局变量列", columns, index=columns.index(default_target) if default_target in columns else 0, key="cm_partition_target")
    default_fixed = [c for c in ["sf1_PhGA", "S1DAS28CRP", "TNFi"] if c in columns]
    base_excluded = {target_col}
    if sample_id != "无":
        base_excluded.add(sample_id)
    if batch_col != "无":
        base_excluded.add(batch_col)
    fixed_options = [c for c in columns if c not in base_excluded]
    fixed_features = st.multiselect("固定临床特征", fixed_options, default=[c for c in default_fixed if c in fixed_options], key="cm_partition_fixed")
    c1, c2 = st.columns(2)
    clinical_start = c1.text_input("候选临床起始列", value="C", key="cm_clinical_start")
    clinical_end = c2.text_input("候选临床结束列", value="X", key="cm_clinical_end")
    c3, c4 = st.columns(2)
    omics_start = c3.text_input("候选代谢组/组学起始列", value="Y", key="cm_omics_start")
    omics_end = c4.text_input("候选代谢组/组学结束列", value="DGD", key="cm_omics_end")
    try:
        candidate_clinical = get_columns_by_excel_range(df, clinical_start, clinical_end)
    except ValueError as exc:
        st.info(str(exc))
        candidate_clinical = []
    try:
        omics_features = get_columns_by_excel_range(df, omics_start, omics_end)
    except ValueError as exc:
        st.info(str(exc))
        omics_features = []
    exclude = {x for x in [sample_id, batch_col, target_col] if x and x != "无"}
    candidate_clinical = [c for c in candidate_clinical if c not in exclude]
    omics_features = [c for c in omics_features if c not in exclude and c not in fixed_features]
    if target_col in fixed_features:
        fixed_features = [c for c in fixed_features if c != target_col]
        st.info("固定临床特征中包含结局变量，已自动移除。")
    render_variable_recognition_summary(df, target_col, sample_id, batch_col, fixed_features + candidate_clinical + omics_features)
    st.session_state["cm_config"] = {
        "sample_id_col": None if sample_id == "无" else sample_id,
        "batch_col": None if batch_col == "无" else batch_col,
        "target_col": target_col,
        "fixed_features": fixed_features,
        "candidate_clinical_features": candidate_clinical,
        "omics_features": omics_features,
        "clinical_range": f"{clinical_start}-{clinical_end}",
        "omics_range": f"{omics_start}-{omics_end}",
    }
    st.session_state["cm_target_col"] = target_col
    st.session_state["cm_fixed_features"] = fixed_features
    st.session_state["cm_candidate_clinical_features"] = candidate_clinical
    st.session_state["cm_omics_features"] = omics_features
    c5, c6, c7 = st.columns(3)
    c5.metric("固定临床特征", len(fixed_features))
    c6.metric("候选临床特征", len(candidate_clinical))
    c7.metric("候选组学特征", len(omics_features))
    render_dataframe(pd.DataFrame({"固定临床特征": pd.Series(fixed_features), "候选临床特征": pd.Series(candidate_clinical[:30]), "候选组学特征": pd.Series(omics_features[:30])}), key="cm_partition_summary", height=260, hide_index=True)
    mark_step_completed("cm_partition")


def render_fixed_clinical_features_page():
    render_step_intro("cm_fixed")
    df = st.session_state.get("raw_df")
    if df is None:
        st.info("请先上传数据。")
        return
    st.info("固定临床特征会强制保留在所有联合模型中，用于模拟已有临床基础模型。后续 LASSO / RF 主要从候选代谢组特征中筛选新增标志物。")
    columns = df.columns.tolist()
    cfg = st.session_state.get("cm_config") or {}
    excluded = {st.session_state.get("cm_target_col") or cfg.get("target_col")}
    for key in ["sample_id_col", "batch_col"]:
        if cfg.get(key):
            excluded.add(cfg.get(key))
    excluded.discard(None)
    options = [c for c in columns if c not in excluded]
    current_fixed = st.session_state.get("cm_fixed_features") or [c for c in ["sf1_PhGA", "S1DAS28CRP", "TNFi"] if c in columns]
    fixed = st.multiselect("固定临床特征", options, default=[c for c in current_fixed if c in options], key="cm_fixed_features_ui")
    st.session_state["cm_fixed_features"] = fixed
    cfg["fixed_features"] = fixed
    st.session_state["cm_config"] = cfg
    render_dataframe(pd.DataFrame({"固定临床特征": fixed}), key="cm_fixed_table", height=180, hide_index=True)
    if fixed:
        mark_step_completed("cm_fixed")


def render_clinical_metabolomics_outcome_page():
    render_step_intro("cm_outcome")
    df = st.session_state.get("raw_df")
    if df is None:
        st.info("请先上传数据。")
        return
    columns = df.columns.tolist()
    default_target = st.session_state.get("cm_target_col") or infer_cm_target_column(df)
    target_col = st.selectbox("结局变量", columns, index=columns.index(default_target) if default_target in columns else 0, key="cm_outcome_target")
    cfg = st.session_state.get("cm_config") or {}
    render_variable_recognition_summary(df, target_col, cfg.get("sample_id_col") or "无", cfg.get("batch_col") or "无", st.session_state.get("cm_fixed_features") or [])
    classes = pd.Series(df[target_col]).dropna().unique().tolist()
    positive_class = st.session_state.get("cm_positive_class")
    if set(classes) == {"W0_NR", "W0_R"} or set(classes) == {"W0_R", "W0_NR"}:
        st.info("已识别 Label: W0_NR=0（无效），W0_R=1（有效）。")
        positive_class = "W0_R"
    elif set(classes) <= {0, 1}:
        positive_class = 1
        st.info("已识别 0/1 二分类结局，默认 1 为阳性。")
    elif len(classes) >= 2:
        if len(classes) > 2:
            st.info("当前任务默认支持二分类；已启用 one-vs-rest 阳性类别选择。")
        positive_class = st.selectbox("选择阳性类别", classes, index=classes.index(positive_class) if positive_class in classes else min(1, len(classes) - 1), key="cm_positive_class_ui")
    y_bin, positive_class, message = encode_cm_binary_target(df[target_col], positive_class)
    if message:
        st.info(message)
        return
    st.session_state["cm_target_col"] = target_col
    st.session_state["cm_positive_class"] = positive_class
    st.session_state["cm_y_binary"] = y_bin
    st.session_state["target_column"] = "__cm_target_binary__"
    c1, c2, c3 = st.columns(3)
    c1.metric("类别数", len(classes))
    c2.metric("阳性类别", positive_class)
    c3.metric("阳性率", f"{pd.Series(y_bin).mean():.1%}")
    mark_step_completed("cm_outcome")


def build_cm_preprocessed_data(df, fixed_features, candidate_clinical, omics_features, y_binary, missing_threshold, log2_transform, zscore, low_var_filter):
    y = pd.Series(y_binary, index=df.index, name="__cm_target_binary__")
    valid_idx = y.dropna().index
    work = df.loc[valid_idx].copy()
    y = y.loc[valid_idx].astype(int)
    fixed_features = [c for c in fixed_features if c in work.columns]
    candidate_clinical = [c for c in candidate_clinical if c in work.columns and c not in fixed_features]
    omics_features = [c for c in omics_features if c in work.columns]

    clinical_cols = list(dict.fromkeys(fixed_features + candidate_clinical))
    clinical_df = pd.DataFrame(index=work.index)
    fixed_model_features = []
    for col in clinical_cols:
        series = work[col]
        if pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="coerce")
            fill = values.median()
            std = values.std()
            if pd.isna(fill):
                fill = 0
            values = values.fillna(fill)
            if pd.notna(std) and std > 0:
                values = (values - values.mean()) / std
            clinical_df[col] = values
            if col in fixed_features:
                fixed_model_features.append(col)
        else:
            filled = series.astype("object").fillna(series.mode(dropna=True).iloc[0] if not series.mode(dropna=True).empty else "Unknown")
            dummies = pd.get_dummies(filled, prefix=col, dummy_na=False, dtype=float)
            clinical_df = pd.concat([clinical_df, dummies], axis=1)
            if col in fixed_features:
                fixed_model_features.extend(dummies.columns.tolist())

    omics_raw = work[omics_features].apply(pd.to_numeric, errors="coerce") if omics_features else pd.DataFrame(index=work.index)
    missing_rate = omics_raw.isna().mean() if not omics_raw.empty else pd.Series(dtype=float)
    kept_omics = missing_rate[missing_rate <= missing_threshold].index.tolist()
    omics = omics_raw[kept_omics].copy()
    if log2_transform and not omics.empty:
        min_val = omics.min().min()
        shift = abs(min_val) + 1 if pd.notna(min_val) and min_val <= 0 else 1
        omics = np.log2(omics + shift)
    if not omics.empty:
        omics = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(omics), columns=omics.columns, index=omics.index)
        if low_var_filter:
            variances = omics.var()
            omics = omics[[c for c in omics.columns if variances.get(c, 0) > 1e-8]]
        if zscore and not omics.empty:
            omics = pd.DataFrame(StandardScaler().fit_transform(omics), columns=omics.columns, index=omics.index)
    model_df = pd.concat([clinical_df, omics], axis=1)
    model_df["__cm_target_binary__"] = y.values
    return model_df, fixed_model_features, list(omics.columns), missing_rate


def render_clinical_metabolomics_preprocess_page():
    render_step_intro("cm_preprocess")
    df = st.session_state.get("raw_df")
    y_binary = st.session_state.get("cm_y_binary")
    if df is None or y_binary is None:
        st.info("请先完成结局变量定义。")
        return
    c1, c2, c3 = st.columns(3)
    missing_threshold = c1.slider("组学缺失率过滤阈值", 0.05, 0.80, 0.30, 0.05, key="cm_missing_threshold")
    log2_transform = c2.checkbox("组学 Log2 转换", value=False, key="cm_log2")
    zscore = c3.checkbox("组学 Z-score 标准化", value=True, key="cm_zscore")
    low_var_filter = st.checkbox("组学低方差过滤", value=True, key="cm_low_var_filter")
    if st.button("执行临床+组学预处理", key="btn_cm_preprocess", type="primary"):
        try:
            model_df, fixed_model_features, filtered_omics, missing_rate = build_cm_preprocessed_data(
                df,
                st.session_state.get("cm_fixed_features") or [],
                st.session_state.get("cm_candidate_clinical_features") or [],
                st.session_state.get("cm_omics_features") or [],
                y_binary,
                missing_threshold,
                log2_transform,
                zscore,
                low_var_filter,
            )
            st.session_state["cm_model_df"] = model_df
            st.session_state["cm_fixed_model_features"] = fixed_model_features
            st.session_state["cm_filtered_omics_features"] = filtered_omics
            st.session_state["cm_preprocess_ready"] = True
            st.session_state["clean_df"] = model_df
            st.session_state["current_df"] = model_df.copy()
            st.session_state["target_column"] = "__cm_target_binary__"
            st.session_state["current_task_type"] = "分类"
            st.session_state["cm_missing_rate"] = missing_rate
            mark_step_completed("cm_preprocess")
            st.success("预处理完成。")
        except Exception:
            st.error(
                safe_app_error_message(
                    scenario="user_operation", stage="clinical_omics_preprocessing"
                )
            )
    model_df = st.session_state.get("cm_model_df")
    if model_df is not None:
        y = model_df["__cm_target_binary__"]
        c4, c5, c6, c7 = st.columns(4)
        c4.metric("原始样本数", df.shape[0])
        c5.metric("固定临床特征数", len(st.session_state.get("cm_fixed_features") or []))
        c6.metric("过滤后组学特征数", len(st.session_state.get("cm_filtered_omics_features") or []))
        c7.metric("目标阳性率", f"{y.mean():.1%}")
        render_dataframe(model_df.head(10), key="cm_model_df_preview", height=260)


def run_cm_screening(model_df, omics_features, target_col, rf_top_n, pool_strategy):
    y = model_df[target_col].astype(int)
    omics_features = [c for c in omics_features if c in model_df.columns]
    rows = []
    if omics_features:
        scores, p_values = f_classif(model_df[omics_features], y)
        fdr = benjamini_hochberg(p_values)
        for feature, score, p_value, adj in zip(omics_features, scores, p_values, fdr):
            rows.append({"feature": feature, "univariate_score": score, "p_value": p_value, "fdr": adj})
    screen_df = pd.DataFrame(rows)
    _, lasso_df = fit_sparse_logistic(model_df, omics_features, target_col, "l1", positive_class=1, show_multiclass_selector=False)
    lasso_features = lasso_df["feature"].tolist() if lasso_df is not None and not lasso_df.empty else []
    rf_features = []
    if omics_features:
        rf = RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced", n_jobs=-1)
        rf.fit(model_df[omics_features], y)
        rf_df = pd.DataFrame({"feature": omics_features, "rf_importance": rf.feature_importances_}).sort_values("rf_importance", ascending=False)
        rf_features = rf_df.head(rf_top_n)["feature"].tolist()
        screen_df = screen_df.merge(rf_df, on="feature", how="left") if not screen_df.empty else rf_df
    if lasso_df is not None and not lasso_df.empty:
        screen_df = screen_df.merge(lasso_df[["feature", "abs_coefficient", "coefficient"]], on="feature", how="left") if not screen_df.empty else lasso_df
    intersection = sorted(set(lasso_features) & set(rf_features))
    union = list(dict.fromkeys(lasso_features + rf_features))
    if pool_strategy == "LASSO 入选特征":
        pool = lasso_features
    elif pool_strategy == "RF Top N 特征":
        pool = rf_features
    elif pool_strategy == "两者交集":
        pool = intersection
    else:
        pool = union
    if screen_df is not None and not screen_df.empty:
        screen_df["lasso_selected"] = screen_df["feature"].isin(lasso_features)
        screen_df["rf_selected"] = screen_df["feature"].isin(rf_features)
        screen_df["rank_score"] = compute_cm_rank_score(screen_df)
        pool = screen_df[screen_df["feature"].isin(pool)].sort_values("rank_score", ascending=False)["feature"].head(30).tolist()
    return lasso_features, rf_features, intersection, union, pool, screen_df


def compute_cm_rank_score(screen_df):
    df = screen_df.copy()
    score = pd.Series(0.0, index=df.index)
    weight = 0.0
    if "abs_coefficient" in df.columns:
        rank = df["abs_coefficient"].fillna(0).rank(pct=True)
        score += 0.5 * rank
        weight += 0.5
    if "rf_importance" in df.columns:
        rank = df["rf_importance"].fillna(0).rank(pct=True)
        score += 0.3 * rank
        weight += 0.3
    p_col = "fdr" if "fdr" in df.columns else ("p_value" if "p_value" in df.columns else None)
    if p_col:
        rank = (1 - df[p_col].fillna(1).rank(pct=True))
        score += 0.2 * rank
        weight += 0.2
    return score / weight if weight else pd.Series(0.0, index=df.index)


def render_clinical_metabolomics_feature_screening_page():
    render_step_intro("cm_screening")
    model_df = st.session_state.get("cm_model_df")
    omics_features = st.session_state.get("cm_filtered_omics_features") or []
    if model_df is None or not omics_features:
        st.info("请先完成预处理并保留组学候选特征。")
        return
    c1, c2, c3 = st.columns(3)
    c1.selectbox("单因素筛选", ["t-test / F-test", "Mann-Whitney U", "Logistic 单因素"], key="cm_univariate_method")
    rf_top_n = c2.slider("RF Top N", 5, min(100, max(5, len(omics_features))), min(30, max(5, len(omics_features))), 5, key="cm_rf_top_n")
    pool_strategy = c3.selectbox("候选池策略", ["LASSO + RF 并集", "LASSO 入选特征", "RF Top N 特征", "两者交集"], key="cm_pool_strategy")
    if st.button("运行 LASSO + RF 特征筛选", key="btn_cm_screening", type="primary"):
        fixed = st.session_state.get("cm_fixed_model_features") or []
        job = create_training_job_from_session(
            model_df,
            omics_features,
            "__cm_target_binary__",
            "分类",
            ["Random Forest Classifier"],
            0.2,
            mode="multiomics_joint",
            fixed_features=fixed,
            omics_features=omics_features,
            screen_omics=True,
            omics_top_n=int(rf_top_n),
            pool_strategy=pool_strategy,
            training_source="cm_screening",
        )
        st.success(f"临床+组学筛选任务已提交，Job ID：{job['job_id']}。")
        render_job_status(job["job_id"], load_training_result=True)
        return
        try:
            lasso_features, rf_features, intersection, union, pool, screen_df = run_cm_screening(model_df, omics_features, "__cm_target_binary__", rf_top_n, pool_strategy)
            st.session_state["cm_lasso_features"] = lasso_features
            st.session_state["cm_rf_features"] = rf_features
            st.session_state["cm_candidate_omics_pool"] = pool
            st.session_state["cm_screening_df"] = screen_df
            mark_step_completed("cm_screening")
            st.success(f"筛选完成，候选组学特征池 {len(pool)} 个。")
        except Exception:
            st.error(
                safe_app_error_message(
                    scenario="user_operation", stage="clinical_omics_feature_screening"
                )
            )
    screen_df = st.session_state.get("cm_screening_df")
    if screen_df is not None:
        c4, c5, c6, c7 = st.columns(4)
        c4.metric("LASSO 入选", len(st.session_state.get("cm_lasso_features") or []))
        c5.metric("RF Top N", len(st.session_state.get("cm_rf_features") or []))
        c6.metric("交集", len(set(st.session_state.get("cm_lasso_features") or []) & set(st.session_state.get("cm_rf_features") or [])))
        c7.metric("候选池", len(st.session_state.get("cm_candidate_omics_pool") or []))
        show_cols = [c for c in ["feature", "rank_score", "abs_coefficient", "rf_importance", "p_value", "fdr", "lasso_selected", "rf_selected"] if c in screen_df.columns]
        render_dataframe(round_numeric_df(screen_df.sort_values("rank_score", ascending=False)[show_cols].head(100), 4), key="cm_screening_table", height=360, hide_index=True)


def train_cm_feature_set(model_df, feature_sets, model_names, test_size=0.2, speed_mode="快速模式"):
    st.info("临床+组学联合建模已切换为异步任务，请通过训练入口提交 job 后由 school_worker 执行。")
    return pd.DataFrame(), None
    all_rows = []
    best_payload = None
    for set_name, features in feature_sets.items():
        features = [f for f in list(dict.fromkeys(features)) if f in model_df.columns]
        if not features:
            continue
        result = train_multiple_models(model_df, features, "__cm_target_binary__", "分类", model_names, test_size=test_size, speed_mode=speed_mode)
        metrics_df = enrich_model_metrics(result["model_metrics"], result.get("trained_models"), model_df, features, "__cm_target_binary__", "分类")
        metrics_df["feature_set"] = set_name
        metrics_df["feature_count"] = len(features)
        metrics_df["features"] = ", ".join(features)
        all_rows.append(metrics_df)
        rec, reason = recommend_best_model(metrics_df, "综合评分推荐")
        if rec and (best_payload is None or rec.get("comprehensive_score", -1) > best_payload["row"].get("comprehensive_score", -1)):
            best_name = rec["model_name"]
            best_payload = {
                "row": rec,
                "reason": reason,
                "features": features,
                "model": result["trained_models"].get(best_name),
                "model_name": best_name,
                "artifacts": result.get("artifacts", {}).get(best_name, {}),
            }
    return (pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()), best_payload


def render_clinical_metabolomics_modeling_page():
    render_step_intro("cm_modeling")
    model_df = st.session_state.get("cm_model_df")
    fixed = st.session_state.get("cm_fixed_model_features") or []
    if model_df is None or not fixed:
        st.info("请先完成预处理，确保固定临床特征可用于建模。")
        return
    pool = st.session_state.get("cm_candidate_omics_pool") or []
    lasso_features = st.session_state.get("cm_lasso_features") or []
    rf_features = st.session_state.get("cm_rf_features") or []
    feature_sets = {
        "临床基础模型": fixed,
        "临床 + LASSO 组学模型": fixed + lasso_features,
        "临床 + RF 组学模型": fixed + rf_features,
        "临床 + LASSO/RF 联合候选模型": fixed + pool,
    }
    model_defaults = ["Random Forest Classifier"]
    selected_models = st.multiselect("候选算法", CLASSIFICATION_MODELS, default=[m for m in model_defaults if m in CLASSIFICATION_MODELS], key="cm_model_algorithms")
    test_size = st.slider("验证/测试集比例", 0.1, 0.4, 0.2, 0.05, key="cm_model_test_size")
    if st.button("训练临床基础模型与联合模型", key="btn_cm_modeling", type="primary"):
        if not selected_models:
            st.error("请至少选择一个算法。")
        else:
            async_features = list(dict.fromkeys(fixed + pool))
            async_features = [col for col in async_features if col in model_df.columns and col != "__cm_target_binary__"]
            job = create_training_job_from_session(
                model_df,
                async_features,
                "__cm_target_binary__",
                "分类",
                selected_models,
                test_size,
                mode="multiomics_joint",
                speed_mode="快速模式",
                enable_cv=True,
                cv_folds=3,
                feature_selection_method="不筛选",
                top_k=min(20, len(async_features)),
                training_source="cm_model_df",
            )
            st.session_state["cm_best_features"] = async_features
            task_stage("模型训练已入队", f"临床+组学联合建模任务已创建：{job['job_id']}。", 45, status="pending",
                       feature_count=len(async_features), model_candidates=selected_models)
            st.success(f"联合建模任务已提交，Job ID：{job['job_id']}。请启动 school_worker 执行。")
            render_job_status(job["job_id"], load_training_result=True)
            return
            metrics_df, best_payload = train_cm_feature_set(model_df, feature_sets, selected_models, test_size)
            st.session_state["cm_modeling_results"] = metrics_df
            if best_payload:
                st.session_state["cm_best_model"] = best_payload["model"]
                st.session_state["cm_best_model_name"] = best_payload["model_name"]
                st.session_state["cm_best_features"] = best_payload["features"]
                st.session_state["cm_best_model_result"] = best_payload["row"]
            mark_step_completed("cm_modeling")
    metrics_df = st.session_state.get("cm_modeling_results")
    if metrics_df is not None:
        show_cols = [c for c in ["feature_set", "model_name", "feature_count", "Accuracy", "Precision", "Recall", "Sensitivity", "Specificity", "F1", "ROC-AUC", "AUPRC", "train_auc", "valid_auc", "auc_gap", "overfit_risk", "comprehensive_score"] if c in metrics_df.columns]
        render_dataframe(round_numeric_df(metrics_df[show_cols], 4), key="cm_modeling_results", height=360, hide_index=True)


def render_clinical_metabolomics_feature_count_compare_page():
    render_step_intro("cm_feature_count")
    model_df = st.session_state.get("cm_model_df")
    fixed = st.session_state.get("cm_fixed_model_features") or []
    screen_df = st.session_state.get("cm_screening_df")
    if model_df is None or not fixed or screen_df is None:
        st.info("请先完成 LASSO + RF 建模前的特征筛选。")
        return
    if len(fixed) > 10:
        st.info("固定特征已经超过 10 个，建议减少固定临床特征后再进行 5-10 总特征数比较。")
        return
    ranked_omics = screen_df.sort_values("rank_score", ascending=False)["feature"].tolist() if "rank_score" in screen_df else st.session_state.get("cm_candidate_omics_pool", [])
    selected_models = st.multiselect("特征数比较算法", CLASSIFICATION_MODELS, default=[m for m in ["Random Forest Classifier"] if m in CLASSIFICATION_MODELS], key="cm_count_models")
    if st.button("比较总特征数 5-10", key="btn_cm_feature_count", type="primary"):
        if not selected_models:
            st.error("请至少选择一个算法。")
        else:
            job = create_training_job_from_session(
                model_df,
                list(dict.fromkeys(fixed + ranked_omics)),
                "__cm_target_binary__",
                "分类",
                selected_models,
                0.2,
                mode="multiomics_joint",
                fixed_features=fixed,
                omics_features=ranked_omics,
                screen_omics=False,
                feature_count_range=[5, 10],
                training_source="cm_feature_count",
            )
            st.success(f"特征数比较任务已提交，Job ID：{job['job_id']}。")
            render_job_status(job["job_id"], load_training_result=True)
            return
        rows = []
        best_payload = None
        for total_k in range(5, 11):
            omics_k = max(total_k - len(fixed), 0)
            features = fixed + ranked_omics[:omics_k]
            metrics_df, payload = train_cm_feature_set(model_df, {f"总特征数 {total_k}": features}, selected_models, 0.2)
            if not metrics_df.empty:
                metrics_df["total_feature_count"] = total_k
                metrics_df["omics_feature_count"] = omics_k
                rows.append(metrics_df)
            if payload:
                row = payload["row"]
                risk = row.get("overfit_risk", "")
                score = row.get("comprehensive_score", -1)
                if risk == "高":
                    score -= 0.1
                if best_payload is None or score > best_payload["score"]:
                    best_payload = {**payload, "score": score, "total_k": total_k}
        result_df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
        st.session_state["cm_feature_count_results"] = result_df
        if best_payload:
            st.session_state["cm_best_feature_count"] = best_payload["total_k"]
            st.session_state["cm_best_features"] = best_payload["features"]
            st.session_state["cm_best_model"] = best_payload["model"]
            st.session_state["cm_best_model_name"] = best_payload["model_name"]
            st.session_state["cm_best_model_result"] = best_payload["row"]
            st.session_state["best_model"] = best_payload["model"]
            st.session_state["best_model_name"] = best_payload["model_name"]
            st.session_state["best_model_result"] = best_payload["row"]
            st.session_state["feature_columns"] = best_payload["features"]
            st.session_state["target_column"] = "__cm_target_binary__"
            st.session_state["current_task_type"] = "分类"
            st.session_state["model_metrics"] = result_df
            st.session_state["model_results"] = result_df
            st.session_state["dataset_info"] = {
                "filename": st.session_state.get("uploaded_filename"),
                "sample_count": model_df.shape[0],
                "feature_count": len(best_payload["features"]),
                "target": st.session_state.get("cm_target_col"),
            }
            st.session_state["task_info"] = {
                "task_type": "临床+代谢组联合建模",
                "target_description": st.session_state.get("cm_target_col"),
                "positive_class": st.session_state.get("cm_positive_class"),
            }
            st.session_state["has_results"] = True
        mark_step_completed("cm_feature_count")
    result_df = st.session_state.get("cm_feature_count_results")
    if result_df is not None and not result_df.empty:
        show_cols = [c for c in ["total_feature_count", "feature_set", "model_name", "ROC-AUC", "AUPRC", "F1", "train_auc", "valid_auc", "auc_gap", "overfit_risk", "comprehensive_score"] if c in result_df.columns]
        render_dataframe(round_numeric_df(result_df[show_cols], 4), key="cm_feature_count_results", height=360, hide_index=True)
        chart_df = result_df.groupby("total_feature_count", as_index=False)[["ROC-AUC", "F1"]].max()
        fig = go.Figure()
        if "ROC-AUC" in chart_df:
            fig.add_trace(go.Scatter(x=chart_df["total_feature_count"], y=chart_df["ROC-AUC"], mode="lines+markers", name="ROC-AUC", line=dict(color=color_for_metric("ROC-AUC"), width=2.3), marker=dict(color=color_for_metric("ROC-AUC"), size=7)))
        if "F1" in chart_df:
            fig.add_trace(go.Scatter(x=chart_df["total_feature_count"], y=chart_df["F1"], mode="lines+markers", name="F1", line=dict(color=color_for_metric("F1"), width=2.3), marker=dict(color=color_for_metric("F1"), size=7)))
        fig.update_layout(title="Feature Count vs Performance", xaxis_title="Total Feature Count", yaxis_title="Metric", template="plotly_white")
        render_plotly_chart_card(fig, "特征数目与模型性能", "比较不同总特征数下联合模型的 AUROC 与 F1 表现，辅助选择更稳健且更易解释的模型。", "cm_feature_count_chart")
        best = st.session_state.get("cm_best_model_result") or {}
        if best:
            st.info(f"最佳总特征数：{st.session_state.get('cm_best_feature_count')}；最佳模型：{st.session_state.get('cm_best_model_name')}。")
            if pd.notna(best.get("auc_gap", np.nan)) and best.get("auc_gap", 0) > 0.10:
                st.info("该模型验证集表现较好，但训练-验证差距较大，存在过拟合风险。")


def extract_model_importance(model, features, model_name):
    if model is None or not features:
        return pd.DataFrame()
    actual = model.named_steps.get("model") if hasattr(model, "named_steps") and "model" in model.named_steps else model
    if hasattr(actual, "coef_"):
        coef = actual.coef_[0] if getattr(actual.coef_, "ndim", 1) == 2 else actual.coef_
        df = pd.DataFrame({"feature": features, "coefficient": coef, "importance": np.abs(coef)})
        df["direction"] = df["coefficient"].apply(lambda v: "正相关" if v > 0 else "负相关")
    elif hasattr(actual, "feature_importances_"):
        df = pd.DataFrame({"feature": features, "importance": actual.feature_importances_})
        df["direction"] = "树模型重要性"
    else:
        return pd.DataFrame({"feature": features, "importance": np.nan, "direction": "当前模型暂不支持直接解释"})
    df["source_model"] = model_name
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def render_clinical_metabolomics_best_model_page():
    render_step_intro("cm_best_model")
    model = st.session_state.get("cm_best_model")
    features = st.session_state.get("cm_best_features") or []
    if model is None or not features:
        st.info("请先完成不同特征数目模型比较并锁定最佳模型。")
        return
    fixed_original = st.session_state.get("cm_fixed_features") or []
    fixed_encoded = set(st.session_state.get("cm_fixed_model_features") or [])
    omics = [f for f in features if f not in fixed_encoded]
    best = st.session_state.get("cm_best_model_result") or {}
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("最佳模型", st.session_state.get("cm_best_model_name"))
    c2.metric("最佳总特征数", st.session_state.get("cm_best_feature_count") or len(features))
    c3.metric("新增组学特征", len(omics))
    c4.metric("过拟合风险", best.get("overfit_risk", "无法判断"))
    st.markdown("### 固定临床特征")
    render_dataframe(pd.DataFrame({"固定临床特征": fixed_original}), key="cm_best_fixed", height=160, hide_index=True)
    st.markdown("### 新增代谢组/组学特征")
    render_dataframe(pd.DataFrame({"新增组学特征": omics}), key="cm_best_omics", height=220, hide_index=True)
    st.markdown("### 模型性能")
    perf_cols = [c for c in ["model_name", "Accuracy", "Precision", "Recall", "Sensitivity", "Specificity", "F1", "ROC-AUC", "AUPRC", "train_auc", "valid_auc", "auc_gap", "overfit_risk", "comprehensive_score"] if c in best]
    render_dataframe(round_numeric_df(pd.DataFrame([{c: best.get(c) for c in perf_cols}]), 4), key="cm_best_perf", height=140, hide_index=True)
    importance_df = normalize_feature_importance_df(
        extract_model_importance(model, features, st.session_state.get("cm_best_model_name")),
        source_model=st.session_state.get("cm_best_model_name"),
    )
    st.session_state["cm_feature_importance_df"] = importance_df
    st.session_state["feature_importance_df"] = importance_df
    st.session_state["best_model"] = model
    st.session_state["best_model_name"] = st.session_state.get("cm_best_model_name")
    st.session_state["feature_columns"] = features
    st.session_state["target_column"] = "__cm_target_binary__"
    st.session_state["clean_df"] = st.session_state.get("cm_model_df")
    st.session_state["has_results"] = True
    render_dataframe(round_numeric_df(importance_df.head(20), 4), key="cm_best_importance", height=320, hide_index=True)
    mark_step_completed("cm_best_model")


def render_clinical_metabolomics_external_page():
    render_step_intro("external")
    st.info("临床+组学外部验证已切换为异步任务模式。请使用已保存模型创建 external_validation job，worker 会复用训练 pipeline 执行验证。")
    if st.session_state.get("active_external_validation_job_id"):
        render_job_status(st.session_state.get("active_external_validation_job_id"), load_training_result=False)
    return
    if st.session_state.get("cm_best_model") is None or not st.session_state.get("cm_best_features"):
        st.info("请先锁定最佳联合模型，再进行外部验证。")
        return
    choice = st.radio(
        "是否使用外部验证集？",
        ["暂不使用，仅基于当前训练/测试数据生成报告", "使用外部验证集进行模型验证"],
        index=0 if st.session_state.get("external_validation_choice") != "使用外部验证集进行模型验证" else 1,
        key="cm_external_validation_choice",
    )
    st.session_state["external_validation_choice"] = choice
    if choice == "暂不使用，仅基于当前训练/测试数据生成报告":
        st.session_state["skipped_steps"].add("external")
        st.session_state["external_validation_result"] = {
            "status": "skipped",
            "message": "本次未使用独立外部验证集，模型泛化能力仍需外部队列进一步验证。",
        }
        st.info("本次未使用独立外部验证集，模型泛化能力仍需外部队列进一步验证。")
        return
    st.session_state["skipped_steps"].discard("external")
    external_file = st.file_uploader("上传外部验证集", type=["xlsx", "xls", "csv"], accept_multiple_files=False, key="cm_external_uploader")
    if external_file is None:
        st.info("请上传外部验证集；如果没有外部队列，请选择暂不使用。")
        return
    try:
        external_sheet = None
        if external_file.name.lower().endswith((".xlsx", ".xls")):
            external_sheet = st.selectbox("选择外部验证工作表 sheet", get_excel_sheet_names(external_file), key="cm_external_selected_sheet")
        external_df = load_uploaded_file(external_file, sheet_name=external_sheet)
        fixed_raw = st.session_state.get("cm_fixed_features") or []
        best_features = st.session_state.get("cm_best_features") or []
        best_omics = [f for f in best_features if f not in set(st.session_state.get("cm_fixed_model_features") or [])]
        target_raw = st.session_state.get("cm_target_col")
        required_raw = fixed_raw + best_omics + ([target_raw] if target_raw else [])
        missing_raw = [c for c in required_raw if c not in external_df.columns]
        if missing_raw:
            st.error(f"外部验证集缺少必要列: {missing_raw}")
            return
        y_ext, _, message = encode_cm_binary_target(external_df[target_raw], st.session_state.get("cm_positive_class"))
        if message:
            st.error(message)
            return
        ext_model_df, _, _, _ = build_cm_preprocessed_data(
            external_df,
            fixed_raw,
            st.session_state.get("cm_candidate_clinical_features") or [],
            st.session_state.get("cm_omics_features") or [],
            y_ext,
            st.session_state.get("cm_missing_threshold", 0.3),
            st.session_state.get("cm_log2", False),
            st.session_state.get("cm_zscore", True),
            st.session_state.get("cm_low_var_filter", True),
        )
        for col in best_features:
            if col not in ext_model_df.columns:
                ext_model_df[col] = 0.0
        X_external = ext_model_df[best_features]
        y_true = ext_model_df["__cm_target_binary__"].astype(int)
        metrics_ext, pred_df, cm_ext = evaluate_on_external_test(st.session_state["cm_best_model"], X_external, y_true, "分类")
        y_prob = get_probability_from_result(pred_df)
        metrics_ext.update(compute_binary_clinical_metrics(pred_df["y_true"], pred_df["y_pred"], y_prob))
        if y_prob is not None:
            try:
                metrics_ext["AUPRC"] = average_precision_score(pred_df["y_true"], y_prob)
            except Exception:
                pass
        rename = {
            "ROC-AUC": "external_auc",
            "AUPRC": "external_auprc",
            "Accuracy": "external_accuracy",
            "Sensitivity": "external_sensitivity",
            "Specificity": "external_specificity",
            "F1-score": "external_f1",
            "F1": "external_f1",
        }
        metrics_ext = {rename.get(k, k): v for k, v in metrics_ext.items()}
        st.session_state["external_metrics"] = metrics_ext
        st.session_state["external_confusion_matrix_df"] = cm_ext
        st.session_state["external_predictions_df"] = export_external_predictions(pred_df, external_df)
        st.session_state["external_validation_result"] = {"status": "completed", "metrics": metrics_ext}
        mark_step_completed("external")
        render_dataframe(round_numeric_df(pd.DataFrame(list(metrics_ext.items()), columns=["指标", "值"]), 4), key="cm_external_metrics", height=260, hide_index=True)
        if cm_ext is not None:
            render_plotly_chart_card(plot_confusion_matrix(cm_ext), "外部验证集混淆矩阵", "混淆矩阵展示外部验证集中不同真实类别被模型预测为各类别的数量。", "chart_cm_external_confusion", narrow=True, height=420)
    except Exception:
        st.error(
            record_sync_stage_failure(
                stage="clinical_omics_external_validation",
                event_type="外部验证失败",
            )
        )


def render_qc_page():
    render_step_intro("qc")
    df = st.session_state.get("raw_df")
    if df is None:
        st.info("请先上传数据。")
        return
    working_df = st.session_state.get("current_df")
    if working_df is None:
        working_df = df.copy()
    render_data_source_status()
    render_column_cleaning_report()
    with st.expander("表格转置（变量在行、样本在列时使用）", expanded=False):
        transpose_enabled = st.toggle("启用转置", value=False, key="transpose_enabled")
        if transpose_enabled:
            use_first_row_as_header = st.checkbox("第一行作为列名", value=True, key="transpose_header")
            use_first_col_as_id = st.checkbox("第一列作为样本 ID", value=False, key="transpose_id")
            try:
                source_df = st.session_state.get("pre_transpose_df")
                if source_df is None:
                    source_df = st.session_state.get("original_uploaded_df")
                if source_df is None:
                    source_df = df
                transposed_df, before_shape, after_shape = transpose_dataframe(source_df, use_first_row_as_header, use_first_col_as_id)
                transposed_df = coerce_numeric_columns(transposed_df)
                st.caption("转置预览（开启后已自动应用，后续步骤将使用转置后数据）")
                preview_dataframe(transposed_df, "转置后数据预览", "transpose_preview")
                config = {"header": use_first_row_as_header, "id": use_first_col_as_id}
                if not st.session_state.get("transpose_applied") or st.session_state.get("transpose_config") != config:
                    if not st.session_state.get("transpose_applied"):
                        st.session_state["pre_transpose_df"] = df.copy()
                    reset_model_outputs()
                    st.session_state["raw_df"] = transposed_df
                    st.session_state["current_df"] = transposed_df.copy()
                    st.session_state["working_df"] = transposed_df.copy()
                    st.session_state["clean_df"] = transposed_df.copy()
                    st.session_state["column_cleaning_report"] = transposed_df.attrs.get("column_cleaning_report")
                    st.session_state["missing_summary"] = {
                        "before_shape": transposed_df.shape,
                        "after_shape": transposed_df.shape,
                        "deleted_columns": [],
                        "deleted_rows": 0,
                        "remaining_missing": int(transposed_df.isna().sum().sum()),
                    }
                    st.session_state["transpose_applied"] = True
                    st.session_state["transpose_config"] = config
                    refresh_dataframe_metadata(transposed_df, "已转置数据 transposed_df")
                    st.session_state["qc_completed"] = True
                    st.success(f"已启用转置，后续步骤将使用转置后数据。转置前：{format_shape(before_shape)}；转置后：{format_shape(after_shape)}")
                st.caption("当前已自动应用转置；如不想使用转置数据，请点击撤销。")
                if st.button("撤销转置", key="btn_undo_transpose"):
                    original = st.session_state.get("pre_transpose_df")
                    if original is None:
                        original = st.session_state.get("original_uploaded_df")
                    if original is not None:
                        reset_model_outputs()
                        st.session_state["raw_df"] = original.copy()
                        st.session_state["current_df"] = original.copy()
                        st.session_state["working_df"] = original.copy()
                        st.session_state["clean_df"] = original.copy()
                        st.session_state["transpose_applied"] = False
                        st.session_state["transpose_config"] = None
                        st.session_state["pre_transpose_df"] = None
                        refresh_dataframe_metadata(original, "原始数据 raw_df")
            except Exception:
                st.error(
                    safe_app_error_message(
                        scenario="user_operation", stage="data_transpose"
                    )
                )
    working_df = st.session_state.get("working_df") if st.session_state.get("working_df") is not None else working_df
    working_df = normalize_column_names(working_df)
    working_df = coerce_numeric_columns(working_df)
    st.session_state["working_df"] = working_df
    st.session_state["current_df"] = working_df.copy()
    refresh_dataframe_metadata(working_df)
    st.session_state["qc_numeric_columns"] = working_df.select_dtypes(include=["number"]).columns.tolist()
    if st.session_state.get("missing_summary") is None:
        st.session_state["missing_summary"] = {
            "before_shape": working_df.shape,
            "after_shape": working_df.shape,
            "deleted_columns": [],
            "deleted_rows": 0,
            "remaining_missing": int(working_df.isna().sum().sum()),
        }
    st.session_state["qc_completed"] = True

    tabs = st.tabs(["数据概览", "缺失值", "变量类型", "类别分布", "高风险变量", "建模可用性"])
    with tabs[0]:
        render_summary_cards(working_df)
        preview_dataframe(working_df, "标准化后数据预览", "qc_working")
    with tabs[1]:
        missing_df = analyze_missing_values(working_df)
        render_dataframe(safe_display_df(missing_df), key="qc_missing", height=360, hide_index=True)
    with tabs[2]:
        dtype_df = pd.DataFrame({
            "变量": working_df.columns,
            "数据类型": [str(working_df[c].dtype) for c in working_df.columns],
            "唯一值数量": [working_df[c].nunique(dropna=True) for c in working_df.columns],
        })
        render_dataframe(dtype_df, key="qc_dtype", height=360, hide_index=True)
    with tabs[3]:
        candidate = st.selectbox("选择分类变量查看分布", options=working_df.columns.tolist(), key="cat_dist_col")
        render_dataframe(working_df[candidate].astype(str).value_counts(dropna=False).reset_index(name="数量"), key="qc_cat_dist", height=260, hide_index=True)
    with tabs[4]:
        role_df = build_variable_role_table(working_df, st.session_state.get("target_column"))
        risky = role_df[role_df["泄露风险提示"] != ""]
        if risky.empty:
            st.success("未识别到明显结局/随访相关泄露风险变量。")
        else:
            for _, row in risky.iterrows():
                if row["泄露风险提示"]:
                    st.info(row["泄露风险提示"])
            render_dataframe(risky, key="qc_risky", height=300, hide_index=True)
    with tabs[5]:
        target_col = st.session_state.get("target_column")
        numeric_cols = working_df.select_dtypes(include=["number"]).columns.tolist()
        constant_cols = [col for col in working_df.columns if working_df[col].nunique(dropna=True) <= 1]
        high_missing = working_df.isna().mean()
        high_missing_cols = high_missing[high_missing > 0.4].sort_values(ascending=False)
        duplicate_rows = int(working_df.duplicated().sum())
        category_rows = []
        for col in working_df.columns:
            if col not in numeric_cols:
                category_rows.append({"变量": col, "唯一值数量": working_df[col].nunique(dropna=True), "样本量": working_df[col].notna().sum()})
        outlier_rows = []
        for col in numeric_cols:
            series = working_df[col].dropna()
            if len(series) < 4:
                continue
            q1, q3 = series.quantile([0.25, 0.75])
            iqr = q3 - q1
            if iqr == 0:
                continue
            lower, upper = q1 - 3 * iqr, q3 + 3 * iqr
            outlier_count = int(((series < lower) | (series > upper)).sum())
            if outlier_count:
                outlier_rows.append({"变量": col, "异常值数量": outlier_count, "异常值比例": outlier_count / len(series), "参考范围": f"{lower:.3g} ~ {upper:.3g}"})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("样本量", working_df.shape[0])
        c2.metric("特征数", max(working_df.shape[1] - 1, 0))
        c3.metric("重复行", duplicate_rows)
        c4.metric("常量列", len(constant_cols))
        if target_col in working_df.columns:
            y = working_df[target_col].dropna()
            if set(y.unique()).issubset({0, 1}):
                st.info(f"目标变量阳性率：{(y == 1).mean():.1%}；阴性率：{(y == 0).mean():.1%}。")
        if constant_cols:
            st.info(f"检测到常量列：{constant_cols}")
        if not high_missing_cols.empty:
            render_dataframe(high_missing_cols.reset_index(name="缺失率").rename(columns={"index": "变量"}), key="qc_high_missing", height=220, hide_index=True)
        if category_rows:
            render_dataframe(pd.DataFrame(category_rows), key="qc_category_unique", height=240, hide_index=True)
        if outlier_rows:
            render_dataframe(round_numeric_df(pd.DataFrame(outlier_rows), 4), key="qc_outlier_range", height=240, hide_index=True)
        if not constant_cols and high_missing_cols.empty and duplicate_rows == 0:
            st.success("建模前数据可用性检查未发现明显阻塞问题。")


def render_medical_config_page():
    render_step_intro("medical_config")
    render_data_source_status()
    df = st.session_state.get("working_df")
    if df is None:
        df = st.session_state.get("current_df")
    if df is None:
        df = st.session_state.get("raw_df")
    if df is None:
        st.info("请先上传数据。")
        return

    with st.container():
        c1, c2, c3 = st.columns(3)
        research_type = c1.selectbox("研究类型", ["诊断模型", "预后模型", "疗效预测", "风险分层", "疾病分类"], key="research_type")
        clinical_scenario = c2.selectbox("目标场景", ["筛查", "辅助诊断", "预测治疗反应", "复发风险预测"], key="clinical_scenario")
        has_external = c3.checkbox("是否有外部验证集", value=False, key="has_external_validation")
        c4, c5, c6 = st.columns(3)
        positive_label = c4.text_input("阳性类别含义", value="发生结局 / 应答 / 患病", key="positive_label")
        negative_label = c5.text_input("阴性类别含义", value="未发生结局 / 未应答 / 未患病", key="negative_label")
        multi_center = c6.checkbox("是否为多中心数据", value=False, key="is_multicenter")
        st.session_state["medical_context"] = {
            "研究类型": research_type,
            "目标场景": clinical_scenario,
            "阳性类别含义": positive_label,
            "阴性类别含义": negative_label,
            "是否有外部验证集": has_external,
            "是否为多中心数据": multi_center,
        }

    target_candidates = df.columns.tolist()
    target_guess = st.session_state.get("target_column") if st.session_state.get("target_column") in target_candidates else suggest_default_target_col(df)
    target_col = st.selectbox("结局变量 / 目标变量", options=target_candidates, index=target_candidates.index(target_guess) if target_guess in target_candidates else 0, key="medical_target_col")
    render_variable_recognition_summary(df, target_col)
    st.session_state["target_column"] = target_col
    task_type = infer_task_type(df, target_col, "自动判断")
    modeling_target = target_col
    if task_type == "分类":
        target_values = pd.Series(df[target_col]).dropna().unique().tolist()
        inferred_positive = infer_positive_class(df[target_col])
        positive_choice = inferred_positive
        if len(target_values) == 2:
            positive_choice = st.selectbox(
                "阳性类别 positive label",
                target_values,
                index=target_values.index(inferred_positive) if inferred_positive in target_values else 0,
                key="medical_positive_class_select",
                help="敏感度、特异度、PPV、NPV 和 ROC 均按该阳性类别计算。",
            )
        encoded, positive_class, encode_message = encode_binary_target(df[target_col], positive_choice)
        if encoded is not None:
            modeling_target = "__medical_target_binary__"
            df = df.copy()
            df[modeling_target] = encoded
            st.session_state["working_df"] = df
            st.session_state["current_df"] = df.copy()
            st.session_state["clean_df"] = df.copy()
            st.session_state["original_target_column"] = target_col
            st.session_state["positive_class"] = positive_class
            st.session_state["target_column"] = modeling_target
        elif encode_message:
            st.info(encode_message)
    st.session_state["current_task_type"] = task_type
    if not st.session_state.get("pending_train_config"):
        default_models = ["Random Forest Classifier"] if task_type == "分类" else ["Random Forest Regressor"]
        st.session_state["pending_train_config"] = {
            "model_names": default_models,
            "task_type": task_type,
            "test_size": 0.2,
            "speed_mode": "快速模式",
            "cv_folds": 3,
            "enable_cv": True,
        }
    st.info(f"自动识别任务类型：{task_type}。如需手动调整模型列表，可在建模步骤中修改。")

    role_df = build_variable_role_table(df, target_col)
    previous = st.session_state.get("variable_role_df")
    if previous is not None and set(previous["列名"]) == set(role_df["列名"]):
        role_df = previous
    role_df = enforce_target_role(role_df, target_col)
    st.session_state["variable_role_df"] = role_df

    col1, col2, col3 = st.columns([2, 1, 1])
    search = col1.text_input("变量名搜索", key="role_search")
    role_filter = col2.selectbox("按角色筛选", ["全部"] + ROLE_OPTIONS, key="role_filter")
    include_filter = col3.selectbox("按纳入状态筛选", ["全部", "纳入模型", "不纳入模型"], key="include_filter")
    filtered = role_df.copy()
    if search:
        filtered = filtered[filtered["列名"].astype(str).str.contains(search, case=False, na=False)]
    if role_filter != "全部":
        filtered = filtered[filtered["用户确认角色"] == role_filter]
    if include_filter == "纳入模型":
        filtered = filtered[filtered["是否纳入模型"] == True]
    elif include_filter == "不纳入模型":
        filtered = filtered[filtered["是否纳入模型"] == False]

    edited = render_data_editor(
        filtered,
        key="variable_role_editor",
        height=410,
    )
    st.checkbox("我确认需要将 ID 列纳入模型", value=False, key="force_include_id")
    if st.session_state.get("variable_role_df") is None:
        st.session_state["variable_role_df"] = role_df
    confirmed_pool, confirmed_summary = sync_confirmed_feature_pool_from_roles(
        df,
        modeling_target,
        st.session_state.get("variable_role_df"),
        excluded_cols=[target_col],
    )
    if confirmed_pool and not st.session_state.get("selected_features"):
        st.session_state["selected_features"] = confirmed_pool
        st.session_state["feature_columns"] = confirmed_pool
    with st.expander("查看当前 confirmed_feature_pool", expanded=False):
        st.caption("后续候选特征、模型训练和特征筛选都只能从该变量池中选择。泄露风险仅提示，不会自动排除。")
        render_dataframe(confirmed_summary, key="confirmed_feature_pool_preview", height=300, hide_index=True)
    if st.button("保存变量角色配置", key="btn_save_roles"):
        updated = role_df.copy()
        updated = updated.set_index("列名")
        edited = edited.set_index("列名")
        for col in ["用户确认角色", "是否纳入模型"]:
            updated.loc[edited.index, col] = edited[col]
        st.session_state["variable_role_df"] = enforce_target_role(updated.reset_index(), target_col)
        features, summary = sync_confirmed_feature_pool_from_roles(
            df,
            modeling_target,
            st.session_state["variable_role_df"],
            excluded_cols=[target_col],
        )
        st.session_state["selected_features"] = features
        st.session_state["feature_columns"] = features
        st.session_state["candidate_features"] = [col for col in st.session_state.get("candidate_features", []) if col in features]
        st.session_state["candidate_feature_set"] = [col for col in st.session_state.get("candidate_feature_set", []) if col in features]
        st.session_state["candidate_features_editor"] = st.session_state["candidate_features"]
        st.success(f"变量角色配置已保存。confirmed_feature_pool 当前包含 {len(features)} 个变量。")


def render_missing_page():
    render_step_intro("missing")
    render_data_source_status()
    df = st.session_state.get("working_df")
    if df is None:
        df = st.session_state.get("raw_df")
    if df is None:
        st.info("请先上传数据。")
        return
    missing_df = analyze_missing_values(df)
    render_dataframe(safe_display_df(missing_df), key="missing_table", height=330, hide_index=True)
    c1, c2, c3 = st.columns(3)
    numeric_strategy = c1.selectbox("数值型变量", ["不处理", "均值填充", "中位数填充", "众数填充", "删除含缺失值的行", "删除缺失比例超过阈值的列"], index=2, key="numeric_missing_strategy")
    categorical_strategy = c2.selectbox("分类型变量", ["不处理", "众数填充", "填充为 Unknown", "删除含缺失值的行", "删除缺失比例超过阈值的列"], index=1, key="categorical_missing_strategy")
    threshold = c3.slider("缺失比例阈值", 0.0, 1.0, 0.4, 0.05, key="missing_threshold")
    if st.button("应用缺失值处理", key="btn_apply_missing"):
        try:
            clean_df, summary = apply_missing_value_strategy(df, numeric_strategy, categorical_strategy, threshold)
            st.session_state["clean_df"] = clean_df
            st.session_state["current_df"] = clean_df.copy()
            st.session_state["missing_summary"] = summary
            st.session_state["preprocessing_applied"] = True
            st.session_state["preprocessing_summary"] = {
                **summary,
                "numeric_strategy": numeric_strategy,
                "categorical_strategy": categorical_strategy,
                "missing_threshold": threshold,
            }
            refresh_dataframe_metadata(clean_df, "缺失值处理后数据 clean_df")
            ensure_platform_task()
            task_stage("数据预处理完成", f"缺失值处理完成，剩余缺失值 {summary.get('remaining_missing', 0)}。", 25)
            record_feature_use("数据预处理", "应用缺失值处理", "缺失值处理")
        except Exception:
            st.error(
                safe_app_error_message(
                    scenario="user_operation", stage="missing_value_processing"
                )
            )

    clean_df = st.session_state.get("clean_df")
    if clean_df is not None:
        summary = st.session_state.get("preprocessing_summary") or st.session_state.get("missing_summary") or {"before_shape": df.shape, "after_shape": clean_df.shape, "deleted_columns": [], "deleted_rows": 0, "remaining_missing": int(clean_df.isna().sum().sum())}
        render_preprocessing_status_card(summary)
        cols = st.columns(4)
        cols[0].metric("处理前 shape", f"{summary['before_shape'][0]} x {summary['before_shape'][1]}")
        cols[1].metric("处理后 shape", f"{summary['after_shape'][0]} x {summary['after_shape'][1]}")
        cols[2].metric("删除行数", summary["deleted_rows"])
        cols[3].metric("剩余缺失值", summary["remaining_missing"])
        st.caption(f"被删除的列: {summary['deleted_columns'] if summary['deleted_columns'] else '无'}")
        st.caption(f"数值变量策略: {summary.get('numeric_strategy', '未记录')} | 分类变量策略: {summary.get('categorical_strategy', '未记录')}")
        preview_dataframe(clean_df, "缺失值处理后预览", "missing_clean")


def render_model_config_page():
    render_step_intro("model_config")
    render_data_source_status()
    df, training_source = current_training_dataframe()
    if df is None:
        st.info("请先完成缺失值处理，或上传数据后使用默认 clean_df。")
        return
    st.caption(f"当前训练数据来源：{training_source}")
    numeric_columns = df.select_dtypes(include=["number"]).columns.tolist()
    target_options = df.columns.tolist()
    target_col = st.session_state.get("original_target_column") or st.session_state.get("target_column")
    if target_col not in target_options:
        target_col = suggest_default_target_col(df)
    task_option = st.selectbox("任务类型", ["自动判断", "分类任务", "回归任务"], key="task_type_option")
    target_col = st.selectbox("目标变量", options=target_options, index=target_options.index(target_col) if target_col in target_options else 0, key="target_column_select")
    render_variable_recognition_summary(df, target_col)
    task_type = infer_task_type(df, target_col, task_option)
    modeling_target = target_col
    if task_type == "分类":
        encoded, positive_class, encode_message = encode_binary_target(df[target_col], infer_positive_class(df[target_col]))
        if encoded is not None:
            modeling_target = "__model_target_binary__"
            df = df.copy()
            df[modeling_target] = encoded
            st.session_state["clean_df"] = df
            st.session_state["current_df"] = df.copy()
            st.session_state["original_target_column"] = target_col
            st.session_state["positive_class"] = positive_class
        elif encode_message:
            st.info(encode_message)
    st.session_state["target_column"] = modeling_target
    st.session_state["current_task_type"] = task_type
    st.info(f"当前任务类型: {task_type}")

    role_df = st.session_state.get("variable_role_df")
    role_df = enforce_target_role(role_df, target_col)
    st.session_state["variable_role_df"] = role_df
    numeric_columns = df.select_dtypes(include=["number"]).columns.tolist()
    default_features = sanitize_feature_columns(get_model_features_from_roles(role_df, numeric_columns, modeling_target), modeling_target)
    if not default_features:
        excluded = {target_col, modeling_target, *infer_column_roles(df)["likely_non_feature_cols"]}
        default_features = [c for c in numeric_columns if c not in excluded]
    feature_options = [c for c in numeric_columns if c not in {target_col, modeling_target}]
    selected_features = sanitize_feature_columns(st.multiselect("建模变量", options=feature_options, default=[c for c in default_features if c in feature_options], key="selected_features_config"), modeling_target)
    st.session_state["selected_features"] = selected_features
    st.session_state["feature_columns"] = selected_features

    model_options = CLASSIFICATION_MODELS if task_type == "分类" else REGRESSION_MODELS
    default_models = ["Random Forest Classifier"] if task_type == "分类" else ["Random Forest Regressor"]
    st.markdown("### 训练参数")
    st.caption("默认使用随机森林以加快训练；如需模型比较，可手动添加其他模型。")
    selected_model_names = st.multiselect("选择模型", model_options, default=[m for m in default_models if m in model_options], key="config_model_names")
    st.checkbox("训练完成后保存当前模型，便于后续外部验证", value=True, key="auto_save_trained_model")
    c1, c2, c3 = st.columns(3)
    speed_mode = c1.selectbox("运行模式", ["快速模式", "标准模式"], key="config_speed_mode")
    test_size = c2.slider("测试集比例", 0.1, 0.4, 0.2, 0.05, key="config_test_size")
    cv_folds = c3.selectbox("CV 折数", [3, 5, 10], index=0, key="config_cv_folds")
    st.session_state["pending_train_config"] = {
        "model_names": selected_model_names,
        "task_type": task_type,
        "test_size": test_size,
        "speed_mode": speed_mode,
        "cv_folds": cv_folds,
        "enable_cv": True,
    }

    if task_type == "分类" and set(df[target_col].dropna().unique()).issubset({0, 1}):
        risk = sample_size_risk_summary(df, target_col, selected_features)
        st.session_state["sample_risk"] = risk
        cols = st.columns(5)
        cols[0].metric("总样本量 N", risk["总样本量 N"])
        cols[1].metric("阳性样本数", risk["阳性样本数"])
        cols[2].metric("阴性样本数", risk["阴性样本数"])
        cols[3].metric("阳性率", f"{risk['阳性率']:.1%}")
        cols[4].metric("EPV/EPP", f"{risk['EPV/EPP']:.2f}")
        for msg in risk["风险提示"]:
            if msg:
                st.info(msg)


def execute_training_job(df, selected_features, target_col, task_type, selected_model_names, test_size, speed_mode, enable_cv, cv_folds, feature_selection_method, top_k, top_n_features, training_source):
    st.markdown("### 训练任务正在运行")
    training_signature = json.dumps(
        [target_col, list(selected_features), list(selected_model_names), test_size, speed_mode, enable_cv, cv_folds, feature_selection_method, top_k],
        ensure_ascii=False,
    )
    if st.session_state.get("training_completed") and st.session_state.get("last_training_signature") == training_signature:
        st.info("相同数据与配置已有训练结果，已直接复用，避免重复训练。")
        return
    ensure_platform_task(target_col, selected_features, selected_model_names)
    ok, cleaned_features, leakage_messages = validate_no_target_leakage(df, selected_features, target_col, infer_column_roles(df).get("possible_id_cols", []))
    for message in leakage_messages:
        st.info(message)
    if not ok:
        task_stage("任务失败", "检测到目标泄漏或没有可用建模特征。", 100, status="failed",
                   error_message="检测到目标泄漏或没有可用建模特征。")
        st.error("检测到目标泄漏或没有可用建模特征，训练已停止。")
        return
    selected_features = cleaned_features
    st.session_state["selected_features"] = selected_features
    st.session_state["feature_columns"] = selected_features
    job = create_training_job_from_session(
        df,
        selected_features,
        target_col,
        task_type,
        selected_model_names,
        test_size,
        mode=st.session_state.get("task_mode", "quick"),
        speed_mode=speed_mode,
        enable_cv=enable_cv,
        cv_folds=cv_folds,
        feature_selection_method=feature_selection_method,
        top_k=top_k,
        top_n_features=top_n_features,
        training_source=training_source,
    )
    task_stage("模型训练已入队", f"训练任务已创建：{job['job_id']}。", 45, status="pending",
               model_candidates=selected_model_names)
    st.success(f"训练任务已提交，Job ID：{job['job_id']}。请启动 school_worker 执行，页面无需保持打开。")
    render_job_status(job["job_id"], load_training_result=True)
    return
    progress_bar = st.progress(0)
    status_text = st.empty()
    log_box = st.empty()
    start_time = time.time()
    training_log = [
        f"本次训练使用数据：{training_source}，shape={df.shape}",
        f"target_column = {target_col}",
        f"feature_columns count = {len(selected_features)}",
        f"target excluded from features = {target_col not in selected_features}",
    ]
    task_stage("特征筛选完成", f"最终进入训练的特征数：{len(selected_features)}。", 35,
               feature_count=len(selected_features), target_column=st.session_state.get("original_target_column") or target_col,
               target_labels_summary=target_labels_summary(st.session_state.get("raw_df"), st.session_state.get("original_target_column") or target_col))
    task_stage("模型训练开始", f"候选模型：{', '.join(selected_model_names)}", 45, status="running",
               model_candidates=selected_model_names)
    record_feature_use(task_mode_label(), "开始训练", "模型训练", {"feature_count": len(selected_features)})

    def progress_callback(step, total, message):
        status_text.info(f"当前任务：{message} ({step}/{total})")
        progress_bar.progress(stepped_progress_value(step, total))
        training_log.append(f"{step}/{total} {message}")
        task_stage("模型训练进度", message, min(70, 45 + int(step / max(total, 1) * 25)))
        log_box.text_area("训练日志", value="\n".join(training_log[-80:]), height=220, disabled=True, key=f"training_log_live_main_{step}_{len(training_log)}")

    result = train_multiple_models(df, selected_features, target_col, task_type, selected_model_names, test_size=test_size, speed_mode=speed_mode, progress_callback=progress_callback)
    training_log.extend(result.get("training_log", []))
    if not result.get("trained_models"):
        st.session_state["failed_models"] = result.get("failed_models", [])
        st.session_state["training_log"] = training_log
        task_stage("任务失败", "所有候选模型训练失败。", 100, status="failed", error_message="所有候选模型训练失败。")
        st.error("所有模型训练失败，请检查数据、目标变量和特征。")
        return

    best_artifacts = restore_original_class_labels(result["best_artifacts"]) if task_type == "分类" else result["best_artifacts"]
    result["best_artifacts"] = best_artifacts
    main_fi = result.get("feature_importance_df") if result.get("feature_importance_df") is not None else best_artifacts.get("feature_importance_df")
    main_fi = normalize_feature_importance_df(main_fi, source_model=result.get("best_model_name"))
    figures = {}
    if best_artifacts.get("confusion_matrix_df") is not None:
        figures["confusion_matrix"] = plot_confusion_matrix(best_artifacts["confusion_matrix_df"])
    if main_fi is not None:
        figures["feature_importance"] = plot_feature_importance(main_fi, top_n_features)
    if enable_cv:
        cv_result_df, cv_summary_df = cross_validate_model(df, selected_features, target_col, task_type, result["best_model_name"], cv_folds=cv_folds, feature_selection_method=feature_selection_method, top_k=top_k, speed_mode=speed_mode, progress_callback=progress_callback)
        st.session_state["cv_result_df"] = cv_result_df
        st.session_state["cv_summary_df"] = cv_summary_df

    finalize_training_state(result, df, selected_features, target_col, task_type, selected_model_names, test_size, speed_mode, enable_cv, cv_folds, training_source, figures, training_log, start_time)
    st.session_state["last_training_signature"] = training_signature
    task_stage("模型训练完成", f"最佳模型：{st.session_state.get('best_model_name')}。", 80,
               selected_model=st.session_state.get("best_model_name"),
               result_summary_json=st.session_state.get("best_model_result") or {})
    task_stage("图表生成完成", "混淆矩阵与特征重要性图已准备。", 90, status="succeeded")
    progress_bar.progress(clamp_progress_value(1.0))
    st.success(f"训练完成。成功模型：{len(result['trained_models'])} 个；失败模型：{len(result.get('failed_models', []))} 个；当前最佳模型：{st.session_state.get('best_model_name')}。")


def render_candidate_features_page():
    render_step_intro("candidate_features")
    df, training_source = current_training_dataframe()
    target_col = st.session_state.get("target_column")
    if df is None or target_col not in df.columns:
        st.info("请先完成数据上传、结局变量设置和缺失值处理。")
        return
    st.caption(f"当前数据来源：{training_source}")
    st.markdown("### 候选特征集构建")
    st.info("候选特征是进入模型比较和特征筛选的变量池。结局变量、ID/姓名列、分组列和外部验证标记列不应纳入模型。")

    role_df = st.session_state.get("variable_role_df")
    confirmed_pool = st.session_state.get("confirmed_feature_pool") or []
    excluded_df = st.session_state.get("confirmed_feature_excluded_summary")
    if not confirmed_pool:
        confirmed_pool, excluded_df = sync_confirmed_feature_pool_from_roles(
            df,
            target_col,
            role_df,
            excluded_cols=[st.session_state.get("original_target_column")],
        )
    available_features = [col for col in confirmed_pool if col in df.columns and col != target_col]
    if excluded_df is None:
        excluded_df = pd.DataFrame(columns=["列名", "是否纳入", "排除原因", "泄露风险提示"])
    if not available_features:
        st.warning("confirmed_feature_pool 为空。请返回变量角色确认表，至少保留 2 个纳入模型的变量。")
        render_dataframe(excluded_df, key="candidate_confirmed_empty_summary", height=300, hide_index=True)
        return
    source = st.radio(
        "候选特征来源方式",
        ["手动选择候选特征", "自动单因素筛选", "上传/读取单因素-多因素结果表"],
        horizontal=False,
        key="candidate_source_radio",
    )
    p_threshold = st.select_slider("P 值阈值", options=[0.01, 0.05, 0.1, 0.2, 0.5], value=0.1, key="candidate_p_threshold")
    current_candidates = st.session_state.get("candidate_features") or st.session_state.get("candidate_feature_set") or []
    current_candidates = [col for col in current_candidates if col in available_features and col != target_col]
    source_signature = (source, float(p_threshold), tuple(available_features))

    if source == "手动选择候选特征":
        initial_candidate_features, unmatched = build_candidate_features(available_features, source, user_selected=(current_candidates or available_features))
    elif source == "自动单因素筛选":
        st.caption("数值变量使用 Mann-Whitney U 检验；分类变量使用 Fisher 精确检验或卡方检验。单因素结果用于构建候选池，最终筛选仍在训练集内部完成。")
        uni_df = univariate_screening(df, target_col, available_features, st.session_state.get("positive_class", 1))
        st.session_state["candidate_univariate_df"] = uni_df
        render_dataframe(round_numeric_df(uni_df, 4), key="candidate_univariate_table", height=340, hide_index=True)
        screened = extract_candidates_from_univariate_table(uni_df, p_threshold)
        initial_candidate_features, unmatched = build_candidate_features(available_features, source, screening_results=screened)
        st.session_state["candidate_auto_features"] = initial_candidate_features
        if unmatched:
            st.caption(f"自动筛选结果中 {len(unmatched)} 个变量不在 confirmed_feature_pool 中，已忽略。")
    else:
        result_file = st.file_uploader("上传单因素/多因素结果表", type=["xlsx", "xls", "csv"], key="candidate_result_table_uploader")
        if result_file is None:
            st.info("请上传包含变量名和 P 值的 Excel/CSV 结果表。")
            initial_candidate_features, unmatched = build_candidate_features(available_features, source, user_selected=current_candidates)
        else:
            result_sheet = None
            if result_file.name.lower().endswith((".xlsx", ".xls")):
                result_sheet = st.selectbox("选择结果表工作表 sheet", get_excel_sheet_names(result_file), key="candidate_result_sheet")
            table_df = load_uploaded_file(result_file, sheet_name=result_sheet)
            cols = table_df.columns.tolist()
            c1, c2, c3 = st.columns(3)
            variable_col = c1.selectbox("变量名列", cols, key="candidate_table_var_col")
            p_col = c2.selectbox("P值列", cols, key="candidate_table_p_col")
            effect_options = ["无"] + cols
            effect_col = c3.selectbox("OR/HR/Beta列", effect_options, key="candidate_table_effect_col")
            matched, failed, parsed = match_uploaded_univariate_table(
                table_df,
                available_features,
                variable_col,
                p_col,
                None if effect_col == "无" else effect_col,
                p_threshold,
            )
            initial_candidate_features, unmatched = build_candidate_features(available_features, source, screening_results=matched + failed)
            st.session_state["candidate_auto_features"] = initial_candidate_features
            render_dataframe(round_numeric_df(parsed, 4), key="candidate_uploaded_table_preview", height=260, hide_index=True)
            all_unmatched = list(dict.fromkeys((failed or []) + (unmatched or [])))
            if all_unmatched:
                st.warning(f"以下变量达到阈值但未进入 confirmed_feature_pool，已忽略：{all_unmatched}")

    if st.session_state.get("candidate_source_signature") != source_signature:
        st.session_state["candidate_features"] = [col for col in initial_candidate_features if col in available_features and col != target_col]
        st.session_state["candidate_source_signature"] = source_signature
        st.session_state["candidate_features_editor"] = st.session_state["candidate_features"]

    st.markdown("### 候选特征确认")
    st.caption("请确认将进入模型训练的候选变量。可直接搜索、添加或删除变量。")
    q1, q2, q3 = st.columns(3)
    if q1.button("全选可用特征", key="candidate_select_all", use_container_width=True):
        st.session_state["candidate_features"] = list(available_features)
        st.session_state["candidate_features_editor"] = list(available_features)
    if q2.button("清空候选特征", key="candidate_clear_all", use_container_width=True):
        st.session_state["candidate_features"] = []
        st.session_state["candidate_features_editor"] = []
    auto_features = [col for col in st.session_state.get("candidate_auto_features", []) if col in available_features]
    if q3.button("恢复自动筛选结果", key="candidate_restore_auto", use_container_width=True, disabled=not bool(auto_features)):
        st.session_state["candidate_features"] = auto_features
        st.session_state["candidate_features_editor"] = auto_features

    editor_default = [col for col in st.session_state.get("candidate_features", []) if col in available_features and col != target_col]
    if "candidate_features_editor" not in st.session_state:
        st.session_state["candidate_features_editor"] = editor_default
    else:
        st.session_state["candidate_features_editor"] = [
            col for col in st.session_state["candidate_features_editor"] if col in available_features and col != target_col
        ]
    final_candidates = st.multiselect(
        "候选特征",
        available_features,
        key="candidate_features_editor",
    )
    final_candidates = [col for col in final_candidates if col in available_features and col != target_col]
    st.session_state["candidate_features"] = final_candidates
    c1, c2, c3 = st.columns(3)
    c1.metric("候选特征数量", len(final_candidates))
    c2.metric("confirmed_feature_pool", len(available_features))
    c3.metric("目标变量是否排除", "是" if target_col not in final_candidates else "否")
    if len(final_candidates) < 2:
        st.warning("候选特征少于 2 个，无法进行可靠的多模型比较和特征筛选。")
    detail_rows = [{"变量名": col, "是否纳入": "是", "变量类型/原因": "候选特征"} for col in final_candidates]
    for _, row in excluded_df.iterrows():
        if normalize_include_value(row.get("是否纳入")):
            continue
        detail_rows.append({"变量名": row.get("列名", row.get("变量")), "是否纳入": "否", "变量类型/原因": row.get("排除原因")})
    with st.expander("查看候选特征与排除变量列表", expanded=False):
        render_dataframe(pd.DataFrame(detail_rows), key="candidate_feature_detail_table", height=320, hide_index=True)
    if st.button("确认候选特征", key="btn_save_candidate_features", type="primary"):
        if target_col in final_candidates:
            st.error("候选特征中包含结局变量，已阻止保存。")
        elif len(final_candidates) < 2:
            st.error("请至少保留 2 个候选特征。")
        else:
            st.session_state["candidate_feature_set"] = final_candidates
            st.session_state["candidate_features"] = final_candidates
            st.session_state["candidate_feature_excluded_df"] = excluded_df
            st.session_state["candidate_source"] = source
            st.session_state["candidate_feature_ready"] = True
            st.session_state["selected_features"] = final_candidates
            st.session_state["feature_columns"] = final_candidates
            st.session_state["final_model_features"] = final_candidates
            mark_step_completed("candidate_features")
            st.success("候选特征集已保存，将用于后续多模型比较和特征筛选。")


def render_standard_training_page():
    render_step_intro("training")
    df, training_source = current_training_dataframe()
    target_col = st.session_state.get("target_column")
    final_model_features = get_final_model_features()
    if df is None or target_col not in df.columns:
        st.info("请先完成数据上传和结局变量设置。")
        return
    ok_flow, flow_issues, missing_candidate_detail = validate_feature_flow_consistency(
        df,
        target_col,
        st.session_state.get("confirmed_feature_pool") or [],
        st.session_state.get("candidate_features") or [],
        final_model_features,
    )
    st.info(f"当前用于建模的特征数：{len(final_model_features)}")
    with st.expander("查看最终建模特征", expanded=False):
        st.write(final_model_features)
        if missing_candidate_detail is not None and not missing_candidate_detail.empty:
            render_dataframe(missing_candidate_detail, key="standard_training_missing_candidate_detail", height=240, hide_index=True)
    if not ok_flow:
        for issue in flow_issues:
            st.error(issue)
        return
    if len(final_model_features) < 2:
        st.info("请先在“候选特征集构建”步骤保存至少 2 个候选特征。")
        return
    if st.session_state.get("active_training_job_id") and not st.session_state.get("training_completed"):
        render_job_status(st.session_state.get("active_training_job_id"), load_training_result=True)
    st.info("敏感度表示实际阳性患者被模型识别出来的比例；特异度表示实际阴性患者被正确排除的比例。医学预测模型不能只看准确率，尤其在阳性事件较少时。")
    pool, optional_messages = get_standard_model_pool(random_state=42, include_optional=True)
    with st.expander("可选模型依赖状态", expanded=False):
        st.caption("XGBoost / LightGBM 会始终显示在模型池中；当前环境未安装时，训练会自动跳过，不影响基础模型。")
        st.write(f"XGBoost：{'已安装' if pool.get('XGBoost') is not None else '未安装'}")
        st.write(f"LightGBM：{'已安装' if pool.get('LightGBM') is not None else '未安装'}")
        for message in optional_messages:
            st.caption(message)
    default_models = [name for name in ["Random Forest"] if name in pool]
    c1, c2, c3 = st.columns(3)
    selected_model_names = c1.multiselect("模型池", list(pool.keys()), default=default_models, key="standard_model_names")
    st.caption("默认使用随机森林以加快训练；如需模型比较，可手动添加其他模型。")
    st.checkbox("训练完成后保存当前模型，便于后续外部验证", value=True, key="auto_save_trained_model")
    test_size = c2.slider("测试集比例", 0.1, 0.4, 0.2, 0.05, key="standard_test_size")
    random_state = c3.number_input("random_state", min_value=0, max_value=9999, value=42, step=1, key="standard_random_state")
    st.markdown("### 验证策略")
    st.caption("医学数据样本量通常有限，单次划分可能导致结果不稳定。Stratified 5-fold CV 会在训练集内部进行分层验证，使每一折的阳性/阴性比例接近总体，更适合用于模型比较和选择。")
    validation_label = st.radio(
        "验证策略",
        ["Stratified K-fold CV + 独立测试集", "单次训练/测试集划分"],
        index=0,
        horizontal=True,
        key="standard_validation_strategy_label",
    )
    validation_strategy = "stratified_kfold" if validation_label.startswith("Stratified") else "holdout"
    v1, v2 = st.columns(2)
    cv_folds = v1.selectbox("CV 折数", [3, 5, 10], index=1, disabled=validation_strategy == "holdout", key="standard_cv_folds")
    stratify = v2.checkbox("按结局分层抽样 stratify=y", value=True, key="standard_stratify")
    st.caption("交叉验证用于在训练集内部更稳定地比较模型；独立测试集仍用于最终内部验证，避免模型选择过程污染测试集。")
    if st.button("开始多模型训练与比较", key="btn_standard_compare_models", type="primary"):
        training_signature = json.dumps(
            [target_col, final_model_features, selected_model_names, float(test_size), int(random_state), validation_strategy, int(cv_folds)],
            ensure_ascii=False,
        )
        if st.session_state.get("training_completed") and st.session_state.get("last_training_signature") == training_signature:
            st.info("相同数据与配置已有训练结果，已直接复用，避免重复训练。")
            return
        ensure_platform_task(target_col, final_model_features, selected_model_names)
        job = create_training_job_from_session(
            df,
            final_model_features,
            target_col,
            "分类",
            selected_model_names,
            float(test_size),
            mode="standard_modeling",
            random_state=int(random_state),
            stratify=bool(stratify),
            validation_strategy=validation_strategy,
            cv_folds=int(cv_folds) if validation_strategy == "stratified_kfold" else 0,
            training_source=training_source,
        )
        st.session_state["last_training_signature"] = training_signature
        task_stage("模型训练已入队", f"标准建模训练任务已创建：{job['job_id']}。", 45, status="pending",
                   model_candidates=selected_model_names)
        st.success(f"标准建模训练任务已提交，Job ID：{job['job_id']}。请启动 school_worker 执行。")
        render_job_status(job["job_id"], load_training_result=True)
        return
        try:
            start = time.time()
            task_stage("特征筛选完成", f"最终进入训练的特征数：{len(final_model_features)}。", 35,
                       feature_count=len(final_model_features), target_column=st.session_state.get("original_target_column") or target_col,
                       target_labels_summary=target_labels_summary(df, st.session_state.get("original_target_column") or target_col))
            task_stage("模型训练开始", f"候选模型：{', '.join(selected_model_names)}", 45, status="running",
                       model_candidates=selected_model_names)
            record_feature_use("标准建模", "开始训练", "模型训练", {"feature_count": len(final_model_features)})
            with st.spinner("正在按统一 Pipeline 训练模型..."):
                result = compare_standard_models(
                    df,
                    final_model_features,
                    target_col,
                    selected_model_names,
                    test_size=float(test_size),
                    random_state=int(random_state),
                    stratify=stratify,
                    validation_strategy=validation_strategy,
                    cv_folds=int(cv_folds),
                )
            metrics_df = result["model_metrics"]
            if metrics_df.empty:
                st.session_state["failed_models"] = result.get("failed_models", [])
                st.error("所有模型训练失败，请检查目标变量、候选特征或样本量。")
                task_stage("任务失败", "所有标准建模候选模型训练失败。", 100, status="failed",
                           error_message="所有标准建模候选模型训练失败。")
                if result.get("failed_models"):
                    render_dataframe(pd.DataFrame(result["failed_models"]), key="standard_failed_models", height=220, hide_index=True)
                return
            rec, reason = recommend_best_model(metrics_df, "敏感度优先")
            best_model_name = rec.get("model_name") if rec else metrics_df.iloc[0]["model_name"]
            artifacts = result.get("artifacts", {})
            best_artifacts = artifacts.get(best_model_name, {})
            best_artifacts = restore_original_class_labels(best_artifacts)
            artifacts[best_model_name] = best_artifacts
            figures = {
                "standard_multi_roc": plot_multi_model_roc(artifacts, split="test", title="多模型测试集 ROC 曲线对比"),
                "standard_multi_cm": plot_multi_confusion_matrices(artifacts, title="多模型测试集混淆矩阵对比"),
                "standard_metric_bars": plot_metric_bars(metrics_df, title="多模型测试集性能对比"),
            }
            if best_artifacts.get("feature_importance_df") is not None:
                best_artifacts["feature_importance_df"] = normalize_feature_importance_df(
                    best_artifacts["feature_importance_df"],
                    source_model=best_model_name,
                )
                artifacts[best_model_name]["feature_importance_df"] = best_artifacts["feature_importance_df"]
                figures["feature_importance"] = plot_standard_feature_importance(best_artifacts["feature_importance_df"], 20, "最终模型特征重要性 Top 20")
            st.session_state["standard_modeling_result"] = result
            st.session_state["standard_split"] = result.get("split")
            st.session_state["cv_fold_results"] = result.get("cv_fold_results")
            st.session_state["standard_optional_model_messages"] = result.get("optional_messages", [])
            st.session_state["trained_models"] = result["trained_models"]
            st.session_state["training_artifacts"] = artifacts
            st.session_state["failed_models"] = result.get("failed_models", [])
            st.session_state["model_metrics"] = metrics_df
            st.session_state["model_results"] = metrics_df
            st.session_state["standard_model_results"] = metrics_df
            st.session_state["best_model"] = result["trained_models"].get(best_model_name)
            st.session_state["best_model_name"] = best_model_name
            st.session_state["best_model_result"] = rec
            st.session_state["best_model_selection_metric"] = "敏感度优先"
            st.session_state["best_model_selection_reason"] = reason
            st.session_state["metrics"] = best_artifacts.get("metrics")
            st.session_state["result_df"] = best_artifacts.get("result_df")
            st.session_state["confusion_matrix_df"] = best_artifacts.get("confusion_matrix_df")
            st.session_state["feature_importance_df"] = normalize_feature_importance_df(
                best_artifacts.get("feature_importance_df"),
                source_model=best_model_name,
            )
            st.session_state["feature_columns"] = final_model_features
            st.session_state["selected_features"] = final_model_features
            st.session_state["final_model_features"] = final_model_features
            st.session_state["train_config"] = {
                "model_names": selected_model_names,
                "task_type": "分类",
                "test_size": test_size,
                "random_state": int(random_state),
                "stratify": stratify,
                "validation_strategy": validation_strategy,
                "cv_folds": int(cv_folds) if validation_strategy == "stratified_kfold" else 0,
            }
            st.session_state["figures_dict"] = figures
            st.session_state["has_results"] = True
            st.session_state["report_ready"] = True
            st.session_state["training_completed"] = True
            st.session_state["current_task_type"] = "分类"
            st.session_state["training_time"] = round(time.time() - start, 2)
            st.session_state["training_log"] = [
                f"标准建模使用数据：{training_source}，shape={df.shape}",
                f"最终建模特征数：{len(final_model_features)}",
                f"验证策略：{validation_label}",
                f"成功模型：{len(result['trained_models'])}",
            ]
            st.session_state["last_training_signature"] = training_signature
            update_medical_outputs()
            mark_step_completed("training")
            task_stage("模型训练完成", f"推荐模型：{best_model_name}。", 80,
                       selected_model=best_model_name, result_summary_json=rec or {})
            saved_model = save_best_model_if_requested()
            if saved_model:
                st.info(f"模型已保存：{saved_model['model_id']}，可用于后续外部验证。")
            task_stage("图表生成完成", "模型对比、ROC 与特征重要性图已准备。", 90, status="succeeded")
            st.success(f"{'多模型比较完成' if len(selected_model_names) > 1 else '模型训练完成'}。当前训练模型：{best_model_name}。")
        except Exception as exc:
            task_stage("任务失败", str(exc)[:300], 100, status="failed", error_message=str(exc)[:500])
            st.error(f"标准建模训练失败: {exc}")
            st.exception(exc)

    metrics_df = st.session_state.get("model_metrics")
    if metrics_df is not None and not metrics_df.empty:
        st.markdown("### 核心指标概览")
        render_dashboard_metric_cards(metrics_df, key_prefix="standard_training")
        display_cols = [c for c in [
            "model_name", "cv_sen_mean", "cv_sen_std", "cv_spe_mean", "cv_spe_std", "cv_auc_mean", "cv_auc_std", "cv_f1_mean", "cv_f1_std",
            "test_sen", "test_spe", "test_auc", "test_f1", "test_ACC", "test_Sen", "test_Spe", "test_AUC", "test_F1",
            "train_auc", "auc_gap", "acc_gap", "training_time_sec",
        ] if c in metrics_df.columns]
        render_dataframe(round_numeric_df(metrics_df[display_cols], 4), key="standard_training_metrics", height=300, hide_index=True)
        if "cv_auc_mean" in metrics_df.columns and metrics_df["cv_auc_mean"].notna().any():
            cv_display = metrics_df.copy()
            cv_display["CV Sen mean ± std"] = cv_display.apply(lambda r: f"{r.get('cv_sen_mean', np.nan):.3f} ± {r.get('cv_sen_std', np.nan):.3f}", axis=1)
            cv_display["CV Spe mean ± std"] = cv_display.apply(lambda r: f"{r.get('cv_spe_mean', np.nan):.3f} ± {r.get('cv_spe_std', np.nan):.3f}", axis=1)
            cv_display["CV AUC mean ± std"] = cv_display.apply(lambda r: f"{r.get('cv_auc_mean', np.nan):.3f} ± {r.get('cv_auc_std', np.nan):.3f}", axis=1)
            cv_display["CV F1 mean ± std"] = cv_display.apply(lambda r: f"{r.get('cv_f1_mean', np.nan):.3f} ± {r.get('cv_f1_std', np.nan):.3f}", axis=1)
            summary_cols = [c for c in ["model_name", "CV Sen mean ± std", "CV Spe mean ± std", "CV AUC mean ± std", "CV F1 mean ± std", "test_sen", "test_spe", "test_auc", "auc_gap"] if c in cv_display.columns]
            st.markdown("### CV 汇总表")
            render_dataframe(round_numeric_df(cv_display[summary_cols], 4), key="standard_cv_summary_table", height=300, hide_index=True)
            fig_cv = go.Figure()
            fig_cv.add_trace(go.Bar(
                x=cv_display["model_name"],
                y=cv_display["cv_auc_mean"],
                error_y=dict(type="data", array=cv_display["cv_auc_std"]),
                name="CV AUC mean ± std",
                marker_color=[color_for_model(name, idx) for idx, name in enumerate(cv_display["model_name"])],
            ))
            fig_cv.update_layout(title="CV AUC 稳定性", xaxis_title="模型", yaxis_title="CV AUC", yaxis_range=[0, 1], template="plotly_white")
            render_plotly_chart_card(fig_cv, "CV AUC 稳定性", "展示不同模型在交叉验证中的 AUC 均值与波动情况。", "standard_cv_auc_stability")
            cv_fold_results = st.session_state.get("cv_fold_results")
            if cv_fold_results is not None and not cv_fold_results.empty:
                with st.expander("查看每折交叉验证结果", expanded=False):
                    render_dataframe(round_numeric_df(public_failure_dataframe(cv_fold_results), 4), key="standard_cv_fold_results", height=340, hide_index=True)
        figures = st.session_state.get("figures_dict", {})
        if figures.get("standard_multi_roc") is not None:
            st.caption("ROC 曲线展示的是独立测试集表现，不是 CV 平均 ROC。")
            render_plotly_chart_card(figures["standard_multi_roc"], "测试集 ROC 曲线", "ROC 曲线展示的是独立测试集表现，不是 CV 平均 ROC。", "standard_training_multi_roc")
        if figures.get("standard_metric_bars") is not None:
            render_plotly_chart_card(figures["standard_metric_bars"], "模型指标对比", "用于比较候选模型在关键指标上的表现。", "standard_training_metric_bars")
        if st.session_state.get("failed_models"):
            with st.expander("查看失败模型", expanded=False):
                render_dataframe(public_failure_dataframe(pd.DataFrame(st.session_state["failed_models"])), key="standard_training_failed_models_done", height=220, hide_index=True)


def render_quick_job_details(job):
    if not st.session_state.get("quick_job_details_expanded"):
        return
    with st.expander("当前 Job 详情", expanded=True):
        st.write(f"Job ID：{job.get('job_id')}")
        st.write(f"状态：{job.get('status')}")
        st.write(f"真实进度：{job.get('progress')}%" if job.get("progress") is not None else "真实进度：未提供")
        st.write(f"创建时间：{job.get('created_at') or '未记录'}")
        st.write(f"开始时间：{job.get('started_at') or '尚未开始'}")
        if job.get("error_message"):
            message = (
                public_job_error_message(job.get("error_message"))
                if job.get("status") == "failed"
                else job["error_message"]
            )
            st.write(f"当前阶段 / 错误信息：{message}")


def render_quick_job_waiting_actions(job):
    back_col, refresh_col, details_col = st.columns(3)
    with back_col:
        st.button(
            "返回工作台，任务后台继续",
            key="quick_job_return_dashboard",
            use_container_width=True,
            on_click=quick_return_dashboard_callback,
        )
    with refresh_col:
        st.button(
            "刷新任务状态",
            key="quick_job_refresh_status",
            use_container_width=True,
            on_click=quick_refresh_job_status_callback,
        )
    with details_col:
        st.button(
            "查看任务详情",
            key="quick_job_show_details",
            use_container_width=True,
            on_click=quick_show_job_details_callback,
        )
    render_quick_job_details(job)


def render_quick_auto_training_page():
    render_step_intro("training")
    job = get_active_quick_training_job()
    if not job:
        st.error("未找到当前快速建模 Job，请返回上传步骤重新提交。")
        st.button(
            "返回修改并重新提交",
            key="quick_job_missing_retry",
            type="primary",
            on_click=quick_retry_after_failure_callback,
        )
        return

    status = job.get("status")
    action_message = st.session_state.get("quick_job_action_message")
    if action_message:
        st.warning(action_message)
    if status == "queued":
        st.markdown("## 快速建模任务已提交")
        st.info("训练任务已提交，正在等待 Worker 处理")
        st.caption(f"Job ID：{job['job_id']} · 等待执行")
        render_quick_job_waiting_actions(job)
        st.button(
            "取消任务并改为手动配置",
            key="quick_job_cancel_and_configure",
            use_container_width=True,
            on_click=quick_cancel_queued_job_and_configure_callback,
        )
        return

    if status == "running":
        st.markdown("## 正在执行快速医学建模")
        current_stage = job.get("error_message") or "Worker 已领取任务，正在训练"
        st.info(f"正在训练 · {current_stage}")
        progress = job.get("progress")
        if progress is not None and int(progress) > 0:
            st.progress(clamp_progress_value(int(progress) / 100), text=f"真实 Job 进度 {int(progress)}%")
        st.caption(f"Job ID：{job['job_id']}")
        render_quick_job_waiting_actions(job)
        st.caption("任务已开始执行，当前取消 API 不支持取消 running Job；可返回工作台让任务继续运行。")
        return

    if status == "success":
        if not st.session_state.get("training_completed"):
            load_training_job_result_into_session(job)
        st.markdown("## 快速建模完成")
        st.success("建模完成，结果和报告数据已生成。")
        result_col, report_col, home_col = st.columns(3)
        with result_col:
            st.button(
                "查看建模结果",
                key="quick_job_view_results",
                type="primary",
                use_container_width=True,
                on_click=quick_view_results_callback,
            )
        with report_col:
            st.button(
                "进入报告",
                key="quick_job_open_report",
                use_container_width=True,
                on_click=quick_open_report_callback,
            )
        with home_col:
            st.button(
                "返回工作台",
                key="quick_job_success_return_dashboard",
                use_container_width=True,
                on_click=quick_return_dashboard_callback,
            )
        if st.session_state.get("quick_auto_show_results") and st.session_state.get("model_metrics") is not None:
            metrics_df = st.session_state["model_metrics"]
            st.markdown("### 建模结果")
            render_dashboard_metric_cards(metrics_df, key_prefix="quick_auto_results")
            render_dataframe(round_numeric_df(metrics_df), key="quick_auto_metrics", height=260, hide_index=True)
            render_best_model_selection_panel("quick_auto_results")
        return

    if status in {"failed", "cancelled"}:
        st.markdown("## 快速建模失败" if status == "failed" else "## 快速建模任务已取消")
        st.error(
            public_job_error_message(job.get("error_message"))
            if status == "failed"
            else "任务已取消。"
        )
        reason_col, modify_col, resubmit_col = st.columns(3)
        with reason_col:
            st.button(
                "查看失败原因",
                key="quick_job_failure_details",
                use_container_width=True,
                on_click=quick_show_job_details_callback,
            )
        with modify_col:
            st.button(
                "返回修改配置",
                key="quick_job_retry",
                use_container_width=True,
                on_click=quick_retry_after_failure_callback,
            )
        with resubmit_col:
            st.button(
                "重新提交任务",
                key="quick_job_resubmit",
                type="primary",
                use_container_width=True,
                disabled=not bool(st.session_state.get("target_column")),
                on_click=run_quick_medical_analysis,
                args=(st.session_state.get("target_column"),),
            )
        render_quick_job_details(job)
        return

    st.info(f"任务当前状态：{status or '未知'}")


def render_training_page():
    if st.session_state.get("task_mode") == "standard":
        render_standard_training_page()
        return
    if st.session_state.get("task_mode") == "quick" and st.session_state.get("quick_execution_path") == "auto":
        render_quick_auto_training_page()
        return
    render_step_intro("training")
    render_data_source_status()
    df, training_source = current_training_dataframe()
    target_col = st.session_state.get("target_column")
    selected_features = sanitize_feature_columns(st.session_state.get("selected_features") or [], target_col)
    st.session_state["selected_features"] = selected_features
    st.session_state["feature_columns"] = selected_features
    task_type = st.session_state.get("current_task_type")
    if df is None or not target_col or not selected_features or not task_type:
        st.info("请先完成医学变量配置和建模配置。")
        return
    if st.session_state.get("active_training_job_id") and not st.session_state.get("training_completed"):
        render_job_status(st.session_state.get("active_training_job_id"), load_training_result=True)
    if st.session_state.get("training_completed"):
        success_count = len(st.session_state.get("trained_models") or {})
        fail_count = len(st.session_state.get("failed_models") or [])
        metrics_df = st.session_state.get("model_metrics")
        train_n = int(metrics_df["train_samples"].max()) if metrics_df is not None and "train_samples" in metrics_df.columns else "未记录"
        test_n = int(metrics_df["test_samples"].max()) if metrics_df is not None and "test_samples" in metrics_df.columns else "未记录"
        st.success(
            "训练完成\n\n"
            f"成功模型：{success_count} 个\n\n"
            f"失败模型：{fail_count} 个\n\n"
            f"本次训练使用数据：{st.session_state.get('last_training_data_source', training_source)}\n\n"
            f"训练集样本数：{train_n}\n\n"
            f"测试集样本数：{test_n}"
        )
        if metrics_df is not None:
            st.markdown("### 性能对比摘要")
            if st.session_state.get("saved_model_id"):
                st.success(f"模型已保存，模型 ID：{st.session_state['saved_model_id']}。可用于后续外部验证。")
            render_dashboard_metric_cards(metrics_df, key_prefix="training_done")
            display_cols = [c for c in ["model_name", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "AUPRC", "Sensitivity", "Specificity", "PPV", "NPV", "auc_gap", "overfit_risk", "comprehensive_score"] if c in metrics_df.columns]
            render_dataframe(round_numeric_df(metrics_df[display_cols]), key="training_summary_after_done", height=220, hide_index=True)
            render_best_model_selection_panel("training_done")

    pending_cfg = st.session_state.get("pending_train_config") or {}
    model_options = CLASSIFICATION_MODELS if task_type == "分类" else REGRESSION_MODELS
    default_models = ["Random Forest Classifier"] if task_type == "分类" else ["Random Forest Regressor"]
    tabs = st.tabs(["模型选择", "训练进度", "性能对比", "ROC / PR 曲线"])
    with tabs[0]:
        pending_models = pending_cfg.get("model_names") or [m for m in default_models if m in model_options]
        st.caption("默认使用随机森林以加快训练；如需模型比较，可手动添加其他模型。")
        selected_model_names = st.multiselect("选择模型", model_options, default=[m for m in pending_models if m in model_options], key="train_model_names")
        st.checkbox("训练完成后保存当前模型，便于后续外部验证", value=True, key="auto_save_trained_model")
        c1, c2, c3 = st.columns(3)
        speed_mode = c1.selectbox("运行模式", ["快速模式", "标准模式"], index=0 if pending_cfg.get("speed_mode", "快速模式") == "快速模式" else 1, key="speed_mode")
        test_size = c2.slider("测试集比例", 0.1, 0.4, float(pending_cfg.get("test_size", 0.2)), 0.05, key="test_size")
        top_n_features = c3.slider("特征重要性显示数量", 5, 50, 20, 5, key="top_n_features")
        with st.expander("交叉验证与多模型对比", expanded=False):
            enable_cv = st.checkbox("启用交叉验证", value=bool(pending_cfg.get("enable_cv", True)), key="enable_cv")
            fold_options = [3, 5, 10]
            cv_folds = st.selectbox("CV 折数", fold_options, index=fold_options.index(int(pending_cfg.get("cv_folds", 3))) if int(pending_cfg.get("cv_folds", 3)) in fold_options else 0, key="cv_folds")
            feature_selection_method = st.selectbox("特征筛选方法", ["不筛选", "方差过滤", "单因素TopK"], key="cv_feature_selection")
            top_k = st.slider("CV TopK", 1, max(1, len(selected_features)), min(20, max(1, len(selected_features))), key="cv_top_k")
            enable_compare = st.checkbox("启用多模型 CV 对比", value=False, key="enable_compare")
            compare_metric = st.selectbox("排序指标", ["ROC-AUC", "F1-score", "Accuracy"] if task_type == "分类" else ["R2", "MAE", "RMSE"], key="compare_metric")
            compare_models = st.multiselect("对比模型", model_options, default=selected_model_names, key="compare_models")
            compare_feature_methods = st.multiselect("对比筛选方法", ["不筛选", "方差过滤", "单因素TopK"], default=["不筛选"], key="compare_feature_methods")
            top_k_list = [10, 20, 50]
        total_tasks = calculate_total_tasks(enable_cv, cv_folds, enable_compare, compare_models, compare_feature_methods, top_k_list, selected_model_names)
        st.info(f"预计训练任务数: {total_tasks}")
        train_clicked = st.button("开始第一阶段训练", key="btn_train")
        if train_clicked:
            if not selected_model_names:
                st.error("请至少选择一个模型。")
            else:
                execute_training_job(df, selected_features, target_col, task_type, selected_model_names, test_size, speed_mode, enable_cv, cv_folds, feature_selection_method, top_k, top_n_features, training_source)

    with tabs[1]:
        if st.session_state.get("training_completed"):
            success_count = len(st.session_state.get("trained_models") or {})
            fail_count = len(st.session_state.get("failed_models") or [])
            st.success(f"训练完成，共成功训练 {success_count} 个模型，失败 {fail_count} 个模型。")
            st.caption(f"本次训练使用数据：{st.session_state.get('last_training_data_source', training_source)}，shape={st.session_state.get('last_training_shape', df.shape if df is not None else None)}")
            if st.session_state.get("training_log"):
                st.text_area("训练日志", value="\n".join(public_training_log(st.session_state["training_log"])), height=220, disabled=True, key="training_log_display_done")
            if st.session_state.get("trained_models"):
                st.write("已完成模型列表：", list(st.session_state["trained_models"].keys()))
            if st.session_state.get("failed_models"):
                render_dataframe(public_failure_dataframe(pd.DataFrame(st.session_state["failed_models"])), key="failed_models_done", height=220, hide_index=True)
        if False and train_clicked:
            if not selected_model_names:
                st.error("请至少选择一个模型。")
            else:
                start_time = time.time()
                progress_bar = st.progress(0)
                status_text = st.empty()
                log_box = st.empty()
                completed_models = st.empty()
                failed_box = st.empty()
                training_log = [
                    f"本次训练使用数据：{training_source}，shape={df.shape}",
                    f"target_column = {target_col}",
                    f"feature_columns count = {len(selected_features)}",
                    f"target excluded from features = {target_col not in selected_features}",
                ]
                try:
                    def progress_callback(step, total, message):
                        status_text.text(message)
                        progress_bar.progress(stepped_progress_value(step, total))
                        training_log.append(f"{step}/{total} {message}")
                        log_box.text_area("训练日志", value="\n".join(training_log[-80:]), height=220, disabled=True, key=f"training_log_live_{step}_{len(training_log)}")

                    result = train_multiple_models(df, selected_features, target_col, task_type, selected_model_names, test_size=test_size, speed_mode=speed_mode, progress_callback=progress_callback)
                    training_log.extend(result.get("training_log", []))
                    completed_models.write(f"已完成模型列表：{list(result.get('trained_models', {}).keys())}")
                    if result.get("failed_models"):
                        failed_box.dataframe(pd.DataFrame(result["failed_models"]), use_container_width=True)
                    if not result.get("trained_models"):
                        st.session_state["failed_models"] = result.get("failed_models", [])
                        st.session_state["training_log"] = training_log
                        st.error("所有模型训练失败，请检查数据、目标变量和特征。")
                        return
                    best_artifacts = result["best_artifacts"]
                    main_fi = result.get("feature_importance_df") if result.get("feature_importance_df") is not None else best_artifacts.get("feature_importance_df")
                    main_fi = normalize_feature_importance_df(main_fi, source_model=result.get("best_model_name"))
                    figures = {}
                    if best_artifacts.get("confusion_matrix_df") is not None:
                        figures["confusion_matrix"] = plot_confusion_matrix(best_artifacts["confusion_matrix_df"])
                    if main_fi is not None:
                        figures["feature_importance"] = plot_feature_importance(main_fi, top_n_features)

                    if enable_cv:
                        cv_result_df, cv_summary_df = cross_validate_model(df, selected_features, target_col, task_type, result["best_model_name"], cv_folds=cv_folds, feature_selection_method=feature_selection_method, top_k=top_k, speed_mode=speed_mode, progress_callback=progress_callback)
                        st.session_state["cv_result_df"] = cv_result_df
                        st.session_state["cv_summary_df"] = cv_summary_df
                    if enable_compare:
                        compare_result_df = compare_models_cv(df, selected_features, target_col, task_type, compare_models, compare_feature_methods, top_k_list, cv_folds=cv_folds, scoring_metric=compare_metric, speed_mode=speed_mode, progress_callback=progress_callback)
                        st.session_state["compare_result_df"] = compare_result_df
                        fig_compare = plot_model_comparison(compare_result_df, task_type, compare_metric)
                        if fig_compare is not None:
                            figures["model_comparison"] = fig_compare
                        fig_topk = plot_topk_trend(compare_result_df, compare_metric)
                        if fig_topk is not None:
                            figures["topk_trend"] = fig_topk

                    st.session_state["trained_models"] = result["trained_models"]
                    st.session_state["failed_models"] = result.get("failed_models", [])
                    st.session_state["best_model"] = result["best_model"]
                    st.session_state["best_model_name"] = result["best_model_name"]
                    st.session_state["selected_best_model_name"] = result["best_model_name"]
                    st.session_state["selected_best_model"] = result["best_model"]
                    st.session_state["best_model_selection_metric"] = "F1 默认排序"
                    st.session_state["best_model_selection_reason"] = "训练完成后按默认排序选择，用户可在性能摘要中调整"
                    st.session_state["model_metrics"] = result["model_metrics"]
                    st.session_state["training_artifacts"] = result.get("artifacts", {})
                    st.session_state["metrics"] = best_artifacts.get("metrics")
                    st.session_state["result_df"] = best_artifacts.get("result_df")
                    st.session_state["confusion_matrix_df"] = best_artifacts.get("confusion_matrix_df")
                    st.session_state["feature_importance_df"] = main_fi
                    st.session_state["train_config"] = {"model_names": selected_model_names, "task_type": task_type, "test_size": test_size, "speed_mode": speed_mode, "cv_folds": cv_folds, "enable_cv": enable_cv}
                    st.session_state["dataset_info"] = {"filename": st.session_state["uploaded_filename"], "sample_count": df.shape[0], "feature_count": len(selected_features), "target": target_col}
                    st.session_state["task_info"] = {"task_type": task_type, **st.session_state.get("medical_context", {})}
                    st.session_state["figures_dict"] = figures
                    st.session_state["has_results"] = True
                    st.session_state["training_completed"] = True
                    st.session_state["training_log"] = training_log
                    st.session_state["last_training_data_source"] = training_source
                    st.session_state["last_training_shape"] = df.shape
                    st.session_state["training_time"] = round(time.time() - start_time, 2)
                    update_medical_outputs()
                    mark_step_completed("training")
                    progress_bar.progress(clamp_progress_value(1.0))
                    st.success(f"训练完成，共成功训练 {len(result['trained_models'])} 个模型，失败 {len(result.get('failed_models', []))} 个模型。最佳模型: {result['best_model_name']}，耗时 {st.session_state['training_time']} 秒。")
                    st.rerun()
                except Exception as exc:
                    st.error(f"训练失败: {exc}")
                    st.exception(exc)

    with tabs[2]:
        if st.session_state.get("model_metrics") is not None:
            render_dashboard_metric_cards(st.session_state["model_metrics"], key_prefix="training_tab")
            render_dataframe(safe_display_df(st.session_state["model_metrics"]), key="training_model_metrics", height=300, hide_index=True)
            render_best_model_selection_panel("training_tab")
        if st.session_state.get("cv_summary_df") is not None:
            render_dataframe(safe_display_df(st.session_state["cv_summary_df"]), key="training_cv_summary", height=260, hide_index=True)
        fig = st.session_state.get("figures_dict", {}).get("model_comparison")
        if fig is not None:
            render_plotly_chart_card(fig, "模型比较图", "用于比较候选模型在当前指标下的表现。", "chart_model_compare_training")
    with tabs[3]:
        figures = st.session_state.get("figures_dict", {})
        if figures.get("roc_curve_medical") is not None:
            render_plotly_chart_card(figures["roc_curve_medical"], "ROC 曲线", "ROC 曲线用于观察模型区分阳性与阴性样本的能力，AUC 越接近 1 表示区分能力越强。", "chart_roc_training")
        if figures.get("pr_curve") is not None:
            render_plotly_chart_card(figures["pr_curve"], "Precision-Recall 曲线", "PR 曲线更关注阳性样本识别表现，适合类别不平衡数据参考。", "chart_pr_training")
        if not figures.get("roc_curve_medical"):
            st.info("当前最佳模型没有概率输出，无法绘制 ROC / PR 曲线。")


def render_feature_topk_page(step_id="topk"):
    render_step_intro(step_id)
    selected_model_name = st.session_state.get("selected_best_model_name") or st.session_state.get("best_model_name")
    final_features = get_final_model_features() if st.session_state.get("task_mode") == "standard" else (st.session_state.get("feature_columns") or [])
    st.markdown("### 当前最终候选模型")
    c1, c2, c3 = st.columns(3)
    c1.metric("当前模型", selected_model_name or "未选择")
    c2.metric("选择依据", st.session_state.get("best_model_selection_metric") or "默认最佳")
    c3.metric("当前特征数", len(final_features))
    render_result_view_selector("interpretation")
    st.caption("特征重要性来自当前最终模型本身，不区分训练集/测试集/外部验证集。")
    st.caption(st.session_state.get("best_model_selection_reason") or "这些特征解释来自当前最佳模型。")
    fi = st.session_state.get("feature_importance_df")
    if fi is None or len(fi) == 0:
        st.info("训练完成后将显示特征重要性。")
        return
    fi = normalize_feature_importance_df(fi, source_model=selected_model_name)
    st.session_state["feature_importance_df"] = fi
    if fi.empty:
        st.info("当前特征重要性结果为空，无法执行 TopK 搜索。")
        return
    safe_k_candidates = build_safe_topk_candidates(len(fi))
    if not safe_k_candidates:
        st.info("当前特征重要性结果为空，无法执行 TopK 搜索。")
        return
    st.markdown("### 特征重要性")
    render_dataframe(safe_display_df(fi.head(20)), key="feature_importance_table", height=330, hide_index=True)
    fig = st.session_state.get("figures_dict", {}).get("feature_importance")
    if fig is not None:
        render_plotly_chart_card(fig, "特征重要性", "展示当前模型中对预测贡献较高的变量，可用于后续医学解释与特征筛选参考。", "chart_feature_importance_main")

    with st.expander("高级：单次 TopK 二次训练", expanded=False):
        topk_options = [str(k) for k in safe_k_candidates] + ["自定义 K"]
        default_topk = min(10, len(fi))
        default_index = topk_options.index(str(default_topk)) if str(default_topk) in topk_options else max(0, len(topk_options) - 2)
        topk_mode = st.selectbox("选择 TopK", topk_options, index=default_index, key="topk_mode")
        topk_value = st.number_input("自定义 K", min_value=1, max_value=len(fi), value=default_topk, key="topk_custom") if topk_mode == "自定义 K" else min(int(topk_mode), len(fi))
        if st.button("使用 TopK 重新训练", key="btn_topk_retrain"):
            cfg = st.session_state.get("train_config") or {}
            training_df, _ = current_training_dataframe()
            if training_df is None or not selected_model_name:
                st.error("缺少训练数据或当前最佳模型，无法提交 TopK job。")
                return
            else:
                job = create_training_job_from_session(
                    training_df,
                    fi.sort_values("rank").head(int(topk_value))["feature"].tolist(),
                    st.session_state["target_column"],
                    st.session_state["current_task_type"],
                    [selected_model_name],
                    cfg.get("test_size", 0.2),
                    mode="topk_retrain",
                    speed_mode=cfg.get("speed_mode", "快速模式"),
                    top_k=int(topk_value),
                    feature_importance_records=fi.to_dict(orient="records"),
                    training_source="topk_retrain",
                )
                st.success(f"TopK 重训任务已提交，Job ID：{job['job_id']}。")
                render_job_status(job["job_id"], load_training_result=True)
                return
            try:
                cfg = st.session_state["train_config"]
                training_df, _ = current_training_dataframe()
                retrain = retrain_with_topk_features(training_df, st.session_state["target_column"], st.session_state["current_task_type"], [selected_model_name], fi, int(topk_value), test_size=cfg.get("test_size", 0.2), speed_mode=cfg.get("speed_mode", "快速模式"))
                st.session_state["topk_retrain_result"] = retrain
                st.session_state["topk_compare_df"] = compare_initial_and_topk_results(st.session_state["model_metrics"], retrain["model_metrics"], st.session_state["current_task_type"])
                st.success("TopK 二次训练完成。")
            except Exception as exc:
                st.error(f"TopK 二次训练失败: {exc}")
                st.exception(exc)
    if st.session_state.get("topk_retrain_result") is not None:
        render_dataframe(st.session_state["topk_retrain_result"]["model_metrics"], key="topk_metrics", height=260, hide_index=True)
        render_dataframe(st.session_state["topk_compare_df"], key="topk_compare", height=260, hide_index=True)

    st.markdown("### TopK 特征搜索")
    search_mode = st.radio("搜索方式", ["自动搜索", "手动输入 K 列表"], horizontal=True, key="topk_search_mode")
    if search_mode == "自动搜索":
        cmin, cmax, cstep = st.columns(3)
        min_default = safe_k_candidates[0]
        max_default = safe_k_candidates[-1]
        step_default = min(max(1, len(fi) // 5), len(fi))
        min_k = cmin.number_input("最小特征数", 1, len(fi), min_default, key="topk_min_k")
        max_k = cmax.number_input("最大特征数", 1, len(fi), max_default, key="topk_max_k")
        step_k = cstep.number_input("步长", 1, len(fi), step_default, key="topk_step_k")
        preset_candidates = list(range(int(min_k), int(max_k) + 1, int(step_k)))
        custom_candidates = ""
    else:
        preset_candidates = st.multiselect("TopK 候选列表", safe_k_candidates, default=safe_k_candidates[: min(4, len(safe_k_candidates))], key="topk_candidate_presets")
        custom_candidates = st.text_input("自定义候选 K（逗号分隔，例如 3,5,8,10,15）", key="topk_custom_candidates")
    recommend_metric = st.selectbox("最佳 TopK 推荐规则", ["ROC-AUC", "F1", "AUPRC", "Sensitivity 和 Specificity 平衡", "特征更少优先"], key="topk_recommend_metric")
    if st.button("开始逐步 TopK 搜索", key="btn_topk_search", type="primary"):
        training_df, _ = current_training_dataframe()
        cfg = st.session_state.get("train_config") or {}
        model_names = [selected_model_name]
        model_names = [m for m in model_names if m]
        candidates = sorted(set([min(int(k), len(fi)) for k in preset_candidates] + parse_topk_candidates(custom_candidates, len(fi))))
        if training_df is None or not model_names or not candidates:
            st.error("缺少训练数据、模型或 TopK 候选列表。")
        else:
            job = create_training_job_from_session(
                training_df,
                fi["feature"].dropna().astype(str).tolist(),
                st.session_state["target_column"],
                st.session_state["current_task_type"],
                model_names,
                cfg.get("test_size", 0.2),
                mode="advanced_feature_search",
                speed_mode=cfg.get("speed_mode", "快速模式"),
                topk_candidates=candidates,
                recommend_metric=recommend_metric,
                feature_importance_records=fi.to_dict(orient="records"),
                training_source="topk_search",
            )
            st.success(f"TopK 搜索任务已提交，Job ID：{job['job_id']}。")
            render_job_status(job["job_id"], load_training_result=True)
            return
            rows = []
            delta_rows = []
            progress = st.progress(0)
            status = st.empty()
            total = len(candidates)
            initial_metrics = st.session_state.get("model_metrics")
            try:
                for idx, k in enumerate(candidates, start=1):
                    top_features = fi.sort_values("rank").head(k)["feature"].tolist()
                    status.text(f"正在训练 TopK={k} ({idx}/{total})")
                    result = train_multiple_models(
                        training_df,
                        top_features,
                        st.session_state["target_column"],
                        st.session_state["current_task_type"],
                        model_names,
                        test_size=cfg.get("test_size", 0.2),
                        speed_mode=cfg.get("speed_mode", "快速模式"),
                    )
                    metrics_df = result.get("model_metrics")
                    if metrics_df is not None:
                        for _, metric_row in metrics_df.iterrows():
                            row = metric_row.to_dict()
                            row.update({"top_k": k, "n_features": len(top_features)})
                            rows.append(row)
                            if initial_metrics is not None and "model_name" in initial_metrics.columns:
                                base = initial_metrics[initial_metrics["model_name"] == row["model_name"]]
                                if len(base) > 0:
                                    base_row = base.iloc[0]
                                    auc_initial = base_row.get("ROC-AUC")
                                    f1_initial = base_row.get("F1")
                                    auc_topk = row.get("ROC-AUC")
                                    f1_topk = row.get("F1")
                                    delta_rows.append({
                                        "top_k": k,
                                        "model_name": row["model_name"],
                                        "AUC_initial": auc_initial,
                                        "AUC_topk": auc_topk,
                                        "delta_AUC": auc_topk - auc_initial if pd.notna(auc_topk) and pd.notna(auc_initial) else np.nan,
                                        "F1_initial": f1_initial,
                                        "F1_topk": f1_topk,
                                        "delta_F1": f1_topk - f1_initial if pd.notna(f1_topk) and pd.notna(f1_initial) else np.nan,
                                        "feature_reduction_ratio": 1 - len(top_features) / max(len(final_features), 1),
                                        "是否提升": "是" if pd.notna(auc_topk) and pd.notna(auc_initial) and auc_topk > auc_initial else "否",
                                    })
                    progress.progress(stepped_progress_value(idx, total))
                result_df = pd.DataFrame(rows)
                delta_df = pd.DataFrame(delta_rows)
                best = recommend_topk_result(result_df, recommend_metric)
                if best:
                    best_features = fi.sort_values("rank").head(int(best["top_k"]))["feature"].tolist()
                    best["features"] = best_features
                    best["feature_reduction_count"] = len(final_features) - len(best_features)
                    best["feature_reduction_ratio"] = 1 - len(best_features) / max(len(final_features), 1)
                    best_delta = delta_df[(delta_df["top_k"] == best["top_k"]) & (delta_df["model_name"] == best["model_name"])] if not delta_df.empty else pd.DataFrame()
                    best["better_than_full"] = "是" if len(best_delta) and str(best_delta.iloc[0].get("是否提升")) == "是" else "否"
                st.session_state["topk_search_result_df"] = result_df
                st.session_state["topk_delta_df"] = delta_df
                st.session_state["topk_best_summary"] = best
                figures = st.session_state.get("figures_dict", {})
                trend_fig = plot_topk_search_metric(result_df, ["ROC-AUC", "F1", "AUPRC"])
                reduction_fig = plot_topk_reduction_delta(delta_df)
                if trend_fig is not None:
                    figures["topk_search_trend"] = trend_fig
                if reduction_fig is not None:
                    figures["topk_reduction_delta"] = reduction_fig
                st.session_state["figures_dict"] = figures
                st.success("逐步 TopK 搜索完成。")
            except Exception as exc:
                st.error(f"逐步 TopK 搜索失败: {exc}")
                st.exception(exc)

    best = st.session_state.get("topk_best_summary")
    if best:
        st.markdown("### TopK 推荐结果")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("推荐 TopK", int(best["top_k"]))
        c2.metric("推荐模型", best["model_name"])
        c3.metric("优化指标", recommend_metric)
        c4.metric("特征减少比例", f"{best.get('feature_reduction_ratio', 0):.1%}")
        c5, c6, c7, c8 = st.columns(4)
        c5.metric("ROC-AUC", "N/A" if pd.isna(best.get("ROC-AUC")) else f"{best.get('ROC-AUC'):.3f}")
        c6.metric("F1", "N/A" if pd.isna(best.get("F1")) else f"{best.get('F1'):.3f}")
        c7.metric("AUPRC", "N/A" if pd.isna(best.get("AUPRC")) else f"{best.get('AUPRC'):.3f}")
        c8.metric("是否优于全特征", best.get("better_than_full", "未比较"))
        if int(best.get("top_k", 0)) >= len(final_features):
            st.info("当前最佳 TopK 等于全部特征数，说明本轮搜索未能找到更少特征且性能更优的方案。可尝试扩大候选 K、换模型或使用正则化筛选。")
        st.write("使用的特征列表：", best.get("features", []))
        simple = build_topk_summary_table(st.session_state.get("topk_search_result_df"), st.session_state.get("topk_delta_df"), best)
        if simple is not None:
            st.markdown("#### TopK 简化对比")
            render_dataframe(simple, key="topk_simple_summary", height=300, hide_index=True)
        if st.button("采用当前模型和 TopK 特征作为最终模型", key="btn_adopt_best_topk"):
            st.session_state["final_feature_columns"] = best.get("features", [])
            st.session_state["final_model_name"] = best.get("model_name")
            st.session_state["final_model"] = st.session_state.get("trained_models", {}).get(best.get("model_name"))
            st.session_state["final_topk"] = int(best.get("top_k"))
            st.session_state["final_selection_reason"] = f"采用 TopK={int(best.get('top_k'))}，优化指标为 {recommend_metric}"
            st.success("已锁定最终模型和 TopK 特征，报告导出将使用该最终选择。")
    if st.session_state.get("topk_search_result_df") is not None:
        with st.expander("查看完整 TopK 结果明细", expanded=False):
            render_dataframe(round_numeric_df(safe_display_df(st.session_state["topk_search_result_df"]), 4), key="topk_search_result", height=340, hide_index=True)
            if st.session_state.get("topk_delta_df") is not None:
                render_dataframe(round_numeric_df(safe_display_df(st.session_state["topk_delta_df"]), 4), key="topk_delta_result", height=300, hide_index=True)
    if st.session_state.get("figures_dict", {}).get("topk_search_trend") is not None:
        render_plotly_chart_card(st.session_state["figures_dict"]["topk_search_trend"], "TopK 特征搜索趋势", "展示不同 TopK 特征数量下模型性能的变化。", "chart_topk_search_trend")
    if st.session_state.get("figures_dict", {}).get("topk_reduction_delta") is not None:
        render_plotly_chart_card(st.session_state["figures_dict"]["topk_reduction_delta"], "TopK 简化收益", "展示减少特征数量后模型性能相对全特征模型的变化。", "chart_topk_reduction_delta")


def render_best_model_page():
    render_step_intro("best_model")
    if not st.session_state.get("has_results"):
        st.info("请先完成模型训练与对比。")
        return
    split = render_result_view_selector("best_model")
    render_best_model_selection_panel("best_model_page", show_tables=False)
    render_split_metrics_and_figures(split, "best_model_split")


def render_feature_selection_page():
    render_step_intro("feature_selection")
    if st.session_state.get("task_mode") != "standard":
        render_feature_topk_page("feature_selection")
        return
    result = st.session_state.get("standard_modeling_result")
    split = st.session_state.get("standard_split") or {}
    best_model_name = st.session_state.get("best_model_name")
    final_model_features = get_final_model_features()
    if not result or not split or not best_model_name:
        st.info("请先完成标准多模型训练与推荐模型确认。")
        return
    ok_flow, flow_issues, _ = validate_feature_flow_consistency(
        st.session_state.get("clean_df") if st.session_state.get("clean_df") is not None else st.session_state.get("current_df"),
        st.session_state.get("target_column"),
        st.session_state.get("confirmed_feature_pool") or [],
        st.session_state.get("candidate_features") or [],
        final_model_features,
    )
    if not ok_flow:
        for issue in flow_issues:
            st.error(issue)
        return
    st.info(f"当前用于特征筛选的特征数：{len(final_model_features)}")
    with st.expander("查看最终建模特征", expanded=False):
        st.write(final_model_features)
    st.info("特征筛选仅在训练集内部通过交叉验证完成，不使用测试集或外部验证集。最终子集确定后，再在测试集和外部验证集上评估。")
    X_train, y_train = split["X_train"], split["y_train"]
    X_test, y_test = split["X_test"], split["y_test"]
    pool, _ = get_standard_model_pool(random_state=st.session_state.get("train_config", {}).get("random_state", 42), include_optional=True)
    estimator = pool.get(best_model_name)
    if estimator is None:
        st.error(f"无法重新构建推荐模型 {best_model_name}，请返回训练步骤重新选择模型。")
        return
    pipeline, _, _ = build_standard_model_pipeline(best_model_name, estimator, X_train[final_model_features])
    c1, c2, c3 = st.columns(3)
    min_features = c1.number_input("最小特征数", min_value=1, max_value=max(1, len(final_model_features)), value=min(2, len(final_model_features)), step=1, key="fs_min_features")
    max_features = c2.number_input("最大特征数", min_value=int(min_features), max_value=max(1, len(final_model_features)), value=len(final_model_features), step=1, key="fs_max_features")
    metric_options = {
        "AUROC": "AUC",
        "AUPRC": "AUPRC",
        "Accuracy": "ACC",
        "F1": "F1",
        "Sensitivity / Sen": "Sen",
        "Specificity / Spe": "Spe",
        "Balanced Accuracy": "Balanced Accuracy",
    }
    target_metric_label = c3.selectbox("目标指标", list(metric_options.keys()), index=0, key="fs_target_metric_label")
    target_metric = metric_options[target_metric_label]
    c4, c5 = st.columns([1.05, 1.4])
    prefer_fewer = c4.checkbox("性能接近时特征更少优先", value=True, key="fs_prefer_fewer")
    c4.caption("当多个特征组合性能差异很小时，优先选择更少特征，便于临床解释和后续验证。")
    cv_label = c5.selectbox("训练集内部 CV 折数（可选）", ["不使用内部 CV", "3 折", "5 折", "10 折"], index=0, key="fs_cv_folds_label")
    cv_folds = {"不使用内部 CV": None, "3 折": 3, "5 折": 5, "10 折": 10}[cv_label]
    if st.button("运行 RFE + 前向选择", key="btn_run_rfe_forward", type="primary"):
        train_cfg = st.session_state.get("train_config") or {}
        train_cfg["feature_selection_cv_folds"] = cv_folds or 0
        st.session_state["train_config"] = train_cfg
        training_df, _ = current_training_dataframe()
        job = create_training_job_from_session(
            training_df,
            final_model_features,
            st.session_state["target_column"],
            "分类",
            [best_model_name],
            (st.session_state.get("train_config") or {}).get("test_size", 0.2),
            mode="rfe_selection",
            best_model_name=best_model_name,
            min_features=int(min_features),
            max_features=int(max_features),
            target_metric=target_metric,
            prefer_fewer=bool(prefer_fewer),
            cv_folds=int(cv_folds or 0),
            random_state=(st.session_state.get("train_config") or {}).get("random_state", 42),
            training_source="feature_selection",
        )
        st.success(f"RFE / Forward 特征筛选任务已提交，Job ID：{job['job_id']}。")
        render_job_status(job["job_id"], load_training_result=True)
        return
        st.markdown("### 特征筛选运行进度")
        total_units, rfe_steps, forward_steps = estimate_feature_selection_units(
            len(final_model_features),
            int(min_features),
            int(max_features),
            cv_folds,
        )
        progress_bar = st.progress(0)
        stage_bar = st.progress(0)
        status_box = st.empty()
        detail_box = st.empty()
        log_box = st.empty()
        progress_state, progress_callback = build_feature_selection_progress_callback(
            progress_bar,
            stage_bar,
            status_box,
            detail_box,
            log_box,
            total_units,
        )
        if cv_folds:
            status_box.info(f"准备运行 RFE + 前向选择：RFE {rfe_steps} 步，Forward {forward_steps} 步，预计 CV 评估单元 {total_units} 个。")
        else:
            status_box.info(f"准备运行 RFE + 前向选择：RFE {rfe_steps} 步，Forward {forward_steps} 步。当前未启用训练集内部 CV，将使用训练/测试划分进行评估。")
        try:
            rfe_df, rfe_best = run_rfe_selection(
                pipeline,
                X_train,
                y_train,
                final_model_features,
                int(min_features),
                int(max_features),
                target_metric,
                prefer_fewer,
                cv_folds,
                st.session_state.get("train_config", {}).get("random_state", 42),
                progress_callback=progress_callback,
            )
            forward_df, forward_best = run_forward_selection(
                pipeline,
                X_train,
                y_train,
                final_model_features,
                int(min_features),
                int(max_features),
                target_metric,
                prefer_fewer,
                cv_folds,
                st.session_state.get("train_config", {}).get("random_state", 42),
                progress_callback=progress_callback,
            )
            chosen, reason = summarize_feature_selection_results(rfe_best, forward_best, target_metric)
            st.session_state["feature_selection_result"] = {"rfe": rfe_df, "forward": forward_df, "rfe_best": rfe_best, "forward_best": forward_best}
            st.session_state["final_feature_selection"] = chosen
            st.session_state["final_selection_reason"] = reason
            if chosen:
                final_features = chosen.get("features", [])
                final_pipeline, _, _ = build_standard_model_pipeline(best_model_name, pool[best_model_name], X_train[final_features])
                final_pipeline.fit(X_train[final_features], y_train)
                train_eval = evaluate_binary_classifier(final_pipeline, X_train[final_features], y_train, 1, 0.5, "train")
                test_eval = evaluate_binary_classifier(final_pipeline, X_test[final_features], y_test, 1, 0.5, "test")
                fi = get_standard_feature_importance(final_pipeline, X_test[final_features], y_test, final_features, random_state=st.session_state.get("train_config", {}).get("random_state", 42))
                fi = normalize_feature_importance_df(fi, source_model=best_model_name)
                final_row = {
                    "model_name": f"{best_model_name} (Final)",
                    "n_features": len(final_features),
                    "train_AUC": train_eval["AUC"],
                    "test_AUC": test_eval["AUC"],
                    "train_ACC": train_eval["ACC"],
                    "test_ACC": test_eval["ACC"],
                    "test_Sen": test_eval["Sen"],
                    "test_Spe": test_eval["Spe"],
                    "test_F1": test_eval["F1"],
                    "gap_AUC": train_eval["AUC"] - test_eval["AUC"] if pd.notna(train_eval["AUC"]) and pd.notna(test_eval["AUC"]) else np.nan,
                    "gap_ACC": train_eval["ACC"] - test_eval["ACC"],
                }
                st.session_state["final_feature_columns"] = final_features
                st.session_state["feature_columns"] = final_features
                st.session_state["selected_features"] = final_features
                st.session_state["final_model_features"] = final_features
                st.session_state["final_model_name"] = best_model_name
                st.session_state["final_model"] = final_pipeline
                st.session_state["best_model"] = final_pipeline
                st.session_state["best_model_name"] = best_model_name
                st.session_state["best_model_result"] = final_row
                st.session_state["metrics"] = final_row
                st.session_state["result_df"] = test_eval["result_df"]
                st.session_state["confusion_matrix_df"] = test_eval["confusion_matrix_df"]
                st.session_state["feature_importance_df"] = fi
                artifacts = st.session_state.get("training_artifacts", {})
                artifacts[best_model_name] = {
                    **artifacts.get(best_model_name, {}),
                    "metrics": final_row,
                    "train_eval": train_eval,
                    "test_eval": test_eval,
                    "train_result_df": train_eval["result_df"],
                    "result_df": test_eval["result_df"],
                    "confusion_matrix_df": test_eval["confusion_matrix_df"],
                    "train_confusion_matrix_df": train_eval["confusion_matrix_df"],
                    "feature_importance_df": fi,
                }
                st.session_state["training_artifacts"] = artifacts
                figures = st.session_state.get("figures_dict", {})
                figures["feature_importance"] = plot_standard_feature_importance(fi, 20, "最终模型特征重要性 Top 20")
                figures["final_test_roc"] = plot_standard_roc_curve(test_eval, "最终模型测试集 ROC 曲线")
                figures["final_test_cm"] = plot_standard_confusion_matrix(test_eval["confusion_matrix_df"], "最终模型测试集混淆矩阵")
                st.session_state["figures_dict"] = figures
                update_medical_outputs()
                mark_step_completed("feature_selection")
                progress_state["completed_units"] = progress_state["total_units"]
                progress_bar.progress(1.0)
                stage_bar.progress(1.0)
                elapsed = time.time() - progress_state["start_time"]
                status_box.success("RFE + 前向选择运行完成")
                detail_box.caption(f"总耗时：{format_elapsed_seconds(elapsed)} ｜ 最终推荐特征数：{len(final_features)} ｜ {reason}")
                st.success("RFE + 前向选择完成，已训练最终模型并更新测试集评估。")
        except Exception:
            err = progress_state.get("last_error") or {}
            where = ""
            if err:
                where = f"{err.get('stage')}，第 {err.get('step_idx')}/{err.get('total_steps')} 步"
                if err.get("fold_idx"):
                    where += f"，第 {err.get('fold_idx')}/{err.get('fold_total')} 折"
            safe_message = safe_app_error_message(
                scenario="user_operation", stage="advanced_feature_selection"
            )
            if where:
                st.caption(f"失败阶段：{where}")
            st.error(safe_message)

    fs = st.session_state.get("feature_selection_result") or {}
    if fs.get("rfe") is not None:
        st.markdown("### RFE 过程表")
        render_dataframe(round_numeric_df(fs["rfe"].drop(columns=["features"], errors="ignore"), 4), key="rfe_process_table", height=260, hide_index=True)
        render_plotly_chart_card(plot_feature_selection_trend(fs["rfe"], "RFE 性能趋势"), "RFE 性能趋势", "展示递归特征消除过程中不同特征数量下的模型表现。", "rfe_trend_chart")
        render_plotly_chart_card(plot_feature_selection_heatmap(fs["rfe"], "RFE 指标热力图"), "RFE 指标热力图", "用于比较不同特征数量下多个评价指标的变化。", "rfe_heatmap_chart")
    if fs.get("forward") is not None:
        st.markdown("### Forward Selection 过程表")
        render_dataframe(round_numeric_df(fs["forward"].drop(columns=["features"], errors="ignore"), 4), key="forward_process_table", height=260, hide_index=True)
        render_plotly_chart_card(plot_feature_selection_trend(fs["forward"], "Forward Selection 性能趋势"), "Forward Selection 性能趋势", "展示前向选择逐步加入变量后模型表现的变化。", "forward_trend_chart")
        render_plotly_chart_card(plot_feature_selection_heatmap(fs["forward"], "Forward Selection 指标热力图"), "Forward Selection 指标热力图", "用于观察不同特征组合在多个指标上的表现。", "forward_heatmap_chart")
    chosen = st.session_state.get("final_feature_selection")
    if chosen:
        st.markdown("### 最终推荐特征子集")
        c1, c2, c3 = st.columns(3)
        c1.metric("筛选方法", chosen.get("method", ""))
        c2.metric("最终特征数", len(chosen.get("features", [])))
        c3.metric("目标指标", target_metric_label if "target_metric_label" in locals() else target_metric)
        st.caption(st.session_state.get("final_selection_reason"))
        render_dataframe(pd.DataFrame({"最终特征": chosen.get("features", [])}), key="final_selected_features_table", height=260, hide_index=True)
        figs = st.session_state.get("figures_dict", {})
        if figs.get("final_test_roc") is not None:
            render_plotly_chart_card(figs["final_test_roc"], "最终模型测试集 ROC 曲线", "ROC 曲线用于观察模型区分阳性与阴性样本的能力，AUC 越接近 1 表示区分能力越强。", "final_selection_test_roc")
        if figs.get("final_test_cm") is not None:
            render_plotly_chart_card(figs["final_test_cm"], "最终模型测试集混淆矩阵", "混淆矩阵展示不同真实类别被模型预测为各类别的数量。", "final_selection_test_cm", narrow=True, height=420)


def render_model_compare_page():
    render_step_intro("model_compare")
    if not st.session_state.get("has_results"):
        st.info("请先完成模型训练。")
        return
    metrics_df = st.session_state.get("model_metrics")
    render_metric_consistency_and_debug()
    split = render_result_view_selector("model_compare")
    st.markdown("### 核心验证指标")
    st.caption("以下指标按当前结果来源显示；train_auc 仅用于过拟合诊断。")
    split_metrics = build_split_metrics_table(metrics_df, split)
    render_dashboard_metric_cards(split_metrics, key_prefix="model_compare")
    render_dataframe(round_numeric_df(split_metrics, 4), key="model_compare_core_metrics", height=260, hide_index=True)
    st.markdown("### 过拟合诊断指标")
    render_overfit_diagnostics(metrics_df, "model_compare_page")
    rec, reason = recommend_best_model(metrics_df, st.session_state.get("best_model_selection_metric") or "综合评分推荐")
    if rec:
        st.info(f"初步推荐：{rec['model_name']}。推荐依据：{reason}。如需修改选择方式，请进入“最佳模型”步骤。")
    if st.session_state.get("task_mode") == "standard":
        if "cv_auc_mean" in metrics_df.columns and metrics_df["cv_auc_mean"].notna().any():
            cv_display = metrics_df.copy()
            cv_display["CV Sen mean ± std"] = cv_display.apply(lambda r: f"{r.get('cv_sen_mean', np.nan):.3f} ± {r.get('cv_sen_std', np.nan):.3f}", axis=1)
            cv_display["CV Spe mean ± std"] = cv_display.apply(lambda r: f"{r.get('cv_spe_mean', np.nan):.3f} ± {r.get('cv_spe_std', np.nan):.3f}", axis=1)
            cv_display["CV AUC mean ± std"] = cv_display.apply(lambda r: f"{r.get('cv_auc_mean', np.nan):.3f} ± {r.get('cv_auc_std', np.nan):.3f}", axis=1)
            cv_display["CV F1 mean ± std"] = cv_display.apply(lambda r: f"{r.get('cv_f1_mean', np.nan):.3f} ± {r.get('cv_f1_std', np.nan):.3f}", axis=1)
            summary_cols = [c for c in ["model_name", "CV Sen mean ± std", "CV Spe mean ± std", "CV AUC mean ± std", "CV F1 mean ± std", "test_sen", "test_spe", "test_auc", "auc_gap"] if c in cv_display.columns]
            st.markdown("### CV 汇总表")
            render_dataframe(round_numeric_df(cv_display[summary_cols], 4), key="model_compare_cv_summary_table", height=300, hide_index=True)
            fig_cv = go.Figure()
            fig_cv.add_trace(go.Bar(
                x=cv_display["model_name"],
                y=cv_display["cv_auc_mean"],
                error_y=dict(type="data", array=cv_display["cv_auc_std"]),
                name="CV AUC mean ± std",
                marker_color=[color_for_model(name, idx) for idx, name in enumerate(cv_display["model_name"])],
            ))
            fig_cv.update_layout(title="CV AUC 稳定性", xaxis_title="模型", yaxis_title="CV AUC", yaxis_range=[0, 1], template="plotly_white")
            render_plotly_chart_card(fig_cv, "CV AUC 稳定性", "展示不同模型在交叉验证中的 AUC 均值与波动情况。", "model_compare_cv_auc_stability")
            cv_fold_results = st.session_state.get("cv_fold_results")
            if cv_fold_results is not None and not cv_fold_results.empty:
                with st.expander("查看每折交叉验证结果", expanded=False):
                    render_dataframe(round_numeric_df(public_failure_dataframe(cv_fold_results), 4), key="model_compare_cv_fold_results", height=340, hide_index=True)
        figures = st.session_state.get("figures_dict", {})
        if figures.get("standard_multi_roc") is not None:
            st.caption("ROC 曲线展示的是独立测试集表现，不是 CV 平均 ROC。")
            render_plotly_chart_card(figures["standard_multi_roc"], "测试集 ROC 曲线", "ROC 曲线展示的是独立测试集表现，不是 CV 平均 ROC。", "model_compare_standard_multi_roc")
        if figures.get("standard_multi_cm") is not None:
            render_plotly_chart_card(figures["standard_multi_cm"], "多模型混淆矩阵", "对比候选模型在测试集上的分类结果分布。", "model_compare_standard_multi_cm", height=460)
        if figures.get("standard_metric_bars") is not None:
            render_plotly_chart_card(figures["standard_metric_bars"], "模型指标对比", "用于比较候选模型在关键指标上的表现。", "model_compare_standard_metric_bars")


def render_medical_eval_page():
    render_step_intro("clinical_eval")
    if not st.session_state.get("has_results"):
        st.info("请先训练模型。")
        return
    active = st.radio(
        "医学评估视图",
        ["临床指标", "阈值选择", "校准曲线", "DCA"],
        horizontal=True,
        key="clinical_eval_active_tab",
        label_visibility="collapsed",
    )
    if active == "临床指标":
        clinical = st.session_state.get("clinical_metrics")
        if clinical:
            ml_keys = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "AUPRC", "Brier Score"]
            clinical_keys = ["Sensitivity", "Specificity", "PPV", "NPV", "LR+", "LR-", "Youden Index", "TP", "TN", "FP", "FN"]
            render_dataframe(round_numeric_df(pd.DataFrame([{"指标": k, "值": clinical.get(k)} for k in ml_keys])), key="ml_metrics_table", height=280, hide_index=True)
            render_dataframe(round_numeric_df(pd.DataFrame([{"指标": k, "值": clinical.get(k)} for k in clinical_keys])), key="clinical_metrics_table", height=320, hide_index=True)
        else:
            st.info("当前不是二分类概率模型，临床指标有限。")
    elif active == "阈值选择":
        threshold_df = st.session_state.get("threshold_table")
        if threshold_df is None:
            st.info("当前模型没有概率输出，无法进行阈值决策。")
        else:
            c1, c2, c3 = st.columns(3)
            strategy = c1.selectbox("阈值策略", ["默认阈值 0.5", "Youden Index 最优阈值", "目标敏感度阈值", "目标特异度阈值", "用户手动输入阈值"], key="threshold_strategy")
            target_sens = c2.slider("目标敏感度", 0.5, 0.99, 0.9, 0.01, key="target_sens")
            target_spec = c3.slider("目标特异度", 0.5, 0.99, 0.8, 0.01, key="target_spec")
            manual_threshold = st.slider("手动阈值", 0.01, 0.99, 0.5, 0.01, key="manual_threshold")
            selected = {"threshold": 0.5}
            threshold_source = "默认 0.5"
            if strategy == "Youden Index 最优阈值":
                selected = find_best_threshold_by_youden(threshold_df)
                threshold_source = "Youden Index 最优阈值"
            elif strategy == "目标敏感度阈值":
                selected = find_threshold_by_target_sensitivity(threshold_df, target_sens) or selected
                threshold_source = f"目标敏感度 >= {target_sens:.2f}"
            elif strategy == "目标特异度阈值":
                selected = find_threshold_by_target_specificity(threshold_df, target_spec) or selected
                threshold_source = f"目标特异度 >= {target_spec:.2f}"
            elif strategy == "用户手动输入阈值":
                selected = threshold_df.iloc[(threshold_df["threshold"] - manual_threshold).abs().argsort()[:1]].iloc[0].to_dict()
                threshold_source = "用户手动输入阈值"
            selected_threshold = float(selected["threshold"])
            st.session_state["selected_threshold"] = selected_threshold
            st.session_state["selected_threshold_source"] = threshold_source
            applied_threshold = st.session_state.get("applied_threshold")
            st.metric("当前选择阈值", f"{selected_threshold:.2f}")
            st.caption(f"阈值来源：{threshold_source}")
            if applied_threshold is None or abs(float(applied_threshold) - selected_threshold) > 1e-9:
                st.info("阈值已调整，请点击应用按钮重新计算指标。")
            result_df = st.session_state.get("result_df")
            y_prob = get_probability_from_result(result_df)
            if st.button("应用当前阈值并重新计算指标", key="btn_apply_threshold", type="primary"):
                if result_df is None or y_prob is None:
                    st.error("当前模型没有可用概率输出，无法应用阈值。")
                else:
                    y_pred_threshold = (pd.Series(y_prob).astype(float) >= selected_threshold).astype(int)
                    metrics = compute_binary_clinical_metrics(result_df["y_true"], y_pred_threshold, y_prob)
                    st.session_state["applied_threshold"] = selected_threshold
                    st.session_state["applied_threshold_source"] = threshold_source
                    st.session_state["final_threshold"] = selected_threshold
                    st.session_state["final_threshold_strategy"] = threshold_source
                    st.session_state["threshold_metrics"] = metrics
                    st.session_state["threshold_confusion_matrix_df"] = build_confusion_matrix_df(result_df["y_true"], y_pred_threshold)
                    compare_table = pd.DataFrame([
                        threshold_row(0.5, result_df["y_true"], y_prob),
                        threshold_row(selected_threshold, result_df["y_true"], y_prob),
                    ])
                    st.session_state["threshold_comparison_df"] = compare_table
                    st.session_state["threshold_compare_table"] = compare_table
                    st.success("当前阈值已应用，医学指标和混淆矩阵已重新计算。")
            render_dataframe(round_numeric_df(threshold_df), key="threshold_table", height=330, hide_index=True)
            if st.session_state.get("applied_threshold") is not None:
                st.metric("当前应用阈值", f"{float(st.session_state['applied_threshold']):.2f}")
                st.caption(f"应用阈值来源：{st.session_state.get('applied_threshold_source', '未记录')}")
            if st.session_state.get("threshold_metrics"):
                render_dataframe(round_numeric_df(metrics_to_table(st.session_state["threshold_metrics"])), key="threshold_metrics_table", height=360, hide_index=True)
            if st.session_state.get("threshold_confusion_matrix_df") is not None:
                st.markdown("### 阈值应用后的混淆矩阵")
                render_dataframe(st.session_state["threshold_confusion_matrix_df"], key="threshold_cm_table", height=180)
                render_plotly_chart_card(plot_confusion_matrix(st.session_state["threshold_confusion_matrix_df"]), "阈值应用后的混淆矩阵", "展示当前阈值下真实类别与预测类别的对应数量。", "chart_threshold_confusion_matrix", narrow=True, height=420)
            if st.session_state.get("threshold_comparison_df") is not None:
                st.markdown("### 默认阈值 0.5 vs 当前阈值")
                render_dataframe(round_numeric_df(st.session_state["threshold_comparison_df"]), key="threshold_compare_table", height=180, hide_index=True)
            if y_prob is not None:
                render_plotly_chart_card(plot_threshold_sens_spec(threshold_df), "阈值-Sensitivity/Specificity 曲线", "用于观察不同判定阈值下敏感度和特异度的变化。", "chart_threshold_sens_spec")
                render_plotly_chart_card(plot_threshold_ppv_npv(threshold_df), "阈值-PPV/NPV 曲线", "用于观察不同判定阈值下阳性预测值和阴性预测值的变化。", "chart_threshold_ppv_npv")
    elif active == "校准曲线":
        fig = st.session_state.get("figures_dict", {}).get("calibration_curve")
        if fig is None:
            st.info("当前模型不支持概率预测，无法进行校准分析。")
        else:
            render_plotly_chart_card(fig, "校准曲线", "校准曲线用于观察预测概率与实际发生率的一致性。", "chart_calibration_initial")
            clinical = st.session_state.get("clinical_metrics") or {}
            st.metric("Brier Score", "N/A" if pd.isna(clinical.get("Brier Score", np.nan)) else f"{clinical['Brier Score']:.4f}")
    elif active == "DCA":
        with st.expander("临床净获益分析 DCA", expanded=True):
            fig = st.session_state.get("figures_dict", {}).get("dca_curve")
            if fig is None:
                st.info("当前模型不支持概率预测，无法计算 DCA。")
            else:
                render_plotly_chart_card(fig, "DCA 曲线", "DCA 曲线用于评估不同阈值下模型辅助决策的净获益。", "chart_dca_initial")


def render_saved_model_external_validation():
    user = current_user()
    if st.session_state.get("active_external_validation_job_id"):
        render_job_status(st.session_state.get("active_external_validation_job_id"), load_training_result=False)
    models = model_service.list_models(user_id=user.get("id"), is_admin=False)
    if not models:
        st.info("暂无已保存模型。请先完成一次训练并保存模型。")
        return
    default_id = st.session_state.get("selected_saved_model_id")
    default_index = next((idx for idx, row in enumerate(models) if row["model_id"] == default_id), 0)
    selected = st.selectbox(
        "我的已保存模型",
        models,
        index=default_index,
        format_func=lambda row: f"{row['model_id']} · {row['model_name']} · {row.get('target_column') or ''} · {row.get('original_filename') or ''}",
        key="external_saved_model_select",
    )
    pipeline, metadata, row = model_service.load_model_bundle(selected["model_id"], user_id=user.get("id"), is_admin=False)
    feature_cols = metadata.get("feature_columns") or json.loads(row.get("feature_columns_json") or "[]")
    st.info(f"使用模型：{metadata.get('model_name')}；训练任务：{metadata.get('task_id')}；训练时间：{metadata.get('created_at')}")
    external_file = st.file_uploader("上传外部验证数据", type=["xlsx", "xls", "csv"], accept_multiple_files=False, key="saved_model_external_uploader")
    if external_file is None:
        return
    external_sheet = None
    if external_file.name.lower().endswith((".xlsx", ".xls")):
        external_sheet = st.selectbox("选择外部验证工作表 sheet", get_excel_sheet_names(external_file), key="saved_external_sheet")
    external_df = load_uploaded_file(external_file, sheet_name=external_sheet)
    target_col = metadata.get("target_column")
    target_options = ["无"] + external_df.columns.tolist()
    default_target = target_col if target_col in external_df.columns else "无"
    external_target_col = st.selectbox(
        "外部验证集目标列（可选）",
        target_options,
        index=target_options.index(default_target) if default_target in target_options else 0,
        key="saved_external_target_col",
    )
    missing = [col for col in feature_cols if col not in external_df.columns]
    extra = [col for col in external_df.columns if col not in feature_cols and col != external_target_col]
    if missing:
        st.error("外部验证数据缺少以下训练特征：" + "、".join(missing))
        return
    if extra:
        st.info("检测到外部数据包含额外列，系统仅使用训练模型所需特征进行验证。")
    if st.button("提交外部验证任务", key="btn_submit_saved_external_job", type="primary", use_container_width=True):
        folder = Path(storage_service.build_job_output_dir(user_id=user.get("id"), job_id=f"external_{int(time.time())}_{os.getpid()}")["local_path"])
        folder.mkdir(parents=True, exist_ok=True)
        input_path = folder / "external_df.joblib"
        joblib.dump(external_df, input_path)
        job = cloud_jobs.create_external_validation_job(
            user_id=user.get("id"),
            input_file_path=str(input_path),
            model_id=selected["model_id"],
            target_column=None if external_target_col in {"无", "鏃?"} else external_target_col,
            config={"external_filename": external_file.name, "external_sheet": external_sheet},
        )
        st.session_state["active_external_validation_job_id"] = job["job_id"]
        st.success(f"外部验证任务已提交，Job ID：{job['job_id']}。请由 school_worker 执行。")
        render_job_status(job["job_id"], load_training_result=False)
        return
    st.info("点击提交后，外部验证将由 worker 异步执行；不会重新训练模型，也不会在外部验证集上重新 fit 预处理步骤。")
    return
    X_external = external_df[feature_cols].copy()
    pred = pd.Series(pipeline.predict(X_external), name="prediction")
    pred_df = pd.DataFrame({"prediction": pred})
    y_prob = None
    if hasattr(pipeline, "predict_proba"):
        try:
            proba = pipeline.predict_proba(X_external)
            if getattr(proba, "ndim", 1) == 2 and proba.shape[1] > 1:
                y_prob = proba[:, 1]
                pred_df["prediction_probability"] = y_prob
        except Exception:
            pass
    elif hasattr(pipeline, "decision_function"):
        try:
            y_prob = pipeline.decision_function(X_external)
            pred_df["prediction_score"] = y_prob
        except Exception:
            pass

    has_target = external_target_col != "无"
    if has_target:
        label_mapping = metadata.get("label_mapping") or {}
        reverse = {str(v): int(k) for k, v in label_mapping.items()} if label_mapping else {}
        raw_y = external_df[external_target_col]
        if reverse:
            unknown = sorted(set(raw_y.dropna().astype(str)) - set(reverse.keys()))
            if unknown:
                st.error("外部验证标签出现训练时未见过的取值：" + "、".join(unknown))
                return
            y_true = raw_y.astype(str).map(reverse).astype(int)
        else:
            y_true = pd.Series(raw_y).astype(int)
        pred_df.insert(0, "y_true", y_true.reset_index(drop=True))
        pred_df["y_pred"] = pred.astype(int).reset_index(drop=True)
        metrics_ext = compute_binary_clinical_metrics(pred_df["y_true"], pred_df["y_pred"], y_prob)
        if y_prob is not None:
            try:
                metrics_ext["ROC-AUC"] = roc_auc_score(pred_df["y_true"], y_prob)
                metrics_ext["AUPRC"] = average_precision_score(pred_df["y_true"], y_prob)
            except Exception:
                pass
        cm_ext = build_confusion_matrix_df(pred_df["y_true"], pred_df["y_pred"])
        st.session_state["external_metrics"] = metrics_ext
        st.session_state["external_confusion_matrix_df"] = cm_ext
        st.session_state["external_labeled_result_df"] = pred_df
        st.session_state["external_predictions_df"] = export_external_predictions(pred_df, external_df)
        st.session_state["external_validation_result"] = {
            "status": "completed",
            "source": "saved_model",
            "model_id": selected["model_id"],
            "metrics": metrics_ext,
            "target_col": external_target_col,
        }
        render_dataframe(round_numeric_df(pd.DataFrame([{"指标": k, "值": v} for k, v in metrics_ext.items()]), 4), key="saved_external_metrics", height=280, hide_index=True)
        render_plotly_chart_card(plot_confusion_matrix(cm_ext), "已保存模型外部验证混淆矩阵", "使用已保存模型直接预测外部数据，未重新训练。", "saved_external_cm", narrow=True, height=420)
        if y_prob is not None:
            render_plotly_chart_card(plot_roc_curve_medical(pred_df["y_true"], y_prob), "已保存模型外部验证 ROC 曲线", "模型曲线为实线，参考线为虚线。", "saved_external_roc")
    else:
        st.session_state["external_predictions_df"] = export_external_predictions(pred_df, external_df)
        st.session_state["external_validation_result"] = {
            "status": "predicted_without_target",
            "source": "saved_model",
            "model_id": selected["model_id"],
            "message": "当前外部数据未包含真实结局，仅输出预测结果。",
        }
        st.info("当前外部数据未包含真实结局，仅输出预测结果。")
    render_dataframe(st.session_state["external_predictions_df"].head(100), key="saved_external_predictions", height=320)
    mark_step_completed("external")


def render_external_page():
    if st.session_state.get("task_mode") == "clinical_metabolomics_modeling":
        render_clinical_metabolomics_external_page()
        return
    render_step_intro("external")
    source = st.radio(
        "外部验证方式",
        ["使用当前训练结果进行外部验证", "使用已保存模型进行外部验证"],
        horizontal=True,
        key="external_model_source",
    )
    if source == "使用已保存模型进行外部验证":
        render_saved_model_external_validation()
        return
    st.info("外部验证已切换为异步任务模式。请先保存模型，并选择“使用已保存模型进行外部验证”；页面不会再同步执行外部验证。")
    if st.session_state.get("saved_model_id"):
        st.session_state["selected_saved_model_id"] = st.session_state.get("saved_model_id")
    return
    if not st.session_state.get("has_results"):
        st.info("请先完成模型训练，再决定是否使用外部验证集。")
        return
    choice = st.radio(
        "是否使用外部验证集？",
        ["暂不使用，仅基于当前训练/测试数据生成报告", "使用外部验证集进行模型验证"],
        index=0 if st.session_state.get("external_validation_choice") != "使用外部验证集进行模型验证" else 1,
        key="external_validation_choice",
    )
    if choice == "暂不使用，仅基于当前训练/测试数据生成报告":
        st.session_state["skipped_steps"].add("external")
        st.session_state["external_validation_result"] = {"status": "skipped", "message": "用户选择不使用外部验证集。"}
        st.info("已选择暂不使用外部验证集，报告将基于当前训练/测试数据生成。")
        return
    st.session_state["skipped_steps"].discard("external")
    render_result_view_selector("external")
    st.markdown("### 上传外部验证集文件")
    st.caption("系统会自动对齐训练集特征列，检查缺失字段 / 多余字段，并使用当前最佳模型进行外部验证。")
    external_file = st.file_uploader("上传外部测试集", type=["xlsx", "xls", "csv"], accept_multiple_files=False, key="external_test_uploader")
    if external_file is None:
        st.info("请上传外部验证集；如果本次不做外部验证，请选择“暂不使用”。")
        return
    try:
        external_sheet = None
        if external_file.name.lower().endswith((".xlsx", ".xls")):
            external_sheet = st.selectbox("选择外部验证工作表 sheet", get_excel_sheet_names(external_file), key="external_selected_sheet")
        external_df = load_uploaded_file(external_file, sheet_name=external_sheet)
        feature_cols = get_final_model_features() if st.session_state.get("task_mode") == "standard" else st.session_state["feature_columns"]
        target_col = st.session_state["target_column"]
        original_target = st.session_state.get("original_target_column")
        target_options = ["无"] + external_df.columns.tolist()
        default_target = "无"
        for candidate in [target_col, original_target]:
            if candidate in external_df.columns:
                default_target = candidate
                break
        external_target_col = st.selectbox(
            "外部验证集目标列（可选）",
            options=target_options,
            index=target_options.index(default_target) if default_target in target_options else 0,
            key="external_target_col_select",
            help="如果外部数据集包含结局/标签列，请在这里选择；否则保持“无”，系统仅输出预测结果。",
        )
        has_target = external_target_col != "无"
        missing_features, extra_columns, _ = validate_external_test_columns(external_df, feature_cols, external_target_col if has_target else None)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("外部样本量", external_df.shape[0])
        c2.metric("缺失变量数", len(missing_features))
        c3.metric("多余变量数", len(extra_columns))
        c4.metric("特征完全对齐", "是" if not missing_features else "否")
        if missing_features:
            st.error(f"外部测试集缺少训练特征: {missing_features}")
            return
        if extra_columns:
            st.info(f"外部测试集包含额外列，将忽略: {extra_columns}")
        X_external = align_external_test_data(external_df, feature_cols)
        if has_target:
            y_external, positive_class, encode_message = encode_binary_target(
                external_df[external_target_col],
                st.session_state.get("positive_class") or st.session_state.get("omics_lasso_positive_class"),
            )
            if y_external is None:
                st.error(encode_message or "外部目标列无法编码为二分类，无法计算外部验证指标。")
                return
            if encode_message:
                st.info(encode_message)
            st.markdown('<div class="method-tip">当前外部验证集包含目标列，可计算完整外部验证指标并绘制 ROC 曲线。</div>', unsafe_allow_html=True)
            y = pd.Series(y_external).dropna()
            st.write(f"阳性样本数: {(y == 1).sum()} | 阴性样本数: {(y == 0).sum()} | 阳性率: {(y == 1).mean():.1%}")
            if st.session_state.get("task_mode") == "standard":
                ext_eval = evaluate_binary_classifier(st.session_state["best_model"], X_external, y_external.astype(int), 1, 0.5, "external")
                metrics_ext = {k: v for k, v in ext_eval.items() if k not in {"y_true", "y_score", "y_pred", "result_df", "confusion_matrix_df"}}
                pred_df = ext_eval["result_df"]
                cm_ext = ext_eval["confusion_matrix_df"]
                y_prob = get_probability_from_result(pred_df)
                if pd.notna(metrics_ext.get("Sensitivity", np.nan)) and pd.notna(metrics_ext.get("Specificity", np.nan)):
                    metrics_ext["Balanced Accuracy"] = (metrics_ext["Sensitivity"] + metrics_ext["Specificity"]) / 2
            else:
                metrics_ext, pred_df, cm_ext = evaluate_on_external_test(st.session_state["best_model"], X_external, y_external.astype(int), st.session_state["current_task_type"])
                y_prob = get_probability_from_result(pred_df)
                if st.session_state["current_task_type"] == "分类":
                    metrics_ext.update(compute_binary_clinical_metrics(pred_df["y_true"], pred_df["y_pred"], y_prob))
                    if y_prob is not None:
                        try:
                            metrics_ext["AUPRC"] = average_precision_score(pred_df["y_true"], y_prob)
                        except Exception:
                            pass
                    if pd.notna(metrics_ext.get("Sensitivity", np.nan)) and pd.notna(metrics_ext.get("Specificity", np.nan)):
                        metrics_ext["Balanced Accuracy"] = (metrics_ext["Sensitivity"] + metrics_ext["Specificity"]) / 2
            train_auc = (st.session_state.get("best_model_result") or {}).get("train_auc")
            valid_auc = (st.session_state.get("best_model_result") or {}).get("valid_auc")
            external_auc = metrics_ext.get("ROC-AUC")
            metrics_ext["external_auc"] = external_auc
            metrics_ext["train_auc"] = train_auc
            metrics_ext["valid_auc"] = valid_auc
            metrics_ext["train_external_gap"] = train_auc - external_auc if pd.notna(train_auc) and pd.notna(external_auc) else np.nan
            st.session_state["external_metrics"] = metrics_ext
            st.session_state["external_confusion_matrix_df"] = cm_ext
            st.session_state["external_labeled_result_df"] = pred_df
            st.session_state["external_predictions_df"] = export_external_predictions(pred_df, external_df)
            st.session_state["external_distribution_df"] = compare_train_external_distribution(st.session_state["clean_df"], external_df, feature_cols)
            st.session_state["external_validation_result"] = {"status": "completed", "metrics": metrics_ext, "target_col": external_target_col}
            st.session_state["_prefer_external_result_view"] = True
            figures = st.session_state.get("figures_dict", {})
            mark_step_completed("external")
            if not st.session_state.get("external_event_recorded"):
                task_stage("外部验证完成", f"外部验证完成，目标列：{external_target_col}。", 94,
                           used_external_validation=1, result_summary_json=metrics_ext)
                record_feature_use("外部验证", "完成验证", "外部验证", {"sheet": external_sheet})
                st.session_state["external_event_recorded"] = True
            core_keys = ["Accuracy", "Precision", "Recall", "Sensitivity", "Specificity", "F1", "F1-score", "ROC-AUC", "AUPRC", "Balanced Accuracy"]
            overfit_keys = ["train_auc", "valid_auc", "external_auc", "train_external_gap"]
            render_dataframe(round_numeric_df(pd.DataFrame([{"指标": k, "值": metrics_ext.get(k)} for k in core_keys if k in metrics_ext]), 4), key="external_metrics", height=300, hide_index=True)
            render_dataframe(round_numeric_df(pd.DataFrame([{"指标": k, "值": metrics_ext.get(k)} for k in overfit_keys if k in metrics_ext]), 4), key="external_overfit_metrics", height=180, hide_index=True)
            if cm_ext is not None:
                figures["external_confusion_matrix"] = plot_confusion_matrix(cm_ext) if st.session_state.get("task_mode") != "standard" else plot_standard_confusion_matrix(cm_ext, "外部验证集混淆矩阵")
                render_plotly_chart_card(figures["external_confusion_matrix"], "外部验证集混淆矩阵", "混淆矩阵展示外部验证集中不同真实类别被模型预测为各类别的数量。", "chart_confusion_matrix_external", narrow=True, height=420)
            if y_prob is not None:
                figures["external_roc_curve"] = plot_roc_curve_medical(pred_df["y_true"], y_prob) if st.session_state.get("task_mode") != "standard" else plot_standard_roc_curve({"y_true": pred_df["y_true"], "y_score": y_prob}, "外部验证集 ROC 曲线")
                figures["external_pr_curve"] = plot_pr_curve(pred_df["y_true"], y_prob)
                c_roc, c_pr = st.columns(2)
                with c_roc:
                    render_plotly_chart_card(figures["external_roc_curve"], "外部验证集 ROC 曲线", "ROC 曲线用于观察模型在外部验证集中区分阳性与阴性样本的能力。", "chart_roc_external")
                with c_pr:
                    render_plotly_chart_card(figures["external_pr_curve"], "外部验证集 Precision-Recall 曲线", "PR 曲线更关注外部验证集中阳性样本识别表现。", "chart_pr_external")
                figures["external_calibration_curve"] = plot_calibration_curve(pred_df["y_true"], y_prob)
                render_plotly_chart_card(figures["external_calibration_curve"], "外部验证集校准曲线", "校准曲线用于观察预测概率与实际发生率的一致性。", "chart_calibration_external")
                dca_df = calculate_net_benefit(pred_df["y_true"], y_prob, np.round(np.arange(0.01, 1.0, 0.01), 2))
                figures["external_dca_curve"] = plot_dca_curve(dca_df)
                render_plotly_chart_card(figures["external_dca_curve"], "外部验证集 DCA 曲线", "DCA 曲线用于评估不同阈值下模型辅助决策的净获益。", "chart_dca_external")
                render_plotly_chart_card(plot_probability_distribution(pred_df), "外部验证集预测概率分布", "展示外部验证集中模型输出概率的分布情况。", "chart_external_prob_dist")
            st.session_state["figures_dict"] = figures
            render_dataframe(st.session_state["external_distribution_df"], key="external_distribution", height=330, hide_index=True)
            if "分布差异提示" in st.session_state["external_distribution_df"] and (st.session_state["external_distribution_df"]["分布差异提示"] == "明显差异").any():
                st.info("外部测试集与训练集可能存在分布差异，模型泛化性能需谨慎解释。")
        else:
            st.markdown('<div class="method-tip">当前外部验证集未提供目标列，仅输出预测结果，无法计算验证指标。</div>', unsafe_allow_html=True)
            pred_df = predict_external_test(st.session_state["best_model"], X_external)
            st.session_state["external_predictions_df"] = export_external_predictions(pred_df, external_df)
            st.session_state["external_metrics"] = None
            st.session_state["external_confusion_matrix_df"] = None
            st.session_state["external_labeled_result_df"] = None
            st.session_state["external_validation_result"] = {"status": "predicted_without_target", "message": "当前外部验证集不包含目标列，因此无法计算验证指标，仅输出预测结果。"}
            st.session_state["_prefer_default_result_view"] = True
            mark_step_completed("external")
            if not st.session_state.get("external_event_recorded"):
                task_stage("外部验证完成", "外部数据无目标列，已生成预测结果。", 94, used_external_validation=1)
                st.session_state["external_event_recorded"] = True
            prob_cols = [c for c in pred_df.columns if "probability" in c]
            if prob_cols:
                fig = go.Figure()
                fig.add_trace(go.Histogram(x=pred_df[prob_cols[-1]], nbinsx=30, name="预测概率"))
                fig.update_layout(title="外部数据预测概率分布（非验证指标）", xaxis_title="预测概率", yaxis_title="样本数", template="plotly_white")
                render_plotly_chart_card(fig, "外部数据预测概率分布", "当前外部数据未提供目标列，因此仅展示预测概率分布，不计算验证指标。", "chart_external_unlabeled_prob")
        render_dataframe(safe_display_df(st.session_state["external_predictions_df"]), key="external_predictions", height=320)
        csv_data = st.session_state["external_predictions_df"].to_csv(index=False).encode("utf-8-sig")
        st.download_button("下载外部测试集预测 CSV", data=csv_data, file_name=f"{EXPORT_PREFIX}_external_predictions.csv", mime="text/csv")
    except Exception:
        st.error(
            record_sync_stage_failure(
                stage="external_validation", event_type="外部验证失败"
            )
        )


def render_export_page():
    render_step_intro("report")
    metrics_df = st.session_state.get("model_results")
    if metrics_df is None:
        metrics_df = st.session_state.get("model_metrics")
    if metrics_df is None or len(metrics_df) == 0 or not st.session_state.get("best_model_name"):
        st.info("无法生成报告：请先完成模型训练并生成模型对比结果。")
        if st.session_state.get("task_mode") == "omics_biomarker_modeling":
            target_step = "omics_training"
        elif st.session_state.get("task_mode") == "clinical_metabolomics_modeling":
            target_step = "cm_feature_count"
        else:
            target_step = "training"
        st.button(
            "返回模型训练与对比",
            key="btn_back_to_training_from_report",
            type="primary",
            on_click=workflow_jump_callback,
            args=(active_step_index_by_id(target_step),),
        )
        return
    st.session_state["has_results"] = True
    st.session_state["report_ready"] = True
    output_dir = None

    st.markdown("### 报告摘要")
    df_for_summary = st.session_state.get("clean_df") if st.session_state.get("clean_df") is not None else st.session_state.get("raw_df")
    sample_count, feature_count, missing_rate, positive_rate = summary_values(df_for_summary, st.session_state.get("target_column"))
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("样本量", sample_count)
    s2.metric("特征数", len(st.session_state.get("feature_columns") or []) or feature_count)
    s3.metric("缺失率", f"{missing_rate:.1%}")
    s4.metric("目标阳性率", "N/A" if pd.isna(positive_rate) else f"{positive_rate:.1%}")
    split = render_result_view_selector("report")
    st.markdown("### 模型对比结果")
    split_table = build_split_metrics_table(metrics_df, split)
    render_dashboard_metric_cards(split_table, key_prefix="report")
    render_dataframe(round_numeric_df(split_table, 4), key="report_model_core_metrics", height=230, hide_index=True)
    core_table, overfit_table, sample_table = simplify_model_metric_tables(metrics_df)
    with st.expander("查看过拟合诊断与样本状态", expanded=True):
        render_dataframe(overfit_table, key="report_model_overfit_metrics", height=230, hide_index=True)
        render_dataframe(sample_table, key="report_model_sample_metrics", height=190, hide_index=True)
    best = st.session_state.get("best_model_result") or {}
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("最佳模型", st.session_state.get("best_model_name") or "未选择")
    b2.metric("选择指标", st.session_state.get("best_model_selection_metric") or "AUC 最高")
    b3.metric("验证 AUC", "N/A" if pd.isna(best.get("valid_auc", best.get("ROC-AUC", np.nan))) else f"{best.get('valid_auc', best.get('ROC-AUC')):.3f}")
    b4.metric("过拟合风险", best.get("overfit_risk", "无法判断"))
    selected_cm = split_confusion_matrix(split)
    if selected_cm is not None:
        st.markdown("### 混淆矩阵 / 简要结果")
        render_dataframe(selected_cm, key="report_confusion_matrix", height=180)
    if st.session_state.get("task_mode") == "clinical_metabolomics_modeling":
        st.markdown("### 临床+代谢组联合建模摘要")
        cm1, cm2, cm3 = st.columns(3)
        cm1.metric("固定临床特征", len(st.session_state.get("cm_fixed_features") or []))
        cm2.metric("候选组学池", len(st.session_state.get("cm_candidate_omics_pool") or []))
        cm3.metric("最佳总特征数", st.session_state.get("cm_best_feature_count") or len(st.session_state.get("cm_best_features") or []))
        render_dataframe(pd.DataFrame({"固定临床特征": pd.Series(st.session_state.get("cm_fixed_features") or []), "最佳入选特征": pd.Series(st.session_state.get("cm_best_features") or [])}), key="report_cm_features", height=260, hide_index=True)
        if st.session_state.get("cm_feature_count_results") is not None:
            result_df = st.session_state["cm_feature_count_results"]
            show_cols = [c for c in ["total_feature_count", "feature_set", "model_name", "ROC-AUC", "AUPRC", "F1", "auc_gap", "overfit_risk", "comprehensive_score"] if c in result_df.columns]
            render_dataframe(round_numeric_df(result_df[show_cols].head(30), 4), key="report_cm_feature_count", height=300, hide_index=True)

    st.markdown("### 报告生成状态")
    st.markdown("### 报告内容选择")
    st.multiselect(
        "选择报告中输出的数据集结果",
        ["训练集", "测试集", "外部验证集"],
        default=["训练集", "测试集"] + (["外部验证集"] if st.session_state.get("external_metrics") is not None else []),
        key="report_dataset_sections",
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("模型训练", "已完成" if st.session_state.get("training_completed") else "未完成")
    c2.metric("阈值评估", "已完成" if st.session_state.get("final_threshold") or st.session_state.get("applied_threshold") else "未完成")
    c3.metric("TopK 搜索", "已完成" if st.session_state.get("topk_search_result_df") is not None else "未完成")
    external_done = st.session_state.get("external_metrics") is not None
    c4.metric("外部验证", "已完成" if external_done else ("已跳过" if "external" in st.session_state.get("skipped_steps", set()) else "未完成"))
    if st.session_state.get("active_report_job_id"):
        render_job_status(st.session_state.get("active_report_job_id"), load_training_result=False)

    if st.button("生成完整医学分析报告", key="btn_generate_full_report", type="primary", use_container_width=True):
        source_result = None
        active_job = (
            cloud_jobs.get_job_for_user(
                st.session_state.get("active_training_job_id"), current_user().get("id")
            )
            if st.session_state.get("active_training_job_id") and current_user().get("id")
            else None
        )
        if active_job:
            source_result = active_job.get("result_json_path")
        report_job = cloud_jobs.create_report_generation_job(
            user_id=current_user().get("id"),
            training_job_id=st.session_state.get("active_training_job_id"),
            external_validation_job_id=st.session_state.get("active_external_validation_job_id"),
            source_result_json_path=source_result,
            config={
                "best_model_name": st.session_state.get("best_model_name"),
                "dataset_info": st.session_state.get("dataset_info"),
                "task_info": st.session_state.get("task_info"),
            },
        )
        st.session_state["active_report_job_id"] = report_job["job_id"]
        st.success(f"报告生成任务已提交，Job ID：{report_job['job_id']}。请由 school_worker 执行。")
        render_job_status(report_job["job_id"], load_training_result=False)
        return
        output_dir = create_report_output_dir("analysis_report")
        steps = [
            "收集分析状态", "整理数据质控结果", "写入模型训练方法", "写入医学指标和阈值结果", "导出 ROC / PR / 校准 / DCA 图片",
            "写入 TopK 搜索结果", "写入外部验证结果", "生成 Word 文件", "生成 Excel 结果", "完成"
        ]
        progress = st.progress(0)
        log = st.empty()
        figure_paths = None
        status_lines = []
        try:
            ensure_platform_task(st.session_state.get("original_target_column") or st.session_state.get("target_column"),
                                 st.session_state.get("feature_columns"), (st.session_state.get("train_config") or {}).get("model_names"))
            record_feature_use("报告导出", "生成完整报告", "报告导出")
            for idx, label in enumerate(steps, start=1):
                status_lines.append(f"{idx}. {label}")
                log.text("\n".join(status_lines))
                progress.progress(stepped_progress_value(idx, len(steps)))
                if label == "导出 ROC / PR / 校准 / DCA 图片" and st.session_state.get("figures_dict"):
                    try:
                        figure_paths, _ = save_plotly_figures(st.session_state["figures_dict"])
                    except Exception as exc:
                        st.info(f"图表导出失败，报告将跳过部分图片: {exc}")
                    task_stage("图表生成完成", "报告图表文件生成完成。", 94)
                elif label == "生成 Word 文件":
                    doc_name = f"{EXPORT_PREFIX}_Report_{time.strftime('%Y%m%d_%H%M')}.docx"
                    doc_path = os.path.join(output_dir, doc_name)
                    topk_result = st.session_state.get("topk_retrain_result") or {}
                    report_fi = normalize_feature_importance_df(
                        (
                            st.session_state.get("omics_biomarker_table")
                            if st.session_state.get("task_mode") == "omics_biomarker_modeling"
                            else st.session_state.get("cm_feature_importance_df")
                            if st.session_state.get("task_mode") == "clinical_metabolomics_modeling"
                            else st.session_state.get("feature_importance_df")
                        ),
                        source_model=st.session_state.get("final_model_name") or st.session_state.get("selected_best_model_name") or st.session_state.get("best_model_name"),
                    )
                    report_features = get_final_model_features() if st.session_state.get("task_mode") == "standard" else (st.session_state.get("feature_columns") or [])
                    generate_word_report(
                        doc_path,
                        dataset_info=st.session_state.get("dataset_info"),
                        task_info=st.session_state.get("task_info"),
                        metrics=st.session_state.get("threshold_metrics") or st.session_state.get("clinical_metrics") or st.session_state.get("metrics"),
                        cv_summary_df=st.session_state.get("cv_summary_df"),
                        compare_result_df=st.session_state.get("compare_result_df"),
                        best_model_info=st.session_state.get("best_model_info"),
                        feature_importance_df=report_fi,
                        figure_paths=figure_paths,
                        initial_model_metrics_df=st.session_state.get("model_metrics"),
                        topk_retrain_metrics_df=topk_result.get("model_metrics"),
                        topk_compare_df=st.session_state.get("topk_compare_df"),
                        topk_search_result_df=st.session_state.get("topk_search_result_df"),
                        topk_delta_df=st.session_state.get("topk_delta_df"),
                        topk_best_summary=st.session_state.get("topk_best_summary"),
                        medical_context=st.session_state.get("medical_context") or (
                            {
                                "任务": "临床+代谢组联合建模",
                                "固定临床特征": st.session_state.get("cm_fixed_features"),
                                "候选临床特征范围": (st.session_state.get("cm_config") or {}).get("clinical_range"),
                                "候选组学特征范围": (st.session_state.get("cm_config") or {}).get("omics_range"),
                                "阳性类别": st.session_state.get("cm_positive_class"),
                            }
                            if st.session_state.get("task_mode") == "clinical_metabolomics_modeling"
                            else {}
                        ),
                        variable_role_df=enforce_target_role(st.session_state.get("variable_role_df"), st.session_state.get("target_column")),
                        missing_summary=st.session_state.get("preprocessing_summary") or st.session_state.get("missing_summary"),
                        threshold_selection=report_threshold_selection(),
                        threshold_metrics=st.session_state.get("threshold_metrics"),
                        threshold_comparison_df=st.session_state.get("threshold_compare_table") if st.session_state.get("threshold_compare_table") is not None else st.session_state.get("threshold_comparison_df"),
                        external_metrics=st.session_state.get("external_metrics"),
                        external_predictions_df=st.session_state.get("external_predictions_df"),
                        sample_risk=st.session_state.get("sample_risk"),
                        data_source_status=st.session_state.get("data_source_status"),
                        preprocessing_used_for_training=bool(st.session_state.get("preprocessing_applied")),
                        model_config=st.session_state.get("train_config"),
                        training_log=st.session_state.get("training_log"),
                        selected_models=(st.session_state.get("train_config") or {}).get("model_names"),
                        feature_columns=sanitize_feature_columns(report_features, st.session_state.get("target_column")),
                        target_column=st.session_state.get("original_target_column") or st.session_state.get("target_column"),
                        final_feature_columns=sanitize_feature_columns(st.session_state.get("final_feature_columns") or report_features, st.session_state.get("target_column")),
                        final_model_name=st.session_state.get("final_model_name") or st.session_state.get("selected_best_model_name") or st.session_state.get("best_model_name"),
                        final_topk=st.session_state.get("final_topk"),
                        report_title=REPORT_TITLE,
                        logo_path=str(MASCOT_PATH) if MASCOT_PATH.exists() else None,
                    )
                    st.session_state["word_report_path"] = storage_service.to_storage_uri(doc_path)
                    st.session_state["word_report_meta"] = report_meta(doc_path, figure_paths)
                    task_stage("报告生成完成", "Word 医学分析报告生成完成。", 97, report_path=st.session_state["word_report_path"], exported_report=1)
                elif label == "生成 Excel 结果":
                    excel_name = f"{EXPORT_PREFIX}_Results_{time.strftime('%Y%m%d_%H%M')}.xlsx"
                    excel_path = os.path.join(output_dir, excel_name)
                    topk_result = st.session_state.get("topk_retrain_result") or {}
                    report_fi = normalize_feature_importance_df(
                        st.session_state.get("feature_importance_df"),
                        source_model=st.session_state.get("final_model_name") or st.session_state.get("selected_best_model_name") or st.session_state.get("best_model_name"),
                    )
                    export_results_to_excel(
                        excel_path,
                        metrics=st.session_state.get("threshold_metrics") or st.session_state.get("clinical_metrics") or st.session_state.get("metrics"),
                        result_df=st.session_state.get("result_df"),
                        confusion_matrix_df=st.session_state.get("confusion_matrix_df"),
                        feature_importance_df=report_fi,
                        cv_summary_df=st.session_state.get("cv_summary_df"),
                        cv_result_df=st.session_state.get("cv_result_df"),
                        compare_result_df=st.session_state.get("compare_result_df"),
                        initial_model_metrics_df=st.session_state.get("model_metrics"),
                        topk_retrain_metrics_df=topk_result.get("model_metrics"),
                        topk_compare_df=st.session_state.get("topk_compare_df"),
                        external_predictions_df=st.session_state.get("external_predictions_df"),
                    )
                    st.session_state["excel_report_path"] = storage_service.to_storage_uri(excel_path)
                    st.session_state["excel_report_meta"] = report_meta(excel_path)
            task_stage("报告生成完成", "Word 与 Excel 结果文件生成完成。", 100, status="succeeded",
                       report_path=st.session_state.get("word_report_path"), result_dir=storage_service.to_storage_uri(output_dir), exported_report=1)
            st.success("报告生成完成。")
        except Exception as exc:
            task_stage("任务失败", f"报告生成失败：{exc}"[:300], 100, status="failed", error_message=str(exc)[:500])
            st.error(f"报告生成失败: {exc}")
            st.exception(exc)

    word_path = st.session_state.get("word_report_path")
    excel_path = st.session_state.get("excel_report_path")
    if word_path or excel_path:
        meta = st.session_state.get("word_report_meta") or st.session_state.get("excel_report_meta") or {}
        st.markdown(
            f"""
<div class="dashboard-card">
  <div>
    <div class="module-title">报告生成完成</div>
    <div class="module-copy">文件名：{meta.get('filename', '')}</div>
    <div class="module-copy">生成时间：{meta.get('generated_at', '')} · 章节数：{meta.get('chapter_count', 14)} · 图表数：{meta.get('figure_count', 0)} · 包含 TopK：{'是' if meta.get('has_topk_search') else '否'} · 包含外部验证：{'是' if meta.get('has_external_validation') else '否'}</div>
  </div>
</div>
            """,
            unsafe_allow_html=True,
        )
        d1, d2 = st.columns(2)
        try:
            resolved_word = storage_service.resolve_storage_reference(word_path) if word_path else None
        except storage_service.StorageReferenceError:
            resolved_word = None
        try:
            resolved_excel = storage_service.resolve_storage_reference(excel_path) if excel_path else None
        except storage_service.StorageReferenceError:
            resolved_excel = None
        if resolved_word:
            with resolved_word.open("rb") as file:
                d1.download_button("下载 Word 医学分析报告", data=file, file_name=resolved_word.name, mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document", use_container_width=True)
        if resolved_excel:
            with resolved_excel.open("rb") as file:
                d2.download_button("下载 Excel 结果文件", data=file, file_name=resolved_excel.name, mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)

def render_current_step_safely(render_func):
    try:
        render_func()
    except Exception:
        st.error(
            safe_app_error_message(
                scenario="user_operation",
                stage=f"workflow_step_{getattr(render_func, '__name__', 'unknown')}",
            )
        )


def _render_current_step_renderer(step_id):
    _workflow_debug("CURRENT_STEP_DISPATCH", step_id=step_id)
    if step_id == "task":
        render_task_page()
    elif step_id == "upload":
        render_upload_page()
    elif step_id == "omics_upload":
        render_omics_upload_page()
    elif step_id == "qc":
        render_qc_page()
    elif step_id == "omics_qc":
        render_omics_qc_page()
    elif step_id == "medical_config":
        render_medical_config_page()
    elif step_id == "cm_partition":
        render_clinical_metabolomics_partition_page()
    elif step_id == "cm_fixed":
        render_fixed_clinical_features_page()
    elif step_id == "cm_outcome":
        render_clinical_metabolomics_outcome_page()
    elif step_id == "omics_outcome":
        render_omics_outcome_page()
    elif step_id == "missing":
        render_missing_page()
    elif step_id == "candidate_features":
        render_candidate_features_page()
    elif step_id == "cm_preprocess":
        render_clinical_metabolomics_preprocess_page()
    elif step_id == "omics_preprocess":
        render_omics_preprocess_page()
    elif step_id == "omics_prefilter":
        render_omics_prefilter_page()
    elif step_id == "cm_screening":
        render_clinical_metabolomics_feature_screening_page()
    elif step_id == "omics_lasso":
        render_omics_lasso_page()
    elif step_id == "model_config":
        render_model_config_page()
    elif step_id == "training":
        render_training_page()
    elif step_id == "omics_training":
        render_omics_training_page()
    elif step_id == "cm_modeling":
        render_clinical_metabolomics_modeling_page()
    elif step_id == "model_compare":
        render_model_compare_page()
    elif step_id == "omics_compare":
        render_omics_compare_page()
    elif step_id == "cm_feature_count":
        render_clinical_metabolomics_feature_count_compare_page()
    elif step_id == "cm_best_model":
        render_clinical_metabolomics_best_model_page()
    elif step_id == "best_model":
        render_best_model_page()
    elif step_id == "feature_selection":
        render_feature_selection_page()
    elif step_id == "interpretation":
        render_feature_topk_page("interpretation")
    elif step_id == "topk":
        render_feature_topk_page()
    elif step_id == "omics_interpretation":
        render_omics_interpretation_page()
    elif step_id == "clinical_eval":
        render_medical_eval_page()
    elif step_id == "external":
        render_external_page()
    elif step_id == "report":
        render_export_page()
    _workflow_debug("CURRENT_STEP_RENDER_DONE", step_id=step_id)


def render_current_step_page(step_id):
    renderer_names = {
        "task": "render_task_page",
        "upload": "render_upload_page",
        "omics_upload": "render_omics_upload_page",
        "qc": "render_qc_page",
        "omics_qc": "render_omics_qc_page",
        "medical_config": "render_medical_config_page",
        "cm_partition": "render_clinical_metabolomics_partition_page",
        "cm_fixed": "render_fixed_clinical_features_page",
        "cm_outcome": "render_clinical_metabolomics_outcome_page",
        "omics_outcome": "render_omics_outcome_page",
        "missing": "render_missing_page",
        "candidate_features": "render_candidate_features_page",
        "cm_preprocess": "render_clinical_metabolomics_preprocess_page",
        "omics_preprocess": "render_omics_preprocess_page",
        "omics_prefilter": "render_omics_prefilter_page",
        "cm_screening": "render_clinical_metabolomics_feature_screening_page",
        "omics_lasso": "render_omics_lasso_page",
        "model_config": "render_model_config_page",
        "training": "render_training_page",
        "omics_training": "render_omics_training_page",
        "cm_modeling": "render_clinical_metabolomics_modeling_page",
        "model_compare": "render_model_compare_page",
        "omics_compare": "render_omics_compare_page",
        "cm_feature_count": "render_clinical_metabolomics_feature_count_compare_page",
        "cm_best_model": "render_clinical_metabolomics_best_model_page",
        "best_model": "render_best_model_page",
        "feature_selection": "render_feature_selection_page",
        "interpretation": "render_feature_topk_page",
        "topk": "render_feature_topk_page",
        "omics_interpretation": "render_omics_interpretation_page",
        "clinical_eval": "render_medical_eval_page",
        "external": "render_external_page",
        "report": "render_export_page",
    }
    renderer_name = renderer_names.get(step_id, f"unknown_{step_id}")
    return _perf_call(
        f"renderer.{renderer_name}",
        _render_current_step_renderer,
        step_id,
    )


def _render_interactive_content_impl():
    _workflow_debug("BEFORE_PLATFORM_CONTENT")
    if _perf_call("platform.content", render_platform_content):
        _workflow_debug("AFTER_PLATFORM_CONTENT", navigation_handled=True)
        _workflow_debug("MAIN_RETURN", route=st.session_state.get("current_view"))
        return
    _workflow_debug("AFTER_PLATFORM_CONTENT", navigation_handled=False)
    init_wizard_state()
    if st.session_state.get("current_view") == "modeling":
        st.session_state["page_mode"] = "workflow"
    elif st.session_state.get("current_view") == "dashboard":
        st.session_state["page_mode"] = "home"
    st.markdown('<div id="app-top-anchor"></div>', unsafe_allow_html=True)
    scroll_to_top_if_needed()
    if st.session_state.get("page_mode") == "home":
        _perf_call("dashboard.total", render_home_page)
        _workflow_debug("MAIN_RETURN", route="home")
        return
    _workflow_debug("BEFORE_WORKFLOW")
    _perf_call("workflow.total", render_workflow_page)
    _workflow_debug("AFTER_WORKFLOW")
    _workflow_debug("MAIN_END")


@st.fragment
def render_interactive_content():
    run_id = st.session_state.pop("_perf_next_run_id", None) or uuid.uuid4().hex[:12]
    run_token = perf_service.set_run_id(run_id)
    started_at = time.perf_counter()
    try:
        return _render_interactive_content_impl()
    finally:
        _perf_debug("INTERACTIVE_TOTAL", started_at, run_id=run_id)
        perf_service.reset_run_id(run_token)


@st.fragment
def render_navigation_fragment(main_surface):
    run_id = uuid.uuid4().hex[:12]
    run_token = perf_service.set_run_id(run_id)
    started_at = time.perf_counter()
    try:
        _perf_call(
            "sidebar.render",
            render_platform_sidebar,
            include_logout=False,
            use_sidebar_context=False,
        )
        with main_surface:
            render_interactive_content()
    finally:
        _perf_debug("NAVIGATION_TOTAL", started_at, run_id=run_id)
        perf_service.reset_run_id(run_token)


def _main_impl():
    _workflow_debug("MAIN_START")
    validate_production_config(app_password=get_configured_app_password())
    _perf_call("runtime_config", get_runtime_config)
    _perf_call("css.total", inject_css)
    _perf_call("static.preload", preload_global_static_assets)
    _perf_call("database.initialize", platform.initialize_database)
    _perf_call("jobs_database.initialize", job_service.init_jobs_db)
    init_session_state()
    if "chinese_font_checked" not in st.session_state:
        st.session_state["chinese_font_name"] = configure_matplotlib_chinese_font()
        st.session_state["chinese_font_checked"] = True
    require_app_password()
    _perf_call("login.check", require_user_login)
    main_surface = st.container()
    with st.sidebar:
        render_navigation_fragment(main_surface)
        render_logout_control()


def main():
    run_id = st.session_state.pop("_perf_next_run_id", None) or uuid.uuid4().hex[:12]
    run_token = perf_service.set_run_id(run_id)
    started_at = time.perf_counter()
    try:
        try:
            return _main_impl()
        except RuntimeConfigError as exc:
            logger.error("Runtime configuration validation failed: %s", exc)
            raise SystemExit(2) from None
    finally:
        _perf_debug("MAIN_TOTAL", started_at, run_id=run_id)
        perf_service.reset_run_id(run_token)


if __name__ == "__main__":
    main()
