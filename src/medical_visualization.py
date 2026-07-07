import plotly.graph_objects as go
from src.chart_style import CHINESE_FONT_FALLBACK
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve, auc
from src.chart_style import BASELINE_COLOR, color_for_metric


def plot_pr_curve(y_true, y_prob):
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=recall, y=precision, mode="lines", name="PR Curve", line=dict(color=color_for_metric("AUPRC"), width=2.4)))
    fig.update_layout(
        title="Precision-Recall 曲线",
        xaxis_title="召回率 / 敏感度",
        yaxis_title="精确率 / 阳性预测值",
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="black", family=CHINESE_FONT_FALLBACK),
    )
    return fig


def plot_roc_curve_medical(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Random Forest AUC={roc_auc:.3f}", line=dict(color=color_for_metric("AUC"), width=2.4, dash="solid")))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="参考线", line=dict(dash="dash", color=BASELINE_COLOR, width=1.8)))
    fig.update_layout(
        title="ROC 曲线",
        xaxis_title="1 - 特异度",
        yaxis_title="敏感度",
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="black", family=CHINESE_FONT_FALLBACK),
    )
    return fig


def plot_threshold_sens_spec(threshold_df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=threshold_df["threshold"], y=threshold_df["sensitivity"], mode="lines", name="Sensitivity", line=dict(color=color_for_metric("Sensitivity"), width=2.3)))
    fig.add_trace(go.Scatter(x=threshold_df["threshold"], y=threshold_df["specificity"], mode="lines", name="Specificity", line=dict(color=color_for_metric("Specificity"), width=2.3)))
    fig.update_layout(
        title="阈值与敏感度 / 特异度",
        xaxis_title="阈值",
        yaxis_title="指标值",
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="black", family=CHINESE_FONT_FALLBACK),
    )
    return fig


def plot_threshold_ppv_npv(threshold_df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=threshold_df["threshold"], y=threshold_df["PPV"], mode="lines", name="PPV", line=dict(color=color_for_metric("PPV"), width=2.3)))
    fig.add_trace(go.Scatter(x=threshold_df["threshold"], y=threshold_df["NPV"], mode="lines", name="NPV", line=dict(color=color_for_metric("NPV"), width=2.3)))
    fig.update_layout(
        title="阈值与 PPV / NPV",
        xaxis_title="阈值",
        yaxis_title="指标值",
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="black", family=CHINESE_FONT_FALLBACK),
    )
    return fig


def plot_calibration_curve(y_true, y_prob, n_bins=10):
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=prob_pred, y=prob_true, mode="lines+markers", name="Model Calibration", line=dict(color=color_for_metric("AUC"), width=2.3), marker=dict(color=color_for_metric("AUC"), size=7)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Ideal Calibration", line=dict(dash="dash", color=BASELINE_COLOR, width=1.8)))
    fig.update_layout(
        title="校准曲线",
        xaxis_title="平均预测概率",
        yaxis_title="观察事件率",
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="black", family=CHINESE_FONT_FALLBACK),
    )
    return fig
