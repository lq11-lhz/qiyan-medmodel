import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import auc, roc_curve
from src.chart_style import BASELINE_COLOR, CHINESE_FONT_FALLBACK, color_for_metric, color_for_model


def plot_roc_curve(eval_result, title="测试集 ROC 曲线"):
    y_true = eval_result.get("y_true")
    y_score = eval_result.get("y_score")
    fig = go.Figure()
    if y_true is not None and y_score is not None:
        fpr, tpr, _ = roc_curve(y_true, y_score)
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Random Forest AUC={auc(fpr, tpr):.3f}", line=dict(width=2.4, color=color_for_metric("AUC"), dash="solid")))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="参考线", line=dict(dash="dash", color=BASELINE_COLOR, width=1.8)))
    fig.update_layout(title=title, xaxis_title="1 - 特异度", yaxis_title="敏感度", template="plotly_white", xaxis_range=[0, 1], yaxis_range=[0, 1], font=dict(family=CHINESE_FONT_FALLBACK))
    return fig


def plot_multi_model_roc(artifacts, split="test", title="多模型 ROC 曲线对比"):
    fig = go.Figure()
    for idx, (model_name, artifact) in enumerate((artifacts or {}).items()):
        eval_result = artifact.get("train_eval") if split == "train" else artifact.get("test_eval")
        if not eval_result:
            continue
        y_true = eval_result.get("y_true")
        y_score = eval_result.get("y_score")
        if y_true is None or y_score is None:
            continue
        try:
            fpr, tpr, _ = roc_curve(y_true, y_score)
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{model_name} AUC={auc(fpr, tpr):.3f}", line=dict(color=color_for_model(model_name, idx), width=2.4, dash="solid")))
        except Exception:
            continue
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="参考线", line=dict(dash="dash", color=BASELINE_COLOR, width=1.8)))
    fig.update_layout(title=title, xaxis_title="1 - 特异度", yaxis_title="敏感度", template="plotly_white", xaxis_range=[0, 1], yaxis_range=[0, 1], font=dict(family=CHINESE_FONT_FALLBACK))
    return fig


def plot_confusion_matrix(cm_df, title="测试集混淆矩阵"):
    fig = go.Figure(data=go.Heatmap(
        z=cm_df.values,
        x=cm_df.columns,
        y=cm_df.index,
        colorscale="Blues",
        text=cm_df.values,
        texttemplate="%{text}",
        hoverongaps=False,
    ))
    fig.update_layout(title=title, xaxis_title="预测类别", yaxis_title="真实类别", yaxis_autorange="reversed", template="plotly_white", font=dict(family=CHINESE_FONT_FALLBACK))
    return fig


def plot_multi_confusion_matrices(artifacts, title="多模型混淆矩阵对比"):
    names = list((artifacts or {}).keys())
    if not names:
        return go.Figure()
    cols = min(3, len(names))
    rows = int(np.ceil(len(names) / cols))
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=rows, cols=cols, subplot_titles=names)
    for idx, name in enumerate(names):
        cm_df = artifacts[name].get("confusion_matrix_df")
        if cm_df is None:
            continue
        r = idx // cols + 1
        c = idx % cols + 1
        fig.add_trace(go.Heatmap(z=cm_df.values, x=cm_df.columns, y=cm_df.index, colorscale="Blues", text=cm_df.values, texttemplate="%{text}", showscale=False), row=r, col=c)
    fig.update_layout(title=title, template="plotly_white", height=max(320, rows * 280), font=dict(family=CHINESE_FONT_FALLBACK))
    return fig


def plot_metric_bars(metrics_df, title="模型性能对比"):
    cols = [col for col in ["test_AUC", "test_Sen", "test_Spe", "test_ACC", "test_F1"] if col in metrics_df.columns]
    if not cols:
        cols = [col for col in ["AUC", "Sensitivity", "Specificity", "ACC", "F1"] if col in metrics_df.columns]
    long_df = metrics_df[["model_name"] + cols].melt(id_vars="model_name", var_name="指标", value_name="数值")
    color_map = {metric: color_for_metric(metric, idx) for idx, metric in enumerate(long_df["指标"].unique())}
    fig = px.bar(long_df, x="model_name", y="数值", color="指标", color_discrete_map=color_map, barmode="group", title=title)
    fig.update_layout(template="plotly_white", xaxis_title="模型", yaxis_title="指标值", yaxis_range=[0, 1], font=dict(family=CHINESE_FONT_FALLBACK))
    return fig


def plot_feature_importance(importance_df, top_n=20, title="最终模型特征重要性 Top 20"):
    if importance_df is None or importance_df.empty:
        return go.Figure()
    df = importance_df.sort_values("importance", ascending=False).head(top_n).sort_values("importance")
    fig = px.bar(df, x="importance", y="feature", orientation="h", title=title, labels={"importance": "重要性", "feature": "特征"})
    fig.update_layout(template="plotly_white", height=max(360, 24 * len(df) + 120), font=dict(family=CHINESE_FONT_FALLBACK))
    return fig


def plot_feature_selection_heatmap(result_df, title="特征筛选指标热力图"):
    if result_df is None or result_df.empty:
        return go.Figure()
    metrics = [col for col in ["ACC", "Sen", "Spe", "AUC", "F1"] if col in result_df.columns]
    heat = result_df.set_index("n_features")[metrics].T
    fig = px.imshow(heat, text_auto=".3f", aspect="auto", color_continuous_scale="Blues", title=title)
    fig.update_layout(template="plotly_white", xaxis_title="特征数量", yaxis_title="指标", font=dict(family=CHINESE_FONT_FALLBACK))
    return fig


def plot_feature_selection_trend(result_df, title="特征筛选性能趋势"):
    if result_df is None or result_df.empty:
        return go.Figure()
    metrics = [col for col in ["AUC", "Sen", "Spe", "ACC", "F1"] if col in result_df.columns]
    fig = go.Figure()
    for idx, metric in enumerate(metrics):
        fig.add_trace(go.Scatter(
            x=result_df["n_features"],
            y=result_df[metric],
            mode="lines+markers",
            name=metric,
            line=dict(color=color_for_metric(metric, idx), width=2.3),
            marker=dict(color=color_for_metric(metric, idx), size=7),
        ))
    fig.update_layout(title=title, xaxis_title="特征数量", yaxis_title="指标值", yaxis_range=[0, 1], template="plotly_white", font=dict(family=CHINESE_FONT_FALLBACK))
    return fig
