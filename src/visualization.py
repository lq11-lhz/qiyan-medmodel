import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import roc_curve, auc
import numpy as np
from src.chart_style import BASELINE_COLOR, CHINESE_FONT_FALLBACK, color_for_metric, color_for_model


def plot_confusion_matrix(confusion_matrix_df):
    fig = go.Figure(data=go.Heatmap(
        z=confusion_matrix_df.values,
        x=confusion_matrix_df.columns,
        y=confusion_matrix_df.index,
        colorscale="Blues",
        text=confusion_matrix_df.values,
        texttemplate="%{text}",
        textfont={"size": 14, "color": "black"},
        hoverongaps=False
    ))
    fig.update_layout(
        title="混淆矩阵",
        xaxis_title="预测类别",
        yaxis_title="真实类别",
        yaxis_autorange="reversed",
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="black", family=CHINESE_FONT_FALLBACK)
    )
    return fig


def plot_roc_curve(y_true, y_proba):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr,
        y=tpr,
        mode="lines",
        name=f"ROC (AUC = {roc_auc:.4f})",
        line=dict(color=color_for_metric("AUC"), width=2.4)
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        name="Random Classifier",
        line=dict(color=BASELINE_COLOR, width=1.8, dash="dash")
    ))
    fig.update_layout(
        title="ROC 曲线",
        xaxis_title="假阳性率",
        yaxis_title="真阳性率",
        xaxis_range=[0, 1],
        yaxis_range=[0, 1],
        showlegend=True,
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="black", family=CHINESE_FONT_FALLBACK)
    )
    return fig


def plot_probability_distribution(result_df):
    result_df_copy = result_df.copy()
    result_df_copy["y_true"] = result_df_copy["y_true"].astype(str)
    fig = px.histogram(
        result_df_copy,
        x="y_proba",
        color="y_true",
        barmode="overlay",
        title="预测概率分布",
        labels={"y_true": "True Class", "y_proba": "Predicted Probability"}
    )
    fig.update_layout(
        bargap=0.1,
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="black", family=CHINESE_FONT_FALLBACK)
    )
    return fig


def plot_feature_importance(feature_importance_df, top_n=20):
    df_sorted = feature_importance_df.sort_values("importance", ascending=True).tail(top_n)
    fig = px.bar(
        df_sorted,
        x="importance",
        y="feature",
        orientation="h",
        title=f"Top {min(top_n, len(df_sorted))} 特征重要性",
        labels={"importance": "importance", "feature": "feature"}
    )
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="black", family=CHINESE_FONT_FALLBACK)
    )
    return fig


def plot_regression_true_vs_pred(result_df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=result_df["y_true"],
        y=result_df["y_pred"],
        mode="markers",
        name="Data Points",
        marker=dict(size=8, opacity=0.7)
    ))
    min_val = min(result_df["y_true"].min(), result_df["y_pred"].min())
    max_val = max(result_df["y_true"].max(), result_df["y_pred"].max())
    fig.add_trace(go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode="lines",
        name="y=x",
        line=dict(color=BASELINE_COLOR, width=1.8, dash="dash")
    ))
    fig.update_layout(
        title="真实值与预测值",
        xaxis_title="真实值",
        yaxis_title="预测值",
        showlegend=True,
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="black", family=CHINESE_FONT_FALLBACK)
    )
    return fig


def plot_regression_residual(result_df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=result_df["y_pred"],
        y=result_df["residual"],
        mode="markers",
        name="Residuals",
        marker=dict(size=8, opacity=0.7)
    ))
    fig.add_trace(go.Scatter(
        x=[result_df["y_pred"].min(), result_df["y_pred"].max()],
        y=[0, 0],
        mode="lines",
        name="y=0",
        line=dict(color=BASELINE_COLOR, width=1.8, dash="dash")
    ))
    fig.update_layout(
        title="残差图",
        xaxis_title="预测值",
        yaxis_title="残差",
        showlegend=True,
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="black", family=CHINESE_FONT_FALLBACK)
    )
    return fig


def plot_model_comparison(compare_result_df, task_type, metric_name):
    if compare_result_df is None or len(compare_result_df) == 0:
        return None
    if "model_name" not in compare_result_df.columns:
        return None
    
    compare_df = compare_result_df.copy()
    if "feature_selection_method" not in compare_df.columns:
        compare_df["feature_selection_method"] = "不适用"
    if "top_k" not in compare_df.columns:
        compare_df["top_k"] = "不适用"
    
    def get_label(row):
        if pd.isna(row["top_k"]) or row["top_k"] == "不适用":
            return f"{row['model_name']} | {row['feature_selection_method']}"
        else:
            return f"{row['model_name']} | {row['feature_selection_method']} | K={row['top_k']}"
    
    compare_df["label"] = compare_df.apply(get_label, axis=1)
    metric_mean_col = f"{metric_name}_mean"
    metric_std_col = f"{metric_name}_std"
    
    if metric_mean_col not in compare_df.columns:
        return None
    
    fig = go.Figure()
    
    error_x = None
    if metric_std_col in compare_df.columns:
        error_x = dict(type="data", array=compare_df[metric_std_col])
    
    fig.add_trace(go.Bar(
        y=compare_df["label"],
        x=compare_df[metric_mean_col],
        error_x=error_x,
        orientation="h",
        name="Mean ± Std",
        marker_color=[color_for_model(name, idx) for idx, name in enumerate(compare_df["model_name"])]
    ))
    
    num_models = len(compare_df)
    fig.update_layout(
        title="模型性能比较",
        xaxis_title=metric_name,
        yaxis_title="模型与参数",
        showlegend=True,
        height=max(850, 400 + num_models * 30),
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="black", family=CHINESE_FONT_FALLBACK),
        legend=dict(font=dict(color="black"), orientation="v", x=1.02, y=1)
    )
    
    fig.update_xaxes(color="black", title_font=dict(color="black"), tickfont=dict(color="black"))
    fig.update_yaxes(color="black", title_font=dict(color="black"), tickfont=dict(color="black"))
    
    return fig


def plot_topk_trend(compare_result_df, metric_name):
    if compare_result_df is None or len(compare_result_df) == 0:
        return None
    if "model_name" not in compare_result_df.columns or "feature_selection_method" not in compare_result_df.columns or "top_k" not in compare_result_df.columns:
        return None
    
    topk_df = compare_result_df[compare_result_df["feature_selection_method"] == "单因素TopK"].copy()
    if len(topk_df) == 0:
        return None
    
    valid_rows = []
    for _, row in topk_df.iterrows():
        tk = row["top_k"]
        if tk == "不适用" or pd.isna(tk):
            continue
        try:
            row["top_k"] = int(str(tk))
            valid_rows.append(row)
        except (ValueError, TypeError):
            continue
    
    if len(valid_rows) == 0:
        return None
    
    topk_df = pd.DataFrame(valid_rows)
    if len(topk_df) == 0:
        return None
    
    metric_mean_col = f"{metric_name}_mean"
    if metric_mean_col not in topk_df.columns:
        return None
    
    fig = go.Figure()
    
    for idx, model_name in enumerate(topk_df["model_name"].unique()):
        model_data = topk_df[topk_df["model_name"] == model_name].sort_values("top_k")
        if len(model_data) > 0:
            error_y = None
            metric_std_col = f"{metric_name}_std"
            if metric_std_col in model_data.columns:
                error_y = dict(type="data", array=model_data[metric_std_col])
            
            fig.add_trace(go.Scatter(
                x=model_data["top_k"],
                y=model_data[metric_mean_col],
                mode="lines+markers",
                name=model_name,
                error_y=error_y,
                line=dict(color=color_for_model(model_name, idx), width=2.3),
                marker=dict(size=8, color=color_for_model(model_name, idx))
            ))
    
    fig.update_layout(
        title="TopK 特征数与模型性能",
        xaxis_title="TopK 特征数",
        yaxis_title=metric_name,
        showlegend=True,
        height=850,
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="black", family=CHINESE_FONT_FALLBACK),
        legend=dict(font=dict(color="black"), orientation="v", x=1.02, y=1)
    )
    
    fig.update_xaxes(color="black", title_font=dict(color="black"), tickfont=dict(color="black"))
    fig.update_yaxes(color="black", title_font=dict(color="black"), tickfont=dict(color="black"))
    
    return fig
