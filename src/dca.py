import numpy as np
import pandas as pd
import plotly.graph_objects as go
from src.chart_style import CHINESE_FONT_FALLBACK
from src.chart_style import BASELINE_COLOR, DEFAULT_CHART_PALETTE


def calculate_net_benefit(y_true, y_prob, thresholds):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob)
    n = len(y_true)
    prevalence = y_true.mean() if n else 0
    rows = []
    for threshold in thresholds:
        pred = y_prob >= threshold
        tp = ((pred == 1) & (y_true == 1)).sum()
        fp = ((pred == 1) & (y_true == 0)).sum()
        weight = threshold / (1 - threshold)
        model_nb = tp / n - fp / n * weight if n else 0
        treat_all_nb = prevalence - (1 - prevalence) * weight
        rows.append({
            "threshold": threshold,
            "model": model_nb,
            "treat_all": treat_all_nb,
            "treat_none": 0.0,
        })
    return pd.DataFrame(rows)


def plot_dca_curve(dca_df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dca_df["threshold"], y=dca_df["model"], mode="lines", name="Model", line=dict(color=DEFAULT_CHART_PALETTE[0], width=2.3)))
    fig.add_trace(go.Scatter(x=dca_df["threshold"], y=dca_df["treat_all"], mode="lines", name="Treat all", line=dict(color=DEFAULT_CHART_PALETTE[1], width=2.0, dash="dash")))
    fig.add_trace(go.Scatter(x=dca_df["threshold"], y=dca_df["treat_none"], mode="lines", name="Treat none", line=dict(color=BASELINE_COLOR, width=1.8, dash="dot")))
    fig.update_layout(
        title="决策曲线分析",
        xaxis_title="阈值概率",
        yaxis_title="净获益",
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="black", family=CHINESE_FONT_FALLBACK),
    )
    return fig
