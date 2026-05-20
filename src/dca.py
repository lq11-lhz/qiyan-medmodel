import numpy as np
import pandas as pd
import plotly.graph_objects as go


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
    fig.add_trace(go.Scatter(x=dca_df["threshold"], y=dca_df["model"], mode="lines", name="Model"))
    fig.add_trace(go.Scatter(x=dca_df["threshold"], y=dca_df["treat_all"], mode="lines", name="Treat all", line=dict(dash="dash")))
    fig.add_trace(go.Scatter(x=dca_df["threshold"], y=dca_df["treat_none"], mode="lines", name="Treat none", line=dict(dash="dot")))
    fig.update_layout(
        title="Decision Curve Analysis",
        xaxis_title="Threshold Probability",
        yaxis_title="Net Benefit",
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="black"),
    )
    return fig
