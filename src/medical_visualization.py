import plotly.graph_objects as go
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve, auc


def plot_pr_curve(y_true, y_prob):
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=recall, y=precision, mode="lines", name="PR Curve"))
    fig.update_layout(
        title="Precision-Recall Curve",
        xaxis_title="Recall / Sensitivity",
        yaxis_title="Precision / PPV",
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="black"),
    )
    return fig


def plot_roc_curve_medical(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC AUC={roc_auc:.3f}"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash")))
    fig.update_layout(
        title="ROC Curve",
        xaxis_title="1 - Specificity",
        yaxis_title="Sensitivity",
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="black"),
    )
    return fig


def plot_threshold_sens_spec(threshold_df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=threshold_df["threshold"], y=threshold_df["sensitivity"], mode="lines", name="Sensitivity"))
    fig.add_trace(go.Scatter(x=threshold_df["threshold"], y=threshold_df["specificity"], mode="lines", name="Specificity"))
    fig.update_layout(
        title="Threshold vs Sensitivity/Specificity",
        xaxis_title="Threshold",
        yaxis_title="Metric",
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="black"),
    )
    return fig


def plot_threshold_ppv_npv(threshold_df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=threshold_df["threshold"], y=threshold_df["PPV"], mode="lines", name="PPV"))
    fig.add_trace(go.Scatter(x=threshold_df["threshold"], y=threshold_df["NPV"], mode="lines", name="NPV"))
    fig.update_layout(
        title="Threshold vs PPV/NPV",
        xaxis_title="Threshold",
        yaxis_title="Metric",
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="black"),
    )
    return fig


def plot_calibration_curve(y_true, y_prob, n_bins=10):
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=prob_pred, y=prob_true, mode="lines+markers", name="Model Calibration"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Ideal Calibration", line=dict(dash="dash")))
    fig.update_layout(
        title="Calibration Curve",
        xaxis_title="Mean predicted probability",
        yaxis_title="Observed event rate",
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="black"),
    )
    return fig
