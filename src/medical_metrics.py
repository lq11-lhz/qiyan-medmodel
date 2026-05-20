import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def safe_divide(a, b):
    return np.nan if b == 0 else a / b


def compute_confusion_matrix_metrics(y_true, y_pred):
    y_true = pd.Series(y_true).astype(int).reset_index(drop=True)
    y_pred = pd.Series(y_pred).astype(int).reset_index(drop=True)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    sensitivity = safe_divide(tp, tp + fn)
    specificity = safe_divide(tn, tn + fp)
    ppv = safe_divide(tp, tp + fp)
    npv = safe_divide(tn, tn + fn)
    lr_pos = safe_divide(sensitivity, 1 - specificity) if pd.notna(sensitivity) and pd.notna(specificity) else np.nan
    lr_neg = safe_divide(1 - sensitivity, specificity) if pd.notna(sensitivity) and pd.notna(specificity) else np.nan
    youden = sensitivity + specificity - 1 if pd.notna(sensitivity) and pd.notna(specificity) else np.nan

    return {
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "PPV": ppv,
        "NPV": npv,
        "LR+": lr_pos,
        "LR-": lr_neg,
        "Youden Index": youden,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
    }


def compute_binary_clinical_metrics(y_true, y_pred, y_prob=None):
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-score": f1_score(y_true, y_pred, zero_division=0),
    }
    metrics.update(compute_confusion_matrix_metrics(y_true, y_pred))

    if y_prob is not None:
        try:
            metrics["ROC-AUC"] = roc_auc_score(y_true, y_prob)
        except Exception:
            metrics["ROC-AUC"] = np.nan
        try:
            metrics["AUPRC"] = average_precision_score(y_true, y_prob)
        except Exception:
            metrics["AUPRC"] = np.nan
        try:
            metrics["Brier Score"] = brier_score_loss(y_true, y_prob)
        except Exception:
            metrics["Brier Score"] = np.nan
    else:
        metrics["ROC-AUC"] = np.nan
        metrics["AUPRC"] = np.nan
        metrics["Brier Score"] = np.nan

    return metrics


def generate_threshold_table(y_true, y_prob, thresholds=None):
    if thresholds is None:
        thresholds = np.round(np.arange(0.01, 1.0, 0.01), 2)
    rows = []
    for threshold in thresholds:
        y_pred = (np.asarray(y_prob) >= threshold).astype(int)
        metrics = compute_binary_clinical_metrics(y_true, y_pred, y_prob)
        rows.append({
            "threshold": threshold,
            "sensitivity": metrics["Sensitivity"],
            "specificity": metrics["Specificity"],
            "PPV": metrics["PPV"],
            "NPV": metrics["NPV"],
            "F1": metrics["F1-score"],
            "Youden Index": metrics["Youden Index"],
        })
    return pd.DataFrame(rows)


def find_best_threshold_by_youden(threshold_table):
    if threshold_table is None or threshold_table.empty:
        return None
    return threshold_table.sort_values("Youden Index", ascending=False).iloc[0].to_dict()


def find_threshold_by_target_sensitivity(threshold_table, target_sens):
    valid = threshold_table[threshold_table["sensitivity"] >= target_sens]
    if valid.empty:
        return None
    return valid.sort_values(["specificity", "threshold"], ascending=[False, False]).iloc[0].to_dict()


def find_threshold_by_target_specificity(threshold_table, target_spec):
    valid = threshold_table[threshold_table["specificity"] >= target_spec]
    if valid.empty:
        return None
    return valid.sort_values(["sensitivity", "threshold"], ascending=[False, True]).iloc[0].to_dict()


def sample_size_risk_summary(df, target_col, feature_cols):
    y = df[target_col].dropna()
    positives = int((y == 1).sum())
    negatives = int((y == 0).sum())
    n = int(len(y))
    feature_count = len(feature_cols)
    minority = min(positives, negatives) if n else 0
    positive_rate = positives / n if n else np.nan
    epv = minority / max(feature_count, 1) if feature_count else np.nan
    imbalance_ratio = minority / n if n else np.nan

    warnings = []
    if positives < 50:
        warnings.append("阳性事件数较少，模型可能不稳定。")
    if feature_count > positives / 10 if positives else True:
        warnings.append("EPP/EPV 不足，建议减少特征数或使用正则化模型。")
    if pd.notna(imbalance_ratio) and imbalance_ratio < 0.2:
        warnings.append("少数类比例低于 20%，建议关注 AUPRC、Sensitivity 和 Specificity。")
    if feature_count > n:
        warnings.append("特征数大于样本数，存在高维小样本风险，建议优先 TopK、LASSO、ElasticNet 或树模型筛选。")

    return {
        "总样本量 N": n,
        "阳性样本数": positives,
        "阴性样本数": negatives,
        "阳性率": positive_rate,
        "输入特征数": feature_count,
        "EPV/EPP": epv,
        "少数类比例": imbalance_ratio,
        "风险提示": warnings,
    }
