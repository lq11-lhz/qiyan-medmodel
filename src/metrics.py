import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, roc_auc_score


def safe_divide(numerator, denominator):
    return np.nan if denominator == 0 else numerator / denominator


def encode_binary_values(values, positive_label=1):
    series = pd.Series(values).reset_index(drop=True)
    if positive_label is None:
        positive_label = 1 if 1 in set(series.dropna().tolist()) else series.dropna().unique()[-1]
    if set(series.dropna().unique().tolist()) <= {0, 1}:
        return series.astype(float).astype("Int64").astype(int), positive_label
    return (series == positive_label).astype(int), positive_label


def get_binary_score(model, X, positive_label=1):
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if getattr(proba, "ndim", 1) == 2 and proba.shape[1] > 1:
            classes = list(getattr(model, "classes_", []))
            pos_index = 1
            if positive_label in classes:
                pos_index = classes.index(positive_label)
            elif 1 in classes:
                pos_index = classes.index(1)
            return proba[:, pos_index], "predict_proba"
    if hasattr(model, "decision_function"):
        score = model.decision_function(X)
        if getattr(score, "ndim", 1) > 1:
            score = score[:, -1]
        return np.asarray(score, dtype=float), "decision_function"
    try:
        return np.asarray(model.predict(X), dtype=float), "predict"
    except Exception:
        return None, "unavailable"


def evaluate_binary_classifier(model, X, y, positive_label=1, threshold=0.5, dataset_name="test"):
    y_true, resolved_positive = encode_binary_values(y, positive_label)
    y_score, score_source = get_binary_score(model, X, resolved_positive)
    raw_pred = model.predict(X)
    y_pred_default, _ = encode_binary_values(raw_pred, resolved_positive)

    if y_score is not None and score_source == "predict_proba":
        y_pred = (pd.Series(y_score) >= float(threshold)).astype(int)
    else:
        y_pred = y_pred_default

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = safe_divide(tp, tp + fn)
    specificity = safe_divide(tn, tn + fp)
    ppv = safe_divide(tp, tp + fp)
    npv = safe_divide(tn, tn + fn)

    auc_value = np.nan
    auc_error = ""
    if y_score is not None and len(pd.Series(y_true).unique()) == 2:
        try:
            auc_value = roc_auc_score(y_true, y_score)
        except Exception as exc:
            auc_error = str(exc)

    result_df = pd.DataFrame({
        "dataset": dataset_name,
        "y_true": y_true.astype(int),
        "y_score": y_score if y_score is not None else np.nan,
        "y_pred": y_pred.astype(int),
        "threshold": threshold,
    })
    if y_score is not None:
        result_df["y_proba"] = y_score

    return {
        "dataset": dataset_name,
        "ACC": accuracy_score(y_true, y_pred),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Sensitivity": sensitivity,
        "Sen": sensitivity,
        "Recall": sensitivity,
        "Specificity": specificity,
        "Spe": specificity,
        "AUC": auc_value,
        "ROC-AUC": auc_value,
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "F1-score": f1_score(y_true, y_pred, zero_division=0),
        "PPV": ppv,
        "NPV": npv,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "threshold": threshold,
        "auc_error": auc_error,
        "y_true": y_true,
        "y_score": y_score,
        "y_pred": y_pred,
        "result_df": result_df,
        "confusion_matrix_df": pd.DataFrame(
            [[int(tn), int(fp)], [int(fn), int(tp)]],
            index=["True_0", "True_1"],
            columns=["Pred_0", "Pred_1"],
        ),
    }


def metrics_to_row(metrics, prefix=None):
    keys = ["ACC", "AUC", "Sen", "Spe", "Sensitivity", "Specificity", "Precision", "F1", "PPV", "NPV", "TN", "FP", "FN", "TP"]
    row = {}
    for key in keys:
        if key in metrics:
            row[f"{prefix}_{key}" if prefix else key] = metrics[key]
    return row
