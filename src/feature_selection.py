import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.metrics import evaluate_binary_classifier
from src.standard_modeling import build_model_pipeline


TEXT_UNIQUE_RATIO_THRESHOLD = 0.5
TEXT_UNIQUE_COUNT_THRESHOLD = 30


def default_excluded_features(df, target_col=None, explicit_exclude=None):
    explicit_exclude = set(explicit_exclude or [])
    excluded = {}
    for col in df.columns:
        if col == target_col:
            excluded[col] = "结局变量/标签列"
        elif col in explicit_exclude:
            excluded[col] = "用户指定 ID/姓名/非建模列"
        else:
            series = df[col]
            non_null = series.dropna()
            unique_count = non_null.nunique(dropna=True)
            unique_ratio = unique_count / max(len(non_null), 1)
            name = str(col).lower()
            if any(token in name for token in ["id", "name", "姓名", "编号", "住院号", "病历号"]):
                excluded[col] = "疑似 ID/姓名列"
            elif not pd.api.types.is_numeric_dtype(series) and unique_count > TEXT_UNIQUE_COUNT_THRESHOLD and unique_ratio > TEXT_UNIQUE_RATIO_THRESHOLD:
                excluded[col] = "文本型或唯一值过多"
    return excluded


def candidate_feature_options(df, target_col=None, explicit_exclude=None):
    excluded = default_excluded_features(df, target_col, explicit_exclude)
    features = [col for col in df.columns if col not in excluded]
    excluded_df = pd.DataFrame([{"变量": k, "排除原因": v} for k, v in excluded.items()])
    return features, excluded_df


def univariate_screening(df, target_col, feature_cols, positive_label=1):
    rows = []
    data = df[feature_cols + [target_col]].dropna(subset=[target_col]).copy()
    y = pd.Series(data[target_col]).astype(int)
    for col in feature_cols:
        x = data[col]
        valid = x.notna() & y.notna()
        xv = x[valid]
        yv = y[valid]
        p_value = np.nan
        direction = ""
        stat = np.nan
        method = ""
        try:
            if pd.api.types.is_numeric_dtype(xv):
                pos = pd.to_numeric(xv[yv == 1], errors="coerce").dropna()
                neg = pd.to_numeric(xv[yv == 0], errors="coerce").dropna()
                if len(pos) >= 2 and len(neg) >= 2:
                    stat, p_value = stats.mannwhitneyu(pos, neg, alternative="two-sided")
                    direction = "阳性组更高" if pos.median() > neg.median() else "阳性组更低"
                    method = "Mann-Whitney U"
            else:
                table = pd.crosstab(xv.astype(str), yv)
                if table.shape == (2, 2):
                    _, p_value = stats.fisher_exact(table)
                    method = "Fisher exact"
                elif table.shape[0] > 1 and table.shape[1] == 2:
                    stat, p_value, _, _ = stats.chi2_contingency(table)
                    method = "Chi-square"
                if not table.empty:
                    rates = table.div(table.sum(axis=1), axis=0)
                    if 1 in rates.columns:
                        direction = f"最高阳性率类别: {rates[1].idxmax()}"
        except Exception as exc:
            direction = f"筛选失败: {exc}"
        rows.append({
            "变量": col,
            "变量类型": "数值" if pd.api.types.is_numeric_dtype(x) else "分类",
            "检验方法": method or "未计算",
            "p值": p_value,
            "效应方向/简单统计": direction,
            "非缺失样本数": int(valid.sum()),
        })
    return pd.DataFrame(rows).sort_values("p值", na_position="last")


def extract_candidates_from_univariate_table(result_df, p_threshold=0.1, variable_col="变量", p_col="p值"):
    if result_df is None or result_df.empty or variable_col not in result_df.columns or p_col not in result_df.columns:
        return []
    p_values = pd.to_numeric(result_df[p_col], errors="coerce")
    return result_df.loc[p_values <= float(p_threshold), variable_col].astype(str).tolist()


def match_uploaded_univariate_table(table_df, current_columns, variable_col, p_col, effect_col=None, p_threshold=0.1):
    current_set = set(map(str, current_columns))
    tmp = table_df.copy()
    tmp["_variable_name"] = tmp[variable_col].astype(str).str.strip()
    tmp["_p_value"] = pd.to_numeric(tmp[p_col], errors="coerce")
    selected = tmp[tmp["_p_value"] <= float(p_threshold)]["_variable_name"].tolist()
    matched = [name for name in selected if name in current_set]
    failed = [name for name in selected if name not in current_set]
    display_cols = [variable_col, p_col]
    if effect_col and effect_col in table_df.columns:
        display_cols.append(effect_col)
    return matched, failed, tmp[display_cols + ["_p_value"]]


def cv_subset_score(
    pipeline,
    X,
    y,
    features,
    target_metric="AUC",
    cv_folds=3,
    random_state=42,
    progress_callback=None,
    stage=None,
    step_idx=None,
    total_steps=None,
    candidate_feature=None,
):
    if not features:
        return None
    X_subset = X[features].reset_index(drop=True)
    y_subset = pd.Series(y).astype(int).reset_index(drop=True)
    try:
        cv_folds = int(cv_folds)
    except (TypeError, ValueError):
        cv_folds = 5
    if cv_folds < 2:
        cv_folds = 5
    class_counts = y_subset.value_counts()
    n_minority = int(class_counts.min()) if not class_counts.empty else 0
    n_splits = min(cv_folds, n_minority)
    if n_splits < 2:
        raise ValueError(f"少数类样本数不足，无法进行交叉验证：n_minority={n_minority}")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    result_parts = []
    try:
        for fold_idx, (train_idx, valid_idx) in enumerate(cv.split(X_subset, y_subset), start=1):
            fold_pipeline = rebuild_pipeline_for_subset(pipeline, X_subset.iloc[train_idx], random_state)
            fold_pipeline.fit(X_subset.iloc[train_idx], y_subset.iloc[train_idx])
            fold_eval = evaluate_binary_classifier(
                fold_pipeline,
                X_subset.iloc[valid_idx],
                y_subset.iloc[valid_idx],
                positive_label=1,
                threshold=0.5,
                dataset_name=f"{stage or 'CV'} fold {fold_idx}",
            )
            result_parts.append(fold_eval["result_df"])
            if progress_callback is not None:
                progress_callback({
                    "event": "fold_complete",
                    "stage": stage,
                    "step_idx": step_idx,
                    "total_steps": total_steps,
                    "current_feature_count": len(features),
                    "fold_idx": fold_idx,
                    "fold_total": n_splits,
                    "candidate_feature": candidate_feature,
                    "metrics": fold_eval,
                })
        if not result_parts:
            return None
        result_df = pd.concat(result_parts, ignore_index=True)
        y_score = result_df["y_score"] if "y_score" in result_df.columns else None
        if y_score is not None and pd.Series(y_score).isna().all():
            y_score = None
        metrics = evaluate_arrays(result_df["y_true"], result_df["y_pred"], y_score)
        return metrics
    except Exception as exc:
        if progress_callback is not None:
            progress_callback({
                "event": "error",
                "stage": stage,
                "step_idx": step_idx,
                "total_steps": total_steps,
                "current_feature_count": len(features),
                "candidate_feature": candidate_feature,
                "error": str(exc),
            })
        return None


def infer_model_name(estimator):
    name = estimator.__class__.__name__.lower()
    if "logistic" in name:
        return "Logistic Regression"
    if "svc" in name or "svm" in name:
        return "SVM"
    if "forest" in name and "random" in name:
        return "Random Forest"
    if "extra" in name:
        return "ExtraTrees"
    if "gradient" in name:
        return "GradientBoosting"
    if "xgb" in name:
        return "XGBoost"
    if "lgbm" in name:
        return "LightGBM"
    return estimator.__class__.__name__


def rebuild_pipeline_for_subset(pipeline, X_subset, random_state=42):
    estimator = pipeline.named_steps.get("model", pipeline)
    model_name = infer_model_name(estimator)
    rebuilt, _, _ = build_model_pipeline(model_name, clone(estimator), X_subset)
    return rebuilt


def evaluate_arrays(y_true, y_pred, y_score=None):
    y_true = pd.Series(y_true).astype(int).reset_index(drop=True)
    y_pred = pd.Series(y_pred).astype(int).reset_index(drop=True)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    sen = tp / (tp + fn) if tp + fn else np.nan
    spe = tn / (tn + fp) if tn + fp else np.nan
    auc = np.nan
    auprc = np.nan
    if y_score is not None and y_true.nunique() == 2:
        try:
            auc = roc_auc_score(y_true, y_score)
        except Exception:
            auc = np.nan
        try:
            auprc = average_precision_score(y_true, y_score)
        except Exception:
            auprc = np.nan
    return {
        "ACC": accuracy_score(y_true, y_pred),
        "Sen": sen,
        "Spe": spe,
        "AUC": auc,
        "AUPRC": auprc,
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Balanced Accuracy": (sen + spe) / 2 if pd.notna(sen) and pd.notna(spe) else np.nan,
    }


def feature_ranking_from_pipeline(pipeline, X, y, features, random_state=42):
    fitted = rebuild_pipeline_for_subset(pipeline, X[features], random_state).fit(X[features], y)
    model = fitted.named_steps.get("model", fitted)
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
        names = fitted.named_steps["preprocessor"].get_feature_names_out()
        source = "feature_importances_"
    elif hasattr(model, "coef_"):
        values = np.abs(model.coef_[0] if getattr(model.coef_, "ndim", 1) > 1 else model.coef_)
        names = fitted.named_steps["preprocessor"].get_feature_names_out()
        source = "abs(coef_)"
    else:
        importance = permutation_importance(fitted, X[features], y, n_repeats=4, random_state=random_state, scoring="roc_auc")
        values = importance.importances_mean
        names = np.asarray(features)
        source = "permutation_importance"
    rows = []
    for name, value in zip(names, values):
        base = str(name).split("__", 1)[-1].split("_", 1)[0] if "__" in str(name) else str(name)
        if base in features:
            rows.append({"feature": base, "importance": abs(float(value)), "source": source})
    if not rows:
        rows = [{"feature": feature, "importance": 0.0, "source": source} for feature in features]
    ranked = pd.DataFrame(rows).groupby("feature", as_index=False)["importance"].mean()
    return ranked.sort_values("importance", ascending=False)["feature"].tolist()


def run_rfe_selection(pipeline, X_train, y_train, candidate_features, min_features=2, max_features=None, target_metric="AUC", prefer_fewer=True, cv_folds=3, random_state=42, progress_callback=None):
    max_features = min(max_features or len(candidate_features), len(candidate_features))
    features = list(candidate_features)
    rows = []
    while len(features) > max_features:
        ranking = feature_ranking_from_pipeline(pipeline, X_train, y_train, features, random_state)
        remove_feature = ranking[-1] if ranking else features[-1]
        features = [feature for feature in features if feature != remove_feature]
    total_steps = max_features - min_features + 1
    step_idx = 0
    while len(features) >= min_features:
        if len(features) <= max_features:
            step_idx += 1
            metrics = cv_subset_score(
                pipeline,
                X_train,
                y_train,
                features,
                target_metric,
                cv_folds,
                random_state,
                progress_callback=progress_callback,
                stage="RFE",
                step_idx=step_idx,
                total_steps=total_steps,
            )
            if metrics:
                rows.append({"method": "RFE", "n_features": len(features), "features": features.copy(), **metrics})
                if progress_callback is not None:
                    progress_callback({
                        "event": "step_complete",
                        "stage": "RFE",
                        "step_idx": step_idx,
                        "total_steps": total_steps,
                        "current_feature_count": len(features),
                        "metrics": metrics,
                    })
        if len(features) == min_features:
            break
        ranking = feature_ranking_from_pipeline(pipeline, X_train, y_train, features, random_state)
        remove_feature = ranking[-1] if ranking else features[-1]
        features = [feature for feature in features if feature != remove_feature]
    result_df = pd.DataFrame(rows).sort_values("n_features")
    return result_df, choose_feature_subset(result_df, target_metric, prefer_fewer)


def run_forward_selection(pipeline, X_train, y_train, candidate_features, min_features=2, max_features=None, target_metric="AUC", prefer_fewer=True, cv_folds=3, random_state=42, progress_callback=None):
    max_features = min(max_features or len(candidate_features), len(candidate_features))
    selected = []
    remaining = list(candidate_features)
    rows = []
    total_steps = max_features - min_features + 1
    while remaining and len(selected) < max_features:
        best_feature = None
        best_metrics = None
        best_score = -np.inf
        next_step_idx = max(1, len(selected) + 1 - min_features + 1)
        for feature in remaining:
            trial = selected + [feature]
            metrics = cv_subset_score(
                pipeline,
                X_train,
                y_train,
                trial,
                target_metric,
                cv_folds,
                random_state,
                progress_callback=progress_callback,
                stage="Forward",
                step_idx=min(next_step_idx, total_steps),
                total_steps=total_steps,
                candidate_feature=feature,
            )
            if not metrics:
                continue
            score = metrics.get(target_metric, np.nan)
            if pd.isna(score):
                score = metrics.get("AUC", metrics.get("F1", -np.inf))
            if score > best_score:
                best_score = score
                best_feature = feature
                best_metrics = metrics
        if best_feature is None:
            break
        selected.append(best_feature)
        remaining.remove(best_feature)
        if len(selected) >= min_features:
            rows.append({"method": "Forward", "n_features": len(selected), "features": selected.copy(), **best_metrics})
            if progress_callback is not None:
                progress_callback({
                    "event": "step_complete",
                    "stage": "Forward",
                    "step_idx": len(selected) - min_features + 1,
                    "total_steps": total_steps,
                    "current_feature_count": len(selected),
                    "candidate_feature": best_feature,
                    "metrics": best_metrics,
                })
    result_df = pd.DataFrame(rows)
    return result_df, choose_feature_subset(result_df, target_metric, prefer_fewer)


def choose_feature_subset(result_df, target_metric="AUC", prefer_fewer=True):
    if result_df is None or result_df.empty:
        return None
    metric = target_metric if target_metric in result_df.columns else "AUC"
    tmp = result_df.dropna(subset=[metric]).copy()
    if tmp.empty:
        tmp = result_df.copy()
        metric = "F1" if "F1" in tmp.columns else tmp.select_dtypes(include=["number"]).columns[-1]
    best_value = tmp[metric].max()
    tolerance = 0.02 if metric in {"AUC", "Sen"} else 0.01
    near_best = tmp[tmp[metric] >= best_value - tolerance]
    if prefer_fewer and not near_best.empty:
        row = near_best.sort_values(["n_features", metric], ascending=[True, False]).iloc[0]
    else:
        row = tmp.sort_values([metric, "n_features"], ascending=[False, True]).iloc[0]
    return row.to_dict()


def summarize_feature_selection_results(rfe_best, forward_best, target_metric="AUC"):
    candidates = [item for item in [rfe_best, forward_best] if item]
    if not candidates:
        return None, "未能完成特征筛选。"
    metric = target_metric if target_metric in candidates[0] else "AUC"
    best_value = max([item.get(metric, np.nan) for item in candidates])
    near = [item for item in candidates if pd.notna(item.get(metric, np.nan)) and item.get(metric) >= best_value - 0.02]
    chosen = sorted(near or candidates, key=lambda x: (len(x.get("features", [])), -x.get(metric, 0)))[0]
    reason = f"在 {metric} 接近最优的结果中，优先选择特征数更少的 {chosen.get('method')} 子集。"
    return chosen, reason
