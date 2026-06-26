from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import train_test_split

from src.feature_selection import (
    run_forward_selection,
    run_rfe_selection,
    summarize_feature_selection_results,
)
from src.metrics import evaluate_binary_classifier, metrics_to_row
from src.modeling import train_multiple_models
from src.standard_modeling import (
    build_model_pipeline,
    compare_models as compare_standard_models,
    get_model_pool,
)


STANDARD_MODES = {"standard", "standard_modeling", "model_comparison"}
QUICK_MODES = {"quick", "quick_modeling", "training", "normal_training"}


def normalize_mode(mode: str | None) -> str:
    return (mode or "quick_modeling").strip()


def resolve_cv_folds(config: dict[str, Any], default: int = 5) -> int:
    raw = config.get("cv_folds") or config.get("cv") or config.get("n_splits") or default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        value = default
    if value < 2:
        value = default
    return value


def _ranked_features(feature_importance: pd.DataFrame | list[dict[str, Any]] | None, fallback: list[str]) -> list[str]:
    if isinstance(feature_importance, list):
        feature_importance = pd.DataFrame(feature_importance)
    if isinstance(feature_importance, pd.DataFrame) and not feature_importance.empty and "feature" in feature_importance.columns:
        df = feature_importance.copy()
        if "rank" in df.columns:
            return df.sort_values("rank")["feature"].astype(str).drop_duplicates().tolist()
        score_col = "abs_importance" if "abs_importance" in df.columns else ("importance" if "importance" in df.columns else None)
        if score_col:
            return df.sort_values(score_col, ascending=False)["feature"].astype(str).drop_duplicates().tolist()
    return list(dict.fromkeys(fallback))


def _best_model_name(metrics_df: pd.DataFrame, fallback: str | None = None) -> str | None:
    if metrics_df is None or metrics_df.empty:
        return fallback
    for col in ["ROC-AUC", "test_auc", "AUC", "F1", "Accuracy"]:
        if col in metrics_df.columns and metrics_df[col].notna().any():
            return metrics_df.sort_values(col, ascending=False).iloc[0].get("model_name") or fallback
    return metrics_df.iloc[0].get("model_name") or fallback


def run_base_training(df: pd.DataFrame, config: dict[str, Any], progress_callback=None) -> dict[str, Any]:
    mode = normalize_mode(config.get("mode"))
    feature_cols = list(config.get("feature_columns") or [])
    target_col = config.get("target_column")
    model_names = list(config.get("model_names") or [])
    cv_folds = resolve_cv_folds(config)
    if not model_names:
        model_names = ["Random Forest"] if mode in STANDARD_MODES else ["Random Forest Classifier"]
    if mode in STANDARD_MODES:
        return compare_standard_models(
            df,
            feature_cols,
            target_col,
            model_names=model_names,
            test_size=float(config.get("test_size", 0.2)),
            random_state=int(config.get("random_state", 42)),
            stratify=bool(config.get("stratify", True)),
            validation_strategy=config.get("validation_strategy", "stratified_kfold"),
            cv_folds=cv_folds,
        )
    return train_multiple_models(
        df,
        feature_cols,
        target_col,
        config.get("model_task_type") or config.get("task_type_label") or "分类",
        model_names,
        test_size=float(config.get("test_size", 0.2)),
        speed_mode=config.get("speed_mode", "快速模式"),
        progress_callback=progress_callback,
    )


def run_topk_retrain(df: pd.DataFrame, config: dict[str, Any], progress_callback=None) -> dict[str, Any]:
    ranked = _ranked_features(config.get("feature_importance_records"), list(config.get("feature_columns") or []))
    top_k = int(config.get("top_k") or config.get("topk_value") or min(10, len(ranked)))
    selected = [f for f in ranked[:top_k] if f in df.columns]
    if not selected:
        raise ValueError("TopK retrain requires non-empty ranked features.")
    payload = dict(config)
    payload["feature_columns"] = selected
    payload["mode"] = "quick_modeling"
    payload["cv_folds"] = resolve_cv_folds(config)
    result = run_base_training(df, payload, progress_callback=progress_callback)
    result["topk_selection"] = {"top_k": top_k, "features": selected}
    result["selected_features"] = selected
    return result


def run_advanced_feature_search(df: pd.DataFrame, config: dict[str, Any], progress_callback=None) -> dict[str, Any]:
    ranked = _ranked_features(config.get("feature_importance_records"), list(config.get("feature_columns") or []))
    cv_folds = resolve_cv_folds(config)
    candidates = sorted({int(x) for x in (config.get("topk_candidates") or []) if int(x) > 0})
    if not candidates:
        candidates = [min(k, len(ranked)) for k in [3, 5, 10, 20, len(ranked)] if k <= len(ranked)]
    if not candidates:
        raise ValueError("Advanced feature search requires topk_candidates or feature_columns.")
    rows = []
    best_result = None
    best_score = -np.inf
    best_features: list[str] = []
    for idx, k in enumerate(candidates, start=1):
        if progress_callback:
            progress_callback(idx, len(candidates), f"TopK search k={k}")
        features = [f for f in ranked[: min(k, len(ranked))] if f in df.columns]
        if not features:
            continue
        payload = dict(config)
        payload["feature_columns"] = features
        payload["mode"] = "quick_modeling"
        payload["cv_folds"] = cv_folds
        result = run_base_training(df, payload)
        metrics_df = result.get("model_metrics")
        if metrics_df is None or metrics_df.empty:
            continue
        for _, row in metrics_df.iterrows():
            item = row.to_dict()
            item.update({"top_k": k, "n_features": len(features), "features": features})
            rows.append(item)
        model_name = _best_model_name(metrics_df)
        score_row = metrics_df[metrics_df["model_name"] == model_name].iloc[0] if model_name in metrics_df.get("model_name", pd.Series(dtype=str)).values else metrics_df.iloc[0]
        score = score_row.get("ROC-AUC", score_row.get("AUC", score_row.get("F1", -np.inf)))
        if pd.notna(score) and float(score) > best_score:
            best_score = float(score)
            best_result = result
            best_features = features
    if best_result is None:
        raise ValueError("Advanced feature search did not produce a trained model.")
    result_df = pd.DataFrame(rows)
    best_result["topk_search_result_df"] = result_df
    best_result["advanced_feature_search"] = {
        "candidate_topk": candidates,
        "best_features": best_features,
        "best_feature_count": len(best_features),
        "best_score": best_score,
    }
    best_result["selected_features"] = best_features
    return best_result


def run_rfe_forward_selection(df: pd.DataFrame, config: dict[str, Any], progress_callback=None) -> dict[str, Any]:
    feature_cols = [f for f in list(config.get("feature_columns") or []) if f in df.columns]
    target_col = config.get("target_column")
    model_name = (config.get("model_names") or [None])[0] or config.get("best_model_name") or "Random Forest"
    random_state = int(config.get("random_state", 42))
    test_size = float(config.get("test_size", 0.2))
    min_features = int(config.get("min_features", 2))
    max_features = int(config.get("max_features") or len(feature_cols))
    target_metric = config.get("target_metric", "AUC")
    prefer_fewer = bool(config.get("prefer_fewer", True))
    cv_folds = resolve_cv_folds(config)
    data = df[feature_cols + [target_col]].dropna(subset=[target_col]).copy()
    y = pd.Series(data[target_col]).astype(int)
    X = data[feature_cols]
    stratify = y if y.nunique() == 2 and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=stratify)
    pool, _ = get_model_pool(random_state=random_state, include_optional=True)
    estimator = pool.get(model_name)
    if estimator is None:
        estimator = pool.get("Random Forest")
    if estimator is None:
        raise ValueError(f"Model {model_name} is unavailable for feature selection.")
    pipeline, _, _ = build_model_pipeline(model_name, estimator, X_train[feature_cols])
    rfe_df, rfe_best = run_rfe_selection(
        pipeline,
        X_train,
        y_train,
        feature_cols,
        min_features=min_features,
        max_features=max_features,
        target_metric=target_metric,
        prefer_fewer=prefer_fewer,
        cv_folds=cv_folds,
        random_state=random_state,
    )
    forward_df, forward_best = run_forward_selection(
        pipeline,
        X_train,
        y_train,
        feature_cols,
        min_features=min_features,
        max_features=max_features,
        target_metric=target_metric,
        prefer_fewer=prefer_fewer,
        cv_folds=cv_folds,
        random_state=random_state,
    )
    chosen, reason = summarize_feature_selection_results(rfe_best, forward_best, target_metric)
    final_features = list((chosen or {}).get("features") or feature_cols)
    final_payload = dict(config)
    final_payload["feature_columns"] = final_features
    final_payload["mode"] = "standard_modeling"
    final_payload["model_names"] = [model_name]
    final_payload["cv_folds"] = cv_folds
    result = run_base_training(df, final_payload, progress_callback=progress_callback)
    result["feature_selection_result"] = {"rfe": rfe_df, "forward": forward_df, "rfe_best": rfe_best, "forward_best": forward_best}
    result["final_feature_selection"] = chosen
    result["final_selection_reason"] = reason
    result["selected_features"] = final_features
    return result


def _sparse_logistic_selection(df: pd.DataFrame, feature_cols: list[str], target_col: str, penalty: str, l1_ratio: float | None, cv_folds: int = 5) -> pd.DataFrame:
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(df[feature_cols].median(numeric_only=True))
    X = X.fillna(0)
    y = pd.Series(df[target_col]).astype(int)
    solver = "saga"
    model = LogisticRegressionCV(
        Cs=10,
        cv=min(cv_folds, max(2, int(y.value_counts().min()))),
        penalty=penalty,
        solver=solver,
        l1_ratios=[l1_ratio] if penalty == "elasticnet" else None,
        scoring="roc_auc",
        max_iter=5000,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(X, y)
    coef = model.coef_[0]
    out = pd.DataFrame({"feature": feature_cols, "coefficient": coef, "importance": np.abs(coef)})
    out = out[out["importance"] > 1e-8].sort_values("importance", ascending=False).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    out["source_model"] = "ElasticNet Logistic" if penalty == "elasticnet" else "LASSO Logistic"
    return out


def run_sparse_selection(df: pd.DataFrame, config: dict[str, Any], progress_callback=None) -> dict[str, Any]:
    feature_cols = [f for f in list(config.get("feature_columns") or []) if f in df.columns]
    target_col = config.get("target_column")
    tables = []
    mode = normalize_mode(config.get("mode"))
    cv_folds = resolve_cv_folds(config)
    if mode in {"lasso_selection", "advanced_feature_search"} or config.get("use_lasso", True):
        tables.append(_sparse_logistic_selection(df, feature_cols, target_col, "l1", None, cv_folds=cv_folds))
    if mode == "elasticnet_selection" or config.get("use_elasticnet", True):
        tables.append(_sparse_logistic_selection(df, feature_cols, target_col, "elasticnet", float(config.get("l1_ratio", 0.5)), cv_folds=cv_folds))
    selected_df = pd.concat([x for x in tables if x is not None and not x.empty], ignore_index=True) if tables else pd.DataFrame()
    if selected_df.empty:
        raise ValueError("LASSO / ElasticNet did not select any non-zero feature.")
    selected_df = selected_df.sort_values("importance", ascending=False).drop_duplicates("feature").reset_index(drop=True)
    max_features = int(config.get("max_selected_features", 50))
    selected_features = selected_df["feature"].head(max_features).tolist()
    payload = dict(config)
    payload["feature_columns"] = selected_features
    payload["mode"] = "quick_modeling"
    payload["cv_folds"] = cv_folds
    result = run_base_training(df, payload, progress_callback=progress_callback)
    result["sparse_selection_df"] = selected_df
    result["selected_features"] = selected_features
    return result


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranks = rankdata(p, method="ordinal")
    adjusted = p * n / ranks
    adjusted_ordered = np.minimum.accumulate(adjusted[order][::-1])[::-1]
    out = np.empty_like(adjusted_ordered)
    out[order] = np.clip(adjusted_ordered, 0, 1)
    return out


def run_multiomics_joint(df: pd.DataFrame, config: dict[str, Any], progress_callback=None) -> dict[str, Any]:
    target_col = config.get("target_column")
    fixed = [f for f in list(config.get("fixed_features") or []) if f in df.columns and f != target_col]
    omics = [f for f in list(config.get("omics_features") or config.get("feature_columns") or []) if f in df.columns and f not in fixed and f != target_col]
    if config.get("screen_omics", True) and omics:
        y = pd.Series(df[target_col]).astype(int)
        scores, p_values = f_classif(df[omics].apply(pd.to_numeric, errors="coerce").fillna(0), y)
        screen_df = pd.DataFrame({"feature": omics, "univariate_score": scores, "p_value": p_values, "fdr": benjamini_hochberg(p_values)})
        rf = RandomForestClassifier(n_estimators=300, random_state=int(config.get("random_state", 42)), class_weight="balanced", n_jobs=-1)
        rf.fit(df[omics].apply(pd.to_numeric, errors="coerce").fillna(0), y)
        rf_df = pd.DataFrame({"feature": omics, "rf_importance": rf.feature_importances_})
        screen_df = screen_df.merge(rf_df, on="feature", how="left")
        selected_omics = screen_df.sort_values(["rf_importance", "univariate_score"], ascending=False)["feature"].head(int(config.get("omics_top_n", 30))).tolist()
    else:
        screen_df = pd.DataFrame()
        selected_omics = omics
    feature_count_range = config.get("feature_count_range")
    if feature_count_range:
        rows = []
        best_result = None
        best_score = -np.inf
        best_features = []
        for total_k in range(int(feature_count_range[0]), int(feature_count_range[1]) + 1):
            omics_k = max(total_k - len(fixed), 0)
            features = list(dict.fromkeys(fixed + selected_omics[:omics_k]))
            payload = dict(config)
            payload["feature_columns"] = features
            payload["mode"] = "quick_modeling"
            result = run_base_training(df, payload)
            metrics_df = result.get("model_metrics")
            if metrics_df is not None and not metrics_df.empty:
                tmp = metrics_df.copy()
                tmp["total_feature_count"] = total_k
                tmp["features"] = [features] * len(tmp)
                rows.append(tmp)
                score = tmp["ROC-AUC"].max() if "ROC-AUC" in tmp else tmp.select_dtypes(include=["number"]).max().max()
                if pd.notna(score) and float(score) > best_score:
                    best_score = float(score)
                    best_result = result
                    best_features = features
        if best_result is None:
            raise ValueError("Multiomics feature count search did not train any model.")
        best_result["cm_feature_count_results"] = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
        best_result["cm_screening_df"] = screen_df
        best_result["selected_features"] = best_features
        return best_result
    features = list(dict.fromkeys(fixed + selected_omics))
    payload = dict(config)
    payload["feature_columns"] = features
    payload["mode"] = "quick_modeling"
    result = run_base_training(df, payload, progress_callback=progress_callback)
    result["cm_screening_df"] = screen_df
    result["selected_features"] = features
    return result


def execute_training_mode(df: pd.DataFrame, config: dict[str, Any], progress_callback=None) -> dict[str, Any]:
    mode = normalize_mode(config.get("mode"))
    if mode in STANDARD_MODES or mode in QUICK_MODES:
        return run_base_training(df, config, progress_callback=progress_callback)
    if mode == "topk_retrain":
        return run_topk_retrain(df, config, progress_callback=progress_callback)
    if mode in {"advanced_feature_search", "topk_search"}:
        return run_advanced_feature_search(df, config, progress_callback=progress_callback)
    if mode in {"rfe_selection", "forward_selection", "rfe_forward_selection"}:
        return run_rfe_forward_selection(df, config, progress_callback=progress_callback)
    if mode in {"lasso_selection", "elasticnet_selection"}:
        return run_sparse_selection(df, config, progress_callback=progress_callback)
    if mode == "multiomics_joint":
        return run_multiomics_joint(df, config, progress_callback=progress_callback)
    return run_base_training(df, config, progress_callback=progress_callback)
