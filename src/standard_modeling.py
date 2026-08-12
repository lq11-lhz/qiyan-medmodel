import logging
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.metrics import evaluate_binary_classifier, metrics_to_row


logger = logging.getLogger(__name__)
SAFE_MODEL_FAILURE_MESSAGE = "模型训练失败，详细信息已记录。"
SAFE_CV_FAILURE_MESSAGE = "交叉验证失败，详细信息已记录。"


MODEL_ORDER = [
    "Logistic Regression",
    "Random Forest",
    "XGBoost",
    "LightGBM",
    "SVM",
    "ExtraTrees",
    "GradientBoosting",
    "AdaBoost",
    "Decision Tree",
    "KNN",
    "GaussianNB",
]


def optional_model_imports(random_state=42):
    models = {"XGBoost": None, "LightGBM": None}
    messages = []
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        )
    except Exception:
        logger.exception("Optional model dependency unavailable model_name=XGBoost")
        messages.append("XGBoost：未安装或不可用，训练时将自动跳过。")
    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
    except Exception:
        logger.exception("Optional model dependency unavailable model_name=LightGBM")
        messages.append("LightGBM：未安装或不可用，训练时将自动跳过。")
    return models, messages


def get_model_pool(random_state=42, include_optional=True):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=3000, class_weight="balanced", random_state=random_state),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=random_state),
        "XGBoost": None,
        "LightGBM": None,
        "SVM": SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=random_state),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=random_state),
        "GradientBoosting": GradientBoostingClassifier(random_state=random_state),
        "AdaBoost": AdaBoostClassifier(random_state=random_state),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=random_state),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "GaussianNB": GaussianNB(),
    }
    messages = []
    if include_optional:
        optional, messages = optional_model_imports(random_state)
        models.update(optional)
    models = {name: models[name] for name in MODEL_ORDER if name in models}
    return models, messages


def make_one_hot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def split_feature_types(X):
    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [col for col in X.columns if col not in numeric_features]
    return numeric_features, categorical_features


def build_preprocessor(X, scale_numeric=False):
    numeric_features, categorical_features = split_feature_types(X)
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    transformers = []
    if numeric_features:
        transformers.append(("num", Pipeline(numeric_steps), numeric_features))
    if categorical_features:
        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", make_one_hot_encoder()),
            ]),
            categorical_features,
        ))
    return ColumnTransformer(transformers=transformers, remainder="drop"), numeric_features, categorical_features


def build_model_pipeline(model_name, estimator, X):
    scale_numeric = model_name in {"Logistic Regression", "SVM", "KNN"}
    preprocessor, numeric_features, categorical_features = build_preprocessor(X, scale_numeric=scale_numeric)
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
    return pipeline, numeric_features, categorical_features


def prepare_binary_data(df, feature_cols, target_col):
    feature_cols = [col for col in list(dict.fromkeys(feature_cols or [])) if col in df.columns and col != target_col]
    if len(feature_cols) < 1:
        raise ValueError("没有可用于建模的候选特征。")
    data = df[feature_cols + [target_col]].dropna(subset=[target_col]).copy()
    if data[target_col].nunique(dropna=True) != 2:
        raise ValueError("标准医学建模当前仅支持二分类结局。")
    y = pd.Series(data[target_col]).astype(int)
    X = data[feature_cols]
    return X, y, feature_cols


def get_transformed_feature_names(pipeline, original_features):
    preprocessor = pipeline.named_steps.get("preprocessor")
    if preprocessor is None:
        return list(original_features)
    try:
        names = preprocessor.get_feature_names_out()
        clean = []
        for name in names:
            if "__" in name:
                clean.append(name.split("__", 1)[1])
            else:
                clean.append(name)
        return clean
    except Exception:
        return list(original_features)


def get_feature_importance(pipeline, X_reference, y_reference, original_features, top_n=None, random_state=42):
    model = pipeline.named_steps.get("model", pipeline)
    feature_names = get_transformed_feature_names(pipeline, original_features)
    values = None
    source = ""
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
        source = "feature_importances_"
    elif hasattr(model, "coef_"):
        coef = model.coef_
        if getattr(coef, "ndim", 1) > 1:
            coef = coef[0]
        values = np.abs(coef)
        source = "abs(coef_)"
    else:
        try:
            importance = permutation_importance(
                pipeline,
                X_reference,
                y_reference,
                n_repeats=5,
                random_state=random_state,
                scoring="roc_auc",
            )
            feature_names = list(original_features)
            values = importance.importances_mean
            source = "permutation_importance"
        except Exception:
            return pd.DataFrame()
    if values is None:
        return pd.DataFrame()
    n = min(len(feature_names), len(values))
    model_name = model.__class__.__name__
    df = pd.DataFrame({
        "feature": feature_names[:n],
        "importance": np.asarray(values)[:n],
        "abs_importance": np.abs(np.asarray(values)[:n]),
        "source": source,
        "source_model": model_name,
        "importance_method": source,
    })
    df = df.sort_values("abs_importance", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    return df.head(top_n) if top_n else df


CV_METRICS = ["acc", "sen", "spe", "auc", "f1", "precision", "ppv", "npv"]


def empty_cv_summary():
    summary = {}
    for metric in CV_METRICS:
        summary[f"cv_{metric}_mean"] = np.nan
        summary[f"cv_{metric}_std"] = np.nan
    summary["cv_fold_count"] = 0
    return summary


def run_stratified_kfold_cv(model_name, estimator, X_train, y_train, n_splits=5, random_state=42, positive_label=1, threshold=0.5):
    y_train = pd.Series(y_train).astype(int).reset_index(drop=True)
    X_train = X_train.reset_index(drop=True)
    minority_count = int(y_train.value_counts().min()) if y_train.nunique() == 2 else 0
    effective_splits = min(int(n_splits), minority_count)
    if effective_splits < 2:
        return empty_cv_summary(), pd.DataFrame([{
            "model": model_name,
            "fold": np.nan,
            "status": "skipped",
            "error": "训练集少数类样本不足，无法执行 Stratified K-fold CV。",
        }])

    cv = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=random_state)
    fold_rows = []
    for fold_idx, (train_idx, valid_idx) in enumerate(cv.split(X_train, y_train), start=1):
        X_fold_train = X_train.iloc[train_idx]
        y_fold_train = y_train.iloc[train_idx]
        X_fold_valid = X_train.iloc[valid_idx]
        y_fold_valid = y_train.iloc[valid_idx]
        try:
            fold_pipeline, _, _ = build_model_pipeline(model_name, clone(estimator), X_fold_train)
            fold_pipeline.fit(X_fold_train, y_fold_train)
            fold_eval = evaluate_binary_classifier(
                fold_pipeline,
                X_fold_valid,
                y_fold_valid,
                positive_label=positive_label,
                threshold=threshold,
                dataset_name=f"cv_fold_{fold_idx}",
            )
            fold_rows.append({
                "model": model_name,
                "model_name": model_name,
                "fold": fold_idx,
                "acc": fold_eval["ACC"],
                "sen": fold_eval["Sen"],
                "spe": fold_eval["Spe"],
                "auc": fold_eval["AUC"],
                "f1": fold_eval["F1"],
                "precision": fold_eval["Precision"],
                "ppv": fold_eval["PPV"],
                "npv": fold_eval["NPV"],
                "tn": fold_eval["TN"],
                "fp": fold_eval["FP"],
                "fn": fold_eval["FN"],
                "tp": fold_eval["TP"],
                "status": "ok",
                "error": SAFE_CV_FAILURE_MESSAGE if fold_eval.get("auc_error") else "",
            })
        except Exception:
            logger.exception(
                "Cross-validation fold failed model_name=%s fold=%s",
                model_name,
                fold_idx,
            )
            fold_rows.append({
                "model": model_name,
                "model_name": model_name,
                "fold": fold_idx,
                "status": "failed",
                "error": SAFE_CV_FAILURE_MESSAGE,
            })

    fold_df = pd.DataFrame(fold_rows)
    ok_df = fold_df[fold_df["status"] == "ok"].copy()
    summary = empty_cv_summary()
    if not ok_df.empty:
        for metric in CV_METRICS:
            summary[f"cv_{metric}_mean"] = pd.to_numeric(ok_df[metric], errors="coerce").mean()
            summary[f"cv_{metric}_std"] = pd.to_numeric(ok_df[metric], errors="coerce").std(ddof=0)
        summary["cv_fold_count"] = int(ok_df.shape[0])
    return summary, fold_df


def compare_models(
    df,
    feature_cols,
    target_col,
    model_names=None,
    test_size=0.2,
    random_state=42,
    stratify=True,
    threshold=0.5,
    validation_strategy="holdout",
    cv_folds=5,
):
    X, y, feature_cols = prepare_binary_data(df, feature_cols, target_col)
    stratify_y = y if stratify and y.nunique() == 2 and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_y,
    )
    pool, optional_messages = get_model_pool(random_state=random_state, include_optional=True)
    if model_names:
        pool = {name: model for name, model in pool.items() if name in model_names}
    rows = []
    trained_models = {}
    artifacts = {}
    failed_models = []
    cv_fold_result_dfs = []

    for model_name, estimator in pool.items():
        start = time.time()
        if estimator is None:
            package_name = "xgboost" if model_name == "XGBoost" else ("lightgbm" if model_name == "LightGBM" else model_name)
            failed_models.append({
                "model_name": model_name,
                "status": "skipped",
                "error": f"{model_name} 未训练：当前环境未安装 {package_name}。",
            })
            continue
        try:
            cv_summary = empty_cv_summary()
            if validation_strategy == "stratified_kfold":
                cv_summary, fold_df = run_stratified_kfold_cv(
                    model_name,
                    estimator,
                    X_train,
                    y_train,
                    n_splits=cv_folds,
                    random_state=random_state,
                    positive_label=1,
                    threshold=threshold,
                )
                cv_fold_result_dfs.append(fold_df)
            pipeline, numeric_features, categorical_features = build_model_pipeline(model_name, estimator, X_train)
            pipeline.fit(X_train, y_train)
            train_eval = evaluate_binary_classifier(pipeline, X_train, y_train, 1, threshold, "train")
            test_eval = evaluate_binary_classifier(pipeline, X_test, y_test, 1, threshold, "test")
            elapsed = time.time() - start
            row = {
                "model_name": model_name,
                "train_samples": len(X_train),
                "test_samples": len(X_test),
                "training_time_sec": elapsed,
                "numeric_features": len(numeric_features),
                "categorical_features": len(categorical_features),
            }
            row.update(metrics_to_row(train_eval, "train"))
            row.update(metrics_to_row(test_eval, "test"))
            row.update(cv_summary)
            auc_gap = train_eval["AUC"] - test_eval["AUC"] if pd.notna(train_eval["AUC"]) and pd.notna(test_eval["AUC"]) else np.nan
            acc_gap = train_eval["ACC"] - test_eval["ACC"]
            row.update({
                "model": model_name,
                "ACC": test_eval["ACC"],
                "Accuracy": test_eval["ACC"],
                "Sensitivity": test_eval["Sensitivity"],
                "Specificity": test_eval["Specificity"],
                "Precision": test_eval["Precision"],
                "F1": test_eval["F1"],
                "PPV": test_eval["PPV"],
                "NPV": test_eval["NPV"],
                "AUC": test_eval["AUC"],
                "ROC-AUC": test_eval["AUC"],
                "train_acc": train_eval["ACC"],
                "train_sen": train_eval["Sen"],
                "train_spe": train_eval["Spe"],
                "train_auc": train_eval["AUC"],
                "train_f1": train_eval["F1"],
                "test_acc": test_eval["ACC"],
                "test_sen": test_eval["Sen"],
                "test_spe": test_eval["Spe"],
                "test_auc": test_eval["AUC"],
                "test_f1": test_eval["F1"],
                "valid_auc": test_eval["AUC"],
                "eval_auc": test_eval["AUC"],
                "gap_AUC": auc_gap,
                "auc_gap": auc_gap,
                "train_test_auc_gap": auc_gap,
                "gap_ACC": acc_gap,
                "acc_gap": acc_gap,
                "validation_strategy": validation_strategy,
                "cv_folds": int(cv_folds) if validation_strategy == "stratified_kfold" else 0,
            })
            trained_models[model_name] = pipeline
            artifacts[model_name] = {
                "metrics": row,
                "train_eval": train_eval,
                "test_eval": test_eval,
                "train_result_df": train_eval["result_df"],
                "result_df": test_eval["result_df"],
                "confusion_matrix_df": test_eval["confusion_matrix_df"],
                "train_confusion_matrix_df": train_eval["confusion_matrix_df"],
                "feature_importance_df": get_feature_importance(pipeline, X_test, y_test, feature_cols, random_state=random_state),
            }
            rows.append(row)
        except Exception:
            logger.exception("Standard model training failed model_name=%s", model_name)
            failed_models.append({"model_name": model_name, "error": SAFE_MODEL_FAILURE_MESSAGE})

    metrics_df = pd.DataFrame(rows)
    cv_fold_results = pd.concat(cv_fold_result_dfs, ignore_index=True) if cv_fold_result_dfs else pd.DataFrame()
    return {
        "trained_models": trained_models,
        "model_metrics": metrics_df,
        "artifacts": artifacts,
        "failed_models": failed_models,
        "optional_messages": optional_messages,
        "cv_fold_results": cv_fold_results,
        "validation_strategy": validation_strategy,
        "cv_folds": int(cv_folds) if validation_strategy == "stratified_kfold" else 0,
        "split": {"X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test},
        "feature_columns": feature_cols,
    }


def evaluate_external_with_pipeline(model, external_df, feature_cols, target_col=None, positive_label=1, threshold=0.5):
    missing = [col for col in feature_cols if col not in external_df.columns]
    extra = [col for col in external_df.columns if col not in feature_cols and col != target_col]
    if missing:
        return {"ok": False, "missing_features": missing, "extra_columns": extra}
    X_external = external_df[feature_cols].copy()
    if target_col and target_col in external_df.columns:
        metrics = evaluate_binary_classifier(model, X_external, external_df[target_col], positive_label, threshold, "external")
        return {"ok": True, "metrics": metrics, "predictions": metrics["result_df"], "confusion_matrix_df": metrics["confusion_matrix_df"], "missing_features": [], "extra_columns": extra}
    predictions = pd.DataFrame({"prediction": model.predict(X_external)})
    score, _ = evaluate_score_only(model, X_external)
    if score is not None:
        predictions["prediction_probability"] = score
    return {"ok": True, "metrics": None, "predictions": predictions, "confusion_matrix_df": None, "missing_features": [], "extra_columns": extra}


def evaluate_score_only(model, X):
    from src.metrics import get_binary_score

    return get_binary_score(model, X, 1)
