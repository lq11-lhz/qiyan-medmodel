import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold
from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet,
    LogisticRegression
)
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
    RandomForestClassifier, GradientBoostingClassifier,
    ExtraTreesRegressor, ExtraTreesClassifier,
    AdaBoostRegressor, AdaBoostClassifier
)
from sklearn.svm import SVR, SVC
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif, f_regression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, average_precision_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix
)


logger = logging.getLogger(__name__)
SAFE_MODEL_FAILURE_MESSAGE = "模型训练失败，详细信息已记录。"


# 分类任务模型列表
CLASSIFICATION_MODELS = [
    "Logistic Regression",
    "Logistic Regression L1",
    "Logistic Regression ElasticNet",
    "Random Forest Classifier",
    "Extra Trees Classifier",
    "Gradient Boosting Classifier",
    "AdaBoost Classifier",
    "SVM Linear",
    "SVM RBF",
    "KNN Classifier",
    "Gaussian Naive Bayes",
    "Decision Tree Classifier"
]

# 回归任务模型列表
REGRESSION_MODELS = [
    "Linear Regression",
    "Ridge Regression",
    "Lasso Regression",
    "ElasticNet Regression",
    "Random Forest Regressor",
    "Extra Trees Regressor",
    "Gradient Boosting Regressor",
    "AdaBoost Regressor",
    "SVR Linear",
    "SVR RBF",
    "KNN Regressor",
    "Decision Tree Regressor"
]

# 需要标准化的模型
SCALER_REQUIRED_CLASSIFICATION = [
    "Logistic Regression",
    "Logistic Regression L1",
    "Logistic Regression ElasticNet",
    "SVM Linear",
    "SVM RBF",
    "KNN Classifier",
    "Gaussian Naive Bayes"
]

SCALER_REQUIRED_REGRESSION = [
    "Linear Regression",
    "Ridge Regression",
    "Lasso Regression",
    "ElasticNet Regression",
    "SVR Linear",
    "SVR RBF",
    "KNN Regressor"
]


def need_scaler(model_name, task_type):
    """
    判断是否需要标准化
    """
    if task_type == "分类":
        return model_name in SCALER_REQUIRED_CLASSIFICATION
    else:
        return model_name in SCALER_REQUIRED_REGRESSION


def get_model(model_name, task_type, random_state=42, speed_mode="快速模式"):
    """
    获取模型对象
    """
    if task_type == "分类":
        if model_name == "Logistic Regression":
            max_iter = 2000 if speed_mode == "快速模式" else 5000
            return LogisticRegression(max_iter=max_iter, class_weight="balanced", random_state=random_state)
        elif model_name == "Logistic Regression L1":
            max_iter = 2000 if speed_mode == "快速模式" else 5000
            return LogisticRegression(penalty="l1", solver="saga", max_iter=max_iter, 
                                      class_weight="balanced", random_state=random_state)
        elif model_name == "Logistic Regression ElasticNet":
            max_iter = 2000 if speed_mode == "快速模式" else 5000
            return LogisticRegression(penalty="elasticnet", solver="saga", max_iter=max_iter, 
                                      class_weight="balanced", l1_ratio=0.5, random_state=random_state)
        elif model_name == "Random Forest Classifier":
            n_estimators = 100 if speed_mode == "快速模式" else 300
            return RandomForestClassifier(n_estimators=n_estimators, n_jobs=-1, class_weight="balanced", random_state=random_state)
        elif model_name == "Extra Trees Classifier":
            n_estimators = 100 if speed_mode == "快速模式" else 300
            return ExtraTreesClassifier(n_estimators=n_estimators, n_jobs=-1, class_weight="balanced", random_state=random_state)
        elif model_name == "Gradient Boosting Classifier":
            return GradientBoostingClassifier(random_state=random_state)
        elif model_name == "AdaBoost Classifier":
            return AdaBoostClassifier(random_state=random_state)
        elif model_name == "SVM Linear":
            probability = False if speed_mode == "快速模式" else True
            return SVC(kernel="linear", probability=probability, class_weight="balanced", random_state=random_state)
        elif model_name == "SVM RBF":
            probability = False if speed_mode == "快速模式" else True
            return SVC(kernel="rbf", probability=probability, class_weight="balanced", random_state=random_state)
        elif model_name == "KNN Classifier":
            return KNeighborsClassifier(n_neighbors=5)
        elif model_name == "Gaussian Naive Bayes":
            return GaussianNB()
        elif model_name == "Decision Tree Classifier":
            return DecisionTreeClassifier(random_state=random_state)
        else:
            raise ValueError(f"不支持的分类模型: {model_name}")
    else:
        if model_name == "Linear Regression":
            return LinearRegression()
        elif model_name == "Ridge Regression":
            return Ridge(alpha=1.0, random_state=random_state)
        elif model_name == "Lasso Regression":
            max_iter = 3000 if speed_mode == "快速模式" else 5000
            return Lasso(alpha=0.01, max_iter=max_iter, random_state=random_state)
        elif model_name == "ElasticNet Regression":
            max_iter = 3000 if speed_mode == "快速模式" else 5000
            return ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=max_iter, random_state=random_state)
        elif model_name == "Random Forest Regressor":
            n_estimators = 100 if speed_mode == "快速模式" else 300
            return RandomForestRegressor(n_estimators=n_estimators, n_jobs=-1, random_state=random_state)
        elif model_name == "Extra Trees Regressor":
            n_estimators = 100 if speed_mode == "快速模式" else 300
            return ExtraTreesRegressor(n_estimators=n_estimators, n_jobs=-1, random_state=random_state)
        elif model_name == "Gradient Boosting Regressor":
            return GradientBoostingRegressor(random_state=random_state)
        elif model_name == "AdaBoost Regressor":
            return AdaBoostRegressor(random_state=random_state)
        elif model_name == "SVR Linear":
            return SVR(kernel="linear")
        elif model_name == "SVR RBF":
            return SVR(kernel="rbf")
        elif model_name == "KNN Regressor":
            return KNeighborsRegressor(n_neighbors=5)
        elif model_name == "Decision Tree Regressor":
            return DecisionTreeRegressor(random_state=random_state)
        else:
            raise ValueError(f"不支持的回归模型: {model_name}")


def get_feature_importance(model, feature_names, pipeline=None, model_name=None):
    """
    提取特征重要性
    """
    feature_importance_df = None
    
    # 处理 pipeline 中的特征筛选
    selected_features = feature_names
    if pipeline and 'selector' in pipeline.named_steps:
        selector = pipeline.named_steps['selector']
        if hasattr(selector, 'get_support'):
            mask = selector.get_support()
            selected_features = [name for name, included in zip(feature_names, mask) if included]
    
    # 获取模型
    actual_model = model
    if pipeline and hasattr(pipeline, 'named_steps') and 'model' in pipeline.named_steps:
        actual_model = pipeline.named_steps['model']
    
    # 提取特征重要性
    if hasattr(actual_model, "feature_importances_"):
        feature_importance_df = pd.DataFrame({
            "feature": selected_features,
            "importance": actual_model.feature_importances_
        }).sort_values("importance", ascending=False)
    elif hasattr(actual_model, "coef_"):
        coef = actual_model.coef_
        if len(coef.shape) > 1:
            coef = coef[0]
        feature_importance_df = pd.DataFrame({
            "feature": selected_features,
            "importance": np.abs(coef)
        }).sort_values("importance", ascending=False)

    if feature_importance_df is not None:
        feature_importance_df["source_model"] = model_name or actual_model.__class__.__name__
        feature_importance_df["rank"] = range(1, len(feature_importance_df) + 1)
    
    return feature_importance_df


def compute_feature_importance(model, model_name, feature_names):
    return get_feature_importance(model, feature_names, model, model_name)


def aggregate_feature_importance(feature_importance_dfs):
    valid_dfs = [df for df in feature_importance_dfs if df is not None and len(df) > 0]
    if not valid_dfs:
        return None
    merged = pd.concat(valid_dfs, ignore_index=True)
    agg = (
        merged.groupby("feature", as_index=False)["importance"]
        .mean()
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    agg["source_model"] = "average"
    agg["rank"] = range(1, len(agg) + 1)
    return agg


def binary_clinical_metrics_from_arrays(y_true, y_pred):
    y_true = pd.Series(y_true).astype(int).reset_index(drop=True)
    y_pred = pd.Series(y_pred).astype(int).reset_index(drop=True)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    sensitivity = tp / (tp + fn) if tp + fn else np.nan
    specificity = tn / (tn + fp) if tn + fp else np.nan
    ppv = tp / (tp + fp) if tp + fp else np.nan
    npv = tn / (tn + fn) if tn + fn else np.nan
    return {
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "PPV": ppv,
        "NPV": npv,
    }


def _predict_score_for_auc(model, X):
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if proba.ndim == 2 and proba.shape[1] > 1:
            return proba[:, 1], "y_proba"
    if hasattr(model, "decision_function"):
        return model.decision_function(X), "y_score"
    return None, None


def evaluate_classifier(model, X_train, y_train, X_test, y_test, positive_label=1, model_name=None):
    y_train = pd.Series(y_train).astype(int).reset_index(drop=True)
    y_test = pd.Series(y_test).astype(int).reset_index(drop=True)
    y_pred_train = pd.Series(model.predict(X_train)).astype(int).reset_index(drop=True)
    y_pred_test = pd.Series(model.predict(X_test)).astype(int).reset_index(drop=True)

    train_clinical = binary_clinical_metrics_from_arrays(y_train, y_pred_train)
    test_clinical = binary_clinical_metrics_from_arrays(y_test, y_pred_test)
    train_score, _ = _predict_score_for_auc(model, X_train)
    test_score, score_col = _predict_score_for_auc(model, X_test)

    train_auc = np.nan
    test_auc = np.nan
    test_auprc = np.nan
    if y_train.nunique() == 2 and train_score is not None:
        try:
            train_auc = roc_auc_score(y_train, train_score)
        except Exception:
            train_auc = np.nan
    if y_test.nunique() == 2 and test_score is not None:
        try:
            test_auc = roc_auc_score(y_test, test_score)
            test_auprc = average_precision_score(y_test, test_score)
        except Exception:
            test_auc = np.nan
            test_auprc = np.nan

    test_accuracy = accuracy_score(y_test, y_pred_test)
    test_precision = precision_score(y_test, y_pred_test, pos_label=positive_label, zero_division=0)
    test_recall = recall_score(y_test, y_pred_test, pos_label=positive_label, zero_division=0)
    test_f1 = f1_score(y_test, y_pred_test, pos_label=positive_label, zero_division=0)
    sensitivity = test_clinical.get("Sensitivity")
    specificity = test_clinical.get("Specificity")
    balanced_accuracy = (sensitivity + specificity) / 2 if pd.notna(sensitivity) and pd.notna(specificity) else np.nan
    auc_gap = train_auc - test_auc if pd.notna(train_auc) and pd.notna(test_auc) else np.nan

    if pd.isna(auc_gap):
        overfit_risk = "无法判断"
    elif auc_gap <= 0.05:
        overfit_risk = "低"
    elif auc_gap <= 0.10:
        overfit_risk = "中"
    else:
        overfit_risk = "高"

    metrics = {
        "model_name": model_name,
        "train_accuracy": accuracy_score(y_train, y_pred_train),
        "train_precision": precision_score(y_train, y_pred_train, pos_label=positive_label, zero_division=0),
        "train_recall": recall_score(y_train, y_pred_train, pos_label=positive_label, zero_division=0),
        "train_sensitivity": train_clinical.get("Sensitivity"),
        "train_specificity": train_clinical.get("Specificity"),
        "train_f1": f1_score(y_train, y_pred_train, pos_label=positive_label, zero_division=0),
        "train_balanced_accuracy": (
            (train_clinical.get("Sensitivity") + train_clinical.get("Specificity")) / 2
            if pd.notna(train_clinical.get("Sensitivity")) and pd.notna(train_clinical.get("Specificity"))
            else np.nan
        ),
        "test_accuracy": test_accuracy,
        "Accuracy": test_accuracy,
        "Precision": test_precision,
        "Recall": test_recall,
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "F1": test_f1,
        "F1-score": test_f1,
        "ROC-AUC": test_auc,
        "AUPRC": test_auprc,
        "Balanced Accuracy": balanced_accuracy,
        "train_auc": train_auc,
        "valid_auc": test_auc,
        "test_auc": test_auc,
        "auc_gap": auc_gap,
        "overfit_risk": overfit_risk,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "y_train_counts": y_train.value_counts().sort_index().to_dict(),
        "y_test_counts": y_test.value_counts().sort_index().to_dict(),
        "eval_y_true_len": len(y_test),
        "eval_y_pred_len": len(y_pred_test),
    }
    train_result_df = pd.DataFrame({"y_true": y_train, "y_pred": y_pred_train})
    if train_score is not None and score_col:
        train_result_df[score_col] = train_score
        if score_col == "y_proba":
            train_result_df["y_proba"] = train_score

    result_df = pd.DataFrame({"y_true": y_test, "y_pred": y_pred_test})
    if test_score is not None and score_col:
        result_df[score_col] = test_score
        if score_col == "y_proba":
            result_df["y_proba"] = test_score
    return metrics, result_df, train_result_df


def train_model(df, feature_cols, target_col, task_type, model_name, test_size=0.2, random_state=42, speed_mode="快速模式"):
    try:
        if target_col in (feature_cols or []):
            raise ValueError("目标变量出现在建模特征中，已阻止训练以避免 target leakage")
        feature_cols = [col for col in list(dict.fromkeys(feature_cols or [])) if col != target_col]
        df_clean = df[feature_cols + [target_col]].copy()
        df_clean = df_clean.dropna(subset=[target_col])
        
        if len(df_clean) < 2:
            raise ValueError("数据清洗后样本数量不足，无法进行训练")
        
        X = df_clean[feature_cols]
        y = df_clean[target_col]
        
        # 构建 Pipeline
        steps = [("imputer", SimpleImputer(strategy="median"))]
        
        # 添加标准化
        if need_scaler(model_name, task_type):
            steps.append(("scaler", StandardScaler()))
        
        # 添加模型
        model = get_model(model_name, task_type, random_state, speed_mode)
        steps.append(("model", model))
        
        pipeline = Pipeline(steps)
        
        # 分割数据
        if task_type == "分类":
            y = y.astype(int)
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state, stratify=y
            )
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state
            )
        
        # 训练模型
        pipeline.fit(X_train, y_train)

        # 计算指标
        if task_type == "分类":
            unique_classes = np.unique(y_test)
            is_binary = len(unique_classes) == 2
            if is_binary:
                metrics, result_df, train_result_df = evaluate_classifier(
                    pipeline,
                    X_train,
                    y_train,
                    X_test,
                    y_test,
                    positive_label=1,
                    model_name=model_name,
                )
                metrics["class_counts"] = y.value_counts().sort_index().to_dict()
                y_pred_for_cm = result_df["y_pred"]
            else:
                y_pred = pipeline.predict(X_test)
                metrics = {
                    "Accuracy": accuracy_score(y_test, y_pred),
                    "Precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
                    "Recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
                    "F1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
                    "ROC-AUC": np.nan,
                    "AUPRC": np.nan,
                    "train_samples": len(X_train),
                    "test_samples": len(X_test),
                    "class_counts": y.value_counts().sort_index().to_dict(),
                }
                result_df = pd.DataFrame({"y_true": pd.Series(y_test).reset_index(drop=True), "y_pred": pd.Series(y_pred).reset_index(drop=True)})
                train_result_df = None
                y_pred_for_cm = y_pred

            cm = confusion_matrix(y_test, y_pred_for_cm)
            confusion_matrix_df = pd.DataFrame(
                cm,
                index=[f"True_{c}" for c in unique_classes],
                columns=[f"Pred_{c}" for c in unique_classes]
            )
            
            feature_importance_df = get_feature_importance(pipeline, feature_cols, pipeline, model_name)
            
            return pipeline, metrics, result_df, train_result_df, feature_importance_df, confusion_matrix_df
        else:
            r2 = r2_score(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            
            metrics = {
                "R2": r2,
                "MAE": mae,
                "RMSE": rmse,
                "train_samples": len(X_train),
                "test_samples": len(X_test)
            }
            
            result_df = pd.DataFrame({
                "y_true": y_test,
                "y_pred": y_pred,
                "residual": y_test - y_pred
            })
            
            feature_importance_df = get_feature_importance(pipeline, feature_cols, pipeline, model_name)
            
            return pipeline, metrics, result_df, None, feature_importance_df, None
            
    except Exception as e:
        raise ValueError(f"训练模型时出错: {str(e)}")


def train_multiple_models(
    df,
    feature_cols,
    target_col,
    task_type,
    model_names,
    test_size=0.2,
    random_state=42,
    speed_mode="快速模式",
    progress_callback=None,
):
    if target_col in (feature_cols or []):
        raise ValueError("目标变量出现在建模特征中，已阻止训练以避免 target leakage。")
    feature_cols = [col for col in list(dict.fromkeys(feature_cols or [])) if col != target_col]
    if not feature_cols:
        raise ValueError("没有可用建模特征。")
    trained_models = {}
    rows = []
    importance_dfs = []
    artifacts = {}
    failed_models = []
    training_log = []

    for idx, model_name in enumerate(model_names, start=1):
        if progress_callback is not None:
            progress_callback(idx, len(model_names), f"正在训练模型 {idx}/{len(model_names)}：{model_name}")
        try:
            pipeline, metrics, result_df, train_result_df, feature_importance_df, confusion_matrix_df = train_model(
                df, feature_cols, target_col, task_type, model_name, test_size, random_state, speed_mode
            )
            trained_models[model_name] = pipeline
            row = {"model_name": model_name}
            for key, value in metrics.items():
                if isinstance(value, (int, float, np.number)) or value is None:
                    row[key] = value
            rows.append(row)
            if feature_importance_df is not None:
                importance_dfs.append(feature_importance_df)
            artifacts[model_name] = {
                "metrics": metrics,
                "result_df": result_df,
                "train_result_df": train_result_df,
                "feature_importance_df": feature_importance_df,
                "confusion_matrix_df": confusion_matrix_df,
            }
            training_log.append(f"成功: {model_name}")
        except Exception:
            logger.exception("Model training failed model_name=%s", model_name)
            failed_models.append({"model_name": model_name, "error": SAFE_MODEL_FAILURE_MESSAGE})
            training_log.append(f"失败: {model_name} - {SAFE_MODEL_FAILURE_MESSAGE}")

    metrics_df = pd.DataFrame(rows)
    score_col = "F1" if task_type == "分类" else "R2"
    if score_col in metrics_df.columns and len(metrics_df) > 0:
        best_model_name = metrics_df.sort_values(score_col, ascending=False).iloc[0]["model_name"]
    else:
        best_model_name = metrics_df.iloc[0]["model_name"] if len(metrics_df) > 0 else None

    return {
        "trained_models": trained_models,
        "model_metrics": metrics_df,
        "best_model_name": best_model_name,
        "best_model": trained_models.get(best_model_name),
        "best_artifacts": artifacts.get(best_model_name, {}),
        "feature_importance_df": aggregate_feature_importance(importance_dfs),
        "artifacts": artifacts,
        "failed_models": failed_models,
        "training_log": training_log,
    }


def retrain_with_topk_features(
    df,
    target_col,
    task_type,
    model_names,
    feature_importance_df,
    top_k,
    test_size=0.2,
    random_state=42,
    speed_mode="快速模式",
    progress_callback=None,
):
    if feature_importance_df is None or len(feature_importance_df) == 0:
        raise ValueError("尚未生成特征重要性排序，无法进行 TopK 二次训练。")
    top_features = feature_importance_df.sort_values("rank").head(top_k)["feature"].tolist()
    result = train_multiple_models(
        df, top_features, target_col, task_type, model_names, test_size, random_state, speed_mode, progress_callback
    )
    result["top_features"] = top_features
    result["top_k"] = len(top_features)
    return result


def compare_initial_and_topk_results(initial_metrics_df, retrain_metrics_df, task_type):
    if initial_metrics_df is None or retrain_metrics_df is None:
        return None
    metric = "F1" if task_type == "分类" else "R2"
    if metric not in initial_metrics_df.columns or metric not in retrain_metrics_df.columns:
        return None
    merged = initial_metrics_df[["model_name", metric]].merge(
        retrain_metrics_df[["model_name", metric]],
        on="model_name",
        how="inner",
        suffixes=("_initial", "_topk"),
    )
    merged["delta"] = merged[f"{metric}_topk"] - merged[f"{metric}_initial"]
    merged["是否提升"] = merged["delta"].apply(lambda x: "是" if x > 0 else "否")
    return merged


def validate_external_test_columns(test_df, feature_columns, target_column=None):
    missing_features = [col for col in feature_columns if col not in test_df.columns]
    extra_columns = [col for col in test_df.columns if col not in feature_columns and col != target_column]
    has_target = target_column in test_df.columns if target_column else False
    return missing_features, extra_columns, has_target


def align_external_test_data(test_df, feature_columns):
    return test_df[feature_columns].copy()


def evaluate_on_external_test(model, X_test, y_test, task_type):
    y_pred = model.predict(X_test)
    result = pd.DataFrame({"y_true": y_test, "y_pred": y_pred})
    y_proba = None
    y_score = None

    if task_type == "分类":
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)
        elif hasattr(model, "decision_function"):
            y_score = model.decision_function(X_test)
        unique_classes = np.unique(y_test)
        is_binary = len(unique_classes) == 2
        avg_strategy = "binary" if is_binary else "weighted"
        metrics = {
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, average=avg_strategy, zero_division=0),
            "Recall": recall_score(y_test, y_pred, average=avg_strategy, zero_division=0),
            "F1-score": f1_score(y_test, y_pred, average=avg_strategy, zero_division=0),
            "F1": f1_score(y_test, y_pred, average=avg_strategy, zero_division=0),
            "ROC-AUC": np.nan,
            "AUPRC": np.nan,
        }
        if is_binary:
            metrics.update(binary_clinical_metrics_from_arrays(y_test, y_pred))
            if pd.notna(metrics.get("Sensitivity")) and pd.notna(metrics.get("Specificity")):
                metrics["Balanced Accuracy"] = (metrics["Sensitivity"] + metrics["Specificity"]) / 2
            try:
                if y_proba is not None:
                    metrics["ROC-AUC"] = roc_auc_score(y_test, y_proba[:, 1])
                    metrics["AUPRC"] = average_precision_score(y_test, y_proba[:, 1])
                    result["y_proba"] = y_proba[:, 1]
                elif y_score is not None:
                    metrics["ROC-AUC"] = roc_auc_score(y_test, y_score)
                    metrics["AUPRC"] = average_precision_score(y_test, y_score)
                    result["y_score"] = y_score
            except Exception:
                pass
        cm = confusion_matrix(y_test, y_pred)
        cm_df = pd.DataFrame(cm, index=[f"True_{c}" for c in unique_classes], columns=[f"Pred_{c}" for c in unique_classes])
        return metrics, result, cm_df

    metrics = {
        "R2": r2_score(y_test, y_pred),
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
    }
    result["residual"] = y_test - y_pred
    return metrics, result, None


def predict_external_test(model, X_test):
    y_pred = model.predict(X_test)
    result = pd.DataFrame({"prediction": y_pred})
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_test)
            for idx in range(y_proba.shape[1]):
                result[f"prediction_probability_{idx}"] = y_proba[:, idx]
        except Exception:
            pass
    return result


def export_external_predictions(predictions_df, original_df=None):
    if original_df is None:
        return predictions_df
    return pd.concat([original_df.reset_index(drop=True), predictions_df.reset_index(drop=True)], axis=1)


def cross_validate_model(
    df,
    feature_cols,
    target_col,
    task_type,
    model_name,
    cv_folds=3,
    feature_selection_method="不筛选",
    top_k=20,
    random_state=42,
    speed_mode="快速模式",
    progress_callback=None
):
    try:
        df_clean = df[feature_cols + [target_col]].copy()
        df_clean = df_clean.dropna(subset=[target_col])
        
        if len(df_clean) < cv_folds:
            raise ValueError(f"样本数太少，当前有 {len(df_clean)} 个样本，需要至少 {cv_folds} 个样本进行 {cv_folds} 折交叉验证")
        
        X = df_clean[feature_cols]
        y = df_clean[target_col]
        
        n_features = len(feature_cols)
        if top_k > n_features:
            top_k = n_features
        
        # 构建 Pipeline
        steps = [("imputer", SimpleImputer(strategy="median"))]
        
        if need_scaler(model_name, task_type):
            steps.append(("scaler", StandardScaler()))
        
        if feature_selection_method == "方差过滤":
            steps.append(("selector", VarianceThreshold()))
        elif feature_selection_method == "单因素TopK":
            if task_type == "分类":
                steps.append(("selector", SelectKBest(score_func=f_classif, k=top_k)))
            else:
                steps.append(("selector", SelectKBest(score_func=f_regression, k=top_k)))
        
        model = get_model(model_name, task_type, random_state, speed_mode)
        steps.append(("model", model))
        pipeline = Pipeline(steps)
        
        if task_type == "分类":
            y = y.astype(int)
            kf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        else:
            kf = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        
        cv_results = []
        
        for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X, y if task_type == "分类" else None)):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)
            
            fold_result = {"fold": fold_idx + 1}
            
            if task_type == "分类":
                unique_classes_test = np.unique(y_test)
                is_binary = len(np.unique(y)) == 2
                avg_strategy = "binary" if is_binary else "weighted"
                
                fold_result["Accuracy"] = accuracy_score(y_test, y_pred)
                fold_result["Precision"] = precision_score(y_test, y_pred, average=avg_strategy, zero_division=0)
                fold_result["Recall"] = recall_score(y_test, y_pred, average=avg_strategy, zero_division=0)
                fold_result["F1-score"] = f1_score(y_test, y_pred, average=avg_strategy, zero_division=0)
                
                roc_auc = np.nan
                if is_binary and hasattr(pipeline.named_steps["model"], "predict_proba"):
                    try:
                        y_proba = pipeline.predict_proba(X_test)
                        roc_auc = roc_auc_score(y_test, y_proba[:, 1])
                    except:
                        pass
                elif is_binary and hasattr(pipeline.named_steps["model"], "decision_function"):
                    try:
                        y_score = pipeline.decision_function(X_test)
                        roc_auc = roc_auc_score(y_test, y_score)
                    except:
                        pass
                fold_result["ROC-AUC"] = roc_auc
            else:
                fold_result["R2"] = r2_score(y_test, y_pred)
                fold_result["MAE"] = mean_absolute_error(y_test, y_pred)
                fold_result["RMSE"] = np.sqrt(mean_squared_error(y_test, y_pred))
            
            cv_results.append(fold_result)
            
            if progress_callback is not None:
                progress_callback(
                    fold_idx + 1, 
                    cv_folds, 
                    f"正在进行第 {fold_idx + 1}/{cv_folds} 折交叉验证 ({model_name})..."
                )
        
        cv_result_df = pd.DataFrame(cv_results)
        
        cv_summary_data = []
        for col in cv_result_df.columns:
            if col == "fold":
                continue
            mean_val = cv_result_df[col].mean()
            std_val = cv_result_df[col].std()
            cv_summary_data.append({"metric": col, "mean": mean_val, "std": std_val})
        cv_summary_df = pd.DataFrame(cv_summary_data)
        
        return cv_result_df, cv_summary_df
        
    except Exception as e:
        raise ValueError(f"交叉验证时出错: {str(e)}")


def compare_models_cv(
    df,
    feature_cols,
    target_col,
    task_type,
    model_names,
    feature_selection_methods,
    top_k_list,
    cv_folds=3,
    scoring_metric="ROC-AUC",
    random_state=42,
    speed_mode="快速模式",
    progress_callback=None
):
    compare_results = []
    n_features = len(feature_cols)
    
    # 计算总任务数
    total_tasks = 0
    for model_name in model_names:
        for fs_method in feature_selection_methods:
            if fs_method in ["不筛选", "方差过滤"]:
                total_tasks += 1
            else:
                total_tasks += len(top_k_list)
    
    current_task = 0
    
    # 定义任务需要的列
    base_columns = ["model_name", "feature_selection_method", "top_k", "error"]
    classification_metric_columns = [
        "Accuracy_mean", "Accuracy_std",
        "Precision_mean", "Precision_std",
        "Recall_mean", "Recall_std",
        "F1-score_mean", "F1-score_std",
        "ROC-AUC_mean", "ROC-AUC_std"
    ]
    regression_metric_columns = [
        "R2_mean", "R2_std",
        "MAE_mean", "MAE_std",
        "RMSE_mean", "RMSE_std"
    ]
    
    for model_name in model_names:
        for fs_method in feature_selection_methods:
            if fs_method in ["不筛选", "方差过滤"]:
                current_task += 1
                
                # 默认初始化一个包含所有列的结果
                result = {
                    "model_name": model_name,
                    "feature_selection_method": fs_method,
                    "top_k": "不适用",
                    "error": None
                }
                
                # 添加任务特定的列，初始化为空
                if task_type == "分类":
                    for col in classification_metric_columns:
                        result[col] = np.nan
                else:
                    for col in regression_metric_columns:
                        result[col] = np.nan
                
                try:
                    cv_result_df, cv_summary_df = cross_validate_model(
                        df, feature_cols, target_col, task_type, model_name,
                        cv_folds, fs_method, 20, random_state, speed_mode
                    )
                    
                    # 更新指标
                    if task_type == "分类":
                        metrics_dict = cv_summary_df.set_index('metric')[['mean', 'std']].to_dict('index')
                        for metric in ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]:
                            if metric in metrics_dict:
                                result[f"{metric}_mean"] = metrics_dict[metric]["mean"]
                                result[f"{metric}_std"] = metrics_dict[metric]["std"]
                    else:
                        metrics_dict = cv_summary_df.set_index('metric')[['mean', 'std']].to_dict('index')
                        for metric in ["R2", "MAE", "RMSE"]:
                            if metric in metrics_dict:
                                result[f"{metric}_mean"] = metrics_dict[metric]["mean"]
                                result[f"{metric}_std"] = metrics_dict[metric]["std"]
                    
                except Exception as e:
                    result["error"] = str(e)
                
                compare_results.append(result)
                
                if progress_callback is not None:
                    progress_callback(
                        current_task,
                        total_tasks,
                        f"正在比较模型 {current_task}/{total_tasks}：{model_name} + {fs_method}"
                    )
                
            else:
                for top_k in top_k_list:
                    current_task += 1
                    actual_top_k = min(top_k, n_features)
                    
                    # 默认初始化一个包含所有列的结果
                    result = {
                        "model_name": model_name,
                        "feature_selection_method": fs_method,
                        "top_k": str(actual_top_k),
                        "error": None
                    }
                    
                    # 添加任务特定的列，初始化为空
                    if task_type == "分类":
                        for col in classification_metric_columns:
                            result[col] = np.nan
                    else:
                        for col in regression_metric_columns:
                            result[col] = np.nan
                    
                    try:
                        cv_result_df, cv_summary_df = cross_validate_model(
                            df, feature_cols, target_col, task_type, model_name,
                            cv_folds, fs_method, actual_top_k, random_state, speed_mode
                        )
                        
                        # 更新指标
                        if task_type == "分类":
                            metrics_dict = cv_summary_df.set_index('metric')[['mean', 'std']].to_dict('index')
                            for metric in ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]:
                                if metric in metrics_dict:
                                    result[f"{metric}_mean"] = metrics_dict[metric]["mean"]
                                    result[f"{metric}_std"] = metrics_dict[metric]["std"]
                        else:
                            metrics_dict = cv_summary_df.set_index('metric')[['mean', 'std']].to_dict('index')
                            for metric in ["R2", "MAE", "RMSE"]:
                                if metric in metrics_dict:
                                    result[f"{metric}_mean"] = metrics_dict[metric]["mean"]
                                    result[f"{metric}_std"] = metrics_dict[metric]["std"]
                        
                    except Exception as e:
                        result["error"] = str(e)
                    
                    compare_results.append(result)
                    
                    if progress_callback is not None:
                        progress_callback(
                            current_task,
                            total_tasks,
                            f"正在比较模型 {current_task}/{total_tasks}：{model_name} + {fs_method} + K={actual_top_k}"
                        )
    
    compare_result_df = pd.DataFrame(compare_results)
    
    # 确保所有必要的列都存在
    if "model_name" not in compare_result_df.columns:
        compare_result_df["model_name"] = "未知"
    if "feature_selection_method" not in compare_result_df.columns:
        compare_result_df["feature_selection_method"] = "不适用"
    if "top_k" not in compare_result_df.columns:
        compare_result_df["top_k"] = "不适用"
    if "error" not in compare_result_df.columns:
        compare_result_df["error"] = None
    
    # 统一处理 top_k 列为字符串类型
    compare_result_df["top_k"] = compare_result_df["top_k"].fillna("不适用").astype(str)
    
    valid_df = compare_result_df[compare_result_df["error"].isnull()].copy()
    
    if task_type == "分类":
        if scoring_metric == "ROC-AUC" and "ROC-AUC_mean" in valid_df.columns:
            valid_df = valid_df.sort_values("ROC-AUC_mean", ascending=False)
        elif scoring_metric == "F1-score" and "F1-score_mean" in valid_df.columns:
            valid_df = valid_df.sort_values("F1-score_mean", ascending=False)
        elif scoring_metric == "Accuracy" and "Accuracy_mean" in valid_df.columns:
            valid_df = valid_df.sort_values("Accuracy_mean", ascending=False)
    else:
        if scoring_metric in ["R2", "Accuracy", "F1-score", "ROC-AUC"]:
            if scoring_metric == "R2" and "R2_mean" in valid_df.columns:
                valid_df = valid_df.sort_values("R2_mean", ascending=False)
        elif scoring_metric in ["MAE", "RMSE"]:
            if scoring_metric == "MAE" and "MAE_mean" in valid_df.columns:
                valid_df = valid_df.sort_values("MAE_mean", ascending=True)
            elif scoring_metric == "RMSE" and "RMSE_mean" in valid_df.columns:
                valid_df = valid_df.sort_values("RMSE_mean", ascending=True)
    
    final_result = pd.concat([valid_df, compare_result_df[compare_result_df["error"].notnull()]]).reset_index(drop=True)
    
    # 再次确保 top_k 列是字符串
    final_result["top_k"] = final_result["top_k"].fillna("不适用").astype(str)
    
    return final_result
