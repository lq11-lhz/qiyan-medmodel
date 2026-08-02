from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)

from cloud_app import jobs as cloud_jobs
from services import error_service, job_service, model_service, report_service, storage_service
from services.training_modes import execute_training_mode
from src.medical_metrics import compute_binary_clinical_metrics
from src.modeling import (
    export_external_predictions,
)


logger = logging.getLogger(__name__)


class JobExecutionError(RuntimeError):
    """A job-level failure that was persisted as failed and may be isolated."""


def _json_default(value: Any) -> Any:
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    if isinstance(value, pd.Series):
        return value.tolist()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return str(value)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")


def _load_dataframe(path: str) -> pd.DataFrame:
    p = storage_service.resolve_storage_reference(path)
    if p.suffix.lower() in {".joblib", ".pkl", ".pickle"}:
        return joblib.load(p)
    if p.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(p)
    return pd.read_csv(p)


def _best_row(metrics_df: pd.DataFrame) -> dict[str, Any]:
    if metrics_df is None or metrics_df.empty:
        return {}
    candidates = ["ROC-AUC", "test_auc", "test_AUC", "AUC", "F1", "test_f1", "test_F1", "Accuracy", "test_ACC"]
    for col in candidates:
        if col in metrics_df.columns and metrics_df[col].notna().any():
            return metrics_df.sort_values(col, ascending=False).iloc[0].to_dict()
    return metrics_df.iloc[0].to_dict()


def _best_model_name(metrics_df: pd.DataFrame, fallback: str | None = None) -> str | None:
    row = _best_row(metrics_df)
    return row.get("model_name") or row.get("model") or fallback


def _df_to_csv(df: pd.DataFrame | None, path: Path) -> str | None:
    if df is None:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return storage_service.to_storage_uri(path)


def _artifact_metrics(artifact: dict[str, Any] | None) -> dict[str, Any]:
    if not artifact:
        return {}
    metrics = artifact.get("metrics") or {}
    return {k: v for k, v in metrics.items() if isinstance(k, str)}


def execute_training_job(job: dict[str, Any]) -> dict[str, Any]:
    config = job.get("config") or {}
    user_id = int(job["user_id"])
    job_id = job["job_id"]
    output_dir = storage_service.resolve_storage_reference(job["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    df = _load_dataframe(job["input_file_path"])
    data_hash = job_service.file_sha256(job["input_file_path"])

    feature_cols = list(config.get("feature_columns") or [])
    target_col = config.get("target_column")
    model_names = list(config.get("model_names") or [])
    mode = config.get("mode") or "quick_modeling"
    if not feature_cols or not target_col:
        raise ValueError("Training job requires feature_columns and target_column.")

    def progress(step: int, total: int, message: str) -> None:
        pct = 5 + int(step / max(total, 1) * 75)
        cloud_jobs.update_job_status(job_id, status="running", progress=pct, error_message=message[:500])

    cloud_jobs.update_job_status(job_id, status="running", progress=5)
    result = execute_training_mode(df, config, progress_callback=progress)
    metrics_df = result.get("model_metrics")
    best_name = result.get("best_model_name") or _best_model_name(metrics_df)
    training_log = list(result.get("training_log") or [])
    if metrics_df is None or metrics_df.empty or not result.get("trained_models"):
        raise ValueError("No trained model was produced.")

    feature_cols = list(result.get("selected_features") or feature_cols)
    best_model = result["trained_models"].get(best_name) if best_name else None
    best_artifact = (result.get("artifacts") or {}).get(best_name, result.get("best_artifacts") or {})
    metrics_csv = _df_to_csv(metrics_df, output_dir / "model_metrics.csv")
    feature_importance_df = best_artifact.get("feature_importance_df")
    if feature_importance_df is None:
        feature_importance_df = result.get("feature_importance_df")
    feature_importance_csv = _df_to_csv(feature_importance_df, output_dir / "feature_importance.csv")
    selection_outputs: dict[str, str | None] = {}
    for key, filename in {
        "topk_search_result_df": "topk_search_result.csv",
        "sparse_selection_df": "sparse_selection.csv",
        "cm_screening_df": "multiomics_screening.csv",
        "cm_feature_count_results": "multiomics_feature_count_results.csv",
    }.items():
        if isinstance(result.get(key), pd.DataFrame):
            selection_outputs[key] = _df_to_csv(result.get(key), output_dir / filename)
    feature_selection_result = result.get("feature_selection_result") or {}
    if isinstance(feature_selection_result.get("rfe"), pd.DataFrame):
        selection_outputs["rfe_result"] = _df_to_csv(feature_selection_result.get("rfe"), output_dir / "rfe_selection.csv")
    if isinstance(feature_selection_result.get("forward"), pd.DataFrame):
        selection_outputs["forward_result"] = _df_to_csv(feature_selection_result.get("forward"), output_dir / "forward_selection.csv")
    result_bundle_path = output_dir / "training_result.joblib"
    joblib.dump({"result": result, "config": config, "data_hash": data_hash, "training_log": training_log}, result_bundle_path)

    saved_model = None
    if config.get("auto_save_model", True) and best_model is not None:
        saved_model = model_service.save_trained_model(
            user_id=user_id,
            task_id=config.get("platform_task_id"),
            training_job_id=job_id,
            pipeline=best_model,
            model_name=best_name,
            model_type=best_name,
            feature_columns=feature_cols,
            target_column=target_col,
            positive_label=config.get("positive_label"),
            class_names=config.get("class_names") or [],
            label_mapping=config.get("label_mapping") or {},
            preprocessing_summary=config.get("preprocessing_summary") or {},
            train_metrics=_artifact_metrics(best_artifact) or _best_row(metrics_df),
            test_metrics=_best_row(metrics_df),
            original_filename=config.get("original_filename"),
            selected_sheet_name=config.get("selected_sheet_name"),
            task_name=config.get("task_name") or mode,
            note="Saved by asynchronous training job.",
            data_hash=data_hash,
            algorithm_name=best_name,
            hyperparameters=config.get("hyperparameters") or config,
            feature_selection_config=config.get("feature_selection_config") or {
                "feature_columns": feature_cols,
                "feature_count": len(feature_cols),
            },
            training_time_seconds=None,
            metrics_snapshot=_best_row(metrics_df),
        )

    summary = {
        "job_id": job_id,
        "task_type": "training",
        "mode": mode,
        "status": "success",
        "best_model_name": best_name,
        "model_count": len(result.get("trained_models") or {}),
        "failed_models": result.get("failed_models") or [],
        "feature_columns": feature_cols,
        "target_column": target_col,
        "data_hash": data_hash,
        "metrics_csv": metrics_csv,
        "feature_importance_csv": feature_importance_csv,
        "selection_outputs": selection_outputs,
        "final_feature_selection": result.get("final_feature_selection"),
        "final_selection_reason": result.get("final_selection_reason"),
        "advanced_feature_search": result.get("advanced_feature_search"),
        "topk_selection": result.get("topk_selection"),
        "result_bundle_path": storage_service.to_storage_uri(result_bundle_path),
        "saved_model": saved_model,
        "metrics": _best_row(metrics_df),
    }
    result_json_path = output_dir / "result.json"
    _write_json(result_json_path, summary)
    cloud_jobs.register_result_internal(
        job_id,
        result_json_path=storage_service.to_storage_uri(result_json_path),
        model_artifact_path=(saved_model or {}).get("model_artifact_path"),
    )
    return summary


def _prediction_scores(model, X: pd.DataFrame) -> np.ndarray | None:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if getattr(proba, "ndim", 1) == 2 and proba.shape[1] > 1:
            return proba[:, 1]
    if hasattr(model, "decision_function"):
        score = model.decision_function(X)
        return np.asarray(score)
    return None


def execute_external_validation_job(job: dict[str, Any]) -> dict[str, Any]:
    config = job.get("config") or {}
    output_dir = storage_service.resolve_storage_reference(job["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    model_id = config.get("model_id")
    if not model_id:
        raise ValueError("External validation job requires model_id.")
    model, metadata, row = model_service.load_model_bundle(
        model_id,
        user_id=int(job["user_id"]),
        is_admin=False,
    )
    feature_cols = list(metadata.get("feature_columns") or json.loads(row.get("feature_columns_json") or "[]"))
    external_df = _load_dataframe(job["input_file_path"])
    target_col = config.get("target_column") or metadata.get("target_column")
    missing = [col for col in feature_cols if col not in external_df.columns]
    extra = [col for col in external_df.columns if col not in feature_cols and col != target_col]
    if missing:
        raise ValueError("External validation data missing training features: " + ", ".join(missing))

    X_external = external_df[feature_cols].copy()
    y_pred = pd.Series(model.predict(X_external), name="prediction")
    y_score = _prediction_scores(model, X_external)
    pred_df = pd.DataFrame({"prediction": y_pred})
    if y_score is not None:
        pred_df["prediction_probability"] = y_score

    metrics: dict[str, Any] | None = None
    roc_csv = None
    has_target = bool(target_col and target_col in external_df.columns)
    if has_target:
        label_mapping = metadata.get("label_mapping") or {}
        reverse = {str(v): int(k) for k, v in label_mapping.items()} if label_mapping else {}
        raw_y = external_df[target_col]
        if reverse:
            unknown = sorted(set(raw_y.dropna().astype(str)) - set(reverse.keys()))
            if unknown:
                raise ValueError("External target contains labels unseen during training: " + ", ".join(unknown))
            y_true = raw_y.astype(str).map(reverse).astype(int)
        else:
            y_true = pd.Series(raw_y).astype(int)
        pred_df.insert(0, "y_true", y_true.reset_index(drop=True))
        pred_df["y_pred"] = y_pred.astype(int).reset_index(drop=True)
        clinical = compute_binary_clinical_metrics(pred_df["y_true"], pred_df["y_pred"], y_score)
        tn, fp, fn, tp = confusion_matrix(pred_df["y_true"], pred_df["y_pred"], labels=[0, 1]).ravel()
        metrics = {
            "AUC": roc_auc_score(pred_df["y_true"], y_score) if y_score is not None else None,
            "Accuracy": accuracy_score(pred_df["y_true"], pred_df["y_pred"]),
            "Sensitivity": tp / (tp + fn) if (tp + fn) else None,
            "Specificity": tn / (tn + fp) if (tn + fp) else None,
            "F1": f1_score(pred_df["y_true"], pred_df["y_pred"], zero_division=0),
            "Brier Score": brier_score_loss(pred_df["y_true"], y_score) if y_score is not None else None,
            **clinical,
        }
        if y_score is not None:
            fpr, tpr, thresholds = roc_curve(pred_df["y_true"], y_score)
            roc_df = pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thresholds})
            roc_csv = _df_to_csv(roc_df, output_dir / "roc_curve.csv")

    predictions_path = _df_to_csv(export_external_predictions(pred_df, external_df), output_dir / "external_predictions.csv")
    metrics_path = output_dir / "external_metrics.json"
    _write_json(metrics_path, metrics or {})
    report_path = output_dir / "external_validation_report.md"
    report_path.write_text(
        "\n".join(
            [
                "# External Validation Report",
                f"job_id: {job['job_id']}",
                f"model_id: {model_id}",
                f"features_checked: {len(feature_cols)}",
                f"extra_columns_ignored: {extra}",
                f"metrics: {json.dumps(metrics or {}, ensure_ascii=False, default=_json_default)}",
            ]
        ),
        encoding="utf-8",
    )
    summary = {
        "job_id": job["job_id"],
        "task_type": "external_validation",
        "model_id": model_id,
        "feature_columns": feature_cols,
        "feature_order_enforced": True,
        "missing_features": [],
        "extra_columns": extra,
        "target_column": target_col if has_target else None,
        "metrics": metrics,
        "predictions_path": predictions_path,
        "roc_curve_path": roc_csv,
        "metrics_path": storage_service.to_storage_uri(metrics_path),
        "report_path": storage_service.to_storage_uri(report_path),
    }
    result_json_path = output_dir / "result.json"
    _write_json(result_json_path, summary)
    cloud_jobs.register_result_internal(
        job["job_id"],
        result_json_path=storage_service.to_storage_uri(result_json_path),
        report_path=storage_service.to_storage_uri(report_path),
    )
    return summary


def execute_report_generation_job(job: dict[str, Any]) -> dict[str, Any]:
    cloud_jobs.update_job_status(job["job_id"], status="running", progress=20)
    payload = report_service.generate_full_report_for_job(job)
    result_json_path = storage_service.to_storage_uri(
        storage_service.resolve_storage_reference(job["output_dir"]) / "result.json"
    )
    cloud_jobs.register_result_internal(
        job["job_id"],
        result_json_path=result_json_path,
        report_path=payload.get("word_report_path"),
    )
    return payload


def execute_save_model_job(job: dict[str, Any]) -> dict[str, Any]:
    config = job.get("config") or {}
    training_job_id = config.get("training_job_id")
    if not training_job_id:
        raise ValueError("save_model job requires training_job_id.")
    training_job = cloud_jobs.get_job_internal(training_job_id)
    if not training_job or training_job.get("status") != "success":
        raise ValueError("Referenced training job is not successful or cannot be found.")
    if int(training_job["user_id"]) != int(job["user_id"]):
        raise ValueError("Referenced training job belongs to a different user.")
    result_json_path = training_job.get("result_json_path")
    if not result_json_path:
        raise ValueError("Referenced training job has no result_json_path.")
    training_summary = json.loads(
        storage_service.resolve_storage_reference(result_json_path).read_text(encoding="utf-8")
    )
    bundle_path = training_summary.get("result_bundle_path")
    if not bundle_path:
        raise ValueError("Referenced training job has no result bundle.")
    bundle = joblib.load(storage_service.resolve_storage_reference(bundle_path))
    result = bundle["result"]
    train_config = bundle.get("config") or {}
    model_name = config.get("model_name") or training_summary.get("best_model_name") or result.get("best_model_name")
    model = (result.get("trained_models") or {}).get(model_name)
    if model is None:
        raise ValueError(f"Model {model_name} not found in training job bundle.")
    artifact = (result.get("artifacts") or {}).get(model_name, result.get("best_artifacts") or {})
    saved_model = model_service.save_trained_model(
        user_id=int(job["user_id"]),
        task_id=train_config.get("platform_task_id"),
        training_job_id=training_job_id,
        pipeline=model,
        model_name=model_name,
        model_type=model_name,
        feature_columns=train_config.get("feature_columns") or training_summary.get("feature_columns") or [],
        target_column=train_config.get("target_column") or training_summary.get("target_column"),
        positive_label=train_config.get("positive_label"),
        class_names=train_config.get("class_names") or [],
        label_mapping=train_config.get("label_mapping") or {},
        preprocessing_summary=train_config.get("preprocessing_summary") or {},
        train_metrics=_artifact_metrics(artifact),
        test_metrics=training_summary.get("metrics") or {},
        original_filename=train_config.get("original_filename"),
        selected_sheet_name=train_config.get("selected_sheet_name"),
        task_name=train_config.get("task_name"),
        note="Saved by asynchronous save_model job.",
        data_hash=bundle.get("data_hash") or training_summary.get("data_hash"),
        algorithm_name=model_name,
        hyperparameters=train_config.get("hyperparameters") or train_config,
        feature_selection_config=train_config.get("feature_selection_config") or {},
        metrics_snapshot=training_summary.get("metrics") or {},
    )
    output_dir = storage_service.resolve_storage_reference(job["output_dir"])
    result_json_path = output_dir / "result.json"
    payload = {
        "job_id": job["job_id"],
        "task_type": "save_model",
        "training_job_id": training_job_id,
        "saved_model": saved_model,
    }
    _write_json(result_json_path, payload)
    cloud_jobs.register_result_internal(
        job["job_id"],
        result_json_path=storage_service.to_storage_uri(result_json_path),
        model_artifact_path=saved_model.get("model_artifact_path"),
    )
    return payload


def execute_job(job: dict[str, Any]) -> dict[str, Any]:
    try:
        if job.get("status") == "success":
            return {"job_id": job["job_id"], "status": "success", "skipped": True}
        if job["task_type"] == "training":
            return execute_training_job(job)
        if job["task_type"] == "external_validation":
            return execute_external_validation_job(job)
        if job["task_type"] == "report_generation":
            return execute_report_generation_job(job)
        if job["task_type"] == "save_model":
            return execute_save_model_job(job)
        raise ValueError(f"Unsupported job type: {job['task_type']}")
    except Exception as exc:
        error_id = error_service.new_error_id()
        stage = error_service.job_error_stage(job.get("task_type"))
        workflow_run_id = (job.get("config") or {}).get("workflow_run_id")
        error_service.log_exception(
            logger,
            error_id=error_id,
            job_id=job.get("job_id"),
            workflow_run_id=workflow_run_id,
            stage=stage,
        )
        safe_message = error_service.safe_error_message(
            scenario="async_job", error_id=error_id
        )
        error_context = error_service.safe_error_context(
            error_id=error_id,
            error_type=error_service.classify_exception(exc),
            stage=stage,
            job_id=job.get("job_id"),
        )
        try:
            output_dir = storage_service.resolve_storage_reference(
                job["output_dir"], must_exist=False
            )
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "error.txt").write_text(safe_message, encoding="utf-8")
            (output_dir / "error_context.json").write_text(
                json.dumps(error_context, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception:
            error_service.log_exception(
                logger,
                error_id=error_id,
                job_id=job.get("job_id"),
                workflow_run_id=workflow_run_id,
                stage="error_persistence",
            )
        cloud_jobs.update_job_status(
            job["job_id"],
            status="failed",
            progress=100,
            error_message=safe_message,
        )
        raise JobExecutionError(
            f"Job {job.get('job_id')} failed ({error_id})"
        ) from exc
