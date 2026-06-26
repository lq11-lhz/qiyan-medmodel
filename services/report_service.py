from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from services import job_service, storage_service
from src.export_utils import export_results_to_excel, generate_word_report


REPORT_TITLE = "启研智模｜QiYan MedModel 医学数据智能建模分析报告"
LOGO_PATH = Path("assets/brand/qiyan_mascot_cat.png")


def ensure_docx_available() -> None:
    try:
        import docx  # noqa: F401
    except ImportError as exc:
        raise ImportError("缺少 python-docx，请安装依赖") from exc


def _read_json(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def _read_csv(path: str | Path | None) -> pd.DataFrame | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    return pd.read_csv(p)


def _load_training_payload(training_job: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    summary = _read_json(training_job.get("result_json_path"))
    bundle_path = summary.get("result_bundle_path")
    if not bundle_path or not Path(bundle_path).exists():
        raise ValueError("Training job result bundle is missing; cannot generate full report.")
    bundle = joblib.load(bundle_path)
    return summary, bundle


def _load_external_payload(external_job_id: str | None) -> tuple[dict[str, Any], pd.DataFrame | None]:
    if not external_job_id:
        return {}, None
    external_job = job_service.get_job(external_job_id)
    if not external_job or external_job.get("status") != "success":
        return {}, None
    summary = _read_json(external_job.get("result_json_path"))
    predictions = _read_csv(summary.get("predictions_path"))
    return summary, predictions


def generate_full_report_for_job(report_job: dict[str, Any]) -> dict[str, Any]:
    ensure_docx_available()
    config = report_job.get("config") or {}
    training_job_id = config.get("training_job_id")
    if not training_job_id and config.get("source_result_json_path"):
        source = _read_json(config.get("source_result_json_path"))
        training_job_id = source.get("job_id")
    if not training_job_id:
        raise ValueError("report_generation job requires training_job_id or source_result_json_path.")

    training_job = job_service.get_job(training_job_id)
    if not training_job or training_job.get("status") != "success":
        raise ValueError("Referenced training job is not successful or cannot be found.")

    training_summary, bundle = _load_training_payload(training_job)
    result = bundle.get("result") or {}
    train_config = bundle.get("config") or {}
    artifacts = result.get("artifacts") or {}
    best_model_name = config.get("best_model_name") or training_summary.get("best_model_name") or result.get("best_model_name")
    best_artifact = artifacts.get(best_model_name, result.get("best_artifacts") or {})
    metrics_df = result.get("model_metrics")
    feature_importance_df = best_artifact.get("feature_importance_df")
    if feature_importance_df is None:
        feature_importance_df = result.get("feature_importance_df")
    external_summary, external_predictions_df = _load_external_payload(config.get("external_validation_job_id"))
    external_metrics = external_summary.get("metrics") if external_summary else None

    output_dir = Path(report_job["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    word_path = output_dir / "QiYan_MedModel_Report.docx"
    excel_path = output_dir / "QiYan_MedModel_Results.xlsx"

    dataset_info = config.get("dataset_info") or {
        "filename": train_config.get("original_filename"),
        "sheet_name": train_config.get("selected_sheet_name"),
        "sample_count": None,
        "feature_count": len(train_config.get("feature_columns") or training_summary.get("feature_columns") or []),
        "target": train_config.get("target_column") or training_summary.get("target_column"),
    }
    task_info = config.get("task_info") or {
        "task_type": train_config.get("model_task_type") or train_config.get("mode") or training_summary.get("mode"),
    }
    selected_models = train_config.get("model_names") or []
    feature_columns = train_config.get("feature_columns") or training_summary.get("feature_columns") or []
    metrics = best_artifact.get("metrics") or training_summary.get("metrics") or {}

    word_kwargs = {
        "dataset_info": dataset_info,
        "task_info": task_info,
        "metrics": metrics,
        "cv_summary_df": result.get("cv_summary_df"),
        "compare_result_df": result.get("compare_result_df"),
        "best_model_info": {"model_name": best_model_name, **(training_summary.get("metrics") or {})},
        "feature_importance_df": feature_importance_df,
        "initial_model_metrics_df": metrics_df,
        "external_metrics": external_metrics,
        "external_predictions_df": external_predictions_df,
        "preprocessing_used_for_training": bool(train_config.get("preprocessing_summary")),
        "model_config": train_config,
        "training_log": bundle.get("training_log"),
        "selected_models": selected_models,
        "feature_columns": feature_columns,
        "target_column": train_config.get("target_column") or training_summary.get("target_column"),
        "final_feature_columns": feature_columns,
        "final_model_name": best_model_name,
        "report_title": REPORT_TITLE,
        "logo_path": str(LOGO_PATH) if LOGO_PATH.exists() else None,
    }
    word_sig = inspect.signature(generate_word_report)
    safe_word_kwargs = {k: v for k, v in word_kwargs.items() if k in word_sig.parameters}
    generate_word_report(str(word_path), **safe_word_kwargs)

    excel_kwargs = {
        "metrics": metrics,
        "result_df": best_artifact.get("result_df"),
        "confusion_matrix_df": best_artifact.get("confusion_matrix_df"),
        "feature_importance_df": feature_importance_df,
        "cv_summary_df": result.get("cv_summary_df"),
        "cv_result_df": result.get("cv_result_df"),
        "initial_model_metrics_df": metrics_df,
        "external_predictions_df": external_predictions_df,
    }
    excel_sig = inspect.signature(export_results_to_excel)
    safe_excel_kwargs = {k: v for k, v in excel_kwargs.items() if k in excel_sig.parameters}
    export_results_to_excel(str(excel_path), **safe_excel_kwargs)

    word_stored = storage_service.upload_result_file(word_path, user_id=int(report_job["user_id"]), job_id=report_job["job_id"])
    excel_stored = storage_service.upload_result_file(excel_path, user_id=int(report_job["user_id"]), job_id=report_job["job_id"])
    payload = {
        "job_id": report_job["job_id"],
        "task_type": "report_generation",
        "training_job_id": training_job_id,
        "external_validation_job_id": config.get("external_validation_job_id"),
        "word_report_path": word_stored.local_path,
        "word_report_storage_uri": word_stored.storage_uri,
        "word_report_download_url": word_stored.download_url,
        "excel_report_path": excel_stored.local_path,
        "excel_report_storage_uri": excel_stored.storage_uri,
        "excel_report_download_url": excel_stored.download_url,
    }
    result_json_path = output_dir / "result.json"
    result_json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    stored_result = storage_service.upload_result_file(result_json_path, user_id=int(report_job["user_id"]), job_id=report_job["job_id"])
    payload["result_json_storage_uri"] = stored_result.storage_uri
    return payload
