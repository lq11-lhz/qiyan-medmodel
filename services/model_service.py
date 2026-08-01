from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sqlalchemy import inspect, select, text

from database.db import get_session
from database.models import TrainedModel, utc_now
from services import storage_service


ARTIFACT_ROOT = Path("artifacts/models")


def _json_default(value):
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    try:
        import numpy as np

        if isinstance(value, np.generic):
            return value.item()
    except Exception:
        pass
    return str(value)


def feature_schema_hash(feature_columns: list[str]) -> str:
    payload = json.dumps(list(feature_columns or []), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def model_row_to_dict(row: TrainedModel) -> dict:
    return {
        "id": row.id,
        "model_id": row.model_id,
        "user_id": row.user_id,
        "task_id": row.task_id,
        "training_job_id": getattr(row, "training_job_id", None),
        "data_hash": getattr(row, "data_hash", None),
        "model_name": row.model_name,
        "model_type": row.model_type,
        "algorithm_name": getattr(row, "algorithm_name", None),
        "target_column": row.target_column,
        "positive_label": row.positive_label,
        "class_names_json": row.class_names_json,
        "feature_columns_json": row.feature_columns_json,
        "feature_schema_hash": row.feature_schema_hash,
        "label_mapping_json": row.label_mapping_json,
        "preprocessing_summary_json": row.preprocessing_summary_json,
        "hyperparameters_json": getattr(row, "hyperparameters_json", None),
        "feature_selection_json": getattr(row, "feature_selection_json", None),
        "train_metrics_json": row.train_metrics_json,
        "test_metrics_json": row.test_metrics_json,
        "metrics_snapshot_json": getattr(row, "metrics_snapshot_json", None),
        "training_time_seconds": getattr(row, "training_time_seconds", None),
        "original_filename": row.original_filename,
        "selected_sheet_name": row.selected_sheet_name,
        "model_artifact_path": row.model_artifact_path,
        "metadata_path": row.metadata_path,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
        "is_active": bool(row.is_active),
        "note": row.note,
    }


def _dumps(value) -> str:
    return json.dumps(value or {}, ensure_ascii=False, default=_json_default)


def _ensure_trained_model_columns() -> None:
    required = {
        "training_job_id": "VARCHAR(80)",
        "data_hash": "VARCHAR(64)",
        "algorithm_name": "VARCHAR(120)",
        "hyperparameters_json": "TEXT",
        "feature_selection_json": "TEXT",
        "metrics_snapshot_json": "TEXT",
        "training_time_seconds": "INTEGER",
    }
    from database.db import engine

    inspector = inspect(engine)
    if "trained_models" not in inspector.get_table_names():
        return
    existing = {col["name"] for col in inspector.get_columns("trained_models")}
    with engine.begin() as conn:
        for name, ddl_type in required.items():
            if name not in existing:
                conn.execute(text(f"ALTER TABLE trained_models ADD COLUMN {name} {ddl_type}"))


def save_trained_model(
    *,
    user_id: int,
    task_id: int | None,
    pipeline,
    model_name: str,
    model_type: str,
    feature_columns: list[str],
    target_column: str | None,
    training_job_id: str | None = None,
    positive_label=None,
    class_names=None,
    label_mapping=None,
    preprocessing_summary=None,
    train_metrics=None,
    test_metrics=None,
    original_filename=None,
    selected_sheet_name=None,
    task_name=None,
    note=None,
    data_hash=None,
    algorithm_name=None,
    hyperparameters=None,
    feature_selection_config=None,
    training_time_seconds=None,
    metrics_snapshot=None,
) -> dict:
    _ensure_trained_model_columns()
    with get_session() as session:
        if task_id:
            existing = session.execute(
                select(TrainedModel).where(
                    TrainedModel.user_id == user_id,
                    TrainedModel.task_id == task_id,
                    TrainedModel.model_name == model_name,
                    TrainedModel.is_active.is_(True),
                )
            ).scalar_one_or_none()
            if existing:
                try:
                    storage_service.resolve_storage_reference(existing.model_artifact_path)
                    return model_row_to_dict(existing)
                except storage_service.StorageReferenceError:
                    pass

        model_id = "TM" + datetime.now(timezone.utc).strftime("%Y%m%d") + "_" + uuid.uuid4().hex[:8]
        folder = Path(storage_service.get_storage().build_model_dir(user_id=user_id, model_id=model_id)["local_path"])
        folder.mkdir(parents=True, exist_ok=True)
        model_path = folder / "model.joblib"
        metadata_path = folder / "metadata.json"
        joblib.dump(pipeline, model_path)
        model_uri = storage_service.to_storage_uri(model_path)
        metadata_uri = storage_service.to_storage_uri(metadata_path)

        metadata = {
            "model_id": model_id,
            "user_id": user_id,
            "task_id": task_id,
            "training_job_id": training_job_id,
            "task_name": task_name,
            "model_name": model_name,
            "model_type": model_type,
            "algorithm_name": algorithm_name or model_type or model_name,
            "model_version": "1",
            "selected_model": model_name,
            "data_hash": data_hash,
            "feature_columns": list(feature_columns or []),
            "feature_count": len(feature_columns or []),
            "feature_schema_hash": feature_schema_hash(feature_columns or []),
            "target_column": target_column,
            "positive_label": str(positive_label) if positive_label is not None else None,
            "class_names": class_names or [],
            "label_mapping": label_mapping or {},
            "preprocessing_summary": preprocessing_summary or {},
            "hyperparameters": hyperparameters or {},
            "feature_selection_config": feature_selection_config or {},
            "training_metrics_summary": train_metrics or {},
            "test_metrics_summary": test_metrics or {},
            "metrics_snapshot": metrics_snapshot or train_metrics or test_metrics or {},
            "training_time_seconds": training_time_seconds,
            "original_filename": original_filename,
            "selected_sheet_name": selected_sheet_name,
            "created_at": utc_now().isoformat(),
            "model_artifact_path": model_uri,
            "metadata_path": metadata_uri,
        }
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")

        row = TrainedModel(
            model_id=model_id,
            user_id=user_id,
            task_id=task_id,
            training_job_id=training_job_id,
            data_hash=data_hash,
            model_name=model_name,
            model_type=model_type,
            algorithm_name=algorithm_name or model_type or model_name,
            target_column=target_column,
            positive_label=str(positive_label) if positive_label is not None else None,
            class_names_json=_dumps(class_names or []),
            feature_columns_json=_dumps(list(feature_columns or [])),
            feature_schema_hash=metadata["feature_schema_hash"],
            label_mapping_json=_dumps(label_mapping or {}),
            preprocessing_summary_json=_dumps(preprocessing_summary or {}),
            hyperparameters_json=_dumps(hyperparameters or {}),
            feature_selection_json=_dumps(feature_selection_config or {}),
            train_metrics_json=_dumps(train_metrics or {}),
            test_metrics_json=_dumps(test_metrics or {}),
            metrics_snapshot_json=_dumps(metrics_snapshot or train_metrics or test_metrics or {}),
            training_time_seconds=int(training_time_seconds) if training_time_seconds is not None else None,
            original_filename=original_filename,
            selected_sheet_name=selected_sheet_name,
            model_artifact_path=model_uri,
            metadata_path=metadata_uri,
            is_active=True,
            note=note,
        )
        session.add(row)
        session.commit()
        session.refresh(row)
        return model_row_to_dict(row)


def list_models(user_id: int | None = None, is_admin: bool = False, active_only: bool = True) -> list[dict]:
    with get_session() as session:
        stmt = select(TrainedModel)
        if active_only:
            stmt = stmt.where(TrainedModel.is_active.is_(True))
        if not is_admin:
            stmt = stmt.where(TrainedModel.user_id == user_id)
        stmt = stmt.order_by(TrainedModel.created_at.desc())
        return [model_row_to_dict(row) for row in session.execute(stmt).scalars().all()]


def get_model(model_id: str, user_id: int | None = None, is_admin: bool = False) -> dict | None:
    with get_session() as session:
        stmt = select(TrainedModel).where(TrainedModel.model_id == model_id)
        if not is_admin:
            stmt = stmt.where(TrainedModel.user_id == user_id)
        row = session.execute(stmt).scalar_one_or_none()
        return model_row_to_dict(row) if row else None


def load_model_bundle(model_id: str, user_id: int | None = None, is_admin: bool = False):
    row = get_model(model_id, user_id=user_id, is_admin=is_admin)
    if not row:
        raise ValueError("未找到可用模型，或无权限访问该模型。")
    try:
        model_path = storage_service.resolve_storage_reference(row["model_artifact_path"])
        metadata_path = storage_service.resolve_storage_reference(row["metadata_path"])
    except storage_service.StorageReferenceError:
        raise ValueError("模型文件缺失，无法用于外部验证。")
    return joblib.load(model_path), json.loads(metadata_path.read_text(encoding="utf-8")), row


def deactivate_model(model_id: str, user_id: int | None = None, is_admin: bool = False) -> None:
    with get_session() as session:
        stmt = select(TrainedModel).where(TrainedModel.model_id == model_id)
        if not is_admin:
            stmt = stmt.where(TrainedModel.user_id == user_id)
        row = session.execute(stmt).scalar_one_or_none()
        if not row:
            raise ValueError("未找到可用模型，或无权限操作该模型。")
        row.is_active = False
        row.updated_at = utc_now()
        session.commit()
