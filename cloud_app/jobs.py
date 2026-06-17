from __future__ import annotations

from typing import Any

from services import job_service


def create_training_job(
    *,
    user_id: int,
    input_file_path: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    return job_service.create_job(
        user_id=user_id,
        task_type="training",
        input_file_path=input_file_path,
        config=config,
        status="queued",
    )


def create_external_validation_job(
    *,
    user_id: int,
    input_file_path: str,
    model_id: str,
    target_column: str | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = dict(config or {})
    payload.update({"model_id": model_id, "target_column": target_column})
    return job_service.create_job(
        user_id=user_id,
        task_type="external_validation",
        input_file_path=input_file_path,
        config=payload,
        status="queued",
    )


def create_report_generation_job(
    *,
    user_id: int,
    training_job_id: str | None = None,
    external_validation_job_id: str | None = None,
    source_result_json_path: str | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = dict(config or {})
    payload["training_job_id"] = training_job_id
    payload["external_validation_job_id"] = external_validation_job_id
    payload["source_result_json_path"] = source_result_json_path
    return job_service.create_job(
        user_id=user_id,
        task_type="report_generation",
        config=payload,
        status="queued",
    )


def create_save_model_job(
    *,
    user_id: int,
    training_job_id: str,
    model_name: str | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = dict(config or {})
    payload.update({"training_job_id": training_job_id, "model_name": model_name})
    return job_service.create_job(
        user_id=user_id,
        task_type="save_model",
        config=payload,
        status="queued",
    )


def get_job(job_id: str) -> dict[str, Any] | None:
    return job_service.get_job(job_id)


def list_user_jobs(user_id: int, limit: int = 100) -> list[dict[str, Any]]:
    return job_service.list_jobs(user_id=user_id, limit=limit)


def list_jobs(status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    return job_service.list_jobs(status=status, limit=limit)


def claim_job(task_types: list[str] | None = None) -> dict[str, Any] | None:
    return job_service.claim_next_queued_job(task_types=task_types)


def update_job_status(job_id: str, *, status: str | None = None, progress: int | None = None, error_message: str | None = None) -> dict[str, Any] | None:
    values: dict[str, Any] = {}
    if status is not None:
        values["status"] = status
    if progress is not None:
        values["progress"] = progress
    if error_message is not None:
        values["error_message"] = error_message
    return job_service.update_job(job_id, **values)


def cancel_job(job_id: str, user_id: int | None = None) -> bool:
    return job_service.cancel_job(job_id, user_id=user_id)


def register_result(
    job_id: str,
    *,
    result_json_path: str | None = None,
    report_path: str | None = None,
    model_artifact_path: str | None = None,
    status: str = "success",
    progress: int = 100,
) -> dict[str, Any] | None:
    return job_service.update_job(
        job_id,
        status=status,
        progress=progress,
        result_json_path=result_json_path,
        report_path=report_path,
        model_artifact_path=model_artifact_path,
        error_message=None,
    )
