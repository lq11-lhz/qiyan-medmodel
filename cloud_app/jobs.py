from __future__ import annotations

from typing import Any

from services import job_service, model_service


def create_training_job(
    *,
    user_id: int,
    input_file_path: str,
    config: dict[str, Any],
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    platform_task_id = (config or {}).get("platform_task_id")
    if platform_task_id:
        from src import platform_services

        if not platform_services.task_belongs_to_user(platform_task_id, user_id):
            raise ValueError("任务不存在或无权访问。")
    return job_service.create_job(
        user_id=user_id,
        task_type="training",
        input_file_path=input_file_path,
        config=config,
        status="queued",
        idempotency_key=idempotency_key,
    )


def create_external_validation_job(
    *,
    user_id: int,
    input_file_path: str,
    model_id: str,
    target_column: str | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not model_service.get_model(model_id, user_id=user_id, is_admin=False):
        raise ValueError("模型不存在或无权访问。")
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
    training_job = None
    if training_job_id:
        training_job = job_service.get_job_for_user(training_job_id, user_id)
        if not training_job:
            raise ValueError("任务不存在或无权访问。")
    if external_validation_job_id:
        external_job = job_service.get_job_for_user(external_validation_job_id, user_id)
        if not external_job:
            raise ValueError("任务不存在或无权访问。")
    if source_result_json_path:
        if not training_job or source_result_json_path != training_job.get("result_json_path"):
            raise ValueError("任务不存在或无权访问。")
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
    if not job_service.get_job_for_user(training_job_id, user_id):
        raise ValueError("任务不存在或无权访问。")
    payload = dict(config or {})
    payload.update({"training_job_id": training_job_id, "model_name": model_name})
    return job_service.create_job(
        user_id=user_id,
        task_type="save_model",
        config=payload,
        status="queued",
    )


def get_job_internal(job_id: str) -> dict[str, Any] | None:
    return job_service.get_job_internal(job_id)


def get_job_for_user(job_id: str, user_id: int) -> dict[str, Any] | None:
    return job_service.get_job_for_user(job_id, user_id)


def get_job_result_for_user(job_id: str, user_id: int) -> dict[str, Any] | None:
    return job_service.get_job_result_for_user(job_id, user_id)


def get_job_by_idempotency_for_user(user_id: int, idempotency_key: str) -> dict[str, Any] | None:
    return job_service.get_job_by_idempotency_for_user(user_id, idempotency_key)


def list_user_jobs(user_id: int, limit: int = 100) -> list[dict[str, Any]]:
    return job_service.list_jobs_for_user(user_id, limit=limit)


def list_jobs_internal(status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    return job_service.list_jobs_internal(status=status, limit=limit)


def find_active_job_for_user(
    user_id: int,
    *,
    job_type: str | None = None,
    statuses: tuple[str, ...] = ("queued", "running"),
    mode: str | None = None,
) -> dict[str, Any] | None:
    return job_service.find_active_job_for_user(
        user_id,
        job_type=job_type,
        statuses=statuses,
        mode=mode,
    )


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
    return job_service.update_job_internal(job_id, **values)


def cancel_job_for_user(job_id: str, user_id: int) -> bool:
    return job_service.cancel_job_for_user(job_id, user_id)


def register_result_internal(
    job_id: str,
    *,
    result_json_path: str | None = None,
    report_path: str | None = None,
    model_artifact_path: str | None = None,
    status: str = "success",
    progress: int = 100,
) -> dict[str, Any] | None:
    return job_service.update_job_internal(
        job_id,
        status=status,
        progress=progress,
        result_json_path=result_json_path,
        report_path=report_path,
        model_artifact_path=model_artifact_path,
        error_message=None,
    )
