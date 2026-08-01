from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import joblib
import pandas as pd
import pytest

from school_worker import executor
from services import job_service, storage_service


def _configure(monkeypatch, storage_root, database_path=None, legacy_roots=()):
    monkeypatch.setattr(storage_service, "resolved_storage_root", lambda: storage_root)
    monkeypatch.setenv(
        storage_service.LEGACY_STORAGE_ROOTS_ENV,
        storage_service.LEGACY_STORAGE_ROOTS_SEPARATOR.join(str(path) for path in legacy_roots),
    )
    if database_path is not None:
        monkeypatch.setattr(job_service, "resolved_database_path", lambda: database_path)


def test_storage_uri_survives_root_move(monkeypatch, tmp_path):
    root_a = tmp_path / "storage-a"
    root_b = tmp_path / "storage-b"
    source = root_a / "users" / "1" / "jobs" / "job-1" / "result.json"
    source.parent.mkdir(parents=True)
    source.write_text('{"ok": true}', encoding="utf-8")
    _configure(monkeypatch, root_a)

    uri = storage_service.to_storage_uri(source)
    assert uri == "local://users/1/jobs/job-1/result.json"

    shutil.move(str(root_a), str(root_b))
    _configure(monkeypatch, root_b)
    resolved = storage_service.resolve_storage_reference(uri)
    assert json.loads(resolved.read_text(encoding="utf-8")) == {"ok": True}


@pytest.mark.parametrize(
    "reference",
    [
        "local://../secret",
        "local://users/../../secret",
        "local://C:/secret",
        "local:///etc/secret",
        "local://\\\\server\\share\\secret",
    ],
)
def test_storage_uri_rejects_path_escape(monkeypatch, tmp_path, reference):
    _configure(monkeypatch, tmp_path / "storage")
    with pytest.raises(storage_service.StorageReferenceError, match="存储引用无效"):
        storage_service.resolve_storage_reference(reference, must_exist=False)


def test_historical_absolute_path_read_compatibility(monkeypatch, tmp_path):
    historical = tmp_path / "legacy" / "result.json"
    historical.parent.mkdir(parents=True)
    historical.write_text("legacy", encoding="utf-8")
    _configure(monkeypatch, tmp_path / "new-storage", legacy_roots=(historical.parent,))

    assert storage_service.resolve_storage_reference(str(historical)).read_text(encoding="utf-8") == "legacy"

    missing = tmp_path / "legacy" / "missing.json"
    with pytest.raises(storage_service.StorageReferenceError) as exc_info:
        storage_service.resolve_storage_reference(str(missing))
    assert str(exc_info.value) == "历史任务文件不可用。"
    assert str(missing) not in str(exc_info.value)


def test_historical_absolute_path_outside_allowlist_is_rejected(monkeypatch, tmp_path):
    allowed_root = tmp_path / "legacy-allowed"
    outside_root = tmp_path / "legacy-outside"
    allowed_file = allowed_root / "allowed.json"
    outside_file = outside_root / "outside.json"
    allowed_root.mkdir()
    outside_root.mkdir()
    allowed_file.write_text("allowed", encoding="utf-8")
    outside_file.write_text("outside", encoding="utf-8")
    _configure(monkeypatch, tmp_path / "new-storage", legacy_roots=(allowed_root,))

    assert storage_service.resolve_storage_reference(allowed_file).read_text(encoding="utf-8") == "allowed"
    with pytest.raises(storage_service.StorageReferenceError) as exc_info:
        storage_service.resolve_storage_reference(outside_file)
    assert str(exc_info.value) == "历史任务文件不可用。"
    assert str(outside_file) not in str(exc_info.value)


def test_existing_absolute_path_is_rejected_without_legacy_config(monkeypatch, tmp_path):
    outside_file = tmp_path / "outside" / "secret.txt"
    outside_file.parent.mkdir()
    outside_file.write_text("secret", encoding="utf-8")
    _configure(monkeypatch, tmp_path / "new-storage")

    with pytest.raises(storage_service.StorageReferenceError, match="历史任务文件不可用"):
        storage_service.resolve_storage_reference(outside_file)


def test_unc_historical_path_is_always_rejected(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path / "new-storage", legacy_roots=(tmp_path / "legacy",))
    with pytest.raises(storage_service.StorageReferenceError, match="历史任务文件不可用"):
        storage_service.resolve_storage_reference(r"\\server\share\result.json", must_exist=False)

    with pytest.raises(storage_service.StorageReferenceError, match="历史任务文件不可用"):
        storage_service.resolve_storage_reference(r"C:drive-relative\result.json", must_exist=False)


def test_system_file_is_rejected_even_if_legacy_root_is_unsafe(monkeypatch, tmp_path):
    if os.name == "nt":
        system_file = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "win.ini"
        unsafe_root = system_file.parent
    else:
        system_file = Path("/etc/passwd")
        unsafe_root = Path("/etc")
    if not system_file.exists():
        pytest.skip("No stable system file is available on this platform.")
    _configure(monkeypatch, tmp_path / "new-storage", legacy_roots=(unsafe_root,))

    with pytest.raises(storage_service.StorageReferenceError):
        storage_service.resolve_storage_reference(system_file)


def test_download_url_is_storage_reference_and_resolves_to_bytes(monkeypatch, tmp_path):
    root = tmp_path / "storage"
    _configure(monkeypatch, root)
    storage = storage_service.LocalStorage(root)
    stored = storage.save_upload_file(b"download-safe", user_id=1, filename="report.bin")

    assert stored.download_url == stored.storage_uri
    assert stored.download_url.startswith("local://")
    assert not stored.download_url.startswith(("http://", "https://"))
    assert storage.get_download_url(stored.storage_uri) == stored.storage_uri
    assert storage_service.resolve_storage_reference(stored.download_url).read_bytes() == b"download-safe"
    with pytest.raises(storage_service.StorageReferenceError):
        storage.get_download_url(stored.local_path)


def test_new_job_database_paths_are_storage_uris(monkeypatch, tmp_path):
    root = tmp_path / "storage"
    database_path = tmp_path / "jobs.db"
    _configure(monkeypatch, root, database_path)
    input_path = root / "inputs" / "input.joblib"
    input_path.parent.mkdir(parents=True)
    input_path.write_bytes(b"input")
    output_dir = root / "users" / "1" / "jobs" / "explicit"
    result_path = output_dir / "result.json"
    report_path = output_dir / "report.docx"
    model_path = root / "users" / "1" / "models" / "m1" / "model.joblib"
    output_dir.mkdir(parents=True)
    model_path.parent.mkdir(parents=True)
    for path in (result_path, report_path, model_path):
        path.write_bytes(b"x")

    job = job_service.create_job(
        user_id=1,
        task_type="training",
        input_file_path=str(input_path),
        output_dir=str(output_dir),
    )
    job = job_service.update_job_internal(
        job["job_id"],
        result_json_path=str(result_path),
        report_path=str(report_path),
        model_artifact_path=str(model_path),
    )

    for field in (
        "input_file_path",
        "output_dir",
        "result_json_path",
        "report_path",
        "model_artifact_path",
    ):
        assert job[field] is None or job[field].startswith("local://")
        assert str(tmp_path) not in str(job[field])


def test_result_json_references_are_resolvable_uris(monkeypatch, tmp_path):
    root = tmp_path / "storage"
    _configure(monkeypatch, root)
    output_dir = root / "users" / "1" / "jobs" / "job-result"
    output_dir.mkdir(parents=True)
    bundle_path = output_dir / "training_result.joblib"
    joblib.dump({"result": {"ok": True}}, bundle_path)
    metrics_uri = executor._df_to_csv(
        pd.DataFrame([{"metric": "auc", "value": 0.9}]),
        output_dir / "model_metrics.csv",
    )
    predictions_uri = executor._df_to_csv(
        pd.DataFrame([{"prediction": 1}]),
        output_dir / "external_predictions.csv",
    )
    summary = {
        "result_bundle_path": storage_service.to_storage_uri(bundle_path),
        "metrics_path": metrics_uri,
        "predictions_path": predictions_uri,
    }
    result_path = output_dir / "result.json"
    executor._write_json(result_path, summary)
    result_uri = storage_service.to_storage_uri(result_path)

    loaded_summary = json.loads(
        storage_service.resolve_storage_reference(result_uri).read_text(encoding="utf-8")
    )
    for reference in loaded_summary.values():
        assert storage_service.is_storage_uri(reference)
        assert storage_service.resolve_storage_reference(reference).exists()
    loaded_bundle = joblib.load(
        storage_service.resolve_storage_reference(loaded_summary["result_bundle_path"])
    )
    assert loaded_bundle["result"]["ok"] is True
