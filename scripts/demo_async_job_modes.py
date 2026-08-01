from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("APP_DB_PATH", str(ROOT / "test_outputs" / "async_job_modes.db"))

from cloud_app.jobs import create_external_validation_job, create_report_generation_job, create_training_job, get_job_internal as get_job
from services import auth_service, job_service, storage_service
from school_worker.worker import run_once


def ensure_demo_user() -> int:
    auth_service.init_database()
    try:
        user = auth_service.create_admin(
            username="async_modes_admin",
            password="ChangeMe123!",
            email="async_modes@example.org",
            account_id="QYASYNCMODES",
        )
        return int(user["id"])
    except Exception:
        user = auth_service.authenticate("QYASYNCMODES", "ChangeMe123!")
        return int(user["id"])


def make_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    X, y = make_classification(
        n_samples=140,
        n_features=10,
        n_informative=5,
        n_redundant=1,
        class_sep=1.0,
        random_state=42,
    )
    columns = [f"lab_{i}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=columns)
    df["target"] = y
    external = df.sample(42, random_state=5).reset_index(drop=True)
    return df, external


def create_and_run_training(user_id: int, input_path: Path, features: list[str], mode: str, **extra):
    config = {
        "mode": mode,
        "feature_columns": features,
        "target_column": "target",
        "model_task_type": "分类",
        "model_names": extra.pop("model_names", ["Random Forest Classifier"]),
        "test_size": 0.25,
        "random_state": 42,
        "auto_save_model": True,
        **extra,
    }
    job = create_training_job(user_id=user_id, input_file_path=str(input_path), config=config)
    run_once(["training"])
    done = get_job(job["job_id"])
    print(mode, done["status"], done["job_id"])
    if done["status"] != "success":
        raise RuntimeError(done.get("error_message"))
    return done, json.loads(storage_service.resolve_storage_reference(done["result_json_path"]).read_text(encoding="utf-8"))


def main() -> None:
    job_service.init_jobs_db()
    user_id = ensure_demo_user()
    out_dir = ROOT / "test_outputs" / "async_job_modes"
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df, external_df = make_data()
    train_path = out_dir / "training_df.joblib"
    external_path = out_dir / "external_df.joblib"
    missing_external_path = out_dir / "external_missing_df.joblib"
    joblib.dump(train_df, train_path)
    joblib.dump(external_df, external_path)
    joblib.dump(external_df.drop(columns=["lab_0"]), missing_external_path)
    features = [c for c in train_df.columns if c != "target"]

    quick_job, quick_result = create_and_run_training(
        user_id,
        train_path,
        features,
        "quick_modeling",
        model_names=["Random Forest Classifier"],
    )
    standard_job, standard_result = create_and_run_training(
        user_id,
        train_path,
        features,
        "standard_modeling",
        model_names=["Random Forest"],
        validation_strategy="stratified_kfold",
        cv_folds=3,
    )
    create_and_run_training(
        user_id,
        train_path,
        features,
        "model_comparison",
        model_names=["Logistic Regression", "Random Forest"],
        validation_strategy="stratified_kfold",
        cv_folds=3,
    )
    fi = pd.read_csv(quick_result["feature_importance_csv"]).to_dict(orient="records")
    create_and_run_training(
        user_id,
        train_path,
        features,
        "topk_retrain",
        model_names=["Random Forest Classifier"],
        feature_importance_records=fi,
        top_k=5,
    )
    create_and_run_training(
        user_id,
        train_path,
        features,
        "rfe_selection",
        model_names=["Random Forest"],
        min_features=3,
        max_features=6,
        cv_folds=0,
        target_metric="AUC",
    )

    report_job = create_report_generation_job(
        user_id=user_id,
        training_job_id=standard_job["job_id"],
        config={"best_model_name": standard_result["best_model_name"]},
    )
    run_once(["report_generation"])
    report_done = get_job(report_job["job_id"])
    print("report_generation", report_done["status"], report_done["job_id"])
    if report_done["status"] != "success":
        raise RuntimeError(report_done.get("error_message"))

    model_id = standard_result["saved_model"]["model_id"]
    external_job = create_external_validation_job(
        user_id=user_id,
        input_file_path=str(external_path),
        model_id=model_id,
        target_column="target",
    )
    run_once(["external_validation"])
    external_done = get_job(external_job["job_id"])
    print("external_validation", external_done["status"], external_done["job_id"])
    if external_done["status"] != "success":
        raise RuntimeError(external_done.get("error_message"))

    failed_external_job = create_external_validation_job(
        user_id=user_id,
        input_file_path=str(missing_external_path),
        model_id=model_id,
        target_column="target",
    )
    try:
        run_once(["external_validation"])
    except Exception:
        pass
    failed_done = get_job(failed_external_job["job_id"])
    print("external_missing_feature", failed_done["status"], failed_done.get("error_message", "")[:160])
    if failed_done["status"] != "failed" or "lab_0" not in (failed_done.get("error_message") or ""):
        raise RuntimeError("missing-feature external validation did not fail clearly")

    stale = job_service.create_job(
        user_id=user_id,
        task_type="training",
        input_file_path=str(train_path),
        config={"mode": "quick_modeling", "feature_columns": features, "target_column": "target"},
        status="queued",
    )
    job_service.update_job_internal(stale["job_id"], status="running", started_at="2000-01-01T00:00:00+00:00")
    recovered = job_service.recover_stale_running_jobs(timeout_minutes=1)
    recovered_job = get_job(stale["job_id"])
    print("stale_recovered", recovered, recovered_job["status"])
    if recovered_job["status"] != "queued":
        raise RuntimeError("stale running job was not recovered")

    print("demo complete:", out_dir)


if __name__ == "__main__":
    main()
