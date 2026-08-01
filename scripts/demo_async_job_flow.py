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
os.environ.setdefault("APP_DB_PATH", str(ROOT / "test_outputs" / "async_job_demo.db"))

from cloud_app.jobs import create_external_validation_job, create_report_generation_job, create_training_job, get_job_internal as get_job
from services import auth_service, job_service, storage_service
from school_worker.worker import run_once


def run_until_done(job_id: str, task_type: str, max_iterations: int = 20) -> dict:
    for _ in range(max_iterations):
        job = get_job(job_id)
        if job and job["status"] in {"success", "failed", "cancelled"}:
            return job
        run_once([task_type])
    job = get_job(job_id)
    if job:
        return job
    raise RuntimeError(f"job not found: {job_id}")


def ensure_demo_user() -> int:
    auth_service.init_database()
    try:
        user = auth_service.create_admin(
            username="async_demo_admin",
            password="ChangeMe123!",
            email="async_demo@example.org",
            account_id="QYASYNCDEMO",
        )
        return int(user["id"])
    except Exception:
        user = auth_service.authenticate("QYASYNCDEMO", "ChangeMe123!")
        return int(user["id"])


def build_demo_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    X, y = make_classification(
        n_samples=160,
        n_features=8,
        n_informative=4,
        n_redundant=1,
        class_sep=0.9,
        random_state=26,
    )
    columns = [f"lab_{idx}" for idx in range(X.shape[1])]
    df = pd.DataFrame(X, columns=columns)
    df["target"] = y
    external = df.sample(50, random_state=7).reset_index(drop=True).copy()
    external["lab_0"] = external["lab_0"] + np.random.default_rng(3).normal(0, 0.05, size=len(external))
    return df, external


def main() -> None:
    job_service.init_jobs_db()
    user_id = ensure_demo_user()
    out_dir = ROOT / "test_outputs" / "async_job_demo"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df, external_df = build_demo_data()
    train_path = out_dir / "training_df.joblib"
    external_path = out_dir / "external_df.joblib"
    joblib.dump(train_df, train_path)
    joblib.dump(external_df, external_path)

    features = [c for c in train_df.columns if c != "target"]
    training_job = create_training_job(
        user_id=user_id,
        input_file_path=str(train_path),
        config={
            "mode": "standard",
            "feature_columns": features,
            "target_column": "target",
            "model_task_type": "分类",
            "model_names": ["Logistic Regression", "Random Forest"],
            "test_size": 0.25,
            "random_state": 26,
            "stratify": True,
            "validation_strategy": "stratified_kfold",
            "cv_folds": 3,
            "auto_save_model": True,
            "original_filename": "async_demo_training.csv",
        },
    )
    print("created training job:", training_job["job_id"])
    training_done = run_until_done(training_job["job_id"], "training")
    print("training status:", training_done["status"])
    training_result = json.loads(storage_service.resolve_storage_reference(training_done["result_json_path"]).read_text(encoding="utf-8"))
    model_id = training_result["saved_model"]["model_id"]
    print("saved model:", model_id)

    report_job = create_report_generation_job(
        user_id=user_id,
        training_job_id=training_job["job_id"],
        config={"best_model_name": training_result["best_model_name"]},
    )
    print("created report job:", report_job["job_id"])
    report_done = run_until_done(report_job["job_id"], "report_generation")
    print("report status:", report_done["status"])
    report_result = json.loads(storage_service.resolve_storage_reference(report_done["result_json_path"]).read_text(encoding="utf-8"))
    print("word report:", report_result["word_report_path"])
    print("excel report:", report_result["excel_report_path"])

    external_job = create_external_validation_job(
        user_id=user_id,
        input_file_path=str(external_path),
        model_id=model_id,
        target_column="target",
        config={"external_filename": "async_demo_external.csv"},
    )
    print("created external validation job:", external_job["job_id"])
    external_done = run_until_done(external_job["job_id"], "external_validation")
    print("external status:", external_done["status"])
    external_result = json.loads(storage_service.resolve_storage_reference(external_done["result_json_path"]).read_text(encoding="utf-8"))
    print("external metrics:", json.dumps(external_result["metrics"], ensure_ascii=False, indent=2))
    print("outputs:", out_dir)


if __name__ == "__main__":
    main()
