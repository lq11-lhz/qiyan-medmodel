from __future__ import annotations

import ast
import builtins
from pathlib import Path

import pandas as pd
from sklearn.base import BaseEstimator

import app
from qiyan_ui.pages import model_library
from src import modeling, standard_modeling


ROOT = Path(__file__).resolve().parents[1]
SECRET = "SELECT token FROM secrets /private/model.joblib"


def _source(path: str, function_name: str) -> str:
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8-sig"))
    node = next(
        item
        for item in tree.body
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
        and item.name == function_name
    )
    return ast.get_source_segment((ROOT / path).read_text(encoding="utf-8-sig"), node) or ""


def _model_record() -> dict:
    return {
        "model_id": "MODEL-1",
        "model_name": "Random Forest",
        "model_type": "classifier",
        "task_id": 9,
        "original_filename": "cohort.xlsx",
        "selected_sheet_name": "Sheet1",
        "target_column": "outcome",
        "positive_label": 1,
        "feature_columns_json": '["age", "bmi"]',
        "train_metrics_json": '{"AUC": 0.91, "internal": "/private/train.csv"}',
        "test_metrics_json": '{"AUC": 0.87, "internal": "local://private.csv"}',
        "model_artifact_path": "local://models/private.joblib",
        "metadata_path": "/private/model.json",
        "future_internal": SECRET,
        "created_at": "2026-08-12T00:00:00+00:00",
    }


def test_model_library_detail_is_an_explicit_safe_summary() -> None:
    raw = _model_record()
    detail = model_library.public_model_detail(raw)
    output = repr(detail)
    assert list(detail) == [
        "模型ID", "模型名称", "模型类型", "训练任务ID", "训练数据文件",
        "sheet", "目标变量", "阳性标签", "特征数量", "训练指标", "测试指标", "创建时间",
    ]
    assert detail["特征数量"] == 2
    assert "local://" not in output
    assert "/private/" not in output
    assert SECRET not in output


def test_model_library_keeps_raw_selection_for_actions(monkeypatch) -> None:
    raw = _model_record()
    captured: dict = {}

    class Context:
        def __enter__(self): return self
        def __exit__(self, *_args): return False

    class FakeStreamlit:
        def markdown(self, *_args, **_kwargs): pass
        def selectbox(self, _label, options, **_kwargs):
            captured["options"] = options
            return options[0]
        def json(self, value): captured["json"] = value
        def expander(self, *_args, **_kwargs): return Context()
        def write(self, *_args, **_kwargs): pass
        def columns(self, count): return [Context() for _ in range(count)]
        def button(self, _label, **kwargs):
            captured.setdefault("button_args", []).append(kwargs.get("args"))

    monkeypatch.setattr(model_library, "st", FakeStreamlit())
    model_library.render_model_library_page_ui(
        current_user_func=lambda: {"id": 7},
        list_models_func=lambda **_kwargs: [raw],
        deactivate_model_func=lambda *_args, **_kwargs: None,
        render_dataframe_func=lambda *_args, **_kwargs: None,
        open_external_validation_func=lambda *_args: None,
    )
    assert captured["options"][0] is raw
    assert captured["button_args"] == [("MODEL-1",), ("MODEL-1",)]
    assert "model_artifact_path" not in repr(captured["json"])


def test_success_job_summary_excludes_paths_errors_and_unknown_fields() -> None:
    raw = {
        "job_id": "JOB-1", "task_type": "training", "status": "success",
        "best_model_name": "RF", "model_count": 2,
        "metrics": {"AUC": 0.88, "provider_detail": SECRET},
        "result_bundle_path": "local://jobs/private.joblib",
        "word_report_path": "/private/report.docx",
        "failed_models": [{"error": SECRET}], "future_internal": SECRET,
    }
    summary = app.public_job_result_summary(raw)
    assert summary == {
        "job_id": "JOB-1", "task_type": "training", "status": "success",
        "best_model_name": "RF", "model_count": 2, "metrics": {"AUC": 0.88},
    }
    assert raw["result_bundle_path"] == "local://jobs/private.joblib"


def test_success_job_render_uses_summary_but_keeps_raw_payload_downstream() -> None:
    source = _source("app.py", "render_job_status")
    assert "st.json(public_job_result_summary(result_payload, job=job))" in source
    assert source.index("public_job_result_summary(result_payload") < source.index('result_payload.get("word_report_path")')
    assert 'result_payload.get("excel_report_path")' in source


def test_partial_model_failure_persistence_is_fixed_and_logged(monkeypatch) -> None:
    def fail(*_args, **_kwargs):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(modeling, "train_model", fail)
    result = modeling.train_multiple_models(
        pd.DataFrame({"age": [20, 30], "outcome": [0, 1]}),
        ["age"], "outcome", "分类", ["RF"],
    )
    assert result["failed_models"] == [{"model_name": "RF", "error": modeling.SAFE_MODEL_FAILURE_MESSAGE}]
    assert SECRET not in repr(result["training_log"])


def test_cv_fold_failure_persistence_is_fixed_and_logged() -> None:
    class FailingEstimator(BaseEstimator):
        def fit(self, _X, _y): raise RuntimeError(SECRET)

    X = pd.DataFrame({"age": [20, 21, 30, 31], "bmi": [18, 19, 24, 25]})
    y = pd.Series([0, 0, 1, 1])
    _summary, folds = standard_modeling.run_stratified_kfold_cv(
        "Broken", FailingEstimator(), X, y, n_splits=2,
    )
    assert set(folds["error"]) == {standard_modeling.SAFE_CV_FAILURE_MESSAGE}
    assert SECRET not in repr(folds.to_dict("records"))


def test_historical_failure_rows_are_sanitized_before_display() -> None:
    raw = pd.DataFrame([{"model_name": "RF", "fold": 2, "status": "failed", "error": SECRET}])
    safe = app.public_failure_dataframe(raw)
    assert safe.loc[0, "error"] == "处理失败，详细信息已隐藏。"
    assert raw.loc[0, "error"] == SECRET
    safe_log = app.public_training_log([f"失败: RF - {SECRET}", "成功: LR"])
    assert safe_log == ["失败: RF - 失败详情已隐藏。", "成功: LR"]


def test_optional_dependency_messages_never_include_import_exception(monkeypatch) -> None:
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name in {"xgboost", "lightgbm"}:
            raise ImportError(SECRET)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    models, messages = standard_modeling.optional_model_imports()
    assert models == {"XGBoost": None, "LightGBM": None}
    assert len(messages) == 2
    assert SECRET not in repr(messages)


def test_optional_dependency_ui_only_consumes_fixed_messages() -> None:
    source = _source("src/standard_modeling.py", "optional_model_imports")
    assert "str(exc)" not in source
    assert "{exc}" not in source
    assert "logger.exception" in source


def test_invalid_topk_input_returns_before_legacy_sync_path() -> None:
    source = _source("app.py", "render_feature_topk_page")
    invalid = source.index("if training_df is None or not selected_model_name:")
    error = source.index("st.error", invalid)
    early_return = source.index("return", error)
    legacy = source.index("retrain_with_topk_features", early_return)
    assert invalid < error < early_return < legacy


def test_admin_feedback_rows_are_an_explicit_identity_whitelist() -> None:
    raw = {
        "id": 3, "user_id": 7, "username": "doctor", "task_id": 9,
        "feedback_type": "bug", "content": "text", "contact": "phone",
        "current_page": "training", "status": "未读", "created_at": "now",
        "admin_note": "note", "password_hash": SECRET, "future_auth": SECRET,
    }
    row = app.admin_feedback_rows([raw])[0]
    assert list(row) == [
        "id", "user_id", "username", "task_id", "feedback_type", "content",
        "contact", "current_page", "status", "created_at", "admin_note",
    ]
    assert SECRET not in repr(row)


def test_admin_feedback_table_and_selection_share_whitelisted_rows() -> None:
    source = _source("app.py", "render_admin_page")
    feedback_block = source[source.index("with feedback_tab:"):]
    assert "transform=admin_feedback_rows" in feedback_block
    assert 'st.selectbox("选择反馈", feedback_rows' in feedback_block
    assert "platform.update_feedback" not in feedback_block
