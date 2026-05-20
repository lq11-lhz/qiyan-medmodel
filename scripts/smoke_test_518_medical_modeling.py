from __future__ import annotations

import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import build_safe_topk_candidates, normalize_feature_importance_df
from src.feature_selection import run_forward_selection, run_rfe_selection
from src.metrics import evaluate_binary_classifier
from src.standard_modeling import (
    build_model_pipeline,
    compare_models,
    evaluate_external_with_pipeline,
    get_model_pool,
)


DATA_DIR = ROOT / "test" / "5.18"
DEV_PATH = DATA_DIR / "开发队列.xlsx"
VAL_PATH = DATA_DIR / "验证集.xlsx"
REPORT_PATH = DATA_DIR / "test_report_518.md"
METRICS_CSV = DATA_DIR / "model_metrics_518.csv"
EXTERNAL_CSV = DATA_DIR / "external_metrics_518.csv"
FI_CSV = DATA_DIR / "feature_importance_518.csv"


def version_of(module_name: str) -> str:
    try:
        module = __import__(module_name)
        return getattr(module, "__version__", "unknown")
    except Exception as exc:
        return f"not available ({exc})"


def obvious_non_model_columns(columns: list[str], target_col: str) -> list[str]:
    exact_tokens = {"id", "patient_id", "record_id", "姓名", "编号", "住院号", "病历号", "备注"}
    text_tokens = ["姓名", "编号", "住院号", "病历号", "备注"]
    excluded = []
    for col in columns:
        low = str(col).lower().strip()
        if col == target_col:
            excluded.append(col)
        elif low in exact_tokens:
            excluded.append(col)
        elif low.endswith("_id") or low.endswith(" id") or re.search(r"(^|[\s_-])id($|[\s_-])", low):
            excluded.append(col)
        elif "name" in low and ("patient" in low or "subject" in low):
            excluded.append(col)
        elif any(token in str(col) for token in text_tokens):
            excluded.append(col)
    return list(dict.fromkeys(excluded))


def encode_binary_target(dev_df: pd.DataFrame, val_df: pd.DataFrame, target_col: str):
    values = dev_df[target_col].dropna()
    unique = list(pd.unique(values))
    if len(unique) != 2:
        raise ValueError(f"目标列不是二分类，当前非缺失类别数={len(unique)}，类别={unique[:10]}")
    if set(unique) <= {0, 1}:
        return dev_df.copy(), val_df.copy(), target_col, 1, "目标列已经是 0/1。"

    positive_label = 1 if 1 in unique else sorted(unique, key=lambda x: str(x))[-1]
    work_col = "__smoke_target_binary__"
    dev = dev_df.copy()
    val = val_df.copy()
    dev[work_col] = (dev[target_col] == positive_label).astype(int)
    if target_col in val.columns:
        val[work_col] = (val[target_col] == positive_label).astype(int)
    return dev, val, work_col, 1, f"目标列已按阳性类别 {positive_label!r} 编码为 0/1。"


def choose_cv_strategy(y: pd.Series):
    counts = pd.Series(y).value_counts()
    if len(counts) != 2:
        return "holdout", 0, "目标类别不足 2 类，降级为 holdout。"
    minority = int(counts.min())
    if minority >= 5:
        return "stratified_kfold", 5, "使用 Stratified 5-fold CV + 独立测试集。"
    if minority >= 3:
        return "stratified_kfold", 3, "少数类样本不足 5，降级为 Stratified 3-fold CV。"
    return "holdout", 0, "少数类样本不足 3，降级为 holdout。"


def markdown_table(df: pd.DataFrame, max_rows: int = 20) -> str:
    if df is None or df.empty:
        return "无"
    try:
        return df.head(max_rows).to_markdown(index=False)
    except Exception:
        return "```\n" + df.head(max_rows).to_string(index=False) + "\n```"


def main() -> int:
    started = time.time()
    report_lines: list[str] = []
    errors: list[str] = []

    def log(message: str):
        print(message)
        report_lines.append(message)

    log("# 5.18 标准医学建模 Smoke Test")
    log("")
    log(f"- 测试时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"- Python: {sys.version.split()[0]} ({platform.platform()})")
    log(f"- pandas: {pd.__version__}")
    log(f"- numpy: {np.__version__}")
    log(f"- scikit-learn: {version_of('sklearn')}")
    log(f"- xgboost: {version_of('xgboost')}")
    log(f"- lightgbm: {version_of('lightgbm')}")
    log("")

    dev_df = pd.read_excel(DEV_PATH)
    val_df = pd.read_excel(VAL_PATH)
    log("## 数据读取结果")
    log(f"- 开发队列 shape: {dev_df.shape}")
    log(f"- 验证集 shape: {val_df.shape}")
    log(f"- 所有列名: {list(dev_df.columns)}")
    missing_top20 = dev_df.isna().mean().sort_values(ascending=False).head(20).reset_index()
    missing_top20.columns = ["column", "missing_rate"]
    log("")
    log("### 缺失率前 20")
    log(markdown_table(missing_top20, 20))
    log("")

    target_candidate = "Spondyloarthritis"
    log("## Target 检查结果")
    if target_candidate not in dev_df.columns:
        log(f"- 未找到默认测试 target: {target_candidate}")
        log(f"- 可用列名: {list(dev_df.columns)}")
        REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")
        return 0
    target_col = target_candidate
    log(f"- 使用 target: {target_col}")

    dev_model_df, val_model_df, modeling_target, positive_label, encode_note = encode_binary_target(dev_df, val_df, target_col)
    log(f"- {encode_note}")

    excluded_cols = obvious_non_model_columns(list(dev_df.columns), target_col)
    confirmed_feature_pool = [col for col in dev_df.columns if col not in excluded_cols and col != target_col]
    final_model_features = list(dict.fromkeys(confirmed_feature_pool))
    leakage_named = [col for col in final_model_features if any(t in str(col).lower() for t in ["response", "result", "diagnosis", "status"])]
    log("")
    log("## 特征流转检查")
    log(f"- 自动排除 ID/姓名/编号类列: {excluded_cols}")
    log(f"- final_model_features 数量: {len(final_model_features)}")
    log(f"- final_model_features 前 30 个: {final_model_features[:30]}")
    log(f"- 命中泄露风险关键词但未自动删除的变量数: {len(leakage_named)}")
    if target_col in final_model_features or modeling_target in final_model_features:
        raise AssertionError("target 被错误纳入 final_model_features")
    if not final_model_features:
        raise AssertionError("final_model_features 为空")

    y = dev_model_df[modeling_target]
    validation_strategy, cv_folds, cv_note = choose_cv_strategy(y)
    selected_models = ["Logistic Regression", "Random Forest", "SVM", "XGBoost", "LightGBM"]
    pool, optional_messages = get_model_pool(random_state=42, include_optional=True)
    model_status = pd.DataFrame([
        {"model": name, "available": pool.get(name) is not None}
        for name in [
            "Logistic Regression",
            "Random Forest",
            "XGBoost",
            "LightGBM",
            "SVM",
            "ExtraTrees",
            "GradientBoosting",
            "AdaBoost",
            "Decision Tree",
            "KNN",
            "GaussianNB",
        ]
    ])
    log("")
    log("## 模型池可用状态")
    log(markdown_table(model_status, 20))
    if optional_messages:
        log(f"- 可选依赖提示: {optional_messages}")
    log("")
    log("## CV 设置")
    log(f"- validation_strategy: {validation_strategy}")
    log(f"- cv_folds: {cv_folds}")
    log(f"- {cv_note}")

    result = compare_models(
        dev_model_df,
        final_model_features,
        modeling_target,
        model_names=selected_models,
        test_size=0.2,
        random_state=42,
        stratify=True,
        validation_strategy=validation_strategy,
        cv_folds=max(cv_folds, 3),
    )
    metrics_df = result["model_metrics"].copy()
    if metrics_df.empty:
        raise AssertionError(f"多模型训练没有成功模型，失败信息={result.get('failed_models')}")
    required_metric_cols = ["model", "train_auc", "test_auc", "test_acc", "test_sen", "test_spe", "test_f1", "auc_gap"]
    missing_metric_cols = [col for col in required_metric_cols if col not in metrics_df.columns]
    if missing_metric_cols:
        raise AssertionError(f"模型指标缺少字段: {missing_metric_cols}")
    metrics_df.to_csv(METRICS_CSV, index=False, encoding="utf-8-sig")
    log("")
    log("## 多模型训练结果表")
    log(markdown_table(metrics_df[required_metric_cols], 20))
    trained_names = list(result["trained_models"].keys())
    log(f"- 成功训练模型: {trained_names}")
    log(f"- 跳过/失败模型: {result.get('failed_models')}")

    rec_df = metrics_df.copy()
    if "cv_sen_mean" in rec_df.columns and rec_df["cv_sen_mean"].notna().any():
        rec_df = rec_df.sort_values(["cv_sen_mean", "cv_auc_mean", "test_auc"], ascending=[False, False, False])
    else:
        rec_df = rec_df.sort_values(["test_sen", "test_auc"], ascending=[False, False])
    best_model_name = rec_df.iloc[0]["model_name"]
    best_model = result["trained_models"][best_model_name]
    log(f"- 本次 smoke test 最佳模型: {best_model_name}")

    external_rows = []
    external_ok = False
    if modeling_target not in val_model_df.columns:
        external_rows.append({"status": "skipped", "reason": "验证集缺少目标列，无法计算外部验证指标。"})
    else:
        external_result = evaluate_external_with_pipeline(best_model, val_model_df, final_model_features, modeling_target, positive_label=positive_label)
        if not external_result.get("ok"):
            external_rows.append({
                "status": "skipped",
                "reason": "验证集缺少训练特征",
                "missing_features": external_result.get("missing_features"),
            })
        else:
            ext = external_result.get("metrics") or {}
            external_rows.append({
                "model": best_model_name,
                "external_auc": ext.get("AUC"),
                "external_acc": ext.get("ACC"),
                "external_sen": ext.get("Sen"),
                "external_spe": ext.get("Spe"),
                "external_f1": ext.get("F1"),
                "extra_columns_ignored": len(external_result.get("extra_columns") or []),
            })
            external_ok = True
    external_df = pd.DataFrame(external_rows)
    external_df.to_csv(EXTERNAL_CSV, index=False, encoding="utf-8-sig")
    log("")
    log("## 外部验证结果表")
    log(markdown_table(external_df, 20))

    best_artifacts = result.get("artifacts", {}).get(best_model_name, {})
    fi_raw = best_artifacts.get("feature_importance_df")
    fi = normalize_feature_importance_df(fi_raw, source_model=best_model_name)
    fi_required = ["feature", "importance", "abs_importance", "rank", "source_model", "importance_method"]
    fi_missing = [col for col in fi_required if col not in fi.columns]
    if fi_missing:
        raise AssertionError(f"特征重要性标准化后仍缺少字段: {fi_missing}")
    fi.to_csv(FI_CSV, index=False, encoding="utf-8-sig")
    log("")
    log("## 特征重要性 schema 检查结果")
    log(f"- 行数: {len(fi)}")
    log(f"- 缺失字段: {fi_missing}")
    log(markdown_table(fi[fi_required].head(20), 20))

    topk_candidates = build_safe_topk_candidates(len(fi))
    step_default = min(max(1, len(fi) // 5), max(len(fi), 1)) if len(fi) else 0
    topk_ok = bool(topk_candidates) and all(1 <= k <= len(fi) for k in topk_candidates) and step_default <= max(len(fi), 1)
    if len(fi) and not topk_ok:
        raise AssertionError("TopK 候选或步长默认值超过特征数量")
    log("")
    log("## TopK 安全检查结果")
    log(f"- n_features: {len(fi)}")
    log(f"- candidates: {topk_candidates}")
    log(f"- step_default: {step_default}")
    log(f"- 检查通过: {topk_ok}")

    fs_summary = []
    fs_logs = []
    rfe_df = pd.DataFrame()
    forward_df = pd.DataFrame()
    if len(final_model_features) >= 2:
        fs_features = final_model_features[: min(10, len(final_model_features))]
        fs_min = 2
        fs_max = min(10, len(fs_features))
        fs_cv = 3 if pd.Series(result["split"]["y_train"]).value_counts().min() >= 3 else 2
        try:
            estimator = pool["Logistic Regression"]
            pipeline, _, _ = build_model_pipeline("Logistic Regression", estimator, result["split"]["X_train"][fs_features])

            def fs_progress(event):
                stage = event.get("stage")
                if event.get("event") == "fold_complete":
                    fs_logs.append(
                        f"[{stage}] step={event.get('step_idx')}/{event.get('total_steps')} "
                        f"features={event.get('current_feature_count')} fold={event.get('fold_idx')}/{event.get('fold_total')}"
                    )
                elif event.get("event") == "step_complete":
                    metrics = event.get("metrics") or {}
                    fs_logs.append(
                        f"[{stage}] complete step={event.get('step_idx')}/{event.get('total_steps')} "
                        f"features={event.get('current_feature_count')} AUC={metrics.get('AUC')}"
                    )

            rfe_df, _ = run_rfe_selection(
                pipeline,
                result["split"]["X_train"][fs_features],
                result["split"]["y_train"],
                fs_features,
                min_features=fs_min,
                max_features=fs_max,
                target_metric="AUC",
                prefer_fewer=True,
                cv_folds=fs_cv,
                random_state=42,
                progress_callback=fs_progress,
            )
            forward_df, _ = run_forward_selection(
                pipeline,
                result["split"]["X_train"][fs_features],
                result["split"]["y_train"],
                fs_features,
                min_features=fs_min,
                max_features=fs_max,
                target_metric="AUC",
                prefer_fewer=True,
                cv_folds=fs_cv,
                random_state=42,
                progress_callback=fs_progress,
            )
            fs_summary.append({"method": "RFE", "rows": len(rfe_df), "status": "ok"})
            fs_summary.append({"method": "Forward", "rows": len(forward_df), "status": "ok"})
        except Exception as exc:
            errors.append(f"RFE/Forward lightweight test failed: {exc}")
            fs_summary.append({"method": "RFE+Forward", "rows": 0, "status": f"failed: {exc}"})
    else:
        fs_summary.append({"method": "RFE+Forward", "rows": 0, "status": "skipped: features < 2"})
    fs_summary_df = pd.DataFrame(fs_summary)
    log("")
    log("## RFE + Forward Selection 轻量测试结果")
    log(markdown_table(fs_summary_df, 10))
    log(f"- 进度日志条数: {len(fs_logs)}")
    log(f"- 进度日志样例: {fs_logs[:5]}")

    log("")
    log("## 输出文件")
    log(f"- model_metrics: {METRICS_CSV}")
    log(f"- external_metrics: {EXTERNAL_CSV}")
    log(f"- feature_importance: {FI_CSV}")
    log("")
    log("## 是否还有报错")
    log("无阻断报错。" if not errors else "\n".join(f"- {err}" for err in errors))
    log("")
    log("## 后续待修复问题清单")
    if errors:
        log("- 检查 RFE/Forward 轻量测试中的失败项。")
    else:
        log("- 暂未发现本轮指定问题仍复现。")
    log(f"- 总耗时: {time.time() - started:.2f} 秒")

    REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
