#!/usr/bin/env python
"""End-to-end local verification for Chinese data and platform services."""

import os
import shutil
import sys
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import get_excel_sheet_names, load_uploaded_file
from src.standard_modeling import compare_models
from src import platform_services as platform

try:
    import docx  # noqa: F401
except ImportError:
    from lxml import etree  # noqa: F401 - keep the compatible project binary loaded for python-docx
    bundled_site = Path(
        r"C:\Users\26514\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\Lib\site-packages"
    )
    if bundled_site.exists():
        sys.path.insert(0, str(bundled_site))

from src.export_utils import export_results_to_excel, generate_word_report


class Uploaded(BytesIO):
    def __init__(self, path):
        super().__init__(Path(path).read_bytes())
        self.name = Path(path).name


def build_chinese_df(n=96):
    rng = np.random.default_rng(42)
    crp = rng.normal(10, 4, n).clip(0.5)
    age = rng.integers(30, 82, n)
    sex = rng.choice(["男", "女"], n)
    probability = 1 / (1 + np.exp(-((crp - 10) / 2 + (age - 55) / 18)))
    outcome = np.where(rng.random(n) < probability, "有效", "无效")
    return pd.DataFrame({"年龄": age, "性别": sex, "CRP": crp.round(2), "治疗结局": outcome})


def verify_data_and_model(out_dir):
    df = build_chinese_df()
    xlsx_path = out_dir / "测试数据_中文.xlsx"
    utf_path = out_dir / "测试数据_utf8sig.csv"
    gbk_path = out_dir / "测试数据_gbk.csv"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        pd.DataFrame({"说明": ["非分析 sheet"]}).to_excel(writer, sheet_name="说明", index=False)
        df.to_excel(writer, sheet_name="临床数据", index=False)
    df.to_csv(utf_path, index=False, encoding="utf-8-sig")
    df.to_csv(gbk_path, index=False, encoding="gbk")

    workbook = Uploaded(xlsx_path)
    assert get_excel_sheet_names(workbook) == ["说明", "临床数据"]
    loaded_xlsx = load_uploaded_file(workbook, sheet_name="临床数据")
    assert loaded_xlsx.attrs["selected_sheet_name"] == "临床数据"
    assert list(loaded_xlsx.columns) == ["年龄", "性别", "CRP", "治疗结局"]
    assert set(loaded_xlsx["治疗结局"]) == {"有效", "无效"}
    for path in [utf_path, gbk_path]:
        loaded_csv = load_uploaded_file(Uploaded(path))
        assert list(loaded_csv.columns) == ["年龄", "性别", "CRP", "治疗结局"]
        assert set(loaded_csv["治疗结局"]) == {"有效", "无效"}

    model_df = loaded_xlsx.copy()
    model_df["治疗结局_编码"] = (model_df["治疗结局"] == "有效").astype(int)
    result = compare_models(
        model_df, ["年龄", "性别", "CRP"], "治疗结局_编码",
        model_names=["Logistic Regression", "Random Forest"],
        validation_strategy="stratified_kfold", cv_folds=3,
    )
    assert not result["model_metrics"].empty
    best = result["model_metrics"].sort_values("test_auc", ascending=False).iloc[0]["model_name"]
    artifact = result["artifacts"][best]
    predictions = artifact["result_df"].copy()
    predictions["真实标签"] = predictions["y_true"].map({0: "无效", 1: "有效"})
    predictions["预测标签"] = predictions["y_pred"].map({0: "无效", 1: "有效"})
    cm = artifact["confusion_matrix_df"].copy()
    cm.index, cm.columns = ["真实_无效", "真实_有效"], ["预测_无效", "预测_有效"]
    excel_path = out_dir / "中文建模结果.xlsx"
    word_path = out_dir / "中文医学分析报告.docx"
    export_results_to_excel(
        str(excel_path), result_df=predictions, confusion_matrix_df=cm,
        feature_importance_df=artifact["feature_importance_df"],
        initial_model_metrics_df=result["model_metrics"],
    )
    generate_word_report(
        str(word_path),
        dataset_info={"filename": "测试数据_中文.xlsx", "sheet_name": "临床数据", "sample_count": len(df), "feature_count": 3, "target": "治疗结局"},
        task_info={"task_type": "分类", "class_distribution": "有效 / 无效"},
        metrics=artifact["metrics"],
        feature_importance_df=artifact["feature_importance_df"],
        target_column="治疗结局",
        feature_columns=["年龄", "性别", "CRP"],
        final_feature_columns=["年龄", "性别", "CRP"],
        final_model_name=best,
        medical_context={"阳性类别含义": "有效"},
    )
    assert excel_path.exists() and word_path.exists()
    exported_predictions = pd.read_excel(excel_path, sheet_name="predictions")
    assert {"真实标签", "预测标签"}.issubset(exported_predictions.columns)
    assert set(exported_predictions["真实标签"]).issubset({"有效", "无效"})
    with zipfile.ZipFile(word_path) as docx_zip:
        document_xml = docx_zip.read("word/document.xml").decode("utf-8")
    assert "测试数据_中文.xlsx" in document_xml and "治疗结局" in document_xml and "阳性类别含义" in document_xml
    return xlsx_path, excel_path, word_path, best


def verify_platform_services(out_dir):
    os.environ["APP_DB_PATH"] = str(out_dir / "平台测试.db")
    os.environ["APP_ENV"] = "development"
    os.environ["DEV_AUTH_CODE"] = "246810"
    platform.initialize_database()
    user = platform.create_user("researcher", "Password123", email="research@example.com", phone="13800138000")
    send = platform.send_verification_code(user["id"], "email")
    assert send["development_code"] == "246810"
    verified = platform.consume_verification_code(user["id"], "email", "246810")
    assert verified["email_verified"] == 1
    assert platform.authenticate("researcher", "Password123")["id"] == user["id"]

    phone_only = platform.create_user("sms_user", "Password123", phone="13900139000")
    os.environ["APP_ENV"] = "production"
    os.environ.pop("SMS_PROVIDER", None)
    try:
        platform.send_verification_code(phone_only["id"], "phone")
        raise AssertionError("生产短信缺少配置应失败")
    except RuntimeError as exc:
        assert "认证服务未配置" in str(exc)

    admin = platform.create_user("admin", "AdminPass123", email="admin@example.com", role="admin", verified=True)
    task_id = platform.create_task(
        user["id"], task_name="中文测试任务", task_type="标准建模", original_filename="测试数据_中文.xlsx",
        safe_storage_filename="safe.xlsx", selected_sheet_name="临床数据", target_column="治疗结局",
        target_labels_summary="有效: 50；无效: 46", feature_count=3, model_candidates=["Logistic Regression"],
    )
    platform.update_task(task_id, user["id"], status="running", progress=50, event_type="模型训练开始", message="训练中")
    platform.update_task(task_id, user["id"], status="succeeded", progress=100, event_type="模型训练完成", message="完成", selected_model="Logistic Regression")
    assert platform.list_tasks(user["id"])[0]["status"] == "succeeded"
    assert any(task["id"] == task_id for task in platform.list_tasks(admin["id"], is_admin=True))
    feedback_id = platform.submit_feedback(user["id"], "功能建议", "希望增加数据字典导出", "research@example.com", "报告", task_id)
    platform.update_feedback(feedback_id, "已处理", "已记录")
    assert platform.list_feedback()[0]["status"] == "已处理"


def main():
    out_dir = ROOT / "test_outputs" / "中文平台验证"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    xlsx_path, excel_path, word_path, best = verify_data_and_model(out_dir)
    verify_platform_services(out_dir)
    print("PASS: 中文 Excel/CSV、真实训练、Excel/Word 导出、认证/任务/反馈服务验证通过。")
    print(f"最佳模型: {best}")
    print(f"输入文件: {xlsx_path}")
    print(f"结果文件: {excel_path}")
    print(f"报告文件: {word_path}")


if __name__ == "__main__":
    main()
