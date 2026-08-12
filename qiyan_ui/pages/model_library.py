import json

import pandas as pd
import streamlit as st


PUBLIC_METRIC_FIELDS = (
    "ACC",
    "Accuracy",
    "AUC",
    "ROC-AUC",
    "F1",
    "F1-score",
    "Precision",
    "Recall",
    "Sen",
    "Spe",
    "R2",
    "MAE",
    "RMSE",
    "test_acc",
    "test_auc",
)


def public_model_metrics(metrics):
    return {
        key: metrics.get(key)
        for key in PUBLIC_METRIC_FIELDS
        if isinstance(metrics.get(key), (int, float, bool))
    }


def public_model_detail(model):
    """Return the model-library detail whitelist for end users."""
    feature_columns = json.loads(model.get("feature_columns_json") or "[]")
    train_metrics = json.loads(model.get("train_metrics_json") or "{}")
    test_metrics = json.loads(model.get("test_metrics_json") or "{}")
    return {
        "模型ID": model["model_id"],
        "模型名称": model["model_name"],
        "模型类型": model["model_type"],
        "训练任务ID": model.get("task_id"),
        "训练数据文件": model.get("original_filename"),
        "sheet": model.get("selected_sheet_name"),
        "目标变量": model.get("target_column"),
        "阳性标签": model.get("positive_label"),
        "特征数量": len(feature_columns),
        "训练指标": public_model_metrics(train_metrics),
        "测试指标": public_model_metrics(test_metrics),
        "创建时间": model.get("created_at"),
    }


def render_model_library_page_ui(
    *,
    current_user_func,
    list_models_func,
    deactivate_model_func,
    render_dataframe_func,
    open_external_validation_func,
):
    user = current_user_func()
    models = list_models_func(user_id=user.get("id"), is_admin=False)
    st.markdown("## 我的模型库")
    if not models:
        st.info("暂无已保存模型。训练完成后开启保存选项，模型会出现在这里。")
        return
    rows = []
    for item in models:
        test_metrics = json.loads(item.get("test_metrics_json") or "{}")
        features = json.loads(item.get("feature_columns_json") or "[]")
        rows.append({
            "模型ID": item["model_id"],
            "模型名称": item["model_name"],
            "模型类型": item["model_type"],
            "训练时间": item["created_at"],
            "训练任务ID": item.get("task_id"),
            "训练数据": item.get("original_filename"),
            "目标变量": item.get("target_column"),
            "特征数": len(features),
            "AUC": test_metrics.get("test_auc") or test_metrics.get("ROC-AUC") or test_metrics.get("AUC"),
            "Accuracy": test_metrics.get("test_acc") or test_metrics.get("Accuracy") or test_metrics.get("ACC"),
        })
    render_dataframe_func(pd.DataFrame(rows), key="model_library_table", height=320, hide_index=True)
    selected = st.selectbox("查看模型详情", models, format_func=lambda row: f"{row['model_id']} · {row['model_name']} · {row.get('target_column') or ''}", key="model_library_selected")
    if selected:
        feature_columns = json.loads(selected.get("feature_columns_json") or "[]")
        st.markdown("### 模型详情")
        st.json(public_model_detail(selected))
        with st.expander("查看特征列表", expanded=False):
            st.write(feature_columns)
        c1, c2 = st.columns(2)
        with c1:
            st.button(
                "用于外部验证",
                key="model_library_use_external",
                type="primary",
                on_click=open_external_validation_func,
                args=(selected["model_id"],),
            )
        with c2:
            st.button(
                "停用模型记录",
                key="model_library_deactivate",
                on_click=deactivate_model_func,
                args=(selected["model_id"],),
                kwargs={"user_id": user.get("id"), "is_admin": False},
            )
