import json

import pandas as pd
import streamlit as st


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
        train_metrics = json.loads(selected.get("train_metrics_json") or "{}")
        test_metrics = json.loads(selected.get("test_metrics_json") or "{}")
        st.markdown("### 模型详情")
        st.json({
            "模型ID": selected["model_id"],
            "模型类型": selected["model_type"],
            "训练任务ID": selected.get("task_id"),
            "训练数据文件": selected.get("original_filename"),
            "sheet": selected.get("selected_sheet_name"),
            "目标变量": selected.get("target_column"),
            "阳性标签": selected.get("positive_label"),
            "特征数量": len(feature_columns),
            "训练指标": train_metrics,
            "测试指标": test_metrics,
            "模型文件": selected.get("model_artifact_path"),
            "metadata": selected.get("metadata_path"),
            "创建时间": selected.get("created_at"),
        })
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
