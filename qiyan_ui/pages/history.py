"""Task history page rendering for QiYan MedModel."""

import pandas as pd
import streamlit as st


def render_task_history_page(
    *,
    current_user_func,
    list_tasks_func,
    list_task_events_func,
    render_dataframe_func,
):
    st.markdown("## 我的任务历史")
    tasks = list_tasks_func(current_user_func()["id"])
    if not tasks:
        st.info("尚无建模任务记录。开始一次建模后，状态和结果入口会显示在这里。")
        return

    columns = [
        "id",
        "task_name",
        "task_type",
        "original_filename",
        "selected_sheet_name",
        "target_column",
        "selected_model",
        "status",
        "progress",
        "created_at",
        "duration_seconds",
        "report_path",
    ]
    render_dataframe_func(
        pd.DataFrame(tasks)[[column for column in columns if column in tasks[0]]],
        key="my_task_history",
        height=340,
        hide_index=True,
    )

    chosen = st.selectbox(
        "查看任务事件",
        [task["id"] for task in tasks],
        format_func=lambda tid: f"任务 #{tid}",
    )
    events = list_task_events_func(chosen)
    events_df = pd.DataFrame(events)
    if not events_df.empty:
        timestamps = pd.to_datetime(events_df["created_at"], errors="coerce")
        events_df["阶段耗时（秒）"] = timestamps.diff().dt.total_seconds().fillna(0).round(2)
    render_dataframe_func(events_df, key="my_task_events", height=270, hide_index=True)
