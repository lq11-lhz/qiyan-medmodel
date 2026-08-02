"""Task history page rendering for QiYan MedModel."""

import html

import pandas as pd
import streamlit as st

from services.error_service import public_task_error_message, public_task_event_message


_STATUS_LABELS = {
    "pending": "等待中",
    "running": "运行中",
    "succeeded": "已完成",
    "failed": "失败",
    "cancelled": "已取消",
}


def _display_value(value):
    if value is None:
        return "—"
    try:
        if pd.isna(value):
            return "—"
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return text or "—"


def _status_label(value):
    status = _display_value(value)
    return _STATUS_LABELS.get(status, "未知状态")


def _status_tone(value):
    status = _display_value(value)
    return status if status in _STATUS_LABELS else "unknown"


def _progress_value(value):
    try:
        progress = float(value)
    except (TypeError, ValueError):
        return 0
    if pd.isna(progress):
        return 0
    return max(0, min(100, int(round(progress))))


def _format_utc_time(value):
    timestamp = pd.to_datetime(value, errors="coerce")
    if pd.isna(timestamp):
        return "—"
    return timestamp.strftime("%Y-%m-%d %H:%M UTC")


def _format_duration(value):
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return "—"
    if pd.isna(seconds):
        return "—"
    return f"{round(seconds, 2):g} 秒"


def _build_task_dataframe(tasks):
    rows = []
    for task in tasks:
        progress = _progress_value(task.get("progress"))
        rows.append(
            {
                "任务名称": _display_value(task.get("task_name")),
                "建模模式": _display_value(task.get("task_type")),
                "数据文件": _display_value(task.get("original_filename")),
                "研究结局": _display_value(task.get("target_column")),
                "状态": _status_label(task.get("status")),
                "进度": f"{progress}%",
                "创建时间": _format_utc_time(task.get("created_at")),
            }
        )
    return pd.DataFrame(rows)


def _render_stats_strip(tasks):
    statuses = [task.get("status") for task in tasks]
    stats = (
        ("全部任务", len(tasks)),
        ("已完成", statuses.count("succeeded")),
        ("进行中", sum(status in {"pending", "running"} for status in statuses)),
        ("需关注", sum(status in {"failed", "cancelled"} for status in statuses)),
    )
    items = "".join(
        (
            '<div class="qiyan-history-stat">'
            f'<span class="qiyan-history-stat-value">{value}</span>'
            f'<span class="qiyan-history-stat-label">{html.escape(label)}</span>'
            "</div>"
        )
        for label, value in stats
    )
    st.markdown(
        f'<div class="qiyan-history-stats-strip">{items}</div>',
        unsafe_allow_html=True,
    )


def _render_task_summary(task):
    progress = _progress_value(task.get("progress"))
    report_state = "已生成记录" if _display_value(task.get("report_path")) != "—" else "暂无记录"
    task_name = html.escape(_display_value(task.get("task_name")))
    status = html.escape(_status_label(task.get("status")))
    summary_items = (
        ("任务编号", task.get("id")),
        ("建模模式", task.get("task_type")),
        ("数据文件", task.get("original_filename")),
        ("数据表", task.get("selected_sheet_name")),
        ("研究结局", task.get("target_column")),
        ("使用模型", task.get("selected_model")),
        ("总耗时", _format_duration(task.get("duration_seconds"))),
        ("创建时间", _format_utc_time(task.get("created_at"))),
    )
    cells = "".join(
        (
            '<div class="qiyan-history-summary-item">'
            f'<span class="qiyan-history-summary-label">{html.escape(label)}</span>'
            f'<span class="qiyan-history-summary-value">{html.escape(_display_value(value))}</span>'
            "</div>"
        )
        for label, value in summary_items
    )
    st.markdown(
        f"""
        <section class="qiyan-history-summary">
            <div class="qiyan-history-summary-head">
                <div>
                    <span class="qiyan-history-eyebrow">当前任务</span>
                    <h2>{task_name}</h2>
                </div>
                <div class="qiyan-history-current-status-group">
                    <span class="qiyan-history-status qiyan-history-status-{_status_tone(task.get('status'))}">{status}</span>
                    <span class="qiyan-history-report-state">报告：{html.escape(report_state)}</span>
                </div>
            </div>
            <div class="qiyan-history-progress-head">
                <span>任务进度</span><strong>{progress}%</strong>
            </div>
            <div class="qiyan-history-progress-track"><span style="width: {progress}%"></span></div>
            <div class="qiyan-history-summary-grid">{cells}</div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def _render_event_timeline(events_df):
    st.markdown(
        """
        <div class="qiyan-history-section-heading qiyan-history-event-heading">
            <div><span class="qiyan-history-eyebrow">过程追踪</span><h2>任务事件</h2></div>
            <p>按发生顺序记录任务运行阶段与进度变化。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if events_df.empty:
        st.markdown(
            '<div class="qiyan-history-events-empty">该任务暂时没有可展示的事件记录。</div>',
            unsafe_allow_html=True,
        )
        return

    event_html_parts = []
    for _, event in events_df.iterrows():
        safe_title = html.escape(str(_display_value(event.get("event_type"))))
        public_message = public_task_event_message(
            event.get("event_type"), event.get("message")
        )
        safe_message = html.escape(str(_display_value(public_message)))
        safe_time = html.escape(str(_format_utc_time(event.get("created_at"))))
        safe_progress = html.escape(str(_progress_value(event.get("progress"))))
        safe_duration = html.escape(str(_format_duration(event.get("阶段耗时（秒）"))))
        event_html_parts.append(
            '<div class="qiyan-history-event">'
            '<span class="qiyan-history-event-dot"></span>'
            '<div class="qiyan-history-event-main">'
            '<div class="qiyan-history-event-topline">'
            f"<strong>{safe_title}</strong>"
            f"<time>{safe_time}</time>"
            "</div>"
            f"<p>{safe_message}</p>"
            '<div class="qiyan-history-event-meta">'
            f"<span>进度 {safe_progress}%</span>"
            f"<span>阶段耗时 {safe_duration}</span>"
            "</div>"
            "</div>"
            "</div>"
        )
    timeline_html = (
        '<div class="qiyan-history-timeline">'
        + "".join(event_html_parts)
        + "</div>"
    )
    st.html(timeline_html)


def render_task_history_page(
    *,
    current_user_func,
    list_tasks_func,
    list_task_events_func,
    render_dataframe_func,
):
    st.markdown('<div class="qiyan-history-page-marker"></div>', unsafe_allow_html=True)
    with st.container(key="history_page"):
        st.markdown(
            """
            <header class="qiyan-history-header">
                <span class="qiyan-history-kicker">QiYan MedModel / 任务中心</span>
                <h1>我的任务历史</h1>
                <p>查看建模任务状态、分析进度与历史记录。</p>
            </header>
            """,
            unsafe_allow_html=True,
        )

        tasks = [
            {
                **task,
                "error_message": public_task_error_message(
                    task.get("status"), task.get("error_message")
                ),
            }
            for task in list_tasks_func(current_user_func()["id"])
        ]
        if not tasks:
            st.markdown(
                """
                <section class="qiyan-history-empty-state">
                    <span class="qiyan-history-empty-mark">00</span>
                    <h2>尚无建模任务记录</h2>
                    <p>完成一次建模后，任务状态和分析进度会显示在这里。</p>
                </section>
                """,
                unsafe_allow_html=True,
            )
            return

        with st.container(key="history_tasks_panel"):
            st.markdown(
                """
                <div class="qiyan-history-section-heading">
                    <div><span class="qiyan-history-eyebrow">任务概览</span><h2>建模任务</h2></div>
                    <p>任务状态与进度以平台当前记录为准。</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            _render_stats_strip(tasks)
            st.html('<div class="qiyan-history-table-gap" aria-hidden="true"></div>')
            task_df = _build_task_dataframe(tasks)
            table_height = min(340, max(160, 38 + len(task_df) * 42))
            render_dataframe_func(
                task_df,
                key="my_task_history",
                height=table_height,
                hide_index=True,
            )

            st.markdown(
                """
                <div class="qiyan-history-detail-prompt">
                    <span class="qiyan-history-eyebrow">任务选择</span>
                    <h2>查看任务详情</h2>
                </div>
                """,
                unsafe_allow_html=True,
            )
            tasks_by_id = {task["id"]: task for task in tasks}
            chosen = st.selectbox(
                "查看任务事件",
                [task["id"] for task in tasks],
                format_func=lambda tid: (
                    f"任务 #{tid}｜{_display_value(tasks_by_id[tid].get('task_name'))} · "
                    f"{_display_value(tasks_by_id[tid].get('original_filename'))}"
                ),
                label_visibility="collapsed",
            )

        events = list_task_events_func(chosen)
        events_df = pd.DataFrame(events)
        if not events_df.empty:
            timestamps = pd.to_datetime(events_df["created_at"], errors="coerce")
            events_df["阶段耗时（秒）"] = timestamps.diff().dt.total_seconds().fillna(0).round(2)

        with st.container(key="history_detail_panel"):
            _render_task_summary(tasks_by_id[chosen])
            _render_event_timeline(events_df)
