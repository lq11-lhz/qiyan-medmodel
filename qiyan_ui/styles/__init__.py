"""Centralized stylesheet injection for the QiYan Streamlit UI."""

from pathlib import Path

import streamlit as st


_STYLE_FILES = (
    "base.css",
    "auth.css",
    "sidebar.css",
    "dashboard.css",
    "guide.css",
    "workflow.css",
    "history.css",
    "feedback.css",
)


def inject_qiyan_styles():
    styles_dir = Path(__file__).resolve().parent
    css = "\n".join((styles_dir / file_name).read_text(encoding="utf-8") for file_name in _STYLE_FILES)
    st.markdown(f"<style>\n{css}\n</style>", unsafe_allow_html=True)
