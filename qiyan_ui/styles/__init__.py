"""Centralized stylesheet injection for the QiYan Streamlit UI."""

import time
from functools import lru_cache
from pathlib import Path

import streamlit as st

from services import perf_service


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


@lru_cache(maxsize=1)
def _load_css_bundle() -> str:
    styles_dir = Path(__file__).resolve().parent
    return "\n".join((styles_dir / file_name).read_text(encoding="utf-8") for file_name in _STYLE_FILES)


def inject_qiyan_styles():
    read_started = time.perf_counter()
    try:
        css = _load_css_bundle()
    finally:
        perf_service.log_elapsed("css.read", read_started)
    inject_started = time.perf_counter()
    try:
        st.markdown(f"<style>\n{css}\n</style>", unsafe_allow_html=True)
    finally:
        perf_service.log_elapsed("css.inject", inject_started)
