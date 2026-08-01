"""Asset helpers for the QiYan MedModel UI layer."""

import base64
import time
from pathlib import Path

import streamlit as st

from qiyan_ui.config import MASCOT_LOGO_PATH, MASCOT_PATH
from services import perf_service


@st.cache_data(show_spinner=False)
def image_data_uri(path_str):
    started_at = time.perf_counter()
    path = Path(path_str)
    if not path.exists() and path.name == MASCOT_LOGO_PATH.name:
        path = MASCOT_PATH
    path = Path(path)
    if not path.exists() or not path.is_file():
        return None
    try:
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    except OSError:
        return None
    suffix = path.suffix.lower().lstrip(".") or "png"
    mime = "jpeg" if suffix in {"jpg", "jpeg"} else suffix
    result = f"data:image/{mime};base64,{encoded}"
    perf_service.log_elapsed(f"image_data_uri.{path.name}", started_at)
    return result


def mascot_img_html(class_name="mascot-img", alt="QiYan MedModel mascot", path=None):
    uri = image_data_uri(str(path or MASCOT_LOGO_PATH))
    if not uri:
        return '<div class="mascot-fallback">启研智模<br/>QiYan MedModel</div>'
    return f'<img class="{class_name}" src="{uri}" alt="{alt}" />'
