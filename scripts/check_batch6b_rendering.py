"""Low-cost structural checks for Batch 6B fragment and static rendering."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app.py"
DASHBOARD_PATH = PROJECT_ROOT / "qiyan_ui" / "pages" / "dashboard.py"
SOURCE_HERO = PROJECT_ROOT / "assets" / "dashboard" / "qiyan_dashboard_hero_illustration.png"
STATIC_HERO = PROJECT_ROOT / "static" / "dashboard" / "qiyan_dashboard_hero_illustration.png"
STATIC_URL = "/app/static/dashboard/qiyan_dashboard_hero_illustration.png"


def decorated_fragment_names(source: str) -> set[str]:
    tree = ast.parse(source)
    names: set[str] = set()
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            if (
                isinstance(decorator, ast.Attribute)
                and isinstance(decorator.value, ast.Name)
                and decorator.value.id == "st"
                and decorator.attr == "fragment"
            ):
                names.add(node.name)
    return names


def has_training_result_rerun_contract(source: str) -> bool:
    tree = ast.parse(source)
    render_job_status = next(
        (
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "render_job_status"
        ),
        None,
    )
    if render_job_status is None:
        return False

    for node in ast.walk(render_job_status):
        if not isinstance(node, ast.If):
            continue
        loads_training_result = any(
            isinstance(candidate, ast.Call)
            and isinstance(candidate.func, ast.Name)
            and candidate.func.id == "load_training_job_result_into_session"
            for candidate in ast.walk(node.test)
        )
        reruns_on_success = any(
            isinstance(candidate, ast.Call)
            and isinstance(candidate.func, ast.Attribute)
            and isinstance(candidate.func.value, ast.Name)
            and candidate.func.value.id == "st"
            and candidate.func.attr == "rerun"
            for statement in node.body
            for candidate in ast.walk(statement)
        )
        if loads_training_result and reruns_on_success:
            return True
    return False


def main() -> int:
    app_source = APP_PATH.read_text(encoding="utf-8")
    dashboard_source = DASHBOARD_PATH.read_text(encoding="utf-8")
    ui_config_source = (PROJECT_ROOT / "qiyan_ui" / "config.py").read_text(encoding="utf-8")
    config_source = (PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")

    fragments = decorated_fragment_names(app_source)
    assert {"render_navigation_fragment", "render_interactive_content"} <= fragments
    assert 'enableStaticServing = true' in config_source
    assert STATIC_URL in ui_config_source
    assert "DASHBOARD_HERO_STATIC_URL" in dashboard_source
    assert 'width="654"' in dashboard_source
    assert 'height="585"' in dashboard_source
    assert 'fetchpriority="high"' in dashboard_source
    assert "st.image" not in dashboard_source
    assert STATIC_HERO.is_file()
    assert hashlib.sha256(SOURCE_HERO.read_bytes()).digest() == hashlib.sha256(STATIC_HERO.read_bytes()).digest()
    assert [path.relative_to(PROJECT_ROOT / "static").as_posix() for path in (PROJECT_ROOT / "static").rglob("*") if path.is_file()] == [
        "dashboard/qiyan_dashboard_hero_illustration.png"
    ]
    assert has_training_result_rerun_contract(app_source)

    print("Batch 6B fragment/static rendering checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
