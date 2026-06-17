from __future__ import annotations

import importlib
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from database.db import database_url, load_env_file
from services import storage_service


REQUIRED_MODULES = [
    ("streamlit", "streamlit"),
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("sklearn", "scikit-learn"),
    ("scipy", "scipy"),
    ("joblib", "joblib"),
    ("openpyxl", "openpyxl"),
    ("docx", "python-docx"),
    ("sqlalchemy", "SQLAlchemy"),
    ("matplotlib", "matplotlib"),
]


def ok(message: str) -> None:
    print(f"[OK] {message}")


def fail(message: str) -> None:
    print(f"[FAIL] {message}")
    raise SystemExit(1)


def check_import(module_name: str, package_name: str) -> None:
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        fail(f"missing or broken dependency {package_name}: {exc}")
    version = getattr(module, "__version__", "unknown")
    ok(f"{package_name} importable, version={version}")


def check_storage_writable() -> None:
    info = storage_service.build_job_output_dir(user_id=0, job_id="ENV_CHECK")
    folder = Path(info["local_path"])
    test_file = folder / ".write_check"
    test_file.write_text("ok", encoding="utf-8")
    if test_file.read_text(encoding="utf-8") != "ok":
        fail(f"storage write check failed: {test_file}")
    test_file.unlink(missing_ok=True)
    ok(f"storage writable: {folder}")


def check_database_writable() -> None:
    url = database_url()
    if not url.startswith("sqlite:///"):
        ok(f"non-sqlite DATABASE_URL configured: {url.split(':', 1)[0]}://...")
        return
    db_path = Path(url.replace("sqlite:///", "", 1))
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS env_check (id INTEGER PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO env_check(value) VALUES ('ok')")
        conn.execute("DELETE FROM env_check")
    ok(f"database writable: {db_path}")


def check_project_imports() -> None:
    for module_name in [
        "services.report_service",
        "services.training_modes",
        "school_worker.executor",
        "cloud_app.jobs",
    ]:
        importlib.import_module(module_name)
        ok(f"{module_name} importable")


def main() -> None:
    os.chdir(ROOT)
    load_env_file(ROOT / ".env")
    print(f"Python: {sys.version.split()[0]}")
    if sys.version_info < (3, 10):
        fail("Python 3.10+ is recommended for this project")
    ok("Python version is acceptable")
    for module_name, package_name in REQUIRED_MODULES:
        check_import(module_name, package_name)
    check_storage_writable()
    check_database_writable()
    check_project_imports()
    with tempfile.TemporaryDirectory() as tmp:
        ok(f"temporary directory writable: {tmp}")
    print("Environment check passed.")


if __name__ == "__main__":
    main()
