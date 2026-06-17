#!/usr/bin/env python
"""Initialize the QiYan MedModel database."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from database.db import database_url
from src import platform_services as platform


def main() -> None:
    platform.initialize_database()
    print(f"数据库已初始化：{database_url()}")


if __name__ == "__main__":
    main()
