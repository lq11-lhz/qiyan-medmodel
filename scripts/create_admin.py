#!/usr/bin/env python
"""Create a QiYan MedModel administrator account."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sqlalchemy import inspect

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from database.db import database_url, engine
from services import auth_service


def main() -> None:
    parser = argparse.ArgumentParser(description="创建启研智模管理员账号")
    parser.add_argument("--account-id", help="可选；不传则自动生成 QY + 8 位数字")
    parser.add_argument("--username", required=True, help="管理员用户名 / 昵称")
    parser.add_argument("--email", required=True, help="管理员邮箱")
    parser.add_argument("--password", required=True, help="管理员登录密码，至少 8 位")
    args = parser.parse_args()

    if not inspect(engine).has_table("users"):
        print("users 表不存在，请先运行：python scripts/init_db.py", file=sys.stderr)
        print(f"当前 DATABASE_URL：{database_url()}", file=sys.stderr)
        raise SystemExit(1)

    try:
        user = auth_service.create_admin(
            args.username,
            args.password,
            email=args.email,
            account_id=args.account_id,
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc

    print("管理员账号创建成功")
    print(f"启研账号：{user['account_id']}")
    print(f"邮箱：{user['email']}")
    print(f"角色：{user['role']}")


if __name__ == "__main__":
    main()
