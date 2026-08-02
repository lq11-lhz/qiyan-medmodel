from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
import sqlite3
import threading
from datetime import datetime, timedelta, timezone

from sqlalchemy.exc import IntegrityError

from database.db import database_url, engine, get_session
from database.models import User, VerificationCode, create_all, utc_now
from database.repositories import (
    find_user_for_login,
    get_user_by_account_id,
    get_user_by_email,
    get_user_by_phone,
    latest_code,
)
from services.email_service import SMTP_CONFIG_ERROR, send_email_code, smtp_configured
from services.runtime_config import get_auth_code_secret
from services.sms_service import send_sms_code, sms_enabled


_AUTH_BUSINESS_MESSAGES = {
    "password_too_short": "密码至少需要 8 位。",
    "invalid_email": "请输入有效的邮箱。",
    "sms_registration_disabled": "短信认证暂未启用，请使用邮箱注册。",
    "email_already_registered": "该邮箱已注册，请直接登录。",
    "phone_already_registered": "该手机号已注册，请直接登录。",
    "sms_login_disabled": "短信认证暂未启用，请使用账号密码登录。",
    "phone_not_registered": "该手机号尚未注册，请先注册账号。",
    "phone_not_verified": "该手机号尚未完成认证，请先使用账号密码登录后到个人中心绑定。",
    "code_rate_limited": "验证码发送过于频繁，请在 60 秒后重试。",
    "contact_already_registered": "该邮箱或手机号已注册，请直接登录。",
    "username_required": "请输入用户名 / 昵称。",
    "password_mismatch": "两次输入的密码不一致。",
    "registration_expired": "注册会话已失效，请重新注册。",
    "username_taken": "该用户名已被使用，请换一个。",
    "invalid_credentials": "账号或密码错误。",
    "verification_required": "请先完成邮箱或手机号认证。",
    "code_expired": "验证码不存在或已过期，请重新发送。",
    "code_invalid": "验证码错误。",
    "account_id_taken": "该启研账号已存在。",
    "email_taken": "该邮箱已存在。",
    "phone_taken": "该手机号已存在。",
    "admin_identity_taken": "管理员账号、用户名、邮箱或手机号已存在。",
}


class AuthBusinessError(ValueError):
    """Expected authentication outcome identified by a controlled code."""

    def __init__(self, code: str):
        if code not in _AUTH_BUSINESS_MESSAGES:
            raise ValueError("Unknown authentication business error code.")
        self.code = code
        self.public_message = _AUTH_BUSINESS_MESSAGES[code]
        super().__init__(self.public_message)


_INIT_LOCK = threading.Lock()
_INITIALIZED_DATABASES: set[str] = set()


def init_database() -> None:
    key = database_url()
    if key in _INITIALIZED_DATABASES:
        return
    with _INIT_LOCK:
        if key in _INITIALIZED_DATABASES:
            return
        _initialize_database_schema()
        _INITIALIZED_DATABASES.add(key)


def _initialize_database_schema() -> None:
    create_all(engine)
    _migrate_existing_sqlite()


def _sqlite_path() -> str | None:
    url = database_url()
    if url.startswith("sqlite:///"):
        return url.replace("sqlite:///", "", 1)
    return None


def _migrate_existing_sqlite() -> None:
    path = _sqlite_path()
    if not path or not os.path.exists(path):
        return
    with sqlite3.connect(path) as conn:
        conn.execute("PRAGMA foreign_keys=OFF")
        cols = {row[1] for row in conn.execute("PRAGMA table_info(users)").fetchall()}
        if "account_id" not in cols:
            conn.execute("ALTER TABLE users ADD COLUMN account_id TEXT")
        if "updated_at" not in cols:
            conn.execute("ALTER TABLE users ADD COLUMN updated_at TEXT")
        if "is_active" not in cols:
            conn.execute("ALTER TABLE users ADD COLUMN is_active INTEGER NOT NULL DEFAULT 1")
        if "username" in cols:
            rows = conn.execute("SELECT id FROM users WHERE account_id IS NULL OR account_id=''").fetchall()
            for (user_id,) in rows:
                conn.execute("UPDATE users SET account_id=?, updated_at=COALESCE(updated_at, created_at) WHERE id=?", (_generate_account_id_sqlite(conn), user_id))
        user_info = conn.execute("PRAGMA table_info(users)").fetchall()
        if any(row[1] == "username" and row[3] for row in user_info):
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users_new (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    account_id TEXT NOT NULL UNIQUE,
                    username TEXT UNIQUE,
                    email TEXT UNIQUE,
                    phone TEXT UNIQUE,
                    password_hash TEXT NOT NULL,
                    email_verified INTEGER NOT NULL DEFAULT 0,
                    phone_verified INTEGER NOT NULL DEFAULT 0,
                    role TEXT NOT NULL DEFAULT 'user',
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at DATETIME NOT NULL,
                    updated_at DATETIME NOT NULL,
                    last_login_at DATETIME
                );
                INSERT INTO users_new
                    (id, account_id, username, email, phone, password_hash, email_verified, phone_verified, role, is_active, created_at, updated_at, last_login_at)
                SELECT id, account_id, username, email, phone, password_hash, email_verified, phone_verified, role, is_active, created_at, COALESCE(updated_at, created_at), last_login_at
                FROM users;
                DROP TABLE users;
                ALTER TABLE users_new RENAME TO users;
                """
            )
        conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS ux_users_account_id ON users(account_id)")
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        code_info = conn.execute("PRAGMA table_info(verification_codes)").fetchall()
        if "verification_codes" in tables and any(row[1] == "user_id" and row[3] for row in code_info):
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS verification_codes_new (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER REFERENCES users(id),
                    target_type TEXT NOT NULL,
                    target_value TEXT NOT NULL,
                    code_hash TEXT NOT NULL,
                    purpose TEXT NOT NULL,
                    expires_at DATETIME NOT NULL,
                    consumed_at DATETIME,
                    created_at DATETIME NOT NULL,
                    send_status TEXT NOT NULL,
                    provider_response_summary TEXT
                );
                INSERT INTO verification_codes_new
                    (id, user_id, target_type, target_value, code_hash, purpose, expires_at, consumed_at, created_at, send_status, provider_response_summary)
                SELECT id, user_id, target_type, target_value, code_hash, purpose, expires_at, consumed_at, created_at, send_status, provider_response_summary
                FROM verification_codes;
                DROP TABLE verification_codes;
                ALTER TABLE verification_codes_new RENAME TO verification_codes;
                """
            )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_codes_target_created ON verification_codes(target_type, target_value, purpose, created_at)")
        conn.execute("PRAGMA foreign_keys=ON")


def _generate_account_id_sqlite(conn) -> str:
    for _ in range(10):
        candidate = "QY" + "".join(str(secrets.randbelow(10)) for _ in range(8))
        if not conn.execute("SELECT 1 FROM users WHERE account_id=?", (candidate,)).fetchone():
            return candidate
    raise RuntimeError("平台账号生成失败，请稍后重试")


def user_to_dict(user: User | None) -> dict | None:
    if not user:
        return None
    return {
        "id": user.id,
        "account_id": user.account_id,
        "username": user.username,
        "email": user.email,
        "phone": user.phone,
        "email_verified": bool(user.email_verified),
        "phone_verified": bool(user.phone_verified),
        "role": user.role,
        "is_active": bool(user.is_active),
        "created_at": user.created_at.isoformat() if user.created_at else None,
        "updated_at": user.updated_at.isoformat() if user.updated_at else None,
        "last_login_at": user.last_login_at.isoformat() if user.last_login_at else None,
    }


def password_hash(password: str) -> str:
    if len(password or "") < 8:
        raise AuthBusinessError("password_too_short")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 240000)
    return f"pbkdf2_sha256$240000${base64.b64encode(salt).decode()}${base64.b64encode(digest).decode()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, rounds, salt, digest = stored.split("$", 3)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), base64.b64decode(salt), int(rounds))
        return hmac.compare_digest(actual, base64.b64decode(digest))
    except (ValueError, TypeError):
        return False


def _code_hash(target_type: str, target_value: str, purpose: str, code: str) -> str:
    secret = get_auth_code_secret()
    raw = f"{target_type}:{target_value}:{purpose}:{code}".encode("utf-8")
    return hmac.new(secret.encode("utf-8"), raw, hashlib.sha256).hexdigest()


def _development_code() -> str | None:
    if os.getenv("APP_ENV", "").lower() == "development":
        return os.getenv("DEV_AUTH_CODE") or None
    return None


def _new_code() -> str:
    return _development_code() or f"{secrets.randbelow(1000000):06d}"


def generate_account_id(session) -> str:
    for _ in range(10):
        candidate = "QY" + "".join(str(secrets.randbelow(10)) for _ in range(8))
        if not get_user_by_account_id(session, candidate):
            return candidate
    raise RuntimeError("平台账号生成失败，请稍后重试")


def send_register_code(target_type: str, target_value: str) -> dict:
    target_type = (target_type or "").strip()
    target_value = (target_value or "").strip()
    if target_type not in {"email", "phone"} or not target_value:
        raise AuthBusinessError("invalid_email")
    if target_type == "phone" and not sms_enabled():
        raise AuthBusinessError("sms_registration_disabled")
    with get_session() as session:
        if target_type == "email" and get_user_by_email(session, target_value):
            raise AuthBusinessError("email_already_registered")
        if target_type == "phone" and get_user_by_phone(session, target_value):
            raise AuthBusinessError("phone_already_registered")
        _ensure_send_interval(session, target_type, target_value, "register")
        return _send_and_record_code(session, target_type, target_value, "register")


def send_phone_login_code(phone: str) -> dict:
    if not sms_enabled():
        raise AuthBusinessError("sms_login_disabled")
    phone = (phone or "").strip()
    with get_session() as session:
        user = get_user_by_phone(session, phone)
        if not user:
            raise AuthBusinessError("phone_not_registered")
        if not user.phone_verified:
            raise AuthBusinessError("phone_not_verified")
        _ensure_send_interval(session, "phone", phone, "login")
        return _send_and_record_code(session, "phone", phone, "login", user_id=user.id)


def _ensure_send_interval(session, target_type: str, target_value: str, purpose: str) -> None:
    row = session.query(VerificationCode).filter_by(
        target_type=target_type, target_value=target_value, purpose=purpose
    ).order_by(VerificationCode.id.desc()).first()
    if row and utc_now() - _as_aware(row.created_at) < timedelta(seconds=60):
        raise AuthBusinessError("code_rate_limited")


def _send_and_record_code(session, target_type: str, target_value: str, purpose: str, user_id: int | None = None) -> dict:
    code = _new_code()
    status = "sent"
    summary = ""
    try:
        if target_type == "email":
            if smtp_configured():
                summary = send_email_code(target_value, code)
            elif _development_code():
                summary = "development DEV_AUTH_CODE"
            else:
                raise RuntimeError(SMTP_CONFIG_ERROR)
        else:
            summary = send_sms_code(target_value, code)
    except Exception as exc:
        status = "failed"
        summary = str(exc)[:240]
        session.add(_code_row(user_id, target_type, target_value, purpose, code, status, summary))
        session.commit()
        raise
    session.add(_code_row(user_id, target_type, target_value, purpose, code, status, summary))
    session.commit()
    return {"target": target_value, "development_code": code if summary == "development DEV_AUTH_CODE" else None}


def _code_row(user_id, target_type, target_value, purpose, code, status, summary) -> VerificationCode:
    return VerificationCode(
        user_id=user_id,
        target_type=target_type,
        target_value=target_value,
        purpose=purpose,
        code_hash=_code_hash(target_type, target_value, purpose, code),
        expires_at=utc_now() + timedelta(minutes=10),
        send_status=status,
        provider_response_summary=summary,
    )


def verify_register_code_and_create_user(target_type: str, target_value: str, code: str) -> dict:
    with get_session() as session:
        _consume_code(session, target_type, target_value, "register", code)
        account_id = generate_account_id(session)
        user = User(
            account_id=account_id,
            email=target_value if target_type == "email" else None,
            phone=target_value if target_type == "phone" else None,
            email_verified=target_type == "email",
            phone_verified=target_type == "phone",
            role="user",
            is_active=False,
            password_hash=password_hash("__pending__" + secrets.token_urlsafe(18)),
        )
        session.add(user)
        try:
            session.commit()
        except IntegrityError as exc:
            session.rollback()
            raise AuthBusinessError("contact_already_registered") from exc
        session.refresh(user)
        return user_to_dict(user)


def complete_registration(user_id: int, username: str, password: str, confirm_password: str) -> dict:
    username = (username or "").strip()
    if not username:
        raise AuthBusinessError("username_required")
    if password != confirm_password:
        raise AuthBusinessError("password_mismatch")
    with get_session() as session:
        user = session.get(User, user_id)
        if not user:
            raise AuthBusinessError("registration_expired")
        existing = session.query(User).filter(User.username == username, User.id != user_id).first()
        if existing:
            raise AuthBusinessError("username_taken")
        user.username = username
        user.password_hash = password_hash(password)
        user.is_active = True
        user.updated_at = utc_now()
        session.commit()
        session.refresh(user)
        return user_to_dict(user)


def authenticate(identifier: str, password: str) -> dict:
    with get_session() as session:
        user = find_user_for_login(session, identifier)
        if not user or not user.is_active or not verify_password(password, user.password_hash):
            raise AuthBusinessError("invalid_credentials")
        if user.role != "admin" and not (user.email_verified or user.phone_verified):
            raise AuthBusinessError("verification_required")
        user.last_login_at = utc_now()
        user.updated_at = utc_now()
        session.commit()
        session.refresh(user)
        return user_to_dict(user)


def authenticate_phone_code(phone: str, code: str) -> dict:
    phone = (phone or "").strip()
    with get_session() as session:
        user = get_user_by_phone(session, phone)
        if not user:
            raise AuthBusinessError("phone_not_registered")
        if not user.phone_verified:
            raise AuthBusinessError("phone_not_verified")
        _consume_code(session, "phone", phone, "login", code)
        user.last_login_at = utc_now()
        user.updated_at = utc_now()
        session.commit()
        session.refresh(user)
        return user_to_dict(user)


def _consume_code(session, target_type: str, target_value: str, purpose: str, code: str) -> VerificationCode:
    row = latest_code(session, target_type, (target_value or "").strip(), purpose)
    if not row or _as_aware(row.expires_at) < utc_now():
        raise AuthBusinessError("code_expired")
    expected = _code_hash(target_type, (target_value or "").strip(), purpose, str(code).strip())
    if not hmac.compare_digest(row.code_hash, expected):
        raise AuthBusinessError("code_invalid")
    row.consumed_at = utc_now()
    session.flush()
    return row


def create_admin(username: str, password: str, email: str | None = None, phone: str | None = None, account_id: str | None = None) -> dict:
    with get_session() as session:
        resolved_account_id = (account_id or generate_account_id(session)).strip().upper()
        if get_user_by_account_id(session, resolved_account_id):
            raise AuthBusinessError("account_id_taken")
        if email and get_user_by_email(session, email):
            raise AuthBusinessError("email_taken")
        if phone and get_user_by_phone(session, phone):
            raise AuthBusinessError("phone_taken")
        user = User(
            account_id=resolved_account_id,
            username=(username or "").strip(),
            email=(email or "").strip() or None,
            phone=(phone or "").strip() or None,
            password_hash=password_hash(password),
            email_verified=bool(email),
            phone_verified=False,
            role="admin",
            is_active=True,
        )
        session.add(user)
        try:
            session.commit()
        except IntegrityError as exc:
            session.rollback()
            raise AuthBusinessError("admin_identity_taken") from exc
        session.refresh(user)
        return user_to_dict(user)


def _as_aware(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value
