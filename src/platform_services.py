"""Local platform services: users, authentication, task audit and feedback."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import smtplib
import sqlite3
import ssl
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from database.db import database_url
from services import auth_service


STATUS_VALUES = {"pending", "running", "succeeded", "failed", "cancelled"}
FEEDBACK_STATUS_VALUES = {"未读", "已读", "已处理"}


_INIT_LOCK = threading.Lock()
_INITIALIZED_DATABASES: set[Path] = set()


def utc_now():
    return datetime.now(timezone.utc).replace(microsecond=0)


def dt_text(value=None):
    return (value or utc_now()).isoformat()


def db_path():
    url = database_url()
    if url.startswith("sqlite:///"):
        return Path(url.replace("sqlite:///", "", 1))
    return Path(os.getenv("APP_DB_PATH", "data/qiyan_medmodel.db"))


def connect():
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def initialize_database():
    database_path = db_path().resolve()
    if database_path in _INITIALIZED_DATABASES:
        return
    with _INIT_LOCK:
        if database_path in _INITIALIZED_DATABASES:
            return
        _initialize_platform_database()
        _INITIALIZED_DATABASES.add(database_path)


def _initialize_platform_database():
    auth_service.init_database()
    with connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                email TEXT UNIQUE,
                phone TEXT UNIQUE,
                password_hash TEXT NOT NULL,
                email_verified INTEGER NOT NULL DEFAULT 0,
                phone_verified INTEGER NOT NULL DEFAULT 0,
                role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('admin', 'user')),
                created_at TEXT NOT NULL,
                last_login_at TEXT,
                is_active INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE IF NOT EXISTS verification_codes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id),
                target_type TEXT NOT NULL CHECK (target_type IN ('email', 'phone')),
                target_value TEXT NOT NULL,
                code_hash TEXT NOT NULL,
                purpose TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                consumed_at TEXT,
                created_at TEXT NOT NULL,
                send_status TEXT NOT NULL,
                provider_response_summary TEXT
            );
            CREATE TABLE IF NOT EXISTS modeling_tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id),
                task_name TEXT NOT NULL,
                task_type TEXT NOT NULL,
                original_filename TEXT,
                safe_storage_filename TEXT,
                selected_sheet_name TEXT,
                target_column TEXT,
                target_labels_summary TEXT,
                feature_count INTEGER,
                model_candidates TEXT,
                selected_model TEXT,
                used_external_validation INTEGER NOT NULL DEFAULT 0,
                exported_report INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL,
                progress INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                duration_seconds REAL,
                error_message TEXT,
                result_summary_json TEXT,
                result_dir TEXT,
                report_path TEXT,
                saved_model_id TEXT
            );
            CREATE TABLE IF NOT EXISTS task_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id INTEGER NOT NULL REFERENCES modeling_tasks(id),
                user_id INTEGER NOT NULL REFERENCES users(id),
                event_type TEXT NOT NULL,
                message TEXT,
                progress INTEGER,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS feature_usage_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id),
                task_id INTEGER REFERENCES modeling_tasks(id),
                feature_name TEXT NOT NULL,
                page_name TEXT,
                action_name TEXT,
                created_at TEXT NOT NULL,
                metadata_json TEXT
            );
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id),
                task_id INTEGER REFERENCES modeling_tasks(id),
                feedback_type TEXT NOT NULL,
                content TEXT NOT NULL,
                contact TEXT,
                current_page TEXT,
                status TEXT NOT NULL DEFAULT '未读',
                created_at TEXT NOT NULL,
                admin_note TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_tasks_user_created ON modeling_tasks(user_id, created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_task_events_task_created ON task_events(task_id, created_at);
            CREATE INDEX IF NOT EXISTS idx_codes_user_created ON verification_codes(user_id, created_at DESC);
            """
        )
        task_cols = {row[1] for row in conn.execute("PRAGMA table_info(modeling_tasks)").fetchall()}
        if "saved_model_id" not in task_cols:
            conn.execute("ALTER TABLE modeling_tasks ADD COLUMN saved_model_id TEXT")


def _one(sql, params=()):
    with connect() as conn:
        return conn.execute(sql, params).fetchone()


def _all(sql, params=()):
    with connect() as conn:
        return [dict(row) for row in conn.execute(sql, params).fetchall()]


def password_hash(password):
    if len(password or "") < 8:
        raise ValueError("密码至少需要 8 个字符。")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 240000)
    return f"pbkdf2_sha256$240000${base64.b64encode(salt).decode()}${base64.b64encode(digest).decode()}"


def verify_password(password, stored):
    try:
        _, rounds, salt, digest = stored.split("$", 3)
        actual = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), base64.b64decode(salt), int(rounds)
        )
        return hmac.compare_digest(actual, base64.b64decode(digest))
    except (ValueError, TypeError):
        return False


def create_user(username, password, email=None, phone=None, role="user", verified=False):
    username = (username or "").strip()
    email = (email or "").strip() or None
    phone = (phone or "").strip() or None
    if not username:
        raise ValueError("请输入用户名。")
    if role not in {"admin", "user"}:
        raise ValueError("用户角色无效。")
    if role == "user" and not (email or phone):
        raise ValueError("注册需要填写邮箱或手机号用于认证。")
    try:
        with connect() as conn:
            cursor = conn.execute(
                """INSERT INTO users
                   (username, email, phone, password_hash, email_verified, phone_verified, role, created_at, is_active)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)""",
                (username, email, phone, password_hash(password), int(bool(email and verified)),
                 int(bool(phone and verified)), role, dt_text()),
            )
            user_id = cursor.lastrowid
        return get_user(user_id)
    except sqlite3.IntegrityError as exc:
        raise ValueError("用户名、邮箱或手机号已被使用。") from exc


def get_user(user_id):
    row = _one("SELECT * FROM users WHERE id=?", (user_id,))
    return dict(row) if row else None


def find_user_by_username(username):
    row = _one("SELECT * FROM users WHERE username=?", ((username or "").strip(),))
    return dict(row) if row else None


def authenticate(login_name, password):
    row = _one(
        "SELECT * FROM users WHERE username=? OR email=? OR phone=?",
        (login_name.strip(), login_name.strip(), login_name.strip()),
    )
    if not row or not row["is_active"] or not verify_password(password, row["password_hash"]):
        raise ValueError("用户名或密码错误。")
    user = dict(row)
    if user["role"] != "admin" and not (user["email_verified"] or user["phone_verified"]):
        raise ValueError("请先完成邮箱或短信验证码认证。")
    with connect() as conn:
        conn.execute("UPDATE users SET last_login_at=? WHERE id=?", (dt_text(), user["id"]))
    return get_user(user["id"])


def _code_hash(user_id, purpose, code):
    secret = os.getenv("AUTH_CODE_SECRET") or "local-dev-auth-code-secret"
    raw = f"{user_id}:{purpose}:{code}".encode("utf-8")
    return hmac.new(secret.encode("utf-8"), raw, hashlib.sha256).hexdigest()


def _development_code():
    if os.getenv("APP_ENV", "").lower() == "development":
        return os.getenv("DEV_AUTH_CODE") or None
    return None


class SmsProvider:
    def send_code(self, phone, code):
        raise NotImplementedError


class AliyunSmsProvider(SmsProvider):
    """Aliyun SendSms HTTPS implementation using the official RPC signature."""

    endpoint = "https://dysmsapi.aliyuncs.com/"

    def __init__(self):
        required = ["SMS_ACCESS_KEY_ID", "SMS_ACCESS_KEY_SECRET", "SMS_SIGN_NAME", "SMS_TEMPLATE_CODE"]
        missing = [name for name in required if not os.getenv(name)]
        if missing:
            raise RuntimeError("认证服务未配置：短信服务缺少 " + ", ".join(missing))
        self.key_id = os.environ["SMS_ACCESS_KEY_ID"]
        self.secret = os.environ["SMS_ACCESS_KEY_SECRET"]
        self.sign_name = os.environ["SMS_SIGN_NAME"]
        self.template = os.environ["SMS_TEMPLATE_CODE"]
        self.region = os.getenv("SMS_REGION", "cn-hangzhou")

    def send_code(self, phone, code):
        params = {
            "AccessKeyId": self.key_id,
            "Action": "SendSms",
            "Format": "JSON",
            "PhoneNumbers": phone,
            "RegionId": self.region,
            "SignName": self.sign_name,
            "SignatureMethod": "HMAC-SHA1",
            "SignatureNonce": str(uuid.uuid4()),
            "SignatureVersion": "1.0",
            "TemplateCode": self.template,
            "TemplateParam": json.dumps({"code": code}, ensure_ascii=False),
            "Timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "Version": "2017-05-25",
        }
        canonical = "&".join(f"{quote(str(k), safe='~')}={quote(str(params[k]), safe='~')}" for k in sorted(params))
        signature_raw = "POST&%2F&" + quote(canonical, safe="~")
        signature = base64.b64encode(
            hmac.new((self.secret + "&").encode(), signature_raw.encode(), hashlib.sha1).digest()
        ).decode()
        params["Signature"] = signature
        request = Request(self.endpoint, data=urlencode(params).encode("utf-8"), method="POST")
        with urlopen(request, timeout=15) as response:
            result = json.loads(response.read().decode("utf-8"))
        if result.get("Code") != "OK":
            raise RuntimeError("短信发送失败：" + str(result.get("Message") or result.get("Code")))
        return f"Aliyun request_id={result.get('RequestId', '')}"


def _send_email(target, code):
    required = ["SMTP_HOST", "SMTP_PORT", "SMTP_FROM"]
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise RuntimeError("认证服务未配置：邮件服务缺少 " + ", ".join(missing))
    message = EmailMessage()
    message["Subject"] = "启研智模验证码"
    message["From"] = os.environ["SMTP_FROM"]
    message["To"] = target
    message.set_content(f"您的验证码为：{code}\n验证码 10 分钟内有效，请勿转发。")
    host, port = os.environ["SMTP_HOST"], int(os.environ["SMTP_PORT"])
    use_tls = os.getenv("SMTP_USE_TLS", "true").lower() in {"1", "true", "yes"}
    with smtplib.SMTP(host, port, timeout=15) as server:
        if use_tls:
            server.starttls(context=ssl.create_default_context())
        if os.getenv("SMTP_USERNAME"):
            server.login(os.environ["SMTP_USERNAME"], os.getenv("SMTP_PASSWORD", ""))
        server.send_message(message)
    return f"SMTP host={host}"


def _send_sms(target, code):
    provider = os.getenv("SMS_PROVIDER", "").lower()
    if provider == "aliyun":
        return AliyunSmsProvider().send_code(target, code)
    if provider in {"tencentcloud", "tencent"}:
        raise RuntimeError("认证服务未配置：TencentCloudSmsProvider 尚需接入签名 SDK，请配置 SMS_PROVIDER=aliyun 或完成 provider 实现。")
    raise RuntimeError("认证服务未配置：请设置 SMS_PROVIDER 与短信供应商参数。")


def send_verification_code(user_id, target_type, purpose="register"):
    user = get_user(user_id)
    if not user or target_type not in {"email", "phone"}:
        raise ValueError("验证码目标无效。")
    target = user["email"] if target_type == "email" else user["phone"]
    if not target:
        raise ValueError("当前用户未填写该认证方式。")
    last = _one(
        """SELECT created_at FROM verification_codes
           WHERE user_id=? AND target_type=? AND target_value=? ORDER BY id DESC LIMIT 1""",
        (user_id, target_type, target),
    )
    if last and utc_now() - datetime.fromisoformat(last["created_at"]) < timedelta(seconds=60):
        raise ValueError("验证码发送过于频繁，请在 60 秒后重试。")
    code = _development_code() or f"{secrets.randbelow(1000000):06d}"
    status, summary = "sent", ""
    try:
        if not _development_code():
            summary = _send_email(target, code) if target_type == "email" else _send_sms(target, code)
        else:
            summary = "development DEV_AUTH_CODE"
    except Exception as exc:
        status, summary = "failed", str(exc)[:240]
        with connect() as conn:
            conn.execute(
                """INSERT INTO verification_codes
                   (user_id, target_type, target_value, code_hash, purpose, expires_at, created_at, send_status, provider_response_summary)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (user_id, target_type, target, _code_hash(user_id, purpose, code), purpose,
                 dt_text(utc_now() + timedelta(minutes=10)), dt_text(), status, summary),
            )
        raise
    with connect() as conn:
        conn.execute(
            """INSERT INTO verification_codes
               (user_id, target_type, target_value, code_hash, purpose, expires_at, created_at, send_status, provider_response_summary)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (user_id, target_type, target, _code_hash(user_id, purpose, code), purpose,
             dt_text(utc_now() + timedelta(minutes=10)), dt_text(), status, summary),
        )
    return {"target": target, "development_code": code if _development_code() else None}


def consume_verification_code(user_id, target_type, code, purpose="register"):
    row = _one(
        """SELECT * FROM verification_codes
           WHERE user_id=? AND target_type=? AND purpose=? AND consumed_at IS NULL AND send_status='sent'
           ORDER BY id DESC LIMIT 1""",
        (user_id, target_type, purpose),
    )
    if not row or datetime.fromisoformat(row["expires_at"]) < utc_now():
        raise ValueError("验证码不存在或已过期，请重新发送。")
    if not hmac.compare_digest(row["code_hash"], _code_hash(user_id, purpose, str(code).strip())):
        raise ValueError("验证码错误。")
    verified_field = "email_verified" if target_type == "email" else "phone_verified"
    with connect() as conn:
        conn.execute("UPDATE verification_codes SET consumed_at=? WHERE id=?", (dt_text(), row["id"]))
        conn.execute(f"UPDATE users SET {verified_field}=1 WHERE id=?", (user_id,))
    return get_user(user_id)


def password_hash(password):
    return auth_service.password_hash(password)


def verify_password(password, stored):
    return auth_service.verify_password(password, stored)


def create_user(username, password, email=None, phone=None, role="user", verified=False):
    if role == "admin":
        return auth_service.create_admin(username, password, email=email, phone=phone)
    raise ValueError("请使用分步注册流程创建普通用户。")


def authenticate(login_name, password):
    return auth_service.authenticate(login_name, password)


def send_register_code(target_type, target_value):
    return auth_service.send_register_code(target_type, target_value)


def verify_register_code_and_create_user(target_type, target_value, code):
    return auth_service.verify_register_code_and_create_user(target_type, target_value, code)


def complete_registration(user_id, username, password, confirm_password):
    return auth_service.complete_registration(user_id, username, password, confirm_password)


def send_phone_login_code(phone):
    return auth_service.send_phone_login_code(phone)


def authenticate_phone_code(phone, code):
    return auth_service.authenticate_phone_code(phone, code)


def sms_enabled():
    return auth_service.sms_enabled()


def safe_storage_name(original_name):
    suffix = Path(original_name or "").suffix.lower()
    return f"{uuid.uuid4().hex}{suffix if suffix in {'.csv', '.xls', '.xlsx'} else ''}"


def store_upload(payload, user_id, original_name):
    safe_name = safe_storage_name(original_name)
    folder = Path("outputs/uploads") / str(user_id)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / safe_name
    path.write_bytes(payload)
    return str(path), safe_name


def create_task(user_id, **values):
    created = dt_text()
    fields = {
        "task_name": values.get("task_name") or "医学数据建模任务",
        "task_type": values.get("task_type") or "快速建模",
        "original_filename": values.get("original_filename"),
        "safe_storage_filename": values.get("safe_storage_filename"),
        "selected_sheet_name": values.get("selected_sheet_name"),
        "target_column": values.get("target_column"),
        "target_labels_summary": values.get("target_labels_summary"),
        "feature_count": values.get("feature_count"),
        "model_candidates": json.dumps(values.get("model_candidates") or [], ensure_ascii=False),
    }
    with connect() as conn:
        cursor = conn.execute(
            """INSERT INTO modeling_tasks
               (user_id, task_name, task_type, original_filename, safe_storage_filename, selected_sheet_name,
                target_column, target_labels_summary, feature_count, model_candidates, status, progress, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0, ?)""",
            (user_id, fields["task_name"], fields["task_type"], fields["original_filename"],
             fields["safe_storage_filename"], fields["selected_sheet_name"], fields["target_column"],
             fields["target_labels_summary"], fields["feature_count"], fields["model_candidates"], created),
        )
        task_id = cursor.lastrowid
    add_task_event(task_id, user_id, "任务创建", "已创建建模任务。", 0)
    return task_id


def update_task(task_id, user_id, status=None, progress=None, event_type=None, message=None, **values):
    if status and status not in STATUS_VALUES:
        raise ValueError("任务状态无效。")
    updates, params = [], []
    allowed = {
        "target_column", "target_labels_summary", "feature_count", "selected_model",
        "result_dir", "report_path", "error_message", "result_summary_json",
        "used_external_validation", "exported_report", "model_candidates",
        "saved_model_id",
    }
    for key, value in values.items():
        if key in allowed:
            updates.append(f"{key}=?")
            params.append(json.dumps(value, ensure_ascii=False, default=str) if key in {"result_summary_json", "model_candidates"} and not isinstance(value, str) else value)
    now = dt_text()
    if status:
        updates.append("status=?")
        params.append(status)
        if status == "running":
            updates.append("started_at=COALESCE(started_at, ?)")
            params.append(now)
        if status in {"succeeded", "failed", "cancelled"}:
            updates.extend(["finished_at=?", "duration_seconds=(julianday(?) - julianday(COALESCE(started_at, created_at))) * 86400"])
            params.extend([now, now])
    if progress is not None:
        updates.append("progress=?")
        params.append(max(0, min(100, int(progress))))
    if updates:
        params.extend([task_id, user_id])
        with connect() as conn:
            conn.execute(f"UPDATE modeling_tasks SET {', '.join(updates)} WHERE id=? AND user_id=?", params)
    if event_type:
        add_task_event(task_id, user_id, event_type, message, progress)


def add_task_event(task_id, user_id, event_type, message=None, progress=None):
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO task_events (task_id, user_id, event_type, message, progress, created_at)
            SELECT id, user_id, ?, ?, ?, ?
              FROM modeling_tasks
             WHERE id=? AND user_id=?
            """,
            (event_type, (message or "")[:500], progress, dt_text(), task_id, user_id),
        )


def list_tasks(user_id=None, is_admin=False):
    if is_admin:
        return _all("""SELECT t.*, u.username FROM modeling_tasks t JOIN users u ON u.id=t.user_id ORDER BY t.id DESC""")
    return _all("SELECT * FROM modeling_tasks WHERE user_id=? ORDER BY id DESC", (user_id,))


def get_task_for_user(task_id, user_id):
    return _one(
        "SELECT * FROM modeling_tasks WHERE id=? AND user_id=?",
        (task_id, user_id),
    )


def task_belongs_to_user(task_id, user_id):
    return bool(get_task_for_user(task_id, user_id))


def list_task_events_for_user(task_id, user_id):
    return _all(
        """
        SELECT e.*
          FROM task_events e
          JOIN modeling_tasks t ON t.id=e.task_id AND t.user_id=e.user_id
         WHERE e.task_id=? AND t.user_id=?
         ORDER BY e.id
        """,
        (task_id, user_id),
    )


def list_task_events(task_id=None):
    if task_id:
        return _all("SELECT * FROM task_events WHERE task_id=? ORDER BY id", (task_id,))
    return _all("SELECT e.*, u.username FROM task_events e JOIN users u ON u.id=e.user_id ORDER BY e.id DESC LIMIT 500")


def log_feature_use(user_id, feature_name, page_name, action_name, task_id=None, metadata=None):
    with connect() as conn:
        conn.execute(
            """INSERT INTO feature_usage_logs
               (user_id, task_id, feature_name, page_name, action_name, created_at, metadata_json)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (user_id, task_id, feature_name, page_name, action_name, dt_text(),
             json.dumps(metadata or {}, ensure_ascii=False)),
        )


def list_usage_logs():
    return _all("""SELECT l.*, u.username FROM feature_usage_logs l JOIN users u ON u.id=l.user_id ORDER BY l.id DESC LIMIT 500""")


def submit_feedback(user_id, feedback_type, content, contact=None, current_page=None, task_id=None):
    if not (content or "").strip():
        raise ValueError("请填写反馈内容。")
    with connect() as conn:
        cursor = conn.execute(
            """INSERT INTO feedback (user_id, task_id, feedback_type, content, contact, current_page, status, created_at)
               VALUES (?, ?, ?, ?, ?, ?, '未读', ?)""",
            (user_id, task_id, feedback_type, content.strip(), (contact or "").strip(), current_page, dt_text()),
        )
        return cursor.lastrowid


def list_feedback():
    return _all("""SELECT f.*, u.username FROM feedback f JOIN users u ON u.id=f.user_id ORDER BY f.id DESC""")


def update_feedback(feedback_id, status, admin_note=""):
    if status not in FEEDBACK_STATUS_VALUES:
        raise ValueError("反馈状态无效。")
    with connect() as conn:
        conn.execute("UPDATE feedback SET status=?, admin_note=? WHERE id=?", (status, admin_note, feedback_id))


def list_users():
    return _all(
        """SELECT u.id, u.account_id, u.username, u.email, u.phone, u.email_verified, u.phone_verified,
                  u.role, u.created_at, u.updated_at, u.last_login_at, u.is_active, COUNT(t.id) AS task_count
           FROM users u LEFT JOIN modeling_tasks t ON t.user_id=u.id GROUP BY u.id ORDER BY u.id DESC"""
    )
