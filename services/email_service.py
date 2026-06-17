from __future__ import annotations

import os
import smtplib
import ssl
from email.message import EmailMessage


SMTP_CONFIG_ERROR = "邮箱认证服务未配置，请检查 SMTP 配置。"


def smtp_configured() -> bool:
    required = ["SMTP_HOST", "SMTP_PORT", "SMTP_FROM"]
    return all(os.getenv(name) for name in required)


def send_email_code(target: str, code: str) -> str:
    if not smtp_configured():
        raise RuntimeError(SMTP_CONFIG_ERROR)

    message = EmailMessage()
    message["Subject"] = "启研智模邮箱验证码"
    message["From"] = os.environ["SMTP_FROM"]
    message["To"] = target
    message.set_content(f"您的启研智模验证码为：{code}\n验证码 10 分钟内有效，请勿转发。")

    host = os.environ["SMTP_HOST"]
    port = int(os.environ["SMTP_PORT"])
    use_ssl = os.getenv("SMTP_USE_SSL", "false").lower() in {"1", "true", "yes"}
    use_tls = os.getenv("SMTP_USE_TLS", "true").lower() in {"1", "true", "yes"}
    username = os.getenv("SMTP_USERNAME")
    password = os.getenv("SMTP_PASSWORD", "")

    smtp_cls = smtplib.SMTP_SSL if use_ssl else smtplib.SMTP
    try:
        with smtp_cls(host, port, timeout=15, context=ssl.create_default_context()) if use_ssl else smtp_cls(host, port, timeout=15) as server:
            if use_tls and not use_ssl:
                server.starttls(context=ssl.create_default_context())
            if username:
                server.login(username, password)
            server.send_message(message)
    except (OSError, smtplib.SMTPException) as exc:
        raise RuntimeError("邮箱验证码发送失败，请稍后重试或检查 SMTP 配置。") from exc
    return f"SMTP host={host}"
