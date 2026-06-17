from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import uuid
from datetime import datetime, timezone
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


SMS_CONFIG_ERROR = "短信认证服务未配置，请设置 SMS_PROVIDER 与短信供应商参数"


class SmsProvider:
    def send_code(self, phone: str, code: str) -> str:
        raise NotImplementedError


class AliyunSmsProvider(SmsProvider):
    endpoint = "https://dysmsapi.aliyuncs.com/"

    def __init__(self):
        required = ["SMS_ACCESS_KEY_ID", "SMS_ACCESS_KEY_SECRET", "SMS_SIGN_NAME", "SMS_TEMPLATE_CODE"]
        missing = [name for name in required if not os.getenv(name)]
        if missing:
            raise RuntimeError(SMS_CONFIG_ERROR)
        self.key_id = os.environ["SMS_ACCESS_KEY_ID"]
        self.secret = os.environ["SMS_ACCESS_KEY_SECRET"]
        self.sign_name = os.environ["SMS_SIGN_NAME"]
        self.template = os.environ["SMS_TEMPLATE_CODE"]
        self.region = os.getenv("SMS_REGION", "cn-hangzhou")

    def send_code(self, phone: str, code: str) -> str:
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
        params["Signature"] = base64.b64encode(
            hmac.new((self.secret + "&").encode(), signature_raw.encode(), hashlib.sha1).digest()
        ).decode()
        request = Request(self.endpoint, data=urlencode(params).encode("utf-8"), method="POST")
        with urlopen(request, timeout=15) as response:
            result = json.loads(response.read().decode("utf-8"))
        if result.get("Code") != "OK":
            raise RuntimeError("短信发送失败：" + str(result.get("Code") or "provider_error"))
        return f"Aliyun request_id={result.get('RequestId', '')}"


class TencentSmsProvider(SmsProvider):
    def __init__(self):
        raise RuntimeError("腾讯云短信接口已预留，请接入 SDK 后启用。")


def sms_enabled() -> bool:
    return os.getenv("SMS_PROVIDER", "").lower() in {"aliyun", "tencent"}


def get_sms_provider() -> SmsProvider:
    provider = os.getenv("SMS_PROVIDER", "").lower()
    if provider == "aliyun":
        return AliyunSmsProvider()
    if provider == "tencent":
        return TencentSmsProvider()
    raise RuntimeError(SMS_CONFIG_ERROR)


def send_sms_code(target: str, code: str) -> str:
    return get_sms_provider().send_code(target, code)
