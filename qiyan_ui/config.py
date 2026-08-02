"""Configuration constants for the QiYan MedModel UI layer."""

from pathlib import Path


APP_NAME = "启研智模"
APP_ENGLISH_NAME = "QiYan MedModel"
APP_SUBTITLE = "医学数据智能建模与验证平台"
FULL_APP_NAME = f"{APP_NAME}｜{APP_ENGLISH_NAME}"
APP_DESCRIPTION = "面向临床数据、组学数据与科研 Excel 的机器学习建模工具。"
EXPORT_PREFIX = "QiYan_MedModel"
BASE_DIR = Path(__file__).resolve().parents[1]
BRAND_DIR = BASE_DIR / "assets" / "brand"
LOGIN_ASSET_DIR = BASE_DIR / "assets" / "login"
DASHBOARD_ASSET_DIR = BASE_DIR / "assets" / "dashboard"
MASCOT_PATH = BRAND_DIR / "qiyan_mascot_cat.png"
MASCOT_LOGO_PATH = BRAND_DIR / "qiyan_mascot_cat_logo.png"
LOGIN_BG_PATH = LOGIN_ASSET_DIR / "qiyan_login_bg_soft.png"
DASHBOARD_HERO_PATH = DASHBOARD_ASSET_DIR / "qiyan_dashboard_hero_illustration.png"
DASHBOARD_HERO_STATIC_URL = "/app/static/dashboard/qiyan_dashboard_hero_illustration.png"
DASHBOARD_ONBOARDING_PATH = DASHBOARD_ASSET_DIR / "qiyan_dashboard_onboarding_illustration.png"
DASHBOARD_BRAND_LOCKUP_PATH = DASHBOARD_ASSET_DIR / "qiyan_dashboard_brand_logo_lockup_transparent.png"
GUIDE_ASSET_DIR = BASE_DIR / "assets" / "guide"
GUIDE_PRECHECK_PATH = GUIDE_ASSET_DIR / "qiyan_guide_precheck_illustration.png"
