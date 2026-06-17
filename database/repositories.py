from __future__ import annotations

from sqlalchemy import func, or_, select

from database.models import User, VerificationCode


def get_user_by_id(session, user_id: int) -> User | None:
    return session.get(User, user_id)


def get_user_by_account_id(session, account_id: str) -> User | None:
    value = (account_id or "").strip()
    return session.execute(select(User).where(func.lower(User.account_id) == value.lower())).scalar_one_or_none()


def find_user_for_login(session, identifier: str) -> User | None:
    value = (identifier or "").strip()
    return session.execute(
        select(User).where(or_(func.lower(User.account_id) == value.lower(), User.email == value))
    ).scalar_one_or_none()


def get_user_by_phone(session, phone: str) -> User | None:
    return session.execute(select(User).where(User.phone == (phone or "").strip())).scalar_one_or_none()


def get_user_by_email(session, email: str) -> User | None:
    return session.execute(select(User).where(User.email == (email or "").strip())).scalar_one_or_none()


def latest_code(session, target_type: str, target_value: str, purpose: str) -> VerificationCode | None:
    return session.execute(
        select(VerificationCode)
        .where(
            VerificationCode.target_type == target_type,
            VerificationCode.target_value == target_value,
            VerificationCode.purpose == purpose,
            VerificationCode.consumed_at.is_(None),
            VerificationCode.send_status == "sent",
        )
        .order_by(VerificationCode.id.desc())
        .limit(1)
    ).scalar_one_or_none()
