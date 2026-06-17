from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    account_id: Mapped[str] = mapped_column(String(32), unique=True, nullable=False, index=True)
    username: Mapped[str | None] = mapped_column(String(80), unique=True, nullable=True)
    email: Mapped[str | None] = mapped_column(String(255), unique=True, nullable=True)
    phone: Mapped[str | None] = mapped_column(String(32), unique=True, nullable=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    email_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    phone_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    role: Mapped[str] = mapped_column(String(20), nullable=False, default="user")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class VerificationCode(Base):
    __tablename__ = "verification_codes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int | None] = mapped_column(Integer, ForeignKey("users.id"), nullable=True)
    target_type: Mapped[str] = mapped_column(String(16), nullable=False)
    target_value: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    code_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    purpose: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    consumed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    send_status: Mapped[str] = mapped_column(String(32), nullable=False)
    provider_response_summary: Mapped[str | None] = mapped_column(Text, nullable=True)


class TrainedModel(Base):
    __tablename__ = "trained_models"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    task_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    training_job_id: Mapped[str | None] = mapped_column(String(80), nullable=True, index=True)
    data_hash: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    model_name: Mapped[str] = mapped_column(String(120), nullable=False)
    model_type: Mapped[str] = mapped_column(String(120), nullable=False)
    algorithm_name: Mapped[str | None] = mapped_column(String(120), nullable=True)
    target_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    positive_label: Mapped[str | None] = mapped_column(String(255), nullable=True)
    class_names_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    feature_columns_json: Mapped[str] = mapped_column(Text, nullable=False)
    feature_schema_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    label_mapping_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    preprocessing_summary_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    hyperparameters_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    feature_selection_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    train_metrics_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    test_metrics_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    metrics_snapshot_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    training_time_seconds: Mapped[int | None] = mapped_column(Integer, nullable=True)
    original_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    selected_sheet_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    model_artifact_path: Mapped[str] = mapped_column(String(500), nullable=False)
    metadata_path: Mapped[str] = mapped_column(String(500), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)


def create_all(engine) -> None:
    Base.metadata.create_all(engine)
