"""
Relational async SQLAlchemy ORM models for the Predictive Maintenance Portal.
Includes User, Asset, TelemetryLog, and MaintenanceTicket.
"""
import uuid
from datetime import datetime, timezone
from sqlalchemy import (
    String, Float, DateTime, ForeignKey, Index, Text
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import JSON


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


def generate_uuid() -> str:
    return str(uuid.uuid4())


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(50), nullable=False, default="technician")  # "supervisor" | "technician"
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    # Relationships
    tickets: Mapped[list["MaintenanceTicket"]] = relationship("MaintenanceTicket", back_populates="assignee")


class Asset(Base):
    __tablename__ = "assets"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    asset_code: Mapped[str] = mapped_column(String(50), unique=True, index=True, nullable=False)  # e.g., EV-FLT-104
    model_type: Mapped[str] = mapped_column(String(100), nullable=False, default="eSprinter Commercial Van")
    odometer_km: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    current_risk_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0, index=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="healthy")  # "healthy" | "warning" | "critical"
    predicted_failure_mode: Mapped[str] = mapped_column(String(50), nullable=False, default="Nominal — No Fault")
    estimated_rul_hours: Mapped[float] = mapped_column(Float, nullable=False, default=500.0)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)

    # Relationships
    telemetry_logs: Mapped[list["TelemetryLog"]] = relationship("TelemetryLog", back_populates="asset", cascade="all, delete-orphan")
    tickets: Mapped[list["MaintenanceTicket"]] = relationship("MaintenanceTicket", back_populates="asset", cascade="all, delete-orphan")


class TelemetryLog(Base):
    __tablename__ = "telemetry_logs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    asset_id: Mapped[str] = mapped_column(String(36), ForeignKey("assets.id", ondelete="CASCADE"), nullable=False)

    battery_soh_pct: Mapped[float] = mapped_column(Float, nullable=False)
    cell_temp_c: Mapped[float] = mapped_column(Float, nullable=False)
    motor_temp_c: Mapped[float] = mapped_column(Float, nullable=False)
    vibration_rms_mms: Mapped[float] = mapped_column(Float, nullable=False)
    motor_torque_nm: Mapped[float] = mapped_column(Float, nullable=False)
    failure_prob: Mapped[float] = mapped_column(Float, nullable=False)
    shap_drivers: Mapped[dict | list | None] = mapped_column(JSON, nullable=True)

    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    # Relationships
    asset: Mapped["Asset"] = relationship("Asset", back_populates="telemetry_logs")

    __table_args__ = (
        Index("idx_asset_recorded", "asset_id", "recorded_at"),
    )


class MaintenanceTicket(Base):
    __tablename__ = "maintenance_tickets"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    asset_id: Mapped[str] = mapped_column(String(36), ForeignKey("assets.id", ondelete="CASCADE"), nullable=False)

    severity: Mapped[str] = mapped_column(String(10), nullable=False, default="P2")  # "P1" | "P2" | "P3"
    predicted_failure_mode: Mapped[str] = mapped_column(String(50), nullable=False, default="Healthy")
    shap_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    assigned_to: Mapped[str | None] = mapped_column(String(36), ForeignKey("users.id"), nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="open")  # "open" | "in_progress" | "resolved"
    resolution_notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    # Relationships
    asset: Mapped["Asset"] = relationship("Asset", back_populates="tickets")
    assignee: Mapped["User | None"] = relationship("User", back_populates="tickets")

    __table_args__ = (
        Index("idx_status_created", "status", "created_at"),
    )
