"""
Strict Pydantic v2 schemas for telemetry input validation, ML predictions, and maintenance tickets.
"""
from datetime import datetime
from typing import List, Optional, Literal
from pydantic import BaseModel, Field, ConfigDict


class TelemetryInput(BaseModel):
    """Incoming real-time EV fleet telemetry sensor payload with physical bounds validation."""
    asset_code: str = Field(..., description="Unique EV asset identifier (e.g., EV-FLT-104)", json_schema_extra={"example": "EV-FLT-104"})
    battery_soh_pct: float = Field(..., ge=0.0, le=100.0, description="Battery State of Health percentage")
    battery_soc_pct: float = Field(..., ge=0.0, le=100.0, description="Battery State of Charge percentage")
    cell_temp_c: float = Field(..., ge=-40.0, le=100.0, description="Battery cell temperature in Celsius")
    ambient_temp_c: float = Field(..., ge=-50.0, le=60.0, description="Ambient temperature in Celsius")
    charge_cycles: int = Field(..., ge=0, description="Total battery charge cycles")
    motor_temp_c: float = Field(..., ge=-20.0, le=150.0, description="Electric motor temperature in Celsius")
    motor_rpm: float = Field(..., ge=0.0, le=15000.0, description="Motor revolutions per minute")
    motor_torque_nm: float = Field(..., ge=0.0, le=600.0, description="Motor torque in Newton-meters")
    inverter_efficiency_pct: float = Field(..., ge=50.0, le=100.0, description="Inverter efficiency percentage")
    vibration_rms_mms: float = Field(..., ge=0.0, le=50.0, description="Motor vibration RMS in mm/s")
    brake_pad_wear_pct: float = Field(..., ge=0.0, le=100.0, description="Brake pad wear percentage")
    tire_pressure_psi: float = Field(..., ge=10.0, le=60.0, description="Tire pressure in PSI")
    odometer_km: float = Field(..., ge=0.0, description="Total odometer distance in kilometers")


class ShapDriver(BaseModel):
    """SHAP feature contribution explaining prediction risk drivers."""
    feature: str = Field(..., description="Feature name")
    value: float = Field(..., description="Feature sensor value")
    impact: float = Field(..., description="Magnitude of risk impact")
    direction: Literal["increases_risk", "decreases_risk"] = Field(..., description="Risk direction")


class PredictionResponse(BaseModel):
    """Real-time ML inference response."""
    asset_code: str
    failure_probability: float = Field(..., ge=0.0, le=1.0)
    risk_tier: Literal["HEALTHY", "WARNING", "CRITICAL"]
    predicted_failure_mode: str
    estimated_rul_hours: float = Field(..., ge=0.0)
    top_shap_drivers: List[ShapDriver]
    auto_ticket_created: bool
    inference_ms: float = Field(..., description="Inference execution time in milliseconds")


class TicketUpdate(BaseModel):
    """Role-gated ticket update payload for supervisors and technicians."""
    status: Optional[Literal["open", "in_progress", "resolved"]] = None
    assigned_to: Optional[str] = Field(None, description="User UUID to assign ticket")
    resolution_notes: Optional[str] = Field(None, description="Resolution notes required when resolving")


class RemediationPlan(BaseModel):
    """Prescriptive repair procedure, parts list, and estimated service duration."""
    title: str
    estimated_service_mins: int
    required_parts: List[str]
    steps: List[str]


class TicketResponse(BaseModel):
    """Maintenance ticket response schema."""
    id: str
    asset_id: str
    asset_code: Optional[str] = None
    severity: Literal["P1", "P2", "P3"]
    predicted_failure_mode: str
    shap_summary: Optional[str] = None
    assigned_to: Optional[str] = None
    status: Literal["open", "in_progress", "resolved"]
    resolution_notes: Optional[str] = None
    remediation_plan: Optional[RemediationPlan] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class LoginRequest(BaseModel):
    """Credentials payload for issuing a signed bearer token."""
    email: str = Field(..., description="Registered fleet user email")
    password: str = Field(..., description="Account password")


class DemoLoginRequest(BaseModel):
    """Role selection payload for local/demo quick sign-in when enabled."""
    role: Literal["supervisor", "technician"]


class AuthUserInfo(BaseModel):
    id: str
    email: str
    role: Literal["supervisor", "technician"]


class AuthTokenResponse(BaseModel):
    """JWT login response."""
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    user: AuthUserInfo


class BatchInspectRowRequest(BaseModel):
    """Payload for on-demand 4-driver SHAP inspection of a selected batch CSV vehicle."""
    asset_code: str = Field(..., min_length=1, max_length=64)
    battery_soh_pct: float = Field(92.0, ge=0.0, le=100.0)
    battery_soc_pct: float = Field(75.0, ge=0.0, le=100.0)
    cell_temp_c: float = Field(29.0, ge=-40.0, le=150.0)
    ambient_temp_c: float = Field(25.0, ge=-50.0, le=80.0)
    charge_cycles: int = Field(180, ge=0)
    motor_temp_c: float = Field(55.0, ge=-40.0, le=200.0)
    motor_rpm: float = Field(3200.0, ge=0.0, le=25000.0)
    motor_torque_nm: float = Field(190.0, ge=-500.0, le=2000.0)
    inverter_efficiency_pct: float = Field(94.5, ge=0.0, le=100.0)
    vibration_rms_mms: float = Field(1.6, ge=0.0, le=100.0)
    brake_pad_wear_pct: float = Field(22.0, ge=0.0, le=100.0)
    tire_pressure_psi: float = Field(36.0, ge=0.0, le=100.0)
    odometer_km: float = Field(45000.0, ge=0.0)


class BatchTelemetryPayload(BaseModel):
    """Normalized + imputed sensor readings captured from a batch CSV row."""
    battery_soh_pct: float = Field(92.0, ge=0.0, le=100.0)
    battery_soc_pct: float = Field(75.0, ge=0.0, le=100.0)
    cell_temp_c: float = Field(29.0, ge=-40.0, le=150.0)
    ambient_temp_c: float = Field(25.0, ge=-50.0, le=80.0)
    motor_temp_c: float = Field(55.0, ge=-40.0, le=200.0)
    motor_torque_nm: float = Field(190.0, ge=-500.0, le=2000.0)
    motor_rpm: float = Field(3200.0, ge=0.0, le=25000.0)
    vibration_rms_mms: float = Field(1.6, ge=0.0, le=100.0)
    brake_pad_wear_pct: float = Field(22.0, ge=0.0, le=100.0)
    charge_cycles: float = Field(180.0, ge=0.0)
    tire_pressure_psi: float = Field(36.0, ge=0.0, le=100.0)
    inverter_efficiency_pct: float = Field(94.5, ge=0.0, le=100.0)
    odometer_km: float = Field(45000.0, ge=0.0)


class BatchTicketRequest(BaseModel):
    """Payload to promote a selected batch CSV vehicle; risk & mode are recomputed server-side."""
    asset_code: str = Field(..., min_length=1, max_length=64)
    failure_probability: Optional[float] = Field(None, ge=0.0, le=1.0)
    predicted_failure_mode: Optional[str] = Field(None, min_length=1, max_length=64)
    estimated_rul_hours: Optional[float] = Field(None, ge=0.0)
    shap_summary: Optional[str] = None
    shap_drivers: Optional[List[ShapDriver]] = None
    telemetry: BatchTelemetryPayload = Field(default_factory=BatchTelemetryPayload)
