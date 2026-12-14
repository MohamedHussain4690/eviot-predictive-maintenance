"""
FastAPI REST endpoints for EV fleet asset management, real-time predictions, simulation, batch CSV scoring, and maintenance tickets.
"""
import asyncio
import io
import pandas as pd
import numpy as np
from typing import List
from fastapi import APIRouter, Depends, HTTPException, status, UploadFile, File, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select
from sqlalchemy.orm import selectinload
from sqlalchemy import desc

from app.auth import create_access_token, get_current_user, verify_password
from app.db.session import get_db
from app.db.models import Asset, TelemetryLog, MaintenanceTicket, User
from app.schemas.telemetry import (
    TelemetryInput,
    PredictionResponse,
    TicketUpdate,
    TicketResponse,
    LoginRequest,
    AuthTokenResponse,
    AuthUserInfo,
)
from app.services.predictor import predictor
from app.services.simulator import simulator
from ml.features import RAW_FEATURE_COLS, ENGINEERED_FEATURE_COLS

router = APIRouter(prefix="/api/v1", tags=["Predictive Maintenance API"])


@router.get("/health")
async def health_check():
    """Health check endpoint returning loaded model metrics."""
    return {
        "status": "healthy" if predictor.is_loaded else "degraded",
        "model_loaded": predictor.is_loaded,
        "metrics": predictor.metrics
    }


@router.post("/auth/login", response_model=AuthTokenResponse)
async def login(credentials: LoginRequest, db: AsyncSession = Depends(get_db)):
    """Authenticate a fleet user and issue a signed HS256 bearer token."""
    res = await db.execute(select(User).where(User.email == credentials.email))
    user = res.scalar_one_or_none()
    if user is None or not verify_password(credentials.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )
    token = create_access_token(user.id, user.email, user.role)
    return AuthTokenResponse(
        access_token=token,
        user=AuthUserInfo(id=user.id, email=user.email, role=user.role),
    )


@router.get("/auth/me", response_model=AuthUserInfo)
async def get_me(current_user: User = Depends(get_current_user)):
    """Return the authenticated user's profile and RBAC role."""
    return AuthUserInfo(id=current_user.id, email=current_user.email, role=current_user.role)


@router.get("/assets", response_model=List[dict])
async def list_assets(db: AsyncSession = Depends(get_db)):
    """List all EV fleet assets ordered by current risk score descending."""
    result = await db.execute(select(Asset).order_by(desc(Asset.current_risk_score)))
    assets = result.scalars().all()

    asset_list = []
    for a in assets:
        asset_list.append({
            "id": a.id,
            "asset_code": a.asset_code,
            "model_type": a.model_type,
            "odometer_km": a.odometer_km,
            "current_risk_score": a.current_risk_score,
            "status": a.status,
            "predicted_failure_mode": a.predicted_failure_mode,
            "estimated_rul_hours": a.estimated_rul_hours,
            "updated_at": a.updated_at.isoformat() if a.updated_at else None
        })
    return asset_list


@router.get("/assets/{asset_code}/telemetry", response_model=List[dict])
async def get_asset_telemetry(asset_code: str, limit: int = Query(50, ge=1, le=200), db: AsyncSession = Depends(get_db)):
    """Return latest telemetry logs for a specific asset."""
    asset_res = await db.execute(select(Asset).where(Asset.asset_code == asset_code))
    asset = asset_res.scalar_one_or_none()

    if not asset:
        raise HTTPException(status_code=404, detail=f"Asset {asset_code} not found")

    log_res = await db.execute(
        select(TelemetryLog)
        .where(TelemetryLog.asset_id == asset.id)
        .order_by(desc(TelemetryLog.recorded_at))
        .limit(limit)
    )
    logs = log_res.scalars().all()

    log_list = []
    for l in logs:
        log_list.append({
            "id": l.id,
            "battery_soh_pct": l.battery_soh_pct,
            "cell_temp_c": l.cell_temp_c,
            "motor_temp_c": l.motor_temp_c,
            "vibration_rms_mms": l.vibration_rms_mms,
            "motor_torque_nm": l.motor_torque_nm,
            "failure_prob": l.failure_prob,
            "shap_drivers": l.shap_drivers,
            "recorded_at": l.recorded_at.isoformat() if l.recorded_at else None
        })
    return log_list


@router.post("/predict", response_model=PredictionResponse)
async def predict_telemetry(telemetry: TelemetryInput, db: AsyncSession = Depends(get_db)):
    """
    Validate telemetry input, run ML inference + SHAP explainability, persist log,
    update asset state, and auto-create maintenance ticket if failure probability >= 0.70.
    """
    prediction = await asyncio.to_thread(predictor.predict, telemetry)

    asset_res = await db.execute(select(Asset).where(Asset.asset_code == telemetry.asset_code))
    asset = asset_res.scalar_one_or_none()

    mode_label = (
        prediction.predicted_failure_mode
        if prediction.risk_tier != "HEALTHY"
        else "Nominal — No Fault"
    )

    if not asset:
        asset = Asset(
            asset_code=telemetry.asset_code,
            model_type="eSprinter Commercial Van",
            odometer_km=telemetry.odometer_km,
            current_risk_score=prediction.failure_probability,
            status=prediction.risk_tier.lower(),
            predicted_failure_mode=mode_label,
            estimated_rul_hours=prediction.estimated_rul_hours
        )
        db.add(asset)
        await db.flush()
    else:
        # Directly reflect latest telemetry risk score while preserving monotonic lifetime odometer
        asset.current_risk_score = prediction.failure_probability
        asset.status = prediction.risk_tier.lower()
        asset.predicted_failure_mode = mode_label
        asset.estimated_rul_hours = prediction.estimated_rul_hours
        asset.odometer_km = max(asset.odometer_km, telemetry.odometer_km)

    drivers_dict = [d.model_dump() for d in prediction.top_shap_drivers]
    telemetry_log = TelemetryLog(
        asset_id=asset.id,
        battery_soh_pct=telemetry.battery_soh_pct,
        cell_temp_c=telemetry.cell_temp_c,
        motor_temp_c=telemetry.motor_temp_c,
        vibration_rms_mms=telemetry.vibration_rms_mms,
        motor_torque_nm=telemetry.motor_torque_nm,
        failure_prob=prediction.failure_probability,
        shap_drivers=drivers_dict
    )
    db.add(telemetry_log)

    auto_ticket_created = False
    if prediction.failure_probability >= 0.70:
        ticket_res = await db.execute(
            select(MaintenanceTicket)
            .where(MaintenanceTicket.asset_id == asset.id)
            .where(MaintenanceTicket.status.in_(["open", "in_progress"]))
        )
        open_ticket = ticket_res.scalar_one_or_none()

        if not open_ticket:
            severity = "P1" if prediction.failure_probability >= 0.85 else "P2"
            shap_summary_str = "; ".join(
                [f"{d.feature}={d.value} ({d.direction})" for d in prediction.top_shap_drivers]
            )

            new_ticket = MaintenanceTicket(
                asset_id=asset.id,
                severity=severity,
                predicted_failure_mode=prediction.predicted_failure_mode,
                shap_summary=shap_summary_str,
                status="open"
            )
            db.add(new_ticket)
            auto_ticket_created = True

    prediction.auto_ticket_created = auto_ticket_created
    await db.commit()

    return prediction


MAX_BATCH_CSV_BYTES = 50 * 1024 * 1024  # 50MB

_DRIVER_LABELS = {
    "battery_soh_pct": ("Battery SoH", "%"),
    "battery_soc_pct": ("Battery SoC", "%"),
    "cell_temp_c": ("Cell Temp", "°C"),
    "ambient_temp_c": ("Ambient Temp", "°C"),
    "charge_cycles": ("Charge Cycles", ""),
    "motor_temp_c": ("Motor Temp", "°C"),
    "motor_rpm": ("Motor RPM", ""),
    "motor_torque_nm": ("Motor Torque", " Nm"),
    "inverter_efficiency_pct": ("Inverter Eff", "%"),
    "vibration_rms_mms": ("Vibration", " mm/s"),
    "brake_pad_wear_pct": ("Brake Wear", "%"),
    "tire_pressure_psi": ("Tire Press", " psi"),
    "odometer_km": ("Odometer", " km"),
    "thermal_delta_c": ("Cell Temp Delta", "°C"),
    "cycle_soh_degradation_ratio": ("Cycle/SoH Ratio", ""),
    "mechanical_power_kw": ("Mech Power", " kW"),
    "torque_rpm_stress_index": ("Torque Stress", ""),
    "wear_velocity_per_1k_km": ("Wear Rate", ""),
    "vibration_zscore": ("Vibration Z", "σ"),
}


def _format_batch_driver(feat_name: str, val: float, is_risky: bool) -> str:
    label, unit = _DRIVER_LABELS.get(feat_name, (feat_name.replace("_", " "), ""))
    arrow = "▲" if is_risky else "▼"
    return f"{arrow} {label} ({val:.1f}{unit})"


def _score_batch_csv_sync(contents: bytes) -> dict:
    """CPU-bound CSV parsing, schema validation, batch ML scoring, and SHAP driver extraction."""
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {e}")

    column_mapping = {
        'Timestamp': 'timestamp',
        'SoH': 'battery_soh_pct',
        'SoC': 'battery_soc_pct',
        'Battery_Temperature': 'cell_temp_c',
        'Ambient_Temperature': 'ambient_temp_c',
        'Charge_Cycles': 'charge_cycles',
        'Motor_Temperature': 'motor_temp_c',
        'Motor_RPM': 'motor_rpm',
        'Motor_Torque': 'motor_torque_nm',
        'Motor_Vibration': 'vibration_rms_mms',
        'Brake_Pad_Wear': 'brake_pad_wear_pct',
        'Tire_Pressure': 'tire_pressure_psi',
        'Distance_Traveled': 'odometer_km'
    }
    df = df.rename(columns=column_mapping)

    total_rows = len(df)
    if total_rows == 0:
        raise HTTPException(status_code=400, detail="CSV file is empty")

    # Require all core telemetry columns (only inverter_efficiency_pct may be derived from battery_soh_pct)
    required_cols = [c for c in RAW_FEATURE_COLS if c != 'inverter_efficiency_pct']
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise HTTPException(
            status_code=422,
            detail=f"Missing required CSV sensor columns: {', '.join(missing_cols)}"
        )

    # Normalize 0-1 decimal percentages to 0-100 if Kaggle-scaled
    for pct_col in ('battery_soh_pct', 'battery_soc_pct', 'brake_pad_wear_pct'):
        numeric_col = pd.to_numeric(df[pct_col], errors='coerce')
        if numeric_col.isna().any():
            raise HTTPException(status_code=422, detail=f"Invalid or missing numeric values in column '{pct_col}'")
        if numeric_col.max() <= 1.0:
            numeric_col = numeric_col * 100.0
        df[pct_col] = numeric_col

    if 'inverter_efficiency_pct' not in df.columns:
        df['inverter_efficiency_pct'] = 95.0 - (100.0 - df['battery_soh_pct']) * 0.3

    for col in RAW_FEATURE_COLS:
        numeric_col = pd.to_numeric(df[col], errors='coerce')
        if numeric_col.isna().any():
            raise HTTPException(status_code=422, detail=f"Invalid or missing numeric values in column '{col}'")
        df[col] = numeric_col

    X_batch = df[RAW_FEATURE_COLS]

    try:
        probs = predictor.failure_clf.predict_proba(X_batch)[:, 1] if predictor.failure_clf else np.zeros(total_rows)
        modes = predictor.mode_clf.predict(X_batch) if predictor.mode_clf else ["Healthy"] * total_rows
        mode_probs = (
            predictor.mode_clf.predict_proba(X_batch)
            if predictor.mode_clf and hasattr(predictor.mode_clf, "predict_proba")
            else None
        )
        mode_classes = list(predictor.mode_clf.classes_) if predictor.mode_clf and hasattr(predictor.mode_clf, "classes_") else []
        ruls = predictor.rul_reg.predict(X_batch) if predictor.rul_reg else np.ones(total_rows) * 400.0
        ruls = np.maximum(0.0, ruls)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch inference failed: {e}")

    # Compute primary SHAP driver per row in vectorized fashion for <= 500 rows; fast physical heuristic for larger CSVs
    top_drivers: list[str] = []
    batch_shap_computed = False
    if total_rows <= 500 and predictor.failure_clf is not None and predictor.explainer is not None:
        try:
            preprocessor = predictor.failure_clf.named_steps.get('preprocessor')
            physics_transformer = preprocessor.named_steps.get('physics') if preprocessor else None
            full_df = physics_transformer.transform(X_batch) if physics_transformer is not None else X_batch
            transformed_x = preprocessor.transform(X_batch) if preprocessor is not None else X_batch.values
            shap_values = predictor.explainer.shap_values(transformed_x)
            if isinstance(shap_values, list):
                shap_matrix = shap_values[1]
            else:
                shap_matrix = shap_values
            feature_names = RAW_FEATURE_COLS + ENGINEERED_FEATURE_COLS
            for idx in range(total_rows):
                row_shap = shap_matrix[idx]
                top_idx = int(np.argmax(np.abs(row_shap[:len(feature_names)])))
                feat = feature_names[top_idx]
                val = float(full_df.iloc[idx][feat]) if feat in full_df.columns else float(transformed_x[idx][top_idx])
                top_drivers.append(_format_batch_driver(feat, val, float(row_shap[top_idx]) > 0))
            batch_shap_computed = True
        except Exception:
            top_drivers = []

    if not batch_shap_computed:
        for idx in range(total_rows):
            row = X_batch.iloc[idx]
            temp = float(row['cell_temp_c'])
            soh = float(row['battery_soh_pct'])
            vib = float(row['vibration_rms_mms'])
            if temp >= 55.0:
                top_drivers.append(_format_batch_driver("cell_temp_c", temp, True))
            elif soh <= 75.0:
                top_drivers.append(_format_batch_driver("battery_soh_pct", soh, True))
            elif vib >= 5.0:
                top_drivers.append(_format_batch_driver("vibration_rms_mms", vib, True))
            else:
                top_drivers.append(_format_batch_driver("battery_soh_pct", soh, False))

    critical_count = int(np.sum(probs >= 0.70))
    warning_count = int(np.sum((probs >= 0.40) & (probs < 0.70)))
    healthy_count = total_rows - critical_count - warning_count
    avg_rul = float(np.mean(ruls))

    all_results = []
    for idx in range(total_rows):
        prob = float(probs[idx])
        raw_row = df.iloc[idx]
        raw_code = raw_row.get('asset_code') if 'asset_code' in df.columns else None
        if raw_code is None or pd.isna(raw_code) or str(raw_code).strip() == "":
            raw_code = raw_row.get('vehicle_id') if 'vehicle_id' in df.columns else None
        asset_code = (
            str(raw_code).strip()
            if raw_code is not None and not pd.isna(raw_code) and str(raw_code).strip() != ""
            else f"ROW-{idx + 1:03d}"
        )

        if prob >= 0.70:
            tier = "CRITICAL"
        elif prob >= 0.40:
            tier = "WARNING"
        else:
            tier = "HEALTHY"

        if tier == "HEALTHY":
            mode_val = "Nominal — No Fault"
        else:
            mode_val = str(modes[idx])
            if mode_val in ("Healthy", "Nominal — No Fault", ""):
                if mode_probs is not None and mode_classes:
                    non_healthy = [
                        (float(p), str(c))
                        for p, c in zip(mode_probs[idx], mode_classes)
                        if str(c) not in ("Healthy", "Nominal — No Fault", "")
                    ]
                    non_healthy.sort(key=lambda x: x[0], reverse=True)
                    mode_val = non_healthy[0][1] if non_healthy and non_healthy[0][0] > 0 else "Battery"
                else:
                    mode_val = "Battery"

        all_results.append({
            "row_index": idx + 1,
            "asset_code": asset_code,
            "failure_probability": round(prob, 4),
            "risk_tier": tier,
            "predicted_failure_mode": mode_val,
            "estimated_rul_hours": round(float(ruls[idx]), 1),
            "top_driver": top_drivers[idx]
        })

    all_results.sort(key=lambda x: x["failure_probability"], reverse=True)
    alerts = [r for r in all_results if r["failure_probability"] >= 0.40]

    return {
        "total_rows": total_rows,
        "critical_count": critical_count,
        "warning_count": warning_count,
        "healthy_count": healthy_count,
        "avg_rul_hours": round(avg_rul, 1),
        "results": all_results,
        "alerts": alerts,
        "totalRows": total_rows,
        "criticalAlerts": critical_count,
        "warningCount": warning_count,
        "healthyCount": healthy_count,
        "avgFleetRul": round(avg_rul, 1),
        "highRiskAssets": alerts[:25],
    }


@router.post("/predict/batch")
async def predict_batch(file: UploadFile = File(...), db: AsyncSession = Depends(get_db)):
    """Accept a CSV upload (up to 50MB), validate required columns, and score all rows off the event loop."""
    try:
        contents = await file.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read uploaded file: {e}")

    if len(contents) > MAX_BATCH_CSV_BYTES:
        raise HTTPException(status_code=413, detail="CSV file exceeds maximum 50MB upload limit")

    return await asyncio.to_thread(_score_batch_csv_sync, contents)


@router.post("/simulate/tick")
async def simulate_tick(asset_code: str = None, force_warning: bool = False, db: AsyncSession = Depends(get_db)):
    """Generate 1 live telemetry step across the fleet and score it via prediction pipeline."""
    target_code = asset_code or simulator.pick_asset_code()
    asset_res = await db.execute(select(Asset).where(Asset.asset_code == target_code))
    existing_asset = asset_res.scalar_one_or_none()
    current_odometer = existing_asset.odometer_km if existing_asset else None

    telemetry = await asyncio.to_thread(
        simulator.generate_tick,
        asset_code=target_code,
        force_warning=force_warning,
        current_odometer_km=current_odometer,
    )
    prediction = await predict_telemetry(telemetry, db)
    return {
        "telemetry_simulated": telemetry.model_dump(),
        "prediction": prediction.model_dump()
    }


@router.get("/users", response_model=List[dict])
async def list_users(db: AsyncSession = Depends(get_db)):
    """List RBAC users available for maintenance ticket assignment."""
    result = await db.execute(select(User).order_by(User.email))
    users = result.scalars().all()
    return [{"id": u.id, "email": u.email, "role": u.role} for u in users]


@router.get("/tickets", response_model=List[TicketResponse])
async def list_tickets(status_filter: str = None, db: AsyncSession = Depends(get_db)):
    """List maintenance tickets with optional status filter."""
    query = (
        select(MaintenanceTicket)
        .options(selectinload(MaintenanceTicket.asset))
        .order_by(desc(MaintenanceTicket.created_at))
    )
    if status_filter:
        query = query.where(MaintenanceTicket.status == status_filter)

    result = await db.execute(query)
    tickets = result.scalars().all()

    return [
        TicketResponse(
            id=t.id,
            asset_id=t.asset_id,
            asset_code=t.asset.asset_code if t.asset else None,
            severity=t.severity,
            predicted_failure_mode=t.predicted_failure_mode,
            shap_summary=t.shap_summary,
            assigned_to=t.assigned_to,
            status=t.status,
            resolution_notes=t.resolution_notes,
            created_at=t.created_at
        )
        for t in tickets
    ]


@router.patch("/tickets/{ticket_id}", response_model=TicketResponse)
async def update_ticket(
    ticket_id: str,
    update: TicketUpdate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Server-enforced RBAC ticket update endpoint (supervisor assignment, technician/supervisor status updates)."""
    if update.assigned_to is not None and current_user.role != "supervisor":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only supervisors can assign maintenance tickets",
        )

    ticket_res = await db.execute(
        select(MaintenanceTicket)
        .options(selectinload(MaintenanceTicket.asset))
        .where(MaintenanceTicket.id == ticket_id)
    )
    ticket = ticket_res.scalar_one_or_none()

    if not ticket:
        raise HTTPException(status_code=404, detail="Maintenance ticket not found")

    if update.status is not None:
        ticket.status = update.status
    if update.assigned_to is not None:
        if update.assigned_to == "":
            ticket.assigned_to = None
        else:
            user_res = await db.execute(
                select(User).where(
                    (User.id == update.assigned_to) | (User.email == update.assigned_to)
                )
            )
            user = user_res.scalar_one_or_none()
            if not user:
                raise HTTPException(status_code=404, detail=f"User {update.assigned_to} not found")
            ticket.assigned_to = user.id
    if update.resolution_notes is not None:
        ticket.resolution_notes = update.resolution_notes

    await db.commit()
    await db.refresh(ticket)

    return TicketResponse(
        id=ticket.id,
        asset_id=ticket.asset_id,
        asset_code=ticket.asset.asset_code if ticket.asset else None,
        severity=ticket.severity,
        predicted_failure_mode=ticket.predicted_failure_mode,
        shap_summary=ticket.shap_summary,
        assigned_to=ticket.assigned_to,
        status=ticket.status,
        resolution_notes=ticket.resolution_notes,
        created_at=ticket.created_at
    )
