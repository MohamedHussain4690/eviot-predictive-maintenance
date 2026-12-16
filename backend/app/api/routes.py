"""
FastAPI REST endpoints for EV fleet asset management, real-time predictions, simulation, batch CSV scoring, and maintenance tickets.
"""
import asyncio
from collections import defaultdict, deque
import io
import time
import pandas as pd
import numpy as np
from typing import List
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status, UploadFile, File, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select
from sqlalchemy.orm import selectinload
from sqlalchemy import desc, text

from app.auth import create_access_token, get_current_user, verify_password
from app.config import settings
from app.db.session import get_db, prune_telemetry_logs
from app.db.models import Asset, TelemetryLog, MaintenanceTicket, User
from app.schemas.telemetry import (
    TelemetryInput,
    PredictionResponse,
    TicketUpdate,
    TicketResponse,
    LoginRequest,
    DemoLoginRequest,
    AuthTokenResponse,
    AuthUserInfo,
    BatchInspectRowRequest,
    BatchTicketRequest,
    RemediationPlan,
)
from app.services.predictor import predictor, NOMINAL_SENSOR_BASELINES
from app.services.simulator import simulator
from ml.features import RAW_FEATURE_COLS, ENGINEERED_FEATURE_COLS

router = APIRouter(prefix="/api/v1", tags=["Predictive Maintenance API"])

LOGIN_RATE_LIMIT_MAX_ATTEMPTS = 10
LOGIN_RATE_LIMIT_WINDOW_SECS = 60.0
_LOGIN_FAILURE_LOG: dict[str, deque[float]] = defaultdict(deque)


def reset_login_rate_limiter():
    """Clear sliding-window login failure state (used in isolated tests)."""
    _LOGIN_FAILURE_LOG.clear()


def _prune_login_attempts(key: str, now: float) -> deque[float]:
    attempts = _LOGIN_FAILURE_LOG[key]
    cutoff = now - LOGIN_RATE_LIMIT_WINDOW_SECS
    while attempts and attempts[0] < cutoff:
        attempts.popleft()
    return attempts


@router.get("/health")
async def health_check(response: Response, db: AsyncSession = Depends(get_db)):
    """Health check endpoint verifying database connectivity and ML model readiness."""
    db_ok = False
    try:
        await db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    healthy = bool(predictor.is_loaded and db_ok)
    if not healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    payload: dict = {
        "status": "healthy" if healthy else "degraded",
        "database": "connected" if db_ok else "unavailable",
        "model_loaded": predictor.is_loaded,
        "metrics": predictor.metrics,
    }
    if not settings.is_production:
        payload["demo_auth_enabled"] = settings.enable_demo_auth
    return payload


from ml.data_generator import load_or_compute_drift_baselines

_TRAINING_DRIFT_BASELINES: dict[str, dict[str, float]] = load_or_compute_drift_baselines()


@router.get("/monitoring/drift")
async def get_telemetry_drift(
    limit: int = Query(default=200, ge=1, le=2000),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Compare recent logged telemetry channels against the unified training envelope."""
    log_res = await db.execute(
        select(TelemetryLog).order_by(desc(TelemetryLog.recorded_at)).limit(limit)
    )
    logs = log_res.scalars().all()
    asset_res = await db.execute(select(Asset.odometer_km))
    odometers = [float(o) for o in asset_res.scalars().all() if o is not None]

    channels: dict[str, list[float]] = {
        "battery_soh_pct": [float(x.battery_soh_pct) for x in logs],
        "cell_temp_c": [float(x.cell_temp_c) for x in logs],
        "motor_temp_c": [float(x.motor_temp_c) for x in logs],
        "vibration_rms_mms": [float(x.vibration_rms_mms) for x in logs],
        "motor_torque_nm": [float(x.motor_torque_nm) for x in logs],
        "odometer_km": odometers,
    }

    feature_reports: dict[str, dict] = {}
    max_abs_z = 0.0
    total_oor = 0
    total_points = 0
    for name, values in channels.items():
        ref = _TRAINING_DRIFT_BASELINES[name]
        if not values:
            feature_reports[name] = {
                "sample_count": 0,
                "live_mean": None,
                "train_mean": ref["mean"],
                "z_shift": 0.0,
                "out_of_envelope_rate": 0.0,
            }
            continue
        arr = np.asarray(values, dtype=float)
        live_mean = float(arr.mean())
        z_shift = (live_mean - ref["mean"]) / max(ref["std"], 1e-6)
        oor_count = int(((arr < ref["min"]) | (arr > ref["max"])).sum())
        max_abs_z = max(max_abs_z, abs(z_shift))
        total_oor += oor_count
        total_points += len(values)
        feature_reports[name] = {
            "sample_count": len(values),
            "live_mean": round(live_mean, 2),
            "train_mean": ref["mean"],
            "z_shift": round(z_shift, 3),
            "out_of_envelope_rate": round(oor_count / len(values), 4),
        }

    overall_oor_rate = round(total_oor / max(1, total_points), 4)
    drift_status = (
        "drifted"
        if overall_oor_rate > 0.05 or max_abs_z > 2.0
        else "nominal"
    )
    return {
        "status": drift_status,
        "evaluated_logs": len(logs),
        "evaluated_assets": len(odometers),
        "max_abs_z_shift": round(max_abs_z, 3),
        "out_of_envelope_rate": overall_oor_rate,
        "features": feature_reports,
    }


@router.post("/auth/login", response_model=AuthTokenResponse)
async def login(credentials: LoginRequest, request: Request, db: AsyncSession = Depends(get_db)):
    """Authenticate a fleet user with sliding-window brute-force rate limiting."""
    client_host = request.client.host if request.client else "unknown"
    rate_key = f"{client_host}:{credentials.email.strip().lower()}"
    now = time.monotonic()
    attempts = _prune_login_attempts(rate_key, now)
    if len(attempts) >= LOGIN_RATE_LIMIT_MAX_ATTEMPTS:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many failed login attempts. Please wait 60 seconds before retrying.",
            headers={"Retry-After": str(int(LOGIN_RATE_LIMIT_WINDOW_SECS))},
        )

    res = await db.execute(select(User).where(User.email == credentials.email))
    user = res.scalar_one_or_none()
    if user is None or not verify_password(credentials.password, user.password_hash):
        attempts.append(now)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )

    _LOGIN_FAILURE_LOG.pop(rate_key, None)
    token = create_access_token(user.id, user.email, user.role)
    return AuthTokenResponse(
        access_token=token,
        user=AuthUserInfo(id=user.id, email=user.email, role=user.role),
    )


@router.post("/auth/demo-login", response_model=AuthTokenResponse)
async def demo_login(request: DemoLoginRequest, db: AsyncSession = Depends(get_db)):
    """Issue a signed bearer token for a seeded demo role when enabled outside production."""
    if settings.is_production or not settings.enable_demo_auth:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Demo authentication is disabled in this environment",
        )
    res = await db.execute(
        select(User).where(User.role == request.role).order_by(User.email)
    )
    user = res.scalars().first()
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No demo account configured for role {request.role}",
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
async def list_assets(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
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
async def get_asset_telemetry(
    asset_code: str,
    limit: int = Query(50, ge=1, le=200),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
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
async def predict_telemetry(
    telemetry: TelemetryInput,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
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
    await db.flush()
    await prune_telemetry_logs(db, asset_id=asset.id)
    simulator.sync_vehicle_from_telemetry(telemetry)

    _, auto_ticket_created = await _reconcile_asset_tickets(
        db=db,
        asset_id=asset.id,
        prediction=prediction,
        create_threshold=0.40,
        p1_threshold=0.70,
    )

    prediction.auto_ticket_created = auto_ticket_created
    await db.commit()

    return prediction


async def _reconcile_asset_tickets(
    db: AsyncSession,
    asset_id: str,
    prediction: PredictionResponse,
    create_threshold: float = 0.40,
    p1_threshold: float = 0.70,
) -> tuple[MaintenanceTicket | None, bool]:
    """Create, upgrade, or auto-close active tickets in response to freshly scored telemetry."""
    active_res = await db.execute(
        select(MaintenanceTicket)
        .where(MaintenanceTicket.asset_id == asset_id)
        .where(MaintenanceTicket.status.in_(["open", "in_progress"]))
    )
    active_tickets = active_res.scalars().all()

    if prediction.failure_probability < 0.40:
        for ticket in active_tickets:
            ticket.status = "resolved"
            if not ticket.resolution_notes or not ticket.resolution_notes.strip():
                ticket.resolution_notes = (
                    "Auto-closed: live telemetry recovered into HEALTHY tier (< 40% failure risk)."
                )
        return None, False

    if prediction.failure_probability >= create_threshold:
        desired_severity = "P1" if prediction.failure_probability >= p1_threshold else "P2"
        if active_tickets:
            primary = active_tickets[0]
            if desired_severity == "P1" and primary.severity != "P1":
                primary.severity = "P1"
            return primary, False

        ticket_mode = prediction.predicted_failure_mode
        if ticket_mode in ("Healthy", "Nominal — No Fault", ""):
            ticket_mode = "Battery"
        shap_summary_str = "; ".join(
            f"{d.feature}={d.value} ({d.direction})" for d in prediction.top_shap_drivers
        )
        new_ticket = MaintenanceTicket(
            asset_id=asset_id,
            severity=desired_severity,
            predicted_failure_mode=ticket_mode,
            shap_summary=shap_summary_str,
            status="open",
        )
        db.add(new_ticket)
        return new_ticket, True

    return (active_tickets[0] if active_tickets else None), False


MAX_BATCH_CSV_BYTES = 50 * 1024 * 1024  # 50MB


_COLUMN_ALIAS_GROUPS: dict[str, tuple[str, ...]] = {
    "battery_soh_pct": ("battery_soh_pct", "soh", "battery_soh", "soh_pct"),
    "battery_soc_pct": ("battery_soc_pct", "soc", "battery_soc", "soc_pct"),
    "cell_temp_c": ("cell_temp_c", "battery_temperature", "battery_temp", "cell_temp"),
    "ambient_temp_c": ("ambient_temp_c", "ambient_temperature", "ambient_temp"),
    "motor_temp_c": ("motor_temp_c", "motor_temperature", "motor_temp"),
    "motor_torque_nm": ("motor_torque_nm", "motor_torque", "torque"),
    "motor_rpm": ("motor_rpm", "rpm"),
    "vibration_rms_mms": ("vibration_rms_mms", "motor_vibration", "vibration"),
    "brake_pad_wear_pct": ("brake_pad_wear_pct", "brake_pad_wear", "brake_wear"),
    "charge_cycles": ("charge_cycles", "cycles"),
    "tire_pressure_psi": ("tire_pressure_psi", "tire_pressure"),
    "odometer_km": ("odometer_km", "distance_traveled", "odometer", "mileage_km"),
    "inverter_efficiency_pct": ("inverter_efficiency_pct", "inverter_efficiency", "inverter_eff"),
    "asset_code": ("asset_code", "vehicle_id", "van_id", "id", "unit_id"),
}

_ALIAS_TO_CANONICAL: dict[str, str] = {
    alias: canonical
    for canonical, aliases in _COLUMN_ALIAS_GROUPS.items()
    for alias in aliases
}


def _normalize_batch_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map case-insensitive CSV aliases to canonical schema columns without duplicates."""
    rename_map: dict[str, str] = {}
    claimed_canonical: set[str] = set()

    # Preserve exact canonical names first so secondary aliases don't collide
    for col in df.columns:
        normalized_key = str(col).strip().lower().replace(" ", "_").replace("-", "_")
        if normalized_key in _COLUMN_ALIAS_GROUPS and normalized_key not in claimed_canonical:
            rename_map[col] = normalized_key
            claimed_canonical.add(normalized_key)

    for col in df.columns:
        if col in rename_map:
            continue
        normalized_key = str(col).strip().lower().replace(" ", "_").replace("-", "_")
        canonical = _ALIAS_TO_CANONICAL.get(normalized_key)
        if canonical and canonical not in claimed_canonical:
            rename_map[col] = canonical
            claimed_canonical.add(canonical)

    return df.rename(columns=rename_map)


def _score_batch_csv_sync(contents: bytes) -> dict:
    """CPU-bound CSV parsing, schema-resilient column aliasing & imputation, batch ML scoring, and SHAP extraction."""
    max_rows = settings.max_batch_csv_rows
    try:
        df = pd.read_csv(io.BytesIO(contents), nrows=max_rows + 1)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {e}")

    total_rows = len(df)
    if total_rows == 0:
        raise HTTPException(status_code=400, detail="CSV file is empty")
    if total_rows > max_rows:
        raise HTTPException(
            status_code=413,
            detail=f"CSV exceeds maximum {max_rows:,} row processing limit.",
        )

    df = _normalize_batch_columns(df)

    recognized_features = [col for col in RAW_FEATURE_COLS if col in df.columns]
    if not recognized_features:
        raise HTTPException(
            status_code=422,
            detail="CSV contains zero recognizable EV telemetry columns.",
        )

    imputed_columns: list[str] = []

    # 1. Normalize present 0-1 decimal percentage columns to 0-100 before baseline imputation
    for pct_col in ("battery_soh_pct", "battery_soc_pct", "brake_pad_wear_pct"):
        if pct_col in df.columns:
            numeric_col = pd.to_numeric(df[pct_col], errors="coerce")
            if numeric_col.notna().any():
                if float(numeric_col.max()) <= 1.0:
                    numeric_col = numeric_col * 100.0
                if numeric_col.isna().any():
                    numeric_col = numeric_col.fillna(NOMINAL_SENSOR_BASELINES[pct_col])
                    imputed_columns.append(pct_col)
                df[pct_col] = numeric_col
            else:
                df[pct_col] = NOMINAL_SENSOR_BASELINES[pct_col]
                imputed_columns.append(pct_col)
        else:
            df[pct_col] = NOMINAL_SENSOR_BASELINES[pct_col]
            imputed_columns.append(pct_col)

    # 2. Impute all remaining primary/secondary sensor columns with nominal operating baselines
    for col in RAW_FEATURE_COLS:
        if col in ("battery_soh_pct", "battery_soc_pct", "brake_pad_wear_pct", "inverter_efficiency_pct"):
            continue
        if col in df.columns:
            numeric_col = pd.to_numeric(df[col], errors="coerce")
            if numeric_col.notna().any():
                if numeric_col.isna().any():
                    numeric_col = numeric_col.fillna(NOMINAL_SENSOR_BASELINES[col])
                    imputed_columns.append(col)
                df[col] = numeric_col
            else:
                df[col] = NOMINAL_SENSOR_BASELINES[col]
                imputed_columns.append(col)
        else:
            df[col] = NOMINAL_SENSOR_BASELINES[col]
            imputed_columns.append(col)

    # 3. Derive or baseline-fill inverter_efficiency_pct using available SoH and motor heat
    if "inverter_efficiency_pct" in df.columns:
        numeric_inv = pd.to_numeric(df["inverter_efficiency_pct"], errors="coerce")
        if numeric_inv.notna().any():
            if numeric_inv.isna().any():
                numeric_inv = numeric_inv.fillna(NOMINAL_SENSOR_BASELINES["inverter_efficiency_pct"])
                imputed_columns.append("inverter_efficiency_pct")
            df["inverter_efficiency_pct"] = numeric_inv
        else:
            df["inverter_efficiency_pct"] = np.clip(
                94.5
                - np.maximum(0.0, 92.0 - df["battery_soh_pct"]) * 0.25
                - np.maximum(0.0, df["motor_temp_c"] - 60.0) * 0.15,
                75.0,
                96.5,
            )
            imputed_columns.append("inverter_efficiency_pct")
    else:
        df["inverter_efficiency_pct"] = np.clip(
            94.5
            - np.maximum(0.0, 92.0 - df["battery_soh_pct"]) * 0.25
            - np.maximum(0.0, df["motor_temp_c"] - 60.0) * 0.15,
            75.0,
            96.5,
        )
        imputed_columns.append("inverter_efficiency_pct")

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

    # Compute top 4 SHAP drivers via TreeExplainer for all rows when <= 500, or top 200 highest-risk/flagged rows for massive CSVs
    shap_drivers_by_idx: dict[int, list[dict]] = {}
    if predictor.failure_clf is not None and predictor.explainer is not None:
        try:
            target_indices = (
                list(range(total_rows))
                if total_rows <= 500
                else [int(i) for i in np.argsort(probs)[::-1][:200]]
            )
            X_subset = X_batch.iloc[target_indices]
            preprocessor = predictor.failure_clf.named_steps.get('preprocessor')
            physics_transformer = preprocessor.named_steps.get('physics') if preprocessor else None
            full_df = physics_transformer.transform(X_subset) if physics_transformer is not None else X_subset
            transformed_x = preprocessor.transform(X_subset) if preprocessor is not None else X_subset.values
            shap_values = predictor.explainer.shap_values(transformed_x)
            shap_matrix = shap_values[1] if isinstance(shap_values, list) else shap_values
            feature_names = RAW_FEATURE_COLS + ENGINEERED_FEATURE_COLS

            for pos, orig_idx in enumerate(target_indices):
                row_shap = shap_matrix[pos]
                impacts = []
                for feat_pos, feat_name in enumerate(feature_names[:len(row_shap)]):
                    val = (
                        float(full_df.iloc[pos][feat_name])
                        if feat_name in full_df.columns
                        else float(transformed_x[pos][feat_pos])
                    )
                    imp = float(row_shap[feat_pos])
                    impacts.append((feat_name, val, abs(imp), imp))
                impacts.sort(key=lambda x: x[2], reverse=True)
                shap_drivers_by_idx[orig_idx] = [
                    {
                        "feature": feat_name,
                        "value": round(val, 2),
                        "impact": round(abs(imp), 3),
                        "direction": "increases_risk" if imp > 0 else "decreases_risk",
                    }
                    for feat_name, val, _, imp in impacts[:4]
                ]
        except Exception:
            shap_drivers_by_idx = {}

    critical_count = int(np.sum(probs >= 0.70))
    warning_count = int(np.sum((probs >= 0.40) & (probs < 0.70)))
    healthy_count = total_rows - critical_count - warning_count
    avg_rul = float(np.mean(ruls))

    vehicles = []
    for idx in range(total_rows):
        prob = float(probs[idx])
        raw_row = df.iloc[idx]
        raw_code = raw_row.get('asset_code') if 'asset_code' in df.columns else None
        if raw_code is None or pd.isna(raw_code) or str(raw_code).strip() == "":
            raw_code = raw_row.get('vehicle_id') if 'vehicle_id' in df.columns else None
        asset_code = (
            str(raw_code).strip()
            if raw_code is not None and not pd.isna(raw_code) and str(raw_code).strip() != ""
            else f"ROW-{idx + 1:04d}"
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

        vehicles.append({
            "row_index": idx + 1,
            "asset_code": asset_code,
            "failure_probability": round(prob, 4),
            "risk_tier": tier,
            "predicted_failure_mode": mode_val,
            "estimated_rul_hours": round(float(ruls[idx]), 1),
            "telemetry": {
                "battery_soh_pct": round(float(raw_row["battery_soh_pct"]), 1),
                "battery_soc_pct": round(float(raw_row["battery_soc_pct"]), 1),
                "cell_temp_c": round(float(raw_row["cell_temp_c"]), 1),
                "ambient_temp_c": round(float(raw_row["ambient_temp_c"]), 1),
                "motor_temp_c": round(float(raw_row["motor_temp_c"]), 1),
                "motor_torque_nm": round(float(raw_row["motor_torque_nm"]), 1),
                "motor_rpm": round(float(raw_row["motor_rpm"]), 0),
                "inverter_efficiency_pct": round(float(raw_row["inverter_efficiency_pct"]), 1),
                "vibration_rms_mms": round(float(raw_row["vibration_rms_mms"]), 2),
                "brake_pad_wear_pct": round(float(raw_row["brake_pad_wear_pct"]), 1),
                "charge_cycles": int(round(float(raw_row["charge_cycles"]))),
                "tire_pressure_psi": round(float(raw_row["tire_pressure_psi"]), 1),
                "odometer_km": round(float(raw_row["odometer_km"]), 1),
            },
            "shap_drivers": shap_drivers_by_idx.get(idx, []),
        })

    vehicles.sort(key=lambda x: x["failure_probability"], reverse=True)

    return {
        "total_rows": total_rows,
        "critical_count": critical_count,
        "warning_count": warning_count,
        "healthy_count": healthy_count,
        "avg_rul_hours": round(avg_rul, 1),
        "imputed_columns": imputed_columns,
        "vehicles": vehicles,
    }


@router.post("/predict/batch")
async def predict_batch(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Accept a CSV upload (up to 50MB), validate required columns, and score all rows off the event loop."""
    try:
        contents = await file.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read uploaded file: {e}")

    if len(contents) > MAX_BATCH_CSV_BYTES:
        raise HTTPException(status_code=413, detail="CSV file exceeds maximum 50MB upload limit")

    return await asyncio.to_thread(_score_batch_csv_sync, contents)


@router.post("/predict/inspect-row")
async def inspect_batch_row(
    payload: BatchInspectRowRequest,
    current_user: User = Depends(get_current_user),
):
    """Compute top-4 TreeExplainer SHAP risk drivers on demand for a selected batch CSV vehicle."""
    drivers = await asyncio.to_thread(predictor.inspect_row_shap, payload.model_dump(), 4)
    return {
        "asset_code": payload.asset_code,
        "shap_drivers": [d.model_dump() for d in drivers],
    }


def get_remediation_plan(failure_mode: str, shap_summary: str | None = None) -> RemediationPlan:
    """Map predicted failure mode and top SHAP root causes into an actionable repair playbook."""
    mode = (failure_mode or "").lower()
    drivers = (shap_summary or "").lower()

    has_brake = "brake_pad_wear" in drivers or "wear_velocity" in drivers or "brake" in mode
    has_vibration = "vibration" in drivers
    has_motor_heat = "motor_temp" in drivers or "torque" in drivers or "rpm" in drivers
    has_cell_heat = "cell_temp" in drivers or "thermal_delta" in drivers
    has_inverter = "inverter_efficiency" in drivers

    if "thermal" in mode or (has_cell_heat and "battery" not in mode and "drivetrain" not in mode):
        parts = ["Dielectric Coolant Pack", "Thermal Manifold Valve"]
        parts.append("Motor Stator Coolant Pump" if has_motor_heat else "Cell NTC Sensor Harness")
        steps = [
            "Isolate HV bus, pressure-test glycol coolant loop, and check manifold valve actuation.",
            (
                "Flush stator cooling jacket and verify motor thermistor calibration under no-load spin."
                if has_motor_heat
                else "Inspect battery plate thermal pads for delamination and replace faulty cell NTC harness."
            ),
            "Refill dielectric coolant, bleed air pockets, and confirm cell delta < 5°C at 30kW load.",
        ]
        return RemediationPlan(
            title="Thermal Management & Coolant Loop Service",
            estimated_service_mins=60 if not has_motor_heat else 90,
            required_parts=parts,
            steps=steps,
        )

    if "drivetrain" in mode or has_brake or has_vibration:
        if has_brake:
            return RemediationPlan(
                title="Traction Motor Bearing & Brake Assembly Overhaul",
                estimated_service_mins=75,
                required_parts=[
                    "Heavy-Duty Regenerative Brake Pad Kit",
                    "Ventilated Rotor Disc Pair",
                    "Drive Axle Bearing Seal",
                ],
                steps=[
                    "Lift vehicle, remove caliper assemblies, and replace worn brake pads and scored rotors.",
                    "Inspect drive shaft bearings and rotor runout; torque hub fasteners to OEM spec.",
                    "Bed brake pads, clear regen-blending faults, and verify vibration RMS < 1.8 mm/s.",
                ],
            )
        return RemediationPlan(
            title="Traction Motor Bearing & Drivetrain Alignment Service",
            estimated_service_mins=120,
            required_parts=[
                "Ceramic Traction Bearing Kit",
                "Shaft Spline Coupling Sleeve",
                "Inverter Phase Bus Seal",
            ],
            steps=[
                "Lock out HV traction inverter and inspect motor output shaft radial play and bearing noise.",
                "Replace worn traction bearings, re-shim gearbox housing, and check laser shaft alignment.",
                "Run 5-minute dynamometer sweep to confirm RMS vibration < 1.8 mm/s and motor temp < 60°C.",
            ],
        )

    # Default / Battery subsystem playbook
    parts = ["HV Cell Balancing Module", "BMS Busbar Contact Kit"]
    parts.append("Inverter DC-Link Capacitor Module" if has_inverter else "Thermal Interface Pad Set")
    steps = [
        "Perform HV safety lockout, read BMS cell-voltage spread, and isolate weak module groups.",
        (
            "Service inverter DC-link contacts and clean corroded HV busbar terminals."
            if has_inverter
            else "Run active cell balancing cycle and replace high-resistance BMS interconnect harness."
        ),
        "Reset BMS state-of-health counters and verify pack resistance & OCV stability under charge.",
    ]
    return RemediationPlan(
        title="HV Battery Cell Balancing & Module Inspection",
        estimated_service_mins=90,
        required_parts=parts,
        steps=steps,
    )


def _serialize_ticket(ticket: MaintenanceTicket, asset_code: str | None = None) -> TicketResponse:
    """Build a TicketResponse enriched with a prescriptive RemediationPlan."""
    resolved_code = asset_code if asset_code is not None else (ticket.asset.asset_code if ticket.asset else None)
    return TicketResponse(
        id=ticket.id,
        asset_id=ticket.asset_id,
        asset_code=resolved_code,
        severity=ticket.severity,
        predicted_failure_mode=ticket.predicted_failure_mode,
        shap_summary=ticket.shap_summary,
        assigned_to=ticket.assigned_to,
        status=ticket.status,
        resolution_notes=ticket.resolution_notes,
        remediation_plan=get_remediation_plan(ticket.predicted_failure_mode, ticket.shap_summary),
        created_at=ticket.created_at,
    )


def _status_from_risk(failure_probability: float) -> str:
    """Map continuous risk score to canonical lowercase asset status."""
    if failure_probability >= 0.70:
        return "critical"
    if failure_probability >= 0.40:
        return "warning"
    return "healthy"


@router.post("/fleet/promote-batch-vehicle")
@router.post("/tickets/from-batch")
async def promote_batch_vehicle(
    payload: BatchTicketRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Promote a selected batch CSV vehicle to the live dashboard with authoritative server-side scoring:
    1. Re-score sensor payload via predictor.predict (ignoring untrusted client risk fields)
    2. Upsert Asset in Fleet Telemetry Matrix
    3. Insert TelemetryLog record so Telemetry Waveform Chart renders immediately
    4. Create P1 (>= 0.70) or P2 (0.40-0.69) MaintenanceTicket if flagged and no open ticket exists
    """
    tel = payload.telemetry
    telemetry_input = TelemetryInput(
        asset_code=payload.asset_code,
        battery_soh_pct=tel.battery_soh_pct,
        battery_soc_pct=tel.battery_soc_pct,
        cell_temp_c=tel.cell_temp_c,
        ambient_temp_c=tel.ambient_temp_c,
        charge_cycles=int(round(tel.charge_cycles)),
        motor_temp_c=tel.motor_temp_c,
        motor_rpm=tel.motor_rpm,
        motor_torque_nm=tel.motor_torque_nm,
        inverter_efficiency_pct=tel.inverter_efficiency_pct,
        vibration_rms_mms=tel.vibration_rms_mms,
        brake_pad_wear_pct=tel.brake_pad_wear_pct,
        tire_pressure_psi=tel.tire_pressure_psi,
        odometer_km=tel.odometer_km,
    )
    prediction = await asyncio.to_thread(predictor.predict, telemetry_input)

    status_val = _status_from_risk(prediction.failure_probability)
    tier_val = status_val.upper()
    mode_label = (
        prediction.predicted_failure_mode
        if tier_val != "HEALTHY"
        else "Nominal — No Fault"
    )

    # Step 1: Upsert Asset using server-scored values
    asset_res = await db.execute(select(Asset).where(Asset.asset_code == payload.asset_code))
    asset = asset_res.scalar_one_or_none()
    if not asset:
        asset = Asset(
            asset_code=payload.asset_code,
            model_type="External Fleet EV",
            odometer_km=tel.odometer_km,
            current_risk_score=prediction.failure_probability,
            status=status_val,
            predicted_failure_mode=mode_label,
            estimated_rul_hours=prediction.estimated_rul_hours,
        )
        db.add(asset)
        await db.flush()
    else:
        asset.current_risk_score = prediction.failure_probability
        asset.status = status_val
        asset.predicted_failure_mode = mode_label
        asset.estimated_rul_hours = prediction.estimated_rul_hours
        asset.odometer_km = max(asset.odometer_km, tel.odometer_km)

    # Step 2: Insert TelemetryLog for the Telemetry Waveform Chart and sync simulator state
    drivers_json = [d.model_dump() for d in prediction.top_shap_drivers]
    telemetry_log = TelemetryLog(
        asset_id=asset.id,
        battery_soh_pct=tel.battery_soh_pct,
        cell_temp_c=tel.cell_temp_c,
        motor_temp_c=tel.motor_temp_c,
        vibration_rms_mms=tel.vibration_rms_mms,
        motor_torque_nm=tel.motor_torque_nm,
        failure_prob=prediction.failure_probability,
        shap_drivers=drivers_json,
    )
    db.add(telemetry_log)
    await db.flush()
    await prune_telemetry_logs(db, asset_id=asset.id)
    simulator.sync_vehicle_from_telemetry(telemetry_input)

    # Step 3: Reconcile P1/P2 MaintenanceTicket state (auto-close if healthy, upgrade/create if >= 0.40)
    ticket_obj, ticket_created = await _reconcile_asset_tickets(
        db=db,
        asset_id=asset.id,
        prediction=prediction,
        create_threshold=0.40,
        p1_threshold=0.70,
    )

    await db.commit()
    await db.refresh(asset)
    if ticket_obj is not None:
        await db.refresh(ticket_obj)

    asset_payload = {
        "id": asset.id,
        "asset_code": asset.asset_code,
        "model_type": asset.model_type,
        "odometer_km": asset.odometer_km,
        "current_risk_score": asset.current_risk_score,
        "status": asset.status,
        "predicted_failure_mode": asset.predicted_failure_mode,
        "estimated_rul_hours": asset.estimated_rul_hours,
        "updated_at": asset.updated_at.isoformat() if asset.updated_at else None,
    }
    ticket_payload = (
        _serialize_ticket(ticket_obj, asset.asset_code).model_dump()
        if ticket_obj is not None
        else None
    )

    return {
        "asset": asset_payload,
        "ticket_created": ticket_created,
        "ticket": ticket_payload,
    }


@router.post("/simulate/tick")
async def simulate_tick(
    asset_code: str = None,
    force_warning: bool = False,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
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
    prediction = await predict_telemetry(telemetry, current_user=current_user, db=db)
    return {
        "telemetry_simulated": telemetry.model_dump(),
        "prediction": prediction.model_dump()
    }


@router.get("/users", response_model=List[dict])
async def list_users(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """List RBAC users available for maintenance ticket assignment."""
    result = await db.execute(select(User).order_by(User.email))
    users = result.scalars().all()
    return [{"id": u.id, "email": u.email, "role": u.role} for u in users]


@router.get("/tickets", response_model=List[TicketResponse])
async def list_tickets(
    status_filter: str = None,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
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

    return [_serialize_ticket(t) for t in tickets]


@router.patch("/tickets/{ticket_id}", response_model=TicketResponse)
async def update_ticket(
    ticket_id: str,
    update: TicketUpdate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Server-enforced RBAC ticket update endpoint with closed-loop vehicle recovery on resolve."""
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

    previous_status = ticket.status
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

    plan = get_remediation_plan(ticket.predicted_failure_mode, ticket.shap_summary)

    if update.resolution_notes is not None and update.resolution_notes.strip():
        ticket.resolution_notes = update.resolution_notes.strip()

    # Closed-loop recovery: apply post-repair nominal telemetry when transitioning to resolved
    if update.status == "resolved" and previous_status != "resolved":
        if not ticket.resolution_notes or not ticket.resolution_notes.strip():
            ticket.resolution_notes = f"Completed {plan.title} — post-repair telemetry verified nominal."

        asset = ticket.asset
        if asset is not None:
            latest_log_res = await db.execute(
                select(TelemetryLog)
                .where(TelemetryLog.asset_id == asset.id)
                .order_by(desc(TelemetryLog.recorded_at))
                .limit(1)
            )
            latest_log = latest_log_res.scalar_one_or_none()
            current_soh = latest_log.battery_soh_pct if latest_log else 91.0
            restored_soh = max(float(current_soh), 91.0)

            post_repair_input = TelemetryInput(
                asset_code=asset.asset_code,
                battery_soh_pct=round(restored_soh, 1),
                battery_soc_pct=82.0,
                cell_temp_c=28.0,
                ambient_temp_c=22.0,
                charge_cycles=180,
                motor_temp_c=52.0,
                motor_rpm=2200.0,
                motor_torque_nm=140.0,
                inverter_efficiency_pct=95.0,
                vibration_rms_mms=1.4,
                brake_pad_wear_pct=15.0,
                tire_pressure_psi=35.0,
                odometer_km=float(asset.odometer_km),
            )
            post_pred = await asyncio.to_thread(predictor.predict, post_repair_input)
            recovered_status = _status_from_risk(post_pred.failure_probability)

            asset.current_risk_score = post_pred.failure_probability
            asset.status = recovered_status
            asset.predicted_failure_mode = (
                "Nominal — No Fault"
                if post_pred.risk_tier == "HEALTHY"
                else post_pred.predicted_failure_mode
            )
            asset.estimated_rul_hours = post_pred.estimated_rul_hours

            repair_log = TelemetryLog(
                asset_id=asset.id,
                battery_soh_pct=post_repair_input.battery_soh_pct,
                cell_temp_c=post_repair_input.cell_temp_c,
                motor_temp_c=post_repair_input.motor_temp_c,
                vibration_rms_mms=post_repair_input.vibration_rms_mms,
                motor_torque_nm=post_repair_input.motor_torque_nm,
                failure_prob=post_pred.failure_probability,
                shap_drivers=[d.model_dump() for d in post_pred.top_shap_drivers],
            )
            db.add(repair_log)
            simulator.reset_vehicle_state(asset.asset_code, float(asset.odometer_km))

    await db.commit()
    await db.refresh(ticket)

    return _serialize_ticket(ticket)
