"""
Async SQLAlchemy database engine, session manager, and seed helper.
Gates demo credentials behind ENABLE_DEMO_AUTH and seeds real ML-scored telemetry trajectories.
"""
from datetime import datetime, timedelta, timezone
from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.future import select

from app.config import settings
from app.db.models import Base, User, Asset, TelemetryLog, MaintenanceTicket
from app.schemas.telemetry import TelemetryInput
from app.services.predictor import predictor, infer_failure_mode_from_features

# Default SQLite async URL loaded via centralized Settings
DATABASE_URL = settings.database_url

# Create async engine
engine = create_async_engine(DATABASE_URL, echo=False, future=True)

# Async session factory
AsyncSessionLocal = async_sessionmaker(
    engine, class_=AsyncSession, expire_on_commit=False, autoflush=False
)


async def get_db() -> AsyncSession:
    """Dependency generator for FastAPI routes to obtain an async database session."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


def _status_from_risk(risk_score: float) -> str:
    """Derive canonical asset status string strictly from risk score thresholds."""
    if risk_score >= 0.70:
        return "critical"
    if risk_score >= 0.40:
        return "warning"
    return "healthy"


def _ensure_asset_columns(sync_conn):
    """Safely add newly introduced columns on existing SQLite databases."""
    inspector = inspect(sync_conn)
    if "assets" in inspector.get_table_names():
        col_names = {col["name"] for col in inspector.get_columns("assets")}
        if "predicted_failure_mode" not in col_names:
            sync_conn.execute(
                text(
                    "ALTER TABLE assets ADD COLUMN predicted_failure_mode VARCHAR(50) NOT NULL DEFAULT 'Nominal — No Fault'"
                )
            )


def _seed_profile_for_asset(idx: int, asset_code: str, odometer_km: float) -> list[TelemetryInput]:
    """Build 3 realistic historical snapshots (-40m, -20m, now) for an initial seeded vehicle."""
    # Give EV-FLT-103 warning wear, EV-FLT-107 critical fault, and others healthy-to-moderate profiles
    if asset_code == "EV-FLT-107":
        snapshots = [
            (66.0, 32.0, 58.0, 26.0, 740, 76.0, 4400.0, 250.0, 82.0, 6.4, 80.0, 29.0),
            (64.0, 28.0, 63.0, 28.0, 745, 81.0, 4700.0, 270.0, 81.0, 7.2, 84.0, 28.5),
            (62.0, 24.0, 68.0, 29.0, 750, 84.0, 4900.0, 290.0, 80.0, 8.1, 88.0, 28.0),
        ]
    elif asset_code == "EV-FLT-103":
        snapshots = [
            (80.0, 62.0, 46.0, 25.0, 470, 65.0, 3500.0, 200.0, 89.0, 3.3, 56.0, 31.5),
            (78.0, 56.0, 50.0, 27.0, 475, 69.0, 3700.0, 220.0, 88.0, 3.8, 60.0, 31.0),
            (76.0, 48.0, 54.0, 28.0, 480, 73.0, 3900.0, 235.0, 87.0, 4.4, 65.0, 30.8),
        ]
    else:
        soh_base = 95.0 - (idx % 3) * 3.0
        temp_base = 29.0 + (idx % 3) * 3.5
        vib_base = 1.2 + (idx % 3) * 0.45
        wear_base = 16.0 + (idx % 3) * 9.0
        cycles = 130 + idx * 45
        snapshots = [
            (soh_base + 0.4, 84.0, temp_base - 1.5, 22.0, cycles, 44.0 + idx * 2, 2200.0, 125.0, 95.0, vib_base, wear_base, 33.5),
            (soh_base + 0.2, 79.0, temp_base - 0.5, 23.0, cycles + 1, 46.0 + idx * 2, 2400.0, 135.0, 94.5, vib_base + 0.1, wear_base + 0.3, 33.2),
            (soh_base, 74.0, temp_base, 24.0, cycles + 2, 48.0 + idx * 2, 2500.0, 145.0, 94.0, vib_base + 0.2, wear_base + 0.6, 33.0),
        ]

    inputs = []
    for step_idx, s in enumerate(snapshots):
        inputs.append(TelemetryInput(
            asset_code=asset_code,
            battery_soh_pct=s[0],
            battery_soc_pct=s[1],
            cell_temp_c=s[2],
            ambient_temp_c=s[3],
            charge_cycles=int(s[4]),
            motor_temp_c=s[5],
            motor_rpm=s[6],
            motor_torque_nm=s[7],
            inverter_efficiency_pct=s[8],
            vibration_rms_mms=s[9],
            brake_pad_wear_pct=s[10],
            tire_pressure_psi=s[11],
            odometer_km=round(odometer_km - (2 - step_idx) * 4.5, 1),
        ))
    return inputs


async def _seed_initial_users(session: AsyncSession, app_settings) -> None:
    """Seed users strictly gated by ENABLE_DEMO_AUTH or optional bootstrap env credentials."""
    from app.auth import hash_password

    result = await session.execute(select(User))
    existing_users = result.scalars().all()
    if not existing_users:
        if app_settings.enable_demo_auth:
            supervisor = User(
                email="supervisor@eviot.io",
                password_hash=hash_password("supervisor123"),
                role="supervisor"
            )
            technician = User(
                email="tech@eviot.io",
                password_hash=hash_password("tech123"),
                role="technician"
            )
            session.add_all([supervisor, technician])
            await session.commit()
            print("[DB Seed] Seeded demo RBAC users (ENABLE_DEMO_AUTH=true).")
        elif app_settings.bootstrap_supervisor_email and app_settings.bootstrap_supervisor_password:
            bootstrap_user = User(
                email=app_settings.bootstrap_supervisor_email,
                password_hash=hash_password(app_settings.bootstrap_supervisor_password),
                role="supervisor"
            )
            session.add(bootstrap_user)
            await session.commit()
            print("[DB Seed] Seeded bootstrap supervisor account.")
    elif app_settings.enable_demo_auth:
        users_dirty = False
        for u in existing_users:
            if not u.password_hash.startswith("pbkdf2_sha256$"):
                default_pw = "supervisor123" if u.role == "supervisor" else "tech123"
                u.password_hash = hash_password(default_pw)
                users_dirty = True
        if users_dirty:
            await session.commit()


async def init_db():
    """
    Initialize database tables and seed initial data:
    - RBAC users (demo users ONLY when ENABLE_DEMO_AUTH=true, else optional bootstrap env account)
    - 8 initial EV fleet assets (EV-FLT-101 to EV-FLT-108) with ML-scored initial TelemetryLogs
    """
    if not predictor.is_loaded:
        predictor.load_artifacts()

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(_ensure_asset_columns)

    async with AsyncSessionLocal() as session:
        await _seed_initial_users(session, settings)

        asset_result = await session.execute(select(Asset))
        existing_assets = asset_result.scalars().all()
        now = datetime.now(timezone.utc)

        if not existing_assets:
            assets: list[Asset] = []
            for idx, i in enumerate(range(101, 109)):
                asset_code = f"EV-FLT-{i}"
                odo = float(25000 + idx * 12500)
                snapshots = _seed_profile_for_asset(idx, asset_code, odo)
                final_pred = predictor.predict(snapshots[-1])
                status = _status_from_risk(final_pred.failure_probability)
                mode_label = (
                    final_pred.predicted_failure_mode
                    if final_pred.risk_tier != "HEALTHY"
                    else "Nominal — No Fault"
                )
                asset = Asset(
                    asset_code=asset_code,
                    model_type="eSprinter Commercial Van",
                    odometer_km=odo,
                    current_risk_score=final_pred.failure_probability,
                    status=status,
                    predicted_failure_mode=mode_label,
                    estimated_rul_hours=final_pred.estimated_rul_hours,
                )
                session.add(asset)
                assets.append(asset)

            await session.flush()

            for idx, asset in enumerate(assets):
                snapshots = _seed_profile_for_asset(idx, asset.asset_code, asset.odometer_km)
                for step_idx, snap in enumerate(snapshots):
                    pred = predictor.predict(snap)
                    ts = now - timedelta(minutes=(2 - step_idx) * 20)
                    session.add(TelemetryLog(
                        asset_id=asset.id,
                        battery_soh_pct=snap.battery_soh_pct,
                        cell_temp_c=snap.cell_temp_c,
                        motor_temp_c=snap.motor_temp_c,
                        vibration_rms_mms=snap.vibration_rms_mms,
                        motor_torque_nm=snap.motor_torque_nm,
                        failure_prob=pred.failure_probability,
                        shap_drivers=[d.model_dump() for d in pred.top_shap_drivers],
                        recorded_at=ts,
                    ))
                    if step_idx == 2 and pred.failure_probability >= 0.70:
                        session.add(MaintenanceTicket(
                            asset_id=asset.id,
                            severity="P1" if pred.failure_probability >= 0.85 else "P2",
                            predicted_failure_mode=pred.predicted_failure_mode,
                            shap_summary="; ".join(
                                f"{d.feature}={d.value} ({d.direction})" for d in pred.top_shap_drivers
                            ),
                            status="open",
                        ))

            await session.commit()
            print("[DB Seed] Seeded 8 initial EV fleet assets with ML-scored telemetry trajectories.")
        else:
            dirty = False
            for idx, a in enumerate(existing_assets):
                expected_status = _status_from_risk(a.current_risk_score)
                if a.status != expected_status:
                    a.status = expected_status
                    dirty = True
                if a.odometer_km < 1000.0 and a.asset_code.startswith("EV-FLT-"):
                    try:
                        unit_num = int(a.asset_code.split("-")[-1]) - 101
                    except ValueError:
                        unit_num = idx
                    a.odometer_km = float(25000 + unit_num * 12500)
                    dirty = True
                if expected_status == "healthy" and a.predicted_failure_mode != "Nominal — No Fault":
                    a.predicted_failure_mode = "Nominal — No Fault"
                    dirty = True
                elif expected_status != "healthy" and a.predicted_failure_mode in ("Healthy", "Nominal — No Fault", ""):
                    a.predicted_failure_mode = "Battery"
                    dirty = True

                # Backfill 3 real scored telemetry logs if a fleet asset has none yet
                log_res = await session.execute(
                    select(TelemetryLog.id).where(TelemetryLog.asset_id == a.id).limit(1)
                )
                if log_res.scalar_one_or_none() is None:
                    snapshots = _seed_profile_for_asset(idx, a.asset_code, a.odometer_km)
                    for step_idx, snap in enumerate(snapshots):
                        pred = predictor.predict(snap)
                        ts = now - timedelta(minutes=(2 - step_idx) * 20)
                        session.add(TelemetryLog(
                            asset_id=a.id,
                            battery_soh_pct=snap.battery_soh_pct,
                            cell_temp_c=snap.cell_temp_c,
                            motor_temp_c=snap.motor_temp_c,
                            vibration_rms_mms=snap.vibration_rms_mms,
                            motor_torque_nm=snap.motor_torque_nm,
                            failure_prob=pred.failure_probability,
                            shap_drivers=[d.model_dump() for d in pred.top_shap_drivers],
                            recorded_at=ts,
                        ))
                        if step_idx == 2:
                            a.current_risk_score = pred.failure_probability
                            a.status = _status_from_risk(pred.failure_probability)
                            a.predicted_failure_mode = (
                                pred.predicted_failure_mode
                                if pred.risk_tier != "HEALTHY"
                                else "Nominal — No Fault"
                            )
                            a.estimated_rul_hours = pred.estimated_rul_hours
                    dirty = True

            if dirty:
                await session.commit()

        # Repair any P1/P2 tickets persisted with a contradictory "Healthy" failure mode
        ticket_result = await session.execute(
            select(MaintenanceTicket).where(
                MaintenanceTicket.severity.in_(["P1", "P2"]),
                MaintenanceTicket.predicted_failure_mode.in_(["Healthy", "Nominal — No Fault", ""])
            )
        )
        bad_tickets = ticket_result.scalars().all()
        if bad_tickets:
            for ticket in bad_tickets:
                tokens = []
                if ticket.shap_summary:
                    for part in ticket.shap_summary.split(";"):
                        part = part.strip()
                        if "(increases_risk)" in part:
                            feat = part.split("=")[0].split("(")[0].strip()
                            tokens.append(feat)
                ticket.predicted_failure_mode = infer_failure_mode_from_features(tokens)
            await session.commit()
