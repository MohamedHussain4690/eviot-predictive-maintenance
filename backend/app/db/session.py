"""
Async SQLAlchemy database engine, session manager, and seed helper.
Gates demo credentials behind ENABLE_DEMO_AUTH and seeds real ML-scored telemetry trajectories.
"""
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import os
from pathlib import Path
import tempfile
import time
from sqlalchemy import inspect, text, event, delete, desc
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.future import select

from app.config import settings
from app.db.models import Base, User, Asset, TelemetryLog, MaintenanceTicket
from app.schemas.telemetry import TelemetryInput
from app.services.predictor import predictor, infer_failure_mode_from_features
from app.services.simulator import build_seed_snapshots, simulator

# Default SQLite async URL loaded via centralized Settings
DATABASE_URL = settings.database_url

# Create async engine
engine = create_async_engine(DATABASE_URL, echo=False, future=True)


def _sqlite_db_path(url: str) -> Path | None:
    if not url.startswith("sqlite"):
        return None
    raw_path = url.split("///", 1)[-1] if "///" in url else ""
    if not raw_path or raw_path == ":memory:":
        return None
    db_path = Path(raw_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return db_path


_sqlite_db_path(DATABASE_URL)


@event.listens_for(engine.sync_engine, "connect")
def _set_sqlite_pragmas(dbapi_connection, connection_record):
    if DATABASE_URL.startswith("sqlite"):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA busy_timeout=5000")
        cursor.close()


@asynccontextmanager
async def _interprocess_init_lock(db_url: str, timeout_secs: float = 30.0):
    """Serialize DDL and initial seeding across concurrent worker processes without OS read conflicts."""
    if ":memory:" in db_url:
        yield
        return
    key = hashlib.sha256(db_url.encode("utf-8")).hexdigest()[:16]
    lock_path = Path(tempfile.gettempdir()) / f"eviot_init_{key}.lock"
    deadline = time.monotonic() + timeout_secs
    fd = None
    while fd is None:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                if lock_path.exists() and (time.time() - lock_path.stat().st_mtime) > timeout_secs:
                    lock_path.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for startup init lock {lock_path}")
            await asyncio.sleep(0.05)
    try:
        yield
    finally:
        try:
            os.close(fd)
        finally:
            try:
                lock_path.unlink(missing_ok=True)
            except OSError:
                pass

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


_seed_profile_for_asset = build_seed_snapshots


async def _seed_initial_users(session: AsyncSession, app_settings) -> None:
    """Seed users strictly gated by ENABLE_DEMO_AUTH outside production or optional bootstrap credentials."""
    from app.auth import hash_password

    demo_allowed = bool(app_settings.enable_demo_auth) and getattr(
        app_settings, "app_env", "development"
    ).strip().lower() != "production"

    result = await session.execute(select(User))
    existing_users = result.scalars().all()
    if not existing_users:
        if demo_allowed:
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
    elif demo_allowed:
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
    Initialize database tables and seed initial data under an inter-process lock so
    multi-worker deployments (e.g. uvicorn --workers 2+) never race on create_all/seeding.
    """
    if not predictor.is_loaded:
        predictor.load_artifacts()

    async with _interprocess_init_lock(DATABASE_URL):
        await _init_db_locked()


async def _init_db_locked():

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
                simulator.sync_vehicle_from_telemetry(snapshots[-1])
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
                    if step_idx == 2 and pred.failure_probability >= 0.40:
                        ticket_mode = (
                            pred.predicted_failure_mode
                            if pred.predicted_failure_mode not in ("Healthy", "Nominal — No Fault", "")
                            else "Battery"
                        )
                        session.add(MaintenanceTicket(
                            asset_id=asset.id,
                            severity="P1" if pred.failure_probability >= 0.70 else "P2",
                            predicted_failure_mode=ticket_mode,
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

                # Sync simulator odometer baseline with persisted DB asset
                if a.odometer_km > 0:
                    simulator._odometers[a.asset_code] = max(
                        simulator._odometers.get(a.asset_code, 0.0), float(a.odometer_km)
                    )

                # Backfill 3 real scored telemetry logs if a fleet asset has none yet
                log_res = await session.execute(
                    select(TelemetryLog.id).where(TelemetryLog.asset_id == a.id).limit(1)
                )
                if log_res.scalar_one_or_none() is None:
                    snapshots = _seed_profile_for_asset(idx, a.asset_code, a.odometer_km)
                    simulator.sync_vehicle_from_telemetry(snapshots[-1])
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

        await prune_telemetry_logs(session)


async def prune_telemetry_logs(
    session: AsyncSession,
    asset_id: str | None = None,
    retention_days: int | None = None,
    max_per_asset: int | None = None,
) -> int:
    """Enforce bounded telemetry_logs storage by age and per-asset rolling cap."""
    days = retention_days if retention_days is not None else settings.telemetry_retention_days
    cap = max_per_asset if max_per_asset is not None else settings.max_telemetry_logs_per_asset
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)

    age_stmt = delete(TelemetryLog).where(TelemetryLog.recorded_at < cutoff)
    if asset_id is not None:
        age_stmt = age_stmt.where(TelemetryLog.asset_id == asset_id)
    age_res = await session.execute(age_stmt)
    deleted = int(age_res.rowcount or 0)

    if asset_id is not None:
        overflow_res = await session.execute(
            select(TelemetryLog.id)
            .where(TelemetryLog.asset_id == asset_id)
            .order_by(desc(TelemetryLog.recorded_at), desc(TelemetryLog.id))
            .offset(cap)
        )
        overflow_ids = list(overflow_res.scalars().all())
        if overflow_ids:
            cap_res = await session.execute(
                delete(TelemetryLog).where(TelemetryLog.id.in_(overflow_ids))
            )
            deleted += int(cap_res.rowcount or 0)

    if deleted > 0 and asset_id is None:
        await session.commit()
    return deleted
