"""
Async SQLAlchemy database engine, session manager, and seed helper.
Defaults to SQLite with aiosqlite for zero-blocker execution on Windows.
"""
from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.future import select

from app.config import settings
from app.db.models import Base, User, Asset, MaintenanceTicket
from app.services.predictor import infer_failure_mode_from_features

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


async def init_db():
    """
    Initialize database tables and seed initial demo data:
    - 2 RBAC users (supervisor and technician)
    - 8 initial EV fleet assets (EV-FLT-101 to EV-FLT-108)
    """
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(_ensure_asset_columns)

    async with AsyncSessionLocal() as session:
        from app.auth import hash_password

        # Check if users already exist
        result = await session.execute(select(User))
        existing_users = result.scalars().all()
        if not existing_users:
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
            print("[DB Seed] Seeded demo RBAC users.")
        else:
            users_dirty = False
            for u in existing_users:
                if not u.password_hash.startswith("pbkdf2_sha256$"):
                    default_pw = "supervisor123" if u.role == "supervisor" else "tech123"
                    u.password_hash = hash_password(default_pw)
                    users_dirty = True
            if users_dirty:
                await session.commit()

        # Check if assets already exist
        asset_result = await session.execute(select(Asset))
        existing_assets = asset_result.scalars().all()
        if not existing_assets:
            assets = []
            for i in range(101, 109):
                asset_code = f"EV-FLT-{i}"
                risk_score = round(0.15 + (i % 3) * 0.15, 2)
                status = _status_from_risk(risk_score)
                asset = Asset(
                    asset_code=asset_code,
                    model_type="eSprinter Commercial Van",
                    odometer_km=float(25000 + (i - 101) * 12500),
                    current_risk_score=risk_score,
                    status=status,
                    predicted_failure_mode="Battery" if status != "healthy" else "Nominal — No Fault",
                    estimated_rul_hours=350.0 - (i % 3) * 90.0
                )
                assets.append(asset)
            session.add_all(assets)
            await session.commit()
            print("[DB Seed] Seeded 8 initial EV fleet assets.")
        else:
            # Synchronize any legacy rows whose status, odometer, or failure mode drifted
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
            if dirty:
                await session.commit()

        # Repair any P1/P2 tickets that were persisted with a contradictory "Healthy" failure mode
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
