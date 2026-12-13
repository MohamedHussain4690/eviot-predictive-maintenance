"""
Async SQLAlchemy database engine, session manager, and seed helper.
Defaults to SQLite with aiosqlite for zero-blocker execution on Windows.
"""
import os
from pathlib import Path
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.future import select

from app.db.models import Base, User, Asset

# Default SQLite async URL for zero-blocker execution
DEFAULT_DB_URL = "sqlite+aiosqlite:///./predictive_maint.db"
DATABASE_URL = os.getenv("DATABASE_URL", DEFAULT_DB_URL)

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


async def init_db():
    """
    Initialize database tables and seed initial demo data:
    - 2 RBAC users (supervisor and technician)
    - 8 initial EV fleet assets (EV-FLT-101 to EV-FLT-108)
    """
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with AsyncSessionLocal() as session:
        # Check if users already exist
        result = await session.execute(select(User).limit(1))
        if result.scalar_one_or_none() is None:
            # Seed demo users (passwords are hashed demo strings)
            supervisor = User(
                email="supervisor@eviot.io",
                password_hash="hashed_demo_supervisor_pass",
                role="supervisor"
            )
            technician = User(
                email="tech@eviot.io",
                password_hash="hashed_demo_tech_pass",
                role="technician"
            )
            session.add_all([supervisor, technician])
            await session.commit()
            print("[DB Seed] Seeded demo RBAC users.")

        # Check if assets already exist
        asset_result = await session.execute(select(Asset).limit(1))
        if asset_result.scalar_one_or_none() is None:
            assets = []
            for i in range(101, 109):
                asset_code = f"EV-FLT-{i}"
                asset = Asset(
                    asset_code=asset_code,
                    model_type="eSprinter Commercial Van",
                    odometer_km=float(25000 + (i - 101) * 12500),
                    current_risk_score=0.15 + (i % 3) * 0.1,
                    status="healthy" if (i % 3) != 0 else "warning",
                    estimated_rul_hours=350.0 - (i % 3) * 75.0
                )
                assets.append(asset)
            session.add_all(assets)
            await session.commit()
            print("[DB Seed] Seeded 8 initial EV fleet assets.")
