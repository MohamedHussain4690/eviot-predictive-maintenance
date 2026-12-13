"""
Test suite for FastAPI backend endpoints, inference predictor, and maintenance tickets using async test fixtures.
"""
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession

from app.main import app
from app.db.session import get_db, Base
from app.db.models import Asset, User

TEST_DB_URL = "sqlite+aiosqlite:///:memory:"

test_engine = create_async_engine(TEST_DB_URL, echo=False, future=True)
TestSessionLocal = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)


async def override_get_db():
    async with TestSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


app.dependency_overrides[get_db] = override_get_db


@pytest.fixture(autouse=True)
def setup_db():
    import asyncio
    async def _init():
        async with test_engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with TestSessionLocal() as session:
            asset = Asset(
                asset_code="EV-FLT-101",
                model_type="eSprinter Commercial Van",
                odometer_km=45000.0,
                current_risk_score=0.2,
                status="healthy",
                estimated_rul_hours=400.0
            )
            supervisor = User(
                email="supervisor@eviot.io",
                password_hash="hash",
                role="supervisor"
            )
            tech = User(
                email="tech@eviot.io",
                password_hash="hash",
                role="technician"
            )
            session.add_all([asset, supervisor, tech])
            await session.commit()

    asyncio.run(_init())
    yield
    async def _drop():
        async with test_engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
    asyncio.run(_drop())


def test_health_endpoint():
    client = TestClient(app)
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "metrics" in data


def test_list_assets():
    client = TestClient(app)
    response = client.get("/api/v1/assets")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) >= 1
    assert data[0]["asset_code"] == "EV-FLT-101"


def test_predict_endpoint_high_risk():
    payload = {
        "asset_code": "EV-FLT-101",
        "battery_soh_pct": 65.0,
        "battery_soc_pct": 30.0,
        "cell_temp_c": 62.5,
        "ambient_temp_c": 28.0,
        "charge_cycles": 850,
        "motor_temp_c": 75.0,
        "motor_rpm": 4500.0,
        "motor_torque_nm": 250.0,
        "inverter_efficiency_pct": 82.0,
        "vibration_rms_mms": 6.8,
        "brake_pad_wear_pct": 85.0,
        "tire_pressure_psi": 29.0,
        "odometer_km": 75000.0
    }
    client = TestClient(app)
    response = client.post("/api/v1/predict", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["asset_code"] == "EV-FLT-101"
    assert "failure_probability" in data
    assert "risk_tier" in data
    assert "predicted_failure_mode" in data
    assert "estimated_rul_hours" in data
    assert "top_shap_drivers" in data
    assert isinstance(data["inference_ms"], float)


def test_tickets_lifecycle():
    client = TestClient(app)
    res = client.get("/api/v1/tickets")
    assert res.status_code == 200
    tickets = res.json()
    assert isinstance(tickets, list)
