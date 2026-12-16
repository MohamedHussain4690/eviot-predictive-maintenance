"""
Test suite for FastAPI backend endpoints, inference predictor, and maintenance tickets using async test fixtures.
"""
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession

from app.main import app
from app.auth import hash_password
from app.api.routes import reset_login_rate_limiter
from app.config import settings
from app.db.session import get_db, Base, _seed_initial_users
from app.db.models import Asset, User
from app.services.predictor import predictor
from app.services.simulator import build_seed_snapshots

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
                password_hash=hash_password("supervisor123"),
                role="supervisor"
            )
            tech = User(
                email="tech@eviot.io",
                password_hash=hash_password("tech123"),
                role="technician"
            )
            session.add_all([asset, supervisor, tech])
            await session.commit()

    asyncio.run(_init())
    reset_login_rate_limiter()
    yield
    reset_login_rate_limiter()
    async def _drop():
        async with test_engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await test_engine.dispose()
    asyncio.run(_drop())


def _auth_headers(client: TestClient, role: str = "supervisor") -> dict:
    creds = (
        {"email": "supervisor@eviot.io", "password": "supervisor123"}
        if role == "supervisor"
        else {"email": "tech@eviot.io", "password": "tech123"}
    )
    res = client.post("/api/v1/auth/login", json=creds)
    assert res.status_code == 200
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def test_health_endpoint():
    predictor.load_artifacts()
    client = TestClient(app)
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["database"] == "connected"
    assert data["model_loaded"] is True
    assert "demo_auth_enabled" in data
    assert "metrics" in data


def test_production_security_guards():
    import asyncio
    from types import SimpleNamespace
    from sqlalchemy.future import select
    from app.config import _resolve_secret_key, _resolve_demo_auth, _resolve_cors_origins

    # Fail-closed defaults outside development
    assert _resolve_demo_auth("development", None) is False
    assert _resolve_demo_auth("production", "true") is False

    with pytest.raises(RuntimeError):
        _resolve_secret_key("production", "")
    with pytest.raises(RuntimeError):
        _resolve_secret_key("staging", "change_me_in_production")
    with pytest.raises(RuntimeError):
        _resolve_cors_origins("production", "*")
    assert _resolve_cors_origins("production", "https://fleet.vercel.app") == "https://fleet.vercel.app"

    # Even if enable_demo_auth=True were forced, app_env=production must never seed demo passwords
    async def _check_prod_seed():
        mem_engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False, future=True)
        MemSession = async_sessionmaker(mem_engine, class_=AsyncSession, expire_on_commit=False)
        async with mem_engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with MemSession() as sess:
            prod_settings = SimpleNamespace(
                app_env="production",
                enable_demo_auth=True,
                bootstrap_supervisor_email="",
                bootstrap_supervisor_password="",
            )
            await _seed_initial_users(sess, prod_settings)
            assert (await sess.execute(select(User))).scalars().all() == []
        await mem_engine.dispose()

    asyncio.run(_check_prod_seed())


def test_monitoring_drift_endpoint():
    client = TestClient(app)
    headers = _auth_headers(client, "supervisor")
    res = client.get("/api/v1/monitoring/drift", headers=headers)
    assert res.status_code == 200
    body = res.json()
    assert body["status"] in ("nominal", "drifted")
    assert "out_of_envelope_rate" in body
    assert "battery_soh_pct" in body["features"]
    assert "odometer_km" in body["features"]


def test_protected_routes_require_auth(monkeypatch):
    client = TestClient(app)
    assert client.get("/api/v1/assets").status_code == 401
    assert client.get("/api/v1/assets/EV-FLT-101/telemetry").status_code == 401
    assert client.get("/api/v1/users").status_code == 401
    assert client.get("/api/v1/tickets").status_code == 401
    assert client.post("/api/v1/simulate/tick").status_code == 401
    assert client.post("/api/v1/predict", json={}).status_code == 401
    assert client.post("/api/v1/predict/inspect-row", json={}).status_code == 401
    assert client.post("/api/v1/fleet/promote-batch-vehicle", json={}).status_code == 401
    assert client.post("/api/v1/tickets/from-batch", json={}).status_code == 401
    assert client.post(
        "/api/v1/predict/batch",
        files={"file": ("empty.csv", b"a,b\n1,2\n", "text/csv")},
    ).status_code == 401

    # Demo auth is disabled by default unless explicitly opted in outside production
    monkeypatch.setattr(settings, "enable_demo_auth", False)
    assert client.post("/api/v1/auth/demo-login", json={"role": "technician"}).status_code == 403

    monkeypatch.setattr(settings, "enable_demo_auth", True)
    demo_res = client.post("/api/v1/auth/demo-login", json={"role": "technician"})
    assert demo_res.status_code == 200
    assert demo_res.json()["user"]["role"] == "technician"


def test_login_rate_limiting_enforced():
    client = TestClient(app)
    for _ in range(10):
        r = client.post("/api/v1/auth/login", json={"email": "supervisor@eviot.io", "password": "wrong"})
        assert r.status_code == 401
    blocked = client.post("/api/v1/auth/login", json={"email": "supervisor@eviot.io", "password": "wrong"})
    assert blocked.status_code == 429
    assert "Retry-After" in blocked.headers


def test_demo_users_not_seeded_when_demo_auth_disabled(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from sqlalchemy.future import select

    async def _run_isolated():
        mem_engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False, future=True)
        MemSession = async_sessionmaker(mem_engine, class_=AsyncSession, expire_on_commit=False)
        async with mem_engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with MemSession() as sess:
            prod_settings = SimpleNamespace(
                enable_demo_auth=False,
                bootstrap_supervisor_email="",
                bootstrap_supervisor_password="",
            )
            await _seed_initial_users(sess, prod_settings)
            users = (await sess.execute(select(User))).scalars().all()
            assert users == []
        await mem_engine.dispose()

    asyncio.run(_run_isolated())


def test_predict_batch_csv_rejects_excessive_rows(monkeypatch):
    predictor.load_artifacts()
    monkeypatch.setattr(settings, "max_batch_csv_rows", 2)
    csv_3_rows = (
        "asset_code,battery_soh_pct,cell_temp_c\n"
        "A1,92,29\nA2,92,29\nA3,92,29\n"
    )
    client = TestClient(app)
    headers = _auth_headers(client, "supervisor")
    res = client.post(
        "/api/v1/predict/batch",
        headers=headers,
        files={"file": ("too_many.csv", csv_3_rows.encode("utf-8"), "text/csv")},
    )
    assert res.status_code == 413
    assert "row processing limit" in res.json()["detail"]


def test_promote_batch_vehicle_ignores_forged_client_risk():
    from app.schemas.telemetry import BatchTicketRequest

    assert set(BatchTicketRequest.model_fields.keys()) == {"asset_code", "telemetry"}
    predictor.load_artifacts()
    client = TestClient(app)
    headers = _auth_headers(client, "supervisor")
    # Promote healthy sensors with an unexpected client risk field to confirm server-side scoring ignores it
    res = client.post(
        "/api/v1/fleet/promote-batch-vehicle",
        headers=headers,
        json={
            "asset_code": "EV-FLT-399",
            "failure_probability": 0.99,
            "telemetry": {
                "battery_soh_pct": 95.0,
                "battery_soc_pct": 85.0,
                "cell_temp_c": 29.0,
                "ambient_temp_c": 22.0,
                "motor_temp_c": 42.0,
                "motor_torque_nm": 130.0,
                "motor_rpm": 2200.0,
                "vibration_rms_mms": 1.4,
                "brake_pad_wear_pct": 15.0,
                "charge_cycles": 120,
                "tire_pressure_psi": 34.0,
                "inverter_efficiency_pct": 95.0,
                "odometer_km": 22000.0,
            },
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["asset"]["status"] == "healthy"
    assert data["asset"]["current_risk_score"] < 0.40
    assert data["asset"]["predicted_failure_mode"] == "Nominal — No Fault"
    assert data["ticket_created"] is False
    assert data["ticket"] is None


def test_list_assets():
    client = TestClient(app)
    headers = _auth_headers(client, "supervisor")
    response = client.get("/api/v1/assets", headers=headers)
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) >= 1
    assert data[0]["asset_code"] == "EV-FLT-101"


def test_canonical_seed_profiles_warning_and_critical():
    predictor.load_artifacts()
    by_code = {}
    for idx, num in enumerate(range(101, 109)):
        code = f"EV-FLT-{num}"
        odo = float(25000 + idx * 12500)
        snaps = build_seed_snapshots(idx, code, odo)
        by_code[code] = predictor.predict(snaps[-1])

    assert by_code["EV-FLT-103"].risk_tier == "WARNING"
    assert 0.40 <= by_code["EV-FLT-103"].failure_probability < 0.70
    assert by_code["EV-FLT-107"].risk_tier == "CRITICAL"
    assert by_code["EV-FLT-107"].failure_probability >= 0.85
    for healthy_code in ["EV-FLT-101", "EV-FLT-102", "EV-FLT-104", "EV-FLT-105", "EV-FLT-106", "EV-FLT-108"]:
        assert by_code[healthy_code].risk_tier == "HEALTHY"
        assert by_code[healthy_code].failure_probability < 0.40


def test_predict_endpoint_high_risk():
    predictor.load_artifacts()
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
    headers = _auth_headers(client, "supervisor")
    response = client.post("/api/v1/predict", headers=headers, json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["asset_code"] == "EV-FLT-101"
    assert data["failure_probability"] >= 0.70
    assert data["risk_tier"] == "CRITICAL"
    assert data["auto_ticket_created"] is True
    assert "predicted_failure_mode" in data
    assert "estimated_rul_hours" in data
    assert len(data["top_shap_drivers"]) == 3
    assert isinstance(data["inference_ms"], float)

    # Verify unscaled engineered feature value if cycle_soh_degradation_ratio is in top drivers
    for drv in data["top_shap_drivers"]:
        if drv["feature"] == "cycle_soh_degradation_ratio":
            assert drv["value"] == pytest.approx(850.0 / 65.0, rel=1e-2)

    # Verify risk score updates downward when healthy telemetry arrives
    healthy_payload = {
        "asset_code": "EV-FLT-101",
        "battery_soh_pct": 95.0,
        "battery_soc_pct": 85.0,
        "cell_temp_c": 30.0,
        "ambient_temp_c": 22.0,
        "charge_cycles": 100,
        "motor_temp_c": 40.0,
        "motor_rpm": 2000.0,
        "motor_torque_nm": 120.0,
        "inverter_efficiency_pct": 95.0,
        "vibration_rms_mms": 1.5,
        "brake_pad_wear_pct": 15.0,
        "tire_pressure_psi": 33.0,
        "odometer_km": 75050.0
    }
    res2 = client.post("/api/v1/predict", headers=headers, json=healthy_payload)
    assert res2.status_code == 200
    assert res2.json()["risk_tier"] == "HEALTHY"
    assets_res = client.get("/api/v1/assets", headers=headers)
    asset = next(a for a in assets_res.json() if a["asset_code"] == "EV-FLT-101")
    assert asset["status"] == "healthy"
    assert asset["current_risk_score"] < 0.40
    assert asset["predicted_failure_mode"] == "Nominal — No Fault"
    assert asset["odometer_km"] >= 75050.0

    # Verify the active ticket opened for EV-FLT-101 was auto-closed on HEALTHY recovery
    tickets_res = client.get("/api/v1/tickets", headers=headers)
    assert tickets_res.status_code == 200
    ev101_tickets = [t for t in tickets_res.json() if t["asset_code"] == "EV-FLT-101"]
    assert len(ev101_tickets) >= 1
    assert all(t["status"] == "resolved" for t in ev101_tickets)


def test_predict_batch_csv():
    predictor.load_artifacts()
    csv_content = (
        "asset_code,battery_soh_pct,battery_soc_pct,cell_temp_c,ambient_temp_c,charge_cycles,"
        "motor_temp_c,motor_rpm,motor_torque_nm,inverter_efficiency_pct,vibration_rms_mms,"
        "brake_pad_wear_pct,tire_pressure_psi,odometer_km\n"
        "EV-FLT-101,0.65,0.30,68.0,28.0,850,80.0,4800,280,82.0,8.0,0.88,28.0,78000\n"
        "EV-FLT-102,0.94,0.85,32.0,22.0,120,40.0,2200,120,95.0,1.5,0.15,33.0,20000\n"
    )
    client = TestClient(app)
    headers = _auth_headers(client, "supervisor")
    res = client.post(
        "/api/v1/predict/batch",
        headers=headers,
        files={"file": ("fleet.csv", csv_content.encode("utf-8"), "text/csv")},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["total_rows"] == 2
    assert data["critical_count"] >= 1
    assert data["healthy_count"] >= 1
    assert len(data["vehicles"]) == 2

    critical_row = next(r for r in data["vehicles"] if r["asset_code"] == "EV-FLT-101")
    healthy_row = next(r for r in data["vehicles"] if r["asset_code"] == "EV-FLT-102")
    assert critical_row["risk_tier"] == "CRITICAL"
    assert critical_row["predicted_failure_mode"] != "Healthy"
    assert len(critical_row["shap_drivers"]) == 4
    assert "battery_soh_pct" in critical_row["telemetry"]
    assert healthy_row["risk_tier"] == "HEALTHY"
    assert healthy_row["predicted_failure_mode"] == "Nominal — No Fault"

    # Verify on-demand inspect-row endpoint returns top 4 SHAP drivers
    inspect_res = client.post(
        "/api/v1/predict/inspect-row",
        headers=headers,
        json={"asset_code": "EV-FLT-102", **healthy_row["telemetry"]},
    )
    assert inspect_res.status_code == 200
    assert len(inspect_res.json()["shap_drivers"]) == 4

    # Verify promoting a flagged batch vehicle upserts Asset, inserts TelemetryLog, and creates P1/P2 ticket
    promote_res = client.post(
        "/api/v1/fleet/promote-batch-vehicle",
        headers=headers,
        json={
            "asset_code": "EV-FLT-299",
            "failure_probability": critical_row["failure_probability"],
            "predicted_failure_mode": critical_row["predicted_failure_mode"],
            "estimated_rul_hours": critical_row["estimated_rul_hours"],
            "shap_summary": "cell_temp_c=68.0 (increases_risk)",
            "shap_drivers": critical_row["shap_drivers"],
            "telemetry": critical_row["telemetry"],
        },
    )
    assert promote_res.status_code == 200
    p_data = promote_res.json()
    assert p_data["asset"]["asset_code"] == "EV-FLT-299"
    assert p_data["asset"]["model_type"] == "External Fleet EV"
    assert p_data["ticket_created"] is True
    assert p_data["ticket"]["severity"] == "P1"
    assert p_data["ticket"]["status"] == "open"

    # Verify telemetry log exists for the Telemetry Waveform Chart
    tel_res = client.get("/api/v1/assets/EV-FLT-299/telemetry?limit=10", headers=headers)
    assert tel_res.status_code == 200
    assert len(tel_res.json()) == 1

    # Verify promoting a HEALTHY external vehicle adds Asset + TelemetryLog without opening a ticket
    healthy_promote_res = client.post(
        "/api/v1/fleet/promote-batch-vehicle",
        headers=headers,
        json={
            "asset_code": "EV-FLT-300",
            "failure_probability": healthy_row["failure_probability"],
            "predicted_failure_mode": healthy_row["predicted_failure_mode"],
            "estimated_rul_hours": healthy_row["estimated_rul_hours"],
            "shap_drivers": healthy_row["shap_drivers"],
            "telemetry": healthy_row["telemetry"],
        },
    )
    assert healthy_promote_res.status_code == 200
    hp_data = healthy_promote_res.json()
    assert hp_data["asset"]["asset_code"] == "EV-FLT-300"
    assert hp_data["asset"]["status"] == "healthy"
    assert hp_data["ticket_created"] is False
    assert hp_data["ticket"] is None


def test_predict_batch_csv_rejects_unrecognized_columns():
    predictor.load_artifacts()
    bad_csv = "unrelated_col_a,unrelated_col_b\nfoo,123\n"
    client = TestClient(app)
    headers = _auth_headers(client, "supervisor")
    res = client.post(
        "/api/v1/predict/batch",
        headers=headers,
        files={"file": ("bad.csv", bad_csv.encode("utf-8"), "text/csv")},
    )
    assert res.status_code == 422
    assert "zero recognizable EV telemetry columns" in res.json()["detail"]


def test_predict_batch_csv_partial_columns_imputation_and_aliases():
    predictor.load_artifacts()
    # Missing charge_cycles, tire_pressure_psi, ambient_temp_c, inverter_efficiency_pct, brake_pad_wear_pct, odometer_km
    # Uses external/mixed-case aliases: vehicle_id, SoH, battery_temp, Motor_Temp, vibration
    partial_csv = (
        "vehicle_id,SoH,SoC,battery_temp,Motor_Temp,vibration\n"
        "EXT-EV-01,0.58,0.22,69.0,84.0,7.8\n"
        "EXT-EV-02,0.95,0.88,29.0,42.0,1.4\n"
    )
    client = TestClient(app)
    headers = _auth_headers(client, "supervisor")
    res = client.post(
        "/api/v1/predict/batch",
        headers=headers,
        files={"file": ("external_partial.csv", partial_csv.encode("utf-8"), "text/csv")},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["total_rows"] == 2
    assert "charge_cycles" in data["imputed_columns"]
    assert "tire_pressure_psi" in data["imputed_columns"]
    assert "ambient_temp_c" in data["imputed_columns"]
    assert "brake_pad_wear_pct" in data["imputed_columns"]
    assert "odometer_km" in data["imputed_columns"]
    assert "inverter_efficiency_pct" in data["imputed_columns"]
    assert "battery_soh_pct" not in data["imputed_columns"]

    faulty = next(v for v in data["vehicles"] if v["asset_code"] == "EXT-EV-01")
    healthy = next(v for v in data["vehicles"] if v["asset_code"] == "EXT-EV-02")
    assert faulty["risk_tier"] in ("CRITICAL", "WARNING")
    assert faulty["failure_probability"] > healthy["failure_probability"]
    assert faulty["telemetry"]["battery_soh_pct"] == pytest.approx(58.0, rel=1e-2)
    assert healthy["risk_tier"] == "HEALTHY"
    assert healthy["telemetry"]["odometer_km"] == pytest.approx(45000.0, rel=1e-2)


def test_simulate_tick_and_telemetry_history():
    predictor.load_artifacts()
    client = TestClient(app)
    headers = _auth_headers(client, "supervisor")
    tick_res = client.post("/api/v1/simulate/tick?asset_code=EV-FLT-101&force_warning=true", headers=headers)
    assert tick_res.status_code == 200
    tick_data = tick_res.json()
    assert "prediction" in tick_data
    assert tick_data["telemetry_simulated"]["odometer_km"] > 45000.0

    hist_res = client.get("/api/v1/assets/EV-FLT-101/telemetry?limit=10", headers=headers)
    assert hist_res.status_code == 200
    assert len(hist_res.json()) >= 1


def test_tickets_lifecycle():
    predictor.load_artifacts()
    client = TestClient(app)
    sup_headers = _auth_headers(client, "supervisor")

    # Trigger a P2 WARNING ticket first (0.40-0.69), then verify escalation upgrades it to P1 (>= 0.70)
    warning_payload = {
        "asset_code": "EV-FLT-101",
        "battery_soh_pct": 86.4,
        "battery_soc_pct": 25.0,
        "cell_temp_c": 47.0,
        "ambient_temp_c": 20.0,
        "charge_cycles": 420,
        "motor_temp_c": 74.0,
        "motor_rpm": 4450.0,
        "motor_torque_nm": 308.0,
        "inverter_efficiency_pct": 91.5,
        "vibration_rms_mms": 8.2,
        "brake_pad_wear_pct": 80.0,
        "tire_pressure_psi": 33.0,
        "odometer_km": 50000.0,
    }
    warn_res = client.post("/api/v1/predict", headers=sup_headers, json=warning_payload)
    assert warn_res.status_code == 200
    assert warn_res.json()["risk_tier"] == "WARNING"
    assert warn_res.json()["auto_ticket_created"] is True
    warn_tickets = client.get("/api/v1/tickets", headers=sup_headers).json()
    assert len(warn_tickets) == 1
    assert warn_tickets[0]["severity"] == "P2"

    # Escalate to CRITICAL and verify deduplication upgrades P2 -> P1
    payload = {
        "asset_code": "EV-FLT-101",
        "battery_soh_pct": 62.0,
        "battery_soc_pct": 25.0,
        "cell_temp_c": 70.0,
        "ambient_temp_c": 29.0,
        "charge_cycles": 900,
        "motor_temp_c": 85.0,
        "motor_rpm": 5000.0,
        "motor_torque_nm": 300.0,
        "inverter_efficiency_pct": 80.0,
        "vibration_rms_mms": 8.5,
        "brake_pad_wear_pct": 90.0,
        "tire_pressure_psi": 28.0,
        "odometer_km": 85000.0
    }
    pred_res = client.post("/api/v1/predict", headers=sup_headers, json=payload)
    assert pred_res.status_code == 200
    assert pred_res.json()["auto_ticket_created"] is False

    res = client.get("/api/v1/tickets", headers=sup_headers)
    assert res.status_code == 200
    tickets = res.json()
    assert len(tickets) == 1
    assert tickets[0]["severity"] == "P1"
    assert tickets[0]["predicted_failure_mode"] != "Healthy"
    assert tickets[0]["remediation_plan"] is not None
    assert len(tickets[0]["remediation_plan"]["required_parts"]) >= 2
    assert len(tickets[0]["remediation_plan"]["steps"]) == 3
    ticket_id = tickets[0]["id"]

    users_res = client.get("/api/v1/users", headers=sup_headers)
    assert users_res.status_code == 200
    tech = next(u for u in users_res.json() if u["email"] == "tech@eviot.io")

    # 1. Unauthenticated PATCH must return 401
    unauth_res = client.patch(
        f"/api/v1/tickets/{ticket_id}",
        json={"status": "in_progress"},
    )
    assert unauth_res.status_code == 401

    # 2. Technician login: cannot assign tickets (403), but can update status
    tech_login = client.post("/api/v1/auth/login", json={"email": "tech@eviot.io", "password": "tech123"})
    assert tech_login.status_code == 200
    tech_headers = {"Authorization": f"Bearer {tech_login.json()['access_token']}"}

    forbid_res = client.patch(
        f"/api/v1/tickets/{ticket_id}",
        headers=tech_headers,
        json={"assigned_to": tech["id"]},
    )
    assert forbid_res.status_code == 403

    # 3. Supervisor login: can assign and resolve tickets (200) + closed-loop asset recovery
    sup_login = client.post("/api/v1/auth/login", json={"email": "supervisor@eviot.io", "password": "supervisor123"})
    assert sup_login.status_code == 200
    sup_headers = {"Authorization": f"Bearer {sup_login.json()['access_token']}"}

    patch_res = client.patch(
        f"/api/v1/tickets/{ticket_id}",
        headers=sup_headers,
        json={"assigned_to": "tech@eviot.io", "status": "resolved", "resolution_notes": ""},
    )
    assert patch_res.status_code == 200
    updated = patch_res.json()
    assert updated["assigned_to"] == tech["id"]
    assert updated["status"] == "resolved"
    assert "post-repair telemetry verified nominal" in updated["resolution_notes"]

    # Closed-loop check: linked EV-FLT-101 recovered to healthy and logged post-repair point
    assets_after = client.get("/api/v1/assets", headers=sup_headers).json()
    repaired = next(a for a in assets_after if a["asset_code"] == "EV-FLT-101")
    assert repaired["status"] == "healthy"
    assert repaired["current_risk_score"] < 0.40
    assert repaired["predicted_failure_mode"] == "Nominal — No Fault"
    hist_after = client.get("/api/v1/assets/EV-FLT-101/telemetry?limit=5", headers=sup_headers).json()
    assert len(hist_after) >= 2
    assert hist_after[0]["failure_prob"] < 0.40


def test_telemetry_log_retention_pruning(monkeypatch):
    predictor.load_artifacts()
    monkeypatch.setattr(settings, "max_telemetry_logs_per_asset", 3)
    client = TestClient(app)
    headers = _auth_headers(client, "supervisor")

    for step in range(5):
        payload = {
            "asset_code": "EV-FLT-101",
            "battery_soh_pct": 94.0,
            "battery_soc_pct": 80.0,
            "cell_temp_c": 29.0,
            "ambient_temp_c": 22.0,
            "charge_cycles": 150 + step,
            "motor_temp_c": 46.0,
            "motor_rpm": 2400.0,
            "motor_torque_nm": 140.0,
            "inverter_efficiency_pct": 95.0,
            "vibration_rms_mms": 1.3,
            "brake_pad_wear_pct": 18.0,
            "tire_pressure_psi": 34.0,
            "odometer_km": 45010.0 + step * 5.0,
        }
        res = client.post("/api/v1/predict", headers=headers, json=payload)
        assert res.status_code == 200

    logs = client.get("/api/v1/assets/EV-FLT-101/telemetry?limit=20", headers=headers).json()
    assert len(logs) == 3
