# EVIoT Fleet Predictive Maintenance Portal

An end-to-end **commercial electric vehicle (EV) fleet predictive maintenance platform** combining real-time telemetry ingestion, **XGBoost + LightGBM** failure forecasting, **SHAP `TreeExplainer`** root-cause attribution, automated **P1/P2 maintenance work-order triage**, and a dual-polarity industrial **React 18 + TypeScript** operations console.

---

## 1. Project Overview & Real-World Problem

Commercial electric delivery vans (`EV-FLT-101`–`EV-FLT-108`) face high operational costs when battery thermal runaway, cell state-of-health (SoH) degradation, or motor/drivetrain faults cause unscheduled roadside breakdowns. Traditional scheduled maintenance wastes service capacity on healthy vehicles while missing fast-developing thermal or vibration anomalies between inspections.

**EVIoT Fleet Telemetry** shifts fleet operations from reactive repairs to proactive, explainable maintenance:

- **Predicts 48-Hour Failure Risk:** Scores incoming 13-channel vehicle telemetry and flags `WARNING` (`>= 40%`) and `CRITICAL` (`>= 70%`) assets before breakdown.
- **Forecasts Remaining Useful Life (RUL):** Estimates remaining operating hours with dedicated gradient-boosted regression.
- **Explains *Why* with SHAP:** Surfaces the top bidirectional risk-increasing and stabilizing physical drivers so technicians know which subsystem (`Battery`, `Thermal`, or `Drivetrain`) to service immediately.
- **Automates Work-Order Triage:** Automatically opens deduplicated `P1` (`>= 85%`) and `P2` (`70%–84%`) maintenance tickets with role-separated supervisor dispatch and technician resolution workflows.

---

## 2. System Architecture & Data Flow

```text
+-----------------------------------+       +----------------------------------------+       +------------------------------------------+
| Telemetry & Batch Input Sources   |       | FastAPI + Pydantic v2 API              |       | Leak-Free ML & Explainability Pipeline   |
|                                   |       |                                        |       |                                          |
| - Live Fleet Telemetry Simulator  | ----> | - POST /api/v1/predict                 | ----> | - EVPhysicsFeatureTransformer (13 -> 19) |
| - Interactive Stress Sandbox      |       | - POST /api/v1/predict/batch (<= 50MB) |       | - XGBClassifier (48h Failure Risk)       |
| - Batch Fleet CSV Upload          |       | - POST /api/v1/simulate/tick           |       | - RandomForestClassifier (Fault Mode)    |
+-----------------------------------+       | - GET/PATCH /api/v1/tickets & /users   |       | - LGBMRegressor (Remaining Useful Life)  |
                                            +-------------------+--------------------+       | - SHAP TreeExplainer (Top Drivers)       |
                                                                |                            +------------------------------------------+
                                                                v
+-----------------------------------+       +----------------------------------------+
| React 18 + TypeScript Console     |       | Async Persistence Layer                |
|                                   |       |                                        |
| - Fleet Telemetry Matrix (Cards)  | <---> | - Async SQLAlchemy 2.0 + aiosqlite     |
| - Recharts Multi-Sensor Waveforms |       | - Assets, TelemetryLogs,               |
| - Sticky SHAP & Sandbox Inspector |       |   MaintenanceTickets, RBAC Users       |
| - RBAC Work Order Triage Queue    |       +----------------------------------------+
+-----------------------------------+
```

---

## 3. Core Platform Capabilities

- **Fleet Telemetry Matrix:** Responsive 2-column asset card grid displaying live risk tier (`HEALTHY`, `WARNING`, `CRITICAL`), risk index progress bar, Remaining Useful Life (`RUL`) countdown, and monotonic lifetime odometer (`km`) progression.
- **Bidirectional SHAP Diagnostics:** Feature-level attribution powered by `shap.TreeExplainer`, rendering unscaled sensor values alongside crimson (`increases_risk`) and emerald (`decreases_risk`) impact bars.
- **Interactive Sensor Stress Sandbox:** Adjust cell temperature, battery SoH, vibration RMS, and motor torque sliders to run real-time what-if inference and observe live risk, RUL, and SHAP updates.
- **RBAC Maintenance Work Orders:** Automated P1/P2 ticket creation on critical risk detections with non-healthy fault-mode fallback (`Battery`, `Thermal`, `Drivetrain`), root-cause chips, status filtering (`ALL`, `OPEN`, `IN PROGRESS`, `RESOLVED`), and role-separated controls (`SUPERVISOR` technician assignment vs. `TECHNICIAN` repair & resolution).
- **Batch CSV Diagnostics (Up to 50MB):** Score entire fleet CSV exports in one upload with automatic `0–1` percentage normalization, summary KPI breakdown (`TOTAL SCORED`, `CRITICAL`, `WARNING`, `HEALTHY`, `AVG FLEET RUL`), and tier-filtered results inspection.
- **Authentication & RBAC Enforcement:** All fleet data, inference, simulation, batch CSV, and work-order routes require HS256 JWT bearer authentication (`POST /api/v1/auth/login` or dev-gated `POST /api/v1/auth/demo-login` when `ENABLE_DEMO_AUTH=true`), with server-enforced role guards (`SUPERVISOR` technician assignment vs. `TECHNICIAN` repair & resolution).

---

## 4. Model Benchmarks & Error Analysis

All metrics below are directly recorded in [`backend/ml/artifacts/model_metrics.json`](backend/ml/artifacts/model_metrics.json) and [`backend/ml/artifacts/error_analysis_report.json`](backend/ml/artifacts/error_analysis_report.json) on a `5,959`-row vehicle-grouped (`GroupShuffleSplit` by `asset_code`) held-out validation split (`14.8%` positive failure rate).

### Trained Artifact Summary

| Task | Model Family | Validation Performance |
| :--- | :--- | :--- |
| **48h Failure Classification** | `XGBClassifier` | **PR-AUC:** `0.8987` \| **ROC-AUC:** `0.9739` \| **F1:** `0.8012` \| **Brier:** `0.0411` \| **ECE:** `0.0082` |
| **Remaining Useful Life (RUL)** | `LGBMRegressor` | **Overall MAE:** `29.02 hrs` \| **Critical (`< 50h`) MAE:** `27.95 hrs` (RMSE `59.34 hrs`) \| **Healthy (`>= 50h`) MAE:** `29.21 hrs` (RMSE `37.56 hrs`) |
| **Failure Mode Attribution** | `RandomForestClassifier` | Multi-class (`Healthy`, `Battery`, `Thermal`, `Drivetrain`, accuracy `93.6%`) with probability & SHAP-backed non-healthy fallback when risk `>= 40%` |

> **Honest Scope & Simulation Disclosure:** Raw Kaggle `Failure_Probability` labels have near-zero correlation with sensor physics, and clean clones do not bundle the 90MB CSV. Both [`_normalize_to_canonical_schema`](backend/ml/data_generator.py) and the fallback longitudinal generator [`_generate_synthetic_data`](backend/ml/data_generator.py) align lifetime `odometer_km` (`5k–145k km`), ambient temperature (`-10°C..42°C`), and ISO vibration (`0.4–9.8 mm/s`) before sampling 48-hour failure outcomes from unobserved latent defect + future route shocks. Reported benchmarks therefore evaluate **calibrated synthetic hazard & reliability recovery**, not field breakdown telemetry.

### Probability Calibration & Risk Tier Spread

- **Validation Risk Tier Spread:** `HEALTHY (< 0.40)`: `84.5%` (`5,036`) · **`WARNING (0.40–0.69)`: `4.7%` (`280`)** · `CRITICAL (>= 0.70)`: `10.8%` (`643`)
- **5-Bin Reliability Curve (`Brier = 0.0411`, `ECE = 0.0082`):**
  * `0.0–0.2`: `4,742` rows · mean predicted `0.0203` vs. empirical `0.0173`
  * `0.2–0.4`: `294` rows · mean predicted `0.2858` vs. empirical `0.2653`
  * `0.4–0.6`: `191` rows · mean predicted `0.4960` vs. empirical `0.4398`
  * `0.6–0.8`: `186` rows · mean predicted `0.7038` vs. empirical `0.6344`
  * `0.8–1.0`: `546` rows · mean predicted `0.9416` vs. empirical `0.9505`

### Decision Threshold Calibration

| Threshold | Operational Role | Precision | Recall | F1 | False Negative Rate | Confusion Matrix (`TN / FP / FN / TP`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **`0.40`** | `WARNING` Early-Warning Trigger | `0.7811` | **`0.8184`** | `0.7993` | **`0.1816`** | `4876 / 202 / 160 / 721` |
| **`0.50`** | Balanced Classification | `0.8289` | `0.7753` | **`0.8012`** | `0.2247` | `4937 / 141 / 198 / 683` |
| **`0.70`** | `CRITICAL` & Auto-Ticket Trigger | **`0.9129`** | `0.6663` | `0.7703` | `0.3337` | `5022 / 56 / 294 / 587` |

### Operating-Condition Slice Audit

- **`aged_battery (soh < 75%)`:** `889` samples — **PR-AUC `0.9666`**, **Recall `0.9206`**
- **`elevated_motor_heat (motor_temp > 70°C)`:** `915` samples — **PR-AUC `0.9123`**, **Recall `0.7696`**
- **`high_ambient_heat (ambient_temp >= 30°C)`:** `462` samples — **PR-AUC `0.8951`**, **Recall `0.7538`**
- **`high_vibration (vibration >= 4.0 mm/s)`:** `663` samples — **PR-AUC `0.9135`**, **Recall `0.7640`**
- **`high_mileage (odometer >= 90,000 km)`:** `919` samples — **PR-AUC `0.9117`**, **Recall `0.7500`**

---

## 5. Project Structure

```text
predictive-maintenance-portal/
├── backend/
│   ├── app/
│   │   ├── api/routes.py             # REST endpoints (/auth, /health, /assets, /predict, /predict/batch, /simulate/tick, /users, /tickets)
│   │   ├── db/
│   │   │   ├── models.py             # SQLAlchemy ORM (User, Asset, TelemetryLog, MaintenanceTicket)
│   │   │   └── session.py            # Async SQLite engine, schema sync, and demo fleet seeding
│   │   ├── schemas/telemetry.py      # Strict Pydantic v2 input/output contracts
│   │   ├── services/
│   │   │   ├── predictor.py          # Joblib model loader, inference, SHAP TreeExplainer, fault fallback
│   │   │   └── simulator.py          # Fleet telemetry simulator with monotonic odometer progression
│   │   ├── auth.py                   # PBKDF2 password hashing, HS256 bearer JWT & FastAPI RBAC guards
│   │   ├── config.py                 # Environment configuration loaded via python-dotenv + Pydantic
│   │   └── main.py                   # FastAPI entrypoint with lifespan & configurable CORS
│   ├── ml/
│   │   ├── artifacts/                # Tracked .joblib models, model_metrics.json, error_analysis_report.json
│   │   ├── data_generator.py         # CSV normalizer & synthetic EV fleet telemetry generator
│   │   ├── features.py               # Leak-free EVPhysicsFeatureTransformer & sklearn preprocessor
│   │   ├── train.py                  # MLflow benchmarking & artifact export
│   │   └── error_analysis.py         # Threshold, residual, and slice audit suite
│   ├── tests/                        # Pytest suite (API, feature pipeline, training artifacts)
│   ├── Dockerfile                    # Python 3.11 FastAPI container
│   └── requirements.txt              # Pinned Python dependencies
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── CommandHeader.tsx         # Single-row telemetry bar, KPI counters, role & stream controls
│   │   │   ├── FleetMatrix.tsx           # 2-column EV fleet asset card grid
│   │   │   ├── TelemetryTrendChart.tsx   # Multi-sensor Recharts waveform viewer
│   │   │   ├── DiagnosticsInspector.tsx  # Sticky SHAP risk driver inspector & stress sandbox
│   │   │   ├── TicketTriageQueue.tsx     # Two-tier RBAC work-order triage queue
│   │   │   └── BatchUploadDrawer.tsx     # 50MB CSV upload drawer with full fleet tier filters
│   │   ├── lib/
│   │   │   ├── api.ts                    # Typed REST API client
│   │   │   └── risk.ts                   # Shared risk tier, RUL, failure mode & SHAP formatting helpers
│   │   ├── types/telemetry.ts            # TypeScript domain interfaces
│   │   ├── App.tsx                       # Dual-polarity workspace layout & polling state
│   │   └── index.css                     # Inter + IBM Plex Mono theme tokens
│   ├── Dockerfile                    # Multi-stage Node 20 -> Nginx static container
│   ├── package.json                  # React 18, TypeScript, Vite, Tailwind CSS v4, Recharts
│   └── tsconfig.json                 # Strict TypeScript configuration
├── .env.example                      # Cloud-ready environment variable template
├── docker-compose.yml                # Full-stack multi-container orchestration
└── README.md
```

---

## 6. Setup & Cloud Deployment Guide

### Environment Variables

Configure variables from [`.env.example`](.env.example):

| Variable | Service | Description | Example |
| :--- | :--- | :--- | :--- |
| `APP_ENV` | Backend | Runtime mode (`development` or `production`; fails closed if `SECRET_KEY` is weak/unset in production) | `production` |
| `DATABASE_URL` | Backend | Async SQLAlchemy database URL | `sqlite+aiosqlite:///./predictive_maint.db` |
| `CORS_ORIGINS` | Backend | Comma-separated allowed frontend origins (or `*`) | `https://your-frontend.vercel.app` |
| `SECRET_KEY` | Backend | HS256 JWT signing secret (ephemeral per-process in dev when unset; mandatory in production) | `<SECURE_RANDOM_STRING>` |
| `ENABLE_DEMO_AUTH` | Backend | Enables 1-click Demo Supervisor / Technician login buttons (`false` recommended in production) | `false` |
| `VITE_API_URL` | Frontend | Base URL of the deployed FastAPI API | `<YOUR_DEPLOYED_BACKEND_URL>/api/v1` |

### Deploy Backend on Render

1. Create a new **Web Service** in Render pointing to this repository with **Root Directory** set to `backend`.
2. **Build Command:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Start Command:**
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port $PORT
   ```
4. Add environment variables `DATABASE_URL=sqlite+aiosqlite:///./predictive_maint.db` and `CORS_ORIGINS=https://<your-vercel-domain>.vercel.app`.
5. Pre-trained `.joblib` artifacts in `backend/ml/artifacts/` are tracked in Git so inference and SHAP explainability initialize immediately on startup.

### Deploy Frontend on Vercel

1. Import the repository in **Vercel** with **Root Directory** set to `frontend` and **Framework Preset** set to **Vite**.
2. **Build Command:** `npm run build` | **Output Directory:** `dist`.
3. Add environment variable `VITE_API_URL=https://<your-render-service>.onrender.com/api/v1`.
4. Deploy—the compiled static bundle communicates directly with the hosted FastAPI backend via `VITE_API_URL`.

### Run via Docker Compose

```bash
docker compose up --build
```

The compose stack builds the FastAPI backend container and the Nginx-served Vite frontend container with `VITE_API_URL` injected at build time.

### Local Development & Verification

```bash
# Backend setup & test suite
cd backend
python -m venv .venv
pip install -r requirements.txt
pytest tests/ -v

# Optional: retrain models & regenerate error analysis report
python ml/train.py
python -m ml.error_analysis

# Start backend API server
python -m uvicorn app.main:app --reload

# Frontend setup, typecheck, build & dev server
cd ../frontend
npm install
npx tsc --noEmit && npm run build
npm run dev
```
