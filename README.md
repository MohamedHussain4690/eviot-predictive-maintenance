# EVIoT Fleet Predictive Maintenance Portal

**Live Production Console:** [eviot-predictive-maintenance.vercel.app](https://eviot-predictive-maintenance.vercel.app) *(Vercel Frontend + Render FastAPI ML Backend)*

An end-to-end **commercial electric vehicle (EV) fleet predictive maintenance platform** combining real-time telemetry ingestion, **XGBoost + LightGBM** failure forecasting, **SHAP `TreeExplainer`** root-cause attribution, closed-loop **P1/P2 maintenance work-order triage**, and a dual-polarity industrial **React 18 + TypeScript** operations console (designed primarily for `1280px+` desktop workstations with responsive wrapping on smaller screens).

---

## 1. Project Overview & Real-World Problem

Commercial electric delivery vans (`EV-FLT-101`–`EV-FLT-108`) face high operational costs when battery thermal runaway, cell state-of-health (SoH) degradation, or motor/drivetrain faults cause unscheduled roadside breakdowns. Traditional scheduled maintenance wastes service capacity on healthy vehicles while missing fast-developing thermal or vibration anomalies between inspections.

**EVIoT Fleet Telemetry** shifts fleet operations from reactive repairs to proactive, explainable maintenance:

- **Predicts 48-Hour Failure Risk:** Scores incoming 13-channel vehicle telemetry and flags `WARNING` (`>= 40%`) and `CRITICAL` (`>= 70%`) assets before breakdown.
- **Forecasts Remaining Useful Life (RUL):** Estimates remaining operating hours with dedicated gradient-boosted regression.
- **Explains *Why* with SHAP:** Surfaces the top bidirectional risk-increasing and stabilizing physical drivers so technicians know which subsystem (`Battery`, `Thermal`, or `Drivetrain`) to service immediately.
- **Automates Work-Order Triage:** Automatically opens deduplicated `P1` (`>= 70%`) and `P2` (`40%–69%`) maintenance tickets (auto-closing them on recovery `< 40%`) with role-separated supervisor dispatch and technician resolution workflows.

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

- **Fleet Telemetry Matrix:** Responsive 2-column asset card grid displaying live risk tier (`HEALTHY`, `WARNING`, `CRITICAL`), proportional risk bar, Remaining Useful Life (`RUL`) countdown, and monotonic lifetime odometer (`km`) progression.
- **Bidirectional SHAP Diagnostics:** Feature-level attribution powered by `shap.TreeExplainer`, rendering unscaled sensor values alongside proportional crimson (`increases_risk`) and emerald (`decreases_risk`) impact bars.
- **Interactive Sensor Stress Sandbox:** Adjust cell temperature, battery SoH, vibration RMS, and motor torque sliders to run real-time what-if inference and observe live risk, RUL, and SHAP updates.
- **Prescriptive RBAC Work Orders & Closed-Loop Resolution:** Automated P1/P2 ticket creation with non-healthy fault-mode fallback (`Battery`, `Thermal`, `Drivetrain`), SHAP root-cause chips, tailored repair playbooks (`title`, parts checklist, estimated service minutes), and closed-loop sensor recovery on resolution (`SUPERVISOR` assignment vs. `TECHNICIAN` repair & resolution).
- **Schema-Resilient Batch CSV Diagnostics (Up to 50MB):** Score partial or full external fleet CSVs with case-insensitive column aliasing, baseline imputation notices, searchable selective vehicle SHAP inspection, and one-click promotion (`POST /api/v1/fleet/promote-batch-vehicle`) into the live matrix, chart, and work-order queue.
- **Production Auth, Drift Monitoring & Retention:** Fail-closed production configuration (`APP_ENV=production` disables demo auth, wildcard CORS, and `/docs`), HS256 JWT RBAC enforcement, live feature drift monitoring (`GET /api/v1/monitoring/drift`), and rolling telemetry retention pruning.

---

## 4. Model Benchmarks & Error Analysis

All metrics below are directly recorded in [`backend/ml/artifacts/model_metrics.json`](backend/ml/artifacts/model_metrics.json) and [`backend/ml/artifacts/error_analysis_report.json`](backend/ml/artifacts/error_analysis_report.json) using a **3-way 60% / 20% / 20% vehicle-grouped split** (`GroupShuffleSplit` by `asset_code` over `30,000` longitudinal trajectories):
- **Train Split (`18,000` rows):** Fits all models and computes hazard calibration parameters (`anchor = 4.977`) strictly inside the training fold.
- **Validation Split (`6,000` rows):** Performs model family selection (`XGBClassifier` vs. `LGBMClassifier` vs. `LogisticRegression`).
- **Untouched Test Holdout (`6,000` rows, `19.45%` positive rate):** Computes final reported accuracy, calibration, RUL residuals, and operating slice metrics.

### Trained Artifact Summary

| Task | Model Family | Holdout Test Performance |
| :--- | :--- | :--- |
| **48h Failure Classification** | `XGBClassifier` | **PR-AUC:** `0.9504` \| **ROC-AUC:** `0.9866` \| **F1:** `0.8598` \| **Brier:** `0.0372` \| **10-Bin ECE:** `0.0114` |
| **Remaining Useful Life (RUL)** | `LGBMRegressor` | **Overall MAE:** `30.48 hrs` (displayed rounded to `5h` with `±30h MAE`) \| **Critical (`< 50h`) MAE:** `19.11 hrs` (RMSE `34.49 hrs`) \| **Healthy (`>= 50h`) MAE:** `33.31 hrs` (RMSE `55.67 hrs`) |
| **Failure Mode Attribution** | `RandomForestClassifier` | Balanced multi-class (`Healthy`, `Battery`, `Thermal`, `Drivetrain`) with probability & SHAP-backed non-healthy fallback when risk `>= 40%` |

> **Honest Scope & Simulation Disclosure:** These targets are synthetic 48-hour failure outcomes generated from a deterministic physical sensor-stress formula plus stochastic latent-defect and route-shock noise (`std = 0.24` each)—not real field breakdown logs. Both training (`ml/train.py`) and live telemetry serving share [`backend/ml/data_generator.py`](backend/ml/data_generator.py) (`300` vehicles × `100` steps covering `5k–145k km` odometer, `40–1,290` charge cycles, `-10°C..42°C` ambient, and `0.4–9.8 mm/s` ISO vibration), eliminating train–serve skew while measuring how accurately the ensemble recovers the calibrated hazard curve under unobserved operational noise. Live drift relative to these training baselines can also be inspected via `GET /api/v1/monitoring/drift`.

### Probability Calibration & Risk Tier Spread

- **Holdout Test Risk Tier Spread & Per-Tier Calibration:**
  * **`HEALTHY (< 0.40)`:** `80.8%` (`4,845` rows) · mean predicted `0.0252` vs. empirical failure rate `0.0328`
  * **`WARNING (0.40–0.69)`:** `3.4%` (`201` rows) · mean predicted `0.5534` vs. empirical failure rate `0.5970`
  * **`CRITICAL (>= 0.70)`:** `15.9%` (`954` rows) · mean predicted `0.9489` vs. empirical failure rate `0.9308`
- **10-Bin Reliability Curve (`Brier = 0.0372`, `ECE = 0.0114`):** Note that `73.8%` (`4,426 / 6,000`) of holdout predictions fall in the `0.0–0.1` quiet bin, which dominates sample-weighted ECE; per-tier calibration (`WARNING` and `CRITICAL`) is therefore shown alongside ECE above to audit active-risk calibration directly:
  * `0.0–0.1`: `4,426` rows · mean `0.0067` vs. empirical `0.0081`
  * `0.1–0.2`: `199` rows · mean `0.1439` vs. empirical `0.2362`
  * `0.2–0.3`: `130` rows · mean `0.2471` vs. empirical `0.3538`
  * `0.3–0.4`: `90` rows · mean `0.3496` vs. empirical `0.3333`
  * `0.4–0.5`: `75` rows · mean `0.4478` vs. empirical `0.5600`
  * `0.5–0.6`: `46` rows · mean `0.5548` vs. empirical `0.5870`
  * `0.6–0.7`: `80` rows · mean `0.6516` vs. empirical `0.6375`
  * `0.7–0.8`: `67` rows · mean `0.7502` vs. empirical `0.6716`
  * `0.8–0.9`: `121` rows · mean `0.8534` vs. empirical `0.8099`
  * `0.9–1.0`: `766` rows · mean `0.9814` vs. empirical `0.9726`

### Decision Threshold Calibration

| Threshold | Operational Role | Precision | Recall | F1 | False Negative Rate | Confusion Matrix (`TN / FP / FN / TP`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **`0.40`** | `WARNING` & `P2` Ticket Trigger | `0.8727` | **`0.8638`** | **`0.8682`** | **`0.1362`** | `4686 / 147 / 159 / 1008` |
| **`0.50`** | Balanced Classification | `0.8944` | `0.8278` | `0.8598` | `0.1722` | `4719 / 114 / 201 / 966` |
| **`0.70`** | `CRITICAL` & `P1` Ticket Trigger | **`0.9308`** | `0.7609` | `0.8373` | `0.2391` | `4767 / 66 / 279 / 888` |

### Operating-Condition Slice Audit

- **`aged_battery (soh < 75%)`:** `842` samples — **PR-AUC `0.9576`**, **Recall `0.8448`**
- **`elevated_motor_heat (motor_temp > 70°C)`:** `2,176` samples — **PR-AUC `0.9493`**, **Recall `0.8522`**
- **`high_ambient_heat (ambient_temp >= 30°C)`:** `1,046` samples — **PR-AUC `0.9593`**, **Recall `0.8750`**
- **`high_vibration (vibration >= 4.0 mm/s)`:** `1,200` samples — **PR-AUC `0.9799`**, **Recall `0.8860`**
- **`high_mileage (odometer >= 90,000 km)`:** `2,466` samples — **PR-AUC `0.9666`**, **Recall `0.8614`**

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
│   ├── Dockerfile                    # Python 3.12 FastAPI container
│   └── requirements.txt              # Pinned Python dependencies
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── CommandHeader.tsx         # Telemetry bar, live drift pill, KPI counters, role & stream controls
│   │   │   ├── FleetMatrix.tsx           # 2-column EV fleet asset card grid
│   │   │   ├── TelemetryTrendChart.tsx   # Multi-sensor Recharts waveform viewer
│   │   │   ├── DiagnosticsInspector.tsx  # Sticky SHAP risk driver inspector & stress sandbox
│   │   │   ├── TicketTriageQueue.tsx     # Prescriptive RBAC work-order triage queue
│   │   │   └── BatchUploadDrawer.tsx     # Schema-resilient 50MB CSV inspector & fleet promoter
│   │   ├── lib/
│   │   │   ├── api.ts                    # Typed REST API client
│   │   │   └── risk.ts                   # Shared risk tier, RUL, failure mode & SHAP formatting helpers
│   │   ├── types/telemetry.ts            # TypeScript domain interfaces
│   │   ├── App.tsx                       # Dual-polarity workspace layout & polling state
│   │   └── index.css                     # Space Grotesk, Public Sans & JetBrains Mono theme tokens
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
| `ENABLE_DEMO_AUTH` | Backend | Enables 1-click Demo login outside production (`false` by default; always blocked when `APP_ENV=production`) | `false` |
| `BOOTSTRAP_SUPERVISOR_EMAIL` | Backend | Optional bootstrap admin email created on first DB boot when `ENABLE_DEMO_AUTH=false` | `ops@fleet.example.com` |
| `BOOTSTRAP_SUPERVISOR_PASSWORD` | Backend | Optional bootstrap admin password paired with `BOOTSTRAP_SUPERVISOR_EMAIL` | `<SECURE_PASSWORD>` |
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
4. Set **Health Check Path** to `/api/v1/health` with a **60s timeout/grace period** (importing `xgboost`, `lightgbm`, `shap`, and initializing artifacts + drift baselines takes ~20–25s on cold start).
5. Attach a **Persistent Disk** mounted at `/var/data` (available on paid Render instances; free instances use ephemeral local storage that cleanly re-seeds the 8 demo assets on cold boot) and configure **all** required production environment variables:
   - `APP_ENV=production` *(disables `/docs`, `/redoc`, demo auth, and refuses wildcard CORS)*
   - `SECRET_KEY=<STRONG_RANDOM_32+_CHAR_SECRET>` *(mandatory when `APP_ENV != development`)*
   - `ENABLE_DEMO_AUTH=false`
   - `BOOTSTRAP_SUPERVISOR_EMAIL=ops@fleet.example.com`
   - `BOOTSTRAP_SUPERVISOR_PASSWORD=<STRONG_PASSWORD>`
   - `DATABASE_URL=sqlite+aiosqlite:////var/data/predictive_maint.db` *(when Persistent Disk is mounted at `/var/data`; omit to use ephemeral `./predictive_maint.db`)*
   - `CORS_ORIGINS=https://<your-vercel-domain>.vercel.app` *(exact origin required; `*` is rejected in production)*
6. Pre-trained `.joblib` artifacts and `drift_baselines.json` in `backend/ml/artifacts/` are tracked in Git so inference, drift monitoring, and SHAP initialize cleanly without full CSV recomputation.

### Deploy Frontend on Vercel

1. Import the repository in **Vercel** with **Root Directory** set to `frontend` and **Framework Preset** set to **Vite**.
2. **Build Command:** `npm run build` | **Output Directory:** `dist`.
3. Add environment variable `VITE_API_URL=https://<your-render-service>.onrender.com/api/v1`.
4. Deploy—the compiled static bundle communicates directly with the hosted FastAPI backend via `VITE_API_URL`.

### Run via Docker Compose

```bash
SECRET_KEY=<YOUR_RANDOM_SECRET> BOOTSTRAP_SUPERVISOR_EMAIL=ops@fleet.example.com BOOTSTRAP_SUPERVISOR_PASSWORD=<SECURE_PASSWORD> docker compose up --build
```

By default, `docker-compose.yml` sets `ENABLE_DEMO_AUTH=false` so demo login accounts are disabled unless explicitly opted into (`ENABLE_DEMO_AUTH=true` for local UI evaluation). The compose stack builds the FastAPI backend container and the Nginx-served Vite frontend container with `VITE_API_URL` injected at build time.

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
