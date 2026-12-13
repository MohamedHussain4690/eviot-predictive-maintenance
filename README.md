# EVIoT Predictive Maintenance & Equipment Failure Early-Warning Portal

Full-stack commercial EV fleet predictive maintenance console combining **XGBoost / LightGBM** inference, **SHAP `TreeExplainer`** root-cause diagnostics, automated **P1/P2 work-order triage**, and a dual-polarity industrial **React 18 + TypeScript** telemetry UI.

---

## Problem Statement

Commercial electric van fleets (`EV-FLT-101`–`EV-FLT-108`) suffer unplanned downtime from battery thermal runaway, cell state-of-health (SoH) degradation, and motor/drivetrain stress. Reactive maintenance catches faults after roadside breakdowns, while black-box failure scores fail to tell technicians *which subsystem* needs service.

This portal ingests 13 live vehicle sensor channels, computes 6 leak-free physics features inside an `sklearn` pipeline, forecasts **48-hour failure probability**, **failure subsystem (`Battery` / `Thermal` / `Drivetrain`)**, and **Remaining Useful Life (RUL)**, explains every prediction with top bidirectional **SHAP** drivers, and automatically dispatches prioritized maintenance tickets.

---

## System Architecture

```text
+--------------------------+       +-------------------------------+       +----------------------------------------+
| Telemetry Sources        |       | FastAPI + Pydantic v2         |       | ML & Explainability Layer              |
| - TelemetrySimulator     | ----> | - /api/v1/predict             | ----> | - EVPhysicsFeatureTransformer (13->19) |
| - Interactive Sandbox    |       | - /api/v1/predict/batch (CSV) |       | - XGBClassifier (Failure <= 48h)       |
| - Batch CSV Upload       |       | - /api/v1/simulate/tick       |       | - RandomForestClassifier (Fault Mode)  |
+--------------------------+       | - /api/v1/tickets (RBAC/Triage) |       | - LGBMRegressor (RUL Hours)            |
                                   +---------------+---------------+       | - SHAP TreeExplainer (Top-3 Drivers)   |
                                                   |                       +----------------------------------------+
                                                   v
                                   +-------------------------------+       +----------------------------------------+
                                   | Async Persistence             |       | Frontend Telemetry Console             |
                                   | - SQLAlchemy 2.0 + aiosqlite  | <---> | - React 18 + TypeScript + Vite 5       |
                                   | - Assets, TelemetryLogs,      |       | - Tailwind CSS v4 + Recharts           |
                                   |   MaintenanceTickets, Users   |       | - Inter + IBM Plex Mono (tabular-nums) |
                                   +-------------------------------+       +----------------------------------------+
```

---

## Key Features

- **Real-Time Fleet Telemetry Matrix**: Responsive 2-column asset card grid displaying risk tier (`CRITICAL` / `WARNING` / `HEALTHY`), risk index bar, semantic RUL hours, and monotonic lifetime odometer (`km`).
- **Live Telemetry Streaming & Simulation**: Manual `STREAM TICK` and 4-second `AUTO-STREAM` polling loop advancing lifetime mileage (`+0.5–12.0 km` per tick) and updating multi-sensor Recharts waveforms (`THERMAL & RISK`, `BATTERY SOH %`, `VIBRATION & TORQUE`).
- **Bidirectional SHAP Diagnostics & Stress Sandbox**: Inspect unscaled physical risk drivers (crimson `increases_risk` vs. emerald `decreases_risk`) and simulate sensor degradation in real time via interactive sliders.
- **Automated P1/P2 Work Order Triage Queue**: Auto-creates `P1` (`>= 0.85`) or `P2` (`0.70–0.84`) tickets when failure probability reaches `>= 0.70` (preventing contradictory `"Healthy"` fault modes via probability/SHAP subsystem fallback), with two-tier cards, root-cause chips, status filters, and `SUPERVISOR` / `TECHNICIAN` role controls.
- **Batch CSV Scoring**: Drag-and-drop or sample CSV scoring via `POST /api/v1/predict/batch` with automatic Kaggle `0–1` percentage normalization and high-risk anomaly table.

---

## Model Benchmarks & Error Analysis

Metrics below are sourced directly from [model_metrics.json](backend/ml/artifacts/model_metrics.json) and [error_analysis_report.json](backend/ml/artifacts/error_analysis_report.json) (`6,000`-row held-out validation split, `13.0%` failure rate):

### Core Artifact Performance

| Task | Model | Validation Metric |
| :--- | :--- | :--- |
| Binary Failure (`<= 48h`) | `XGBClassifier` | **PR-AUC: `0.9968`** \| **ROC-AUC: `0.9995`** \| **F1: `0.9725`** |
| RUL Regression | `LGBMRegressor` | **Overall MAE: `16.53 hours`** (`< 50h` Critical MAE: **`14.00h`**, RMSE: `17.01h`; `>= 50h` Healthy MAE: `16.93h`, RMSE: `21.14h`) |
| Failure Mode | `RandomForestClassifier` | Multi-class (`Healthy`, `Battery`, `Thermal`, `Drivetrain`) with non-healthy fallback on `>= 0.40` risk |

> **Data Note**: When normalizing Kaggle CSV inputs in [data_generator.py](backend/ml/data_generator.py), uncorrelated raw targets are replaced with physics-calibrated target derivations, which explains the high separation on the validation split.

### Threshold Calibration & Slice Audit

| Probability Threshold | Purpose | Precision | Recall | F1 | False Negative Rate | Confusion Matrix (`TN / FP / FN / TP`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`0.40`** | `WARNING` Early Alert | `0.9635` | **`0.9808`** | `0.9720` | **`0.0192`** | `5191 / 29 / 15 / 765` |
| **`0.50`** | Default Classification | `0.9694` | `0.9756` | `0.9725` | `0.0244` | `5196 / 24 / 19 / 761` |
| **`0.70`** | `CRITICAL` & Auto-Ticket | **`0.9768`** | `0.9705` | `0.9736` | `0.0295` | `5202 / 18 / 23 / 757` |

- **Operating Slice Audit**:
  - `aged_battery (soh < 75%)`: `n = 887` samples — **PR-AUC `0.9982`**, **Recall `0.9850`**.
  - Extreme tail slices (`odometer > 100k km`, `ambient_temp > 35°C`, `vibration > 6.0 mm/s`) had `n = 0` in the 6,000-row validation sample, indicating future data collection should oversample extreme operating regimes.

---

## Quickstart

### 1. Local Development

**Backend (FastAPI + SQLite on port `8000`)**

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Optional: re-train models & run error analysis
python ml/train.py
python -m ml.error_analysis

# Start API server
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

**Frontend (Vite + React 18 on port `5175`)**

```bash
cd frontend
npm install
npm run dev
```

Open **http://127.0.0.1:5175/** (API docs at **http://127.0.0.1:8000/docs**).

### 2. Docker Compose

```bash
docker-compose up --build
```

- **Frontend (Nginx)**: http://localhost:3000
- **Backend (FastAPI)**: http://localhost:8000/docs

### 3. Environment Variables (Hosted Deployment e.g. Vercel + Render)

See [.env.example](.env.example):

- `CORS_ORIGINS`: Comma-separated allowed frontend origins on the backend (e.g., `https://your-app.vercel.app,http://localhost:5175`). Defaults to `*`.
- `VITE_API_URL`: Backend API base URL baked into the frontend build (e.g., `https://your-api.onrender.com/api/v1`).
- `DATABASE_URL`: Async SQLAlchemy URL (defaults to `sqlite+aiosqlite:///./predictive_maint.db`).

---

## Verification Commands

```bash
# Backend test suite (15 tests)
cd backend
python -m pytest -v

# Frontend TypeScript check & production build
cd frontend
npx tsc --noEmit && npm run build
```
