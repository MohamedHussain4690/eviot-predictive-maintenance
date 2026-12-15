"""
Test suite for training pipeline: leak-free splitting, MLflow tracking, and artifact export.
"""
import os
import pytest
import json
import joblib
import pandas as pd
from pathlib import Path

# Configure MLflow to allow file store
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")


def test_train_pipeline_produces_all_artifacts():
    """Training pipeline exports all required artifacts with correct naming."""
    artifacts_dir = Path(__file__).parent.parent / 'ml' / 'artifacts'

    # Required artifacts
    required_files = [
        'failure_classifier.joblib',
        'failure_mode_classifier.joblib',
        'rul_regressor.joblib',
        'model_metrics.json'
    ]

    for filename in required_files:
        filepath = artifacts_dir / filename
        assert filepath.exists(), f"Missing artifact: {filename}"


def test_model_metrics_json_contains_required_keys():
    """model_metrics.json contains all required performance metrics."""
    artifacts_dir = Path(__file__).parent.parent / 'ml' / 'artifacts'
    metrics_path = artifacts_dir / 'model_metrics.json'

    assert metrics_path.exists(), "model_metrics.json not found"

    with open(metrics_path, 'r') as f:
        metrics = json.load(f)

    # Required keys
    required_keys = ['pr_auc', 'roc_auc', 'f1_score', 'rul_mae', 'feature_names']
    for key in required_keys:
        assert key in metrics, f"Missing metric key: {key}"

    # PR-AUC threshold from spec
    assert metrics['pr_auc'] > 0.88, f"PR-AUC {metrics['pr_auc']:.3f} below threshold 0.88"


def test_exported_pipelines_are_sklearn_compatible():
    """Exported pipelines can load and predict on new data."""
    from ml.data_generator import load_or_generate_data
    from ml.features import RAW_FEATURE_COLS

    artifacts_dir = Path(__file__).parent.parent / 'ml' / 'artifacts'

    # Load test data
    df = load_or_generate_data()
    X_test = df[RAW_FEATURE_COLS].iloc[:100]

    # Test failure classifier
    failure_clf = joblib.load(artifacts_dir / 'failure_classifier.joblib')
    failure_preds = failure_clf.predict(X_test)
    assert len(failure_preds) == 100
    assert set(failure_preds).issubset({0, 1}), "Failure predictions must be binary 0/1"

    # Test failure mode classifier
    mode_clf = joblib.load(artifacts_dir / 'failure_mode_classifier.joblib')
    mode_preds = mode_clf.predict(X_test)
    assert len(mode_preds) == 100
    expected_modes = {'Healthy', 'Battery', 'Thermal', 'Drivetrain'}
    assert set(mode_preds).issubset(expected_modes), f"Invalid failure modes: {set(mode_preds) - expected_modes}"

    # Test RUL regressor
    rul_reg = joblib.load(artifacts_dir / 'rul_regressor.joblib')
    rul_preds = rul_reg.predict(X_test)
    assert len(rul_preds) == 100
    assert all(rul_preds >= 0), "RUL predictions must be non-negative"


def test_mlflow_experiment_tracking_created(tmp_path):
    """MLflow experiment tracking works cleanly on a fresh clone (using isolated tmp store)."""
    import mlflow

    tracking_uri = (tmp_path / "mlruns").as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("EVIoT-Predictive-Maintenance-2026")

    with mlflow.start_run(run_name="ci_smoke_run"):
        mlflow.log_params({"model": "XGBoost"})
        mlflow.log_metrics({"pr_auc": 0.99})

    experiment = mlflow.get_experiment_by_name("EVIoT-Predictive-Maintenance-2026")
    assert experiment is not None, "MLflow experiment not created"

    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) >= 1, "Expected at least 1 logged MLflow run"


def test_model_tracks_generator_label():
    """Verify seeded live simulator trajectories stay in-manifold and track generator probabilities within 0.03 MAE."""
    import random
    import numpy as np
    from ml.data_generator import compute_expected_failure_prob, load_and_three_way_split_data
    from ml.features import RAW_FEATURE_COLS
    from app.services.predictor import PredictorService
    from app.services.simulator import TelemetrySimulator

    _, _, _, _, _, _, _, _, _, _, _, _, _, train_anchor = load_and_three_way_split_data(RAW_FEATURE_COLS)
    service = PredictorService()
    service.load_artifacts()
    assert service.is_loaded is True

    rng_state = random.getstate()
    random.seed(42)
    try:
        sim = TelemetrySimulator()
        ticks = [sim.generate_tick() for _ in range(300)]
    finally:
        random.setstate(rng_state)

    ticks_df = pd.DataFrame([t.model_dump() for t in ticks])
    preds = np.array([service.predict(t).failure_probability for t in ticks])
    expected_probs = compute_expected_failure_prob(ticks_df, anchor=train_anchor)

    cycles_per_1k_km = ticks_df["charge_cycles"] / (ticks_df["odometer_km"] / 1000.0)
    assert float(cycles_per_1k_km.max()) <= 10.5, (
        f"Simulator cycle/odometer ratio leaked out of manifold: {float(cycles_per_1k_km.max()):.2f} > 10.5"
    )

    mean_abs_diff = float(np.mean(np.abs(preds - expected_probs)))
    assert mean_abs_diff < 0.03, f"Model-simulator probability drift {mean_abs_diff:.4f} >= 0.03"
    assert (preds < 0.40).any(), "Expected HEALTHY ticks across 300-tick simulation"
    assert (preds >= 0.70).any(), "Expected CRITICAL ticks across aging trajectories"
