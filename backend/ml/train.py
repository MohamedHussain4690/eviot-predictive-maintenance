"""
Leak-free MLflow benchmarking and joblib model export for EV predictive maintenance.
Trains failure classifier, failure mode classifier, and RUL regressor with proper data splitting.
"""
import json
import os
import sys
import warnings
from pathlib import Path

# Configure MLflow to allow file store
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

# Add backend directory to Python path for imports
backend_dir = Path(__file__).parent.parent
sys.path.insert(0, str(backend_dir))

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error
)
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline

# Try importing XGBoost and LightGBM (optional dependencies)
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    warnings.warn("XGBoost not available, skipping XGBClassifier")

try:
    from lightgbm import LGBMRegressor
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    warnings.warn("LightGBM not available, using RandomForestRegressor for RUL")

from ml.data_generator import load_and_split_data
from ml.features import build_preprocessor, RAW_FEATURE_COLS


def main():
    """
    Train and export failure classification and RUL regression models with MLflow tracking.
    """
    # Set up paths
    artifacts_dir = Path(__file__).parent / 'artifacts'
    artifacts_dir.mkdir(exist_ok=True)

    # Configure MLflow
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("EVIoT-Predictive-Maintenance-2026")

    print("Loading and splitting data (vehicle-grouped)...")
    (
        X_train, X_test,
        y_failure_train, y_failure_test,
        y_mode_train, y_mode_test,
        y_rul_train, y_rul_test,
        df,
    ) = load_and_split_data(RAW_FEATURE_COLS)

    print(f"Dataset: {len(df)} rows, {df['failure_within_48h'].mean():.1%} failure rate")
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    # -----------------------------
    # 1. FAILURE BINARY CLASSIFIER
    # -----------------------------
    print("\n=== Training Failure Classifiers ===")

    best_pr_auc = 0.0
    best_classifier = None
    best_metrics = {}

    classifiers = [
        ("Logistic Regression", LogisticRegression(
            max_iter=1000, random_state=42
        )),
        ("Random Forest", RandomForestClassifier(
            n_estimators=150, random_state=42, n_jobs=-1
        ))
    ]

    # Add XGBoost trained under unweighted log-loss so predicted probabilities stay calibrated
    if XGBOOST_AVAILABLE:
        classifiers.append((
            "XGBoost",
            XGBClassifier(
                scale_pos_weight=1.0,
                eval_metric="logloss",
                max_depth=4,
                learning_rate=0.06,
                n_estimators=180,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=42,
            )
        ))

    for clf_name, clf in classifiers:
        print(f"\nTraining {clf_name}...")

        with mlflow.start_run(run_name=f"failure_clf_{clf_name.lower().replace(' ', '_')}"):
            # Build full pipeline (leak-free: preprocessor fits only on train)
            pipeline = Pipeline([
                ('preprocessor', build_preprocessor()),
                ('classifier', clf)
            ])

            # Train
            pipeline.fit(X_train, y_failure_train)

            # Predict
            y_pred = pipeline.predict(X_test)
            y_proba = pipeline.predict_proba(X_test)[:, 1]

            # Evaluate discrimination + probability calibration (Brier score)
            roc_auc = roc_auc_score(y_failure_test, y_proba)
            pr_auc = average_precision_score(y_failure_test, y_proba)
            f1 = f1_score(y_failure_test, y_pred)
            brier = brier_score_loss(y_failure_test, y_proba)

            print(f"  ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f} | F1: {f1:.4f} | Brier: {brier:.4f}")

            # Log to MLflow
            mlflow.log_params({"model": clf_name})
            mlflow.log_metrics({
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
                "f1_score": f1,
                "brier_score": brier,
            })

            # Track best model by PR-AUC
            if pr_auc > best_pr_auc:
                best_pr_auc = pr_auc
                best_classifier = pipeline
                best_metrics = {
                    "model": clf_name,
                    "roc_auc": roc_auc,
                    "pr_auc": pr_auc,
                    "f1_score": f1,
                    "brier_score": brier,
                }

    # Export best failure classifier
    print(f"\nBest classifier: {best_metrics['model']} (PR-AUC: {best_pr_auc:.4f})")
    joblib.dump(best_classifier, artifacts_dir / 'failure_classifier.joblib')

    # -----------------------------
    # 2. FAILURE MODE CLASSIFIER
    # -----------------------------
    print("\n=== Training Failure Mode Classifier ===")

    with mlflow.start_run(run_name="failure_mode_classifier"):
        mode_pipeline = Pipeline([
            ('preprocessor', build_preprocessor()),
            ('classifier', RandomForestClassifier(
                n_estimators=150, random_state=42, n_jobs=-1
            ))
        ])

        mode_pipeline.fit(X_train, y_mode_train)
        y_mode_pred = mode_pipeline.predict(X_test)

        mode_accuracy = (y_mode_pred == y_mode_test).mean()
        print(f"  Accuracy: {mode_accuracy:.4f}")

        mlflow.log_params({"model": "RandomForestClassifier", "task": "failure_mode"})
        mlflow.log_metrics({"accuracy": mode_accuracy})

    joblib.dump(mode_pipeline, artifacts_dir / 'failure_mode_classifier.joblib')

    # -----------------------------
    # 3. RUL REGRESSOR
    # -----------------------------
    print("\n=== Training RUL Regressor ===")

    with mlflow.start_run(run_name="rul_regressor"):
        if LIGHTGBM_AVAILABLE:
            rul_estimator = LGBMRegressor(random_state=42, n_estimators=150, verbose=-1)
            model_name = "LGBMRegressor"
        else:
            from sklearn.ensemble import RandomForestRegressor
            rul_estimator = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
            model_name = "RandomForestRegressor"

        rul_pipeline = Pipeline([
            ('preprocessor', build_preprocessor()),
            ('regressor', TransformedTargetRegressor(
                regressor=rul_estimator,
                func=np.log1p,
                inverse_func=np.expm1,
            ))
        ])

        rul_pipeline.fit(X_train, y_rul_train)
        y_rul_pred = rul_pipeline.predict(X_test)

        mae = mean_absolute_error(y_rul_test, y_rul_pred)
        rmse = np.sqrt(mean_squared_error(y_rul_test, y_rul_pred))

        print(f"  MAE: {mae:.2f} hours | RMSE: {rmse:.2f} hours")

        mlflow.log_params({"model": model_name, "task": "rul_regression"})
        mlflow.log_metrics({"mae": mae, "rmse": rmse})

    joblib.dump(rul_pipeline, artifacts_dir / 'rul_regressor.joblib')

    # -----------------------------
    # 4. EXPORT METRICS JSON
    # -----------------------------
    metrics_summary = {
        "pr_auc": best_pr_auc,
        "roc_auc": best_metrics["roc_auc"],
        "f1_score": best_metrics["f1_score"],
        "brier_score": best_metrics["brier_score"],
        "rul_mae": mae,
        "feature_names": RAW_FEATURE_COLS
    }

    with open(artifacts_dir / 'model_metrics.json', 'w') as f:
        json.dump(metrics_summary, f, indent=2)

    print(f"\n[OK] All artifacts exported to {artifacts_dir}")
    print(f"[OK] PR-AUC: {best_pr_auc:.4f}")


if __name__ == "__main__":
    main()
