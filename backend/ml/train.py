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
    mean_absolute_error,
    mean_squared_error
)
from sklearn.model_selection import train_test_split, GroupShuffleSplit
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

from ml.data_generator import load_or_generate_data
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

    print("Loading data...")
    df = load_or_generate_data()

    # Sample to 30k rows if dataset is too large (for fast CPU training)
    if len(df) > 30000:
        print(f"Sampling 30,000 rows from {len(df)} (stratified on failure_within_48h)")
        # Stratified sampling preserving all columns
        df, _ = train_test_split(
            df,
            test_size=(len(df) - 30000) / len(df),
            random_state=42,
            stratify=df['failure_within_48h']
        )
        df = df.reset_index(drop=True)

    print(f"Dataset: {len(df)} rows, {df['failure_within_48h'].mean():.1%} failure rate")

    # Extract features and targets
    X = df[RAW_FEATURE_COLS]
    y_failure = df['failure_within_48h']
    y_mode = df['failure_mode']
    y_rul = df['rul_hours']
    groups = df['asset_code'] if 'asset_code' in df.columns else None

    # LEAK-FREE GROUPED SPLIT: Split by vehicle asset_code BEFORE fitting any transformers
    if groups is not None and groups.nunique() >= 5:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, test_idx = next(splitter.split(X, y_failure, groups=groups))
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_failure_train, y_failure_test = y_failure.iloc[train_idx], y_failure.iloc[test_idx]
        y_mode_train, y_mode_test = y_mode.iloc[train_idx], y_mode.iloc[test_idx]
        y_rul_train, y_rul_test = y_rul.iloc[train_idx], y_rul.iloc[test_idx]
    else:
        X_train, X_test, y_failure_train, y_failure_test = train_test_split(
            X, y_failure, test_size=0.2, random_state=42, stratify=y_failure
        )
        _, _, y_mode_train, y_mode_test = train_test_split(
            X, y_mode, test_size=0.2, random_state=42, stratify=y_failure
        )
        _, _, y_rul_train, y_rul_test = train_test_split(
            X, y_rul, test_size=0.2, random_state=42, stratify=y_failure
        )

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
            class_weight="balanced", max_iter=1000, random_state=42
        )),
        ("Random Forest", RandomForestClassifier(
            n_estimators=150, class_weight="balanced", random_state=42, n_jobs=-1
        ))
    ]

    # Add XGBoost if available
    if XGBOOST_AVAILABLE:
        # Compute scale_pos_weight for class imbalance
        neg_count = (y_failure_train == 0).sum()
        pos_count = (y_failure_train == 1).sum()
        scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1.0

        classifiers.append((
            "XGBoost",
            XGBClassifier(
                scale_pos_weight=scale_pos_weight,
                eval_metric="aucpr",
                random_state=42,
                n_estimators=150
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

            # Evaluate
            roc_auc = roc_auc_score(y_failure_test, y_proba)
            pr_auc = average_precision_score(y_failure_test, y_proba)
            f1 = f1_score(y_failure_test, y_pred)

            print(f"  ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f} | F1: {f1:.4f}")

            # Log to MLflow
            mlflow.log_params({"model": clf_name})
            mlflow.log_metrics({
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
                "f1_score": f1
            })

            # Track best model by PR-AUC
            if pr_auc > best_pr_auc:
                best_pr_auc = pr_auc
                best_classifier = pipeline
                best_metrics = {
                    "model": clf_name,
                    "roc_auc": roc_auc,
                    "pr_auc": pr_auc,
                    "f1_score": f1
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
            ('regressor', rul_estimator)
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
        "rul_mae": mae,
        "feature_names": RAW_FEATURE_COLS
    }

    with open(artifacts_dir / 'model_metrics.json', 'w') as f:
        json.dump(metrics_summary, f, indent=2)

    print(f"\n[OK] All artifacts exported to {artifacts_dir}")
    print(f"[OK] PR-AUC: {best_pr_auc:.4f}")


if __name__ == "__main__":
    main()
