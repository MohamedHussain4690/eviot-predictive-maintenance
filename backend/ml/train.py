"""
Leak-free MLflow benchmarking and joblib model export for EV predictive maintenance.
Uses a strict 3-way vehicle-grouped split (60% train / 20% val selection / 20% untouched test holdout).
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
from sklearn.compose import TransformedTargetRegressor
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
from sklearn.pipeline import Pipeline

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

from ml.data_generator import load_and_three_way_split_data
from ml.features import build_preprocessor, RAW_FEATURE_COLS


def main():
    """
    Train classifiers and RUL regressor on train split, select model family on validation split,
    and export unbiased final holdout metrics evaluated on the untouched third test split.
    """
    artifacts_dir = Path(__file__).parent / 'artifacts'
    artifacts_dir.mkdir(exist_ok=True)

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("EVIoT-Predictive-Maintenance-2026")

    print("Loading and splitting unified longitudinal fleet data (60/20/20 vehicle-grouped)...")
    (
        X_train, X_val, X_test,
        y_failure_train, y_failure_val, y_failure_test,
        y_mode_train, y_mode_val, y_mode_test,
        y_rul_train, y_rul_val, y_rul_test,
        df,
        train_anchor,
    ) = load_and_three_way_split_data(RAW_FEATURE_COLS)

    print(f"Dataset: {len(df)} rows | Train-only anchor={train_anchor:.3f} | Failure rate={df['failure_within_48h'].mean():.1%}")
    print(f"Split -> Train: {len(X_train)} | Val (selection): {len(X_val)} | Test (holdout): {len(X_test)}")

    # -----------------------------
    # 1. FAILURE BINARY CLASSIFIER
    # -----------------------------
    print("\n=== Training Failure Classifiers ===")

    best_val_pr_auc = 0.0
    best_classifier = None
    best_name = ""

    classifiers = [
        ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42)),
        ("Random Forest", RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)),
    ]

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
            pipeline = Pipeline([
                ('preprocessor', build_preprocessor()),
                ('classifier', clf)
            ])
            pipeline.fit(X_train, y_failure_train)

            val_pred = pipeline.predict(X_val)
            val_proba = pipeline.predict_proba(X_val)[:, 1]
            val_roc = roc_auc_score(y_failure_val, val_proba)
            val_pr = average_precision_score(y_failure_val, val_proba)
            val_f1 = f1_score(y_failure_val, val_pred)
            val_brier = brier_score_loss(y_failure_val, val_proba)

            print(f"  [Val]  ROC-AUC: {val_roc:.4f} | PR-AUC: {val_pr:.4f} | F1: {val_f1:.4f} | Brier: {val_brier:.4f}")
            mlflow.log_params({"model": clf_name})
            mlflow.log_metrics({
                "val_roc_auc": val_roc,
                "val_pr_auc": val_pr,
                "val_f1_score": val_f1,
                "val_brier_score": val_brier,
            })

            if val_pr > best_val_pr_auc:
                best_val_pr_auc = val_pr
                best_classifier = pipeline
                best_name = clf_name

    # Evaluate selected classifier strictly on untouched 3rd test holdout
    test_pred = best_classifier.predict(X_test)
    test_proba = best_classifier.predict_proba(X_test)[:, 1]
    holdout_roc_auc = roc_auc_score(y_failure_test, test_proba)
    holdout_pr_auc = average_precision_score(y_failure_test, test_proba)
    holdout_f1 = f1_score(y_failure_test, test_pred)
    holdout_brier = brier_score_loss(y_failure_test, test_proba)

    print(f"\nBest classifier (selected on val): {best_name} | Holdout Test PR-AUC: {holdout_pr_auc:.4f} | ROC-AUC: {holdout_roc_auc:.4f} | Brier: {holdout_brier:.4f}")
    joblib.dump(best_classifier, artifacts_dir / 'failure_classifier.joblib')

    # -----------------------------
    # 2. FAILURE MODE CLASSIFIER
    # -----------------------------
    print("\n=== Training Failure Mode Classifier ===")
    with mlflow.start_run(run_name="failure_mode_classifier"):
        mode_pipeline = Pipeline([
            ('preprocessor', build_preprocessor()),
            ('classifier', RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1))
        ])
        mode_pipeline.fit(X_train, y_mode_train)
        y_mode_pred = mode_pipeline.predict(X_test)
        mode_accuracy = float((y_mode_pred == y_mode_test).mean())
        print(f"  [Holdout] Accuracy: {mode_accuracy:.4f}")
        mlflow.log_params({"model": "RandomForestClassifier", "task": "failure_mode"})
        mlflow.log_metrics({"holdout_accuracy": mode_accuracy})

    joblib.dump(mode_pipeline, artifacts_dir / 'failure_mode_classifier.joblib')

    # -----------------------------
    # 3. RUL REGRESSOR (non-negative log1p/expm1 target)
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
        mae = float(mean_absolute_error(y_rul_test, y_rul_pred))
        rmse = float(np.sqrt(mean_squared_error(y_rul_test, y_rul_pred)))
        print(f"  [Holdout] MAE: {mae:.2f} hours | RMSE: {rmse:.2f} hours")
        mlflow.log_params({"model": model_name, "task": "rul_regression"})
        mlflow.log_metrics({"holdout_mae": mae, "holdout_rmse": rmse})

    joblib.dump(rul_pipeline, artifacts_dir / 'rul_regressor.joblib')

    # -----------------------------
    # 4. EXPORT HOLDOUT METRICS JSON
    # -----------------------------
    metrics_summary = {
        "pr_auc": float(holdout_pr_auc),
        "roc_auc": float(holdout_roc_auc),
        "f1_score": float(holdout_f1),
        "brier_score": float(holdout_brier),
        "rul_mae": mae,
        "feature_names": RAW_FEATURE_COLS,
    }
    with open(artifacts_dir / 'model_metrics.json', 'w') as f:
        json.dump(metrics_summary, f, indent=2)

    from ml.data_generator import compute_training_drift_baselines
    with open(artifacts_dir / 'drift_baselines.json', 'w') as f:
        json.dump(compute_training_drift_baselines(), f, indent=2)

    print(f"\n[OK] All artifacts exported to {artifacts_dir}")
    print(f"[OK] Holdout PR-AUC: {holdout_pr_auc:.4f}")


if __name__ == "__main__":
    main()
