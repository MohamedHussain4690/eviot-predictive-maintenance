"""
Comprehensive error analysis suite for EVIoT Predictive Maintenance models.
Evaluates trained joblib artifacts on held-out validation data, computes confusion matrices,
false negative analysis, operating-condition slice audits, and exports error_analysis_report.json.
"""
import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    mean_absolute_error,
    mean_squared_error
)
from sklearn.model_selection import train_test_split, GroupShuffleSplit

# Add backend directory to Python path so script runs directly or via -m
backend_dir = Path(__file__).parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from ml.data_generator import load_or_generate_data
from ml.features import RAW_FEATURE_COLS


def run_error_analysis():
    print("=== EVIoT ML & API Error Analysis Suite ===")

    # 1. Load data & artifacts
    artifacts_dir = Path(__file__).parent / 'artifacts'
    if not artifacts_dir.exists():
        raise FileNotFoundError(f"Artifacts directory not found at {artifacts_dir}. Run train.py first.")

    print("Loading data...")
    df = load_or_generate_data()

    # Stratified sample if large
    if len(df) > 30000:
        df, _ = train_test_split(
            df, test_size=(len(df) - 30000) / len(df), random_state=42, stratify=df['failure_within_48h']
        )
        df = df.reset_index(drop=True)

    X = df[RAW_FEATURE_COLS]
    y_failure = df['failure_within_48h']
    y_mode = df['failure_mode']
    y_rul = df['rul_hours']
    groups = df['asset_code'] if 'asset_code' in df.columns else None

    # Recreate exact held-out vehicle-grouped validation split (20% test)
    if groups is not None and groups.nunique() >= 5:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        _, val_idx = next(splitter.split(X, y_failure, groups=groups))
        X_val = X.iloc[val_idx]
        y_failure_val = y_failure.iloc[val_idx]
        y_mode_val = y_mode.iloc[val_idx]
        y_rul_val = y_rul.iloc[val_idx]
    else:
        _, X_val, _, y_failure_val, _, y_mode_val, _, y_rul_val = train_test_split(
            X, y_failure, y_mode, y_rul, test_size=0.2, random_state=42, stratify=y_failure
        )

    print(f"Validation Split: {len(X_val)} rows, {y_failure_val.mean():.1%} failure rate")

    # Load models
    print("Loading trained pipelines...")
    failure_clf = joblib.load(artifacts_dir / 'failure_classifier.joblib')
    mode_clf = joblib.load(artifacts_dir / 'failure_mode_classifier.joblib')
    rul_reg = joblib.load(artifacts_dir / 'rul_regressor.joblib')

    # -------------------------------------------------------------
    # 2. Binary Classifier Error Breakdown (Thresholds 0.40, 0.50, 0.70)
    # -------------------------------------------------------------
    y_proba = failure_clf.predict_proba(X_val)[:, 1]

    thresholds = [0.40, 0.50, 0.70]
    threshold_metrics = {}

    print("\n--- Binary Classifier Breakdown by Threshold ---")
    for th in thresholds:
        y_pred_th = (y_proba >= th).astype(int)
        cm = confusion_matrix(y_failure_val, y_pred_th)
        tn, fp, fn, tp = cm.ravel()

        precision = precision_score(y_failure_val, y_pred_th, zero_division=0)
        recall = recall_score(y_failure_val, y_pred_th, zero_division=0)
        f1 = f1_score(y_failure_val, y_pred_th, zero_division=0)
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

        threshold_metrics[str(th)] = {
            "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1_score": round(float(f1), 4),
            "false_negative_rate": round(float(fnr), 4)
        }
        print(f"Threshold {th}: Precision={precision:.3f} | Recall={recall:.3f} | F1={f1:.3f} | FNR={fnr:.3f}")

    # Top 10 worst errors (False Positives and False Negatives at th=0.50)
    y_pred_default = (y_proba >= 0.50).astype(int)
    val_analysis_df = X_val.copy()
    val_analysis_df['actual'] = y_failure_val.values
    val_analysis_df['predicted_prob'] = y_proba
    val_analysis_df['predicted'] = y_pred_default

    # False Negatives (actual == 1, predicted == 0) sorted by lowest predicted prob
    fn_df = val_analysis_df[(val_analysis_df['actual'] == 1) & (val_analysis_df['predicted'] == 0)].sort_values('predicted_prob', ascending=True).head(5)
    # False Positives (actual == 0, predicted == 1) sorted by highest predicted prob
    fp_df = val_analysis_df[(val_analysis_df['actual'] == 0) & (val_analysis_df['predicted'] == 1)].sort_values('predicted_prob', ascending=False).head(5)

    worst_errors = []
    for _, row in pd.concat([fn_df, fp_df]).iterrows():
        err_type = "False Negative" if row['actual'] == 1 else "False Positive"
        worst_errors.append({
            "error_type": err_type,
            "actual": int(row['actual']),
            "predicted_prob": round(float(row['predicted_prob']), 4),
            "cell_temp_c": float(row['cell_temp_c']),
            "battery_soh_pct": float(row['battery_soh_pct']),
            "vibration_rms_mms": float(row['vibration_rms_mms']),
            "odometer_km": float(row['odometer_km'])
        })

    # -------------------------------------------------------------
    # 3. Failure Mode & RUL Residual Analysis
    # -----------------------------
    print("\n--- Failure Mode Confusion Matrix ---")
    y_mode_pred = mode_clf.predict(X_val)
    mode_labels = ['Healthy', 'Battery', 'Thermal', 'Drivetrain']
    mode_cm = confusion_matrix(y_mode_val, y_mode_pred, labels=mode_labels)
    print(mode_cm)

    print("\n--- RUL Residual Analysis ---")
    y_rul_pred = rul_reg.predict(X_val)

    # Critical near-failure assets (actual_rul < 50 hrs) vs Healthy assets (actual_rul >= 50 hrs)
    crit_mask = y_rul_val < 50.0

    crit_mae = mean_absolute_error(y_rul_val[crit_mask], y_rul_pred[crit_mask]) if crit_mask.sum() > 0 else 0.0
    crit_rmse = np.sqrt(mean_squared_error(y_rul_val[crit_mask], y_rul_pred[crit_mask])) if crit_mask.sum() > 0 else 0.0

    healthy_mae = mean_absolute_error(y_rul_val[~crit_mask], y_rul_pred[~crit_mask]) if (~crit_mask).sum() > 0 else 0.0
    healthy_rmse = np.sqrt(mean_squared_error(y_rul_val[~crit_mask], y_rul_pred[~crit_mask])) if (~crit_mask).sum() > 0 else 0.0

    print(f"Critical RUL (< 50h): MAE={crit_mae:.2f}h | RMSE={crit_rmse:.2f}h")
    print(f"Healthy RUL (>= 50h): MAE={healthy_mae:.2f}h | RMSE={healthy_rmse:.2f}h")

    # -------------------------------------------------------------
    # 4. Operating-Condition Slice Audit
    # -----------------------------
    print("\n--- Operating-Condition Slice Audit ---")
    slices = {
        "high_mileage (odometer > 100k km)": X_val['odometer_km'] > 100000,
        "high_ambient_heat (ambient_temp > 35°C)": X_val['ambient_temp_c'] > 35.0,
        "aged_battery (soh < 75%)": X_val['battery_soh_pct'] < 75.0,
        "high_vibration (vibration > 6.0 mm/s)": X_val['vibration_rms_mms'] > 6.0
    }

    slice_results = {}
    for slice_name, mask in slices.items():
        if mask.sum() > 10:
            slice_y_true = y_failure_val[mask]
            slice_y_prob = y_proba[mask]
            slice_y_pred = (slice_y_prob >= 0.50).astype(int)

            pr_auc = average_precision_score(slice_y_true, slice_y_prob) if len(np.unique(slice_y_true)) > 1 else 0.0
            recall = recall_score(slice_y_true, slice_y_pred, zero_division=0)

            slice_results[slice_name] = {
                "sample_count": int(mask.sum()),
                "pr_auc": round(float(pr_auc), 4),
                "recall": round(float(recall), 4)
            }
            print(f"Slice [{slice_name}]: n={mask.sum()} | PR-AUC={pr_auc:.3f} | Recall={recall:.3f}")
        else:
            print(f"Slice [{slice_name}]: Insufficient samples (n={mask.sum()})")
            slice_results[slice_name] = {"sample_count": int(mask.sum()), "pr_auc": None, "recall": None}

    # -------------------------------------------------------------
    # 5. Export Report
    # -----------------------------
    report = {
        "validation_samples": len(X_val),
        "threshold_metrics": threshold_metrics,
        "top_worst_errors": worst_errors,
        "rul_residuals": {
            "critical_rul_mae": round(float(crit_mae), 2),
            "critical_rul_rmse": round(float(crit_rmse), 2),
            "healthy_rul_mae": round(float(healthy_mae), 2),
            "healthy_rul_rmse": round(float(healthy_rmse), 2)
        },
        "slice_audit": slice_results
    }

    report_path = artifacts_dir / 'error_analysis_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)

    print(f"\n✓ Error analysis report successfully exported to {report_path}")


if __name__ == "__main__":
    run_error_analysis()
