"""
Comprehensive error & calibration analysis suite for EVIoT Predictive Maintenance models.
Evaluates trained artifacts strictly on the untouched 3rd vehicle-grouped holdout split,
computing 10-bin ECE, per-tier empirical calibration, confusion matrices, and slice audits.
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
    roc_auc_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error
)

backend_dir = Path(__file__).parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from ml.data_generator import load_and_three_way_split_data
from ml.features import RAW_FEATURE_COLS


def run_error_analysis():
    print("=== EVIoT ML & Calibration Holdout Analysis Suite ===")

    artifacts_dir = Path(__file__).parent / 'artifacts'
    if not artifacts_dir.exists():
        raise FileNotFoundError(f"Artifacts directory not found at {artifacts_dir}. Run train.py first.")

    print("Loading untouched 3rd holdout test split (20% unseen vehicles)...")
    (
        _, _, X_test,
        _, _, y_failure_test,
        _, _, y_mode_test,
        _, _, y_rul_test,
        _,
        _,
    ) = load_and_three_way_split_data(RAW_FEATURE_COLS)

    print(f"Holdout Test Split: {len(X_test)} rows, {y_failure_test.mean():.1%} failure rate")

    failure_clf = joblib.load(artifacts_dir / 'failure_classifier.joblib')
    mode_clf = joblib.load(artifacts_dir / 'failure_mode_classifier.joblib')
    rul_reg = joblib.load(artifacts_dir / 'rul_regressor.joblib')

    # 1. Discrimination + 10-Bin Calibration + Per-Tier Empirical Calibration
    y_proba = failure_clf.predict_proba(X_test)[:, 1]
    pr_auc_overall = average_precision_score(y_failure_test, y_proba)
    roc_auc_overall = roc_auc_score(y_failure_test, y_proba)
    brier = brier_score_loss(y_failure_test, y_proba)

    bin_edges = np.linspace(0.0, 1.0, 11)
    reliability_bins = []
    ece = 0.0
    for b_idx in range(len(bin_edges) - 1):
        lo, hi = float(bin_edges[b_idx]), float(bin_edges[b_idx + 1])
        if b_idx < len(bin_edges) - 2:
            in_bin = (y_proba >= lo) & (y_proba < hi)
        else:
            in_bin = (y_proba >= lo) & (y_proba <= hi)
        count = int(in_bin.sum())
        if count > 0:
            mean_pred = float(y_proba[in_bin].mean())
            emp_rate = float(y_failure_test.iloc[in_bin].mean())
            ece += (count / len(y_failure_test)) * abs(mean_pred - emp_rate)
            reliability_bins.append({
                "bin": f"{lo:.1f}-{hi:.1f}",
                "count": count,
                "mean_predicted_prob": round(mean_pred, 4),
                "empirical_failure_rate": round(emp_rate, 4),
            })
        else:
            reliability_bins.append({
                "bin": f"{lo:.1f}-{hi:.1f}",
                "count": 0,
                "mean_predicted_prob": None,
                "empirical_failure_rate": None,
            })

    # Per-tier calibration metrics across HEALTHY (<0.40), WARNING (0.40-0.69), CRITICAL (>=0.70)
    tier_masks = {
        "HEALTHY": y_proba < 0.40,
        "WARNING": (y_proba >= 0.40) & (y_proba < 0.70),
        "CRITICAL": y_proba >= 0.70,
    }
    tier_calibration = {}
    risk_tier_distribution = {}
    for tier_name, mask in tier_masks.items():
        cnt = int(mask.sum())
        risk_tier_distribution[f"{tier_name.lower()}_count"] = cnt
        risk_tier_distribution[f"{tier_name.lower()}_pct"] = round(cnt / len(y_failure_test), 4)
        tier_calibration[tier_name] = {
            "count": cnt,
            "mean_predicted_prob": round(float(y_proba[mask].mean()), 4) if cnt > 0 else None,
            "empirical_failure_rate": round(float(y_failure_test.iloc[mask].mean()), 4) if cnt > 0 else None,
        }

    print(f"\nHoldout PR-AUC={pr_auc_overall:.4f} | ROC-AUC={roc_auc_overall:.4f} | Brier={brier:.4f} | 10-bin ECE={ece:.4f}")
    print(
        f"Risk Tiers: HEALTHY={tier_calibration['HEALTHY']['count']} (emp {tier_calibration['HEALTHY']['empirical_failure_rate']}) | "
        f"WARNING={tier_calibration['WARNING']['count']} (emp {tier_calibration['WARNING']['empirical_failure_rate']}) | "
        f"CRITICAL={tier_calibration['CRITICAL']['count']} (emp {tier_calibration['CRITICAL']['empirical_failure_rate']})"
    )

    # 2. Decision Threshold Breakdown
    thresholds = [0.40, 0.50, 0.70]
    threshold_metrics = {}
    print("\n--- Binary Classifier Breakdown by Threshold ---")
    for th in thresholds:
        y_pred_th = (y_proba >= th).astype(int)
        cm = confusion_matrix(y_failure_test, y_pred_th)
        tn, fp, fn, tp = cm.ravel()

        precision = precision_score(y_failure_test, y_pred_th, zero_division=0)
        recall = recall_score(y_failure_test, y_pred_th, zero_division=0)
        f1 = f1_score(y_failure_test, y_pred_th, zero_division=0)
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

        threshold_metrics[str(th)] = {
            "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1_score": round(float(f1), 4),
            "false_negative_rate": round(float(fnr), 4)
        }
        print(f"Threshold {th}: Precision={precision:.3f} | Recall={recall:.3f} | F1={f1:.3f} | FNR={fnr:.3f}")

    # Top worst errors
    y_pred_default = (y_proba >= 0.50).astype(int)
    val_analysis_df = X_test.copy()
    val_analysis_df['actual'] = y_failure_test.values
    val_analysis_df['predicted_prob'] = y_proba
    val_analysis_df['predicted'] = y_pred_default

    fn_df = val_analysis_df[(val_analysis_df['actual'] == 1) & (val_analysis_df['predicted'] == 0)].sort_values('predicted_prob', ascending=True).head(5)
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

    # 3. Failure Mode & RUL Residual Analysis
    print("\n--- Failure Mode Confusion Matrix ---")
    y_mode_pred = mode_clf.predict(X_test)
    mode_labels = ['Healthy', 'Battery', 'Thermal', 'Drivetrain']
    mode_cm = confusion_matrix(y_mode_test, y_mode_pred, labels=mode_labels)
    print(mode_cm)

    print("\n--- RUL Residual Analysis ---")
    y_rul_pred = rul_reg.predict(X_test)
    crit_mask = y_rul_test < 50.0
    crit_mae = mean_absolute_error(y_rul_test[crit_mask], y_rul_pred[crit_mask]) if crit_mask.sum() > 0 else 0.0
    crit_rmse = np.sqrt(mean_squared_error(y_rul_test[crit_mask], y_rul_pred[crit_mask])) if crit_mask.sum() > 0 else 0.0
    healthy_mae = mean_absolute_error(y_rul_test[~crit_mask], y_rul_pred[~crit_mask]) if (~crit_mask).sum() > 0 else 0.0
    healthy_rmse = np.sqrt(mean_squared_error(y_rul_test[~crit_mask], y_rul_pred[~crit_mask])) if (~crit_mask).sum() > 0 else 0.0
    print(f"Critical RUL (< 50h): MAE={crit_mae:.2f}h | RMSE={crit_rmse:.2f}h")
    print(f"Healthy RUL (>= 50h): MAE={healthy_mae:.2f}h | RMSE={healthy_rmse:.2f}h")

    # 4. Operating-Condition Slice Audit
    print("\n--- Operating-Condition Slice Audit ---")
    slices = {
        "aged_battery (soh < 75%)": X_test['battery_soh_pct'] < 75.0,
        "elevated_motor_heat (motor_temp > 70°C)": X_test['motor_temp_c'] > 70.0,
        "high_ambient_heat (ambient_temp >= 30°C)": X_test['ambient_temp_c'] >= 30.0,
        "high_vibration (vibration >= 4.0 mm/s)": X_test['vibration_rms_mms'] >= 4.0,
        "high_mileage (odometer >= 90,000 km)": X_test['odometer_km'] >= 90000.0,
    }

    slice_results = {}
    for slice_name, mask in slices.items():
        if mask.sum() > 10:
            slice_y_true = y_failure_test[mask]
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
            slice_results[slice_name] = {"sample_count": int(mask.sum()), "pr_auc": None, "recall": None}

    report = {
        "validation_samples": len(X_test),
        "positive_rate": round(float(y_failure_test.mean()), 4),
        "calibration": {
            "brier_score": round(float(brier), 4),
            "ece_10_bin": round(float(ece), 4),
            "reliability_bins": reliability_bins,
            "per_tier_calibration": tier_calibration,
        },
        "risk_tier_distribution": risk_tier_distribution,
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

    print(f"\n✓ Error analysis report exported to {report_path}")


if __name__ == "__main__":
    run_error_analysis()
