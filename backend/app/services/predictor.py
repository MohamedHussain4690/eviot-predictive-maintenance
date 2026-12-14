"""
ML inference service loading exported joblib models and computing real-time predictions with SHAP explainability.
"""
import time
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap

from app.schemas.telemetry import TelemetryInput, PredictionResponse, ShapDriver
from ml.features import RAW_FEATURE_COLS, ENGINEERED_FEATURE_COLS

NOMINAL_SENSOR_BASELINES: dict[str, float] = {
    "battery_soh_pct": 92.0,
    "battery_soc_pct": 75.0,
    "cell_temp_c": 29.0,
    "ambient_temp_c": 25.0,
    "motor_temp_c": 55.0,
    "motor_torque_nm": 190.0,
    "motor_rpm": 3200.0,
    "vibration_rms_mms": 1.6,
    "brake_pad_wear_pct": 22.0,
    "charge_cycles": 180.0,
    "tire_pressure_psi": 36.0,
    "odometer_km": 45000.0,
    "inverter_efficiency_pct": 94.5,
}


def infer_failure_mode_from_features(feature_names: list[str]) -> str:
    """Map ordered SHAP risk-increasing feature names to a physical EV subsystem."""
    thermal_feats = {"cell_temp_c", "motor_temp_c", "ambient_temp_c", "thermal_delta_c"}
    battery_feats = {
        "battery_soh_pct", "battery_soc_pct", "charge_cycles",
        "cycle_soh_degradation_ratio", "inverter_efficiency_pct"
    }
    drivetrain_feats = {
        "motor_rpm", "motor_torque_nm", "mechanical_power_kw",
        "torque_rpm_stress_index", "vibration_rms_mms", "vibration_zscore",
        "brake_pad_wear_pct", "wear_velocity_per_1k_km", "tire_pressure_psi"
    }
    for feat in feature_names:
        if feat in thermal_feats:
            return "Thermal"
        if feat in battery_feats:
            return "Battery"
        if feat in drivetrain_feats:
            return "Drivetrain"
    return "Battery"


class PredictorService:
    """Singleton service managing model artifacts and real-time inference."""

    def __init__(self):
        self.failure_clf = None
        self.mode_clf = None
        self.rul_reg = None
        self.metrics = {}
        self.explainer = None
        self.is_loaded = False

    def load_artifacts(self):
        """Load joblib models and metrics summary from artifacts directory."""
        if self.is_loaded:
            return

        artifacts_dir = Path(__file__).parent.parent.parent / 'ml' / 'artifacts'

        try:
            self.failure_clf = joblib.load(artifacts_dir / 'failure_classifier.joblib')
            self.mode_clf = joblib.load(artifacts_dir / 'failure_mode_classifier.joblib')
            self.rul_reg = joblib.load(artifacts_dir / 'rul_regressor.joblib')

            metrics_path = artifacts_dir / 'model_metrics.json'
            if metrics_path.exists():
                with open(metrics_path, 'r') as f:
                    self.metrics = json.load(f)

            classifier_step = self.failure_clf.named_steps.get('classifier')
            if classifier_step is not None:
                try:
                    self.explainer = shap.TreeExplainer(classifier_step)
                except Exception:
                    self.explainer = None

            self.is_loaded = True
            print("[Predictor] Successfully loaded all ML artifacts and models.")
        except Exception as e:
            print(f"[Predictor Warning] Failed to load artifacts: {e}. Running in stub mode.")
            self.is_loaded = False

    def predict(self, telemetry: TelemetryInput) -> PredictionResponse:
        """Run real-time inference, feature transformation, SHAP explainability, and latency tracking."""
        start_time = time.time()

        input_dict = telemetry.model_dump()
        input_df = pd.DataFrame([input_dict])[RAW_FEATURE_COLS]

        failure_prob = 0.15
        failure_mode = "Healthy"
        estimated_rul = 450.0

        if self.failure_clf is not None:
            try:
                failure_prob = float(self.failure_clf.predict_proba(input_df)[0][1])
            except Exception as e:
                print(f"[Predictor Error] Failure classification failed: {e}")

        if self.mode_clf is not None:
            try:
                failure_mode = str(self.mode_clf.predict(input_df)[0])
            except Exception as e:
                print(f"[Predictor Error] Failure mode classification failed: {e}")

        if self.rul_reg is not None:
            try:
                estimated_rul = float(self.rul_reg.predict(input_df)[0])
                estimated_rul = max(0.0, estimated_rul)
            except Exception as e:
                print(f"[Predictor Error] RUL regression failed: {e}")

        if failure_prob >= 0.70:
            risk_tier = "CRITICAL"
        elif failure_prob >= 0.40:
            risk_tier = "WARNING"
        else:
            risk_tier = "HEALTHY"

        shap_drivers = self._compute_shap_drivers(input_df, failure_prob)

        # Prevent contradictory "Healthy" mode when failure probability indicates WARNING/CRITICAL
        if failure_prob >= 0.40 and failure_mode in ("Healthy", "Nominal — No Fault", ""):
            fallback_mode = None
            if self.mode_clf is not None and hasattr(self.mode_clf, "predict_proba") and hasattr(self.mode_clf, "classes_"):
                try:
                    mode_probs = self.mode_clf.predict_proba(input_df)[0]
                    classes = list(self.mode_clf.classes_)
                    non_healthy = [
                        (float(p), str(c))
                        for p, c in zip(mode_probs, classes)
                        if str(c) not in ("Healthy", "Nominal — No Fault", "")
                    ]
                    if non_healthy:
                        non_healthy.sort(key=lambda x: x[0], reverse=True)
                        if non_healthy[0][0] > 0.0:
                            fallback_mode = non_healthy[0][1]
                except Exception:
                    fallback_mode = None
            if not fallback_mode:
                positive_feats = [d.feature for d in shap_drivers if d.direction == "increases_risk"]
                fallback_mode = infer_failure_mode_from_features(positive_feats or [d.feature for d in shap_drivers])
            failure_mode = fallback_mode

        inference_ms = (time.time() - start_time) * 1000.0

        return PredictionResponse(
            asset_code=telemetry.asset_code,
            failure_probability=round(failure_prob, 4),
            risk_tier=risk_tier,
            predicted_failure_mode=failure_mode if failure_prob >= 0.40 else "Healthy",
            estimated_rul_hours=round(estimated_rul, 1),
            top_shap_drivers=shap_drivers,
            auto_ticket_created=False,
            inference_ms=round(inference_ms, 2)
        )

    def inspect_row_shap(self, telemetry_dict: dict, top_n: int = 4) -> list[ShapDriver]:
        """Compute top-N SHAP risk drivers for an individual telemetry dictionary with baseline fallbacks."""
        row_data = {}
        for col in RAW_FEATURE_COLS:
            val = telemetry_dict.get(col)
            if val is None or (isinstance(val, float) and np.isnan(val)):
                row_data[col] = NOMINAL_SENSOR_BASELINES[col]
            else:
                row_data[col] = float(val)
        input_df = pd.DataFrame([row_data])[RAW_FEATURE_COLS]
        failure_prob = 0.15
        if self.failure_clf is not None:
            try:
                failure_prob = float(self.failure_clf.predict_proba(input_df)[0][1])
            except Exception:
                pass
        return self._compute_shap_drivers(input_df, failure_prob, top_n=top_n)

    def _compute_shap_drivers(
        self, input_df: pd.DataFrame, failure_prob: float, top_n: int = 3
    ) -> list[ShapDriver]:
        """Compute top-N risk drivers using SHAP with unscaled raw feature values."""
        drivers = []
        try:
            preprocessor = self.failure_clf.named_steps.get('preprocessor') if self.failure_clf else None
            physics_transformer = preprocessor.named_steps.get('physics') if preprocessor else None

            # Compute full raw + engineered feature dataframe for unscaled lookup
            if physics_transformer is not None:
                full_features_df = physics_transformer.transform(input_df)
            else:
                full_features_df = input_df

            if preprocessor is not None:
                transformed_x = preprocessor.transform(input_df)
            else:
                transformed_x = input_df.values

            if self.explainer is not None:
                shap_values = self.explainer.shap_values(transformed_x)
                if isinstance(shap_values, list):
                    shap_vals = shap_values[1][0]
                elif len(shap_values.shape) > 1:
                    shap_vals = shap_values[0]
                else:
                    shap_vals = shap_values

                feature_names = RAW_FEATURE_COLS + ENGINEERED_FEATURE_COLS

                impacts = []
                for idx, feat_name in enumerate(feature_names[:len(shap_vals)]):
                    # Unscaled feature value lookup
                    if feat_name in full_features_df.columns:
                        val = float(full_features_df.iloc[0][feat_name])
                    elif feat_name in input_df.columns:
                        val = float(input_df.iloc[0][feat_name])
                    else:
                        val = float(transformed_x[0][idx] if idx < len(transformed_x[0]) else 0.0)

                    imp = float(shap_vals[idx])
                    direction = "increases_risk" if imp > 0 else "decreases_risk"
                    impacts.append((feat_name, val, abs(imp), imp, direction))

                impacts.sort(key=lambda x: x[2], reverse=True)
                for feat_name, val, _, imp, direction in impacts[:top_n]:
                    drivers.append(ShapDriver(
                        feature=feat_name,
                        value=round(val, 2),
                        impact=round(abs(imp), 3),
                        direction=direction
                    ))
                return drivers
        except Exception as e:
            print(f"[Predictor Warning] SHAP computation error: {e}")

        # Heuristic fallback
        row = input_df.iloc[0]
        soh = row.get('battery_soh_pct', 90.0)
        temp = row.get('cell_temp_c', 35.0)
        vib = row.get('vibration_rms_mms', 2.0)
        mtemp = row.get('motor_temp_c', 45.0)

        drivers = [
            ShapDriver(feature="cell_temp_c", value=round(float(temp), 1), impact=0.35, direction="increases_risk" if temp > 50 else "decreases_risk"),
            ShapDriver(feature="battery_soh_pct", value=round(float(soh), 1), impact=0.28, direction="increases_risk" if soh < 80 else "decreases_risk"),
            ShapDriver(feature="vibration_rms_mms", value=round(float(vib), 1), impact=0.22, direction="increases_risk" if vib > 4.0 else "decreases_risk"),
            ShapDriver(feature="motor_temp_c", value=round(float(mtemp), 1), impact=0.18, direction="increases_risk" if mtemp > 65 else "decreases_risk"),
        ]
        return drivers[:top_n]


# Singleton instance
predictor = PredictorService()
