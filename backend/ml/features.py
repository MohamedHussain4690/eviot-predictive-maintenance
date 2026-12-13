"""
Leak-free Scikit-Learn physics feature transformer for EV predictive maintenance.
Compatible with sklearn Pipeline and ColumnTransformer.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# Raw sensor features (inputs to transformer)
RAW_FEATURE_COLS = [
    'battery_soh_pct', 'battery_soc_pct', 'cell_temp_c', 'ambient_temp_c', 'charge_cycles',
    'motor_temp_c', 'motor_rpm', 'motor_torque_nm', 'inverter_efficiency_pct',
    'vibration_rms_mms', 'brake_pad_wear_pct', 'tire_pressure_psi', 'odometer_km'
]

# Engineered domain features (outputs from transformer)
ENGINEERED_FEATURE_COLS = [
    'thermal_delta_c',
    'cycle_soh_degradation_ratio',
    'mechanical_power_kw',
    'torque_rpm_stress_index',
    'wear_velocity_per_1k_km',
    'vibration_zscore'
]


class EVPhysicsFeatureTransformer(BaseEstimator, TransformerMixin):
    """
    Domain-engineered feature transformer for EV telemetry.
    Computes physics-based features without leaking target or test statistics.

    Fit learns vibration statistics on training data only.
    Transform applies domain transformations consistently to train and test.
    """

    def __init__(self):
        self.vibration_mean_ = None
        self.vibration_std_ = None

    def fit(self, X, y=None):
        """
        Learn statistics from training data only (leak-free).

        Parameters:
            X: DataFrame with RAW_FEATURE_COLS
            y: Ignored (for sklearn compatibility)

        Returns:
            self
        """
        if isinstance(X, pd.DataFrame):
            X = X.copy()
        else:
            X = pd.DataFrame(X, columns=RAW_FEATURE_COLS)

        # Learn vibration statistics from training data
        self.vibration_mean_ = X['vibration_rms_mms'].mean()
        self.vibration_std_ = X['vibration_rms_mms'].std()

        return self

    def transform(self, X):
        """
        Apply domain-engineered feature transformations.

        Parameters:
            X: DataFrame with RAW_FEATURE_COLS

        Returns:
            DataFrame with RAW_FEATURE_COLS + ENGINEERED_FEATURE_COLS
        """
        if isinstance(X, pd.DataFrame):
            X = X.copy()
        else:
            X = pd.DataFrame(X, columns=RAW_FEATURE_COLS)

        # Thermal delta (cell vs ambient temperature)
        X['thermal_delta_c'] = X['cell_temp_c'] - X['ambient_temp_c']

        # Battery degradation ratio (charge cycles relative to health)
        X['cycle_soh_degradation_ratio'] = X['charge_cycles'] / np.maximum(X['battery_soh_pct'], 1.0)

        # Mechanical power (torque × rpm in kW)
        X['mechanical_power_kw'] = (X['motor_torque_nm'] * X['motor_rpm']) / 9549.0

        # Torque-RPM stress index (high torque at low RPM = stress)
        X['torque_rpm_stress_index'] = X['motor_torque_nm'] / np.maximum(X['motor_rpm'], 1.0)

        # Wear velocity (brake pad wear rate per 1000 km)
        X['wear_velocity_per_1k_km'] = X['brake_pad_wear_pct'] / np.maximum(X['odometer_km'] / 1000.0, 0.1)

        # Vibration z-score (standardized against training statistics)
        if self.vibration_mean_ is not None and self.vibration_std_ is not None:
            X['vibration_zscore'] = (X['vibration_rms_mms'] - self.vibration_mean_) / np.maximum(self.vibration_std_, 1e-8)
        else:
            X['vibration_zscore'] = 0.0

        return X


def build_preprocessor():
    """
    Build leak-free sklearn ColumnTransformer for complete preprocessing pipeline.

    Returns:
        ColumnTransformer with:
        - EVPhysicsFeatureTransformer (domain features)
        - SimpleImputer (handle missing values)
        - StandardScaler (normalize for ML models)
    """
    # All features (raw + engineered) after physics transformer
    all_features = RAW_FEATURE_COLS + ENGINEERED_FEATURE_COLS

    # Build preprocessing pipeline
    preprocessor = Pipeline([
        ('physics', EVPhysicsFeatureTransformer()),
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    return preprocessor
