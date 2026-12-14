"""
EVIoT-PredictiveMaint (2026) data loader and unified longitudinal trajectory generator.
Eliminates training-serving feature skew (lifetime odometer_km, ambient temperature, ISO vibration)
and models stochastic 48-hour failure horizon targets from unobserved latent wear + future route shocks.
"""
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GroupShuffleSplit


CANONICAL_COLS = [
    'asset_code', 'timestamp',
    'battery_soh_pct', 'battery_soc_pct', 'cell_temp_c', 'ambient_temp_c', 'charge_cycles',
    'motor_temp_c', 'motor_rpm', 'motor_torque_nm', 'inverter_efficiency_pct',
    'vibration_rms_mms', 'brake_pad_wear_pct', 'tire_pressure_psi', 'odometer_km',
    'failure_within_48h', 'failure_mode', 'rul_hours'
]


def _assign_horizon_targets(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """
    Derive stochastic 48-hour failure targets from physical stress plus unobserved latent defect
    and future-trip operating shocks, preventing deterministic formula inversion and calibrating
    probabilities across HEALTHY (<0.40), WARNING (0.40-0.69), and CRITICAL (>=0.70).
    """
    n_samples = len(df)

    # 1. Observed subsystem physical stress
    thermal_delta = df['cell_temp_c'].to_numpy() - df['ambient_temp_c'].to_numpy()
    thermal_stress = (
        np.maximum(0.0, (df['cell_temp_c'].to_numpy() - 48.0) * 0.055)
        + np.maximum(0.0, (thermal_delta - 22.0) * 0.045)
        + np.maximum(0.0, (df['motor_temp_c'].to_numpy() - 68.0) * 0.040)
    )

    soh = df['battery_soh_pct'].to_numpy()
    cycles = df['charge_cycles'].to_numpy()
    battery_stress = (
        np.maximum(0.0, (82.0 - soh) * 0.075)
        + np.maximum(0.0, (cycles - 350.0) / 500.0) * 0.25
        + np.maximum(0.0, (82.0 - soh) * (cycles / 1000.0) * 0.08)
    )

    vib = df['vibration_rms_mms'].to_numpy()
    torque = df['motor_torque_nm'].to_numpy()
    brake_wear = df['brake_pad_wear_pct'].to_numpy()
    odo = df['odometer_km'].to_numpy()
    mechanical_stress = (
        np.maximum(0.0, (vib - 2.8) * 0.26)
        + np.maximum(0.0, (torque - 220.0) * 0.005)
        + np.maximum(0.0, (brake_wear - 58.0) * 0.032)
        + np.maximum(0.0, (odo - 40000.0) / 50000.0) * 0.55
    )

    # Cross-subsystem non-linear coupling
    interaction_stress = 0.20 * (
        thermal_stress * battery_stress
        + battery_stress * mechanical_stress
        + 0.5 * thermal_stress * mechanical_stress
    )
    obs_hazard = thermal_stress + battery_stress + mechanical_stress + interaction_stress

    # 2. Unobserved latent vulnerability + future 48h random route shock
    # Ensures Bayes-optimal posteriors are smooth/calibrated rather than bimodal 0/1
    latent_defect = rng.normal(0.0, 0.34, size=n_samples)
    future_route_shock = rng.normal(0.0, 0.34, size=n_samples)
    total_hazard = obs_hazard + latent_defect + future_route_shock

    anchor = float(np.percentile(obs_hazard, 86))
    logit = 2.9 * (total_hazard - anchor)
    true_probs = 1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0)))
    failures = (rng.random(size=n_samples) < true_probs).astype(int)
    df['failure_within_48h'] = failures

    # 3. Assign dominant failure subsystem on failure rows
    df['failure_mode'] = 'Healthy'
    failure_mask = failures == 1
    if failure_mask.sum() > 0:
        dominant_stress = np.column_stack([
            thermal_stress[failure_mask],
            battery_stress[failure_mask],
            mechanical_stress[failure_mask],
        ]).argmax(axis=1)
        mode_map = {0: 'Thermal', 1: 'Battery', 2: 'Drivetrain'}
        df.loc[failure_mask, 'failure_mode'] = [mode_map[i] for i in dominant_stress]

    # 4. Continuous Remaining Useful Life (RUL) correlated with inverse latent hazard
    max_rul = 500.0
    normalized_hazard = np.clip(obs_hazard / max(anchor, 1e-6), 0.0, 1.15)
    healthy_rul = np.clip(
        max_rul * (1.0 - 0.78 * normalized_hazard) + rng.normal(0.0, 28.0, size=n_samples),
        48.0,
        540.0,
    )
    failing_rul = np.clip(
        46.0 * (1.0 - np.clip((total_hazard - anchor) / 2.5, 0.0, 0.85)) + rng.uniform(0.0, 12.0, size=n_samples),
        1.0,
        48.0,
    )
    df['rul_hours'] = np.where(failure_mask, failing_rul, healthy_rul)

    return df[CANONICAL_COLS]


def load_or_generate_data(seed=42, nrows=None):
    """
    Load CSV from backend/data/ (if present) or run the unified longitudinal trajectory generator.
    Both paths apply consistent lifetime odometer scaling, operating extremes, and stochastic
    48h horizon targets.
    """
    data_dir = Path(__file__).parent.parent / 'data'
    csv_files = list(data_dir.glob('*.csv')) if data_dir.exists() else []

    if csv_files:
        df = pd.read_csv(csv_files[0], nrows=nrows)
        return _normalize_to_canonical_schema(df, seed=seed)
    n_samples = min(30000, nrows) if nrows is not None else 30000
    return _generate_synthetic_data(seed=seed, n_samples=n_samples)


def _normalize_to_canonical_schema(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """
    Normalize CSV column names to canonical schema and align single-trip / narrow Kaggle sensor
    ranges to commercial EV fleet operating regimes (lifetime odometer_km, ambient, vibration).
    """
    rng = np.random.default_rng(seed)
    column_mapping = {
        'Timestamp': 'timestamp',
        'SoH': 'battery_soh_pct',
        'SoC': 'battery_soc_pct',
        'Battery_Temperature': 'cell_temp_c',
        'Ambient_Temperature': 'ambient_temp_c',
        'Charge_Cycles': 'charge_cycles',
        'Motor_Temperature': 'motor_temp_c',
        'Motor_RPM': 'motor_rpm',
        'Motor_Torque': 'motor_torque_nm',
        'Motor_Vibration': 'vibration_rms_mms',
        'Brake_Pad_Wear': 'brake_pad_wear_pct',
        'Tire_Pressure': 'tire_pressure_psi',
        'Distance_Traveled': 'odometer_km',
    }
    df = df.rename(columns=column_mapping).copy()
    n_samples = len(df)

    if 'asset_code' not in df.columns:
        df['asset_code'] = [f'EV-FLT-{101 + (i % 50):03d}' for i in range(n_samples)]

    # Normalize 0-1 scaled percentages to 0-100
    for pct_col in ('battery_soh_pct', 'battery_soc_pct', 'brake_pad_wear_pct'):
        if df[pct_col].max() <= 1.0:
            df[pct_col] = df[pct_col] * 100.0

    # Derive cumulative lifetime odometer_km if source CSV recorded per-trip distance (<= 500 km)
    if df['odometer_km'].max() <= 500.0:
        trip_cum = df.groupby('asset_code')['odometer_km'].cumsum()
        df['odometer_km'] = np.clip(
            df['charge_cycles'] * 175.0 + trip_cum,
            5000.0,
            145000.0,
        )

    # Expand compressed Kaggle ambient range (<= 26°C) to cover hot summer regimes (-10°C..40°C)
    if df['ambient_temp_c'].max() <= 26.0:
        hot_regime_mask = rng.random(size=n_samples) < 0.25
        ambient_boost = np.where(hot_regime_mask, rng.uniform(6.0, 15.0, size=n_samples), 0.0)
        df['ambient_temp_c'] = np.clip(df['ambient_temp_c'] + ambient_boost, -10.0, 42.0)
        df['cell_temp_c'] = np.clip(df['cell_temp_c'] + ambient_boost * 0.65, 18.0, 82.0)
        df['motor_temp_c'] = np.clip(df['motor_temp_c'] + ambient_boost * 0.55, 30.0, 110.0)

    # Map compressed Kaggle motor vibration (<= 2.5 mm/s) onto ISO-10816 EV vibration range (0.5-9.5 mm/s)
    if df['vibration_rms_mms'].max() <= 2.5:
        v_min = float(df['vibration_rms_mms'].min())
        v_span = max(float(df['vibration_rms_mms'].max()) - v_min, 1e-6)
        v_norm = (df['vibration_rms_mms'] - v_min) / v_span
        wear_contrib = np.maximum(0.0, (df['brake_pad_wear_pct'] - 45.0) * 0.07)
        df['vibration_rms_mms'] = np.clip(
            0.55 + v_norm * 4.2 + wear_contrib + rng.normal(0.0, 0.35, size=n_samples),
            0.4,
            9.8,
        )

    if 'inverter_efficiency_pct' not in df.columns:
        df['inverter_efficiency_pct'] = np.clip(
            95.0 - (100.0 - df['battery_soh_pct']) * 0.3,
            72.0,
            97.5,
        )

    return _assign_horizon_targets(df, rng)


def _generate_synthetic_data(seed: int = 42, n_samples: int = 30000) -> pd.DataFrame:
    """
    Generate longitudinal multi-step EV fleet trajectories across realistic mileage (5k-135k km),
    ambient (-8°C..40°C), and vibration (0.5-9.5 mm/s) regimes, labeled via _assign_horizon_targets.
    Used when no external CSV is present so clean clones match the exact training physics.
    """
    rng = np.random.default_rng(seed)
    n_vehicles = 150
    steps_per_vehicle = max(1, n_samples // n_vehicles)
    base_time = datetime(2026, 1, 1)

    rows = []
    for v_idx in range(n_vehicles):
        asset_code = f'EV-FLT-{101 + v_idx:03d}'
        base_odometer = float(rng.uniform(5000.0, 95000.0))
        base_cycles = int(base_odometer / 175.0)
        soh_offset = float(rng.uniform(-6.0, 4.0))
        vehicle_vib_base = float(rng.uniform(0.6, 2.0))
        odo = base_odometer
        cycles = base_cycles
        brake_wear = float(np.clip((odo / 130000.0) * 75.0 + rng.normal(0, 6.0), 8.0, 90.0))

        for step in range(steps_per_vehicle):
            if len(rows) >= n_samples:
                break
            timestamp = base_time + timedelta(hours=step * 12)
            trip_km = float(rng.uniform(15.0, 120.0))
            odo = min(145000.0, odo + trip_km)
            cycles += int(rng.random() < 0.65)

            battery_soh = float(np.clip(97.0 - cycles * 0.045 + soh_offset + rng.normal(0, 1.2), 45.0, 100.0))
            battery_soc = float(rng.uniform(15.0, 95.0))
            ambient_temp = float(np.clip(rng.normal(20.0, 10.5), -10.0, 42.0))
            brake_wear = float(np.clip(brake_wear + trip_km * 0.008 + rng.normal(0, 0.25), 8.0, 99.0))

            load_factor = float(rng.uniform(0.25, 1.0))
            motor_rpm = float(np.clip(1200.0 + load_factor * 4200.0 + rng.normal(0, 250.0), 600.0, 6500.0))
            motor_torque = float(np.clip(60.0 + load_factor * 250.0 + rng.normal(0, 20.0), 40.0, 360.0))

            cell_temp = float(np.clip(
                ambient_temp + 8.0 + load_factor * 18.0 + (100.0 - battery_soh) * 0.45 + rng.normal(0, 2.5),
                18.0,
                82.0,
            ))
            motor_temp = float(np.clip(
                ambient_temp + 18.0 + load_factor * 34.0 + (motor_torque - 150.0) * 0.08 + rng.normal(0, 3.0),
                30.0,
                105.0,
            ))
            inverter_eff = float(np.clip(
                95.0 - (100.0 - battery_soh) * 0.3 + rng.normal(0, 0.8),
                72.0,
                97.5,
            ))
            vibration = float(np.clip(
                vehicle_vib_base + load_factor * 1.8 + max(0.0, (brake_wear - 45.0) * 0.075) + rng.normal(0, 0.35),
                0.4,
                9.8,
            ))
            tire_press = float(np.clip(rng.normal(33.0, 2.0) - max(0.0, (odo - 80000.0) / 40000.0), 25.0, 39.0))

            rows.append({
                'asset_code': asset_code,
                'timestamp': timestamp,
                'battery_soh_pct': battery_soh,
                'battery_soc_pct': battery_soc,
                'cell_temp_c': cell_temp,
                'ambient_temp_c': ambient_temp,
                'charge_cycles': cycles,
                'motor_temp_c': motor_temp,
                'motor_rpm': motor_rpm,
                'motor_torque_nm': motor_torque,
                'inverter_efficiency_pct': inverter_eff,
                'vibration_rms_mms': vibration,
                'brake_pad_wear_pct': brake_wear,
                'tire_pressure_psi': tire_press,
                'odometer_km': round(odo, 2),
            })

    return _assign_horizon_targets(pd.DataFrame(rows), rng)


def load_and_split_data(raw_feature_cols, max_rows=30000, test_size=0.2, seed=42):
    """
    Single authoritative dataset loader & vehicle-grouped split helper shared by
    both train.py and error_analysis.py so train/validation splits never diverge.
    """
    df = load_or_generate_data(seed=seed)

    if len(df) > max_rows:
        df, _ = train_test_split(
            df,
            test_size=(len(df) - max_rows) / len(df),
            random_state=seed,
            stratify=df['failure_within_48h'],
        )
        df = df.reset_index(drop=True)

    X = df[raw_feature_cols]
    y_failure = df['failure_within_48h']
    y_mode = df['failure_mode']
    y_rul = df['rul_hours']
    groups = df['asset_code'] if 'asset_code' in df.columns else None

    if groups is not None and groups.nunique() >= 5:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_idx, test_idx = next(splitter.split(X, y_failure, groups=groups))
        return (
            X.iloc[train_idx], X.iloc[test_idx],
            y_failure.iloc[train_idx], y_failure.iloc[test_idx],
            y_mode.iloc[train_idx], y_mode.iloc[test_idx],
            y_rul.iloc[train_idx], y_rul.iloc[test_idx],
            df,
        )

    X_train, X_test, y_failure_train, y_failure_test = train_test_split(
        X, y_failure, test_size=test_size, random_state=seed, stratify=y_failure
    )
    _, _, y_mode_train, y_mode_test = train_test_split(
        X, y_mode, test_size=test_size, random_state=seed, stratify=y_failure
    )
    _, _, y_rul_train, y_rul_test = train_test_split(
        X, y_rul, test_size=test_size, random_state=seed, stratify=y_failure
    )
    return (
        X_train, X_test,
        y_failure_train, y_failure_test,
        y_mode_train, y_mode_test,
        y_rul_train, y_rul_test,
        df,
    )
