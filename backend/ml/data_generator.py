"""
EVIoT-PredictiveMaint (2026) unified longitudinal EV trajectory generator & 3-way splitter.
All model artifacts train on one unified physical operating envelope (lifetime odometer_km 5k-145k km,
charge cycles 40-1,290, ambient -10°C..42°C, ISO vibration 0.4-9.8 mm/s), eliminating Kaggle CSV
vs. live-serving skew and computing hazard anchors strictly on training groups before 3-way holdout evaluation.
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

DEFAULT_HAZARD_ANCHOR = 1.48


def _compute_observed_hazard(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute subsystem physical stress components and combined observed hazard."""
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
        np.maximum(0.0, (vib - 2.6) * 0.52)
        + np.maximum(0.0, (torque - 220.0) * 0.005)
        + np.maximum(0.0, (brake_wear - 58.0) * 0.052)
        + np.maximum(0.0, (odo - 50000.0) / 50000.0) * 0.30
    )

    interaction_stress = 0.20 * (
        thermal_stress * battery_stress
        + battery_stress * mechanical_stress
        + 0.5 * thermal_stress * mechanical_stress
    )
    obs_hazard = thermal_stress + battery_stress + mechanical_stress + interaction_stress
    return obs_hazard, thermal_stress, battery_stress, mechanical_stress


def compute_expected_failure_prob(df: pd.DataFrame, anchor: float = DEFAULT_HAZARD_ANCHOR) -> np.ndarray:
    """Compute Bayes-optimal expected 48h failure probability given observed features & noise scale."""
    obs_hazard, _, _, _ = _compute_observed_hazard(df)
    # Latent defect + route shock variance = 0.24^2 + 0.24^2 = 0.1152 -> logistic attenuation factor
    effective_slope = 2.7 / np.sqrt(1.0 + (np.pi * (2.7 ** 2) * (0.24 ** 2 + 0.24 ** 2)) / 8.0)
    logit = effective_slope * (obs_hazard - anchor)
    return 1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0)))


def _assign_horizon_targets(
    df: pd.DataFrame,
    rng: np.random.Generator,
    anchor: float = DEFAULT_HAZARD_ANCHOR,
) -> pd.DataFrame:
    """
    Assign stochastic 48h failure targets using a supplied hazard anchor (computed strictly on
    train groups when splitting) plus unobserved latent defect and future 48h route shocks.
    """
    df = df.copy()
    n_samples = len(df)
    obs_hazard, thermal_stress, battery_stress, mechanical_stress = _compute_observed_hazard(df)

    latent_defect = rng.normal(0.0, 0.24, size=n_samples)
    future_route_shock = rng.normal(0.0, 0.24, size=n_samples)
    total_hazard = obs_hazard + latent_defect + future_route_shock

    logit = 2.7 * (total_hazard - anchor)
    true_probs = 1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0)))
    failures = (rng.random(size=n_samples) < true_probs).astype(int)
    df['failure_within_48h'] = failures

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


def _generate_synthetic_feature_trajectories(seed: int = 42, n_samples: int = 30000) -> pd.DataFrame:
    """
    Generate longitudinal multi-step EV telemetry trajectories covering full commercial EV fleet
    operating regimes (5k-145k km lifetime odometer, -10°C..42°C ambient, 0.4-9.8 mm/s ISO vibration).
    """
    rng = np.random.default_rng(seed)
    n_vehicles = 300
    steps_per_vehicle = max(1, n_samples // n_vehicles)
    base_time = datetime(2026, 1, 1)

    rows = []
    for v_idx in range(n_vehicles):
        asset_code = f'EV-FLT-{101 + v_idx:03d}'
        base_odometer = float(rng.uniform(5000.0, 138000.0))
        cycles_per_1000km = float(rng.uniform(5.0, 9.0))
        base_cycles = int((base_odometer / 1000.0) * cycles_per_1000km)
        soh_offset = float(rng.uniform(-16.0, -5.0)) if (v_idx % 5 == 2) else float(rng.uniform(-2.0, 4.0))
        drivetrain_wear_bias = float(rng.uniform(3.0, 5.2)) if (v_idx % 5 == 0) else 0.0
        thermal_cooling_bias = float(rng.uniform(10.0, 22.0)) if (v_idx % 5 == 1) else 0.0
        vehicle_vib_base = float(rng.uniform(0.5, 1.4))
        odo = base_odometer
        cycles = base_cycles
        brake_wear = float(np.clip((odo / 145000.0) * 58.0 + drivetrain_wear_bias * 10.0 + rng.normal(0, 5.0), 8.0, 88.0))

        for step in range(steps_per_vehicle):
            if len(rows) >= n_samples:
                break
            timestamp = base_time + timedelta(hours=step * 12)
            trip_km = float(rng.uniform(15.0, 120.0))
            odo = min(145000.0, odo + trip_km)
            cycles += int(rng.random() < 0.70)

            battery_soh = float(np.clip(98.5 - cycles * 0.024 + soh_offset + rng.normal(0, 1.2), 42.0, 100.0))
            battery_soc = float(rng.uniform(15.0, 95.0))
            ambient_temp = float(np.clip(rng.normal(20.0, 10.5), -10.0, 42.0))
            brake_wear = float(np.clip(brake_wear + trip_km * 0.0014 + rng.normal(0, 0.2), 8.0, 98.0))

            load_factor = float(rng.uniform(0.25, 1.0))
            motor_rpm = float(np.clip(1200.0 + load_factor * 4200.0 + rng.normal(0, 250.0), 600.0, 6500.0))
            motor_torque = float(np.clip(60.0 + load_factor * 250.0 + rng.normal(0, 20.0), 40.0, 360.0))

            cell_temp = float(np.clip(
                ambient_temp + 8.0 + load_factor * 17.0 + thermal_cooling_bias + (100.0 - battery_soh) * 0.42 + rng.normal(0, 2.5),
                18.0,
                84.0,
            ))
            motor_temp = float(np.clip(
                ambient_temp + 17.0 + load_factor * 30.0 + thermal_cooling_bias * 0.9 + (motor_torque - 150.0) * 0.08 + rng.normal(0, 3.0),
                30.0,
                108.0,
            ))
            inverter_eff = float(np.clip(
                95.0 - (100.0 - battery_soh) * 0.3 + rng.normal(0, 0.8),
                72.0,
                97.5,
            ))
            vibration = float(np.clip(
                vehicle_vib_base + load_factor * 0.85 + drivetrain_wear_bias + max(0.0, (brake_wear - 60.0) * 0.095) + rng.normal(0, 0.30),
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

    return pd.DataFrame(rows)


def compute_training_drift_baselines(
    cols: tuple[str, ...] = (
        'battery_soh_pct',
        'cell_temp_c',
        'motor_temp_c',
        'vibration_rms_mms',
        'motor_torque_nm',
        'odometer_km',
    ),
    seed: int = 42,
    n_samples: int = 30000,
) -> dict[str, dict[str, float]]:
    """Derive mean, std, min, and max baselines directly from the unified generator distribution."""
    df = _generate_synthetic_feature_trajectories(seed=seed, n_samples=n_samples)
    return {
        col: {
            "mean": round(float(df[col].mean()), 2),
            "std": round(float(df[col].std()), 2),
            "min": round(float(df[col].min()), 2),
            "max": round(float(df[col].max()), 2),
        }
        for col in cols
    }


def load_or_compute_drift_baselines() -> dict[str, dict[str, float]]:
    """Load cached drift_baselines.json artifact to avoid slow cold-start imports, or compute if absent."""
    import json

    artifact_path = Path(__file__).parent / "artifacts" / "drift_baselines.json"
    if artifact_path.exists():
        with open(artifact_path, "r", encoding="utf-8") as f:
            return json.load(f)
    baselines = compute_training_drift_baselines()
    try:
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        with open(artifact_path, "w", encoding="utf-8") as f:
            json.dump(baselines, f, indent=2)
    except OSError:
        pass
    return baselines


def _generate_synthetic_data(seed: int = 42, n_samples: int = 30000) -> pd.DataFrame:
    """Generate longitudinal EV trajectories with default physical anchor (matches split anchor)."""
    rng = np.random.default_rng(seed)
    features_df = _generate_synthetic_feature_trajectories(seed=seed, n_samples=n_samples)
    obs_hazard, _, _, _ = _compute_observed_hazard(features_df)
    anchor = float(np.percentile(obs_hazard, 86))
    return _assign_horizon_targets(features_df, rng, anchor=anchor)


def _normalize_to_canonical_schema(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Normalize an external CSV file into the canonical schema with consistent units."""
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

    for pct_col in ('battery_soh_pct', 'battery_soc_pct', 'brake_pad_wear_pct'):
        if df[pct_col].max() <= 1.0:
            df[pct_col] = df[pct_col] * 100.0

    if df['odometer_km'].max() <= 500.0:
        trip_cum = df.groupby('asset_code')['odometer_km'].cumsum()
        df['odometer_km'] = np.clip(df['charge_cycles'] * 175.0 + trip_cum, 5000.0, 145000.0)

    if 'inverter_efficiency_pct' not in df.columns:
        df['inverter_efficiency_pct'] = np.clip(95.0 - (100.0 - df['battery_soh_pct']) * 0.3, 72.0, 97.5)

    obs_hazard, _, _, _ = _compute_observed_hazard(df)
    anchor = float(np.percentile(obs_hazard, 86))
    return _assign_horizon_targets(df, rng, anchor=anchor)


def load_or_generate_data(seed=42, nrows=None, use_external_csv=False):
    """
    Single authoritative dataset loader returning the unified longitudinal fleet dataset so
    model training, CI, clean clones, simulator, and batch defaults share the exact same support.
    """
    if use_external_csv:
        data_dir = Path(__file__).parent.parent / 'data'
        csv_files = list(data_dir.glob('*.csv')) if data_dir.exists() else []
        if csv_files:
            df = pd.read_csv(csv_files[0], nrows=nrows)
            return _normalize_to_canonical_schema(df, seed=seed)

    n_samples = min(30000, nrows) if nrows is not None else 30000
    return _generate_synthetic_data(seed=seed, n_samples=n_samples)


def load_and_three_way_split_data(raw_feature_cols, max_rows=30000, seed=42):
    """
    Split synthetic longitudinal vehicle trajectories into 3 disjoint vehicle-grouped sets
    (60% train / 20% val / 20% untouched test holdout) BEFORE computing the train-only
    hazard anchor, eliminating split/threshold leakage.
    """
    features_df = _generate_synthetic_feature_trajectories(seed=seed, n_samples=max_rows)
    groups = features_df['asset_code']

    outer_split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    train_val_idx, test_idx = next(outer_split.split(features_df, groups=groups))

    train_val_groups = groups.iloc[train_val_idx]
    inner_split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + 1)
    rel_train_idx, rel_val_idx = next(inner_split.split(features_df.iloc[train_val_idx], groups=train_val_groups))

    train_idx = train_val_idx[rel_train_idx]
    val_idx = train_val_idx[rel_val_idx]

    # Compute P86 hazard anchor strictly on training vehicles (zero val/test leakage)
    obs_hazard_all, _, _, _ = _compute_observed_hazard(features_df)
    train_anchor = float(np.percentile(obs_hazard_all[train_idx], 86))

    rng = np.random.default_rng(seed)
    full_df = _assign_horizon_targets(features_df, rng, anchor=train_anchor)

    X = full_df[raw_feature_cols]
    y_f = full_df['failure_within_48h']
    y_m = full_df['failure_mode']
    y_r = full_df['rul_hours']

    return (
        X.iloc[train_idx], X.iloc[val_idx], X.iloc[test_idx],
        y_f.iloc[train_idx], y_f.iloc[val_idx], y_f.iloc[test_idx],
        y_m.iloc[train_idx], y_m.iloc[val_idx], y_m.iloc[test_idx],
        y_r.iloc[train_idx], y_r.iloc[val_idx], y_r.iloc[test_idx],
        full_df,
        train_anchor,
    )


def load_and_split_data(raw_feature_cols, max_rows=30000, test_size=0.2, seed=42):
    """Backward-compatible 2-way split helper delegating to 3-way split (train+val vs test)."""
    (
        X_train, X_val, X_test,
        y_f_train, y_f_val, y_f_test,
        y_m_train, y_m_val, y_m_test,
        y_r_train, y_r_val, y_r_test,
        full_df,
        _,
    ) = load_and_three_way_split_data(raw_feature_cols, max_rows=max_rows, seed=seed)
    return (
        pd.concat([X_train, X_val]), X_test,
        pd.concat([y_f_train, y_f_val]), y_f_test,
        pd.concat([y_m_train, y_m_val]), y_m_test,
        pd.concat([y_r_train, y_r_val]), y_r_test,
        full_df,
    )
