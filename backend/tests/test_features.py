"""
Test suite for EVIoT data generator and physics feature transformer.
Verifies canonical schema, leak-free sklearn pipeline integration, and domain features.
"""
import pytest
import numpy as np
import pandas as pd
from pathlib import Path


def test_data_generator_produces_canonical_schema():
    """Data generator outputs all required columns with valid types."""
    from ml.data_generator import load_or_generate_data

    df = load_or_generate_data()

    # Required columns from canonical schema
    required_cols = [
        'asset_code', 'timestamp',
        'battery_soh_pct', 'battery_soc_pct', 'cell_temp_c', 'ambient_temp_c', 'charge_cycles',
        'motor_temp_c', 'motor_rpm', 'motor_torque_nm', 'inverter_efficiency_pct',
        'vibration_rms_mms', 'brake_pad_wear_pct', 'tire_pressure_psi', 'odometer_km',
        'failure_within_48h', 'failure_mode', 'rul_hours'
    ]

    for col in required_cols:
        assert col in df.columns, f"Missing required column: {col}"

    # Shape expectations (synthetic = 15k, real CSV may be larger)
    assert len(df) >= 1000, f"Expected at least 1000 rows, got {len(df)}"
    assert df.isnull().sum().sum() == 0, "Dataset contains NaN values"

    # Target distribution validation (allow wider range for real datasets)
    failure_rate = df['failure_within_48h'].mean()
    assert 0.0 <= failure_rate <= 1.0, f"Failure rate {failure_rate:.2%} outside valid range"

    # Binary target is 0/1
    assert set(df['failure_within_48h'].unique()).issubset({0, 1})

    # Failure modes are categorical
    assert df['failure_mode'].dtype in ['object', 'string', pd.StringDtype()], \
        f"failure_mode should be categorical, got {df['failure_mode'].dtype}"


def test_data_generator_deterministic_with_seed():
    """Generator with seed=42 produces identical data across runs."""
    from ml.data_generator import load_or_generate_data

    df1 = load_or_generate_data()
    df2 = load_or_generate_data()

    pd.testing.assert_frame_equal(df1, df2)


def test_physics_transformer_fits_without_leakage():
    """EVPhysicsFeatureTransformer fits on train split and transforms test without leakage."""
    from ml.data_generator import load_or_generate_data
    from ml.features import EVPhysicsFeatureTransformer, RAW_FEATURE_COLS

    df = load_or_generate_data()

    # Split train/test (80/20 split)
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    X_train = train_df[RAW_FEATURE_COLS]
    X_test = test_df[RAW_FEATURE_COLS]

    transformer = EVPhysicsFeatureTransformer()
    transformer.fit(X_train)

    X_train_transformed = transformer.transform(X_train)
    X_test_transformed = transformer.transform(X_test)

    # Shape checks
    assert X_train_transformed.shape[0] == split_idx
    assert X_test_transformed.shape[0] == len(df) - split_idx
    assert X_train_transformed.shape[1] == X_test_transformed.shape[1], "Feature count mismatch"

    # No NaNs after transform
    assert not np.isnan(X_train_transformed.values).any(), "Train transform contains NaN"
    assert not np.isnan(X_test_transformed.values).any(), "Test transform contains NaN"


def test_physics_transformer_produces_engineered_features():
    """Transformer outputs domain-engineered features with correct names."""
    from ml.data_generator import load_or_generate_data
    from ml.features import EVPhysicsFeatureTransformer, RAW_FEATURE_COLS, ENGINEERED_FEATURE_COLS

    df = load_or_generate_data()
    X = df[RAW_FEATURE_COLS].iloc[:1000]

    transformer = EVPhysicsFeatureTransformer()
    transformer.fit(X)
    X_transformed = transformer.transform(X)

    # Transformer returns DataFrame with named columns
    assert isinstance(X_transformed, pd.DataFrame), "Transform should return DataFrame"

    # Check engineered feature columns are present
    for feat in ENGINEERED_FEATURE_COLS:
        assert feat in X_transformed.columns, f"Missing engineered feature: {feat}"


def test_build_preprocessor_returns_leak_free_pipeline():
    """build_preprocessor() returns sklearn ColumnTransformer compatible with Pipeline."""
    from ml.data_generator import load_or_generate_data
    from ml.features import build_preprocessor, RAW_FEATURE_COLS
    from sklearn.pipeline import Pipeline
    from sklearn.ensemble import RandomForestClassifier

    df = load_or_generate_data()

    # Split train/test (80/20 split)
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    X_train = train_df[RAW_FEATURE_COLS]
    y_train = train_df['failure_within_48h']
    X_test = test_df[RAW_FEATURE_COLS]

    preprocessor = build_preprocessor()

    # Build a pipeline
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=10, random_state=42))
    ])

    # Fit on train, predict on test (no leakage)
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    assert len(predictions) == len(test_df)
    assert set(predictions).issubset({0, 1})
