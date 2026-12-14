"""
Live fleet telemetry simulator generating realistic sensor readings and degradation bursts for EV assets.
"""
import random
import numpy as np
from app.schemas.telemetry import TelemetryInput
from ml.data_generator import load_or_generate_data


class TelemetrySimulator:
    """Generates live telemetry ticks across fleet assets."""

    def __init__(self):
        self.asset_codes = [f"EV-FLT-{i}" for i in range(101, 109)]
        self._odometers = {
            f"EV-FLT-{i}": float(25000 + (i - 101) * 12500)
            for i in range(101, 109)
        }
        # Lazy-load a bounded telemetry pool on first tick to avoid slow startup/imports
        self._df_pool = None
        self._pool_loaded = False

    def _ensure_pool(self):
        """Lazily load a capped 2,000-row sample pool from CSV or synthetic generator."""
        if self._pool_loaded:
            return
        self._pool_loaded = True
        try:
            self._df_pool = load_or_generate_data(nrows=2000)
        except Exception:
            self._df_pool = None

    def pick_asset_code(self) -> str:
        """Select a fleet asset code for simulation."""
        return random.choice(self.asset_codes)

    def generate_tick(
        self,
        asset_code: str = None,
        force_warning: bool = False,
        current_odometer_km: float | None = None
    ) -> TelemetryInput:
        """Generate a single realistic telemetry payload for an asset while advancing lifetime odometer."""
        self._ensure_pool()
        if asset_code is None:
            asset_code = self.pick_asset_code()

        base_odometer = (
            float(current_odometer_km)
            if current_odometer_km is not None and current_odometer_km > 0
            else self._odometers.get(asset_code, 35000.0)
        )
        trip_delta_km = random.uniform(0.5, 12.0)
        odometer = round(base_odometer + trip_delta_km, 2)
        self._odometers[asset_code] = odometer

        if self._df_pool is not None and not self._df_pool.empty:
            # Sample a random row from the dataset
            row = self._df_pool.sample(1).iloc[0]

            soh = float(row['battery_soh_pct'])
            soc = float(row['battery_soc_pct'])
            cell_temp = float(row['cell_temp_c'])
            ambient_temp = float(row['ambient_temp_c'])
            cycles = int(row['charge_cycles'])
            motor_temp = float(row['motor_temp_c'])
            rpm = float(row['motor_rpm'])
            torque = float(row['motor_torque_nm'])
            efficiency = float(row['inverter_efficiency_pct'])
            vibration = float(row['vibration_rms_mms'])
            brake_wear = float(row['brake_pad_wear_pct'])
            tire_press = float(row['tire_pressure_psi'])

            if force_warning:
                # Inject degradation spikes
                cell_temp = random.uniform(62.0, 78.0)
                vibration = random.uniform(6.5, 9.5)
                brake_wear = random.uniform(80.0, 95.0)
                soh = random.uniform(60.0, 72.0)
        else:
            # Fallback random generator
            soh = random.uniform(70.0, 98.0) if not force_warning else random.uniform(55.0, 68.0)
            soc = random.uniform(20.0, 95.0)
            cell_temp = random.uniform(25.0, 48.0) if not force_warning else random.uniform(60.0, 75.0)
            ambient_temp = random.uniform(15.0, 35.0)
            cycles = random.randint(100, 900)
            motor_temp = random.uniform(35.0, 65.0) if not force_warning else random.uniform(75.0, 95.0)
            rpm = random.uniform(1000.0, 5500.0)
            torque = random.uniform(80.0, 280.0)
            efficiency = random.uniform(85.0, 96.0)
            vibration = random.uniform(1.2, 3.8) if not force_warning else random.uniform(6.0, 9.0)
            brake_wear = random.uniform(20.0, 65.0) if not force_warning else random.uniform(80.0, 95.0)
            tire_press = random.uniform(30.0, 35.0)

        return TelemetryInput(
            asset_code=asset_code,
            battery_soh_pct=round(soh, 2),
            battery_soc_pct=round(soc, 2),
            cell_temp_c=round(cell_temp, 2),
            ambient_temp_c=round(ambient_temp, 2),
            charge_cycles=cycles,
            motor_temp_c=round(motor_temp, 2),
            motor_rpm=round(rpm, 2),
            motor_torque_nm=round(torque, 2),
            inverter_efficiency_pct=round(efficiency, 2),
            vibration_rms_mms=round(vibration, 2),
            brake_pad_wear_pct=round(brake_wear, 2),
            tire_pressure_psi=round(tire_press, 2),
            odometer_km=round(odometer, 2)
        )


simulator = TelemetrySimulator()
