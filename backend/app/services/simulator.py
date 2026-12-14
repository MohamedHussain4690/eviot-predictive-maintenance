"""
Stateful EV fleet telemetry simulator generating continuous per-vehicle sensor trajectories,
monotonic lifetime odometer progression, and deterministic warning/critical fault injection.
"""
import random
from app.schemas.telemetry import TelemetryInput


class TelemetrySimulator:
    """Maintains per-vehicle physical state across consecutive simulation ticks."""

    def __init__(self):
        self.asset_codes = [f"EV-FLT-{i}" for i in range(101, 109)]
        self._odometers = {
            f"EV-FLT-{i}": float(25000 + (i - 101) * 12500)
            for i in range(101, 109)
        }
        self._vehicle_states: dict[str, dict] = {}
        for idx, code in enumerate(self.asset_codes):
            self._vehicle_states[code] = self._build_initial_state(idx)

    def _build_initial_state(self, idx: int) -> dict:
        """Create realistic baseline vehicle state spanning healthy to aging units."""
        # Seed varied initial wear across vehicles (some healthy, some moderately aged)
        tier = idx % 3
        soh = 95.0 - tier * 7.5
        cycles = 120 + idx * 55
        brake_wear = 18.0 + tier * 20.0
        return {
            "battery_soh_pct": soh,
            "battery_soc_pct": 80.0 - tier * 12.0,
            "ambient_temp_c": 22.0 + (idx % 4) * 3.0,
            "charge_cycles": cycles,
            "brake_pad_wear_pct": brake_wear,
            "base_vibration_mms": 1.1 + tier * 0.65,
            "tire_pressure_psi": 34.0 - tier * 1.0,
            "stress_streak": 0,
        }

    def reset_vehicle_state(self, asset_code: str, odometer_km: float | None = None):
        """Reset per-vehicle simulator state to nominal post-repair baseline."""
        if odometer_km is not None and odometer_km > 0:
            self._odometers[asset_code] = float(odometer_km)
        self._vehicle_states[asset_code] = {
            "battery_soh_pct": 92.5,
            "battery_soc_pct": 82.0,
            "ambient_temp_c": 22.0,
            "charge_cycles": 180,
            "brake_pad_wear_pct": 15.0,
            "base_vibration_mms": 1.2,
            "tire_pressure_psi": 35.0,
            "stress_streak": 0,
        }

    def pick_asset_code(self) -> str:
        """Select a fleet asset code for simulation."""
        return random.choice(self.asset_codes)

    def generate_tick(
        self,
        asset_code: str = None,
        force_warning: bool = False,
        current_odometer_km: float | None = None,
    ) -> TelemetryInput:
        """Advance a vehicle's continuous telemetry state by 1 trip interval."""
        if asset_code is None:
            asset_code = self.pick_asset_code()

        if asset_code not in self._vehicle_states:
            self._vehicle_states[asset_code] = self._build_initial_state(len(self._vehicle_states))

        state = self._vehicle_states[asset_code]
        base_odometer = (
            float(current_odometer_km)
            if current_odometer_km is not None and current_odometer_km > 0
            else self._odometers.get(asset_code, 35000.0)
        )
        trip_delta_km = random.uniform(1.5, 12.0)
        odometer = round(base_odometer + trip_delta_km, 2)
        self._odometers[asset_code] = odometer

        # Advance SoC and charge cycles smoothly
        state["battery_soc_pct"] -= trip_delta_km * 0.45
        if state["battery_soc_pct"] < 20.0:
            state["battery_soc_pct"] = random.uniform(82.0, 95.0)
            state["charge_cycles"] += 1

        # Smooth cumulative wear drift (or deterministic stress escalation when forced)
        state["ambient_temp_c"] = min(40.0, max(-5.0, state["ambient_temp_c"] + random.uniform(-1.5, 1.5)))
        load_factor = random.uniform(0.30, 0.85)

        if force_warning:
            # Guarantee multi-subsystem degradation across battery, thermal, and mechanical channels
            soh = random.uniform(58.0, 68.0)
            state["battery_soh_pct"] = soh
            state["brake_pad_wear_pct"] = random.uniform(78.0, 92.0)
            state["charge_cycles"] = max(state["charge_cycles"], random.randint(680, 900))
            cell_temp = random.uniform(62.0, 76.0)
            motor_temp = random.uniform(78.0, 94.0)
            rpm = random.uniform(4400.0, 5800.0)
            torque = random.uniform(250.0, 330.0)
            vibration = random.uniform(6.2, 9.2)
            tire_press = random.uniform(27.0, 29.5)
        else:
            # Gradual organic wear + smooth sensor dynamics
            state["battery_soh_pct"] = max(55.0, state["battery_soh_pct"] - random.uniform(0.02, 0.12))
            state["brake_pad_wear_pct"] = min(96.0, state["brake_pad_wear_pct"] + random.uniform(0.05, 0.25))
            soh = state["battery_soh_pct"]

            # Moderate occasional thermal/vibration burst when vehicle health degrades below 80%
            wear_factor = max(0.0, (82.0 - soh) / 25.0) + max(0.0, (state["brake_pad_wear_pct"] - 55.0) / 40.0)
            rpm = 1400.0 + load_factor * 3800.0 + random.uniform(-150.0, 150.0)
            torque = 75.0 + load_factor * 210.0 + random.uniform(-12.0, 12.0)
            cell_temp = (
                state["ambient_temp_c"]
                + 8.0
                + load_factor * 15.0
                + wear_factor * 14.0
                + random.uniform(-1.5, 2.0)
            )
            motor_temp = (
                state["ambient_temp_c"]
                + 18.0
                + load_factor * 26.0
                + wear_factor * 12.0
                + random.uniform(-2.0, 2.5)
            )
            vibration = min(
                9.5,
                max(
                    0.5,
                    state["base_vibration_mms"]
                    + load_factor * 1.1
                    + wear_factor * 2.2
                    + random.uniform(-0.2, 0.35),
                ),
            )
            tire_press = state["tire_pressure_psi"] + random.uniform(-0.4, 0.4)

        efficiency = max(72.0, min(97.5, 95.0 - (100.0 - soh) * 0.3 + random.uniform(-0.4, 0.4)))

        return TelemetryInput(
            asset_code=asset_code,
            battery_soh_pct=round(soh, 2),
            battery_soc_pct=round(state["battery_soc_pct"], 2),
            cell_temp_c=round(cell_temp, 2),
            ambient_temp_c=round(state["ambient_temp_c"], 2),
            charge_cycles=int(state["charge_cycles"]),
            motor_temp_c=round(motor_temp, 2),
            motor_rpm=round(rpm, 2),
            motor_torque_nm=round(torque, 2),
            inverter_efficiency_pct=round(efficiency, 2),
            vibration_rms_mms=round(vibration, 2),
            brake_pad_wear_pct=round(state["brake_pad_wear_pct"], 2),
            tire_pressure_psi=round(tire_press, 2),
            odometer_km=round(odometer, 2),
        )


simulator = TelemetrySimulator()
