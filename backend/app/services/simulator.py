"""
Stateful EV fleet telemetry simulator generating continuous per-vehicle sensor trajectories,
monotonic lifetime odometer progression, and deterministic warning/critical fault injection.
"""
import random
from app.schemas.telemetry import TelemetryInput


def _cycles_for_odometer(odometer_km: float, ratio: float = 6.5) -> int:
    """Derive lifetime charge cycles proportional to odometer within the training envelope (5.0-9.5/1k km)."""
    clamped_ratio = min(9.5, max(5.0, ratio))
    return max(40, int(round((max(5000.0, odometer_km) / 1000.0) * clamped_ratio)))


def _soh_for_cycles(cycles: int, soh_offset: float = 0.0) -> float:
    """Derive physically consistent battery SoH (%) from charge cycles using the unified curve."""
    return round(min(100.0, max(42.0, 98.5 - cycles * 0.024 + soh_offset)), 2)


def build_seed_snapshots(idx: int, asset_code: str, odometer_km: float) -> list[TelemetryInput]:
    """Canonical initial 3-step telemetry snapshots (-40m, -20m, now) shared by DB seeding and simulator."""
    if asset_code == "EV-FLT-107":
        cycles_now = _cycles_for_odometer(odometer_km, 7.5)
        soh_now = _soh_for_cycles(cycles_now, soh_offset=-16.0)
        snapshots = [
            (min(100.0, soh_now + 2.0), 32.0, 58.0, 26.0, cycles_now - 4, 76.0, 4400.0, 250.0, 82.0, 6.4, 80.0, 29.0),
            (min(100.0, soh_now + 1.0), 28.0, 63.0, 28.0, cycles_now - 2, 81.0, 4700.0, 270.0, 81.0, 7.2, 84.0, 28.5),
            (soh_now, 24.0, 68.0, 29.0, cycles_now, 84.0, 4900.0, 290.0, 80.0, 8.1, 88.0, 28.0),
        ]
    elif asset_code == "EV-FLT-103":
        cycles_now = _cycles_for_odometer(odometer_km, 8.4)
        soh_now = _soh_for_cycles(cycles_now, soh_offset=-2.0)
        snapshots = [
            (min(100.0, soh_now + 0.6), 45.0, 44.0, 19.5, cycles_now - 4, 70.0, 4200.0, 285.0, 92.2, 7.6, 76.0, 33.4),
            (min(100.0, soh_now + 0.3), 35.0, 45.5, 19.8, cycles_now - 2, 72.0, 4325.0, 296.0, 91.8, 7.9, 78.0, 33.2),
            (soh_now, 25.0, 47.0, 20.0, cycles_now, 74.0, 4450.0, 308.0, 91.5, 8.2, 80.0, 33.0),
        ]
    else:
        ratio = 5.5 + (idx % 3) * 1.1
        cycles = _cycles_for_odometer(odometer_km, ratio)
        soh_base = _soh_for_cycles(cycles, soh_offset=2.0)
        temp_base = 29.0 + (idx % 3) * 3.5
        vib_base = 1.2 + (idx % 3) * 0.45
        wear_base = 16.0 + (idx % 3) * 9.0
        snapshots = [
            (min(100.0, soh_base + 0.4), 84.0, temp_base - 1.5, 22.0, cycles - 2, 44.0 + idx * 2, 2200.0, 125.0, 95.0, vib_base, wear_base, 33.5),
            (min(100.0, soh_base + 0.2), 79.0, temp_base - 0.5, 23.0, cycles - 1, 46.0 + idx * 2, 2400.0, 135.0, 94.5, vib_base + 0.1, wear_base + 0.3, 33.2),
            (soh_base, 74.0, temp_base, 24.0, cycles, 48.0 + idx * 2, 2500.0, 145.0, 94.0, vib_base + 0.2, wear_base + 0.6, 33.0),
        ]

    inputs: list[TelemetryInput] = []
    for step_idx, s in enumerate(snapshots):
        inputs.append(
            TelemetryInput(
                asset_code=asset_code,
                battery_soh_pct=s[0],
                battery_soc_pct=s[1],
                cell_temp_c=s[2],
                ambient_temp_c=s[3],
                charge_cycles=int(s[4]),
                motor_temp_c=s[5],
                motor_rpm=s[6],
                motor_torque_nm=s[7],
                inverter_efficiency_pct=s[8],
                vibration_rms_mms=s[9],
                brake_pad_wear_pct=s[10],
                tire_pressure_psi=s[11],
                odometer_km=round(odometer_km - (2 - step_idx) * 4.5, 1),
            )
        )
    return inputs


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
            self._vehicle_states[code] = self._build_initial_state(idx, code)

    def _build_initial_state(self, idx: int, asset_code: str | None = None) -> dict:
        """Create baseline vehicle state aligned with canonical seeded fleet snapshots."""
        code = asset_code or f"EV-FLT-{101 + idx}"
        odo = self._odometers.get(code, float(25000 + idx * 12500))
        latest = build_seed_snapshots(idx, code, odo)[-1]
        return self._state_from_telemetry(latest)

    def _state_from_telemetry(self, t: TelemetryInput) -> dict:
        """Convert a telemetry reading into simulator physical state so live ticks stay continuous."""
        wear_factor = max(0.0, (82.0 - t.battery_soh_pct) / 25.0) + max(0.0, (t.brake_pad_wear_pct - 55.0) / 40.0)
        inferred_base_vib = max(0.5, min(6.0, t.vibration_rms_mms - wear_factor * 1.8 - 0.4))
        return {
            "battery_soh_pct": float(t.battery_soh_pct),
            "battery_soc_pct": float(t.battery_soc_pct),
            "ambient_temp_c": float(t.ambient_temp_c),
            "charge_cycles": int(t.charge_cycles),
            "brake_pad_wear_pct": float(t.brake_pad_wear_pct),
            "base_vibration_mms": float(round(inferred_base_vib, 2)),
            "tire_pressure_psi": float(t.tire_pressure_psi),
            "stress_streak": 0,
        }

    def sync_vehicle_from_telemetry(self, telemetry: TelemetryInput) -> None:
        """Synchronize simulator state and odometer with external/DB telemetry updates."""
        code = telemetry.asset_code
        existing_odo = self._odometers.get(code, 0.0)
        if telemetry.odometer_km > 0:
            self._odometers[code] = max(existing_odo, float(telemetry.odometer_km))
        self._vehicle_states[code] = self._state_from_telemetry(telemetry)

    def reset_vehicle_state(self, asset_code: str, odometer_km: float | None = None):
        """Reset per-vehicle simulator state to nominal odometer-coupled post-repair baseline."""
        if odometer_km is not None and odometer_km > 0:
            self._odometers[asset_code] = float(odometer_km)
        odo = self._odometers.get(asset_code, 35000.0)
        cycles = _cycles_for_odometer(odo, 6.0)
        soh = _soh_for_cycles(cycles, soh_offset=2.0)
        self._vehicle_states[asset_code] = {
            "battery_soh_pct": soh,
            "battery_soc_pct": 82.0,
            "ambient_temp_c": 22.0,
            "charge_cycles": cycles,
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
            # Guarantee multi-subsystem degradation coupled cleanly to odometer & cycle curve
            max_cycles = _cycles_for_odometer(odometer, 9.0)
            min_cycles = _cycles_for_odometer(odometer, 7.5)
            state["charge_cycles"] = min(max_cycles, max(state["charge_cycles"], min_cycles))
            soh = _soh_for_cycles(state["charge_cycles"], soh_offset=random.uniform(-15.0, -9.0))
            state["battery_soh_pct"] = soh
            state["brake_pad_wear_pct"] = random.uniform(78.0, 92.0)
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
