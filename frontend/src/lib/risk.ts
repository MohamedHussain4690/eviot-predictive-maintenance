export type RiskTier = 'CRITICAL' | 'WARNING' | 'HEALTHY';

export function getRiskTier(score: number): RiskTier {
  if (score >= 0.70) return 'CRITICAL';
  if (score >= 0.40) return 'WARNING';
  return 'HEALTHY';
}

export function getRulColorClass(
  riskTier: RiskTier,
  rulHours: number,
  surface: 'dark' | 'light' = 'dark'
): string {
  if (riskTier === 'CRITICAL' || rulHours < 50) {
    return surface === 'light' ? 'text-[#DC2626]' : 'text-red-400';
  }
  if (riskTier === 'WARNING' || rulHours < 150) {
    return surface === 'light' ? 'text-[#D97706]' : 'text-amber-400';
  }
  return surface === 'light' ? 'text-[#059669]' : 'text-emerald-400';
}

export function formatFailureMode(mode: string | null | undefined, riskTier: RiskTier): string {
  if (riskTier === 'HEALTHY') {
    return 'Nominal — No Fault';
  }
  if (!mode || mode === 'Healthy' || mode === 'Nominal — No Fault') {
    return 'Subsystem Anomaly';
  }
  return mode;
}

export function getFailureModeBadgeStyle(mode: string | null | undefined): string {
  const normalized = (mode || '').toLowerCase();
  if (normalized.includes('battery')) {
    return 'text-amber-700 bg-amber-50 border-amber-200';
  }
  if (normalized.includes('thermal')) {
    return 'text-red-700 bg-red-50 border-red-200';
  }
  if (normalized.includes('drivetrain')) {
    return 'text-blue-700 bg-blue-50 border-blue-200';
  }
  if (normalized.includes('brake') || normalized.includes('mechanical')) {
    return 'text-zinc-700 bg-zinc-100 border-zinc-200';
  }
  if (normalized.includes('healthy') || normalized.includes('nominal')) {
    return 'text-emerald-700 bg-emerald-50 border-emerald-200';
  }
  return 'text-zinc-700 bg-zinc-100 border-zinc-200';
}

export function getFailureModeDarkTextClass(mode: string | null | undefined): string {
  const normalized = (mode || '').toLowerCase();
  if (normalized.includes('battery')) return 'text-amber-400';
  if (normalized.includes('thermal')) return 'text-red-400';
  if (normalized.includes('drivetrain')) return 'text-blue-400';
  if (normalized.includes('healthy') || normalized.includes('nominal')) return 'text-emerald-400';
  return 'text-white';
}

const FEATURE_META: Record<string, { label: string; unit?: string }> = {
  battery_soh_pct: { label: 'Battery SoH', unit: '%' },
  battery_soc_pct: { label: 'Battery SoC', unit: '%' },
  cell_temp_c: { label: 'Cell Temp', unit: '°C' },
  ambient_temp_c: { label: 'Ambient Temp', unit: '°C' },
  charge_cycles: { label: 'Charge Cycles' },
  motor_temp_c: { label: 'Motor Temp', unit: '°C' },
  motor_rpm: { label: 'Motor RPM' },
  motor_torque_nm: { label: 'Motor Torque', unit: 'Nm' },
  inverter_efficiency_pct: { label: 'Inverter Eff', unit: '%' },
  vibration_rms_mms: { label: 'Vibration', unit: 'mm/s' },
  brake_pad_wear_pct: { label: 'Brake Wear', unit: '%' },
  tire_pressure_psi: { label: 'Tire Press', unit: 'psi' },
  odometer_km: { label: 'Odometer', unit: 'km' },
  thermal_delta_c: { label: 'Cell Temp Delta', unit: '°C' },
  cycle_soh_degradation_ratio: { label: 'Cycle/SoH Ratio' },
  mechanical_power_kw: { label: 'Mech Power', unit: 'kW' },
  torque_rpm_stress_index: { label: 'Torque Stress' },
  wear_velocity_per_1k_km: { label: 'Wear Rate' },
  vibration_zscore: { label: 'Vibration Z', unit: 'σ' },
};

export interface FormattedShapChip {
  label: string;
  isRisky: boolean;
}

export function formatShapSummaryChips(summary: string | null | undefined, maxItems = 2): FormattedShapChip[] {
  if (!summary) return [];
  const parts = summary.split(';').map(s => s.trim()).filter(Boolean);
  const chips: FormattedShapChip[] = [];

  for (const part of parts.slice(0, maxItems)) {
    const isRisky = part.includes('increases_risk');
    const clean = part.replace(/\s*\((increases_risk|decreases_risk)\)\s*$/, '').trim();
    const [rawFeat, rawVal] = clean.split('=').map(s => s.trim());
    const meta = FEATURE_META[rawFeat] || { label: rawFeat.replace(/_/g, ' ') };

    let valueText = '';
    if (rawVal !== undefined && rawVal !== '') {
      const num = Number(rawVal);
      if (!Number.isNaN(num)) {
        const formattedNum = rawFeat === 'thermal_delta_c' && num > 0 ? `+${num.toFixed(1)}` : num.toFixed(1);
        valueText = ` (${formattedNum}${meta.unit || ''})`;
      }
    }

    chips.push({
      label: `${isRisky ? '▲' : '▼'} ${meta.label}${valueText}`,
      isRisky,
    });
  }

  return chips;
}

/** Held-out RUL MAE (~27 hrs on untouched test holdout) for prediction intervals. */
export const RUL_MAE_HOURS = 27;

/** Round predicted RUL hours to nearest 5h increment to avoid false sub-hour precision. */
export function formatRulHours(hours: number): number {
  return Math.max(0, Math.round(hours / 5) * 5);
}
