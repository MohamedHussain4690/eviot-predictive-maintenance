import { describe, expect, it } from 'vitest';
import {
  formatFailureMode,
  formatRulHours,
  formatShapSummaryChips,
  getFailureModeBadgeStyle,
  getRiskTier,
  getRulColorClass,
} from './risk';

describe('risk domain helpers', () => {
  it('classifies continuous risk scores consistently across thresholds', () => {
    expect(getRiskTier(0.85)).toBe('CRITICAL');
    expect(getRiskTier(0.70)).toBe('CRITICAL');
    expect(getRiskTier(0.69)).toBe('WARNING');
    expect(getRiskTier(0.40)).toBe('WARNING');
    expect(getRiskTier(0.39)).toBe('HEALTHY');
  });

  it('colors RUL semantically on dark and light surfaces', () => {
    expect(getRulColorClass('CRITICAL', 100, 'dark')).toBe('text-red-400');
    expect(getRulColorClass('HEALTHY', 40, 'light')).toBe('text-[#DC2626]');
    expect(getRulColorClass('WARNING', 180, 'dark')).toBe('text-amber-400');
    expect(getRulColorClass('HEALTHY', 250, 'light')).toBe('text-[#059669]');
  });

  it('formats failure modes and prevents Healthy label on non-healthy tiers', () => {
    expect(formatFailureMode('Thermal', 'HEALTHY')).toBe('Nominal — No Fault');
    expect(formatFailureMode('Healthy', 'CRITICAL')).toBe('Subsystem Anomaly');
    expect(formatFailureMode('Battery', 'WARNING')).toBe('Battery');
    expect(getFailureModeBadgeStyle('Thermal')).toContain('text-red-700');
    expect(getFailureModeBadgeStyle('Nominal — No Fault')).toContain('text-emerald-700');
  });

  it('formats SHAP summary chips cleanly with directional arrows', () => {
    const chips = formatShapSummaryChips(
      'cell_temp_c=68.5 (increases_risk); battery_soh_pct=92.0 (decreases_risk)'
    );
    expect(chips).toHaveLength(2);
    expect(chips[0]).toEqual({ label: '▲ Cell Temp (68.5°C)', isRisky: true });
    expect(chips[1]).toEqual({ label: '▼ Battery SoH (92.0%)', isRisky: false });
  });

  it('rounds RUL hours cleanly to nearest 5h increment', () => {
    expect(formatRulHours(9.2)).toBe(10);
    expect(formatRulHours(69.2)).toBe(70);
    expect(formatRulHours(-4)).toBe(0);
  });
});
