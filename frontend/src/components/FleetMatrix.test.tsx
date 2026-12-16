import React from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { FleetMatrix } from './FleetMatrix';
import { Asset } from '../types/telemetry';

const sampleAssets: Asset[] = [
  {
    id: 'a-107',
    asset_code: 'EV-FLT-107',
    model_type: 'eSprinter Commercial Van',
    odometer_km: 100000,
    current_risk_score: 0.99,
    status: 'critical',
    predicted_failure_mode: 'Drivetrain',
    estimated_rul_hours: 14,
    updated_at: '2026-12-16T08:00:00Z',
  },
  {
    id: 'a-103',
    asset_code: 'EV-FLT-103',
    model_type: 'eSprinter Commercial Van',
    odometer_km: 50000,
    current_risk_score: 0.56,
    status: 'warning',
    predicted_failure_mode: 'Drivetrain',
    estimated_rul_hours: 69,
    updated_at: '2026-12-16T08:00:00Z',
  },
  {
    id: 'a-101',
    asset_code: 'EV-FLT-101',
    model_type: 'eSprinter Commercial Van',
    odometer_km: 25000,
    current_risk_score: 0.01,
    status: 'healthy',
    predicted_failure_mode: 'Nominal — No Fault',
    estimated_rul_hours: 499,
    updated_at: '2026-12-16T08:00:00Z',
  },
];

describe('FleetMatrix', () => {
  it('renders synced risk badges, 5h-rounded RUL values, and triggers asset selection', () => {
    const onSelectAsset = vi.fn();
    render(
      <FleetMatrix
        assets={sampleAssets}
        selectedAsset={sampleAssets[0]}
        onSelectAsset={onSelectAsset}
      />
    );

    expect(screen.getByText('3 ASSETS MONITORED')).toBeInTheDocument();
    expect(screen.getByText('CRITICAL (99%)')).toBeInTheDocument();
    expect(screen.getByText('WARNING (56%)')).toBeInTheDocument();
    expect(screen.getByText('HEALTHY (1%)')).toBeInTheDocument();

    expect(screen.getByText('~15 hrs')).toBeInTheDocument();
    expect(screen.getByText('~70 hrs')).toBeInTheDocument();
    expect(screen.getByText('~500 hrs')).toBeInTheDocument();
    expect(
      screen.getByText(`ODO: ${(100000).toLocaleString()} km`)
    ).toBeInTheDocument();

    fireEvent.click(screen.getByText('EV-FLT-103'));
    expect(onSelectAsset).toHaveBeenCalledWith(sampleAssets[1]);
  });
});
