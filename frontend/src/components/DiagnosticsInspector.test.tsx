import React from 'react';
import { render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it, vi, beforeEach } from 'vitest';
import { DiagnosticsInspector } from './DiagnosticsInspector';
import { Asset } from '../types/telemetry';
import * as api from '../lib/api';

vi.mock('../lib/api', () => ({
  getAssetTelemetry: vi.fn(),
  predictTelemetry: vi.fn(),
}));

const sampleAsset: Asset = {
  id: 'asset-103',
  asset_code: 'EV-FLT-103',
  model_type: 'eSprinter Commercial Van',
  odometer_km: 50000,
  current_risk_score: 0.45,
  status: 'warning',
  predicted_failure_mode: 'Battery',
  estimated_rul_hours: 180,
  updated_at: '2026-12-14T12:00:00Z',
};

describe('DiagnosticsInspector', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('shows truthful empty state instead of fabricated SHAP drivers when no telemetry logs exist', async () => {
    vi.mocked(api.getAssetTelemetry).mockResolvedValueOnce([]);

    render(<DiagnosticsInspector selectedAsset={sampleAsset} onPredictionCompleted={vi.fn()} />);

    await waitFor(() => {
      expect(screen.getByText(/Awaiting live telemetry/i)).toBeInTheDocument();
    });
    expect(screen.queryByText(/Decreases failure risk/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Increases failure risk/i)).not.toBeInTheDocument();
  });

  it('renders persisted TreeExplainer SHAP drivers with accurate direction labels', async () => {
    vi.mocked(api.getAssetTelemetry).mockResolvedValueOnce([
      {
        id: 'log-1',
        battery_soh_pct: 74,
        cell_temp_c: 55,
        motor_temp_c: 72,
        vibration_rms_mms: 4.4,
        motor_torque_nm: 230,
        failure_prob: 0.45,
        shap_drivers: [
          { feature: 'cell_temp_c', value: 55, impact: 0.412, direction: 'increases_risk' },
          { feature: 'battery_soh_pct', value: 74, impact: 0.215, direction: 'decreases_risk' },
        ],
        recorded_at: '2026-12-14T12:00:00Z',
      },
    ]);

    render(<DiagnosticsInspector selectedAsset={sampleAsset} onPredictionCompleted={vi.fn()} />);

    await waitFor(() => {
      expect(screen.getByText('cell_temp_c')).toBeInTheDocument();
    });
    expect(screen.getByText('+0.412')).toBeInTheDocument();
    expect(screen.getByText('-0.215')).toBeInTheDocument();
    expect(screen.getByText(/Increases failure risk/i)).toBeInTheDocument();
    expect(screen.getByText(/Decreases failure risk/i)).toBeInTheDocument();
  });
});
