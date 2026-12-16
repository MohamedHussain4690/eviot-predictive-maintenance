import React from 'react';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it, vi, beforeEach } from 'vitest';
import { BatchUploadDrawer } from './BatchUploadDrawer';
import * as api from '../lib/api';

vi.mock('../lib/api', () => ({
  predictBatchCsv: vi.fn(),
  inspectBatchRow: vi.fn(),
  promoteBatchVehicle: vi.fn(),
}));

describe('BatchUploadDrawer', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('displays summary KPIs, imputation notice, and expands diagnostic card strictly on vehicle selection', async () => {
    vi.mocked(api.predictBatchCsv).mockResolvedValueOnce({
      total_rows: 2,
      critical_count: 1,
      warning_count: 0,
      healthy_count: 1,
      avg_rul_hours: 268,
      imputed_columns: ['brake_pad_wear_pct', 'odometer_km'],
      vehicles: [
        {
          row_index: 1,
          asset_code: 'EXT-FLT-901',
          failure_probability: 0.96,
          risk_tier: 'CRITICAL',
          predicted_failure_mode: 'Battery',
          estimated_rul_hours: 14,
          telemetry: {
            battery_soh_pct: 58,
            battery_soc_pct: 22,
            cell_temp_c: 69,
            motor_temp_c: 84,
            vibration_rms_mms: 7.8,
            brake_pad_wear_pct: 22,
            odometer_km: 45000,
          },
          shap_drivers: [
            { feature: 'battery_soh_pct', value: 58, impact: 5.1, direction: 'increases_risk' },
          ],
        },
        {
          row_index: 2,
          asset_code: 'EXT-FLT-902',
          failure_probability: 0.02,
          risk_tier: 'HEALTHY',
          predicted_failure_mode: 'Nominal — No Fault',
          estimated_rul_hours: 522,
          telemetry: {
            battery_soh_pct: 95,
            battery_soc_pct: 88,
            cell_temp_c: 29,
            motor_temp_c: 42,
            vibration_rms_mms: 1.4,
            brake_pad_wear_pct: 22,
            odometer_km: 45000,
          },
          shap_drivers: [],
        },
      ],
    });

    render(<BatchUploadDrawer isOpen={true} onClose={vi.fn()} onVehiclePromoted={vi.fn()} />);

    fireEvent.click(screen.getByRole('button', { name: /LOAD SAMPLE FLEET CSV/i }));

    await waitFor(() => {
      expect(screen.getByText(/Missing columns defaulted to nominal fleet baseline/i)).toBeInTheDocument();
    });

    // Neither vehicle expanded into a card before selection
    expect(screen.queryByText('Top 4 SHAP Risk Drivers')).not.toBeInTheDocument();
    expect(screen.getByText(/Select one or more vehicles from the dropdown above/i)).toBeInTheDocument();

    // Browse & select EXT-FLT-901
    fireEvent.click(screen.getByRole('button', { name: /Toggle vehicle selector dropdown/i }));
    fireEvent.click(screen.getByRole('button', { name: /EXT-FLT-901/i }));

    await waitFor(() => {
      expect(screen.getByText('Top 4 SHAP Risk Drivers')).toBeInTheDocument();
    });
    expect(screen.getByRole('button', { name: /Add to Fleet & Dispatch Ticket/i })).toBeInTheDocument();
    expect(screen.getAllByText('(est.)').length).toBeGreaterThanOrEqual(2);
  });

  it('rejects non-CSV files and files larger than 50MB client-side without uploading', () => {
    const { container } = render(
      <BatchUploadDrawer isOpen={true} onClose={vi.fn()} onVehiclePromoted={vi.fn()} />
    );
    const input = container.querySelector('input[type="file"]') as HTMLInputElement;
    expect(input).not.toBeNull();

    const badFile = new File(['hello'], 'telemetry.json', { type: 'application/json' });
    fireEvent.change(input, { target: { files: [badFile] } });
    expect(screen.getByText('Please select a .csv file only.')).toBeInTheDocument();
    expect(api.predictBatchCsv).not.toHaveBeenCalled();

    const hugeCsv = new File(['a'], 'huge_fleet.csv', { type: 'text/csv' });
    Object.defineProperty(hugeCsv, 'size', { value: 51 * 1024 * 1024 });
    fireEvent.change(input, { target: { files: [hugeCsv] } });
    expect(screen.getByText('CSV file exceeds the maximum 50MB upload limit.')).toBeInTheDocument();
    expect(api.predictBatchCsv).not.toHaveBeenCalled();
  });
});
