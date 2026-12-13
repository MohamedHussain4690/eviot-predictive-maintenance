import { Asset, TelemetryLog, TelemetryInput, PredictionResponse, MaintenanceTicket, HealthStatus, UserAccount } from '../types/telemetry';

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000/api/v1';

export async function getHealth(): Promise<HealthStatus> {
  const res = await fetch(`${API_BASE_URL}/health`);
  if (!res.ok) throw new Error('Failed to fetch health status');
  return res.json();
}

export async function getAssets(): Promise<Asset[]> {
  const res = await fetch(`${API_BASE_URL}/assets`);
  if (!res.ok) throw new Error('Failed to fetch assets');
  return res.json();
}

export async function getAssetTelemetry(assetCode: string, limit = 50): Promise<TelemetryLog[]> {
  const res = await fetch(`${API_BASE_URL}/assets/${assetCode}/telemetry?limit=${limit}`);
  if (!res.ok) throw new Error(`Failed to fetch telemetry for ${assetCode}`);
  return res.json();
}

export async function predictTelemetry(payload: TelemetryInput): Promise<PredictionResponse> {
  const res = await fetch(`${API_BASE_URL}/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
  if (!res.ok) throw new Error('Failed to execute prediction');
  return res.json();
}

export async function simulateTick(assetCode?: string, forceWarning = false): Promise<{ telemetry_simulated: TelemetryInput; prediction: PredictionResponse }> {
  const params = new URLSearchParams();
  if (assetCode) params.append('asset_code', assetCode);
  if (forceWarning) params.append('force_warning', 'true');

  const res = await fetch(`${API_BASE_URL}/simulate/tick?${params.toString()}`, {
    method: 'POST'
  });
  if (!res.ok) throw new Error('Failed to simulate telemetry tick');
  return res.json();
}

export async function getUsers(): Promise<UserAccount[]> {
  const res = await fetch(`${API_BASE_URL}/users`);
  if (!res.ok) throw new Error('Failed to fetch users');
  return res.json();
}

export async function getTickets(statusFilter?: string): Promise<MaintenanceTicket[]> {
  const url = statusFilter ? `${API_BASE_URL}/tickets?status_filter=${statusFilter}` : `${API_BASE_URL}/tickets`;
  const res = await fetch(url);
  if (!res.ok) throw new Error('Failed to fetch maintenance tickets');
  return res.json();
}

export async function updateTicket(ticketId: string, payload: { status?: string; assigned_to?: string; resolution_notes?: string }): Promise<MaintenanceTicket> {
  const res = await fetch(`${API_BASE_URL}/tickets/${ticketId}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
  if (!res.ok) throw new Error('Failed to update maintenance ticket');
  return res.json();
}

export async function predictBatchCsv(file: File): Promise<{
  totalRows: number;
  criticalAlerts: number;
  avgFleetRul: number;
  highRiskAssets: Array<{
    asset_code: string;
    failure_probability: number;
    risk_tier: string;
    predicted_failure_mode: string;
    estimated_rul_hours: number;
  }>;
}> {
  const formData = new FormData();
  formData.append('file', file);
  const res = await fetch(`${API_BASE_URL}/predict/batch`, {
    method: 'POST',
    body: formData
  });
  if (!res.ok) throw new Error('Failed to process batch CSV');
  return res.json();
}
