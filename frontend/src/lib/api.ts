import {
  Asset,
  TelemetryLog,
  TelemetryInput,
  PredictionResponse,
  MaintenanceTicket,
  HealthStatus,
  UserAccount,
  BatchResults,
  BatchTelemetrySnapshot,
  PromoteBatchResponse,
  ShapDriver,
  AuthResponse,
  AuthUser,
  DriftStatus,
} from '../types/telemetry';

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000/api/v1';
const TOKEN_STORAGE_KEY = 'eviot_auth_token';

let authToken: string | null =
  typeof window !== 'undefined' ? window.sessionStorage.getItem(TOKEN_STORAGE_KEY) : null;

export class UnauthorizedError extends Error {
  constructor(message = 'Authentication required') {
    super(message);
    this.name = 'UnauthorizedError';
  }
}

export function getAuthToken(): string | null {
  return authToken;
}

export function setAuthToken(token: string | null) {
  authToken = token;
  if (typeof window !== 'undefined') {
    if (token) {
      window.sessionStorage.setItem(TOKEN_STORAGE_KEY, token);
    } else {
      window.sessionStorage.removeItem(TOKEN_STORAGE_KEY);
    }
  }
}

export function logout() {
  setAuthToken(null);
}

async function parseErrorDetail(res: Response, fallback: string): Promise<string> {
  try {
    const body = await res.json();
    if (body?.detail) return String(body.detail);
  } catch {
    // ignore JSON parse error
  }
  return fallback;
}

async function apiFetch(path: string, init: RequestInit = {}, fallbackError = 'Request failed'): Promise<Response> {
  const headers = new Headers(init.headers);
  if (authToken && !headers.has('Authorization')) {
    headers.set('Authorization', `Bearer ${authToken}`);
  }
  const res = await fetch(`${API_BASE_URL}${path}`, { ...init, headers });
  if (res.status === 401) {
    throw new UnauthorizedError(await parseErrorDetail(res, 'Session expired or invalid credentials'));
  }
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res, fallbackError));
  }
  return res;
}

export async function loginUser(email: string, password: string): Promise<AuthResponse> {
  const res = await fetch(`${API_BASE_URL}/auth/login`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password }),
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res, 'Invalid email or password'));
  const data: AuthResponse = await res.json();
  setAuthToken(data.access_token);
  return data;
}

export async function loginDemoRole(role: 'supervisor' | 'technician'): Promise<AuthResponse> {
  const res = await fetch(`${API_BASE_URL}/auth/demo-login`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ role }),
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res, 'Demo sign-in unavailable'));
  const data: AuthResponse = await res.json();
  setAuthToken(data.access_token);
  return data;
}

export async function getCurrentUser(): Promise<AuthUser> {
  const res = await apiFetch('/auth/me', {}, 'Failed to verify current session');
  return res.json();
}

export async function getHealth(): Promise<HealthStatus> {
  const res = await fetch(`${API_BASE_URL}/health`);
  if (!res.ok) throw new Error('Failed to fetch health status');
  return res.json();
}

export async function getAssets(): Promise<Asset[]> {
  const res = await apiFetch('/assets', {}, 'Failed to fetch assets');
  return res.json();
}

export async function getDriftStatus(): Promise<DriftStatus> {
  const res = await apiFetch('/monitoring/drift', {}, 'Failed to fetch drift status');
  return res.json();
}

export async function getAssetTelemetry(assetCode: string, limit = 50): Promise<TelemetryLog[]> {
  const res = await apiFetch(
    `/assets/${assetCode}/telemetry?limit=${limit}`,
    {},
    `Failed to fetch telemetry for ${assetCode}`
  );
  return res.json();
}

export async function predictTelemetry(payload: TelemetryInput): Promise<PredictionResponse> {
  const res = await apiFetch(
    '/predict',
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    },
    'Failed to execute prediction'
  );
  return res.json();
}

export async function simulateTick(
  assetCode?: string,
  forceWarning = false
): Promise<{ telemetry_simulated: TelemetryInput; prediction: PredictionResponse }> {
  const params = new URLSearchParams();
  if (assetCode) params.append('asset_code', assetCode);
  if (forceWarning) params.append('force_warning', 'true');

  const res = await apiFetch(
    `/simulate/tick?${params.toString()}`,
    { method: 'POST' },
    'Failed to simulate telemetry tick'
  );
  return res.json();
}

export async function getUsers(): Promise<UserAccount[]> {
  const res = await apiFetch('/users', {}, 'Failed to fetch users');
  return res.json();
}

export async function getTickets(statusFilter?: string): Promise<MaintenanceTicket[]> {
  const url = statusFilter ? `/tickets?status_filter=${statusFilter}` : '/tickets';
  const res = await apiFetch(url, {}, 'Failed to fetch maintenance tickets');
  return res.json();
}

export async function updateTicket(
  ticketId: string,
  payload: { status?: string; assigned_to?: string; resolution_notes?: string }
): Promise<MaintenanceTicket> {
  const res = await apiFetch(
    `/tickets/${ticketId}`,
    {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    },
    'Failed to update maintenance ticket'
  );
  return res.json();
}

export async function predictBatchCsv(file: File): Promise<BatchResults> {
  const formData = new FormData();
  formData.append('file', file);
  const res = await apiFetch(
    '/predict/batch',
    {
      method: 'POST',
      body: formData,
    },
    'Failed to process batch CSV'
  );
  return res.json();
}

export async function inspectBatchRow(
  payload: { asset_code: string } & BatchTelemetrySnapshot
): Promise<{ asset_code: string; shap_drivers: ShapDriver[] }> {
  const res = await apiFetch(
    '/predict/inspect-row',
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    },
    'Failed to compute SHAP risk drivers for vehicle'
  );
  return res.json();
}

export async function promoteBatchVehicle(payload: {
  asset_code: string;
  telemetry: BatchTelemetrySnapshot;
}): Promise<PromoteBatchResponse> {
  const res = await apiFetch(
    '/fleet/promote-batch-vehicle',
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    },
    'Failed to promote vehicle to live fleet'
  );
  return res.json();
}
