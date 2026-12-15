export interface Asset {
  id: string;
  asset_code: string;
  model_type: string;
  odometer_km: number;
  current_risk_score: number;
  status: 'healthy' | 'warning' | 'critical';
  predicted_failure_mode?: string;
  estimated_rul_hours: number;
  updated_at: string | null;
}

export interface TelemetryLog {
  id: string;
  battery_soh_pct: number;
  cell_temp_c: number;
  motor_temp_c: number;
  vibration_rms_mms: number;
  motor_torque_nm: number;
  failure_prob: number;
  shap_drivers: Array<{
    feature: string;
    value: number;
    impact: number;
    direction: 'increases_risk' | 'decreases_risk';
  }> | null;
  recorded_at: string | null;
}

export interface TelemetryInput {
  asset_code: string;
  battery_soh_pct: number;
  battery_soc_pct: number;
  cell_temp_c: number;
  ambient_temp_c: number;
  charge_cycles: number;
  motor_temp_c: number;
  motor_rpm: number;
  motor_torque_nm: number;
  inverter_efficiency_pct: number;
  vibration_rms_mms: number;
  brake_pad_wear_pct: number;
  tire_pressure_psi: number;
  odometer_km: number;
}

export interface ShapDriver {
  feature: string;
  value: number;
  impact: number;
  direction: 'increases_risk' | 'decreases_risk';
}

export interface PredictionResponse {
  asset_code: string;
  failure_probability: number;
  risk_tier: 'HEALTHY' | 'WARNING' | 'CRITICAL';
  predicted_failure_mode: string;
  estimated_rul_hours: number;
  top_shap_drivers: ShapDriver[];
  auto_ticket_created: boolean;
  inference_ms: number;
}

export interface RemediationPlan {
  title: string;
  estimated_service_mins: number;
  required_parts: string[];
  steps: string[];
}

export interface MaintenanceTicket {
  id: string;
  asset_id: string;
  asset_code: string | null;
  severity: 'P1' | 'P2' | 'P3';
  predicted_failure_mode: string;
  shap_summary: string | null;
  assigned_to: string | null;
  status: 'open' | 'in_progress' | 'resolved';
  resolution_notes: string | null;
  remediation_plan?: RemediationPlan | null;
  created_at: string;
}

export interface UserAccount {
  id: string;
  email: string;
  role: 'supervisor' | 'technician' | string;
}

export interface BatchTelemetrySnapshot {
  battery_soh_pct: number;
  battery_soc_pct: number;
  cell_temp_c: number;
  ambient_temp_c?: number;
  motor_temp_c: number;
  motor_torque_nm?: number;
  motor_rpm?: number;
  inverter_efficiency_pct?: number;
  vibration_rms_mms: number;
  brake_pad_wear_pct: number;
  charge_cycles?: number;
  tire_pressure_psi?: number;
  odometer_km: number;
}

export interface PromoteBatchResponse {
  asset: Asset;
  ticket_created: boolean;
  ticket: MaintenanceTicket | null;
}

export interface BatchPredictionItem {
  row_index: number;
  asset_code: string;
  failure_probability: number;
  risk_tier: 'CRITICAL' | 'WARNING' | 'HEALTHY';
  predicted_failure_mode: string;
  estimated_rul_hours: number;
  telemetry: BatchTelemetrySnapshot;
  shap_drivers: ShapDriver[];
}

export interface BatchResults {
  total_rows: number;
  critical_count: number;
  warning_count: number;
  healthy_count: number;
  avg_rul_hours: number;
  imputed_columns?: string[];
  vehicles: BatchPredictionItem[];
}

export interface AuthUser {
  id: string;
  email: string;
  role: 'supervisor' | 'technician' | string;
}

export interface AuthResponse {
  access_token: string;
  token_type: string;
  user: AuthUser;
}

export interface HealthStatus {
  status: string;
  model_loaded: boolean;
  demo_auth_enabled?: boolean;
  metrics: {
    pr_auc?: number;
    roc_auc?: number;
    f1_score?: number;
    rul_mae?: number;
  };
}

export interface DriftStatus {
  status: 'nominal' | 'drifted' | string;
  evaluated_logs: number;
  evaluated_assets: number;
  max_abs_z_shift: number;
  out_of_envelope_rate: number;
}
