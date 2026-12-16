import React, { useState, useEffect, useRef } from 'react';
import { Asset, TelemetryLog, PredictionResponse, ShapDriver, TelemetryInput } from '../types/telemetry';
import { getAssetTelemetry, predictTelemetry } from '../lib/api';
import { getRiskTier, getRulColorClass, formatFailureMode, getFailureModeDarkTextClass, formatRulHours, RUL_MAE_HOURS } from '../lib/risk';
import { Cpu, RefreshCw, Sparkles, Wrench } from 'lucide-react';

interface DiagnosticsInspectorProps {
  selectedAsset: Asset | null;
  onPredictionCompleted: () => void;
}

export const DiagnosticsInspector: React.FC<DiagnosticsInspectorProps> = ({ selectedAsset, onPredictionCompleted }) => {
  const [telemetryLogs, setTelemetryLogs] = useState<TelemetryLog[]>([]);
  const [loadingLogs, setLoadingLogs] = useState(false);
  const [activeTab, setActiveTab] = useState<'shap' | 'sandbox'>('shap');

  // Sandbox slider state
  const [cellTemp, setCellTemp] = useState<number>(38.0);
  const [batterySoh, setBatterySoh] = useState<number>(92.0);
  const [vibration, setVibration] = useState<number>(2.1);
  const [motorTorque, setMotorTorque] = useState<number>(180.0);
  const [runningInference, setRunningInference] = useState<boolean>(false);
  const [latestPrediction, setLatestPrediction] = useState<PredictionResponse | null>(null);
  const [inferenceError, setInferenceError] = useState<string | null>(null);

  const latestAssetRef = useRef<Asset | null>(selectedAsset);
  latestAssetRef.current = selectedAsset;
  const selectedAssetId = selectedAsset?.id;

  // Reset sandbox sliders & previous manual simulation only when switching to a different asset
  useEffect(() => {
    const asset = latestAssetRef.current;
    if (selectedAssetId && asset) {
      setCellTemp(38.0);
      setBatterySoh(92.0 - (asset.current_risk_score * 20));
      setVibration(2.0 + (asset.current_risk_score * 4));
      setMotorTorque(180.0);
      setLatestPrediction(null);
      setInferenceError(null);
    }
  }, [selectedAssetId]);

  // Refresh latest telemetry & SHAP drivers whenever selectedAsset updates (e.g. during auto-stream)
  useEffect(() => {
    if (selectedAsset) {
      loadTelemetry(selectedAsset.asset_code);
    }
  }, [selectedAsset]);

  const loadTelemetry = async (assetCode: string) => {
    setLoadingLogs(true);
    try {
      const logs = await getAssetTelemetry(assetCode, 10);
      setTelemetryLogs(logs);
    } catch (err) {
      console.error(err);
    } finally {
      setLoadingLogs(false);
    }
  };

  const handleRunSandboxInference = async () => {
    if (!selectedAsset || runningInference) return;
    setRunningInference(true);
    setInferenceError(null);
    try {
      const payload: TelemetryInput = {
        asset_code: selectedAsset.asset_code,
        battery_soh_pct: batterySoh,
        battery_soc_pct: 85.0,
        cell_temp_c: cellTemp,
        ambient_temp_c: 24.0,
        charge_cycles: 350,
        motor_temp_c: cellTemp + 10,
        motor_rpm: 3200.0,
        motor_torque_nm: motorTorque,
        inverter_efficiency_pct: 94.5,
        vibration_rms_mms: vibration,
        brake_pad_wear_pct: 45.0,
        tire_pressure_psi: 32.0,
        odometer_km: selectedAsset.odometer_km
      };

      const res = await predictTelemetry(payload);
      setLatestPrediction(res);
      onPredictionCompleted();
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Inference request failed';
      setInferenceError(msg);
      console.error(err);
    } finally {
      setRunningInference(false);
    }
  };

  if (!selectedAsset) {
    return (
      <div className="bg-[#111214] text-[#F5F5F2] border border-white/10 rounded-xl p-8 flex flex-col items-center justify-center text-center h-full min-h-[500px]">
        <Cpu className="w-12 h-12 text-white/30 mb-3 animate-pulse" />
        <h3 className="text-base font-bold font-mono text-white/80">NO ASSET SELECTED</h3>
        <p className="text-xs text-white/50 max-w-xs mt-1 font-mono">
          Select an EV asset from the Fleet Matrix to inspect live SHAP risk drivers and run interactive stress simulations.
        </p>
      </div>
    );
  }

  const latestLog = telemetryLogs.length > 0 ? telemetryLogs[0] : null;
  const activeShapDrivers: ShapDriver[] =
    latestPrediction?.top_shap_drivers ??
    (Array.isArray(latestLog?.shap_drivers) ? (latestLog.shap_drivers as ShapDriver[]) : []);

  // Requirement 3: Normalize SHAP bar widths relative to max absolute impact across drivers
  const maxImpact = Math.max(...activeShapDrivers.map(d => d.impact), 0.001);

  const currentRisk = latestPrediction ? latestPrediction.failure_probability : selectedAsset.current_risk_score;
  const riskTier = getRiskTier(currentRisk);
  const currentRul = latestPrediction ? latestPrediction.estimated_rul_hours : selectedAsset.estimated_rul_hours;
  const rulColorClass = getRulColorClass(riskTier, currentRul);
  const rawMode = latestPrediction ? latestPrediction.predicted_failure_mode : selectedAsset.predicted_failure_mode;
  const currentMode = formatFailureMode(rawMode, riskTier);

  return (
    <div className="bg-[#111214] text-[#F5F5F2] border border-white/10 rounded-xl shadow-lg overflow-hidden flex flex-col">
      {/* Inspector Header */}
      <div className="bg-[#18191D] px-5 py-3.5 border-b border-white/10 flex items-center justify-between">
        <div>
          <div className="flex items-center gap-2">
            <span className={`w-2 h-2 rounded-full ${riskTier === 'CRITICAL' ? 'bg-[#DC2626]' : riskTier === 'WARNING' ? 'bg-[#D97706]' : 'bg-emerald-400'}`}></span>
            <h2 className="text-sm font-bold font-display text-white tracking-tight">{selectedAsset.asset_code} • DIAGNOSTICS</h2>
          </div>
          <p className="text-xs text-white/50 font-mono mt-0.5">{selectedAsset.model_type}</p>
        </div>
        <div className="text-right font-mono">
          <div className="text-xs text-white/60">RISK SCORE</div>
          <div className={`text-sm font-bold ${riskTier === 'CRITICAL' ? 'text-red-400' : riskTier === 'WARNING' ? 'text-amber-400' : 'text-emerald-400'}`}>
            {(currentRisk * 100).toFixed(1)}%
          </div>
        </div>
      </div>

      {/* Navigation Tabs */}
      <div className="flex border-b border-white/10 bg-[#141518] text-xs font-mono">
        <button
          onClick={() => setActiveTab('shap')}
          className={`flex-1 py-2.5 text-center transition-colors border-b-2 ${activeTab === 'shap' ? 'border-white text-white font-bold bg-[#18191D]' : 'border-transparent text-white/50 hover:text-white/80'}`}
        >
          SHAP RISK DRIVERS
        </button>
        <button
          onClick={() => setActiveTab('sandbox')}
          className={`flex-1 py-2.5 text-center transition-colors border-b-2 ${activeTab === 'sandbox' ? 'border-white text-white font-bold bg-[#18191D]' : 'border-transparent text-white/50 hover:text-white/80'}`}
        >
          STRESS SANDBOX
        </button>
      </div>

      {/* Tab Content */}
      <div className="p-5 flex-1 overflow-y-auto space-y-5 font-mono">
        {activeTab === 'shap' ? (
          <>
            {/* Quick Summary Cards */}
            <div className="grid grid-cols-2 gap-3">
              <div className="bg-[#18191D] border border-white/10 p-3 rounded-lg">
                <div className="text-[11px] text-white/50">PREDICTED MODE</div>
                <div className={`text-sm font-bold mt-1 ${getFailureModeDarkTextClass(currentMode)}`}>{currentMode}</div>
              </div>
              <div className="bg-[#18191D] border border-white/10 p-3 rounded-lg">
                <div className="text-[11px] text-white/50">ESTIMATED RUL</div>
                <div className={`text-sm font-bold mt-1 tabular-nums ${rulColorClass}`}>
                  ~{formatRulHours(currentRul)} hrs
                </div>
                <div className="text-[10px] text-white/40 mt-0.5 tabular-nums">
                  ±{RUL_MAE_HOURS}h MAE interval
                </div>
              </div>
            </div>

            {/* SHAP Bidirectional Drivers */}
            <div>
              <div className="flex items-center justify-between mb-3">
                <h3 className="text-xs font-bold uppercase tracking-wider text-white/70">Top SHAP Risk Drivers</h3>
                <span className="text-[10px] text-white/40">TreeExplainer (XGBoost)</span>
              </div>

              <div className="space-y-3">
                {activeShapDrivers.length === 0 ? (
                  <div className="bg-[#18191D] border border-white/10 p-4 rounded-lg text-xs text-white/60 leading-relaxed">
                    {loadingLogs
                      ? 'Loading vehicle telemetry & SHAP attributions...'
                      : 'Awaiting live telemetry — click STREAM TICK or run the Stress Sandbox to generate TreeExplainer SHAP attribution.'}
                  </div>
                ) : (
                  activeShapDrivers.map((driver, idx) => {
                    const isRisky = driver.direction === 'increases_risk';
                    const barWidth = Math.min(100, Math.max(0, (driver.impact / maxImpact) * 100));
                    return (
                      <div key={idx} className="bg-[#18191D] border border-white/10 p-3 rounded-lg space-y-2">
                        <div className="flex items-center justify-between text-xs">
                          <span className="font-bold text-white">{driver.feature}</span>
                          <span className="text-white/60">Val: <strong className="text-white">{driver.value}</strong></span>
                        </div>

                        {/* Normalized Divergence Bar */}
                        <div className="flex items-center gap-2">
                          <div className="flex-1 bg-black/40 h-2 rounded-full overflow-hidden flex">
                            <div
                              className={`h-full rounded-full transition-all duration-500 ${isRisky ? 'bg-red-600 ml-auto' : 'bg-emerald-600'}`}
                              style={{
                                width: `${barWidth}%`,
                                backgroundColor: isRisky ? '#DC2626' : '#059669'
                              }}
                            ></div>
                          </div>
                          <span className={`text-[11px] font-bold ${isRisky ? 'text-red-400' : 'text-emerald-400'}`}>
                            {isRisky ? '+' : '-'}{Math.abs(driver.impact).toFixed(3)}
                          </span>
                        </div>
                        <div className="text-[10px] text-white/40 uppercase tracking-tight">
                          {isRisky ? '▲ Increases failure risk' : '▼ Decreases failure risk'}
                        </div>
                      </div>
                    );
                  })
                )}
              </div>
            </div>
          </>
        ) : (
          /* Interactive Sensor Stress Sandbox */
          <div className="space-y-4">
            <div>
              <h3 className="text-xs font-bold uppercase tracking-wider text-white/70 mb-1">Interactive Stress Sandbox</h3>
              <p className="text-[11px] text-white/50">Adjust sensor sliders below to test real-time failure probability and SHAP updates.</p>
            </div>

            <div className="space-y-3 bg-[#18191D] border border-white/10 p-4 rounded-lg">
              {/* Cell Temp */}
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-white/80">Cell Temp (°C)</span>
                  <span className="text-emerald-400 font-bold">{cellTemp.toFixed(1)}°C</span>
                </div>
                <input
                  type="range"
                  min="-10"
                  max="90"
                  step="0.5"
                  value={cellTemp}
                  onChange={(e) => setCellTemp(parseFloat(e.target.value))}
                  className="w-full accent-emerald-500 cursor-pointer"
                />
              </div>

              {/* Battery SoH */}
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-white/80">Battery SoH (%)</span>
                  <span className="text-emerald-400 font-bold">{batterySoh.toFixed(1)}%</span>
                </div>
                <input
                  type="range"
                  min="40"
                  max="100"
                  step="0.5"
                  value={batterySoh}
                  onChange={(e) => setBatterySoh(parseFloat(e.target.value))}
                  className="w-full accent-emerald-500 cursor-pointer"
                />
              </div>

              {/* Vibration RMS */}
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-white/80">Vibration RMS (mm/s)</span>
                  <span className="text-emerald-400 font-bold">{vibration.toFixed(2)} mm/s</span>
                </div>
                <input
                  type="range"
                  min="0.5"
                  max="15.0"
                  step="0.1"
                  value={vibration}
                  onChange={(e) => setVibration(parseFloat(e.target.value))}
                  className="w-full accent-emerald-500 cursor-pointer"
                />
              </div>

              {/* Motor Torque */}
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-white/80">Motor Torque (Nm)</span>
                  <span className="text-emerald-400 font-bold">{motorTorque.toFixed(1)} Nm</span>
                </div>
                <input
                  type="range"
                  min="50"
                  max="500"
                  step="5"
                  value={motorTorque}
                  onChange={(e) => setMotorTorque(parseFloat(e.target.value))}
                  className="w-full accent-emerald-500 cursor-pointer"
                />
              </div>

              <button
                onClick={handleRunSandboxInference}
                disabled={runningInference}
                className="w-full mt-3 bg-white text-[#111214] hover:bg-neutral-200 font-bold text-xs py-2.5 rounded-lg flex items-center justify-center gap-2 transition-all cursor-pointer disabled:opacity-50"
              >
                {runningInference ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Sparkles className="w-4 h-4" />}
                RUN LIVE ML INFERENCE
              </button>
              {inferenceError && (
                <div className="text-[11px] text-red-400 bg-red-950/60 border border-red-500/40 rounded px-2.5 py-1.5">
                  {inferenceError}
                </div>
              )}
            </div>

            {latestPrediction && (
              <div className="bg-[#141518] border border-emerald-500/30 p-3.5 rounded-lg space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-emerald-400 font-bold">SIMULATION RESULT</span>
                  <span className="text-white/40">{latestPrediction.inference_ms}ms</span>
                </div>
                <div className="flex justify-between text-xs">
                  <span className="text-white/60">Risk Probability:</span>
                  <span className={`font-bold ${latestPrediction.failure_probability >= 0.70 ? 'text-red-400' : 'text-emerald-400'}`}>
                    {(latestPrediction.failure_probability * 100).toFixed(1)}% ({latestPrediction.risk_tier})
                  </span>
                </div>
                {latestPrediction.auto_ticket_created && (
                  <div className="bg-red-950/60 border border-red-500/50 p-2 rounded text-[11px] text-red-300 flex items-center gap-1.5">
                    <Wrench className="w-3.5 h-3.5 text-red-400 shrink-0" />
                    <span>Auto-created P1/P2 maintenance ticket due to critical risk!</span>
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
