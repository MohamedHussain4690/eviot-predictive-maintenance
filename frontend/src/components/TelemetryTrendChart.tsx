import React, { useState, useEffect } from 'react';
import { ResponsiveContainer, ComposedChart, Area, Line, XAxis, YAxis, Tooltip, ReferenceLine, CartesianGrid } from 'recharts';
import { Asset, TelemetryLog } from '../types/telemetry';
import { getAssetTelemetry } from '../lib/api';
import { Activity } from 'lucide-react';

interface TelemetryTrendChartProps {
  selectedAsset: Asset | null;
}

export const TelemetryTrendChart: React.FC<TelemetryTrendChartProps> = ({ selectedAsset }) => {
  const [logs, setLogs] = useState<TelemetryLog[]>([]);
  const [metricMode, setMetricMode] = useState<'thermal' | 'battery' | 'vibration'>('thermal');
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (selectedAsset) {
      loadHistory(selectedAsset.asset_code);
    }
  }, [selectedAsset]);

  const loadHistory = async (assetCode: string) => {
    setLoading(true);
    try {
      const data = await getAssetTelemetry(assetCode, 30);
      // Reverse chronological order to chronological order for charts
      setLogs(data.reverse());
    } catch (err) {
      console.error('Failed to load telemetry history:', err);
    } finally {
      setLoading(false);
    }
  };

  if (!selectedAsset) return null;

  // Format data for Recharts
  const chartData = logs.map((log, idx) => {
    const timeLabel = log.recorded_at
      ? new Date(log.recorded_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })
      : `T-${logs.length - idx}`;

    return {
      time: timeLabel,
      cellTemp: log.cell_temp_c,
      motorTemp: log.motor_temp_c,
      failureProb: Math.round(log.failure_prob * 100),
      batterySoh: log.battery_soh_pct,
      vibration: log.vibration_rms_mms,
      torque: log.motor_torque_nm
    };
  });

  return (
    <div className="bg-white border border-[#111214]/15 rounded-xl shadow-xs overflow-hidden flex flex-col h-[340px] mt-6">
      {/* Header & Metric Toggle */}
      <div className="bg-[#F5F5F2] px-5 py-3 border-b border-[#111214]/10 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3">
        <div>
          <h3 className="text-sm font-bold tracking-wide uppercase text-[#111214] flex items-center gap-2">
            <Activity className="w-4 h-4 text-[#D97706]" />
            Multi-Sensor Waveform Telemetry — {selectedAsset.asset_code}
          </h3>
          <p className="text-xs text-[#111214]/60 font-mono">Historical sensor readings & failure risk trajectory</p>
        </div>

        {/* Metric Mode Toggle */}
        <div className="bg-white border border-[#111214]/10 p-1 rounded-lg flex items-center gap-1 text-xs font-mono">
          <button
            onClick={() => setMetricMode('thermal')}
            className={`px-2.5 py-1 rounded transition-colors ${metricMode === 'thermal' ? 'bg-[#111214] text-white font-bold' : 'text-[#111214]/70 hover:text-black'}`}
          >
            THERMAL & RISK
          </button>
          <button
            onClick={() => setMetricMode('battery')}
            className={`px-2.5 py-1 rounded transition-colors ${metricMode === 'battery' ? 'bg-[#111214] text-white font-bold' : 'text-[#111214]/70 hover:text-black'}`}
          >
            BATTERY SOH %
          </button>
          <button
            onClick={() => setMetricMode('vibration')}
            className={`px-2.5 py-1 rounded transition-colors ${metricMode === 'vibration' ? 'bg-[#111214] text-white font-bold' : 'text-[#111214]/70 hover:text-black'}`}
          >
            VIBRATION & TORQUE
          </button>
        </div>
      </div>

      {/* Chart Canvas */}
      <div className="flex-1 p-4 font-mono text-xs">
        {chartData.length === 0 ? (
          <div className="h-full flex items-center justify-center text-neutral-400 font-mono">
            {loading ? 'Loading sensor history...' : 'No telemetry history recorded yet. Stream live ticks to populate.'}
          </div>
        ) : (
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={chartData} margin={{ top: 10, right: 20, left: -20, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E5E5E0" />
              <XAxis dataKey="time" stroke="#737373" tick={{ fontSize: 11 }} />
              <YAxis stroke="#737373" tick={{ fontSize: 11 }} />
              <Tooltip
                contentStyle={{ backgroundColor: '#111214', borderColor: '#27272A', borderRadius: '8px', color: '#F5F5F2', fontFamily: 'monospace', fontSize: '12px' }}
              />

              {metricMode === 'thermal' && (
                <>
                  <ReferenceLine y={70} stroke="#DC2626" strokeDasharray="4 4" label={{ value: 'Critical Threshold (70%)', fill: '#DC2626', fontSize: 10, position: 'top' }} />
                  <Area type="monotone" dataKey="failureProb" name="Failure Risk %" stroke="#DC2626" fill="#DC2626" fillOpacity={0.15} strokeWidth={2} />
                  <Line type="monotone" dataKey="cellTemp" name="Cell Temp (°C)" stroke="#D97706" strokeWidth={2} dot={false} />
                </>
              )}

              {metricMode === 'battery' && (
                <Line type="monotone" dataKey="batterySoh" name="Battery SoH %" stroke="#059669" strokeWidth={2.5} dot={false} />
              )}

              {metricMode === 'vibration' && (
                <>
                  <Line type="monotone" dataKey="vibration" name="Vibration RMS (mm/s)" stroke="#D97706" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="torque" name="Motor Torque (Nm)" stroke="#3B82F6" strokeWidth={2} dot={false} />
                </>
              )}
            </ComposedChart>
          </ResponsiveContainer>
        )}
      </div>
    </div>
  );
};
