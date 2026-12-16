import React, { useState, useEffect } from 'react';
import { ResponsiveContainer, ComposedChart, Area, Line, XAxis, YAxis, Tooltip, ReferenceLine, CartesianGrid } from 'recharts';
import { Asset, TelemetryLog } from '../types/telemetry';
import { getAssetTelemetry } from '../lib/api';
import { Activity } from 'lucide-react';

interface TelemetryTrendChartProps {
  selectedAsset: Asset | null;
  refreshTrigger?: number;
}

export const TelemetryTrendChart: React.FC<TelemetryTrendChartProps> = ({
  selectedAsset,
  refreshTrigger = 0,
}) => {
  const [logs, setLogs] = useState<TelemetryLog[]>([]);
  const [metricMode, setMetricMode] = useState<'thermal' | 'battery' | 'vibration'>('thermal');
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (selectedAsset) {
      loadHistory(selectedAsset.asset_code);
    }
  }, [selectedAsset, refreshTrigger]);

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

  // Format data for Recharts with 24-hour HH:mm:ss precision for tooltips and HH:mm for axis ticks
  const chartData = logs.map((log, idx) => {
    const fullTime = log.recorded_at
      ? new Date(log.recorded_at).toLocaleTimeString('en-GB', {
          hour12: false,
          hour: '2-digit',
          minute: '2-digit',
          second: '2-digit'
        })
      : `T-${logs.length - idx}`;

    return {
      fullTime,
      cellTemp: log.cell_temp_c,
      motorTemp: log.motor_temp_c,
      failureProb: Math.round(log.failure_prob * 100),
      batterySoh: log.battery_soh_pct,
      vibration: log.vibration_rms_mms,
      torque: log.motor_torque_nm
    };
  });

  return (
    <div className="bg-white border border-[#111214]/15 rounded-xl shadow-xs overflow-hidden flex flex-col h-[360px]">
      {/* Header & Metric Toggle */}
      <div className="bg-[#F5F5F2] px-5 sm:px-6 py-4 border-b border-[#111214]/10 flex flex-col 2xl:flex-row items-start 2xl:items-center justify-between gap-3">
        <div className="min-w-0">
          <h3 className="text-sm font-bold font-display tracking-tight uppercase text-[#111214] flex items-center gap-2 whitespace-nowrap">
            <Activity className="w-4 h-4 text-[#D97706] shrink-0" />
            <span>Multi-Sensor Waveform Telemetry • {selectedAsset.asset_code}</span>
          </h3>
          <p className="text-xs text-[#111214]/60 font-mono mt-0.5">Historical sensor readings &amp; failure risk trajectory</p>
        </div>

        {/* Metric Mode Toggle */}
        <div className="bg-white border border-[#111214]/10 p-1 rounded-lg flex items-center gap-1 text-[11px] font-mono shrink-0">
          <button
            onClick={() => setMetricMode('thermal')}
            className={`px-2.5 py-1 rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              metricMode === 'thermal' ? 'bg-[#111214] text-white font-bold' : 'text-[#111214]/70 hover:text-black'
            }`}
          >
            THERMAL &amp; RISK
          </button>
          <button
            onClick={() => setMetricMode('battery')}
            className={`px-2.5 py-1 rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              metricMode === 'battery' ? 'bg-[#111214] text-white font-bold' : 'text-[#111214]/70 hover:text-black'
            }`}
          >
            BATTERY SOH %
          </button>
          <button
            onClick={() => setMetricMode('vibration')}
            className={`px-2.5 py-1 rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              metricMode === 'vibration' ? 'bg-[#111214] text-white font-bold' : 'text-[#111214]/70 hover:text-black'
            }`}
          >
            VIBRATION &amp; TORQUE
          </button>
        </div>
      </div>

      {/* Chart Canvas */}
      <div className="flex-1 p-5 sm:p-6 font-mono text-xs min-h-0">
        {chartData.length === 0 ? (
          <div className="h-full flex items-center justify-center text-neutral-400 font-mono">
            {loading ? 'Loading sensor history...' : 'No telemetry history recorded yet. Stream live ticks to populate.'}
          </div>
        ) : (
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={chartData} margin={{ top: 12, right: 24, left: 4, bottom: 12 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E5E5E0" />
              <XAxis
                dataKey="fullTime"
                tickFormatter={(val: string) => (val.includes(':') && val.length >= 8 ? val.slice(0, 5) : val)}
                minTickGap={48}
                interval="preserveStartEnd"
                tickMargin={10}
                stroke="#737373"
                tick={{ fontSize: 11, fontFamily: 'var(--font-mono)', fill: '#64748B' }}
              />
              <YAxis
                width={38}
                domain={metricMode === 'vibration' ? ['auto', 'auto'] : [0, 110]}
                stroke="#737373"
                tick={{ fontSize: 11, fontFamily: 'var(--font-mono)', fill: '#64748B' }}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#111214',
                  borderColor: '#27272A',
                  borderRadius: '8px',
                  color: '#F5F5F2',
                  fontFamily: 'var(--font-mono)',
                  fontSize: '12px'
                }}
              />

              {metricMode === 'thermal' && (
                <>
                  <ReferenceLine
                    y={70}
                    stroke="#DC2626"
                    strokeDasharray="4 4"
                    label={{ value: 'Critical Threshold (70%)', fill: '#DC2626', fontSize: 10, position: 'top' }}
                  />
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
