import React from 'react';
import { Asset } from '../types/telemetry';
import { getRiskTier, getRulColorClass, formatRulHours } from '../lib/risk';
import { ShieldAlert, AlertTriangle, CheckCircle2 } from 'lucide-react';

interface FleetMatrixProps {
  assets: Asset[];
  selectedAsset: Asset | null;
  onSelectAsset: (asset: Asset) => void;
}

export const FleetMatrix: React.FC<FleetMatrixProps> = ({ assets, selectedAsset, onSelectAsset }) => {
  const getRiskBadge = (score: number) => {
    const tier = getRiskTier(score);
    if (tier === 'CRITICAL') {
      return (
        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-mono font-semibold bg-red-100 text-[#DC2626] border border-red-200 whitespace-nowrap shrink-0">
          <ShieldAlert className="w-3 h-3 shrink-0" />
          CRITICAL ({(score * 100).toFixed(0)}%)
        </span>
      );
    }
    if (tier === 'WARNING') {
      return (
        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-mono font-semibold bg-amber-100 text-[#D97706] border border-amber-200 whitespace-nowrap shrink-0">
          <AlertTriangle className="w-3 h-3 shrink-0" />
          WARNING ({(score * 100).toFixed(0)}%)
        </span>
      );
    }
    return (
      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-mono font-semibold bg-emerald-100 text-[#059669] border border-emerald-200 whitespace-nowrap shrink-0">
        <CheckCircle2 className="w-3 h-3 shrink-0" />
        HEALTHY ({(score * 100).toFixed(0)}%)
      </span>
    );
  };

  return (
    <div className="bg-white border border-[#111214]/15 rounded-xl shadow-xs overflow-hidden flex flex-col">
      {/* Section Header */}
      <div className="bg-[#F5F5F2] px-5 sm:px-6 py-4 border-b border-[#111214]/10 flex items-center justify-between gap-3">
        <div className="min-w-0">
          <h2 className="text-sm font-bold tracking-wide uppercase text-[#111214]">Fleet Telemetry Matrix</h2>
          <p className="text-xs text-[#111214]/60 font-mono mt-0.5">Real-time asset telemetry &amp; equipment health scoring</p>
        </div>
        <span className="text-xs font-mono bg-white px-2.5 py-1 rounded border border-[#111214]/10 text-[#111214]/70 whitespace-nowrap shrink-0">
          {assets.length} ASSETS MONITORED
        </span>
      </div>

      {/* 2-Column Asset Card Grid */}
      <div className="p-4 sm:p-5 grid grid-cols-1 md:grid-cols-2 gap-3.5">
        {assets.map((asset) => {
          const isSelected = selectedAsset?.id === asset.id;
          const tier = getRiskTier(asset.current_risk_score);
          const riskPercent = (asset.current_risk_score * 100).toFixed(0);
          const rulColorClass = getRulColorClass(tier, asset.estimated_rul_hours, 'light');

          return (
            <div
              key={asset.id}
              onClick={() => onSelectAsset(asset)}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  onSelectAsset(asset);
                }
              }}
              className={`rounded-lg p-4 transition-all cursor-pointer ${
                isSelected
                  ? 'border-2 border-zinc-900 ring-1 ring-zinc-900/10 bg-zinc-50/70'
                  : 'bg-white border border-zinc-200/90 hover:border-zinc-400'
              }`}
            >
              {/* Row 1: Header */}
              <div className="flex justify-between items-start gap-2">
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    {isSelected && (
                      <span className="w-2 h-2 rounded-full bg-zinc-900 shrink-0" aria-hidden="true"></span>
                    )}
                    <span className="font-mono font-semibold text-sm text-zinc-900 whitespace-nowrap">
                      {asset.asset_code}
                    </span>
                  </div>
                  <div className="text-xs text-zinc-500 mt-0.5 truncate">{asset.model_type}</div>
                </div>
                {getRiskBadge(asset.current_risk_score)}
              </div>

              {/* Row 2: Failure Risk Index */}
              <div className="my-3">
                <div className="flex items-center justify-between text-[11px] font-mono mb-1.5">
                  <span className="text-zinc-500 tracking-wide">FAILURE RISK INDEX</span>
                  <span className="font-semibold text-zinc-900">{riskPercent}%</span>
                </div>
                <div className="w-full bg-neutral-200 h-2 rounded-full overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all duration-500 ${
                      tier === 'CRITICAL' ? 'bg-[#DC2626]' :
                      tier === 'WARNING' ? 'bg-[#D97706]' : 'bg-[#059669]'
                    }`}
                    style={{ width: `${Math.max(5, asset.current_risk_score * 100)}%` }}
                  ></div>
                </div>
              </div>

              {/* Row 3: Telemetry Footer */}
              <div className="flex justify-between items-center pt-2.5 border-t border-zinc-100 text-xs font-mono">
                <span className="text-zinc-500 whitespace-nowrap">
                  RUL:{' '}
                  <strong className={`font-semibold ${rulColorClass}`}>
                    ~{formatRulHours(asset.estimated_rul_hours)} hrs
                  </strong>
                </span>
                <span className="text-zinc-600 whitespace-nowrap">
                  ODO: {Math.round(asset.odometer_km).toLocaleString()} km
                </span>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
