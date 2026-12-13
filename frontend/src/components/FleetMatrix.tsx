import React from 'react';
import { Asset } from '../types/telemetry';
import { ShieldAlert, AlertTriangle, CheckCircle2, ChevronRight } from 'lucide-react';

interface FleetMatrixProps {
  assets: Asset[];
  selectedAsset: Asset | null;
  onSelectAsset: (asset: Asset) => void;
}

export const FleetMatrix: React.FC<FleetMatrixProps> = ({ assets, selectedAsset, onSelectAsset }) => {
  const getRiskBadge = (status: string, score: number) => {
    if (status === 'critical' || score >= 0.70) {
      return (
        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-mono font-bold bg-red-100 text-[#DC2626] border border-red-200">
          <ShieldAlert className="w-3 h-3" />
          CRITICAL ({(score * 100).toFixed(0)}%)
        </span>
      );
    }
    if (status === 'warning' || score >= 0.40) {
      return (
        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-mono font-bold bg-amber-100 text-[#D97706] border border-amber-200">
          <AlertTriangle className="w-3 h-3" />
          WARNING ({(score * 100).toFixed(0)}%)
        </span>
      );
    }
    return (
      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-mono font-bold bg-emerald-100 text-[#059669] border border-emerald-200">
        <CheckCircle2 className="w-3 h-3" />
        HEALTHY ({(score * 100).toFixed(0)}%)
      </span>
    );
  };

  return (
    <div className="bg-white border border-[#111214]/15 rounded-xl shadow-xs overflow-hidden flex flex-col h-full">
      {/* Table Header */}
      <div className="bg-[#F5F5F2] px-5 py-3 border-b border-[#111214]/10 flex items-center justify-between">
        <div>
          <h2 className="text-sm font-bold tracking-wide uppercase text-[#111214]">Fleet Telemetry Matrix</h2>
          <p className="text-xs text-[#111214]/60 font-mono">Real-time asset telemetry & equipment health scoring</p>
        </div>
        <span className="text-xs font-mono bg-white px-2.5 py-1 rounded border border-[#111214]/10 text-[#111214]/70">
          {assets.length} ASSETS MONITORED
        </span>
      </div>

      {/* Asset Table */}
      <div className="overflow-x-auto flex-1">
        <table className="w-full text-left border-collapse">
          <thead>
            <tr className="border-b border-[#111214]/10 text-[11px] font-mono uppercase tracking-wider text-[#111214]/60 bg-[#F9F9F7]">
              <th className="py-3 px-4 font-semibold">Asset ID & Model</th>
              <th className="py-3 px-4 font-semibold">Status / Risk</th>
              <th className="py-3 px-4 font-semibold">Failure Risk Index</th>
              <th className="py-3 px-4 font-semibold">Est. RUL</th>
              <th className="py-3 px-4 font-semibold">Odometer</th>
              <th className="py-3 px-3"></th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#111214]/10 text-xs font-mono">
            {assets.map((asset) => {
              const isSelected = selectedAsset?.id === asset.id;
              return (
                <tr
                  key={asset.id}
                  onClick={() => onSelectAsset(asset)}
                  className={`cursor-pointer transition-colors hover:bg-neutral-50 relative ${isSelected ? 'bg-neutral-100 font-medium' : ''}`}
                >
                  {/* Left selection accent bar */}
                  {isSelected && (
                    <div className="absolute left-0 top-0 bottom-0 w-[3px] bg-[#111214]"></div>
                  )}

                  <td className="py-3.5 px-4">
                    <div className="font-bold text-[#111214] text-sm">{asset.asset_code}</div>
                    <div className="text-[11px] text-[#111214]/60">{asset.model_type}</div>
                  </td>

                  <td className="py-3.5 px-4">
                    {getRiskBadge(asset.status, asset.current_risk_score)}
                  </td>

                  <td className="py-3.5 px-4 w-40">
                    <div className="flex items-center gap-2">
                      <div className="flex-1 bg-neutral-200 h-2 rounded-full overflow-hidden">
                        <div
                          className={`h-full rounded-full transition-all duration-500 ${
                            asset.current_risk_score >= 0.70 ? 'bg-[#DC2626]' :
                            asset.current_risk_score >= 0.40 ? 'bg-[#D97706]' : 'bg-[#059669]'
                          }`}
                          style={{ width: `${Math.max(5, asset.current_risk_score * 100)}%` }}
                        ></div>
                      </div>
                      <span className="w-10 text-right font-bold text-neutral-800">
                        {(asset.current_risk_score * 100).toFixed(0)}%
                      </span>
                    </div>
                  </td>

                  <td className="py-3.5 px-4 font-bold text-neutral-900">
                    {asset.estimated_rul_hours.toFixed(0)} hrs
                  </td>

                  <td className="py-3.5 px-4 text-neutral-600">
                    {asset.odometer_km.toLocaleString()} km
                  </td>

                  <td className="py-3.5 px-3 text-right">
                    <ChevronRight className={`w-4 h-4 inline-block transition-transform ${isSelected ? 'translate-x-0.5 text-black' : 'text-neutral-400'}`} />
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
};
