import React from 'react';
import { Activity, ShieldAlert, AlertTriangle, Zap, Play, RefreshCw, Radio, Upload } from 'lucide-react';
import { Asset } from '../types/telemetry';

interface CommandHeaderProps {
  assets: Asset[];
  modelPrAuc?: number;
  role: 'supervisor' | 'technician';
  onRoleChange: (role: 'supervisor' | 'technician') => void;
  onStreamTick: (forceWarning?: boolean) => void;
  autoStream: boolean;
  onToggleAutoStream: () => void;
  onOpenBatchUpload: () => void;
}

export const CommandHeader: React.FC<CommandHeaderProps> = ({
  assets,
  modelPrAuc = 0.9968,
  role,
  onRoleChange,
  onStreamTick,
  autoStream,
  onToggleAutoStream,
  onOpenBatchUpload
}) => {
  const totalFleet = assets.length;
  const criticalCount = assets.filter(a => a.current_risk_score >= 0.70).length;
  const warningCount = assets.filter(a => a.current_risk_score >= 0.40 && a.current_risk_score < 0.70).length;
  const avgRul = totalFleet > 0 ? Math.round(assets.reduce((acc, a) => acc + a.estimated_rul_hours, 0) / totalFleet) : 0;

  return (
    <header className="bg-[#111214] text-[#F5F5F2] border-b border-[#27272A] px-6 py-3.5 flex flex-col md:flex-row items-center justify-between gap-4">
      {/* Brand & Pulse */}
      <div className="flex items-center gap-4">
        <div className="flex items-center gap-2">
          <div className="w-3 h-3 bg-[#059669] rounded-full animate-pulse"></div>
          <h1 className="text-lg font-bold tracking-wider font-mono text-white">EVIoT // TELEMETRY OS</h1>
        </div>
        <div className="hidden lg:flex items-center gap-2 text-xs font-mono px-2.5 py-1 bg-[#18191D] border border-white/10 rounded">
          <span className="text-emerald-400">XGBOOST</span>
          <span className="text-white/40">|</span>
          <span className="text-white/80">PR-AUC {modelPrAuc.toFixed(4)}</span>
        </div>
      </div>

      {/* Fleet Telemetry Inline Counters */}
      <div className="hidden xl:flex items-center divide-x divide-white/10 bg-[#18191D] border border-white/10 rounded-lg px-4 py-1.5 font-mono text-xs">
        <div className="px-3 flex items-center gap-2">
          <Activity className="w-4 h-4 text-blue-400" />
          <span className="text-white/60">FLEET:</span>
          <span className="font-bold text-white">{totalFleet}</span>
        </div>
        <div className="px-3 flex items-center gap-2">
          <ShieldAlert className="w-4 h-4 text-[#DC2626]" />
          <span className="text-white/60">CRITICAL:</span>
          <span className="font-bold text-[#DC2626]">{criticalCount}</span>
        </div>
        <div className="px-3 flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 text-[#D97706]" />
          <span className="text-white/60">WARNING:</span>
          <span className="font-bold text-[#D97706]">{warningCount}</span>
        </div>
        <div className="px-3 flex items-center gap-2">
          <Zap className="w-4 h-4 text-emerald-400" />
          <span className="text-white/60">AVG RUL:</span>
          <span className="font-bold text-white">{avgRul}h</span>
        </div>
      </div>

      {/* Role Toggle & Actions */}
      <div className="flex items-center gap-3">
        {/* Role Switcher */}
        <div className="bg-[#18191D] border border-white/10 p-1 rounded-lg flex items-center text-xs font-mono">
          <button
            onClick={() => onRoleChange('supervisor')}
            className={`px-3 py-1 rounded transition-colors ${role === 'supervisor' ? 'bg-white/20 text-white font-bold' : 'text-white/60 hover:text-white'}`}
          >
            SUPERVISOR
          </button>
          <button
            onClick={() => onRoleChange('technician')}
            className={`px-3 py-1 rounded transition-colors ${role === 'technician' ? 'bg-white/20 text-white font-bold' : 'text-white/60 hover:text-white'}`}
          >
            TECHNICIAN
          </button>
        </div>

        {/* Batch CSV Upload Button */}
        <button
          onClick={onOpenBatchUpload}
          className="flex items-center gap-2 bg-neutral-900 text-white hover:bg-neutral-800 font-mono text-xs font-bold px-3.5 py-1.5 rounded-lg shadow-sm transition-all cursor-pointer"
        >
          <Upload className="w-3.5 h-3.5 fill-current" />
          BATCH CSV UPLOAD
        </button>

        {/* Auto Stream Toggle */}
        <button
          onClick={onToggleAutoStream}
          className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-mono border transition-all ${autoStream ? 'bg-emerald-950 border-emerald-500 text-emerald-300' : 'bg-[#18191D] border-white/10 text-white/70 hover:border-white/30'}`}
        >
          <Radio className={`w-3.5 h-3.5 ${autoStream ? 'animate-pulse text-emerald-400' : ''}`} />
          {autoStream ? 'STREAMING (4s)' : 'AUTO-STREAM'}
        </button>

        {/* Manual Tick Button */}
        <button
          onClick={() => onStreamTick(false)}
          className="flex items-center gap-2 bg-white text-[#111214] hover:bg-white/90 font-mono text-xs font-bold px-3.5 py-1.5 rounded-lg shadow-sm transition-all cursor-pointer"
        >
          <Play className="w-3.5 h-3.5 fill-current" />
          STREAM TICK
        </button>
      </div>
    </header>
  );
};
