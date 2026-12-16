import React from 'react';
import { Activity, ShieldAlert, AlertTriangle, Zap, Play, Radio, Upload, LogOut } from 'lucide-react';
import { Asset, DriftStatus } from '../types/telemetry';
import { getRiskTier, formatRulHours } from '../lib/risk';

interface CommandHeaderProps {
  assets: Asset[];
  modelPrAuc?: number | null;
  modelLoaded?: boolean;
  driftStatus?: DriftStatus | null;
  isTicking?: boolean;
  role: 'supervisor' | 'technician';
  userEmail?: string;
  demoAuthEnabled?: boolean;
  onRoleChange: (role: 'supervisor' | 'technician') => void;
  onLogout: () => void;
  onStreamTick: (forceWarning?: boolean) => void;
  autoStream: boolean;
  onToggleAutoStream: () => void;
  onOpenBatchUpload: () => void;
}

export const CommandHeader: React.FC<CommandHeaderProps> = ({
  assets,
  modelPrAuc = null,
  modelLoaded = false,
  driftStatus = null,
  isTicking = false,
  role,
  userEmail,
  demoAuthEnabled = false,
  onRoleChange,
  onLogout,
  onStreamTick,
  autoStream,
  onToggleAutoStream,
  onOpenBatchUpload
}) => {
  const totalFleet = assets.length;
  const criticalCount = assets.filter(a => getRiskTier(a.current_risk_score) === 'CRITICAL').length;
  const warningCount = assets.filter(a => getRiskTier(a.current_risk_score) === 'WARNING').length;
  const avgRul = totalFleet > 0 ? formatRulHours(assets.reduce((acc, a) => acc + a.estimated_rul_hours, 0) / totalFleet) : 0;

  return (
    <header className="bg-[#111214] text-[#F5F5F2] border-b border-[#27272A] px-3 2xl:px-6 py-2.5 flex flex-wrap xl:flex-nowrap items-center justify-between gap-1.5 2xl:gap-2">
      {/* Brand, Online Indicator & Model Metric */}
      <div className="flex items-center gap-2 min-w-0">
        <div className="flex items-center gap-1.5 whitespace-nowrap shrink-0">
          <span className="w-2 h-2 bg-[#059669] rounded-full shrink-0"></span>
          <h1 className="text-xs 2xl:text-sm font-bold tracking-tight font-display text-white whitespace-nowrap">
            EVIoT FLEET TELEMETRY
          </h1>
          <span className="hidden sm:inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-mono font-semibold bg-emerald-950 text-emerald-400 border border-emerald-500/30 whitespace-nowrap shrink-0">
            SYS ONLINE
          </span>
        </div>

        <div className="hidden md:flex items-center gap-1.5 text-[10px] 2xl:text-[11px] font-mono px-2 py-1 bg-[#18191D] border border-white/10 rounded whitespace-nowrap shrink-0">
          <span className={`font-semibold ${modelLoaded ? 'text-emerald-400' : 'text-amber-400'}`}>
            {modelLoaded ? 'XGBOOST' : 'STUB MODE'}
          </span>
          <span className="text-white/30">|</span>
          <span className="text-white/80">
            {modelPrAuc != null ? `PR-AUC ${modelPrAuc.toFixed(4)}` : 'PR-AUC N/A'}
          </span>
        </div>

        {driftStatus && (
          <span
            title={`Telemetry drift check across ${driftStatus.evaluated_logs} logs (max |z|=${driftStatus.max_abs_z_shift}, OOR=${(driftStatus.out_of_envelope_rate * 100).toFixed(1)}%)`}
            className={`hidden 2xl:inline-flex items-center px-2 py-1 rounded text-[10px] font-mono font-semibold border whitespace-nowrap shrink-0 ${
              driftStatus.status === 'nominal'
                ? 'bg-emerald-950/60 text-emerald-400 border-emerald-500/30'
                : 'bg-amber-950/70 text-amber-400 border-amber-500/40'
            }`}
          >
            {driftStatus.status === 'nominal' ? 'DRIFT NOMINAL' : 'DRIFT ALERT'}
          </span>
        )}
      </div>

      {/* Fleet Telemetry Inline Counters */}
      <div className="hidden xl:flex items-center divide-x divide-white/10 bg-[#18191D] border border-white/10 rounded-lg px-1 py-1 font-mono text-[10px] 2xl:text-[11px] shrink-0">
        <div className="px-2 flex items-center gap-1 whitespace-nowrap shrink-0">
          <Activity className="w-3 h-3 text-blue-400 shrink-0" />
          <span className="text-white/60">FLEET:</span>
          <span className="font-bold font-display tracking-tight tabular-nums text-white">{totalFleet}</span>
        </div>
        <div className="px-2 flex items-center gap-1 whitespace-nowrap shrink-0">
          <ShieldAlert className="w-3 h-3 text-[#DC2626] shrink-0" />
          <span className="text-white/60">CRITICAL:</span>
          <span className="font-bold font-display tracking-tight tabular-nums text-[#DC2626]">{criticalCount}</span>
        </div>
        <div className="px-2 flex items-center gap-1 whitespace-nowrap shrink-0">
          <AlertTriangle className="w-3 h-3 text-[#D97706] shrink-0" />
          <span className="text-white/60">WARNING:</span>
          <span className="font-bold font-display tracking-tight tabular-nums text-[#D97706]">{warningCount}</span>
        </div>
        <div className="px-2 flex items-center gap-1 whitespace-nowrap shrink-0">
          <Zap className="w-3 h-3 text-emerald-400 shrink-0" />
          <span className="text-white/60"><span className="hidden 2xl:inline">AVG </span>RUL:</span>
          <span className="font-bold text-white">~{avgRul}h</span>
        </div>
      </div>

      {/* Role Toggle & Actions */}
      <div className="flex flex-wrap md:flex-nowrap items-center gap-1.5 min-w-0 max-w-full">
        {/* Role Switcher (Demo Auth) or Static Role Indicator */}
        {demoAuthEnabled ? (
          <div className="bg-[#18191D] border border-white/10 p-0.5 rounded-lg flex items-center text-[10px] 2xl:text-[11px] font-mono shrink-0">
            <button
              onClick={() => onRoleChange('supervisor')}
              className={`px-2 py-1 rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                role === 'supervisor' ? 'bg-white/20 text-white font-bold' : 'text-white/60 hover:text-white'
              }`}
            >
              SUPERVISOR
            </button>
            <button
              onClick={() => onRoleChange('technician')}
              className={`px-2 py-1 rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                role === 'technician' ? 'bg-white/20 text-white font-bold' : 'text-white/60 hover:text-white'
              }`}
            >
              TECHNICIAN
            </button>
          </div>
        ) : (
          <div
            title={userEmail || undefined}
            className="bg-[#18191D] border border-white/10 px-2.5 py-1.5 rounded-lg text-[10px] 2xl:text-[11px] font-mono text-white/90 font-semibold whitespace-nowrap shrink-0"
          >
            ROLE: {role.toUpperCase()}
          </div>
        )}

        {/* Batch CSV Upload Button */}
        <button
          onClick={onOpenBatchUpload}
          className="flex items-center gap-1 bg-[#18191D] border border-white/15 text-white hover:bg-white/10 font-mono text-[10px] 2xl:text-[11px] font-bold px-2 py-1.5 rounded-lg transition-all cursor-pointer whitespace-nowrap shrink-0"
        >
          <Upload className="w-3 h-3 shrink-0" />
          <span>BATCH CSV<span className="hidden 2xl:inline"> UPLOAD</span></span>
        </button>

        {/* Auto Stream Toggle */}
        <button
          onClick={onToggleAutoStream}
          className={`flex items-center gap-1 px-2 py-1.5 rounded-lg text-[10px] 2xl:text-[11px] font-mono border transition-all cursor-pointer whitespace-nowrap shrink-0 ${
            autoStream
              ? 'bg-emerald-950 border-emerald-500 text-emerald-300'
              : 'bg-[#18191D] border-white/10 text-white/70 hover:border-white/30'
          }`}
        >
          <Radio className={`w-3 h-3 shrink-0 ${autoStream ? 'animate-pulse text-emerald-400' : ''}`} />
          <span>{autoStream ? 'STREAMING (4s)' : 'AUTO-STREAM'}</span>
        </button>

        {/* Manual Tick Button */}
        <button
          onClick={() => onStreamTick(false)}
          disabled={isTicking}
          className="flex items-center gap-1 bg-white text-[#111214] hover:bg-white/90 font-mono text-[10px] 2xl:text-[11px] font-bold px-2.5 py-1.5 rounded-lg shadow-sm transition-all cursor-pointer whitespace-nowrap shrink-0 disabled:opacity-60 disabled:cursor-not-allowed"
        >
          <Play className="w-3 h-3 fill-current shrink-0" />
          <span>{isTicking ? 'SCORING...' : 'STREAM TICK'}</span>
        </button>

        {/* Sign Out */}
        <button
          onClick={onLogout}
          title={userEmail ? `Sign out (${userEmail})` : 'Sign out'}
          className="flex items-center gap-1 bg-[#18191D] border border-white/10 text-white/75 hover:text-white hover:border-white/30 font-mono text-[10px] 2xl:text-[11px] px-2 py-1.5 rounded-lg transition-all cursor-pointer whitespace-nowrap shrink-0"
        >
          <LogOut className="w-3 h-3 shrink-0" />
          <span className="hidden 2xl:inline">SIGN OUT</span>
        </button>
      </div>
    </header>
  );
};
