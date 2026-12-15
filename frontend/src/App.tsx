import React, { useState, useEffect, useRef, useCallback } from 'react';
import { Asset, AuthUser, DriftStatus, HealthStatus } from './types/telemetry';
import {
  getAssets,
  getDriftStatus,
  getHealth,
  simulateTick,
  loginUser,
  loginDemoRole,
  getCurrentUser,
  getAuthToken,
  logout,
  UnauthorizedError,
} from './lib/api';
import { CommandHeader } from './components/CommandHeader';
import { FleetMatrix } from './components/FleetMatrix';
import { DiagnosticsInspector } from './components/DiagnosticsInspector';
import { TelemetryTrendChart } from './components/TelemetryTrendChart';
import { TicketTriageQueue } from './components/TicketTriageQueue';
import { BatchUploadDrawer } from './components/BatchUploadDrawer';
import { RefreshCw, AlertCircle, X, Lock, ShieldCheck, Wrench } from 'lucide-react';

export function App() {
  const [assets, setAssets] = useState<Asset[]>([]);
  const [selectedAsset, setSelectedAsset] = useState<Asset | null>(null);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [driftStatus, setDriftStatus] = useState<DriftStatus | null>(null);
  const [authUser, setAuthUser] = useState<AuthUser | null>(null);
  const [authChecking, setAuthChecking] = useState<boolean>(true);
  const [loginEmail, setLoginEmail] = useState<string>('');
  const [loginPassword, setLoginPassword] = useState<string>('');
  const [authError, setAuthError] = useState<string | null>(null);
  const [authSubmitting, setAuthSubmitting] = useState<boolean>(false);
  const [autoStream, setAutoStream] = useState<boolean>(false);
  const [loading, setLoading] = useState<boolean>(false);
  const [batchDrawerOpen, setBatchDrawerOpen] = useState<boolean>(false);
  const [ticketRefreshTrigger, setTicketRefreshTrigger] = useState(0);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [isTicking, setIsTicking] = useState<boolean>(false);
  const tickInFlightRef = useRef<boolean>(false);

  const role: 'supervisor' | 'technician' =
    authUser?.role === 'technician' ? 'technician' : 'supervisor';

  const handleSessionExpired = useCallback((message = 'Session expired. Please sign in again.') => {
    logout();
    setAutoStream(false);
    setAuthUser(null);
    setAssets([]);
    setSelectedAsset(null);
    setDriftStatus(null);
    setAuthError(message);
  }, []);

  const loadData = useCallback(async (preferredAssetCode?: string) => {
    setLoading(true);
    try {
      const [assetsData, healthData, driftData] = await Promise.all([
        getAssets(),
        getHealth(),
        getDriftStatus().catch(() => null),
      ]);
      setAssets(assetsData);
      setHealth(healthData);
      if (driftData) setDriftStatus(driftData);
      setErrorBanner(null);
      if (assetsData.length > 0) {
        setSelectedAsset(prev => {
          if (preferredAssetCode) {
            const matched = assetsData.find(a => a.asset_code === preferredAssetCode);
            if (matched) return matched;
          }
          if (!prev) return assetsData[0];
          return assetsData.find(a => a.id === prev.id) || assetsData[0];
        });
      }
    } catch (err) {
      if (err instanceof UnauthorizedError) {
        handleSessionExpired(err.message);
        return;
      }
      const msg = err instanceof Error ? err.message : 'Failed to load fleet data';
      setErrorBanner(msg);
      console.error('Failed to load fleet data:', err);
    } finally {
      setLoading(false);
    }
  }, [handleSessionExpired]);

  useEffect(() => {
    let active = true;
    const bootstrap = async () => {
      try {
        const healthData = await getHealth().catch(() => null);
        if (!active) return;
        if (healthData) setHealth(healthData);

        if (getAuthToken()) {
          const user = await getCurrentUser();
          if (!active) return;
          setAuthUser(user);
          await loadData();
        }
      } catch {
        if (!active) return;
        logout();
        setAuthUser(null);
      } finally {
        if (active) setAuthChecking(false);
      }
    };
    bootstrap();
    return () => {
      active = false;
    };
  }, [loadData]);

  const handlePasswordLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    setAuthError(null);
    setAuthSubmitting(true);
    try {
      const res = await loginUser(loginEmail.trim(), loginPassword);
      setAuthUser(res.user);
      setLoginPassword('');
      await loadData();
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : 'Authentication failed');
    } finally {
      setAuthSubmitting(false);
    }
  };

  const handleDemoLogin = async (targetRole: 'supervisor' | 'technician') => {
    setAuthError(null);
    setAuthSubmitting(true);
    try {
      const res = await loginDemoRole(targetRole);
      setAuthUser(res.user);
      await loadData();
      setTicketRefreshTrigger(t => t + 1);
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : 'Demo sign-in unavailable');
    } finally {
      setAuthSubmitting(false);
    }
  };

  const handleRoleChange = async (newRole: 'supervisor' | 'technician') => {
    if (!health?.demo_auth_enabled || newRole === role) return;
    try {
      const res = await loginDemoRole(newRole);
      setAuthUser(res.user);
      setErrorBanner(null);
      setTicketRefreshTrigger(t => t + 1);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to switch authenticated role';
      setErrorBanner(msg);
    }
  };

  const handleLogout = () => {
    logout();
    setAutoStream(false);
    setAuthUser(null);
    setAssets([]);
    setSelectedAsset(null);
    setDriftStatus(null);
    setErrorBanner(null);
    setAuthError(null);
  };

  // Auto-stream telemetry loop (every 4s) with in-flight guard
  useEffect(() => {
    let interval: ReturnType<typeof setInterval> | null = null;
    if (autoStream) {
      interval = setInterval(async () => {
        if (tickInFlightRef.current) return;
        tickInFlightRef.current = true;
        setIsTicking(true);
        try {
          await simulateTick();
          await loadData();
          setTicketRefreshTrigger(t => t + 1);
        } catch (err) {
          if (err instanceof UnauthorizedError) {
            handleSessionExpired(err.message);
            return;
          }
          const msg = err instanceof Error ? err.message : 'Auto-stream tick failed';
          setErrorBanner(msg);
          console.error('Auto stream tick failed:', err);
        } finally {
          tickInFlightRef.current = false;
          setIsTicking(false);
        }
      }, 4000);
    }
    return () => {
      if (interval) clearInterval(interval);
    };
  }, [autoStream, handleSessionExpired, loadData]);

  const handleStreamTick = async (forceWarning = false) => {
    if (tickInFlightRef.current) return;
    tickInFlightRef.current = true;
    setIsTicking(true);
    try {
      const targetCode = selectedAsset ? selectedAsset.asset_code : undefined;
      await simulateTick(targetCode, forceWarning);
      await loadData();
      setTicketRefreshTrigger(t => t + 1);
    } catch (err) {
      if (err instanceof UnauthorizedError) {
        handleSessionExpired(err.message);
        return;
      }
      const msg = err instanceof Error ? err.message : 'Stream tick failed';
      setErrorBanner(msg);
      console.error('Stream tick failed:', err);
    } finally {
      tickInFlightRef.current = false;
      setIsTicking(false);
    }
  };

  if (authChecking || (loading && assets.length === 0)) {
    return (
      <div className="min-h-screen bg-[#F5F5F2] flex items-center justify-center font-mono text-sm">
        <div className="flex items-center gap-3">
          <RefreshCw className="w-5 h-5 animate-spin text-[#111214]" />
          <span>CONNECTING TO EVIoT FLEET TELEMETRY...</span>
        </div>
      </div>
    );
  }

  if (!authUser) {
    const demoEnabled = health?.demo_auth_enabled ?? false;
    return (
      <div className="min-h-screen bg-[#F5F5F2] text-[#111214] flex items-center justify-center p-4">
        <div className="w-full max-w-md bg-[#111214] text-[#F5F5F2] border border-[#27272A] rounded-xl shadow-2xl overflow-hidden">
          <div className="px-6 py-5 border-b border-[#27272A] flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <span className="w-2.5 h-2.5 bg-[#059669] rounded-full animate-pulse"></span>
              <div>
                <h1 className="text-sm font-bold tracking-wide font-mono text-white">
                  EVIoT FLEET TELEMETRY
                </h1>
                <p className="text-[11px] font-mono text-white/50">
                  OPERATOR AUTHENTICATION &amp; RBAC PORTAL
                </p>
              </div>
            </div>
            <Lock className="w-4 h-4 text-white/40" />
          </div>

          <div className="p-6 space-y-5">
            {authError && (
              <div
                role="alert"
                className="bg-red-950/70 border border-red-500/40 rounded-lg px-3.5 py-2.5 text-xs font-mono text-red-200 flex items-center gap-2"
              >
                <AlertCircle className="w-4 h-4 text-red-400 shrink-0" />
                <span>{authError}</span>
              </div>
            )}

            <form onSubmit={handlePasswordLogin} className="space-y-4">
              <div>
                <label
                  htmlFor="login-email"
                  className="block text-[11px] font-mono uppercase tracking-wider text-white/60 mb-1.5"
                >
                  Operator Email
                </label>
                <input
                  id="login-email"
                  type="email"
                  required
                  value={loginEmail}
                  onChange={e => setLoginEmail(e.target.value)}
                  placeholder="operator@eviot.io"
                  className="w-full bg-[#18191D] border border-white/15 rounded-lg px-3.5 py-2.5 text-sm font-mono text-white placeholder:text-white/30 focus:outline-none focus:border-white/50"
                />
              </div>

              <div>
                <label
                  htmlFor="login-password"
                  className="block text-[11px] font-mono uppercase tracking-wider text-white/60 mb-1.5"
                >
                  Password
                </label>
                <input
                  id="login-password"
                  type="password"
                  required
                  value={loginPassword}
                  onChange={e => setLoginPassword(e.target.value)}
                  placeholder="Enter account password"
                  className="w-full bg-[#18191D] border border-white/15 rounded-lg px-3.5 py-2.5 text-sm font-mono text-white placeholder:text-white/30 focus:outline-none focus:border-white/50"
                />
              </div>

              <button
                type="submit"
                disabled={authSubmitting}
                className="w-full bg-white text-[#111214] hover:bg-white/90 font-mono text-xs font-bold py-2.5 rounded-lg transition-all cursor-pointer disabled:opacity-60 disabled:cursor-not-allowed"
              >
                {authSubmitting ? 'AUTHENTICATING...' : 'SIGN IN TO CONSOLE'}
              </button>
            </form>

            {demoEnabled && (
              <div className="pt-4 border-t border-white/10 space-y-2.5">
                <div className="text-[10px] font-mono uppercase tracking-wider text-white/45 text-center">
                  Local Demo Quick Access (Server-Issued Token)
                </div>
                <div className="grid grid-cols-2 gap-2.5">
                  <button
                    type="button"
                    disabled={authSubmitting}
                    onClick={() => handleDemoLogin('supervisor')}
                    className="flex items-center justify-center gap-1.5 bg-[#18191D] border border-white/15 hover:border-white/40 text-white font-mono text-xs font-semibold py-2 px-3 rounded-lg transition-all cursor-pointer disabled:opacity-60"
                  >
                    <ShieldCheck className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                    <span>Demo Supervisor</span>
                  </button>
                  <button
                    type="button"
                    disabled={authSubmitting}
                    onClick={() => handleDemoLogin('technician')}
                    className="flex items-center justify-center gap-1.5 bg-[#18191D] border border-white/15 hover:border-white/40 text-white font-mono text-xs font-semibold py-2 px-3 rounded-lg transition-all cursor-pointer disabled:opacity-60"
                  >
                    <Wrench className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                    <span>Demo Technician</span>
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    );
  }

  const modelLoaded = health?.model_loaded ?? false;
  const modelPrAuc = modelLoaded ? (health?.metrics?.pr_auc ?? null) : null;

  return (
    <div className="min-h-screen bg-[#F5F5F2] text-[#111214] flex flex-col selection:bg-[#111214] selection:text-[#F5F5F2]">
      {/* Top Command Bar */}
      <CommandHeader
        assets={assets}
        modelPrAuc={modelPrAuc}
        modelLoaded={modelLoaded}
        driftStatus={driftStatus}
        isTicking={isTicking}
        role={role}
        userEmail={authUser.email}
        demoAuthEnabled={health?.demo_auth_enabled ?? false}
        onRoleChange={handleRoleChange}
        onLogout={handleLogout}
        onStreamTick={handleStreamTick}
        autoStream={autoStream}
        onToggleAutoStream={() => setAutoStream(!autoStream)}
        onOpenBatchUpload={() => setBatchDrawerOpen(true)}
      />

      {errorBanner && (
        <div
          role="alert"
          className="bg-red-50 border-b border-red-200 px-5 py-2.5 text-xs font-mono text-red-800 flex items-center justify-between gap-3"
        >
          <div className="flex items-center gap-2">
            <AlertCircle className="w-4 h-4 text-[#DC2626] shrink-0" />
            <span>{errorBanner}</span>
          </div>
          <button
            onClick={() => setErrorBanner(null)}
            aria-label="Dismiss error"
            className="text-red-600 hover:text-red-900 p-0.5 cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {/* Main Asymmetric Split-Pane Workspace */}
      <main className="flex-1 p-5 sm:p-6 lg:p-7 grid grid-cols-1 lg:grid-cols-12 gap-6 lg:gap-7 max-w-[1800px] w-full mx-auto">
        {/* Left Pane (62% width on desktop) — Fleet Telemetry Matrix + Waveform + Triage */}
        <section className="lg:col-span-7 xl:col-span-8 flex flex-col space-y-6 lg:space-y-7 min-w-0">
          {/* Fleet Telemetry Matrix */}
          <FleetMatrix
            assets={assets}
            selectedAsset={selectedAsset}
            onSelectAsset={setSelectedAsset}
          />

          {/* Multi-Sensor Telemetry Waveform Chart */}
          <TelemetryTrendChart selectedAsset={selectedAsset} refreshTrigger={ticketRefreshTrigger} />

          {/* Maintenance Ticket Triage Queue */}
          <TicketTriageQueue
            role={role}
            refreshTrigger={ticketRefreshTrigger}
            onTicketResolved={() => {
              void loadData();
              setTicketRefreshTrigger(t => t + 1);
            }}
          />
        </section>

        {/* Right Pane (38% width on desktop) — Sticky Diagnostics & SHAP Inspector */}
        <section className="lg:col-span-5 xl:col-span-4 lg:sticky lg:top-6 lg:self-start lg:max-h-[calc(100vh-3rem)] lg:overflow-y-auto rounded-xl">
          <DiagnosticsInspector
            selectedAsset={selectedAsset}
            onPredictionCompleted={() => {
              loadData();
              setTicketRefreshTrigger(t => t + 1);
            }}
          />
        </section>
      </main>

      {/* Batch CSV Upload Drawer */}
      <BatchUploadDrawer
        isOpen={batchDrawerOpen}
        onClose={() => setBatchDrawerOpen(false)}
        onVehiclePromoted={(assetCode) => {
          void loadData(assetCode);
          setTicketRefreshTrigger(t => t + 1);
        }}
      />
    </div>
  );
}

export default App;
