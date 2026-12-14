import React, { useState, useEffect, useRef } from 'react';
import { Asset, HealthStatus } from './types/telemetry';
import { getAssets, getHealth, simulateTick, loginDemoUser } from './lib/api';
import { CommandHeader } from './components/CommandHeader';
import { FleetMatrix } from './components/FleetMatrix';
import { DiagnosticsInspector } from './components/DiagnosticsInspector';
import { TelemetryTrendChart } from './components/TelemetryTrendChart';
import { TicketTriageQueue } from './components/TicketTriageQueue';
import { BatchUploadDrawer } from './components/BatchUploadDrawer';
import { RefreshCw, AlertCircle, X } from 'lucide-react';

export function App() {
  const [assets, setAssets] = useState<Asset[]>([]);
  const [selectedAsset, setSelectedAsset] = useState<Asset | null>(null);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [role, setRole] = useState<'supervisor' | 'technician'>('supervisor');
  const [autoStream, setAutoStream] = useState<boolean>(false);
  const [loading, setLoading] = useState<boolean>(true);
  const [batchDrawerOpen, setBatchDrawerOpen] = useState<boolean>(false);
  const [ticketRefreshTrigger, setTicketRefreshTrigger] = useState(0);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [isTicking, setIsTicking] = useState<boolean>(false);
  const tickInFlightRef = useRef<boolean>(false);

  const loadData = async () => {
    try {
      const [assetsData, healthData] = await Promise.all([getAssets(), getHealth()]);
      setAssets(assetsData);
      setHealth(healthData);
      setErrorBanner(null);
      if (assetsData.length > 0) {
        setSelectedAsset(prev => {
          if (!prev) return assetsData[0];
          return assetsData.find(a => a.id === prev.id) || prev;
        });
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to load fleet data';
      setErrorBanner(msg);
      console.error('Failed to load fleet data:', err);
    } finally {
      setLoading(false);
    }
  };

  const authenticateRole = async (targetRole: 'supervisor' | 'technician') => {
    try {
      if (targetRole === 'supervisor') {
        await loginDemoUser('supervisor@eviot.io', 'supervisor123');
      } else {
        await loginDemoUser('tech@eviot.io', 'tech123');
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to switch authenticated session';
      setErrorBanner(msg);
    }
  };

  const handleRoleChange = async (newRole: 'supervisor' | 'technician') => {
    setRole(newRole);
    await authenticateRole(newRole);
  };

  useEffect(() => {
    authenticateRole('supervisor').finally(() => {
      loadData();
    });
  }, []);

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
  }, [autoStream]);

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
      const msg = err instanceof Error ? err.message : 'Stream tick failed';
      setErrorBanner(msg);
      console.error('Stream tick failed:', err);
    } finally {
      tickInFlightRef.current = false;
      setIsTicking(false);
    }
  };

  if (loading && assets.length === 0) {
    return (
      <div className="min-h-screen bg-[#F5F5F2] flex items-center justify-center font-mono text-sm">
        <div className="flex items-center gap-3">
          <RefreshCw className="w-5 h-5 animate-spin text-[#111214]" />
          <span>CONNECTING TO EVIoT FLEET TELEMETRY...</span>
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
        isTicking={isTicking}
        role={role}
        onRoleChange={handleRoleChange}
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
          <TelemetryTrendChart selectedAsset={selectedAsset} />

          {/* Maintenance Ticket Triage Queue */}
          <TicketTriageQueue role={role} refreshTrigger={ticketRefreshTrigger} />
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
      />
    </div>
  );
}

export default App;
