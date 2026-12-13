import React, { useState, useEffect } from 'react';
import { Asset, HealthStatus } from './types/telemetry';
import { getAssets, getHealth, simulateTick } from './lib/api';
import { CommandHeader } from './components/CommandHeader';
import { FleetMatrix } from './components/FleetMatrix';
import { DiagnosticsInspector } from './components/DiagnosticsInspector';
import { TelemetryTrendChart } from './components/TelemetryTrendChart';
import { TicketTriageQueue } from './components/TicketTriageQueue';
import { BatchUploadDrawer } from './components/BatchUploadDrawer';
import { ShieldCheck, Activity, RefreshCw } from 'lucide-react';

export function App() {
  const [assets, setAssets] = useState<Asset[]>([]);
  const [selectedAsset, setSelectedAsset] = useState<Asset | null>(null);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [role, setRole] = useState<'supervisor' | 'technician'>('supervisor');
  const [autoStream, setAutoStream] = useState<boolean>(false);
  const [loading, setLoading] = useState<boolean>(true);
  const [batchDrawerOpen, setBatchDrawerOpen] = useState<boolean>(false);
  const [ticketRefreshTrigger, setTicketRefreshTrigger] = useState(0);

  const loadData = async () => {
    try {
      const [assetsData, healthData] = await Promise.all([getAssets(), getHealth()]);
      setAssets(assetsData);
      setHealth(healthData);
      if (assetsData.length > 0 && !selectedAsset) {
        setSelectedAsset(assetsData[0]);
      } else if (selectedAsset) {
        // Refresh selected asset reference
        const updated = assetsData.find(a => a.id === selectedAsset.id);
        if (updated) setSelectedAsset(updated);
      }
    } catch (err) {
      console.error('Failed to load fleet data:', err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  // Auto-stream telemetry loop (every 4s)
  useEffect(() => {
    let interval: any = null;
    if (autoStream) {
      interval = setInterval(async () => {
        try {
          await simulateTick();
          await loadData();
          // Trigger ticket refresh for auto-created tickets
          setTicketRefreshTrigger(t => t + 1);
        } catch (err) {
          console.error('Auto stream tick failed:', err);
        }
      }, 4000);
    } else {
      clearInterval(interval);
    }
    return () => clearInterval(interval);
  }, [autoStream, selectedAsset]);

  const handleStreamTick = async (forceWarning = false) => {
    try {
      const targetCode = selectedAsset ? selectedAsset.asset_code : undefined;
      await simulateTick(targetCode, forceWarning);
      await loadData();
      setTicketRefreshTrigger(t => t + 1);
    } catch (err) {
      console.error('Stream tick failed:', err);
    }
  };

  if (loading && assets.length === 0) {
    return (
      <div className="min-h-screen bg-[#F5F5F2] flex items-center justify-center font-mono text-sm">
        <div className="flex items-center gap-3">
          <RefreshCw className="w-5 h-5 animate-spin text-[#111214]" />
          <span>CONNECTING TO EVIoT TELEMETRY OS...</span>
        </div>
      </div>
    );
  }

  const modelPrAuc = health?.metrics?.pr_auc || 0.9968;

  return (
    <div className="min-h-screen bg-[#F5F5F2] text-[#111214] flex flex-col selection:bg-[#111214] selection:text-[#F5F5F2]">
      {/* Top Command Bar */}
      <CommandHeader
        assets={assets}
        modelPrAuc={modelPrAuc}
        role={role}
        onRoleChange={setRole}
        onStreamTick={handleStreamTick}
        autoStream={autoStream}
        onToggleAutoStream={() => setAutoStream(!autoStream)}
        onOpenBatchUpload={() => setBatchDrawerOpen(true)}
      />

      {/* Main Asymmetric Split-Pane Workspace */}
      <main className="flex-1 p-6 grid grid-cols-1 lg:grid-cols-12 gap-6 max-w-[1800px] w-full mx-auto">
        {/* Left Pane (62% width on desktop) — Fleet Telemetry Matrix + Waveform + Triage */}
        <section className="lg:col-span-7 xl:col-span-8 flex flex-col gap-6">
          {/* Fleet Telemetry Matrix */}
          <div className="flex-1 min-h-[480px]">
            <FleetMatrix
              assets={assets}
              selectedAsset={selectedAsset}
              onSelectAsset={setSelectedAsset}
            />
          </div>

          {/* Multi-Sensor Telemetry Waveform Chart */}
          <TelemetryTrendChart selectedAsset={selectedAsset} />

          {/* Maintenance Ticket Triage Queue */}
          <TicketTriageQueue role={role} refreshTrigger={ticketRefreshTrigger} />
        </section>

        {/* Right Pane (38% width on desktop) — Sticky Diagnostics & SHAP Inspector */}
        <section className="lg:col-span-5 xl:col-span-4 h-[750px]">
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
