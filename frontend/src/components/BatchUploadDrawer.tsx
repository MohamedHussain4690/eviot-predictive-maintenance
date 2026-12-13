import React, { useState, useRef, useEffect } from 'react';
import { predictBatchCsv } from '../lib/api';
import { getFailureModeBadgeStyle } from '../lib/risk';
import { X, Upload, FileText, AlertTriangle, CheckCircle2, ShieldAlert, Download } from 'lucide-react';

interface BatchUploadDrawerProps {
  isOpen: boolean;
  onClose: () => void;
}

interface BatchResults {
  totalRows: number;
  criticalAlerts: number;
  avgFleetRul: number;
  highRiskAssets: Array<{
    asset_code: string;
    failure_probability: number;
    risk_tier: string;
    predicted_failure_mode: string;
    estimated_rul_hours: number;
  }>;
}

export const BatchUploadDrawer: React.FC<BatchUploadDrawerProps> = ({ isOpen, onClose }) => {
  const [file, setFile] = useState<File | null>(null);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [results, setResults] = useState<BatchResults | null>(null);
  const dragRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (isOpen) {
      setFile(null);
      setResults(null);
    }
  }, [isOpen]);

  if (!isOpen) return null;

  const handleDrag = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragging(e.type === 'dragenter' || e.type === 'dragover');
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      const droppedFile = e.dataTransfer.files[0];
      if (droppedFile.name.endsWith('.csv')) {
        setFile(droppedFile);
      } else {
        alert('Please drop a .csv file only.');
      }
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const selectedFile = e.target.files[0];
      if (selectedFile.name.endsWith('.csv')) {
        setFile(selectedFile);
      } else {
        alert('Please select a .csv file only.');
      }
    }
  };

  const uploadCsvFile = async (targetFile: File) => {
    setUploading(true);
    try {
      const res = await predictBatchCsv(targetFile);
      setResults(res);
    } catch (err) {
      console.error('Batch prediction failed:', err);
      alert('Failed to process batch CSV. Ensure the file format matches expected sensor columns.');
    } finally {
      setUploading(false);
    }
  };

  const handleUpload = async () => {
    if (!file) return;
    await uploadCsvFile(file);
  };

  const handleSampleLoad = async () => {
    const sampleData = [
      { asset_code: 'EV-FLT-101', battery_soh_pct: 72, battery_soc_pct: 45, cell_temp_c: 62, ambient_temp_c: 28, charge_cycles: 520, motor_temp_c: 75, motor_rpm: 4200, motor_torque_nm: 240, inverter_efficiency_pct: 86, vibration_rms_mms: 6.8, brake_pad_wear_pct: 80, tire_pressure_psi: 30, odometer_km: 65000 },
      { asset_code: 'EV-FLT-102', battery_soh_pct: 88, battery_soc_pct: 82, cell_temp_c: 35, ambient_temp_c: 24, charge_cycles: 180, motor_temp_c: 42, motor_rpm: 2800, motor_torque_nm: 150, inverter_efficiency_pct: 94, vibration_rms_mms: 1.9, brake_pad_wear_pct: 25, tire_pressure_psi: 33, odometer_km: 32000 },
      { asset_code: 'EV-FLT-103', battery_soh_pct: 68, battery_soc_pct: 28, cell_temp_c: 68, ambient_temp_c: 30, charge_cycles: 650, motor_temp_c: 82, motor_rpm: 4800, motor_torque_nm: 280, inverter_efficiency_pct: 82, vibration_rms_mms: 8.2, brake_pad_wear_pct: 88, tire_pressure_psi: 28, odometer_km: 78000 },
      { asset_code: 'EV-FLT-104', battery_soh_pct: 91, battery_soc_pct: 90, cell_temp_c: 32, ambient_temp_c: 22, charge_cycles: 120, motor_temp_c: 38, motor_rpm: 2200, motor_torque_nm: 110, inverter_efficiency_pct: 95, vibration_rms_mms: 1.4, brake_pad_wear_pct: 15, tire_pressure_psi: 34, odometer_km: 21000 },
      { asset_code: 'EV-FLT-105', battery_soh_pct: 75, battery_soc_pct: 35, cell_temp_c: 58, ambient_temp_c: 26, charge_cycles: 400, motor_temp_c: 68, motor_rpm: 3600, motor_torque_nm: 200, inverter_efficiency_pct: 88, vibration_rms_mms: 4.5, brake_pad_wear_pct: 55, tire_pressure_psi: 31, odometer_km: 48000 },
      { asset_code: 'EV-FLT-106', battery_soh_pct: 84, battery_soc_pct: 70, cell_temp_c: 42, ambient_temp_c: 23, charge_cycles: 250, motor_temp_c: 48, motor_rpm: 3100, motor_torque_nm: 160, inverter_efficiency_pct: 92, vibration_rms_mms: 2.5, brake_pad_wear_pct: 35, tire_pressure_psi: 32, odometer_km: 38000 },
      { asset_code: 'EV-FLT-107', battery_soh_pct: 62, battery_soc_pct: 22, cell_temp_c: 72, ambient_temp_c: 29, charge_cycles: 720, motor_temp_c: 88, motor_rpm: 5200, motor_torque_nm: 310, inverter_efficiency_pct: 79, vibration_rms_mms: 9.5, brake_pad_wear_pct: 92, tire_pressure_psi: 27, odometer_km: 85000 },
      { asset_code: 'EV-FLT-108', battery_soh_pct: 89, battery_soc_pct: 78, cell_temp_c: 38, ambient_temp_c: 25, charge_cycles: 200, motor_temp_c: 45, motor_rpm: 3000, motor_torque_nm: 140, inverter_efficiency_pct: 93, vibration_rms_mms: 2.1, brake_pad_wear_pct: 28, tire_pressure_psi: 33, odometer_km: 28000 },
    ];

    const csvContent = [
      Object.keys(sampleData[0]).join(','),
      ...sampleData.map(row => Object.values(row).join(','))
    ].join('\n');

    const blob = new Blob([csvContent], { type: 'text/csv' });
    const sampleFile = new File([blob], 'sample_fleet_telemetry.csv', { type: 'text/csv' });
    setFile(sampleFile);
    await uploadCsvFile(sampleFile);
  };

  const UploadZone = () => (
    <div
      ref={dragRef}
      className={`relative border-2 border-dashed rounded-xl p-10 text-center transition-all ${
        dragging ? 'bg-emerald-50 border-emerald-400' : 'bg-neutral-50 border-neutral-300 hover:border-neutral-400'
      }`}
      onDragEnter={handleDrag}
      onDragLeave={handleDrag}
      onDragOver={handleDrag}
      onDrop={handleDrop}
    >
      <input
        type="file"
        accept=".csv"
        onChange={handleFileChange}
        className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
        disabled={uploading}
      />
      <Upload className="w-12 h-12 mx-auto mb-3 text-neutral-400" />
      <h3 className="font-bold text-neutral-900 text-sm">DROP FLEET TELEMETRY CSV HERE</h3>
      <p className="text-xs text-neutral-500 mt-1">Or click to select .csv file</p>

      <div className="mt-4 flex items-center justify-center gap-4 text-[11px] text-neutral-500">
        <span className="flex items-center gap-1"><CheckCircle2 className="w-3 h-3" /> .csv only</span>
        <span className="flex items-center gap-1"><AlertTriangle className="w-3 h-3" /> Max 5MB</span>
      </div>

      <button
        type="button"
        onClick={handleSampleLoad}
        disabled={uploading}
        className="relative z-10 mt-6 inline-flex items-center gap-2 bg-white border border-neutral-300 hover:bg-neutral-50 text-neutral-800 px-4 py-2 rounded-lg text-xs font-bold transition-colors cursor-pointer disabled:opacity-50"
      >
        <Download className="w-3.5 h-3.5" />
        LOAD SAMPLE FLEET CSV (8 Assets)
      </button>

      {file && (
        <div className="mt-4 p-3 bg-neutral-100 border border-neutral-200 rounded-lg flex items-center justify-between text-[11px]">
          <div className="flex items-center gap-2">
            <FileText className="w-4 h-4 text-neutral-600" />
            <span className="font-mono truncate max-w-[200px]">{file.name}</span>
          </div>
          <span className="text-neutral-600">{(file.size / 1024).toFixed(1)} KB</span>
        </div>
      )}
    </div>
  );

  const UploadButton = () => (
    <button
      onClick={handleUpload}
      disabled={!file || uploading}
      className="w-full py-3 rounded-lg text-xs font-bold transition-all bg-[#111214] text-white hover:bg-neutral-900 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
    >
      {uploading ? (
        <span className="flex items-center justify-center gap-2">
          <svg className="animate-spin h-4 w-4" viewBox="0 0 24 24"><circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none"/><path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"/></svg>
          PROCESSING BATCH...
        </span>
      ) : (
        <span className="flex items-center justify-center gap-2">
          <ShieldAlert className="w-4 h-4" />
          RUN BATCH DIAGNOSTICS
        </span>
      )}
    </button>
  );

  const ResultsSummary = ({ data }: { data: BatchResults }) => (
    <div className="space-y-4 animate-fade-in">
      <div className="grid grid-cols-4 gap-3">
        <div className="bg-neutral-50 border border-neutral-200 p-4 rounded-lg text-center">
          <div className="text-2xl font-bold font-mono text-neutral-900">{data.totalRows}</div>
          <div className="text-[11px] text-neutral-600 uppercase">TOTAL ROWS SCORED</div>
        </div>
        <div className="bg-red-50 border border-red-200 p-4 rounded-lg text-center">
          <div className="text-2xl font-bold font-mono text-red-600">{data.criticalAlerts}</div>
          <div className="text-[11px] text-red-600 uppercase">CRITICAL ALERTS</div>
        </div>
        <div className="bg-emerald-50 border border-emerald-200 p-4 rounded-lg text-center">
          <div className="text-2xl font-bold font-mono text-emerald-700">{data.avgFleetRul.toFixed(0)}h</div>
          <div className="text-[11px] text-emerald-700 uppercase">AVG FLEET RUL</div>
        </div>
        <div className="bg-blue-50 border border-blue-200 p-4 rounded-lg text-center">
          <div className="text-2xl font-bold font-mono text-blue-700">
            {data.totalRows > 0 ? Math.round((data.criticalAlerts / data.totalRows) * 100) : 0}%
          </div>
          <div className="text-[11px] text-blue-700 uppercase">CRITICAL RATE</div>
        </div>
      </div>

      {data.highRiskAssets.length > 0 && (
        <div>
          <h4 className="text-sm font-bold font-mono text-neutral-900 mb-3 flex items-center gap-2">
            <ShieldAlert className="w-4 h-4 text-red-500" />
            HIGH-RISK ANOMALY TABLE
          </h4>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead>
                <tr className="border-b border-neutral-300 text-neutral-600 uppercase tracking-wider">
                  <th className="py-2 px-3 font-semibold">Asset</th>
                  <th className="py-2 px-3 font-semibold">Risk %</th>
                  <th className="py-2 px-3 font-semibold">Tier</th>
                  <th className="py-2 px-3 font-semibold">Failure Mode</th>
                  <th className="py-2 px-3 font-semibold">RUL (hrs)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-neutral-200">
                {data.highRiskAssets.map((asset, idx) => (
                  <tr key={idx} className="hover:bg-red-50 transition-colors">
                    <td className="py-2 px-3 align-middle font-bold text-neutral-900 whitespace-nowrap">{asset.asset_code}</td>
                    <td className="py-2 px-3 align-middle text-red-600 font-bold whitespace-nowrap">{(asset.failure_probability * 100).toFixed(1)}%</td>
                    <td className="py-2 px-3 align-middle whitespace-nowrap">
                      <span className={`px-1.5 py-0.5 rounded text-[10px] font-bold whitespace-nowrap ${
                        asset.risk_tier === 'CRITICAL' ? 'bg-red-100 text-red-600' :
                        asset.risk_tier === 'WARNING' ? 'bg-amber-100 text-amber-600' :
                        'bg-emerald-100 text-emerald-600'
                      }`}>
                        {asset.risk_tier}
                      </span>
                    </td>
                    <td className="py-2 px-3 align-middle whitespace-nowrap">
                      <span className={`inline-flex items-center px-2 py-0.5 rounded text-[10px] font-semibold border whitespace-nowrap ${getFailureModeBadgeStyle(asset.predicted_failure_mode)}`}>
                        {asset.predicted_failure_mode}
                      </span>
                    </td>
                    <td className="py-2 px-3 align-middle text-neutral-700 whitespace-nowrap">{asset.estimated_rul_hours.toFixed(0)}h</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <div className="flex gap-3 pt-4 border-t border-neutral-200">
        <button
          onClick={onClose}
          className="flex-1 bg-neutral-900 text-white py-2.5 rounded-lg text-xs font-bold hover:bg-neutral-800 transition-colors"
        >
          DONE
        </button>
        <button
          onClick={() => {
            setResults(null);
            setFile(null);
          }}
          className="flex-1 bg-white border border-neutral-300 text-neutral-700 py-2.5 rounded-lg text-xs font-bold hover:bg-neutral-50 transition-colors"
        >
          NEW BATCH
        </button>
      </div>
    </div>
  );

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center">
      <div
        className="absolute inset-0 bg-black/40 backdrop-blur-sm animate-fade-in"
        onClick={onClose}
      />
      <div className="fixed right-0 top-0 bottom-0 w-full max-w-3xl bg-white shadow-2xl animate-slide-in flex flex-col overflow-hidden">
        <div className="bg-[#111214] text-white px-6 py-4 border-b border-white/10 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 bg-emerald-900 rounded-lg flex items-center justify-center">
              <FileText className="w-5 h-5 text-emerald-300" />
            </div>
            <div>
              <h2 className="font-bold text-base font-mono tracking-wide">BATCH CSV DIAGNOSTICS</h2>
              <p className="text-xs text-white/60 font-mono">Upload fleet telemetry CSV → Score all rows → Auto-triage critical alerts</p>
            </div>
          </div>
          <button onClick={onClose} className="text-white/60 hover:text-white p-1 rounded transition-colors">
            <X className="w-5 h-5" />
          </button>
        </div>
        <div className="flex-1 overflow-y-auto p-6 space-y-5 font-mono">
          {!results ? (
            <>
              <UploadZone />
              <UploadButton />
            </>
          ) : (
            <ResultsSummary data={results} />
          )}
        </div>
      </div>
    </div>
  );
};
