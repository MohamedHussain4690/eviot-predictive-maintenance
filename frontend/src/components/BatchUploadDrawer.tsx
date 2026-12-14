import React, { useState, useRef, useEffect, useMemo } from 'react';
import { BatchPredictionItem, BatchResults, ShapDriver } from '../types/telemetry';
import { promoteBatchVehicle, inspectBatchRow, predictBatchCsv } from '../lib/api';
import { getFailureModeBadgeStyle, getRulColorClass, formatRulHours, RUL_MAE_HOURS } from '../lib/risk';
import {
  X,
  Upload,
  FileText,
  AlertTriangle,
  CheckCircle2,
  ShieldAlert,
  Download,
  Search,
  ChevronDown,
  Check,
  Plus,
  Cpu,
} from 'lucide-react';

interface BatchUploadDrawerProps {
  isOpen: boolean;
  onClose: () => void;
  onVehiclePromoted?: (assetCode: string) => void;
}

const MAX_CSV_BYTES = 50 * 1024 * 1024; // 50MB
const MAX_DROPDOWN_OPTIONS = 80;

type TierFilter = 'ALL' | 'CRITICAL' | 'WARNING' | 'HEALTHY';

const RISK_TIER_BADGE: Record<BatchPredictionItem['risk_tier'], string> = {
  CRITICAL: 'bg-red-50 text-[#DC2626] border-red-200',
  WARNING: 'bg-amber-50 text-[#D97706] border-amber-200',
  HEALTHY: 'bg-emerald-50 text-[#059669] border-emerald-200',
};

const RISK_TEXT_COLOR: Record<BatchPredictionItem['risk_tier'], string> = {
  CRITICAL: 'text-[#DC2626]',
  WARNING: 'text-[#D97706]',
  HEALTHY: 'text-[#059669]',
};

export const BatchUploadDrawer: React.FC<BatchUploadDrawerProps> = ({
  isOpen,
  onClose,
  onVehiclePromoted,
}) => {
  const [file, setFile] = useState<File | null>(null);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [results, setResults] = useState<BatchResults | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  // Selective vehicle inspector state
  const [tierFilter, setTierFilter] = useState<TierFilter>('ALL');
  const [searchQuery, setSearchQuery] = useState('');
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const [selectedRowIndices, setSelectedRowIndices] = useState<number[]>([]);
  const [onDemandShap, setOnDemandShap] = useState<Record<number, ShapDriver[]>>({});
  const [inspectingRows, setInspectingRows] = useState<Record<number, boolean>>({});
  const [dispatchingRows, setDispatchingRows] = useState<Record<number, boolean>>({});
  const [dispatchedRows, setDispatchedRows] = useState<Record<number, boolean>>({});

  const dragRef = useRef<HTMLDivElement>(null);
  const selectorRef = useRef<HTMLDivElement>(null);

  const resetInspectorState = () => {
    setTierFilter('ALL');
    setSearchQuery('');
    setDropdownOpen(false);
    setSelectedRowIndices([]);
    setOnDemandShap({});
    setInspectingRows({});
    setDispatchingRows({});
    setDispatchedRows({});
  };

  useEffect(() => {
    if (isOpen) {
      setFile(null);
      setResults(null);
      setErrorMessage(null);
      resetInspectorState();
    }
  }, [isOpen]);

  useEffect(() => {
    if (!isOpen) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        if (dropdownOpen) {
          setDropdownOpen(false);
        } else {
          onClose();
        }
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, dropdownOpen, onClose]);

  useEffect(() => {
    if (!dropdownOpen) return;
    const handleClickOutside = (e: MouseEvent) => {
      if (selectorRef.current && !selectorRef.current.contains(e.target as Node)) {
        setDropdownOpen(false);
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, [dropdownOpen]);

  const filteredOptions = useMemo(() => {
    if (!results) return [];
    const q = searchQuery.trim().toLowerCase();
    return results.vehicles.filter((v) => {
      if (tierFilter !== 'ALL' && v.risk_tier !== tierFilter) return false;
      if (!q) return true;
      const rowCode = `row-${String(v.row_index).padStart(4, '0')}`;
      return (
        v.asset_code.toLowerCase().includes(q) ||
        rowCode.includes(q) ||
        String(v.row_index).includes(q)
      );
    });
  }, [results, tierFilter, searchQuery]);

  const selectedVehicles = useMemo(() => {
    if (!results) return [];
    const byRow = new Map(results.vehicles.map((v) => [v.row_index, v]));
    return selectedRowIndices
      .map((idx) => byRow.get(idx))
      .filter((v): v is BatchPredictionItem => Boolean(v));
  }, [results, selectedRowIndices]);

  if (!isOpen) return null;

  const validateCsvFile = (candidate: File): boolean => {
    if (!candidate.name.toLowerCase().endsWith('.csv')) {
      setErrorMessage('Please select a .csv file only.');
      return false;
    }
    if (candidate.size > MAX_CSV_BYTES) {
      setErrorMessage('CSV file exceeds the maximum 50MB upload limit.');
      return false;
    }
    setErrorMessage(null);
    return true;
  };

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
      if (validateCsvFile(droppedFile)) {
        setFile(droppedFile);
      }
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const selectedFile = e.target.files[0];
      if (validateCsvFile(selectedFile)) {
        setFile(selectedFile);
      }
    }
  };

  const uploadCsvFile = async (targetFile: File) => {
    setUploading(true);
    setErrorMessage(null);
    try {
      const res = await predictBatchCsv(targetFile);
      resetInspectorState();
      setResults(res);
    } catch (err) {
      console.error('Batch prediction failed:', err);
      const message = err instanceof Error ? err.message : 'Failed to process batch CSV.';
      setErrorMessage(`${message} Ensure the file is a valid CSV containing at least one EV telemetry column.`);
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
      { asset_code: 'EV-FLT-101', battery_soh_pct: 48, battery_soc_pct: 16, cell_temp_c: 55, ambient_temp_c: 26, charge_cycles: 1250, motor_temp_c: 66, motor_rpm: 3500, motor_torque_nm: 220, inverter_efficiency_pct: 80, vibration_rms_mms: 3.1, brake_pad_wear_pct: 50, tire_pressure_psi: 31, odometer_km: 125000 },
      { asset_code: 'EV-FLT-102', battery_soh_pct: 92, battery_soc_pct: 82, cell_temp_c: 29, ambient_temp_c: 23, charge_cycles: 140, motor_temp_c: 46, motor_rpm: 2400, motor_torque_nm: 140, inverter_efficiency_pct: 95, vibration_rms_mms: 1.3, brake_pad_wear_pct: 18, tire_pressure_psi: 34, odometer_km: 28000 },
      { asset_code: 'EV-FLT-103', battery_soh_pct: 74, battery_soc_pct: 46, cell_temp_c: 57, ambient_temp_c: 28, charge_cycles: 520, motor_temp_c: 75, motor_rpm: 4000, motor_torque_nm: 245, inverter_efficiency_pct: 86, vibration_rms_mms: 4.5, brake_pad_wear_pct: 66, tire_pressure_psi: 30.5, odometer_km: 64000 },
      { asset_code: 'EV-FLT-104', battery_soh_pct: 94, battery_soc_pct: 88, cell_temp_c: 28, ambient_temp_c: 22, charge_cycles: 110, motor_temp_c: 44, motor_rpm: 2200, motor_torque_nm: 125, inverter_efficiency_pct: 95.5, vibration_rms_mms: 1.1, brake_pad_wear_pct: 14, tire_pressure_psi: 34.5, odometer_km: 21000 },
      { asset_code: 'EV-FLT-105', battery_soh_pct: 73, battery_soc_pct: 44, cell_temp_c: 76, ambient_temp_c: 40, charge_cycles: 460, motor_temp_c: 96, motor_rpm: 4300, motor_torque_nm: 265, inverter_efficiency_pct: 81, vibration_rms_mms: 3.8, brake_pad_wear_pct: 52, tire_pressure_psi: 31, odometer_km: 74000 },
      { asset_code: 'EV-FLT-106', battery_soh_pct: 58, battery_soc_pct: 24, cell_temp_c: 50, ambient_temp_c: 26, charge_cycles: 1020, motor_temp_c: 64, motor_rpm: 3300, motor_torque_nm: 205, inverter_efficiency_pct: 84, vibration_rms_mms: 2.6, brake_pad_wear_pct: 45, tire_pressure_psi: 31.5, odometer_km: 98000 },
      { asset_code: 'EV-FLT-107', battery_soh_pct: 62, battery_soc_pct: 24, cell_temp_c: 68, ambient_temp_c: 29, charge_cycles: 750, motor_temp_c: 84, motor_rpm: 4900, motor_torque_nm: 290, inverter_efficiency_pct: 80, vibration_rms_mms: 8.1, brake_pad_wear_pct: 88, tire_pressure_psi: 28, odometer_km: 108000 },
      { asset_code: 'EV-FLT-108', battery_soh_pct: 91, battery_soc_pct: 78, cell_temp_c: 30, ambient_temp_c: 24, charge_cycles: 170, motor_temp_c: 47, motor_rpm: 2500, motor_torque_nm: 145, inverter_efficiency_pct: 94.5, vibration_rms_mms: 1.5, brake_pad_wear_pct: 20, tire_pressure_psi: 33.8, odometer_km: 31000 },
    ];

    const csvContent = [
      Object.keys(sampleData[0]).join(','),
      ...sampleData.map((row) => Object.values(row).join(',')),
    ].join('\n');

    const blob = new Blob([csvContent], { type: 'text/csv' });
    const sampleFile = new File([blob], 'sample_fleet_telemetry.csv', { type: 'text/csv' });
    setFile(sampleFile);
    await uploadCsvFile(sampleFile);
  };

  const ensureShapDriversLoaded = async (vehicle: BatchPredictionItem) => {
    if (
      vehicle.shap_drivers.length > 0 ||
      onDemandShap[vehicle.row_index]?.length ||
      inspectingRows[vehicle.row_index]
    ) {
      return;
    }

    setInspectingRows((prev) => ({ ...prev, [vehicle.row_index]: true }));
    try {
      const res = await inspectBatchRow({
        asset_code: vehicle.asset_code,
        ...vehicle.telemetry,
      });
      setOnDemandShap((prev) => ({ ...prev, [vehicle.row_index]: res.shap_drivers }));
    } catch (err) {
      console.error('On-demand SHAP inspection failed:', err);
      setErrorMessage(
        err instanceof Error ? err.message : `Failed to inspect SHAP drivers for ${vehicle.asset_code}.`
      );
    } finally {
      setInspectingRows((prev) => ({ ...prev, [vehicle.row_index]: false }));
    }
  };

  const handleToggleVehicle = (vehicle: BatchPredictionItem) => {
    const alreadySelected = selectedRowIndices.includes(vehicle.row_index);
    if (alreadySelected) {
      setSelectedRowIndices((prev) => prev.filter((idx) => idx !== vehicle.row_index));
      return;
    }
    setSelectedRowIndices((prev) => [...prev, vehicle.row_index]);
    void ensureShapDriversLoaded(vehicle);
  };

  const handleRemoveVehicle = (rowIndex: number) => {
    setSelectedRowIndices((prev) => prev.filter((idx) => idx !== rowIndex));
  };

  const handlePromoteVehicle = async (vehicle: BatchPredictionItem) => {
    const drivers = vehicle.shap_drivers.length > 0
      ? vehicle.shap_drivers
      : (onDemandShap[vehicle.row_index] || []);
    const shapSummary = drivers
      .slice(0, 3)
      .map((d) => `${d.feature}=${d.value} (${d.direction})`)
      .join('; ');

    setDispatchingRows((prev) => ({ ...prev, [vehicle.row_index]: true }));
    setErrorMessage(null);
    try {
      const res = await promoteBatchVehicle({
        asset_code: vehicle.asset_code,
        failure_probability: vehicle.failure_probability,
        predicted_failure_mode: vehicle.predicted_failure_mode,
        estimated_rul_hours: vehicle.estimated_rul_hours,
        shap_summary: shapSummary || undefined,
        shap_drivers: drivers,
        telemetry: vehicle.telemetry,
      });
      setDispatchedRows((prev) => ({ ...prev, [vehicle.row_index]: true }));
      onVehiclePromoted?.(res.asset.asset_code);
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : `Failed to promote ${vehicle.asset_code} to live fleet`
      );
    } finally {
      setDispatchingRows((prev) => ({ ...prev, [vehicle.row_index]: false }));
    }
  };

  const renderUploadView = () => (
    <>
      <div
        ref={dragRef}
        className={`relative border-2 border-dashed rounded-xl p-10 text-center transition-all ${
          dragging ? 'bg-emerald-50 border-emerald-400' : 'bg-[#F5F5F2] border-neutral-300 hover:border-neutral-400'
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
          <span className="flex items-center gap-1"><AlertTriangle className="w-3 h-3" /> Max 50MB</span>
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
          <div className="mt-4 p-3 bg-white border border-neutral-200 rounded-lg flex items-center justify-between text-[11px]">
            <div className="flex items-center gap-2">
              <FileText className="w-4 h-4 text-neutral-600" />
              <span className="font-mono truncate max-w-[200px]">{file.name}</span>
            </div>
            <span className="text-neutral-600">{(file.size / 1024).toFixed(1)} KB</span>
          </div>
        )}
      </div>

      <button
        onClick={handleUpload}
        disabled={!file || uploading}
        className="w-full py-3 rounded-lg text-xs font-bold transition-all bg-[#111214] text-white hover:bg-neutral-900 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
      >
        {uploading ? (
          <span className="flex items-center justify-center gap-2">
            <svg className="animate-spin h-4 w-4" viewBox="0 0 24 24">
              <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" />
              <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
            </svg>
            PROCESSING BATCH...
          </span>
        ) : (
          <span className="flex items-center justify-center gap-2">
            <ShieldAlert className="w-4 h-4" />
            RUN BATCH DIAGNOSTICS
          </span>
        )}
      </button>
    </>
  );

  const renderResultsView = (data: BatchResults) => {
    const visibleDropdownOptions = filteredOptions.slice(0, MAX_DROPDOWN_OPTIONS);
    const filterTabs: Array<{ key: TierFilter; label: string; count: number }> = [
      { key: 'ALL', label: 'ALL', count: data.total_rows },
      { key: 'CRITICAL', label: 'CRITICAL', count: data.critical_count },
      { key: 'WARNING', label: 'WARNING', count: data.warning_count },
      { key: 'HEALTHY', label: 'HEALTHY', count: data.healthy_count },
    ];

    const imputedCols = data.imputed_columns ?? [];
    const imputedSet = new Set(imputedCols);

    return (
      <div className="space-y-5 animate-fade-in">
        {/* Non-Blocking Imputation Notice */}
        {imputedCols.length > 0 && (
          <div
            role="status"
            className="flex items-start gap-2.5 px-3.5 py-2.5 rounded-lg bg-amber-50/90 border border-amber-200 text-[11px] font-mono text-amber-900 leading-relaxed"
          >
            <AlertTriangle className="w-4 h-4 text-[#D97706] shrink-0 mt-0.5" />
            <span>
              Scored using available CSV telemetry &bull; Missing columns defaulted to nominal fleet baseline:{' '}
              <strong className="font-semibold text-amber-950">{imputedCols.join(', ')}</strong>
            </span>
          </div>
        )}

        {/* Batch Overview KPI Strip */}
        <div className="space-y-2.5">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <div className="bg-[#F5F5F2] border border-neutral-200 p-3.5 rounded-lg text-center">
              <div className="text-2xl font-bold font-mono text-neutral-900 tabular-nums">{data.total_rows}</div>
              <div className="text-[11px] text-neutral-600 uppercase mt-0.5">TOTAL SCORED</div>
            </div>
            <div className="bg-red-50 border border-red-200 p-3.5 rounded-lg text-center">
              <div className="text-2xl font-bold font-mono text-[#DC2626] tabular-nums">{data.critical_count}</div>
              <div className="text-[11px] text-[#DC2626] uppercase mt-0.5">CRITICAL</div>
            </div>
            <div className="bg-amber-50 border border-amber-200 p-3.5 rounded-lg text-center">
              <div className="text-2xl font-bold font-mono text-[#D97706] tabular-nums">{data.warning_count}</div>
              <div className="text-[11px] text-[#D97706] uppercase mt-0.5">WARNING</div>
            </div>
            <div className="bg-emerald-50 border border-emerald-200 p-3.5 rounded-lg text-center">
              <div className="text-2xl font-bold font-mono text-[#059669] tabular-nums">{data.healthy_count}</div>
              <div className="text-[11px] text-[#059669] uppercase mt-0.5">HEALTHY</div>
            </div>
          </div>

          <div className="flex items-center justify-between text-[11px] font-mono px-3 py-1.5 bg-[#F9F9F7] border border-neutral-200 rounded-lg text-neutral-600">
            <span>BATCH OVERVIEW READY • SELECT SPECIFIC VEHICLES BELOW</span>
            <span className="whitespace-nowrap">
              AVG FLEET RUL: <strong className="text-neutral-900 tabular-nums">~{formatRulHours(data.avg_rul_hours)}h</strong>
            </span>
          </div>
        </div>

        {/* Searchable Multi-Select Vehicle Inspector Bar */}
        <div ref={selectorRef} className="space-y-2.5 relative">
          <div className="flex items-center justify-between gap-2">
            <label
              htmlFor="batch-vehicle-search"
              className="text-xs font-bold font-mono tracking-wider uppercase text-neutral-900"
            >
              SELECT VEHICLES TO INSPECT
            </label>
            {selectedRowIndices.length > 0 && (
              <button
                type="button"
                onClick={() => setSelectedRowIndices([])}
                className="text-[11px] font-mono text-neutral-500 hover:text-neutral-900 underline cursor-pointer"
              >
                Clear Selection ({selectedRowIndices.length})
              </button>
            )}
          </div>

          <div className="flex items-center bg-white border border-neutral-300 rounded-lg focus-within:border-[#111214] focus-within:ring-1 focus-within:ring-[#111214] transition-all">
            <Search className="w-4 h-4 text-neutral-400 ml-3 shrink-0" />
            <input
              id="batch-vehicle-search"
              type="text"
              value={searchQuery}
              onFocus={() => setDropdownOpen(true)}
              onChange={(e) => {
                setSearchQuery(e.target.value);
                setDropdownOpen(true);
              }}
              placeholder="Search by asset code or row # (e.g. EV-FLT-103 or ROW-0014)..."
              className="w-full px-2.5 py-2.5 text-xs font-mono text-neutral-900 placeholder:text-neutral-400 bg-transparent focus:outline-none"
            />
            <button
              type="button"
              onClick={() => setDropdownOpen((o) => !o)}
              aria-label="Toggle vehicle selector dropdown"
              className="px-3 py-2 text-neutral-500 hover:text-neutral-900 border-l border-neutral-200 cursor-pointer flex items-center gap-1 text-[11px] font-mono whitespace-nowrap"
            >
              <span>{dropdownOpen ? 'Close' : 'Browse'}</span>
              <ChevronDown className={`w-3.5 h-3.5 transition-transform ${dropdownOpen ? 'rotate-180' : ''}`} />
            </button>
          </div>

          {dropdownOpen && (
            <div className="absolute left-0 right-0 z-30 mt-1 bg-white border border-neutral-300 rounded-xl shadow-xl overflow-hidden">
              {/* Quick tier pills inside dropdown */}
              <div className="p-2 bg-[#F5F5F2] border-b border-neutral-200 flex flex-wrap items-center justify-between gap-2">
                <div className="inline-flex items-center gap-1 flex-wrap">
                  {filterTabs.map((tab) => (
                    <button
                      key={tab.key}
                      type="button"
                      onClick={() => setTierFilter(tab.key)}
                      className={`px-2 py-1 rounded text-[10px] font-mono whitespace-nowrap transition-colors cursor-pointer ${
                        tierFilter === tab.key
                          ? 'bg-[#111214] text-white font-bold'
                          : 'bg-white text-neutral-600 border border-neutral-200 hover:text-neutral-900'
                      }`}
                    >
                      {tab.label} ({tab.count})
                    </button>
                  ))}
                </div>
                <span className="text-[10px] font-mono text-neutral-500 whitespace-nowrap">
                  {filteredOptions.length} matching
                </span>
              </div>

              {/* Selectable options list */}
              <div className="max-h-60 overflow-y-auto divide-y divide-neutral-100">
                {visibleDropdownOptions.length === 0 ? (
                  <div className="p-4 text-center text-xs font-mono text-neutral-500">
                    No vehicles match "{searchQuery}" under {tierFilter}.
                  </div>
                ) : (
                  visibleDropdownOptions.map((v) => {
                    const isSelected = selectedRowIndices.includes(v.row_index);
                    return (
                      <button
                        key={`${v.row_index}-${v.asset_code}`}
                        type="button"
                        onClick={() => handleToggleVehicle(v)}
                        className={`w-full px-3.5 py-2.5 text-left flex items-center justify-between gap-3 text-xs font-mono transition-colors cursor-pointer ${
                          isSelected ? 'bg-neutral-100' : 'hover:bg-neutral-50'
                        }`}
                      >
                        <div className="flex items-center gap-2.5 min-w-0">
                          <span
                            className={`w-4 h-4 rounded border flex items-center justify-center shrink-0 ${
                              isSelected
                                ? 'bg-[#111214] border-[#111214] text-white'
                                : 'border-neutral-300 bg-white'
                            }`}
                          >
                            {isSelected && <Check className="w-3 h-3" />}
                          </span>
                          <span className="font-bold text-neutral-900 whitespace-nowrap">{v.asset_code}</span>
                          <span className="text-[10px] text-neutral-400 whitespace-nowrap">
                            ROW-{String(v.row_index).padStart(4, '0')}
                          </span>
                        </div>

                        <div className="flex items-center gap-2 shrink-0">
                          <span className={`font-bold tabular-nums ${RISK_TEXT_COLOR[v.risk_tier]}`}>
                            {(v.failure_probability * 100).toFixed(1)}%
                          </span>
                          <span
                            className={`px-1.5 py-0.5 rounded text-[10px] font-bold border whitespace-nowrap ${RISK_TIER_BADGE[v.risk_tier]}`}
                          >
                            {v.risk_tier}
                          </span>
                          <span className="text-[11px] text-neutral-500 tabular-nums whitespace-nowrap w-14 text-right">
                            ~{formatRulHours(v.estimated_rul_hours)}h
                          </span>
                        </div>
                      </button>
                    );
                  })
                )}
              </div>

              {filteredOptions.length > MAX_DROPDOWN_OPTIONS && (
                <div className="px-3 py-1.5 bg-[#F5F5F2] border-t border-neutral-200 text-[10px] font-mono text-neutral-500 text-right">
                  Showing first {MAX_DROPDOWN_OPTIONS} of {filteredOptions.length} — refine search to narrow
                </div>
              )}
            </div>
          )}

          {/* Selected Inspection Chips */}
          {selectedVehicles.length > 0 && (
            <div className="flex flex-wrap gap-2 pt-1">
              {selectedVehicles.map((v) => (
                <span
                  key={`chip-${v.row_index}`}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#111214] text-white text-[11px] font-mono"
                >
                  <span className="font-bold">{v.asset_code}</span>
                  <span className="text-white/60">({(v.failure_probability * 100).toFixed(0)}%)</span>
                  <button
                    type="button"
                    onClick={() => handleRemoveVehicle(v.row_index)}
                    aria-label={`Remove ${v.asset_code} chip`}
                    className="text-white/60 hover:text-white cursor-pointer"
                  >
                    <X className="w-3 h-3" />
                  </button>
                </span>
              ))}
            </div>
          )}
        </div>

        {/* Selected Vehicle Diagnostic Cards (ONLY rendered on demand) */}
        {selectedVehicles.length === 0 ? (
          <div className="border-2 border-dashed border-neutral-200 bg-[#F5F5F2]/70 rounded-xl p-8 text-center space-y-2">
            <Cpu className="w-7 h-7 mx-auto text-neutral-400" />
            <p className="text-xs font-mono text-neutral-600 max-w-md mx-auto leading-relaxed">
              Select one or more vehicles from the dropdown above to inspect full SHAP diagnostics and telemetry.
            </p>
          </div>
        ) : (
          <div className="space-y-4">
            {selectedVehicles.map((vehicle) => {
              const drivers =
                vehicle.shap_drivers.length > 0
                  ? vehicle.shap_drivers
                  : (onDemandShap[vehicle.row_index] || []);
              const isInspecting = Boolean(inspectingRows[vehicle.row_index]);
              const isDispatching = Boolean(dispatchingRows[vehicle.row_index]);
              const isDispatched = Boolean(dispatchedRows[vehicle.row_index]);
              const maxImpact = Math.max(...drivers.map((d) => d.impact), 0.01);
              const rulColor = getRulColorClass(vehicle.risk_tier, vehicle.estimated_rul_hours, 'light');

              const telemetryMetrics = [
                { key: 'battery_soh_pct', label: 'Battery SoH', value: `${vehicle.telemetry.battery_soh_pct.toFixed(1)}%` },
                { key: 'battery_soc_pct', label: 'Battery SoC', value: `${vehicle.telemetry.battery_soc_pct.toFixed(1)}%` },
                { key: 'cell_temp_c', label: 'Cell Temp', value: `${vehicle.telemetry.cell_temp_c.toFixed(1)}°C` },
                { key: 'motor_temp_c', label: 'Motor Temp', value: `${vehicle.telemetry.motor_temp_c.toFixed(1)}°C` },
                { key: 'vibration_rms_mms', label: 'Vibration', value: `${vehicle.telemetry.vibration_rms_mms.toFixed(2)} mm/s` },
                { key: 'brake_pad_wear_pct', label: 'Brake Wear', value: `${vehicle.telemetry.brake_pad_wear_pct.toFixed(1)}%` },
              ];
              const odometerImputed = imputedSet.has('odometer_km');

              return (
                <article
                  key={`card-${vehicle.row_index}`}
                  className="bg-white border border-neutral-200 rounded-xl shadow-sm overflow-hidden"
                >
                  {/* 1. Card Header */}
                  <div className="px-4 py-3.5 bg-[#F9F9F7] border-b border-neutral-200 flex flex-wrap items-center justify-between gap-3">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono font-bold text-sm text-neutral-900 whitespace-nowrap">
                        {vehicle.asset_code}
                      </span>
                      <span className="text-[10px] font-mono text-neutral-400 whitespace-nowrap">
                        #ROW-{String(vehicle.row_index).padStart(4, '0')}
                      </span>
                      <span
                        className={`inline-flex items-center px-2 py-0.5 rounded text-[10px] font-bold border whitespace-nowrap ${RISK_TIER_BADGE[vehicle.risk_tier]}`}
                      >
                        {vehicle.risk_tier}
                      </span>
                      <span
                        className={`inline-flex items-center px-2 py-0.5 rounded text-[10px] font-semibold border whitespace-nowrap ${getFailureModeBadgeStyle(
                          vehicle.predicted_failure_mode
                        )}`}
                      >
                        {vehicle.predicted_failure_mode}
                      </span>
                    </div>

                    <div className="flex items-center gap-3">
                      <div className="text-right">
                        <div className="text-[10px] font-mono text-neutral-500 uppercase">RISK</div>
                        <div className={`text-sm font-bold font-mono tabular-nums ${RISK_TEXT_COLOR[vehicle.risk_tier]}`}>
                          {(vehicle.failure_probability * 100).toFixed(1)}%
                        </div>
                      </div>
                      <div className="text-right border-l border-neutral-200 pl-3">
                        <div className="text-[10px] font-mono text-neutral-500 uppercase">EST. RUL</div>
                        <div className={`text-sm font-bold font-mono tabular-nums ${rulColor}`}>
                          ~{formatRulHours(vehicle.estimated_rul_hours)} hrs
                        </div>
                        <div className="text-[10px] font-mono text-neutral-400 tabular-nums">
                          ±{RUL_MAE_HOURS}h MAE
                        </div>
                      </div>
                      <button
                        type="button"
                        onClick={() => handleRemoveVehicle(vehicle.row_index)}
                        aria-label={`Remove ${vehicle.asset_code} diagnostic card`}
                        className="ml-1 p-1 rounded text-neutral-400 hover:text-neutral-900 hover:bg-neutral-200/60 transition-colors cursor-pointer"
                      >
                        <X className="w-4 h-4" />
                      </button>
                    </div>
                  </div>

                  {/* 2. Sensor Telemetry 3x2 Grid */}
                  <div className="p-4 space-y-4">
                    <div>
                      <div className="flex items-center justify-between text-[10px] font-mono uppercase tracking-wider text-neutral-500 mb-2">
                        <span>Sensor Telemetry Snapshot</span>
                        <span>
                          ODO: {Math.round(vehicle.telemetry.odometer_km).toLocaleString()} km
                          {odometerImputed && (
                            <span className="ml-1 text-amber-700 font-semibold lowercase">(est.)</span>
                          )}
                        </span>
                      </div>
                      <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
                        {telemetryMetrics.map((m) => {
                          const isEstimated = imputedSet.has(m.key);
                          return (
                            <div
                              key={m.key}
                              className="bg-[#F5F5F2] border border-neutral-200/80 rounded-lg px-3 py-2"
                            >
                              <div className="flex items-center justify-between gap-1 text-[10px] font-mono text-neutral-500 uppercase">
                                <span>{m.label}</span>
                                {isEstimated && (
                                  <span
                                    title="Baseline nominal default (column absent in CSV)"
                                    className="text-amber-700 font-semibold lowercase"
                                  >
                                    (est.)
                                  </span>
                                )}
                              </div>
                              <div className="text-xs font-bold font-mono text-neutral-900 tabular-nums mt-0.5">
                                {m.value}
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </div>

                    {/* 3. Full Bidirectional SHAP Risk Drivers (Top 4) */}
                    <div>
                      <div className="flex items-center justify-between mb-2">
                        <span className="text-[10px] font-mono font-bold uppercase tracking-wider text-neutral-600">
                          Top 4 SHAP Risk Drivers
                        </span>
                        <span className="text-[10px] font-mono text-neutral-400">
                          TreeExplainer (XGBoost)
                        </span>
                      </div>

                      {isInspecting ? (
                        <div className="p-3 bg-[#F5F5F2] border border-neutral-200 rounded-lg text-xs font-mono text-neutral-600">
                          Computing SHAP attribution...
                        </div>
                      ) : drivers.length === 0 ? (
                        <div className="p-3 bg-[#F5F5F2] border border-neutral-200 rounded-lg text-xs font-mono text-neutral-500">
                          No SHAP drivers returned for this row.
                        </div>
                      ) : (
                        <div className="space-y-2">
                          {drivers.map((driver, idx) => {
                            const isRisky = driver.direction === 'increases_risk';
                            const barWidth = Math.min(100, Math.max(12, (driver.impact / maxImpact) * 100));
                            return (
                              <div
                                key={`${driver.feature}-${idx}`}
                                className="bg-[#F9F9F7] border border-neutral-200 rounded-lg px-3 py-2 space-y-1.5"
                              >
                                <div className="flex items-center justify-between text-xs font-mono">
                                  <span className="font-semibold text-neutral-900">{driver.feature}</span>
                                  <span className="text-neutral-500">
                                    Val: <strong className="text-neutral-900 tabular-nums">{driver.value}</strong>
                                  </span>
                                </div>
                                <div className="flex items-center gap-2">
                                  <div className="flex-1 bg-neutral-200 h-2 rounded-full overflow-hidden flex">
                                    <div
                                      className={`h-full rounded-full transition-all duration-300 ${
                                        isRisky ? 'bg-[#DC2626] ml-auto' : 'bg-[#059669]'
                                      }`}
                                      style={{ width: `${barWidth}%` }}
                                    />
                                  </div>
                                  <span
                                    className={`text-[11px] font-bold font-mono tabular-nums w-14 text-right ${
                                      isRisky ? 'text-[#DC2626]' : 'text-[#059669]'
                                    }`}
                                  >
                                    {isRisky ? '+' : '-'}
                                    {Math.abs(driver.impact).toFixed(3)}
                                  </span>
                                </div>
                                <div
                                  className={`text-[10px] font-mono uppercase tracking-tight ${
                                    isRisky ? 'text-[#DC2626]' : 'text-[#059669]'
                                  }`}
                                >
                                  {isRisky ? '▲ INCREASES FAILURE RISK' : '▼ DECREASES FAILURE RISK'}
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  </div>

                  {/* 4. Promote to Live Fleet & Work Order Action Footer */}
                  <div className="px-4 py-3 bg-[#F9F9F7] border-t border-neutral-200 flex flex-wrap items-center justify-between gap-3">
                    <span className="text-[11px] font-mono text-neutral-500">
                      {vehicle.failure_probability >= 0.70
                        ? 'Promotes to Fleet Matrix, Graph & P1 Critical Queue'
                        : vehicle.failure_probability >= 0.40
                        ? 'Promotes to Fleet Matrix, Graph & P2 Warning Queue'
                        : 'Promotes vehicle & telemetry point to Fleet Matrix & Graph'}
                    </span>

                    {isDispatched ? (
                      <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-mono font-bold bg-emerald-50 text-[#059669] border border-emerald-200 whitespace-nowrap">
                        <CheckCircle2 className="w-3.5 h-3.5" />
                        {vehicle.risk_tier === 'HEALTHY'
                          ? 'Added to Live Fleet & Graph ✓'
                          : 'Added to Fleet & Dispatched ✓'}
                      </span>
                    ) : (
                      <button
                        type="button"
                        onClick={() => handlePromoteVehicle(vehicle)}
                        disabled={isDispatching}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-mono font-bold bg-[#111214] text-white hover:bg-neutral-800 transition-colors cursor-pointer disabled:opacity-60 disabled:cursor-not-allowed whitespace-nowrap"
                      >
                        <Plus className="w-3.5 h-3.5" />
                        {isDispatching
                          ? 'Promoting...'
                          : vehicle.risk_tier === 'HEALTHY'
                          ? 'Add to Live Fleet & Graph'
                          : 'Add to Fleet & Dispatch Ticket'}
                      </button>
                    )}
                  </div>
                </article>
              );
            })}
          </div>
        )}

        {/* Drawer Footer Controls */}
        <div className="flex gap-3 pt-4 border-t border-neutral-200">
          <button
            onClick={onClose}
            className="flex-1 bg-neutral-900 text-white py-2.5 rounded-lg text-xs font-bold hover:bg-neutral-800 transition-colors cursor-pointer"
          >
            DONE
          </button>
          <button
            onClick={() => {
              setResults(null);
              setFile(null);
              resetInspectorState();
            }}
            className="flex-1 bg-white border border-neutral-300 text-neutral-700 py-2.5 rounded-lg text-xs font-bold hover:bg-neutral-50 transition-colors cursor-pointer"
          >
            NEW BATCH
          </button>
        </div>
      </div>
    );
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center"
      role="dialog"
      aria-modal="true"
      aria-labelledby="batch-drawer-title"
    >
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
              <h2 id="batch-drawer-title" className="font-bold text-base font-mono tracking-wide">BATCH CSV DIAGNOSTICS</h2>
              <p className="text-xs text-white/60 font-mono">Upload fleet telemetry CSV (up to 50MB) → Inspect selected vehicles</p>
            </div>
          </div>
          <button
            onClick={onClose}
            aria-label="Close batch diagnostics drawer"
            className="text-white/60 hover:text-white p-1 rounded transition-colors cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>
        <div className="flex-1 overflow-y-auto p-6 space-y-5 font-mono">
          {errorMessage && (
            <div role="alert" className="p-3 rounded-lg bg-red-50 border border-red-200 text-xs text-red-700 flex items-center justify-between gap-2">
              <span>{errorMessage}</span>
              <button
                onClick={() => setErrorMessage(null)}
                aria-label="Dismiss batch error"
                className="text-red-500 hover:text-red-800 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
          )}
          {!results ? renderUploadView() : renderResultsView(results)}
        </div>
      </div>
    </div>
  );
};
