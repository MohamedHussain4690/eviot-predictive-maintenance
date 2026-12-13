import React, { useState, useEffect } from 'react';
import { MaintenanceTicket } from '../types/telemetry';
import { getTickets, updateTicket } from '../lib/api';
import { Wrench, ShieldAlert, AlertTriangle, CheckCircle2, UserCheck, Lock, Send, RefreshCw } from 'lucide-react';

interface TicketTriageQueueProps {
  role: 'supervisor' | 'technician';
  refreshTrigger: number;
}

export const TicketTriageQueue: React.FC<TicketTriageQueueProps> = ({ role, refreshTrigger }) => {
  const [tickets, setTickets] = useState<MaintenanceTicket[]>([]);
  const [statusFilter, setStatusFilter] = useState<string>('all');
  const [loading, setLoading] = useState<boolean>(true);
  const [resolvingTicketId, setResolvingTicketId] = useState<string | null>(null);
  const [resolutionNotes, setResolutionNotes] = useState<string>('');

  const loadTickets = async () => {
    try {
      const filter = statusFilter === 'all' ? undefined : statusFilter;
      const data = await getTickets(filter);
      setTickets(data);
    } catch (err) {
      console.error('Failed to load tickets:', err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadTickets();
  }, [statusFilter, refreshTrigger]);

  const handleAssignTech = async (ticketId: string, email: string) => {
    if (role !== 'supervisor') return;
    try {
      await updateTicket(ticketId, { assigned_to: email, status: 'in_progress' });
      await loadTickets();
    } catch (err) {
      console.error('Failed to assign ticket:', err);
    }
  };

  const handleStatusUpdate = async (ticketId: string, newStatus: string, notes?: string) => {
    try {
      await updateTicket(ticketId, {
        status: newStatus,
        resolution_notes: notes !== undefined ? notes : undefined
      });
      setResolvingTicketId(null);
      setResolutionNotes('');
      await loadTickets();
    } catch (err) {
      console.error('Failed to update ticket status:', err);
    }
  };

  const getSeverityBadge = (severity: string) => {
    if (severity === 'P1') {
      return <span className="px-2 py-0.5 rounded text-[11px] font-mono font-bold bg-red-100 text-[#DC2626] border border-red-200">P1 CRITICAL</span>;
    }
    if (severity === 'P2') {
      return <span className="px-2 py-0.5 rounded text-[11px] font-mono font-bold bg-amber-100 text-[#D97706] border border-amber-200">P2 WARNING</span>;
    }
    return <span className="px-2 py-0.5 rounded text-[11px] font-mono font-bold bg-blue-100 text-blue-700 border border-blue-200">P3 ROUTINE</span>;
  };

  const getStatusBadge = (status: string) => {
    if (status === 'resolved') {
      return <span className="px-2 py-0.5 rounded text-[11px] font-mono font-bold bg-emerald-100 text-[#059669]">RESOLVED</span>;
    }
    if (status === 'in_progress') {
      return <span className="px-2 py-0.5 rounded text-[11px] font-mono font-bold bg-purple-100 text-purple-700">IN PROGRESS</span>;
    }
    return <span className="px-2 py-0.5 rounded text-[11px] font-mono font-bold bg-neutral-200 text-neutral-800">OPEN</span>;
  };

  return (
    <div className="bg-white border border-[#111214]/15 rounded-xl shadow-xs overflow-hidden flex flex-col mt-6">
      {/* Header & Filter Tabs */}
      <div className="bg-[#F5F5F2] px-5 py-3 border-b border-[#111214]/10 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3">
        <div>
          <h3 className="text-sm font-bold tracking-wide uppercase text-[#111214] flex items-center gap-2">
            <Wrench className="w-4 h-4 text-[#DC2626]" />
            Maintenance Work Orders // RBAC Triage Queue
          </h3>
          <p className="text-xs text-[#111214]/60 font-mono">Automated P1/P2 work orders & technician dispatch</p>
        </div>

        {/* Status Filter & Role Indicator */}
        <div className="flex items-center gap-3">
          <div className="bg-white border border-[#111214]/10 p-1 rounded-lg flex items-center gap-1 text-xs font-mono">
            {['all', 'open', 'in_progress', 'resolved'].map((f) => (
              <button
                key={f}
                onClick={() => setStatusFilter(f)}
                className={`px-2.5 py-1 rounded uppercase transition-colors ${statusFilter === f ? 'bg-[#111214] text-white font-bold' : 'text-[#111214]/70 hover:text-black'}`}
              >
                {f.replace('_', ' ')}
              </button>
            ))}
          </div>

          <div className="text-[11px] font-mono px-2.5 py-1 bg-neutral-200 text-neutral-800 rounded font-bold">
            ROLE: {role.toUpperCase()}
          </div>
        </div>
      </div>

      {/* Ticket List */}
      <div className="overflow-x-auto">
        {tickets.length === 0 ? (
          <div className="p-8 text-center text-neutral-400 font-mono text-xs">
            {loading ? 'Loading work orders...' : 'No maintenance tickets match the current filter. Fleet operating normally.'}
          </div>
        ) : (
          <table className="w-full text-left border-collapse font-mono text-xs">
            <thead>
              <tr className="border-b border-[#111214]/10 text-[11px] uppercase tracking-wider text-[#111214]/60 bg-[#F9F9F7]">
                <th className="py-3 px-4 font-semibold">Severity / ID</th>
                <th className="py-3 px-4 font-semibold">Asset Code</th>
                <th className="py-3 px-4 font-semibold">Predicted Failure Mode</th>
                <th className="py-3 px-4 font-semibold">SHAP Risk Drivers</th>
                <th className="py-3 px-4 font-semibold">Status</th>
                <th className="py-3 px-4 font-semibold text-right">RBAC Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#111214]/10">
              {tickets.map((ticket) => (
                <tr key={ticket.id} className="hover:bg-neutral-50 transition-colors">
                  <td className="py-3.5 px-4">
                    <div className="space-y-1">
                      {getSeverityBadge(ticket.severity)}
                      <div className="text-[10px] text-neutral-400">#{ticket.id.slice(0, 8)}</div>
                    </div>
                  </td>

                  <td className="py-3.5 px-4 font-bold text-neutral-900">
                    {ticket.asset_code || 'EV-FLT-???'}
                  </td>

                  <td className="py-3.5 px-4">
                    <span className="font-bold text-red-600">{ticket.predicted_failure_mode}</span>
                  </td>

                  <td className="py-3.5 px-4 max-w-xs text-neutral-600 text-[11px] truncate" title={ticket.shap_summary || ''}>
                    {ticket.shap_summary || 'N/A'}
                  </td>

                  <td className="py-3.5 px-4">
                    {getStatusBadge(ticket.status)}
                    {ticket.resolution_notes && (
                      <div className="text-[10px] text-emerald-600 mt-0.5 truncate max-w-[150px]" title={ticket.resolution_notes}>
                        Note: {ticket.resolution_notes}
                      </div>
                    )}
                  </td>

                  <td className="py-3.5 px-4 text-right space-x-2">
                    {/* Supervisor Assignment Control */}
                    {role === 'supervisor' ? (
                      <select
                        value={ticket.assigned_to || ''}
                        onChange={(e) => handleAssignTech(ticket.id, e.target.value)}
                        className="bg-neutral-100 border border-neutral-300 rounded px-2 py-1 text-[11px] font-mono"
                      >
                        <option value="">Assign Tech...</option>
                        <option value="tech@eviot.io">tech@eviot.io</option>
                        <option value="supervisor@eviot.io">supervisor@eviot.io</option>
                      </select>
                    ) : (
                      <span className="inline-flex items-center gap-1 text-[10px] text-neutral-400 bg-neutral-100 px-2 py-1 rounded" title="Supervisor role required to assign tickets">
                        <Lock className="w-3 h-3" /> SUPERVISOR ONLY
                      </span>
                    )}

                    {/* Technician / Supervisor Repair Actions */}
                    {ticket.status === 'open' && (
                      <button
                        onClick={() => handleStatusUpdate(ticket.id, 'in_progress')}
                        className="bg-neutral-900 text-white hover:bg-neutral-800 px-2.5 py-1 rounded text-[11px] font-bold"
                      >
                        START REPAIR
                      </button>
                    )}

                    {ticket.status === 'in_progress' && resolvingTicketId !== ticket.id && (
                      <button
                        onClick={() => setResolvingTicketId(ticket.id)}
                        className="bg-emerald-600 text-white hover:bg-emerald-700 px-2.5 py-1 rounded text-[11px] font-bold"
                      >
                        RESOLVE
                      </button>
                    )}

                    {resolvingTicketId === ticket.id && (
                      <div className="mt-2 flex items-center gap-1 justify-end">
                        <input
                          type="text"
                          placeholder="Resolution notes..."
                          value={resolutionNotes}
                          onChange={(e) => setResolutionNotes(e.target.value)}
                          className="border border-neutral-300 rounded px-2 py-1 text-[11px] w-36"
                        />
                        <button
                          onClick={() => handleStatusUpdate(ticket.id, 'resolved', resolutionNotes)}
                          className="bg-emerald-600 text-white px-2 py-1 rounded text-[11px] font-bold"
                        >
                          SAVE
                        </button>
                      </div>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
};
