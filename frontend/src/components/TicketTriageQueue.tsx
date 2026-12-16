import React, { useState, useEffect, useCallback } from 'react';
import { MaintenanceTicket, UserAccount } from '../types/telemetry';
import { getTickets, getUsers, updateTicket } from '../lib/api';
import { formatShapSummaryChips, getFailureModeBadgeStyle } from '../lib/risk';
import { Wrench, Lock, ChevronDown, ChevronRight, Clock, ClipboardList } from 'lucide-react';

interface TicketTriageQueueProps {
  role: 'supervisor' | 'technician';
  refreshTrigger: number;
  onTicketResolved?: () => void;
}

export const TicketTriageQueue: React.FC<TicketTriageQueueProps> = ({
  role,
  refreshTrigger,
  onTicketResolved,
}) => {
  const [tickets, setTickets] = useState<MaintenanceTicket[]>([]);
  const [users, setUsers] = useState<UserAccount[]>([]);
  const [statusFilter, setStatusFilter] = useState<string>('all');
  const [loading, setLoading] = useState<boolean>(true);
  const [resolvingTicketId, setResolvingTicketId] = useState<string | null>(null);
  const [resolutionNotes, setResolutionNotes] = useState<string>('');
  const [actionError, setActionError] = useState<string | null>(null);
  const [playbookOverrides, setPlaybookOverrides] = useState<Record<string, boolean>>({});

  const loadTickets = useCallback(async () => {
    try {
      const filter = statusFilter === 'all' ? undefined : statusFilter;
      const data = await getTickets(filter);
      setTickets(data);
      setActionError(null);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to load tickets';
      setActionError(msg);
      console.error('Failed to load tickets:', err);
    } finally {
      setLoading(false);
    }
  }, [statusFilter]);

  useEffect(() => {
    getUsers().then(setUsers).catch((err) => console.error('Failed to load users:', err));
  }, [role, refreshTrigger]);

  useEffect(() => {
    loadTickets();
  }, [loadTickets, refreshTrigger]);

  const handleAssignTech = async (ticketId: string, userIdOrEmail: string) => {
    if (role !== 'supervisor') return;
    setActionError(null);
    try {
      await updateTicket(ticketId, {
        assigned_to: userIdOrEmail,
        status: userIdOrEmail ? 'in_progress' : 'open'
      });
      await loadTickets();
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to assign ticket';
      setActionError(msg);
      console.error('Failed to assign ticket:', err);
    }
  };

  const handleStatusUpdate = async (ticketId: string, newStatus: string, notes?: string) => {
    setActionError(null);
    try {
      await updateTicket(ticketId, {
        status: newStatus,
        resolution_notes: notes !== undefined ? notes : undefined
      });
      setResolvingTicketId(null);
      setResolutionNotes('');
      await loadTickets();
      if (newStatus === 'resolved') {
        onTicketResolved?.();
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to update ticket status';
      setActionError(msg);
      console.error('Failed to update ticket status:', err);
    }
  };

  const togglePlaybook = (ticketId: string, currentlyExpanded: boolean) => {
    setPlaybookOverrides((prev) => ({
      ...prev,
      [ticketId]: !currentlyExpanded,
    }));
  };

  const getSeverityBadge = (severity: string) => {
    if (severity === 'P1') {
      return (
        <span className="inline-flex items-center px-2 py-0.5 rounded text-xs font-mono font-semibold bg-red-100 text-[#DC2626] border border-red-200 whitespace-nowrap">
          P1 CRITICAL
        </span>
      );
    }
    if (severity === 'P2') {
      return (
        <span className="inline-flex items-center px-2 py-0.5 rounded text-xs font-mono font-semibold bg-amber-100 text-[#D97706] border border-amber-200 whitespace-nowrap">
          P2 WARNING
        </span>
      );
    }
    return (
      <span className="inline-flex items-center px-2 py-0.5 rounded text-xs font-mono font-semibold bg-blue-100 text-blue-700 border border-blue-200 whitespace-nowrap">
        P3 ROUTINE
      </span>
    );
  };

  const getStatusBadge = (status: string) => {
    if (status === 'resolved') {
      return (
        <span className="inline-flex items-center px-2 py-0.5 rounded text-[11px] font-mono font-semibold bg-emerald-100 text-[#059669] border border-emerald-200 whitespace-nowrap">
          RESOLVED
        </span>
      );
    }
    if (status === 'in_progress') {
      return (
        <span className="inline-flex items-center px-2 py-0.5 rounded text-[11px] font-mono font-semibold bg-blue-100 text-blue-700 border border-blue-200 whitespace-nowrap">
          IN PROGRESS
        </span>
      );
    }
    return (
      <span className="inline-flex items-center px-2 py-0.5 rounded text-[11px] font-mono font-semibold bg-neutral-200 text-neutral-800 border border-neutral-300 whitespace-nowrap">
        OPEN
      </span>
    );
  };

  return (
    <div className="bg-white border border-[#111214]/15 rounded-xl shadow-xs overflow-hidden flex flex-col">
      {/* Header & Filter Tabs */}
      <div className="bg-[#F5F5F2] px-5 sm:px-6 py-4 border-b border-[#111214]/10 flex flex-col 2xl:flex-row 2xl:items-center justify-between gap-3">
        <div className="min-w-0">
          <h3 className="text-xs sm:text-sm font-bold font-display tracking-tight uppercase text-[#111214] flex items-center gap-2 whitespace-nowrap">
            <Wrench className="w-4 h-4 text-[#DC2626] shrink-0" />
            <span>MAINTENANCE WORK ORDERS • RBAC TRIAGE QUEUE</span>
          </h3>
          <p className="text-xs text-[#111214]/60 font-mono mt-0.5">Automated P1/P2 work orders &amp; technician dispatch</p>
        </div>

        {/* Status Filter & Role Indicator */}
        <div className="flex items-center gap-2 shrink-0 flex-wrap sm:flex-nowrap">
          <div className="bg-white border border-[#111214]/10 p-0.5 rounded-lg flex items-center gap-0.5 text-[11px] font-mono shrink-0">
            {['all', 'open', 'in_progress', 'resolved'].map((f) => (
              <button
                key={f}
                onClick={() => setStatusFilter(f)}
                className={`px-2 py-1 rounded uppercase transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  statusFilter === f ? 'bg-[#111214] text-white font-bold' : 'text-[#111214]/70 hover:text-black'
                }`}
              >
                {f.replace('_', ' ')}
              </button>
            ))}
          </div>

          <div className="text-[11px] font-mono px-2.5 py-1 bg-neutral-200 text-neutral-800 rounded font-bold whitespace-nowrap shrink-0">
            ROLE: {role.toUpperCase()}
          </div>
        </div>
      </div>

      {/* Work Order Cards Stack */}
      <div className="p-4 sm:p-5">
        {actionError && (
          <div role="alert" className="mb-3 px-3 py-2 rounded-lg bg-red-50 border border-red-200 text-xs font-mono text-red-700">
            {actionError}
          </div>
        )}
        {tickets.length === 0 ? (
          <div className="p-8 text-center text-neutral-400 font-mono text-xs">
            {loading ? 'Loading work orders...' : 'No maintenance tickets match the current filter. Fleet operating normally.'}
          </div>
        ) : (
          <div className="space-y-3">
            {tickets.map((ticket) => {
              const shapChips = formatShapSummaryChips(ticket.shap_summary, 3);
              const isSupervisor = role === 'supervisor';
              const plan = ticket.remediation_plan;
              const defaultExpanded = ticket.status !== 'resolved';
              const isPlaybookExpanded = playbookOverrides[ticket.id] ?? defaultExpanded;

              return (
                <div
                  key={ticket.id}
                  className="rounded-lg border border-zinc-200/90 bg-white p-4 hover:border-zinc-300 transition-colors"
                >
                  {/* Tier 1: Primary Metadata & RBAC Controls */}
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    {/* Left Cluster */}
                    <div className="flex flex-wrap items-center gap-2.5">
                      {getSeverityBadge(ticket.severity)}
                      <span className="font-display font-bold tracking-tight text-sm text-zinc-900 whitespace-nowrap">
                        {ticket.asset_code || 'EV-FLT-???'}
                      </span>
                      <span
                        className={`inline-flex items-center px-2 py-0.5 rounded text-xs font-mono font-semibold border whitespace-nowrap ${getFailureModeBadgeStyle(
                          ticket.predicted_failure_mode
                        )}`}
                      >
                        {ticket.predicted_failure_mode}
                      </span>
                      <span className="font-mono text-xs text-zinc-400 whitespace-nowrap">
                        #{ticket.id.slice(0, 8)}
                      </span>
                    </div>

                    {/* Right Cluster */}
                    <div className="flex flex-wrap items-center gap-2">
                      {getStatusBadge(ticket.status)}

                      <div
                        className="inline-flex items-center gap-1"
                        title={isSupervisor ? 'Assign technician' : 'Supervisor role required to assign tickets'}
                      >
                        {!isSupervisor && <Lock className="w-3.5 h-3.5 text-zinc-400 shrink-0" />}
                        <select
                          value={ticket.assigned_to || ''}
                          disabled={!isSupervisor}
                          onChange={(e) => handleAssignTech(ticket.id, e.target.value)}
                          className={`border rounded px-2.5 py-1 text-xs font-mono max-w-[165px] ${
                            isSupervisor
                              ? 'bg-neutral-50 border-neutral-300 text-zinc-800 cursor-pointer hover:border-zinc-400'
                              : 'bg-zinc-100 border-zinc-200 text-zinc-400 cursor-not-allowed opacity-80'
                          }`}
                        >
                          <option value="">Assign Tech...</option>
                          {users.length > 0 ? (
                            users.map((u) => (
                              <option key={u.id} value={u.id}>
                                {u.email}
                              </option>
                            ))
                          ) : (
                            <>
                              <option value="tech@eviot.io">tech@eviot.io</option>
                              <option value="supervisor@eviot.io">supervisor@eviot.io</option>
                            </>
                          )}
                        </select>
                      </div>

                      {ticket.status === 'open' && (
                        <button
                          onClick={() => handleStatusUpdate(ticket.id, 'in_progress')}
                          className="bg-neutral-900 text-white hover:bg-neutral-800 px-3 py-1.5 rounded text-xs font-medium whitespace-nowrap cursor-pointer transition-colors"
                        >
                          START REPAIR
                        </button>
                      )}

                      {ticket.status === 'in_progress' && resolvingTicketId !== ticket.id && (
                        <button
                          onClick={() => setResolvingTicketId(ticket.id)}
                          className="bg-emerald-600 text-white hover:bg-emerald-700 px-3 py-1.5 rounded text-xs font-medium whitespace-nowrap cursor-pointer transition-colors"
                        >
                          RESOLVE
                        </button>
                      )}

                      {ticket.status === 'resolved' && (
                        <button
                          onClick={() => handleStatusUpdate(ticket.id, 'open')}
                          className="bg-white border border-zinc-300 text-zinc-700 hover:bg-zinc-50 px-3 py-1.5 rounded text-xs font-medium whitespace-nowrap cursor-pointer transition-colors"
                        >
                          REOPEN
                        </button>
                      )}
                    </div>
                  </div>

                  {/* Inline Resolution Notes Input */}
                  {resolvingTicketId === ticket.id && (
                    <div className="mt-3 pt-2.5 border-t border-zinc-100 flex flex-wrap items-center justify-end gap-2">
                      <input
                        type="text"
                        placeholder="Enter resolution notes..."
                        value={resolutionNotes}
                        onChange={(e) => setResolutionNotes(e.target.value)}
                        className="border border-neutral-300 rounded px-2.5 py-1.5 text-xs font-mono flex-1 min-w-[200px]"
                      />
                      <button
                        onClick={() => handleStatusUpdate(ticket.id, 'resolved', resolutionNotes)}
                        className="bg-emerald-600 text-white hover:bg-emerald-700 px-3 py-1.5 rounded text-xs font-medium whitespace-nowrap cursor-pointer"
                      >
                        SAVE
                      </button>
                      <button
                        onClick={() => {
                          setResolvingTicketId(null);
                          setResolutionNotes('');
                        }}
                        className="bg-white border border-zinc-300 text-zinc-700 hover:bg-zinc-50 px-3 py-1.5 rounded text-xs font-medium whitespace-nowrap cursor-pointer"
                      >
                        CANCEL
                      </button>
                    </div>
                  )}

                  {/* Tier 2: SHAP Root-Cause Drivers & Resolution Note */}
                  <div className="mt-3 pt-2.5 border-t border-zinc-100 flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="text-[11px] font-mono uppercase tracking-wider text-zinc-400 mr-1">
                        ROOT CAUSES:
                      </span>
                      {shapChips.length > 0 ? (
                        shapChips.map((chip, idx) => (
                          <span
                            key={idx}
                            className={`inline-flex items-center text-[11px] font-mono px-2 py-0.5 rounded border whitespace-nowrap ${
                              chip.isRisky
                                ? 'bg-red-50 text-red-700 border-red-200'
                                : 'bg-emerald-50 text-emerald-700 border-emerald-200'
                            }`}
                          >
                            {chip.label}
                          </span>
                        ))
                      ) : (
                        <span className="text-zinc-400 text-xs font-mono">N/A</span>
                      )}
                    </div>

                    {ticket.resolution_notes && (
                      <div className="text-xs text-emerald-700 font-medium">
                        Resolution: {ticket.resolution_notes}
                      </div>
                    )}
                  </div>

                  {/* Tier 3: Prescriptive Repair Playbook */}
                  {plan && (
                    <div className="mt-3 pt-2.5 border-t border-zinc-100">
                      <button
                        type="button"
                        aria-expanded={isPlaybookExpanded}
                        onClick={() => togglePlaybook(ticket.id, isPlaybookExpanded)}
                        className="w-full flex flex-wrap items-center justify-between gap-2 text-left py-1 px-2 -mx-2 rounded-md hover:bg-[#F5F5F2] transition-colors cursor-pointer"
                      >
                        <div className="flex items-center gap-2 min-w-0">
                          {isPlaybookExpanded ? (
                            <ChevronDown className="w-3.5 h-3.5 text-zinc-500 shrink-0" />
                          ) : (
                            <ChevronRight className="w-3.5 h-3.5 text-zinc-500 shrink-0" />
                          )}
                          <ClipboardList className="w-3.5 h-3.5 text-[#111214] shrink-0" />
                          <span className="text-[11px] font-mono font-bold uppercase tracking-wider text-zinc-500 whitespace-nowrap">
                            RECOMMENDED SOLUTION:
                          </span>
                          <span className="text-xs font-semibold text-zinc-900 truncate">
                            {plan.title}
                          </span>
                        </div>

                        <span className="inline-flex items-center gap-1 text-[11px] font-mono font-semibold px-2 py-0.5 rounded bg-[#F5F5F2] border border-zinc-200 text-zinc-700 whitespace-nowrap shrink-0">
                          <Clock className="w-3 h-3 text-zinc-500" />
                          ~{plan.estimated_service_mins} min
                        </span>
                      </button>

                      {isPlaybookExpanded && (
                        <div className="mt-2 bg-[#F5F5F2]/80 border border-zinc-200/80 rounded-lg p-3 space-y-2.5">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="text-[10px] font-mono uppercase tracking-wider text-zinc-500 mr-1">
                              REQUIRED PARTS:
                            </span>
                            {plan.required_parts.map((part, idx) => (
                              <span
                                key={idx}
                                className="inline-flex items-center px-2 py-0.5 rounded bg-white border border-zinc-200 text-[11px] font-mono text-zinc-800 whitespace-nowrap"
                              >
                                {part}
                              </span>
                            ))}
                          </div>

                          <ol className="space-y-1.5 text-xs text-zinc-800 pl-0.5">
                            {plan.steps.map((step, idx) => (
                              <li key={idx} className="flex items-start gap-2">
                                <span className="font-mono text-[11px] font-bold text-[#111214] bg-white border border-zinc-200 rounded w-5 h-5 flex items-center justify-center shrink-0 mt-0.5 tabular-nums">
                                  {idx + 1}
                                </span>
                                <span className="leading-relaxed">{step}</span>
                              </li>
                            ))}
                          </ol>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
