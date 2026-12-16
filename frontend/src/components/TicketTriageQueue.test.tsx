import React from 'react';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { TicketTriageQueue } from './TicketTriageQueue';
import { MaintenanceTicket, UserAccount } from '../types/telemetry';
import * as api from '../lib/api';

vi.mock('../lib/api', () => ({
  getTickets: vi.fn(),
  getUsers: vi.fn(),
  updateTicket: vi.fn(),
}));

const mockUsers: UserAccount[] = [
  { id: 'u-sup', email: 'supervisor@eviot.io', role: 'supervisor' },
  { id: 'u-tech', email: 'tech@eviot.io', role: 'technician' },
];

const openTicket: MaintenanceTicket = {
  id: 'ticket-open-11112222',
  asset_id: 'a-107',
  asset_code: 'EV-FLT-107',
  severity: 'P1',
  predicted_failure_mode: 'Drivetrain',
  shap_summary: 'brake_pad_wear_pct=88.0 (increases_risk); vibration_rms_mms=8.1 (increases_risk)',
  assigned_to: null,
  status: 'open',
  resolution_notes: null,
  remediation_plan: {
    title: 'Traction Motor Bearing & Brake Assembly Overhaul',
    estimated_service_mins: 75,
    required_parts: ['Heavy-Duty Regenerative Brake Pad Kit', 'Drive Axle Bearing Seal'],
    steps: [
      'Remove caliper assemblies and replace worn brake pads.',
      'Inspect drive shaft bearings and rotor runout.',
      'Verify vibration RMS < 1.8 mm/s.',
    ],
  },
  created_at: '2026-12-16T08:00:00Z',
};

const inProgressTicket: MaintenanceTicket = {
  ...openTicket,
  id: 'ticket-prog-33334444',
  asset_code: 'EV-FLT-103',
  severity: 'P2',
  status: 'in_progress',
  assigned_to: 'u-tech',
};

describe('TicketTriageQueue', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(api.getUsers).mockResolvedValue(mockUsers);
    vi.mocked(api.updateTicket).mockResolvedValue({ ...inProgressTicket, status: 'resolved' });
  });

  it('enforces RBAC assignee lock for technician while letting supervisor assign', async () => {
    vi.mocked(api.getTickets).mockResolvedValue([openTicket]);

    const { rerender } = render(
      <TicketTriageQueue role="technician" refreshTrigger={0} onTicketResolved={vi.fn()} />
    );

    await waitFor(() => {
      expect(screen.getByText('EV-FLT-107')).toBeInTheDocument();
    });

    const techSelect = screen.getByRole('combobox') as HTMLSelectElement;
    expect(techSelect).toBeDisabled();
    expect(screen.getByText('P1 CRITICAL')).toBeInTheDocument();
    expect(screen.getByText('Traction Motor Bearing & Brake Assembly Overhaul')).toBeInTheDocument();

    rerender(<TicketTriageQueue role="supervisor" refreshTrigger={0} onTicketResolved={vi.fn()} />);

    const supSelect = screen.getByRole('combobox') as HTMLSelectElement;
    expect(supSelect).not.toBeDisabled();

    fireEvent.change(supSelect, { target: { value: 'u-tech' } });

    await waitFor(() => {
      expect(api.updateTicket).toHaveBeenCalledWith('ticket-open-11112222', {
        assigned_to: 'u-tech',
        status: 'in_progress',
      });
    });
  });

  it('switches status filters and triggers closed-loop resolution callback', async () => {
    const onTicketResolved = vi.fn();
    vi.mocked(api.getTickets).mockResolvedValue([inProgressTicket]);

    render(
      <TicketTriageQueue role="technician" refreshTrigger={0} onTicketResolved={onTicketResolved} />
    );

    await waitFor(() => {
      expect(screen.getByText('P2 WARNING')).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole('button', { name: /^in progress$/i }));
    await waitFor(() => {
      expect(api.getTickets).toHaveBeenCalledWith('in_progress');
    });

    fireEvent.click(screen.getByRole('button', { name: /^RESOLVE$/i }));
    const notesInput = screen.getByPlaceholderText('Enter resolution notes...');
    fireEvent.change(notesInput, { target: { value: 'Replaced pads and verified RMS.' } });
    fireEvent.click(screen.getByRole('button', { name: /^SAVE$/i }));

    await waitFor(() => {
      expect(api.updateTicket).toHaveBeenCalledWith('ticket-prog-33334444', {
        status: 'resolved',
        resolution_notes: 'Replaced pads and verified RMS.',
      });
    });
    expect(onTicketResolved).toHaveBeenCalledTimes(1);
  });
});
