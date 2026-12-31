import type { PlanState, Role, ScenarioSpec } from './types'

const API_BASE = ((import.meta as any).env?.VITE_API_BASE || '').replace(/\/+$/, '')

async function req<T>(url: string, opts: RequestInit = {}, role: Role = 'planner', user = 'shivam'): Promise<T> {
  const headers: Record<string, string> = {
    'X-User-Role': role,
    'X-User-Name': user,
    ...((opts.headers as Record<string, string>) || {}),
  }
  const fullUrl = url.startsWith('http') ? url : `${API_BASE}${url}`
  const res = await fetch(fullUrl, { ...opts, headers })
  if (!res.ok) {
    let msg = `HTTP ${res.status}`
    try {
      const data = await res.json()
      msg = data.detail || msg
    } catch {
      // ignore parse failure
    }
    throw new Error(msg)
  }
  return res.json() as Promise<T>
}

export const api = {
  health: () =>
    req<{
      status: string
      llm_provider: string
      gemini_configured: boolean
      model_small?: string
      model_main?: string
      shadow_mode: boolean
      synthetic_data: boolean
    }>('/api/health'),
  setLLMProvider: (provider: 'mock' | 'gemini', role: Role, user: string) =>
    req<{
      llm_provider: string
      gemini_configured: boolean
      model_small?: string
      model_main?: string
    }>(
      '/api/llm/provider',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ provider }),
      },
      role,
      user,
    ),
  getCurrentPlan: () => req<PlanState>('/api/plan/current'),
  parsePlan: (requestText: string) =>
    req<{ spec: ScenarioSpec; assumptions: string[]; provider: string; new_flavor_skus: string[] }>('/api/plan/parse', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ request_text: requestText }),
    }),
  runPlan: (requestText: string, spec: ScenarioSpec, injectFault?: string) =>
    req<PlanState>('/api/plan/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ request_text: requestText, spec, inject_fault: injectFault || null }),
    }),
  eventAction: (
    eventId: string,
    body: { retailer: string; action: 'accept' | 'edit' | 'reject'; reason_code: string; free_text: string; new_depth?: number; new_week_in_quarter?: number },
    role: Role,
    user: string,
  ) =>
    req<PlanState>(`/api/events/${encodeURIComponent(eventId)}/action`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }, role, user),
  approvePlan: (role: Role, user: string) =>
    req<PlanState>('/api/plan/approve', { method: 'POST' }, role, user),
  writebackPlan: (role: Role, user: string, overrideShadow = false) =>
    req<{ writeback: Record<string, unknown>; state: PlanState }>(
      `/api/plan/writeback${overrideShadow ? '?override_shadow=true' : ''}`,
      { method: 'POST' },
      role,
      user,
    ),
  listContracts: () => req<{ contracts: Record<string, Record<string, unknown>>; available_pdfs: string[] }>('/api/contracts'),
  uploadContract: async (file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return req<{ extracted: Record<string, { value: unknown; source_quote?: string } | unknown> }>('/api/contracts/upload', {
      method: 'POST',
      body: fd,
    })
  },
  verifyContract: (retailerId: string, terms: Record<string, unknown>, role: Role, user: string) =>
    req<{ contract: Record<string, unknown> }>(`/api/contracts/${encodeURIComponent(retailerId)}/verify`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(terms),
    }, role, user),
  getQuality: () => req<Record<string, any>>('/api/quality'),
}
