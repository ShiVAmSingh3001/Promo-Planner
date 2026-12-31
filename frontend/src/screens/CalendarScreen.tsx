import { useMemo, useState } from 'react'
import { api } from '../api'
import { fmtInr, type EnrichedEvent, type PlanState, type Role } from '../types'

interface Props {
  plan: PlanState
  role: Role
  userName: string
  onPlanUpdated: (p: PlanState) => void
}

const REASONS = [
  'stockout_risk',
  'margin_concern',
  'retailer_request',
  'cannibalization_concern',
  'looks_good',
  'other',
]

function roiShade(roi: number | null, hasViolation: boolean): string {
  if (hasViolation) return 'bg-red-50 border-red-500 text-red-900'
  if (roi === null || roi <= 0) return 'bg-slate-100 border-slate-300 text-slate-700'
  if (roi < 0.25) return 'bg-blue-50 border-blue-200 text-slate-900'
  if (roi < 0.5) return 'bg-blue-100 border-blue-300 text-slate-900'
  return 'bg-blue-200 border-blue-500 text-slate-900'
}

export function CalendarScreen({ plan, role, userName, onPlanUpdated }: Props) {
  const retailerIds = Object.keys(plan.retailer_plans).sort()
  const [selectedRet, setSelectedRet] = useState(retailerIds[0] || 'RET-A')
  const [selectedEventId, setSelectedEventId] = useState<string | null>(null)
  const [reasonCode, setReasonCode] = useState('looks_good')
  const [note, setNote] = useState('')
  const [editDepth, setEditDepth] = useState<string>('')
  const [editWeek, setEditWeek] = useState<string>('')
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<string | null>(null)
  const [showOnlyActive, setShowOnlyActive] = useState(true)

  const retPlan = plan.retailer_plans[selectedRet] || plan.retailer_plans[retailerIds[0]]
  const events = retPlan?.enriched_events || []

  const selectedEvent: EnrichedEvent | null = useMemo(() => {
    if (!selectedEventId) return events[0] || null
    return events.find((e) => e.event_id === selectedEventId) || events[0] || null
  }, [events, selectedEventId])

  const eventsBySkuWeek = useMemo(() => {
    const m = new Map<string, EnrichedEvent>()
    for (const ev of events) {
      m.set(`${ev.sku}|${ev.week_in_quarter}`, ev)
    }
    return m
  }, [events])

  const skusToShow = useMemo(() => {
    const active = new Set(events.map((e) => e.sku))
    const list = showOnlyActive ? plan.catalog.filter((c) => active.has(c.sku)) : plan.catalog
    return list.length > 0 ? list : plan.catalog.slice(0, 10)
  }, [plan.catalog, events, showOnlyActive])

  const insightsForSelected = useMemo(() => {
    if (!selectedEvent) return []
    return plan.insights.filter(
      (i) => i.retailer === selectedEvent.retailer && i.sku === selectedEvent.sku,
    )
  }, [plan.insights, selectedEvent])

  const runAction = async (action: 'accept' | 'edit' | 'reject') => {
    if (!selectedEvent) return
    setBusy(true)
    setMsg(null)
    try {
      const updated = await api.eventAction(
        selectedEvent.event_id,
        {
          retailer: selectedEvent.retailer,
          action,
          reason_code: reasonCode,
          free_text: note,
          new_depth: action === 'edit' && editDepth ? Number(editDepth) : undefined,
          new_week_in_quarter: action === 'edit' && editWeek ? Number(editWeek) : undefined,
        },
        role,
        userName,
      )
      onPlanUpdated(updated)
      setNote('')
      setMsg(
        action === 'accept'
          ? `Accepted ${selectedEvent.sku} W${selectedEvent.week_in_quarter} (logged to overrides).`
          : action === 'edit'
          ? `Edited event — constraint checker re-run and any prior approval voided.`
          : `Rejected ${selectedEvent.sku} W${selectedEvent.week_in_quarter} (logged to overrides).`,
      )
    } catch (e) {
      setMsg(`Error: ${e instanceof Error ? e.message : 'Action failed'}`)
    } finally {
      setBusy(false)
    }
  }

  if (!retPlan) {
    return <div className="py-12 text-sm text-slate-500">No retailer plans available yet.</div>
  }

  const weeks = Array.from({ length: 13 }, (_, i) => i + 1)
  const prioCost = plan.priority_profit_costs[retPlan.retailer] || 0

  return (
    <div className="space-y-4">
      {/* Summary bar */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-3">
        <div className="flex flex-wrap items-center gap-4">
          <div className="flex items-center gap-2">
            <label className="text-xs font-medium text-slate-500">Retailer</label>
            <select
              value={retPlan.retailer}
              onChange={(e) => {
                setSelectedRet(e.target.value)
                setSelectedEventId(null)
              }}
              className="rounded border border-slate-300 bg-white px-2.5 py-1 text-sm font-medium text-slate-900"
              aria-label="Retailer selector"
            >
              {retailerIds.map((rid) => (
                <option key={rid} value={rid}>
                  {rid}
                </option>
              ))}
            </select>
          </div>
          <div className="text-xs text-slate-600 tabular-nums">
            Spend: <strong className="text-slate-900">{fmtInr(retPlan.trade_spend_inr)}</strong> / {fmtInr(retPlan.budget_inr)}
          </div>
          <div className="text-xs text-slate-600 tabular-nums">
            Events: <strong className="text-slate-900">{events.length}</strong>
          </div>
          <div className="text-xs text-slate-600 tabular-nums">
            Profit (model estimate — backtests show it runs high):{' '}
            <strong className="text-slate-900">{fmtInr(retPlan.expected_net_profit_inr)}</strong>{' '}
            <span className="text-slate-500">
              (P10–P90: {fmtInr(retPlan.net_profit_p10_inr)} to {fmtInr(retPlan.net_profit_p90_inr)})
            </span>
          </div>
          {prioCost > 0 && (
            <div className="text-xs text-amber-800 tabular-nums">
              New-flavour cost: <strong>{fmtInr(prioCost)}</strong>
            </div>
          )}
          <div className={`rounded px-2 py-0.5 text-xs font-medium ${retPlan.open_violations.length === 0 ? 'bg-slate-100 text-slate-700' : 'bg-red-50 text-red-700 border border-red-300'}`}>
            Violations: {retPlan.open_violations.length}
          </div>
        </div>

        <label className="flex items-center gap-1.5 text-xs text-slate-600">
          <input
            type="checkbox"
            checked={showOnlyActive}
            onChange={(e) => setShowOnlyActive(e.target.checked)}
          />
          Active SKUs only
        </label>
      </div>

      {/* Assumptions & blackout strip */}
      <div className="flex flex-wrap items-center gap-3 text-xs text-slate-600">
        <span>
          <strong className="text-amber-800">BLK</strong> = Contract blackout weeks: [{retPlan.blackout_weeks.join(', ') || 'none'}]
        </span>
        <span>
          <strong className="text-amber-800">CMP</strong> = Last year's competitor promo weeks (assumed): [{retPlan.competitor_promo_weeks_assumed.join(', ') || 'none'}]
        </span>
        <span>
          <strong className="text-blue-700">*new</strong> = Configured new-flavour SKU
        </span>
        <span className="text-slate-400">| Block shading = ROI · Red border = rule violation</span>
      </div>

      {msg && (
        <div className={`rounded border px-3 py-1.5 text-xs ${msg.startsWith('Error') ? 'border-red-300 bg-red-50 text-red-800' : 'border-slate-200 bg-slate-50 text-slate-800'}`}>
          {msg}
        </div>
      )}

      {/* Main grid + Detail drawer */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-[1fr_360px]">
        <div className="overflow-x-auto rounded border border-slate-200">
          <table className="w-full border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50">
                <th className="sticky left-0 z-10 w-36 border-r border-slate-200 bg-slate-50 px-2.5 py-2 text-left font-semibold text-slate-700">
                  SKU
                </th>
                {weeks.map((wk) => {
                  const isBlk = retPlan.blackout_weeks.includes(wk)
                  const isCmp = retPlan.competitor_promo_weeks_assumed.includes(wk)
                  return (
                    <th key={wk} className="min-w-[66px] border-r border-slate-200 px-1 py-1.5 text-center font-medium text-slate-700">
                      <div>W{wk}</div>
                      {isBlk && <div className="text-[9px] font-semibold text-amber-700">BLK</div>}
                      {!isBlk && isCmp && <div className="text-[9px] font-semibold text-amber-700">CMP</div>}
                    </th>
                  )
                })}
              </tr>
            </thead>
            <tbody>
              {skusToShow.map((prod) => (
                <tr key={prod.sku} className="border-b border-slate-100">
                  <td className="sticky left-0 z-10 border-r border-slate-200 bg-white px-2.5 py-2">
                    <div className="font-medium text-slate-900">
                      {prod.sku}{' '}
                      {prod.is_new_flavor && <span className="text-[10px] font-semibold text-blue-700">*new</span>}
                    </div>
                    <div className="truncate text-[10px] text-slate-500" title={prod.name}>
                      {prod.category}
                    </div>
                  </td>
                  {weeks.map((wk) => {
                    const ev = eventsBySkuWeek.get(`${prod.sku}|${wk}`)
                    const isSel = ev && selectedEvent?.event_id === ev.event_id
                    return (
                      <td key={wk} className="border-r border-slate-100 p-1 text-center align-middle">
                        {ev ? (
                          <button
                            onClick={() => {
                              setSelectedEventId(ev.event_id)
                              setEditDepth(String(ev.depth))
                              setEditWeek(String(ev.week_in_quarter))
                            }}
                            className={`w-full rounded border px-1 py-1 text-center transition ${roiShade(ev.roi_mean, ev.has_violation)} ${isSel ? 'ring-2 ring-blue-700' : ''}`}
                          >
                            <div className="text-[11px] font-semibold tabular-nums">
                              {Math.round(ev.depth * 100)}%
                            </div>
                            <div className="text-[9px] tabular-nums leading-tight">
                              ROI {ev.roi_mean !== null ? `${ev.roi_mean >= 0 ? '+' : ''}${Math.round(ev.roi_mean * 100)}%` : 'N/A'}
                            </div>
                          </button>
                        ) : (
                          <span className="text-slate-200">·</span>
                        )}
                      </td>
                    )
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Event Detail Drawer */}
        <aside className="rounded border border-slate-200 p-4">
          {selectedEvent ? (
            <div className="space-y-4">
              <div className="border-b border-slate-200 pb-2">
                <div className="flex items-center justify-between">
                  <span className="text-sm font-semibold text-slate-900">
                    {selectedEvent.sku} · W{selectedEvent.week_in_quarter}
                  </span>
                  <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-medium text-slate-700">
                    {Math.round(selectedEvent.depth * 100)}% {selectedEvent.mechanic}
                  </span>
                </div>
                <div className="mt-0.5 text-xs text-slate-500">
                  {selectedEvent.name} ({selectedEvent.substitute_group})
                </div>
              </div>

              {/* Pure-Python Rationale */}
              <div className="rounded border border-slate-200 bg-slate-50 p-2.5 text-xs leading-relaxed text-slate-800">
                <div className="mb-1 text-[10px] font-semibold uppercase tracking-wide text-slate-500">
                  Rationale (deterministic code)
                </div>
                {selectedEvent.rationale}
              </div>

              {/* Forecast & Profit Interval */}
              <div className="space-y-1.5 text-xs tabular-nums">
                <div className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
                  Forecast & ROI Breakdown
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-600">Forecast units</span>
                  <span className="font-medium">{Math.round(selectedEvent.promo_units_mean).toLocaleString('en-IN')}</span>
                </div>
                <div className="flex justify-between text-slate-500">
                  <span>Units P10–P90</span>
                  <span>
                    {Math.round(selectedEvent.intervals.units.p10).toLocaleString('en-IN')} –{' '}
                    {Math.round(selectedEvent.intervals.units.p90).toLocaleString('en-IN')}
                  </span>
                </div>
                <div className="flex justify-between border-t border-slate-100 pt-1">
                  <span className="text-slate-600">IGP</span>
                  <span>{fmtInr(selectedEvent.igp_mean)}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-600">Promo cost (incl. dip)</span>
                  <span>{fmtInr(selectedEvent.promo_cost_mean)}</span>
                </div>
                <div className="flex justify-between font-medium">
                  <span className="text-slate-800">Net profit (model est.*)</span>
                  <span>{fmtInr(selectedEvent.net_profit_mean)}</span>
                </div>
                <div className="flex justify-between text-[11px] text-slate-500">
                  <span>Profit P10–P90</span>
                  <span>
                    {fmtInr(selectedEvent.intervals.net_profit.p10)} to {fmtInr(selectedEvent.intervals.net_profit.p90)}
                  </span>
                </div>
                <div className="text-[10px] text-amber-800">
                  *Model estimate — backtests show it runs high vs true profit.
                </div>
                <div className="flex justify-between border-t border-slate-100 pt-1">
                  <span className="text-slate-600">ROI</span>
                  <span className="font-semibold">
                    {selectedEvent.roi_mean !== null ? `${(selectedEvent.roi_mean * 100).toFixed(1)}%` : 'N/A'}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-600">Trade spend</span>
                  <span>{fmtInr(selectedEvent.trade_spend)}</span>
                </div>
              </div>

              {/* ALL 8 Rule Checks */}
              <div>
                <div className="mb-1.5 text-[10px] font-semibold uppercase tracking-wide text-slate-500">
                  Contract Rule Checks (all 8)
                </div>
                <div className="space-y-1">
                  {selectedEvent.rule_checks.map((rc) => (
                    <div key={rc.rule_id} className="flex items-start justify-between gap-2 text-[11px]">
                      <span className="text-slate-700">
                        <span
                          className={`mr-1.5 inline-block rounded px-1 py-0.5 text-[9px] font-bold ${
                            rc.passed ? 'bg-slate-100 text-slate-700' : 'bg-red-100 text-red-700'
                          }`}
                        >
                          {rc.passed ? 'PASS' : 'FAIL'}
                        </span>
                        {rc.label}
                      </span>
                      <span className="text-right tabular-nums text-slate-500">{rc.detail}</span>
                    </div>
                  ))}
                </div>
              </div>

              {/* Cited Evidence */}
              {insightsForSelected.length > 0 && (
                <div className="border-t border-slate-100 pt-2 text-[11px]">
                  <div className="mb-1 text-[10px] font-semibold uppercase tracking-wide text-slate-500">
                    Cited Evidence
                  </div>
                  {insightsForSelected.map((ins, i) => (
                    <div key={i} className="text-slate-700">
                      {ins.answer.slice(0, 160)}{' '}
                      {ins.cited_ids.length > 0 && (
                        <span className="font-mono text-[10px] text-blue-700">[{ins.cited_ids.join(', ')}]</span>
                      )}
                    </div>
                  ))}
                </div>
              )}

              {/* Actions: Accept / Edit / Reject */}
              <div className="space-y-2 border-t border-slate-200 pt-3">
                <div className="grid grid-cols-2 gap-2 text-xs">
                  <div>
                    <label className="text-[10px] text-slate-500">Edit depth</label>
                    <select
                      value={editDepth || String(selectedEvent.depth)}
                      onChange={(e) => setEditDepth(e.target.value)}
                      className="mt-0.5 w-full rounded border border-slate-300 px-2 py-1 text-xs"
                    >
                      {Array.from(new Set([...retPlan.allowed_depths, selectedEvent.depth, 0.30]))
                        .sort()
                        .map((d) => (
                          <option key={d} value={d}>
                            {Math.round(d * 100)}%
                          </option>
                        ))}
                    </select>
                  </div>
                  <div>
                    <label className="text-[10px] text-slate-500">Edit week</label>
                    <select
                      value={editWeek || String(selectedEvent.week_in_quarter)}
                      onChange={(e) => setEditWeek(e.target.value)}
                      className="mt-0.5 w-full rounded border border-slate-300 px-2 py-1 text-xs"
                    >
                      {weeks.map((w) => (
                        <option key={w} value={w}>
                          W{w}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
                <select
                  value={reasonCode}
                  onChange={(e) => setReasonCode(e.target.value)}
                  className="w-full rounded border border-slate-300 px-2 py-1 text-xs"
                  aria-label="Override reason"
                >
                  {REASONS.map((r) => (
                    <option key={r} value={r}>
                      {r}
                    </option>
                  ))}
                </select>
                <input
                  value={note}
                  onChange={(e) => setNote(e.target.value)}
                  placeholder="Optional note (stored for Insights)"
                  className="w-full rounded border border-slate-300 px-2 py-1 text-xs"
                />
                <div className="grid grid-cols-3 gap-1.5">
                  <button
                    disabled={busy}
                    onClick={() => runAction('accept')}
                    className="rounded bg-blue-700 px-2 py-1.5 text-xs font-medium text-white hover:bg-blue-800 disabled:opacity-50"
                  >
                    Accept
                  </button>
                  <button
                    disabled={busy}
                    onClick={() => runAction('edit')}
                    className="rounded border border-slate-300 px-2 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-50 disabled:opacity-50"
                  >
                    Edit
                  </button>
                  <button
                    disabled={busy}
                    onClick={() => runAction('reject')}
                    className="rounded border border-red-300 px-2 py-1.5 text-xs font-medium text-red-700 hover:bg-red-50 disabled:opacity-50"
                  >
                    Reject
                  </button>
                </div>
              </div>
            </div>
          ) : (
            <div className="text-xs text-slate-500">Click an event block on the calendar to inspect details.</div>
          )}
        </aside>
      </div>
    </div>
  )
}
