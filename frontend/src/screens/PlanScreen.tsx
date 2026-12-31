import { useEffect, useState } from 'react'
import { api } from '../api'
import type { PlanState, ScenarioSpec } from '../types'

interface Props {
  plan: PlanState | null
  onPlanUpdated: (p: PlanState) => void
  onOpenCalendar: () => void
}

const ALL_RETAILERS = [
  { id: 'RET-A', label: 'RET-A (FreshMart)' },
  { id: 'RET-B', label: 'RET-B (ValueBazaar)' },
  { id: 'RET-C', label: 'RET-C (CityFresh)' },
]
const ALL_CATEGORIES = ['chips', 'namkeen', 'biscuits', 'extruded']

export function PlanScreen({ plan, onPlanUpdated, onOpenCalendar }: Props) {
  const [requestText, setRequestText] = useState(
    'Hold budget, push new flavours, avoid weeks when competitor promotes',
  )
  const [spec, setSpec] = useState<ScenarioSpec | null>(null)
  const [assumptions, setAssumptions] = useState<string[]>([])
  const [weeksText, setWeeksText] = useState('')
  const [exclText, setExclText] = useState('')
  const [prioSkuText, setPrioSkuText] = useState('')
  const [parsing, setParsing] = useState(false)
  const [running, setRunning] = useState(false)
  const [elapsedSec, setElapsedSec] = useState(0)
  const [err, setErr] = useState<string | null>(null)

  useEffect(() => {
    if (!running) {
      setElapsedSec(0)
      return
    }
    const id = window.setInterval(() => setElapsedSec((s) => s + 1), 1000)
    return () => window.clearInterval(id)
  }, [running])

  const handleParse = async () => {
    setErr(null)
    setParsing(true)
    try {
      const res = await api.parsePlan(requestText)
      setSpec(res.spec)
      setAssumptions(res.assumptions)
      setWeeksText(res.spec.weeks_to_avoid.join(', '))
      setExclText(res.spec.excluded_skus.join(', '))
      setPrioSkuText(res.spec.priority_skus.join(', '))
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Parse failed')
    } finally {
      setParsing(false)
    }
  }

  const handleConfirmRun = async () => {
    if (!spec) return
    setErr(null)
    setRunning(true)
    try {
      const parsedWeeks = weeksText
        .split(',')
        .map((s) => parseInt(s.trim(), 10))
        .filter((n) => !Number.isNaN(n) && n >= 1 && n <= 13)
      const parsedExcl = exclText
        .split(',')
        .map((s) => s.trim().toUpperCase())
        .filter((s) => /^SKU-\d+$/.test(s))
      const parsedPrio = prioSkuText
        .split(',')
        .map((s) => s.trim().toUpperCase())
        .filter((s) => /^SKU-\d+$/.test(s))

      const confirmed: ScenarioSpec = {
        ...spec,
        weeks_to_avoid: parsedWeeks,
        excluded_skus: parsedExcl,
        priority_skus: parsedPrio,
        needs_clarification: false,
      }
      const next = await api.runPlan(requestText, confirmed)
      onPlanUpdated(next)
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Run failed')
    } finally {
      setRunning(false)
    }
  }

  const toggleRetailer = (id: string) => {
    if (!spec) return
    const next = spec.retailers.includes(id)
      ? spec.retailers.filter((r) => r !== id)
      : [...spec.retailers, id].sort()
    setSpec({ ...spec, retailers: next })
  }

  const toggleCategory = (cat: string) => {
    if (!spec) return
    const next = spec.priority_categories.includes(cat)
      ? spec.priority_categories.filter((c) => c !== cat)
      : [...spec.priority_categories, cat].sort()
    setSpec({ ...spec, priority_categories: next })
  }

  return (
    <div className="space-y-6">
      <div className="border-b border-slate-200 pb-4">
        <h1 className="text-lg font-semibold text-slate-900">1. Plan Scenario</h1>
        <p className="mt-1 text-sm text-slate-600">
          Enter your request in plain English, review or edit the parsed scenario below, and confirm before the agents run.
        </p>
      </div>

      {err && (
        <div className="rounded border border-red-300 bg-red-50 px-3 py-2 text-sm text-red-800">{err}</div>
      )}

      <section className="space-y-3 rounded border border-slate-200 p-4">
        <label className="block text-xs font-medium uppercase tracking-wide text-slate-500">
          Planner request
        </label>
        <textarea
          rows={2}
          value={requestText}
          onChange={(e) => setRequestText(e.target.value)}
          className="w-full rounded border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-blue-700 focus:outline-none"
          placeholder="e.g. Hold budget, push new flavours, avoid weeks when competitor promotes"
        />
        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={handleParse}
            disabled={parsing || !requestText.trim()}
            className="rounded bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800 disabled:opacity-50"
          >
            {parsing ? 'Parsing…' : 'Parse Scenario'}
          </button>
          <span className="text-xs text-slate-500">
            Step 1 parses only — the optimizer will not run until you confirm.
          </span>
        </div>
      </section>

      {spec && (
        <section className="space-y-4 rounded border border-slate-200 p-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900">Review & Edit Parsed Scenario</h2>
            <span className="text-xs text-slate-500">Quarter: {spec.quarter}</span>
          </div>

          {spec.needs_clarification && (
            <div className="rounded border border-amber-300 bg-amber-50 px-3 py-2 text-sm text-amber-900">
              <strong>Clarification needed:</strong> {spec.clarification_question || 'Please confirm the fields below before running.'}
            </div>
          )}

          {!spec.quarter_supported && (
            <div className="rounded border border-amber-300 bg-amber-50 px-3 py-2 text-sm text-amber-900">
              <strong>Quarter not plannable yet:</strong> {spec.quarter_note || `Only Y4-Q4 can be planned right now.`}
            </div>
          )}

          {assumptions.length > 0 && (
            <div className="rounded border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900">
              <div className="font-semibold">Assumptions that will be applied:</div>
              <ul className="mt-1 list-disc pl-4">
                {assumptions.map((a, i) => (
                  <li key={i}>{a}</li>
                ))}
              </ul>
            </div>
          )}

          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <div>
              <div className="mb-1 text-xs font-medium text-slate-600">Retailers</div>
              <div className="space-y-1">
                {ALL_RETAILERS.map((r) => (
                  <label key={r.id} className="flex items-center gap-2 text-sm">
                    <input
                      type="checkbox"
                      checked={spec.retailers.includes(r.id)}
                      onChange={() => toggleRetailer(r.id)}
                    />
                    {r.label}
                  </label>
                ))}
              </div>
            </div>

            <div className="space-y-3">
              <div>
                <label className="block text-xs font-medium text-slate-600">Budget change (%)</label>
                <input
                  type="number"
                  min={-50}
                  max={50}
                  step={1}
                  value={spec.budget_change_pct}
                  onChange={(e) => setSpec({ ...spec, budget_change_pct: Number(e.target.value) })}
                  className="mt-1 w-full rounded border border-slate-300 px-2.5 py-1.5 text-sm tabular-nums"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-600">Depth cap (fraction, e.g. 0.20)</label>
                <input
                  type="number"
                  min={0.05}
                  max={0.5}
                  step={0.05}
                  value={spec.depth_cap ?? ''}
                  placeholder="No cap (use contract)"
                  onChange={(e) =>
                    setSpec({ ...spec, depth_cap: e.target.value === '' ? null : Number(e.target.value) })
                  }
                  className="mt-1 w-full rounded border border-slate-300 px-2.5 py-1.5 text-sm tabular-nums"
                />
              </div>
            </div>

            <div className="space-y-2">
              <div className="text-xs font-medium text-slate-600">Priority categories</div>
              <div className="flex flex-wrap gap-2">
                {ALL_CATEGORIES.map((cat) => (
                  <label key={cat} className="flex items-center gap-1.5 text-xs">
                    <input
                      type="checkbox"
                      checked={spec.priority_categories.includes(cat)}
                      onChange={() => toggleCategory(cat)}
                    />
                    {cat}
                  </label>
                ))}
              </div>
              <label className="mt-2 flex items-center gap-2 text-sm">
                <input
                  type="checkbox"
                  checked={spec.prioritize_new_flavors}
                  onChange={(e) => setSpec({ ...spec, prioritize_new_flavors: e.target.checked })}
                />
                Push new-flavour SKUs (soft priority bonus)
              </label>
              <label className="flex items-center gap-2 text-sm">
                <input
                  type="checkbox"
                  checked={spec.avoid_competitor_promo_weeks}
                  onChange={(e) => setSpec({ ...spec, avoid_competitor_promo_weeks: e.target.checked })}
                />
                Avoid competitor promo weeks (last year's weeks)
              </label>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <div>
              <label className="block text-xs font-medium text-slate-600">Weeks to avoid (1–13, comma-separated)</label>
              <input
                value={weeksText}
                onChange={(e) => setWeeksText(e.target.value)}
                placeholder="e.g. 4, 12, 13"
                className="mt-1 w-full rounded border border-slate-300 px-2.5 py-1.5 text-sm"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-600">Priority SKUs (comma-separated)</label>
              <input
                value={prioSkuText}
                onChange={(e) => setPrioSkuText(e.target.value)}
                placeholder="e.g. SKU-005, SKU-010"
                className="mt-1 w-full rounded border border-slate-300 px-2.5 py-1.5 text-sm"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-600">Excluded SKUs (comma-separated)</label>
              <input
                value={exclText}
                onChange={(e) => setExclText(e.target.value)}
                placeholder="e.g. SKU-007, SKU-030"
                className="mt-1 w-full rounded border border-slate-300 px-2.5 py-1.5 text-sm"
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3 pt-2">
            <button
              onClick={handleConfirmRun}
              disabled={running || spec.retailers.length === 0 || !spec.quarter_supported}
              className="rounded bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800 disabled:opacity-50"
            >
              {running ? `Running multi-agent plan… (${elapsedSec}s)` : 'Confirm & Run Plan'}
            </button>
            <button
              onClick={onOpenCalendar}
              className="rounded border border-slate-300 px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
            >
              View Calendar
            </button>
            {running && (
              <span className="text-xs text-slate-500">
                Scoring candidates, running OR-Tools solver, 8-rule check &amp; narrative… (typically 20–45s on free hosting)
              </span>
            )}
          </div>
        </section>
      )}

      {plan && plan.trace.length > 0 && (
        <section className="rounded border border-slate-200 p-4">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900">Agent Trace (latest run)</h2>
            <span className="text-xs text-slate-500">
              Pipeline runtime: {(plan.trace.reduce((s, t) => s + t.latency_ms, 0) / 1000).toFixed(2)}s
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 text-slate-500">
                <tr>
                  <th className="py-1.5 pr-3">Step</th>
                  <th className="py-1.5 pr-3">Agent</th>
                  <th className="py-1.5 pr-3">Status</th>
                  <th className="py-1.5 pr-3 text-right">Latency</th>
                  <th className="py-1.5">Detail</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {plan.trace.map((t, i) => (
                  <tr key={i}>
                    <td className="py-1.5 pr-3 font-medium text-slate-900">{t.step}</td>
                    <td className="py-1.5 pr-3 text-slate-600">{t.agent}</td>
                    <td className="py-1.5 pr-3">
                      <span
                        className={`rounded px-1.5 py-0.5 font-medium ${
                          t.status === 'OK' || t.status === 'WRITTEN'
                            ? 'bg-slate-100 text-slate-700'
                            : 'bg-amber-50 text-amber-800'
                        }`}
                      >
                        {t.status}
                      </span>
                    </td>
                    <td className="py-1.5 pr-3 text-right tabular-nums text-slate-600">
                      {t.latency_ms.toFixed(0)} ms
                    </td>
                    <td className="py-1.5 text-slate-700">{t.detail}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  )
}
