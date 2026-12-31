import { useState } from 'react'
import { api } from '../api'
import { fmtInr, type PlanState, type Role } from '../types'

interface Props {
  plan: PlanState
  role: Role
  userName: string
  onPlanUpdated: (p: PlanState) => void
}

export function ApproveScreen({ plan, role, userName, onPlanUpdated }: Props) {
  const [narrTab, setNarrTab] = useState<'planner' | 'retailer'>('planner')
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<string | null>(null)
  const [dismissedShadow, setDismissedShadow] = useState(false)

  const plans = Object.values(plan.retailer_plans)
  const totEvents = plans.reduce((s, p) => s + p.enriched_events.length, 0)
  const totSpend = plans.reduce((s, p) => s + p.trade_spend_inr, 0)
  const totBudget = plans.reduce((s, p) => s + p.budget_inr, 0)
  const totProfit = plans.reduce((s, p) => s + p.expected_net_profit_inr, 0)
  const totP10 = plans.reduce((s, p) => s + p.net_profit_p10_inr, 0)
  const totP90 = plans.reduce((s, p) => s + p.net_profit_p90_inr, 0)
  const hasViols = plan.violations.length > 0
  const isApproved = plan.approval_info && plan.approval_info.plan_hash === plan.plan_hash

  const handleApprove = async () => {
    setBusy(true)
    setMsg(null)
    try {
      const updated = await api.approvePlan(role, userName)
      onPlanUpdated(updated)
      setMsg('Plan approved with signed HMAC token.')
    } catch (e) {
      setMsg(`Error: ${e instanceof Error ? e.message : 'Approval failed'}`)
    } finally {
      setBusy(false)
    }
  }

  const handleWriteback = async (overrideShadow = false) => {
    setBusy(true)
    setMsg(null)
    try {
      const res = await api.writebackPlan(role, userName, overrideShadow)
      onPlanUpdated(res.state)
      const status = String(res.writeback.status)
      setMsg(`Write-back result: ${status}`)
      if (status === 'BLOCKED_SHADOW_MODE') {
        setDismissedShadow(false)
      }
    } catch (e) {
      setMsg(`Error: ${e instanceof Error ? e.message : 'Write-back failed'}`)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="space-y-6">
      <div className="border-b border-slate-200 pb-4">
        <h1 className="text-lg font-semibold text-slate-900">3. Approve & Write Back</h1>
        <p className="mt-1 text-sm text-slate-600">
          Human gate enforced server-side. Only a Category Manager can approve a violation-free plan, and any edit changes the plan hash and voids the token.
        </p>
      </div>

      {msg && (
        <div className={`rounded border px-3 py-2 text-sm ${msg.startsWith('Error') ? 'border-red-300 bg-red-50 text-red-800' : 'border-slate-200 bg-slate-50 text-slate-900'}`}>
          {msg}
        </div>
      )}

      {/* Comparison vs Baselines */}
      <section className="rounded border border-slate-200 p-4">
        <h2 className="mb-3 text-sm font-semibold text-slate-900">Plan vs. Reference Baselines (Y4-Q4)</h2>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm tabular-nums">
            <thead className="border-b border-slate-200 text-xs text-slate-500">
              <tr>
                <th className="py-2 pr-4">Strategy</th>
                <th className="py-2 pr-4 text-right">Events</th>
                <th className="py-2 pr-4 text-right">Trade spend</th>
                <th className="py-2 pr-4 text-right">Net profit</th>
                <th className="py-2">Basis</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              <tr>
                <td className="py-2 pr-4">No promotions</td>
                <td className="py-2 pr-4 text-right">0</td>
                <td className="py-2 pr-4 text-right">₹0</td>
                <td className="py-2 pr-4 text-right">₹0</td>
                <td className="py-2 text-xs text-slate-500">Baseline reference</td>
              </tr>
              <tr>
                <td className="py-2 pr-4">Last year (all events)</td>
                <td className="py-2 pr-4 text-right">190</td>
                <td className="py-2 pr-4 text-right">{fmtInr(plan.benchmarks.last_year_spend_inr)}</td>
                <td className="py-2 pr-4 text-right">{fmtInr(plan.benchmarks.last_year_net_profit_inr)}</td>
                <td className="py-2 text-xs text-slate-500">Ground truth</td>
              </tr>
              <tr>
                <td className="py-2 pr-4">Rules baseline</td>
                <td className="py-2 pr-4 text-right">97</td>
                <td className="py-2 pr-4 text-right">{fmtInr(plan.benchmarks.rules_baseline_spend_inr)}</td>
                <td className="py-2 pr-4 text-right">{fmtInr(plan.benchmarks.rules_baseline_net_profit_inr)}</td>
                <td className="py-2 text-xs text-slate-500">Ground truth (capped at contract budget)</td>
              </tr>
              <tr className="bg-blue-50/50 font-medium">
                <td className="py-2 pr-4">Current plan</td>
                <td className="py-2 pr-4 text-right">{totEvents}</td>
                <td className="py-2 pr-4 text-right">
                  {fmtInr(totSpend)} <span className="text-xs font-normal text-slate-500">/ {fmtInr(totBudget)} cap</span>
                </td>
                <td className="py-2 pr-4 text-right">
                  {fmtInr(totProfit)}
                  <div className="text-[11px] font-normal text-slate-500">
                    P10–P90: {fmtInr(totP10)} to {fmtInr(totP90)}
                  </div>
                </td>
                <td className="py-2 text-xs text-amber-800">
                  model estimate (backtests show it runs high); actual spend lower than last year
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      {/* Open violations */}
      <section className="rounded border border-slate-200 p-4">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-semibold text-slate-900">Constraint Check</h2>
          <span className={`rounded px-2 py-0.5 text-xs font-medium ${hasViols ? 'border border-red-300 bg-red-50 text-red-700' : 'bg-slate-100 text-slate-700'}`}>
            {hasViols ? `${plan.violations.length} open violation(s)` : '0 open violations'}
          </span>
        </div>
        {hasViols && (
          <ul className="mt-2 space-y-1 text-xs text-red-800">
            {plan.violations.map((v, i) => (
              <li key={i}>
                <strong>{v.rule_id}</strong> ({v.retailer}): {v.message}
              </li>
            ))}
          </ul>
        )}
      </section>

      {/* Narratives */}
      {Object.keys(plan.narratives).length > 0 && (
        <section className="rounded border border-slate-200 p-4">
          <div className="mb-3 flex items-center gap-2">
            <button
              onClick={() => setNarrTab('planner')}
              className={`rounded px-3 py-1 text-xs font-medium ${narrTab === 'planner' ? 'bg-blue-700 text-white' : 'bg-slate-100 text-slate-700'}`}
            >
              Planner Summary (internal)
            </button>
            <button
              onClick={() => setNarrTab('retailer')}
              className={`rounded px-3 py-1 text-xs font-medium ${narrTab === 'retailer' ? 'bg-blue-700 text-white' : 'bg-slate-100 text-slate-700'}`}
            >
              Retailer Pitch (allowlist only — no cost/margin/ROI)
            </button>
          </div>
          <div className="space-y-3 text-sm text-slate-800">
            {Object.entries(plan.narratives).map(([rid, nar]) => (
              <div key={rid} className="rounded border border-slate-100 bg-slate-50 p-3">
                <div className="mb-1 text-xs font-semibold text-slate-600">{rid}</div>
                <p className="leading-relaxed">
                  {narrTab === 'planner' ? nar.planner_summary.text : nar.retailer_pitch.text}
                </p>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Gate actions */}
      <section className="space-y-3 rounded border border-slate-200 p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
          <div>
            Plan hash: <code className="rounded bg-slate-100 px-1.5 py-0.5 text-[11px]">{plan.plan_hash || '—'}</code>
          </div>
          <div>
            Acting as: <strong>{userName}</strong> ({role})
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <button
            onClick={handleApprove}
            disabled={busy || role !== 'manager' || hasViols}
            className="rounded bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800 disabled:opacity-50"
          >
            Approve Plan (Manager)
          </button>
          <button
            onClick={() => void handleWriteback(false)}
            disabled={busy || role !== 'manager' || !isApproved || hasViols}
            className="rounded border border-slate-300 px-4 py-2 text-sm font-medium text-slate-800 hover:bg-slate-50 disabled:opacity-50"
          >
            Write Back to Retailer TPM
          </button>
          {role !== 'manager' && (
            <span className="text-xs text-amber-800">
              Switch Role to Category Manager in the top right to approve (enforced server-side).
            </span>
          )}
        </div>

        {isApproved && (
          <div className="text-xs text-slate-700">
            Approved by <strong>{plan.approval_info?.approver}</strong> at {plan.approval_info?.approved_at}
          </div>
        )}
        {plan.writeback_result && (
          <div className="rounded border border-slate-200 bg-slate-50 p-2.5 text-xs text-slate-800">
            <strong>Write-back status:</strong> {plan.writeback_result.status}
            {plan.writeback_result.n_events !== undefined && ` · ${plan.writeback_result.n_events} events`}
            {plan.writeback_result.message && ` · ${plan.writeback_result.message}`}
          </div>
        )}
        {!dismissedShadow && plan.writeback_result?.status === 'BLOCKED_SHADOW_MODE' && role === 'manager' && (
          <div className="space-y-2 rounded border border-amber-300 bg-amber-50 p-3 text-xs text-amber-950">
            <div className="font-semibold">
              Shadow Mode Safety Lock Is Active (Stage 1: Dry-Run Quarter)
            </div>
            <p className="leading-relaxed text-amber-900">
              In production, Shadow Mode blocks approved plans from leaving the building until a full trial quarter and store tests prove profit lift. Because this prototype uses a <strong>mock SQLite TPM</strong>, you can explicitly override the lock for this one request to demonstrate idempotent write-back (<code>WRITTEN</code> → <code>ALREADY_WRITTEN</code>). Global <code>SHADOW_MODE=true</code> stays enabled and this override is logged in the audit trail.
            </p>
            <div className="flex flex-wrap items-center gap-2 pt-1">
              <button
                type="button"
                disabled={busy}
                onClick={() => void handleWriteback(true)}
                className="rounded bg-amber-700 px-3 py-1.5 font-medium text-white hover:bg-amber-800 disabled:opacity-50"
              >
                Override Lock &amp; Write to Mock TPM (Demo)
              </button>
              <button
                type="button"
                onClick={() => setDismissedShadow(true)}
                className="rounded border border-amber-400 bg-white px-3 py-1.5 font-medium text-amber-900 hover:bg-amber-100"
              >
                Keep Shadow Lock On
              </button>
            </div>
          </div>
        )}
        {plan.writeback_result?.status === 'WRITTEN' && (
          <div className="flex flex-wrap items-center gap-2 text-xs text-emerald-800">
            <span>Saved to mock TPM. Click below again to demonstrate idempotency (duplicate replay creates zero extra rows):</span>
            <button
              type="button"
              disabled={busy || role !== 'manager'}
              onClick={() => void handleWriteback(true)}
              className="rounded border border-emerald-300 bg-emerald-50 px-2.5 py-1 font-medium text-emerald-900 hover:bg-emerald-100 disabled:opacity-50"
            >
              Test Duplicate Write-Back
            </button>
          </div>
        )}
      </section>
    </div>
  )
}
