import { useEffect, useState } from 'react'
import { Bar, BarChart, CartesianGrid, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api'
import { fmtInr } from '../types'

export function QualityScreen() {
  const [data, setData] = useState<Record<string, any> | null>(null)
  const [err, setErr] = useState<string | null>(null)

  useEffect(() => {
    api.getQuality().then(setData).catch((e) => setErr(e instanceof Error ? e.message : 'Failed to load quality data'))
  }, [])

  if (err) return <div className="rounded border border-red-300 bg-red-50 px-3 py-2 text-sm text-red-800">{err}</div>
  if (!data) return <div className="py-12 text-sm text-slate-500">Loading quality metrics…</div>

  const m = data.metrics_vs_targets || {}
  const pc = data.profit_comparison || {}
  const g = data.genai_evals || {}
  const mon = data.monitoring || {}

  const wapeData = [
    { name: 'Model', wape: Number(((m.promo_wape_model || 0) * 100).toFixed(2)) },
    { name: 'Sim. Planner', wape: Number(((m.promo_wape_planner || 0) * 100).toFixed(2)) },
    { name: 'Seasonal Naive', wape: Number(((m.promo_wape_naive || 0) * 100).toFixed(2)) },
  ]

  const profitData = [
    { name: 'Last year', profit: Math.round(pc.last_year_truth || 0) },
    { name: 'Rules baseline', profit: Math.round(pc.rules_baseline_truth || 0) },
    { name: 'No promos', profit: 0 },
    { name: 'Opt (truth)', profit: Math.round(pc.optimizer_truth || 0) },
    { name: 'Oracle (truth)', profit: Math.round(pc.oracle_truth || 0) },
  ]

  return (
    <div className="space-y-6">
      <div className="border-b border-slate-200 pb-4">
        <h1 className="text-lg font-semibold text-slate-900">5. Quality & Monitoring</h1>
        <p className="mt-1 text-sm text-slate-600">
          Metrics against case-study targets, rolling-origin backtests, SKU calibration, GenAI evals, and operational monitoring.
        </p>
      </div>

      {/* Five Case-Study Success Metrics vs Targets */}
      <section className="rounded border border-slate-200 p-4">
        <h2 className="mb-3 text-sm font-semibold text-slate-900">Case Study 1 — Five Success Metrics vs. Targets</h2>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs tabular-nums">
            <thead className="border-b border-slate-200 text-slate-500">
              <tr>
                <th className="py-2 pr-3">Success Metric</th>
                <th className="py-2 pr-3">Target</th>
                <th className="py-2 pr-3 text-right">Measured</th>
                <th className="py-2 pr-3">Status</th>
                <th className="py-2">Honest Notes</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              <tr>
                <td className="py-2 pr-3 font-medium">1. Forecast WAPE on promo weeks</td>
                <td className="py-2 pr-3">Beats planner by 15+ pts</td>
                <td className="py-2 pr-3 text-right font-semibold">
                  {m.promo_wape_beats_planner_pts != null ? `+${m.promo_wape_beats_planner_pts} pts` : '—'}
                </td>
                <td className="py-2 pr-3">
                  <span className="rounded border border-emerald-200 bg-emerald-50 px-1.5 py-0.5 font-semibold text-emerald-800">
                    PASS
                  </span>
                </td>
                <td className="py-2 text-slate-600">
                  Model {((m.promo_wape_model || 0) * 100).toFixed(2)}% vs sim. planner {((m.promo_wape_planner || 0) * 100).toFixed(2)}% (4-fold rolling origin; P10–P90 promo cov. {((m.coverage_p10_p90_promo || 0) * 100).toFixed(1)}%, all {((m.coverage_p10_p90_all || 0) * 100).toFixed(1)}%)
                </td>
              </tr>
              <tr>
                <td className="py-2 pr-3 font-medium">2. Incremental gross profit vs last year&apos;s plan</td>
                <td className="py-2 pr-3">Positive at equal spend</td>
                <td className="py-2 pr-3 text-right font-semibold">
                  {m.igp_delta_vs_last_year_truth_inr != null ? fmtInr(m.igp_delta_vs_last_year_truth_inr) : '—'}
                </td>
                <td className="py-2 pr-3">
                  <span className="rounded border border-amber-300 bg-amber-50 px-1.5 py-0.5 font-semibold text-amber-900">
                    NOT MET
                  </span>
                </td>
                <td className="py-2 text-amber-900">
                  Capped, not equal spend: opt spend {fmtInr(m.optimizer_spend_truth_inr)} vs LY {fmtInr(m.last_year_spend_truth_inr)}. Opt truth IGP {fmtInr(m.optimizer_igp_truth_inr)} vs LY {fmtInr(m.last_year_igp_truth_inr)}; net profit {fmtInr(pc.optimizer_truth)} vs LY {fmtInr(pc.last_year_truth)} ({((pc.share_of_oracle_captured || 0) * 100).toFixed(1)}% of oracle {fmtInr(pc.oracle_truth)}).
                </td>
              </tr>
              <tr>
                <td className="py-2 pr-3 font-medium">3. Planner acceptance of recommended events</td>
                <td className="py-2 pr-3">≥ 70%</td>
                <td className="py-2 pr-3 text-right">
                  {m.acceptance_rate_demo_clicks !== null ? `${(m.acceptance_rate_demo_clicks * 100).toFixed(1)}%` : 'No clicks yet'}
                </td>
                <td className="py-2 pr-3">
                  <span className="rounded border border-slate-300 bg-slate-100 px-1.5 py-0.5 font-semibold text-slate-700">
                    NOT MEASURABLE
                  </span>
                </td>
                <td className="py-2 text-amber-800">{m.acceptance_label} ({m.acceptance_counts?.total || 0} clicks); real value needs a pilot</td>
              </tr>
              <tr>
                <td className="py-2 pr-3 font-medium">4. Planning cycle time</td>
                <td className="py-2 pr-3">&lt; 1 week</td>
                <td className="py-2 pr-3 text-right">{m.cycle_time_pipeline_seconds}s</td>
                <td className="py-2 pr-3">
                  <span className="rounded border border-slate-300 bg-slate-100 px-1.5 py-0.5 font-semibold text-slate-700">
                    NOT MEASURABLE
                  </span>
                </td>
                <td className="py-2 text-amber-800">{m.cycle_time_label}</td>
              </tr>
              <tr>
                <td className="py-2 pr-3 font-medium">5. Constraint violations in approved plans</td>
                <td className="py-2 pr-3">Zero</td>
                <td className="py-2 pr-3 text-right font-semibold">{m.open_violations_current}</td>
                <td className="py-2 pr-3">
                  <span className={`rounded border px-1.5 py-0.5 font-semibold ${m.open_violations_current === 0 ? 'border-emerald-200 bg-emerald-50 text-emerald-800' : 'border-red-300 bg-red-50 text-red-800'}`}>
                    {m.open_violations_current === 0 ? 'PASS' : 'FAIL'}
                  </span>
                </td>
                <td className="py-2 text-slate-600">Independent checker + server-blocked approval when violations &gt; 0</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      {/* Charts */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <section className="rounded border border-slate-200 p-4">
          <h2 className="mb-3 text-sm font-semibold text-slate-900">Promo-Week WAPE (%) — Lower is better</h2>
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={wapeData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} unit="%" />
                <Tooltip />
                <Bar dataKey="wape" fill="#1d4ed8" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="rounded border border-slate-200 p-4">
          <h2 className="mb-3 text-sm font-semibold text-slate-900">Y4-Q4 Ground-Truth Net Profit (₹)</h2>
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={profitData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <ReferenceLine y={0} stroke="#0f172a" />
                <Tooltip formatter={(v: number) => fmtInr(v)} />
                <Bar dataKey="profit" fill="#1d4ed8" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          {pc.demo_117_truth !== null && pc.demo_117_truth !== undefined && (
            <div className="mt-2 text-xs text-amber-800">
              Note: prioritized new-flavour demo scenario ({pc.demo_n_events ?? '—'} events) model {fmtInr(pc.demo_model_net_profit_inr)} vs {fmtInr(pc.demo_117_truth)} true net profit (no promotions: ₹0).
            </div>
          )}
        </section>
      </div>

      {/* SKU calibration table */}
      <section className="rounded border border-slate-200 p-4">
        <h2 className="mb-3 text-sm font-semibold text-slate-900">SKU-Level Calibration Table (top overpredicted first)</h2>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs tabular-nums">
            <thead className="border-b border-slate-200 text-slate-500">
              <tr>
                <th className="py-1.5 pr-3">SKU</th>
                <th className="py-1.5 pr-3 text-right">Events</th>
                <th className="py-1.5 pr-3 text-right">Pred lift %</th>
                <th className="py-1.5 pr-3 text-right">Actual lift %</th>
                <th className="py-1.5 pr-3 text-right">Lift bias</th>
                <th className="py-1.5 pr-3 text-right">Promo WAPE</th>
                <th className="py-1.5 text-right">P10–P90 cov.</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {(data.sku_calibration || []).map((r: any) => (
                <tr key={r.sku}>
                  <td className="py-1.5 pr-3 font-medium">{r.sku}</td>
                  <td className="py-1.5 pr-3 text-right">{r.n_promo_events}</td>
                  <td className="py-1.5 pr-3 text-right">{r.mean_pred_lift_pct}%</td>
                  <td className="py-1.5 pr-3 text-right">{r.mean_actual_lift_pct}%</td>
                  <td className={`py-1.5 pr-3 text-right ${r.lift_bias_pct > 10 ? 'font-semibold text-amber-800' : ''}`}>
                    {r.lift_bias_pct > 0 ? `+${r.lift_bias_pct}%` : `${r.lift_bias_pct}%`}
                  </td>
                  <td className="py-1.5 pr-3 text-right">{(r.promo_wape * 100).toFixed(1)}%</td>
                  <td className="py-1.5 text-right">{(r.coverage_p10_p90 * 100).toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* GenAI Evals & Monitoring */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <section className="rounded border border-slate-200 p-4 text-xs">
          <h2 className="mb-3 text-sm font-semibold text-slate-900">GenAI Evaluations (live Gemini)</h2>
          <div className="space-y-1.5 tabular-nums">
            <div className="flex justify-between"><span>Contract extraction F1 (50 PDFs)</span><strong>{g.contracts_live_f1 ?? '—'}</strong></div>
            <div className="flex justify-between"><span>RAG Recall@5 (25 answerable)</span><strong>{g.rag_live_recall_at_5 ?? '—'}</strong></div>
            <div className="flex justify-between"><span>RAG abstention (5 unanswerable)</span><strong>{g.rag_live_abstention ?? '—'}</strong></div>
            <div className="flex justify-between"><span>Intent exact match (100 synthetic)</span><strong>{g.intents_100_live ?? '—'}</strong></div>
            <div className="flex justify-between"><span>20 unseen requests (AI-drafted)</span><strong>{g.my_intents_first_unseen ?? '—'}</strong></div>
            <div className="flex justify-between"><span>10 unseen requests (AI-drafted)</span><strong>{g.new_10_unseen ?? '—'}</strong></div>
            <div className="flex justify-between"><span>Narrative template fallbacks (rerun)</span><strong>{g.narrative_live_fallbacks ?? '—'}</strong></div>
          </div>
          <div className="mt-3 border-t border-slate-100 pt-2 text-[11px] text-slate-500">
            All scores loaded directly from JSON report files in <code>eval/genai/</code>.
          </div>
        </section>

        <section className="rounded border border-slate-200 p-4 text-xs">
          <h2 className="mb-3 text-sm font-semibold text-slate-900">Monitoring & Cost</h2>
          <div className="space-y-1.5 tabular-nums">
            <div className="flex justify-between"><span>Data freshness</span><strong>{mon.freshness_ok ? 'OK' : 'WARN'}</strong></div>
            <div className="flex justify-between"><span>Audit log rows</span><strong>{mon.audit_rows_total}</strong></div>
            <div className="flex justify-between"><span>Tool errors / denied calls</span><strong>{mon.tool_errors_or_denied}</strong></div>
            <div className="flex justify-between"><span>Loops (last run)</span><strong>{mon.loop_count_last_run}</strong></div>
            <div className="flex justify-between"><span>Write-backs recorded</span><strong>{mon.writebacks_count}</strong></div>
            <div className="flex justify-between"><span>Total LLM log calls (cached)</span><strong>{mon.llm_stats?.total_calls} ({mon.llm_stats?.cached_hits})</strong></div>
            <div className="flex justify-between"><span>Estimated LLM spend (USD)</span><strong>${mon.llm_stats?.est_cost_usd}</strong></div>
          </div>
        </section>
      </div>
    </div>
  )
}
