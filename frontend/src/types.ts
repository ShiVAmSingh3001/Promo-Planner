export type Role = 'planner' | 'manager'

export interface RuleCheck {
  rule_id: string
  label: string
  passed: boolean
  detail: string
}

export interface IntervalSummary {
  p10: number
  p50: number
  p90: number
  mean: number
  std: number
}

export interface EnrichedEvent {
  event_id: string
  retailer: string
  sku: string
  name?: string
  category?: string
  substitute_group: string
  week_in_quarter: number
  mechanic: string
  depth: number
  display: number
  feature: number
  support_label?: string
  regular_price: number
  wholesale_price: number
  unit_cost: number
  funding_share: number
  fees_inr: number
  baseline_units: number
  promo_units_mean: number
  dip_units: number
  cannibalization_margin_lost: number
  igp_mean: number
  promo_cost_mean: number
  net_profit_mean: number
  trade_spend: number
  roi_mean: number | null
  is_new_flavor: boolean
  has_violation: boolean
  rationale: string
  rule_checks: RuleCheck[]
  intervals: {
    units: IntervalSummary
    net_profit: IntervalSummary
    roi: IntervalSummary
  }
  actions_history?: Array<{
    action: string
    reason_code: string
    free_text: string
    actor: string
    created_at: string
  }>
}

export interface ScenarioSpec {
  retailers: string[]
  quarter: string
  budget_change_pct: number
  priority_categories: string[]
  priority_skus: string[]
  prioritize_new_flavors: boolean
  avoid_competitor_promo_weeks: boolean
  weeks_to_avoid: number[]
  depth_cap: number | null
  excluded_skus: string[]
  needs_clarification: boolean
  clarification_question: string | null
  quarter_supported: boolean
  quarter_note: string | null
}

export interface RetailerPlan {
  retailer: string
  status: string
  budget_inr: number
  trade_spend_inr: number
  expected_igp_inr: number
  expected_promo_cost_inr: number
  expected_net_profit_inr: number
  net_profit_p10_inr: number
  net_profit_p90_inr: number
  blackout_weeks: number[]
  allowed_depths: number[]
  competitor_promo_weeks_assumed: number[]
  open_violations: Array<{ rule_id: string; retailer: string; event_ids: string[]; message: string }>
  enriched_events: EnrichedEvent[]
  rejected_events: Array<Record<string, unknown>>
}

export interface TraceEntry {
  step: string
  agent: string
  status: string
  latency_ms: number
  detail: string
  ts: string
}

export interface PlanState {
  scenario_id: string
  request_text: string
  spec: ScenarioSpec | null
  freshness_ok: boolean
  freshness_note: string
  assumptions: string[]
  priority_profit_costs: Record<string, number>
  retailer_plans: Record<string, RetailerPlan>
  violations: Array<{ rule_id: string; retailer: string; event_ids: string[]; message: string }>
  loop_count: number
  insights: Array<{ retailer: string; sku: string; answer: string; cited_ids: string[]; has_evidence: boolean }>
  narratives: Record<string, {
    planner_summary: { text: string; used_fallback: boolean; grounded_100pct: boolean }
    retailer_pitch: { text: string; used_fallback: boolean; grounded_100pct: boolean }
  }>
  plan_hash: string | null
  approval_info: { approver: string; role: string; plan_hash: string; approved_at: string } | null
  writeback_result: { status: string; written?: boolean; already_written?: boolean; approver?: string; n_events?: number; plan_hash?: string; message?: string } | null
  shadow_mode: boolean
  trace: TraceEntry[]
  catalog: Array<{ sku: string; name: string; category: string; substitute_group: string; is_new_flavor: boolean }>
  new_flavor_skus: string[]
  benchmarks: {
    no_promotions_net_profit_inr: number
    last_year_net_profit_inr: number | null
    last_year_spend_inr: number | null
    rules_baseline_net_profit_inr: number | null
    rules_baseline_spend_inr: number | null
    oracle_net_profit_inr: number | null
    oracle_spend_inr: number | null
    share_of_oracle_captured: number | null
  }
}

export function fmtInr(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—'
  const sign = val < 0 ? '−' : ''
  return `${sign}₹${Math.abs(Math.round(val)).toLocaleString('en-IN')}`
}
