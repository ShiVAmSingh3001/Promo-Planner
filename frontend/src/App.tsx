import { useEffect, useState } from 'react'
import { api } from './api'
import type { PlanState, Role } from './types'
import { PlanScreen } from './screens/PlanScreen'
import { CalendarScreen } from './screens/CalendarScreen'
import { ApproveScreen } from './screens/ApproveScreen'
import { ContractsScreen } from './screens/ContractsScreen'
import { QualityScreen } from './screens/QualityScreen'

type Tab = 'plan' | 'calendar' | 'approve' | 'contracts' | 'quality'

const TABS: Array<{ id: Tab; label: string }> = [
  { id: 'plan', label: 'Plan' },
  { id: 'calendar', label: 'Calendar' },
  { id: 'approve', label: 'Approve' },
  { id: 'contracts', label: 'Contracts' },
  { id: 'quality', label: 'Quality' },
]

export default function App() {
  const [tab, setTab] = useState<Tab>('calendar')
  const [role, setRole] = useState<Role>('planner')
  const [userName, setUserName] = useState('utsav')
  const [plan, setPlan] = useState<PlanState | null>(null)
  const [provider, setProvider] = useState<string>('mock')
  const [shadowMode, setShadowMode] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)

  const refreshPlan = async () => {
    setError(null)
    try {
      const [h, p] = await Promise.all([api.health(), api.getCurrentPlan()])
      setProvider(h.llm_provider)
      setShadowMode(h.shadow_mode)
      setPlan(p)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to load backend')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    void refreshPlan()
  }, [])

  return (
    <div className="min-h-screen bg-white text-slate-900">
      <header className="sticky top-0 z-20 border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-5 py-3">
          <div className="flex items-center gap-3">
            <span className="text-sm font-semibold tracking-tight text-slate-900">
              PROMO PLANNER
            </span>
            <span className="rounded border border-amber-300 bg-amber-50 px-2 py-0.5 text-[11px] font-medium text-amber-800">
              synthetic data
            </span>
            <span className="rounded border border-slate-200 bg-slate-50 px-2 py-0.5 text-[11px] text-slate-600">
              LLM: {provider}
            </span>
            {shadowMode && (
              <span className="rounded border border-amber-300 bg-amber-50 px-2 py-0.5 text-[11px] font-medium text-amber-800">
                shadow mode (write-back off)
              </span>
            )}
          </div>

          <nav className="flex items-center gap-1">
            {TABS.map((t) => (
              <button
                key={t.id}
                onClick={() => setTab(t.id)}
                className={`rounded px-3 py-1.5 text-sm font-medium transition-colors ${
                  tab === t.id
                    ? 'bg-blue-700 text-white'
                    : 'text-slate-700 hover:bg-slate-100'
                }`}
              >
                {t.label}
              </button>
            ))}
          </nav>

          <div className="flex items-center gap-2 text-xs">
            <label className="text-slate-500">Role</label>
            <select
              value={role}
              onChange={(e) => setRole(e.target.value as Role)}
              className="rounded border border-slate-300 bg-white px-2 py-1 text-xs font-medium text-slate-900"
              aria-label="User role"
            >
              <option value="planner">Planner</option>
              <option value="manager">Category Manager</option>
            </select>
            <input
              value={userName}
              onChange={(e) => setUserName(e.target.value)}
              className="w-24 rounded border border-slate-300 px-2 py-1 text-xs text-slate-800"
              aria-label="User name"
            />
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-[1440px] px-5 py-5">
        {error && (
          <div className="mb-4 rounded border border-red-300 bg-red-50 px-3 py-2 text-sm text-red-800">
            {error}
          </div>
        )}
        {loading ? (
          <div className="py-12 text-sm text-slate-500">Loading promotion calendar…</div>
        ) : tab === 'plan' ? (
          <PlanScreen
            plan={plan}
            onPlanUpdated={(p) => {
              setPlan(p)
            }}
            onOpenCalendar={() => setTab('calendar')}
          />
        ) : tab === 'calendar' && plan ? (
          <CalendarScreen
            plan={plan}
            role={role}
            userName={userName}
            onPlanUpdated={setPlan}
          />
        ) : tab === 'approve' && plan ? (
          <ApproveScreen
            plan={plan}
            role={role}
            userName={userName}
            onPlanUpdated={setPlan}
          />
        ) : tab === 'contracts' ? (
          <ContractsScreen role={role} userName={userName} />
        ) : tab === 'quality' ? (
          <QualityScreen />
        ) : (
          <div className="py-12 text-sm text-slate-500">No plan loaded yet. Open Plan to run a scenario.</div>
        )}
      </main>
    </div>
  )
}
