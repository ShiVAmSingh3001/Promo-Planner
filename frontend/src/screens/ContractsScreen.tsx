import { useEffect, useState } from 'react'
import { api } from '../api'
import { fmtInr, type Role } from '../types'

interface Props {
  role: Role
  userName: string
}

const EXTRACT_KEYS = [
  'retailer_id',
  'retailer_name',
  'effective_quarter',
  'quarterly_budget_inr',
  'slot_limit_per_week',
  'margin_floor',
  'funding_share',
  'allowed_depths',
  'display_fee_inr',
  'feature_fee_inr',
  'blackout_weeks_in_quarter',
  'max_events_per_sku_quarter',
  'min_gap_weeks',
]

export function ContractsScreen({ role, userName }: Props) {
  const [contracts, setContracts] = useState<Record<string, Record<string, unknown>>>({})
  const [pdfs, setPdfs] = useState<string[]>([])
  const [extracted, setExtracted] = useState<Record<string, any> | null>(null)
  const [uploading, setUploading] = useState(false)
  const [msg, setMsg] = useState<string | null>(null)

  const load = async () => {
    const res = await api.listContracts()
    setContracts(res.contracts)
    setPdfs(res.available_pdfs)
  }

  useEffect(() => {
    void load()
  }, [])

  const handleUpload = async (file: File | undefined) => {
    if (!file) return
    setUploading(true)
    setMsg(null)
    try {
      const res = await api.uploadContract(file)
      setExtracted(res.extracted)
      setMsg('Extracted with verified=false. Review every field beside its source quote before verifying.')
    } catch (e) {
      setMsg(`Error: ${e instanceof Error ? e.message : 'Upload failed'}`)
    } finally {
      setUploading(false)
    }
  }

  const handleVerify = async () => {
    if (!extracted) return
    const payload: Record<string, unknown> = { verified: true, source_file: extracted.source_file || null }
    for (const k of EXTRACT_KEYS) {
      payload[k] = extracted[k]?.value
    }
    try {
      await api.verifyContract(String(payload.retailer_id), payload, role, userName)
      setMsg(`Verified and saved terms for ${String(payload.retailer_id)}.`)
      setExtracted(null)
      await load()
    } catch (e) {
      setMsg(`Error: ${e instanceof Error ? e.message : 'Verify failed'}`)
    }
  }

  return (
    <div className="space-y-6">
      <div className="border-b border-slate-200 pb-4">
        <h1 className="text-lg font-semibold text-slate-900">4. Retailer Contracts</h1>
        <p className="mt-1 text-sm text-slate-600">
          Upload a contract PDF to extract rules with source quotes. Text from PDFs is untrusted data, and only human-verified values reach the rule engine.
        </p>
      </div>

      {msg && (
        <div className={`rounded border px-3 py-2 text-sm ${msg.startsWith('Error') ? 'border-red-300 bg-red-50 text-red-800' : 'border-slate-200 bg-slate-50 text-slate-800'}`}>
          {msg}
        </div>
      )}

      <section className="rounded border border-slate-200 p-4">
        <div className="mb-2 text-sm font-semibold text-slate-900">Upload Contract PDF</div>
        <input
          type="file"
          accept="application/pdf"
          disabled={uploading}
          onChange={(e) => void handleUpload(e.target.files?.[0])}
          className="text-sm text-slate-700"
        />
        {pdfs.length > 0 && (
          <div className="mt-2 text-xs text-slate-500">
            Generated sample PDFs on disk (in <code>data/contracts/</code>): {pdfs.join(', ')}
          </div>
        )}
      </section>

      {extracted && (
        <section className="space-y-3 rounded border border-slate-200 p-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900">Extracted Fields (unverified)</h2>
            <button
              onClick={handleVerify}
              className="rounded bg-blue-700 px-3 py-1.5 text-xs font-medium text-white hover:bg-blue-800"
            >
              Verify & Save Rules
            </button>
          </div>
          {extracted.injection_warning && (
            <div className="rounded border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-900">
              <strong>Security alert:</strong> {String(extracted.injection_warning)}
            </div>
          )}
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 text-slate-500">
                <tr>
                  <th className="py-1.5 pr-4">Field</th>
                  <th className="py-1.5 pr-4">Extracted value</th>
                  <th className="py-1.5">Source quote</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {EXTRACT_KEYS.map((k) => (
                  <tr key={k}>
                    <td className="py-1.5 pr-4 font-medium text-slate-800">{k}</td>
                    <td className="py-1.5 pr-4 font-mono text-slate-900">{JSON.stringify(extracted[k]?.value)}</td>
                    <td className="py-1.5 text-slate-600">{String(extracted[k]?.source_quote || '')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      <section className="rounded border border-slate-200 p-4">
        <h2 className="mb-3 text-sm font-semibold text-slate-900">Active Contract Terms</h2>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs tabular-nums">
            <thead className="border-b border-slate-200 text-slate-500">
              <tr>
                <th className="py-2 pr-3">Retailer</th>
                <th className="py-2 pr-3 text-right">Budget</th>
                <th className="py-2 pr-3 text-right">Slots/wk</th>
                <th className="py-2 pr-3 text-right">Margin floor</th>
                <th className="py-2 pr-3 text-right">Funding</th>
                <th className="py-2 pr-3">Depths</th>
                <th className="py-2 pr-3">Max / Gap</th>
                <th className="py-2 pr-3">Blackouts</th>
                <th className="py-2">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {Object.entries(contracts).map(([rid, c]) => (
                <tr key={rid}>
                  <td className="py-2 pr-3 font-medium text-slate-900">{rid} · {String(c.retailer_name)}</td>
                  <td className="py-2 pr-3 text-right">{fmtInr(Number(c.quarterly_budget_inr))}</td>
                  <td className="py-2 pr-3 text-right">{String(c.slot_limit_per_week)}</td>
                  <td className="py-2 pr-3 text-right">{(Number(c.margin_floor) * 100).toFixed(1)}%</td>
                  <td className="py-2 pr-3 text-right">{(Number(c.funding_share) * 100).toFixed(0)}%</td>
                  <td className="py-2 pr-3">{((c.allowed_depths as number[]) || []).map((d) => `${Math.round(d * 100)}%`).join(', ')}</td>
                  <td className="py-2 pr-3">{String(c.max_events_per_sku_quarter)} / {String(c.min_gap_weeks)}w</td>
                  <td className="py-2 pr-3">{((c.blackout_weeks_in_quarter as number[]) || []).map((w) => `W${w}`).join(', ') || 'none'}</td>
                  <td className="py-2">
                    <span className={`rounded px-1.5 py-0.5 font-medium ${c.verified ? 'bg-slate-100 text-slate-700' : 'bg-amber-50 text-amber-800'}`}>
                      {c.verified ? 'Verified' : 'Unverified'}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  )
}
