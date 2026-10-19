/**
 * Results table — rows fill in when the race completes (all lanes share
 * one step budget, so they finish together).
 *
 * Verdicts: winner ⚡ (highest final accuracy) / learned (≥95 %) /
 * partial (80–95 %) / plateau (<80 %).
 */
import { NET_ARCHS, STEPS, paramCount, type NetId } from '../engine/net.ts'

export interface LaneResult {
  id: NetId
  acc: number
  loss: number
  /** 1-based step at which the lane first hit ≥95 % accuracy, or −1. */
  s95: number
  done: boolean
}

interface ResultsTableProps {
  results: LaneResult[]
  winner: NetId | null
}

const verdict = (r: LaneResult, winner: NetId | null): { text: string; cls: string } => {
  if (!r.done) return { text: '…', cls: 'text-mute' }
  if (r.id === winner) return { text: 'winner ⚡', cls: 'text-accent' }
  if (r.acc >= 0.95) return { text: 'learned', cls: 'text-slate-300' }
  if (r.acc >= 0.8) return { text: 'partial', cls: 'text-amber-300' }
  return { text: 'plateau', cls: 'text-red-400' }
}

export function ResultsTable({ results, winner }: ResultsTableProps) {
  return (
    <section className="rounded-lg border border-edge bg-surface">
      <h2 className="flex items-baseline justify-between gap-3 border-b border-edge px-3 py-2 font-mono text-xs uppercase tracking-widest text-mute">
        results
        <span className="hidden font-normal normal-case tracking-normal sm:inline">
          ⚡ winner = highest final accuracy · learned ≥ 95% · partial 80–95% · plateau &lt; 80%
        </span>
      </h2>
      <div className="overflow-x-auto">
        <table className="w-full font-mono text-xs">
          <thead>
            <tr className="text-left text-mute">
              <th className="px-3 py-2 font-normal">network</th>
              <th className="px-3 py-2 font-normal">params</th>
              <th className="px-3 py-2 font-normal">final acc</th>
              <th className="px-3 py-2 font-normal">final loss</th>
              <th className="px-3 py-2 font-normal">first ≥95 %</th>
              <th className="px-3 py-2 font-normal">verdict</th>
            </tr>
          </thead>
          <tbody>
            {results.map((r) => {
              const arch = NET_ARCHS.find((a) => a.id === r.id)!
              const v = verdict(r, winner)
              return (
                <tr key={r.id} className={`border-t border-edge/60 ${r.done && r.id === winner ? 'bg-accent/5' : ''}`}>
                  <td className="px-3 py-2">
                    <span className="font-bold text-slate-100">{arch.label}</span>
                    <span className="ml-2 hidden text-mute sm:inline">{arch.note}</span>
                  </td>
                  <td className="px-3 py-2 text-slate-300">{paramCount(arch.sizes)}</td>
                  <td className="px-3 py-2 text-slate-300">{r.done ? `${(r.acc * 100).toFixed(1)}%` : '—'}</td>
                  <td className="px-3 py-2 text-slate-300">{r.done ? r.loss.toFixed(3) : '—'}</td>
                  <td className="px-3 py-2 text-slate-300">{r.done && r.s95 > 0 ? `${r.s95}/${STEPS}` : '—'}</td>
                  <td className={`px-3 py-2 ${v.cls}`}>{v.text}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </section>
  )
}
