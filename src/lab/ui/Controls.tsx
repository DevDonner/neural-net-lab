/**
 * Control bar — pure presentational: every control reports intent up,
 * the parent owns all state.
 */
import { NET_ARCHS, type NetId } from '../engine/net.ts'
import { LR_MAX, LR_MIN, N_POINTS, SPEED_MAX, SPEED_MIN, type UrlParams } from '../engine/urlState.ts'

interface ControlsProps {
  params: UrlParams
  onPatch: (patch: Partial<UrlParams>) => void
  playing: boolean
  onTogglePlay: () => void
  onStepOnce: () => void
  onRerun: () => void
  onNewData: () => void
  onCopyLink: () => void
  copied: boolean
}

export function Controls({
  params,
  onPatch,
  playing,
  onTogglePlay,
  onStepOnce,
  onRerun,
  onNewData,
  onCopyLink,
  copied,
}: ControlsProps) {
  const toggleNet = (id: NetId) => {
    const on = params.nets.includes(id)
    if (on && params.nets.length === 1) return // keep at least one lane
    onPatch({ nets: NET_ARCHS.map((a) => a.id).filter((x) => (x === id ? !on : params.nets.includes(x))) })
  }

  return (
    <section className="flex flex-col gap-2 rounded-lg border border-edge bg-surface p-2 font-mono text-xs sm:p-3">
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-mute">nets</span>
        {NET_ARCHS.map((a) => {
          const on = params.nets.includes(a.id)
          return (
            <button
              key={a.id}
              type="button"
              aria-pressed={on}
              onClick={() => toggleNet(a.id)}
              className={`rounded border px-2 py-1 transition-colors ${
                on
                  ? 'border-accent/60 bg-accent/10 text-accent'
                  : 'border-edge text-mute hover:border-mute hover:text-slate-200'
              }`}
            >
              {a.label}
            </button>
          )
        })}
        <span className="mx-1 hidden h-4 w-px bg-edge sm:block" />
        <span className="text-mute">data</span>
        <div className="flex overflow-hidden rounded border border-edge">
          {(['spiral', 'moons'] as const).map((d) => (
            <button
              key={d}
              type="button"
              aria-pressed={params.data === d}
              onClick={() => onPatch({ data: d })}
              className={`px-2 py-1 ${params.data === d ? 'bg-accent/15 text-accent' : 'text-mute hover:text-slate-200'}`}
            >
              {d}
            </button>
          ))}
        </div>
        <span className="mx-1 hidden h-4 w-px bg-edge sm:block" />
        <span className="text-mute">points</span>
        <div className="flex overflow-hidden rounded border border-edge">
          {N_POINTS.map((n) => (
            <button
              key={n}
              type="button"
              aria-pressed={params.n === n}
              onClick={() => onPatch({ n })}
              className={`px-2 py-1 ${params.n === n ? 'bg-accent/15 text-accent' : 'text-mute hover:text-slate-200'}`}
            >
              {n}
            </button>
          ))}
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <label className="flex items-center gap-2 text-mute">
          lr
          <input
            type="range"
            min={LR_MIN}
            max={LR_MAX}
            step={0.005}
            value={params.lr}
            onChange={(e) => onPatch({ lr: Number(e.target.value) })}
            className="w-28 accent-[#5eead4]"
          />
          <span className="w-12 text-slate-200">{params.lr.toFixed(3)}</span>
        </label>

        <label className="flex items-center gap-2 text-mute">
          speed
          <input
            type="range"
            min={SPEED_MIN}
            max={SPEED_MAX}
            step={1}
            value={params.speed}
            onChange={(e) => onPatch({ speed: Number(e.target.value) })}
            className="w-24 accent-[#5eead4]"
          />
          <span className="w-10 text-slate-200">{params.speed}/f</span>
        </label>

        <span className="mx-1 hidden h-4 w-px bg-edge sm:block" />

        <span className="ml-auto flex flex-wrap items-center gap-2">
          <button type="button" onClick={onTogglePlay} className="rounded border border-accent/60 bg-accent/10 px-3 py-1 text-accent hover:bg-accent/20">
            {playing ? 'pause' : 'play'}
          </button>
          <button type="button" onClick={onStepOnce} className="rounded border border-edge px-2 py-1 text-slate-200 hover:border-mute">
            step
          </button>
          <button type="button" onClick={onRerun} className="rounded border border-edge px-2 py-1 text-slate-200 hover:border-mute">
            rerun
          </button>
          <button type="button" onClick={onNewData} className="rounded border border-edge px-2 py-1 text-slate-200 hover:border-mute">
            new data
          </button>
          <button type="button" onClick={onCopyLink} className="rounded border border-edge px-2 py-1 text-slate-200 hover:border-mute">
            {copied ? 'copied ✓' : 'copy link'}
          </button>
        </span>
      </div>
    </section>
  )
}
