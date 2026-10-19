import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { meta } from './meta.ts'
import { makeData, type DataSet } from './engine/data.ts'
import {
  STEPS,
  NET_ARCHS,
  NET_IDS,
  batchSizeFor,
  cloneMlp,
  forwardBatch,
  initMlp,
  laneSeed,
  makeBuf,
  runTraining,
  shuffledOrder,
  stepAdam,
  type Buf,
  type Mlp,
  type NetArch,
  type NetId,
} from './engine/net.ts'
import { meanBCE, stepsToReach } from './engine/metrics.ts'
import { mulberry32, randomSeed } from './engine/rng.ts'
import { SPEED_MAX, SPEED_MIN, buildSearch, parseUrl, type UrlParams } from './engine/urlState.ts'
import { Brief } from './ui/Brief.tsx'
import { Controls } from './ui/Controls.tsx'
import { Lane } from './ui/Lane.tsx'
import { ResultsTable, type LaneResult } from './ui/ResultsTable.tsx'

/**
 * Neural Net Lab root.
 *
 * Contract (portfolio LABS.md): default export, no props, fills its
 * container, imports only react + files in this folder.
 *
 * Playback model: five nets train in lockstep on one seeded dataset.
 * Per-lane training state lives in refs (nets are mutated in place —
 * React never sees them); a single global `step` counter advances
 * `params.speed` steps per rAF frame and the lanes redraw on it. lr is
 * live-tunable: each step records the lr it used in a history buffer, so
 * the debug seam's setStep(n) can replay the exact same trajectory —
 * same stepping code as the live loop ⇒ bit-identical state.
 *
 * Structural change (seed / data / n / nets) ⇒ lanes rebuild, step
 * resets, auto-play. lr and speed are non-structural (live-tunable).
 */

export interface NetLabDebug {
  getState(): unknown
  setStep(n: number): void
  play(): void
  pause(): void
  stepOnce(): void
  rerun(): void
}

declare global {
  interface Window {
    __NETLAB__?: NetLabDebug
  }
}

/** Mutable per-lane training state (never touched by React renders). */
interface LaneState {
  id: NetId
  /** Canonical lane index in NET_ARCHS (drives laneSeed). */
  lane: number
  /** Frozen initial weights — the replay start point. */
  init: Mlp
  /** Live weights, mutated in place by the training step. */
  net: Mlp
  /** Training scratch (full-data sized; holds the Adam state). */
  buf: Buf
  /** Active permutation for mini-batch sampling. */
  perm: Int32Array
  orderRng: () => number
  xb: Float64Array
  lb: Uint8Array
  B: number
  epochs: number
  /** Full-data accuracy after each step s (0-based). */
  accHist: Float64Array
  fullLossHist: Float64Array
  /** Mean BCE of the step's mini-batch (the sparkline — noisy on purpose). */
  batchLossHist: Float64Array
  /** Untrained baseline (the chip's value at step 0). */
  acc0: number
  loss0: number
}

export default function NeuralNetLab() {
  // Canonicalize the URL on load: a shared seed is kept, otherwise a fresh
  // one is minted and written back so every load is shareable.
  const [params, setParams] = useState<UrlParams>(() => {
    const p = parseUrl(window.location.search)
    if (p.seed === null) {
      const np = { ...p, seed: randomSeed() }
      window.history.replaceState(null, '', buildSearch(np))
      return np
    }
    return p
  })

  // The dataset is a pure function of the URL — no separate state.
  const data = useMemo<DataSet>(
    () => makeData(params.seed as number, params.data, params.n),
    [params.seed, params.data, params.n],
  )

  const [step, setStep] = useState(0)
  const [playing, setPlaying] = useState(true)
  const [copied, setCopied] = useState(false)

  const paramsRef = useRef(params)
  paramsRef.current = params
  const stepRef = useRef(0)
  const dataRef = useRef(data)
  dataRef.current = data
  const lrHistRef = useRef(new Float64Array(STEPS))

  /** Rebuild every lane fresh from (seed, data, enabled nets). */
  const rebuildLanes = useCallback((): LaneState[] => {
    const d = dataRef.current
    const seed = paramsRef.current.seed as number
    const m = d.n * 2
    const B = batchSizeFor(m)
    return paramsRef.current.nets.map((id) => {
      const lane = NET_IDS.indexOf(id)
      const arch = NET_ARCHS[lane]
      const init = initMlp(arch.sizes, mulberry32(laneSeed(seed, lane, 0)))
      const buf = makeBuf(arch.sizes, m)
      const out = forwardBatch(init, d.xy, m, buf)
      let hit = 0
      for (let i = 0; i < m; i++) hit += out[i] >= 0.5 ? d.labels[i] : 1 - d.labels[i]
      const orderRng = mulberry32(laneSeed(seed, lane, 1))
      return {
        id,
        lane,
        init,
        net: cloneMlp(init),
        buf,
        perm: shuffledOrder(m, orderRng),
        orderRng,
        xb: new Float64Array(2 * B),
        lb: new Uint8Array(B),
        B,
        epochs: m / B,
        accHist: new Float64Array(STEPS),
        fullLossHist: new Float64Array(STEPS),
        batchLossHist: new Float64Array(STEPS),
        acc0: hit / m,
        loss0: meanBCE(out, d.labels, m),
      }
    })
  }, [])

  const lanesRef = useRef<LaneState[]>([])
  if (lanesRef.current.length === 0) lanesRef.current = rebuildLanes()

  /**
   * Advance every lane by one global step `g`. Identical sequence to
   * runTraining (reshuffle window, batch gather, Adam step, full-data
   * evaluation) — that shared code path is what makes setStep scrubs
   * bit-exact.
   */
  const advanceLanes = useCallback((g: number, lr: number) => {
    const d = dataRef.current
    const m = d.n * 2
    for (const L of lanesRef.current) {
      if (g > 0 && g % L.epochs === 0) L.perm = shuffledOrder(m, L.orderRng)
      const b0 = (g % L.epochs) * L.B
      for (let j = 0; j < L.B; j++) {
        const pi = L.perm[b0 + j]
        L.xb[j * 2] = d.xy[pi * 2]
        L.xb[j * 2 + 1] = d.xy[pi * 2 + 1]
        L.lb[j] = d.labels[pi]
      }
      L.batchLossHist[g] = stepAdam(L.net, L.xb, L.lb, L.B, lr, L.buf)
      const out = forwardBatch(L.net, d.xy, m, L.buf)
      let hit = 0
      let bce = 0
      for (let i = 0; i < m; i++) {
        const o = out[i]
        hit += o >= 0.5 ? d.labels[i] : 1 - d.labels[i]
        const p = Math.min(1 - 1e-15, Math.max(1e-15, o))
        bce += -(d.labels[i] * Math.log(p) + (1 - d.labels[i]) * Math.log(1 - p))
      }
      L.accHist[g] = hit / m
      L.fullLossHist[g] = bce / m
    }
    lrHistRef.current[g] = lr
  }, [])

  // Structural parameter change ⇒ fresh lanes + fresh run (auto-plays).
  const structuralKey = [params.seed, params.data, params.n, params.nets.join(',')].join(':')
  const firstStructural = useRef(true)
  useEffect(() => {
    if (firstStructural.current) {
      firstStructural.current = false
      return
    }
    lanesRef.current = rebuildLanes()
    lrHistRef.current.fill(paramsRef.current.lr)
    stepRef.current = 0
    setStep(0)
    setPlaying(true)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [structuralKey])

  // Playback loop: advance the global counter at `speed` steps/frame.
  // Reads params through the ref so slider changes apply live without
  // restarting the loop.
  useEffect(() => {
    if (!playing) return
    let raf = 0
    const tick = () => {
      const s = stepRef.current
      if (s < STEPS) {
        const next = Math.min(s + paramsRef.current.speed, STEPS)
        for (let g = s; g < next; g++) advanceLanes(g, paramsRef.current.lr)
        stepRef.current = next
        setStep(next)
      }
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [playing, structuralKey, advanceLanes])

  useEffect(() => {
    if (step >= STEPS) setPlaying(false)
  }, [step])

  // URL stays shareable as params change.
  useEffect(() => {
    window.history.replaceState(null, '', buildSearch(params))
  }, [params])

  const patchParams = useCallback((patch: Partial<UrlParams>) => {
    setParams((p) => ({ ...p, ...patch }))
  }, [])

  const rerun = useCallback(() => {
    lanesRef.current = rebuildLanes()
    lrHistRef.current.fill(paramsRef.current.lr)
    stepRef.current = 0
    setStep(0)
    setPlaying(true)
  }, [rebuildLanes])

  const newData = useCallback(() => {
    setParams((p) => ({ ...p, seed: randomSeed() }))
  }, [])

  const stepOnce = useCallback(() => {
    setPlaying(false)
    const s = stepRef.current
    if (s < STEPS) {
      advanceLanes(s, paramsRef.current.lr)
      stepRef.current = s + 1
      setStep(s + 1)
    }
  }, [advanceLanes])

  const togglePlay = useCallback(() => {
    if (stepRef.current >= STEPS) {
      rerun()
      return
    }
    setPlaying((p) => !p)
  }, [rerun])

  const bumpSpeed = useCallback((d: number) => {
    setParams((p) => ({ ...p, speed: Math.max(SPEED_MIN, Math.min(SPEED_MAX, p.speed + d)) }))
  }, [])

  const copyLink = useCallback(() => {
    const url = window.location.origin + window.location.pathname + buildSearch(params)
    if (navigator.clipboard?.writeText) {
      navigator.clipboard.writeText(url).then(
        () => {
          setCopied(true)
          window.setTimeout(() => setCopied(false), 1500)
        },
        () => undefined,
      )
    }
  }, [params])

  // --- keyboard ----------------------------------------------------------
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null
      if (t && (t.tagName === 'INPUT' || t.tagName === 'SELECT' || t.tagName === 'TEXTAREA')) return
      switch (e.key) {
        case ' ':
          e.preventDefault()
          togglePlay()
          break
        case 's':
        case 'S':
          stepOnce()
          break
        case 'r':
        case 'R':
          rerun()
          break
        case 'n':
        case 'N':
          newData()
          break
        case 'ArrowUp':
          e.preventDefault()
          bumpSpeed(2)
          break
        case 'ArrowDown':
          e.preventDefault()
          bumpSpeed(-2)
          break
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [togglePlay, stepOnce, rerun, newData, bumpSpeed])

  // --- debug seam --------------------------------------------------------
  // Read-backs must be correct in the *same task* as a seam mutation
  // (typing-lab F4 class): a viewRef mirror is refreshed on every render,
  // and each mutation patches it optimistically before calling setState.
  const done = step >= STEPS
  const viewRef = useRef({ params, step, playing, done })
  viewRef.current = { params, step, playing, done }

  useEffect(() => {
    window.__NETLAB__ = {
      getState: () => {
        const v = viewRef.current
        return {
          params: v.params,
          step: v.step,
          playing: v.playing,
          done: v.done,
          steps: STEPS,
          lanes: lanesRef.current.map((L) => ({
            id: L.id,
            acc: v.step === 0 ? L.acc0 : L.accHist[v.step - 1],
            loss: v.step === 0 ? L.loss0 : L.fullLossHist[v.step - 1],
          })),
        }
      },
      setStep: (nRaw: number) => {
        const n = Math.max(0, Math.min(Math.round(nRaw), STEPS))
        if (n === stepRef.current) return
        const v = viewRef.current
        const seed = v.params.seed as number
        const d = dataRef.current
        const m = d.n * 2
        const lh = lrHistRef.current
        // Forward-scrubbed steps were never live-stepped: fill the
        // recorded history with the current lr (what live play would
        // have written) so the replay stays faithful.
        for (let s = stepRef.current; s < n; s++) lh[s] = v.params.lr
        for (const L of lanesRef.current) {
          const res = runTraining(
            L.init,
            d.xy,
            d.labels,
            m,
            { kind: 'adam', lr: 1 },
            n,
            mulberry32(laneSeed(seed, L.lane, 1)),
            lh,
          )
          L.net = res.net
          L.buf = res.buf
          L.perm = res.perm
          L.batchLossHist.set(res.losses.subarray(0, n))
          L.accHist.set(res.accs.subarray(0, n))
          L.fullLossHist.set(res.fullLosses.subarray(0, n))
        }
        stepRef.current = n
        viewRef.current = { ...viewRef.current, step: n, done: n >= STEPS }
        setStep(n)
      },
      play: () => {
        viewRef.current = { ...viewRef.current, playing: true }
        setPlaying(true)
      },
      pause: () => {
        viewRef.current = { ...viewRef.current, playing: false }
        setPlaying(false)
      },
      stepOnce,
      rerun: () => {
        viewRef.current = { ...viewRef.current, step: 0, playing: true }
        rerun()
      },
    }
    return () => {
      delete window.__NETLAB__
    }
  }, [stepOnce, rerun])

  // --- render ------------------------------------------------------------
  const lanes = lanesRef.current
  const results: LaneResult[] = lanes.map((L) => {
    const acc = step === 0 ? L.acc0 : L.accHist[step - 1]
    const loss = step === 0 ? L.loss0 : L.fullLossHist[step - 1]
    const s95 = done ? stepsToReach(L.accHist, 0.95) : -1
    return { id: L.id, acc, loss, s95: s95 >= 0 ? s95 + 1 : -1, done }
  })
  const winnerId = results.length ? results.reduce((a, b) => (b.acc > a.acc ? b : a)).id : null

  return (
    <div className="flex h-full flex-col gap-3 overflow-y-auto p-3 sm:p-4">
      {/* header */}
      <header className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 border-b border-edge pb-3">
        <div className="flex min-w-0 items-baseline gap-2.5">
          <span className="font-mono text-sm font-bold text-accent">{'>'}_</span>
          <h1 className="font-display text-sm font-semibold tracking-tight text-slate-100">{meta.title}</h1>
          <span className="hidden truncate text-xs text-mute lg:inline">— {meta.tagline}</span>
        </div>
        <div aria-hidden className="flex items-center gap-4 font-mono text-xs sm:text-sm">
          <span className="text-mute">seed {params.seed}</span>
          <span className={done ? 'text-accent' : playing ? 'text-amber-300' : 'text-mute'}>
            {done ? 'race complete' : playing ? 'training' : 'paused'}
          </span>
        </div>
      </header>
      <p className="sr-only" aria-live="polite">
        {done ? 'Race complete.' : playing ? 'Training running.' : 'Training paused.'}
      </p>

      <Controls
        params={params}
        onPatch={patchParams}
        playing={playing}
        onTogglePlay={togglePlay}
        onStepOnce={stepOnce}
        onRerun={rerun}
        onNewData={newData}
        onCopyLink={copyLink}
        copied={copied}
      />

      <Brief />

      {/* race lanes */}
      <div className="flex flex-col gap-3">
        {lanes.map((L, i) => (
          <Lane
            key={L.id}
            arch={NET_ARCHS[L.lane] as NetArch}
            net={L.net}
            data={data}
            step={step}
            acc={results[i].acc}
            loss={results[i].loss}
            batchLossHist={L.batchLossHist}
            playing={playing}
            done={done}
          />
        ))}
      </div>

      {/* progress + hints */}
      <div className="flex items-center gap-3 font-mono text-xs text-mute">
        <div className="h-1.5 flex-1 overflow-hidden rounded bg-edge">
          <div className="h-full bg-accent transition-[width] duration-75" style={{ width: `${Math.min(100, (step / STEPS) * 100)}%` }} />
        </div>
        <span>
          {step}/{STEPS}
        </span>
        <span className="hidden sm:inline">[space] play/pause · [s] step · [r] rerun · [n] new data · [↑/↓] speed</span>
      </div>

      <ResultsTable results={results} winner={winnerId} />
    </div>
  )
}
