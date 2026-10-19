/**
 * One race lane: the net's live decision field over the shared data
 * frame, the dataset points on top, and a sparkline of per-step batch
 * loss.
 *
 * The field is one forward pass per FIELD×FIELD pixel (sign of the
 * sigmoid output), written into a cached ImageData and CSS-upscaled for
 * smooth regions; the points are a separate crisp canvas layer. The net
 * is mutated in place by the parent's training loop, so the redraw is
 * keyed on the parent's `step` counter.
 */
import { useEffect, useRef } from 'react'
import { FRAME, type DataSet } from '../engine/data.ts'
import { forwardBatch, makeBuf, paramCount, STEPS, type Buf, type Mlp, type NetArch } from '../engine/net.ts'

const FIELD = 96 // native field resolution (CSS-upscaled, smoothed)
const SPARK_W = 240
const SPARK_H = 110
const SPARK_MAX = 0.8 // fixed loss scale (ln 2 ≈ 0.693 sits near the top)

// Drawn palette (canvas-only — never referenced from CSS, so nothing
// leaks into the host theme).
const C = {
  cls0: [28, 60, 66] as const, // teal tint
  cls1: [55, 39, 61] as const, // pink tint
  pt0: '#5eead4',
  pt1: '#f472b6',
  spark: '#5eead4',
}

interface LaneProps {
  arch: NetArch
  net: Mlp
  data: DataSet
  /** Global training counter — the redraw trigger. */
  step: number
  acc: number
  loss: number
  batchLossHist: Float64Array
  playing: boolean
  done: boolean
}

export function Lane({ arch, net, data, step, acc, loss, batchLossHist, playing, done }: LaneProps) {
  const fieldCanvasRef = useRef<HTMLCanvasElement>(null)
  const ptsCanvasRef = useRef<HTMLCanvasElement>(null)
  const sparkCanvasRef = useRef<HTMLCanvasElement>(null)
  const fieldBufRef = useRef<Buf | null>(null)
  const fieldImgRef = useRef<ImageData | null>(null)

  // Decision field: one forward pass per pixel into a cached ImageData.
  useEffect(() => {
    const canvas = fieldCanvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    if (!fieldBufRef.current) fieldBufRef.current = makeBuf(arch.sizes, 1)
    if (!fieldImgRef.current) fieldImgRef.current = new ImageData(FIELD, FIELD)
    const buf = fieldBufRef.current
    const d = fieldImgRef.current.data
    const fx = new Float64Array(2)
    const span = 2 * FRAME
    for (let row = 0; row < FIELD; row++) {
      const y = FRAME - (span * row) / (FIELD - 1)
      for (let col = 0; col < FIELD; col++) {
        fx[0] = -FRAME + (span * col) / (FIELD - 1)
        fx[1] = y
        const out = forwardBatch(net, fx, 1, buf)
        const c = out[0] >= 0.5 ? C.cls1 : C.cls0
        const o = (row * FIELD + col) * 4
        d[o] = c[0]
        d[o + 1] = c[1]
        d[o + 2] = c[2]
        d[o + 3] = 255
      }
    }
    ctx.putImageData(fieldImgRef.current, 0, 0)
  }, [net, step, data, arch.sizes])

  // Dataset points — a crisp layer above the smoothed field.
  useEffect(() => {
    const canvas = ptsCanvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    const dpr = window.devicePixelRatio || 1
    const S = 320 // logical px
    canvas.width = Math.round(S * dpr)
    canvas.height = Math.round(S * dpr)
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, S, S)
    const m = data.n * 2
    const px = (v: number) => ((v + FRAME) / (2 * FRAME)) * S
    for (let i = 0; i < m; i++) {
      const x = px(data.xy[i * 2])
      const y = px(data.xy[i * 2 + 1])
      ctx.beginPath()
      ctx.arc(x, y, 2.4, 0, Math.PI * 2)
      ctx.fillStyle = data.labels[i] === 1 ? C.pt1 : C.pt0
      ctx.fill()
      ctx.strokeStyle = 'rgba(10, 15, 25, 0.8)'
      ctx.lineWidth = 0.8
      ctx.stroke()
    }
  }, [data])

  // Batch-loss sparkline (noisy, authentic — the step's mini-batch mean).
  useEffect(() => {
    const canvas = sparkCanvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    const dpr = window.devicePixelRatio || 1
    canvas.width = Math.round(SPARK_W * dpr)
    canvas.height = Math.round(SPARK_H * dpr)
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.fillStyle = '#0e1622'
    ctx.fillRect(0, 0, SPARK_W, SPARK_H)
    const yOf = (v: number) => SPARK_H - (Math.min(v, SPARK_MAX) / SPARK_MAX) * SPARK_H
    // ln 2 reference — where an untrained net sits.
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.3)'
    ctx.setLineDash([3, 3])
    ctx.beginPath()
    ctx.moveTo(0, yOf(Math.log(2)))
    ctx.lineTo(SPARK_W, yOf(Math.log(2)))
    ctx.stroke()
    ctx.setLineDash([])
    if (step > 0) {
      const n = step
      const stride = Math.max(1, Math.floor(n / SPARK_W))
      ctx.strokeStyle = C.spark
      ctx.lineWidth = 1
      ctx.beginPath()
      let first = true
      for (let s = 0; s < n; s += stride) {
        const x = (s / (STEPS - 1)) * SPARK_W
        const y = yOf(batchLossHist[s])
        if (first) {
          ctx.moveTo(x, y)
          first = false
        } else {
          ctx.lineTo(x, y)
        }
      }
      ctx.lineTo(((n - 1) / (STEPS - 1)) * SPARK_W, yOf(batchLossHist[n - 1]))
      ctx.stroke()
    }
  }, [step, batchLossHist])

  return (
    <section className="rounded-lg border border-edge bg-surface p-2 sm:p-3">
      <div className="mb-2 flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1 font-mono text-xs">
        <span className="text-sm font-bold tracking-wide text-accent">{arch.label}</span>
        <span className="hidden text-mute sm:inline">
          {arch.note} · {paramCount(arch.sizes)} params
        </span>
        <span className={done ? 'text-accent' : playing ? 'text-amber-300' : 'text-mute'}>
          acc {(acc * 100).toFixed(1)}% · loss {loss.toFixed(3)}
        </span>
      </div>
      <div className="flex flex-wrap items-center justify-center gap-4">
        <div className="relative aspect-square w-full" style={{ maxWidth: 320 }}>
          <canvas
            ref={fieldCanvasRef}
            width={FIELD}
            height={FIELD}
            aria-hidden
            className="absolute inset-0 h-full w-full rounded"
          />
          <canvas
            ref={ptsCanvasRef}
            role="img"
            aria-label={`Decision field for ${arch.label}: teal and pink regions with the shared dataset points`}
            className="absolute inset-0 h-full w-full"
          />
        </div>
        <div className="flex min-w-0 flex-col gap-1">
          <canvas
            ref={sparkCanvasRef}
            role="img"
            aria-label={`${arch.label} batch loss over training steps`}
            className="block w-full rounded"
            style={{ maxWidth: SPARK_W, aspectRatio: `${SPARK_W}/${SPARK_H}` }}
          />
          <div className="font-mono text-[10px] text-mute">batch loss per step · dashed = ln 2</div>
        </div>
      </div>
    </section>
  )
}
