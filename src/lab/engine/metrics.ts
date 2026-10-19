/**
 * Race metrics — small pure helpers over the engine.
 */
import type { DataSet } from './data.ts'
import type { Buf, Mlp } from './net.ts'
import { forwardBatch, makeBuf } from './net.ts'

/**
 * Classification accuracy of `net` on `data` (decision threshold 0.5),
 * using a caller-supplied buffer (the UI reuses one per lane per frame,
 * so this allocates nothing).
 */
export function accuracyBuf(net: Mlp, data: DataSet, buf: Buf): number {
  const m = data.n * 2
  const out = forwardBatch(net, data.xy, m, buf)
  let hit = 0
  for (let i = 0; i < m; i++) {
    const pred = out[i] >= 0.5 ? 1 : 0
    if (pred === data.labels[i]) hit++
  }
  return hit / m
}

/** Convenience wrapper that allocates its own buffer (tests, one-offs). */
export function accuracy(net: Mlp, data: DataSet): number {
  return accuracyBuf(net, data, makeBuf(net.sizes, data.n * 2))
}

/**
 * Mean binary cross-entropy of sigmoid outputs `out` against `labels`
 * (clamped against log(0)). The chip / results "loss" is this over the
 * full data, computed from the same forward pass as the accuracy.
 */
export function meanBCE(out: ArrayLike<number>, labels: Uint8Array, m: number): number {
  let s = 0
  for (let i = 0; i < m; i++) {
    const p = Math.min(1 - 1e-15, Math.max(1e-15, out[i]))
    s += -(labels[i] * Math.log(p) + (1 - labels[i]) * Math.log(1 - p))
  }
  return s / m
}

/**
 * First index `i` with `hist[i] >= target`, or −1 when never reached.
 * The caller adds 1 to report the 1-based step number.
 */
export function stepsToReach(hist: ArrayLike<number>, target: number): number {
  for (let i = 0; i < hist.length; i++) {
    if (hist[i] >= target) return i
  }
  return -1
}
