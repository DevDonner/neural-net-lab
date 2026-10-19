/**
 * Datasets — pure seeded generators of 2-D binary classification points.
 *
 * Both generators draw into the same fixed frame [-FRAME, FRAME]² so every
 * lane (and every dataset) is directly comparable:
 *
 * - `spiral`: two arms making one and a half turns, offset by π. The
 *   classic problem flat/wide nets plateau on — see DESIGN.md.
 * - `moons`: two interleaved half-arcs. Medium difficulty: a single line is
 *   not enough, a little bend is.
 */
import { gaussian, mulberry32 } from './rng.ts'

export type DataKind = 'spiral' | 'moons'

export interface DataSet {
  kind: DataKind
  /** Points per class (2n total). */
  n: number
  /** Interleaved coords `[x0, y0, x1, y1, …]` — `4n` floats. */
  xy: Float64Array
  /** Label per point (0/1), aligned with `xy`. */
  labels: Uint8Array
}

/** Fixed drawing frame (see DESIGN.md). */
export const FRAME = 1.7

const SPIRAL_TURNS = 3 * Math.PI // one and a half turns per arm
const SPIRAL_NOISE = 0.05
const MOON_NOISE = 0.06

/**
 * Deterministic dataset. `seed` is mixed with a per-kind constant so the
 * same seed gives different data for different kinds (both still
 * deterministic).
 */
export function makeData(seed: number, kind: DataKind, n: number): DataSet {
  const rng = mulberry32((seed ^ (kind === 'moons' ? 0x9e3779b9 : 0x1234abcd)) >>> 0)
  const xy = new Float64Array(4 * n)
  const labels = new Uint8Array(2 * n)
  for (let c = 0; c < 2; c++) {
    for (let k = 0; k < n; k++) {
      const t = n === 1 ? 0 : k / (n - 1)
      let x: number
      let y: number
      if (kind === 'spiral') {
        const r = 0.15 + 0.85 * t
        const a = SPIRAL_TURNS * t + c * Math.PI
        x = r * Math.cos(a) + SPIRAL_NOISE * gaussian(rng)
        y = r * Math.sin(a) + SPIRAL_NOISE * gaussian(rng)
      } else {
        // Half-arcs of radius 1; class 1 is shifted right/down so the arcs
        // interleave (class 1's left end sits inside class 0's half-disk).
        const a = Math.PI * t
        const cx = c === 1 ? 0.55 : -0.55
        const cy = c === 1 ? -0.05 : -0.55
        x = Math.cos(a) + cx + MOON_NOISE * gaussian(rng)
        y = Math.sin(a) + cy + MOON_NOISE * gaussian(rng)
      }
      const i = (c * n + k) * 2
      xy[i] = x
      xy[i + 1] = y
      labels[c * n + k] = c
    }
  }
  return { kind, n, xy, labels }
}
