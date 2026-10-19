/**
 * Shareable URL state — pure parse/build over `location.search`.
 *
 * Contract (same as the other labs): invalid fields are dropped
 * individually, never fatal. Canonical form omits every default, so a
 * plain share looks like `?seed=8241`.
 *
 *   ?seed=N & data=spiral|moons & n=100|150|300 & lr=0.005..0.2
 *   & speed=1..20 & nets=linear,mlp4,mlp16,deep8,deep16  (canonical order)
 */
import type { DataKind } from './data.ts'
import { NET_ARCHS, NET_IDS, type NetId } from './net.ts'

export const N_POINTS = [100, 150, 300] as const
export type NPoints = (typeof N_POINTS)[number]

/** Adam-scale learning-rate range (see DESIGN.md). */
export const LR_MIN = 0.005
export const LR_MAX = 0.2
export const SPEED_MIN = 1
export const SPEED_MAX = 20

export interface UrlParams {
  /** Shared seed, or null for "generate a new one". */
  seed: number | null
  /** Which dataset generator to use. */
  data: DataKind
  /** Points per class (2n total). */
  n: NPoints
  /** Learning rate (live-tunable mid-run). */
  lr: number
  /** Training steps per frame during playback. */
  speed: number
  /** Enabled nets in lane (canonical) order. */
  nets: NetId[]
}

export const DEFAULTS: Omit<UrlParams, 'seed'> = {
  data: 'spiral',
  n: 150,
  lr: 0.05,
  speed: 2,
  nets: NET_ARCHS.map((a) => a.id),
}

export function parseUrl(search: string): UrlParams {
  const q = new URLSearchParams(search)
  const p: UrlParams = {
    seed: null,
    data: DEFAULTS.data,
    n: DEFAULTS.n,
    lr: DEFAULTS.lr,
    speed: DEFAULTS.speed,
    nets: [...DEFAULTS.nets],
  }

  const seed = q.get('seed')
  if (seed !== null && /^\d+$/.test(seed)) {
    const v = Number(seed)
    if (Number.isSafeInteger(v) && v <= 0x7fffffff) p.seed = v
  }

  const data = q.get('data')
  if (data === 'spiral' || data === 'moons') p.data = data

  const n = q.get('n')
  if (n !== null) {
    const v = Number(n)
    if (N_POINTS.includes(v as NPoints)) p.n = v as NPoints
  }

  const lr = q.get('lr')
  if (lr !== null) {
    const v = Number(lr)
    if (Number.isFinite(v) && v >= LR_MIN && v <= LR_MAX) p.lr = v
  }

  const speed = q.get('speed')
  if (speed !== null) {
    const v = Number(speed)
    if (Number.isInteger(v) && v >= SPEED_MIN && v <= SPEED_MAX) p.speed = v
  }

  const nets = q.get('nets')
  if (nets !== null && nets.length > 0) {
    const enabled = new Set(nets.split(',').filter((s): s is NetId => (NET_IDS as readonly string[]).includes(s)))
    if (enabled.size > 0) p.nets = NET_ARCHS.map((a) => a.id).filter((id) => enabled.has(id))
  }

  return p
}

export function buildSearch(p: UrlParams): string {
  const q = new URLSearchParams()
  if (p.seed !== null) q.set('seed', String(p.seed))
  if (p.data !== DEFAULTS.data) q.set('data', p.data)
  if (p.n !== DEFAULTS.n) q.set('n', String(p.n))
  const lr = Math.round(p.lr * 1000) / 1000
  if (lr !== DEFAULTS.lr) q.set('lr', String(lr))
  if (p.speed !== DEFAULTS.speed) q.set('speed', String(p.speed))
  if (p.nets.length !== NET_ARCHS.length) q.set('nets', p.nets.join(','))
  const s = q.toString()
  return s ? `?${s}` : ''
}
