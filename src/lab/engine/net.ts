/**
 * A tiny MLP — the whole "deep learning" of this lab.
 *
 * Architecture: layer sizes `sizes` (input 2 → tanh hidden layers → 1
 * sigmoid output). Weights are row-major `w[l][out * in + in]`, biases
 * `b[l]`. Loss: mean binary cross-entropy. Training: mini-batch SGD
 * (with momentum) or Adam, applied in place.
 *
 * Everything is deterministic given (init seed, data, lr, steps): same
 * inputs ⇒ bit-identical weights, in every environment.
 *
 * Points arrive as one flat row-major matrix `x` of `m * sizes[0]` floats
 * (2 columns). All scratch matrices are preallocated in a `Buf`, so a
 * forward pass or a training step allocates nothing — the UI can call
 * these per-frame without GC pressure.
 */

export interface Mlp {
  /** Neurons per layer, e.g. `[2, 8, 8, 1]`. */
  sizes: readonly number[]
  /** `w[l]` — row-major `[sizes[l+1] * sizes[l]]`. */
  w: Float64Array[]
  /** `b[l]` — `[sizes[l+1]]`. */
  b: Float64Array[]
}

/** The five race lanes (see DESIGN.md). Canonical order = lane order. */
export const NET_ARCHS = [
  { id: 'linear', label: 'linear', note: 'one line — no hidden layer', sizes: [2, 1] },
  { id: 'mlp4', label: 'mlp · 4', note: 'one hidden layer, narrow', sizes: [2, 4, 1] },
  { id: 'mlp16', label: 'mlp · 16', note: 'one hidden layer, wide', sizes: [2, 16, 1] },
  { id: 'deep8', label: 'deep · 8×8', note: 'two hidden layers', sizes: [2, 8, 8, 1] },
  { id: 'deep16', label: 'deep · 16×16', note: 'two hidden layers, rich', sizes: [2, 16, 16, 1] },
] as const
export type NetId = (typeof NET_ARCHS)[number]['id']
export type NetArch = (typeof NET_ARCHS)[number]
export const NET_IDS: readonly NetId[] = NET_ARCHS.map((a) => a.id)

export function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-z))
}

/** Xavier uniform init: U(−k, k), k = √(6/(fanIn+fanOut)). Deterministic in `rng`. */
export function initMlp(sizes: readonly number[], rng: () => number): Mlp {
  const w: Float64Array[] = []
  const b: Float64Array[] = []
  for (let l = 0; l < sizes.length - 1; l++) {
    const k = Math.sqrt(6 / (sizes[l] + sizes[l + 1]))
    const wi = new Float64Array(sizes[l + 1] * sizes[l])
    for (let j = 0; j < wi.length; j++) wi[j] = (rng() * 2 - 1) * k
    w.push(wi)
    b.push(new Float64Array(sizes[l + 1]))
  }
  return { sizes, w, b }
}

/** Deep copy (shapes are shared read-only constants). */
export function cloneMlp(net: Mlp): Mlp {
  return {
    sizes: net.sizes,
    w: net.w.map((w) => new Float64Array(w)),
    b: net.b.map((b) => new Float64Array(b)),
  }
}

/** Total trainable parameters for a shape. */
export function paramCount(sizes: readonly number[]): number {
  let p = 0
  for (let l = 0; l < sizes.length - 1; l++) p += sizes[l + 1] * (sizes[l] + 1)
  return p
}

/**
 * Preallocated scratch for a (net shape, point count) pair. All forward /
 * train calls for the same (sizes, m) share one Buf.
 */
export interface Buf {
  /** `pre[l+1]` — pre-activations entering layer l+1, `[m * sizes[l+1]]`; `pre[0]` is a stub. */
  pre: Float64Array[]
  /** `post[l]` — activations of layer l, `[m * sizes[l+1]]`; `post[L-2]` is the sigmoid output. */
  post: Float64Array[]
  /** Backward scratch per layer, `[m * sizes[l+1]]`. */
  dPre: Float64Array[]
  /** Output-layer delta, `[m]`. */
  dOut: Float64Array
  /** Weight / bias gradient scratch per layer. */
  gW: Float64Array[]
  gb: Float64Array[]
  /** SGD momentum velocities — lazily allocated by trainBatch. */
  vW?: Float64Array[]
  vb?: Float64Array[]
  /** Adam moment state — lazily allocated by stepAdam. */
  adam?: {
    mW: Float64Array[]
    vW: Float64Array[]
    mb: Float64Array[]
    vb: Float64Array[]
    /** Number of Adam ticks on this buf (bias-correction counter). */
    t: number
  }
}

export function makeBuf(sizes: readonly number[], m: number): Buf {
  const pre: Float64Array[] = [new Float64Array(0)]
  const post: Float64Array[] = []
  const dPre: Float64Array[] = []
  const gW: Float64Array[] = []
  const gb: Float64Array[] = []
  for (let l = 0; l < sizes.length - 1; l++) {
    const nOut = sizes[l + 1]
    pre.push(new Float64Array(m * nOut))
    post.push(new Float64Array(m * nOut))
    dPre.push(new Float64Array(m * nOut))
    gW.push(new Float64Array(nOut * sizes[l]))
    gb.push(new Float64Array(nOut))
  }
  return { pre, post, dPre, dOut: new Float64Array(m), gW, gb }
}

/**
 * Batched forward pass. `x` is `[m * sizes[0]]` row-major; returns the
 * sigmoid output row (a scratch slot — read it before the next call on
 * this Buf). Hidden layers are tanh, the last layer sigmoid.
 */
export function forwardBatch(net: Mlp, x: Float64Array, m: number, buf: Buf): Float64Array {
  const L = net.sizes.length
  let a = x
  for (let l = 0; l < L - 1; l++) {
    const nIn = net.sizes[l]
    const nOut = net.sizes[l + 1]
    const pre = buf.pre[l + 1]
    const post = buf.post[l]
    const last = l === L - 2
    for (let i = 0; i < m; i++) {
      const aBase = i * nIn
      const pBase = i * nOut
      for (let o = 0; o < nOut; o++) {
        let s = net.b[l][o]
        const wBase = o * nIn
        for (let k = 0; k < nIn; k++) s += net.w[l][wBase + k] * a[aBase + k]
        pre[pBase + o] = s
        post[pBase + o] = last ? sigmoid(pre[pBase + o]) : Math.tanh(pre[pBase + o])
      }
    }
    a = post
  }
  return a
}

/** Momentum coefficient for the race's SGD (see DESIGN.md). */
export const MU = 0.9

/** Points per mini-batch: ~1/10 of the dataset, always an exact divisor. */
export function batchSizeFor(m: number): number {
  let B = Math.max(1, Math.round(m / 10))
  while (m % B !== 0) B--
  return B
}

/** Fisher-Yates permutation over [0..m) — deterministic in `rng`. */
export function shuffledOrder(m: number, rng: () => number): Int32Array {
  const p = new Int32Array(m)
  for (let i = 0; i < m; i++) p[i] = i
  for (let i = m - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1))
    const t = p[i]
    p[i] = p[j]
    p[j] = t
  }
  return p
}

/**
 * Deterministic per-lane sub-seed: the same (seed, lane, salt) always
 * yields the same stream, so weight init (salt 0) and epoch shuffling
 * (salt 1) stay independent and both reproducible.
 */
export function laneSeed(seed: number, lane: number, salt = 0): number {
  return ((seed >>> 0) ^ Math.imul(lane + 1, 0x9e3779b9) ^ Math.imul(salt, 0x85ebca6b)) >>> 0
}

/**
 * Backprop over `count` gathered points: runs the forward pass, computes
 * the mean BCE, and fills the per-layer `gW`/`gb` gradient scratch in
 * `buf`. Returns the loss *before* any update; the caller applies the
 * parameter update (trainBatch / stepAdam) from those gradients.
 */
function backprop(
  net: Mlp,
  xb: Float64Array,
  labels: Uint8Array,
  count: number,
  buf: Buf,
): number {
  const L = net.sizes.length
  const out = forwardBatch(net, xb, count, buf)

  // Mean BCE over the batch (clamped against log(0)).
  let loss = 0
  for (let i = 0; i < count; i++) {
    const p = Math.min(1 - 1e-15, Math.max(1e-15, out[i]))
    loss += -(labels[i] * Math.log(p) + (1 - labels[i]) * Math.log(1 - p))
  }
  loss /= count

  // Output delta in pre-activation space: for mean BCE, the sigmoid
  // derivative cancels against the loss derivative, leaving ∂L/∂z = p − y.
  // (dOut is already ∂L/∂z — it must NOT be chained through σ′ again.)
  const dOut = buf.dOut
  for (let i = 0; i < count; i++) dOut[i] = (out[i] - labels[i]) / count

  let dPost = dOut // walking backwards; pre-space at the output layer
  for (let l = L - 2; l >= 0; l--) {
    const nIn = net.sizes[l]
    const nOut = net.sizes[l + 1]
    const act = buf.post[l] // this layer's activations (tanh or sigmoid)
    const inPost = l === 0 ? xb : buf.post[l - 1] // input to this layer
    const dPre = buf.dPre[l]
    const gW = buf.gW[l]
    const gb = buf.gb[l]
    const last = l === L - 2
    gW.fill(0)
    gb.fill(0)
    for (let i = 0; i < count; i++) {
      const iO = i * nOut
      const iIn = i * nIn
      for (let o = 0; o < nOut; o++) {
        const d = dPost[iO + o]
        // Hidden layers: chain through tanh, tanh'(z)=1−tanh². The output
        // layer's delta is already in pre-activation space (see above).
        const dpre = last ? d : d * (1 - act[iO + o] * act[iO + o])
        dPre[iO + o] = dpre
        gb[o] += dpre
        const wBase = o * nIn
        for (let k = 0; k < nIn; k++) gW[wBase + k] += dpre * inPost[iIn + k]
      }
    }
    // Propagate the delta into "post of layer l−1" space: dPre @ w.
    // Uses the pre-update weights (exactly the forward-pass weights);
    // the update functions apply their step after backprop returns.
    // Written into a slot that will be fully overwritten before the next
    // layer reads it, so no extra scratch is needed.
    if (l > 0) {
      const w = net.w[l]
      const dNext = buf.dPre[l - 1]
      for (let i = 0; i < count; i++) {
        const iO = i * nOut
        const iK = i * nIn
        for (let k = 0; k < nIn; k++) {
          let s = 0
          for (let o = 0; o < nOut; o++) s += dPre[iO + o] * w[o * nIn + k]
          dNext[iK + k] = s
        }
      }
      dPost = dNext
    }
  }
  return loss
}

/**
 * One momentum-SGD step over `count` gathered points:
 * `v = μv − lr·g; w += v` (μ = 0 gives plain vanilla GD). The velocity
 * state is lazily allocated in `buf`. `xb`/`labels` are the caller's
 * gathered batch (`count * sizes[0]` floats / `count` targets). Returns
 * the mean BCE over the batch *before* the update.
 */
export function trainBatch(
  net: Mlp,
  xb: Float64Array,
  labels: Uint8Array,
  count: number,
  lr: number,
  mu: number,
  buf: Buf,
): number {
  const loss = backprop(net, xb, labels, count, buf)
  if (mu === 0) {
    // Plain GD: no velocity state to allocate or update.
    for (let l = 0; l < net.w.length; l++) {
      const w = net.w[l]
      const g = buf.gW[l]
      for (let j = 0; j < w.length; j++) w[j] -= lr * g[j]
      const b = net.b[l]
      const gb = buf.gb[l]
      for (let o = 0; o < b.length; o++) b[o] -= lr * gb[o]
    }
    return loss
  }
  if (!buf.vW) {
    buf.vW = net.w.map((w) => new Float64Array(w.length))
    buf.vb = net.b.map((b) => new Float64Array(b.length))
  }
  for (let l = 0; l < net.w.length; l++) {
    const w = net.w[l]
    const vw = buf.vW![l]
    const g = buf.gW[l]
    for (let j = 0; j < w.length; j++) {
      vw[j] = mu * vw[j] - lr * g[j]
      w[j] += vw[j]
    }
    const b = net.b[l]
    const vb = buf.vb![l]
    const gb = buf.gb[l]
    for (let o = 0; o < b.length; o++) {
      vb[o] = mu * vb[o] - lr * gb[o]
      b[o] += vb[o]
    }
  }
  return loss
}

/** One full-batch vanilla-GD step (momentum 0). */
export function trainStep(net: Mlp, x: Float64Array, labels: Uint8Array, m: number, lr: number, buf: Buf): number {
  return trainBatch(net, x, labels, m, lr, 0, buf)
}

/** One mini-batch momentum-SGD step over a contiguous window. */
export function trainMiniBatch(
  net: Mlp,
  x: Float64Array,
  labels: Uint8Array,
  start: number,
  count: number,
  lr: number,
  mu: number,
  buf: Buf,
): number {
  const nIn0 = net.sizes[0]
  return trainBatch(
    net,
    x.subarray(start * nIn0, (start + count) * nIn0),
    labels.subarray(start, start + count),
    count,
    lr,
    mu,
    buf,
  )
}

/** Adam hyperparameters for the race (see DESIGN.md). */
export const ADAM_B1 = 0.9
export const ADAM_B2 = 0.999
export const ADAM_EPS = 1e-8

/** The race length: total training steps per lane (see DESIGN.md). */
export const STEPS = 1600

/**
 * One Adam step over `count` gathered points (bias-corrected first/second
 * moments, standard recipe). The moment state is lazily allocated in
 * `buf.adam` and advances one tick per call, so the tick count persists
 * across live learning-rate changes.
 */
export function stepAdam(
  net: Mlp,
  xb: Float64Array,
  labels: Uint8Array,
  count: number,
  lr: number,
  buf: Buf,
): number {
  const loss = backprop(net, xb, labels, count, buf)
  if (!buf.adam) {
    buf.adam = {
      mW: net.w.map((w) => new Float64Array(w.length)),
      vW: net.w.map((w) => new Float64Array(w.length)),
      mb: net.b.map((b) => new Float64Array(b.length)),
      vb: net.b.map((b) => new Float64Array(b.length)),
      t: 0,
    }
  }
  const A = buf.adam
  A.t++
  const c1 = 1 - ADAM_B1 ** A.t
  const c2 = 1 - ADAM_B2 ** A.t
  for (let l = 0; l < net.w.length; l++) {
    const w = net.w[l]
    const mW = A.mW[l]
    const vW = A.vW[l]
    const g = buf.gW[l]
    for (let j = 0; j < w.length; j++) {
      mW[j] = ADAM_B1 * mW[j] + (1 - ADAM_B1) * g[j]
      vW[j] = ADAM_B2 * vW[j] + (1 - ADAM_B2) * g[j] * g[j]
      w[j] -= lr * (mW[j] / c1) / (Math.sqrt(vW[j] / c2) + ADAM_EPS)
    }
    const b = net.b[l]
    const mb = A.mb[l]
    const vb = A.vb[l]
    const gb = buf.gb[l]
    for (let o = 0; o < b.length; o++) {
      mb[o] = ADAM_B1 * mb[o] + (1 - ADAM_B1) * gb[o]
      vb[o] = ADAM_B2 * vb[o] + (1 - ADAM_B2) * gb[o] * gb[o]
      b[o] -= lr * (mb[o] / c1) / (Math.sqrt(vb[o] / c2) + ADAM_EPS)
    }
  }
  return loss
}

/** Optimizer choice for a training run. */
export type Optim = { kind: 'sgd'; lr: number; mu?: number } | { kind: 'adam'; lr: number }

export interface RunResult {
  /** Final weights (a fresh object — the input is untouched). */
  net: Mlp
  /** Loss before each step (mean over that step's mini-batch). */
  losses: Float64Array
  /** Full-data accuracy after each step, step 1..steps. */
  accs: Float64Array
  /** Full-data mean BCE after each step (same forward pass as `accs`). */
  fullLosses: Float64Array
  /** The scratch buf after the last step — its Adam tick count and the
     net's weights define the exact state to continue live training from. */
  buf: Buf
  /** The active permutation after step `steps` (resumable shuffling). */
  perm: Int32Array
}

/**
 * Pure training run: clones `init` and takes `steps` mini-batch steps —
 * batch = batchSizeFor(m), epochs reshuffled by `orderRng` (Fisher-Yates)
 * — using `optim`, recording loss and full-data accuracy after each
 * step.
 *
 * `lrs`, when given, overrides `optim.lr` per step (`lrs[s]` is the
 * learning rate of step `s`) so a run that changed lr mid-way stays
 * reproducible.
 *
 * Used by tests and by the debug seam's deterministic scrub: the UI's
 * live loop performs the exact same sequence, so `setStep(n)` can
 * re-run from zero and land on the bit-identical live state.
 */
export function runTraining(
  init: Mlp,
  xy: Float64Array,
  labels: Uint8Array,
  m: number,
  optim: Optim,
  steps: number,
  orderRng: () => number,
  lrs?: Float64Array,
): RunResult {
  const net = cloneMlp(init)
  const buf = makeBuf(net.sizes, m)
  const nIn = net.sizes[0]
  const B = batchSizeFor(m)
  const epochs = m / B
  const xb = new Float64Array(B * nIn)
  const lb = new Uint8Array(B)
  let perm = shuffledOrder(m, orderRng)
  const losses = new Float64Array(steps)
  const accs = new Float64Array(steps)
  const fullLosses = new Float64Array(steps)
  for (let s = 0; s < steps; s++) {
    if (s > 0 && s % epochs === 0) perm = shuffledOrder(m, orderRng)
    const b0 = (s % epochs) * B
    for (let j = 0; j < B; j++) {
      const pi = perm[b0 + j]
      xb[j * nIn] = xy[pi * nIn]
      xb[j * nIn + 1] = xy[pi * nIn + 1]
      lb[j] = labels[pi]
    }
    const lr = lrs ? lrs[s] : optim.lr
    losses[s] =
      optim.kind === 'adam' ? stepAdam(net, xb, lb, B, lr, buf) : trainBatch(net, xb, lb, B, lr, optim.mu ?? 0, buf)
    let hit = 0
    let bce = 0
    const out = forwardBatch(net, xy, m, buf)
    for (let i = 0; i < m; i++) {
      const p = Math.min(1 - 1e-15, Math.max(1e-15, out[i]))
      hit += out[i] >= 0.5 ? labels[i] : 1 - labels[i]
      bce += -(labels[i] * Math.log(p) + (1 - labels[i]) * Math.log(1 - p))
    }
    accs[s] = hit / m
    fullLosses[s] = bce / m
  }
  return { net, losses, accs, fullLosses, buf, perm }
}
