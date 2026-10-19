import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  NET_ARCHS,
  batchSizeFor,
  cloneMlp,
  forwardBatch,
  initMlp,
  laneSeed,
  makeBuf,
  paramCount,
  runTraining,
  shuffledOrder,
  sigmoid,
  stepAdam,
  trainBatch,
} from '../src/lab/engine/net.ts'
import { gaussian, mulberry32 } from '../src/lab/engine/rng.ts'

test('param counts for the five race lanes: 3 / 17 / 65 / 105 / 337', () => {
  assert.deepEqual(NET_ARCHS.map((a) => paramCount(a.sizes)), [3, 17, 65, 105, 337])
})

test('batchSizeFor is ~m/10 and always an exact divisor', () => {
  for (const m of [4, 20, 80, 200, 300, 600]) {
    const B = batchSizeFor(m)
    assert.ok(m % B === 0, `m=${m} B=${B}`)
    assert.ok(B >= 1)
  }
  assert.equal(batchSizeFor(300), 30)
})

test('shuffledOrder is a permutation, deterministic in the rng', () => {
  const a = shuffledOrder(10, mulberry32(3))
  const b = shuffledOrder(10, mulberry32(3))
  assert.deepEqual(Array.from(a), Array.from(b))
  assert.deepEqual([...Array.from(a)].sort((x, y) => x - y), [...Array(10).keys()])
})

test('laneSeed: stable, and different (lane, salt) streams diverge', () => {
  assert.equal(laneSeed(4183, 0, 0), laneSeed(4183, 0, 0))
  assert.notEqual(laneSeed(4183, 0, 0), laneSeed(4183, 1, 0))
  assert.notEqual(laneSeed(4183, 0, 0), laneSeed(4183, 0, 1))
})

test('initMlp: deterministic, biases zero, weights inside the Xavier bound', () => {
  const sizes = [2, 16, 16, 1]
  const a = initMlp(sizes, mulberry32(55))
  const b = initMlp(sizes, mulberry32(55))
  for (let l = 0; l < a.w.length; l++) {
    assert.deepEqual(a.w[l], b.w[l])
    assert.deepEqual(a.b[l], b.b[l])
  }
  for (let l = 0; l < a.w.length; l++) {
    const k = Math.sqrt(6 / (sizes[l] + sizes[l + 1]))
    for (let j = 0; j < a.w[l].length; j++) {
      assert.ok(Math.abs(a.w[l][j]) <= k + 1e-15, `w[${l}][${j}] out of Xavier bound`)
    }
    assert.deepEqual(Array.from(a.b[l]), new Array(a.b[l].length).fill(0))
  }
})

test('forwardBatch: deterministic, sigmoid output in (0,1)', () => {
  const net = initMlp([2, 8, 1], mulberry32(77))
  const xy = new Float64Array([0.3, -0.2, 1.1, 0.4, -0.9, 0.9])
  const bufA = makeBuf([2, 8, 1], 3)
  const bufB = makeBuf([2, 8, 1], 3)
  const oa = forwardBatch(net, xy, 3, bufA)
  const ob = forwardBatch(net, xy, 3, bufB)
  assert.deepEqual(Array.from(oa), Array.from(ob))
  for (let i = 0; i < 3; i++) assert.ok(oa[i] > 0 && oa[i] < 1)
})

// --- hand-computed gradient checks ------------------------------------------

test('trainBatch: one-point GD step matches the closed form exactly', () => {
  // [2,1] net, point (1, -1), label 0, w = [1, 2], b = 0, lr = 0.1.
  // z = -1, p = σ(-1), dL/dz = p − 0 ⇒ g = p·x, gb = p.
  const net = initMlp([2, 1], mulberry32(0))
  net.w[0].set([1, 2])
  net.b[0].set([0])
  const xb = new Float64Array([1, -1])
  const labels = new Uint8Array([0])
  const buf = makeBuf([2, 1], 1)
  const lr = 0.1
  const loss = trainBatch(net, xb, labels, 1, lr, 0, buf)

  const p = 1 / (1 + Math.exp(1)) // sigmoid(-1)
  const g = p // (p − label) / 1
  assert.ok(Math.abs(loss - -Math.log(1 - p)) < 1e-12, `loss ${loss}`)
  assert.ok(Math.abs(net.w[0][0] - (1 - lr * g * 1)) < 1e-12, `w0 ${net.w[0][0]}`)
  assert.ok(Math.abs(net.w[0][1] - (2 - lr * g * -1)) < 1e-12, `w1 ${net.w[0][1]}`)
  assert.ok(Math.abs(net.b[0][0] - -lr * g) < 1e-12, `b ${net.b[0][0]}`)
})

test('trainBatch: full-batch mean over two points matches the closed form', () => {
  // w = [1, 2], b = 0; points (1,−1,l=0) and (0,1,l=1).
  // z1 = −1, z2 = 2; per-point deltas dz1 = p1 − 0, dz2 = p2 − 1.
  // gW = mean(dz_i · x_i)  (NOT mean(dz) · mean(x) — x differs per point),
  // gb = mean(dz_i).
  const net = initMlp([2, 1], mulberry32(0))
  net.w[0].set([1, 2])
  net.b[0].set([0])
  const xb = new Float64Array([1, -1, 0, 1])
  const labels = new Uint8Array([0, 1])
  const buf = makeBuf([2, 1], 2)
  const lr = 0.1
  const loss = trainBatch(net, xb, labels, 2, lr, 0, buf)

  const p1 = sigmoid(-1)
  const p2 = sigmoid(2)
  const gW0 = p1 / 2 // (dz1·1 + dz2·0) / 2
  const gW1 = (-p1 + p2 - 1) / 2 // (dz1·(−1) + dz2·1) / 2 — not zero!
  const gb = (p1 + p2 - 1) / 2
  const expLoss = (-Math.log(1 - p1) - Math.log(p2)) / 2
  assert.ok(Math.abs(loss - expLoss) < 1e-12, `loss ${loss} vs ${expLoss}`)
  assert.ok(Math.abs(net.w[0][0] - (1 - lr * gW0)) < 1e-12, `w0 ${net.w[0][0]}`)
  assert.ok(Math.abs(net.w[0][1] - (2 - lr * gW1)) < 1e-12, `w1 ${net.w[0][1]}`)
  assert.ok(Math.abs(net.b[0][0] - -lr * gb) < 1e-12, `b ${net.b[0][0]}`)
})

test('stepAdam: first step is lr·sign(g) (bias correction makes it exact)', () => {
  // With a fresh state, m/c1 = g and √(v/c2) = |g|, so the update is
  // lr·g/(|g|+ε) ≈ lr·sign(g) to ~ε/|g| per parameter.
  const net = initMlp([2, 1], mulberry32(0))
  net.w[0].set([1, 2])
  net.b[0].set([0.3])
  const xb = new Float64Array([1, -1])
  const labels = new Uint8Array([0])
  const buf = makeBuf([2, 1], 1)
  const lr = 0.05
  stepAdam(net, xb, labels, 1, lr, buf)
  const p = sigmoid(-1) // g has sign (−, +, −): p>0, p·(−1)<0, gb=p>0
  assert.ok(Math.abs(net.w[0][0] - (1 - lr)) < 1e-6, `w0 ${net.w[0][0]} (p=${p})`)
  assert.ok(Math.abs(net.w[0][1] - (2 + lr)) < 1e-6, `w1 ${net.w[0][1]}`)
  assert.ok(Math.abs(net.b[0][0] - (0.3 - lr)) < 1e-6, `b ${net.b[0][0]}`)
})

// --- behavior ----------------------------------------------------------------

test('XOR: a line cannot learn it, one hidden layer can', () => {
  const xy = new Float64Array([0, 0, 1, 1, 0, 1, 1, 0])
  const labels = new Uint8Array([0, 0, 1, 1])
  const run = (sizes: readonly number[]) =>
    runTraining(initMlp(sizes, mulberry32(4242)), xy, labels, 4, { kind: 'adam', lr: 0.05 }, 4000, mulberry32(1234))
  assert.ok(run([2, 1]).accs[3999] <= 0.75, 'linear should stall on XOR')
  assert.equal(run([2, 4, 1]).accs[3999], 1)
})

test('gaussian blobs: a single linear net converges to ~100%', () => {
  const rng = mulberry32(777)
  const n = 40
  const xy = new Float64Array(4 * n)
  const labels = new Uint8Array(2 * n)
  const centers = [
    [-0.6, -0.4],
    [0.7, 0.5],
  ]
  for (let c = 0; c < 2; c++) {
    for (let k = 0; k < n; k++) {
      const i = (c * n + k) * 2
      xy[i] = centers[c][0] + 0.25 * gaussian(rng)
      xy[i + 1] = centers[c][1] + 0.25 * gaussian(rng)
      labels[c * n + k] = c
    }
  }
  const r = runTraining(
    initMlp([2, 1], mulberry32(4242)),
    xy,
    labels,
    2 * n,
    { kind: 'sgd', lr: 0.5, mu: 0.9 },
    500,
    mulberry32(1234),
  )
  assert.ok(r.accs[499] >= 0.99, `acc ${r.accs[499]}`)
})

test('runTraining: deterministic, and the input init is never mutated', () => {
  const init = initMlp([2, 8, 1], mulberry32(99))
  const before = cloneMlp(init)
  const xy = new Float64Array([0.2, -0.7, 1.0, 0.3, -0.4, 0.8, 0.9, -0.2])
  const labels = new Uint8Array([0, 1, 0, 1])
  const a = runTraining(init, xy, labels, 4, { kind: 'adam', lr: 0.05 }, 100, mulberry32(1))
  const b = runTraining(init, xy, labels, 4, { kind: 'adam', lr: 0.05 }, 100, mulberry32(1))
  for (let l = 0; l < init.w.length; l++) {
    assert.deepEqual(init.w[l], before.w[l])
    assert.deepEqual(init.b[l], before.b[l])
  }
  for (let l = 0; l < a.net.w.length; l++) {
    assert.deepEqual(a.net.w[l], b.net.w[l])
    assert.deepEqual(a.net.b[l], b.net.b[l])
  }
  assert.deepEqual(Array.from(a.losses), Array.from(b.losses))
})

test('runTraining: a per-step lr array reproduces the constant-lr run', () => {
  const xy = new Float64Array([0.2, -0.7, 1.0, 0.3, -0.4, 0.8])
  const labels = new Uint8Array([0, 1, 0])
  const init = initMlp([2, 4, 1], mulberry32(21))
  const a = runTraining(init, xy, labels, 3, { kind: 'adam', lr: 0.05 }, 60, mulberry32(5))
  const lrs = new Float64Array(60).fill(0.05)
  const b = runTraining(init, xy, labels, 3, { kind: 'adam', lr: 0.05 }, 60, mulberry32(5), lrs)
  assert.deepEqual(a.net.w[0], b.net.w[0])
  assert.deepEqual(a.net.w[1], b.net.w[1])
})
