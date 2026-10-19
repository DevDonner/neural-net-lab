import assert from 'node:assert/strict'
import { test } from 'node:test'
import { makeData } from '../src/lab/engine/data.ts'
import { accuracy, accuracyBuf, meanBCE, stepsToReach } from '../src/lab/engine/metrics.ts'
import { initMlp, makeBuf } from '../src/lab/engine/net.ts'
import { mulberry32 } from '../src/lab/engine/rng.ts'

test('accuracy: an untrained [2,1] net predicts class 1 everywhere (p = 0.5)', () => {
  // w = b = 0 ⇒ p = 0.5 ⇒ pred = 1 for every point ⇒ acc = fraction of
  // label-1 points = exactly 0.5 on the balanced datasets.
  const net = initMlp([2, 1], mulberry32(0))
  net.w[0].fill(0)
  net.b[0].fill(0)
  for (const kind of ['spiral', 'moons'] as const) {
    assert.equal(accuracy(net, makeData(4183, kind, 150)), 0.5)
  }
})

test('meanBCE: p = 0.5 everywhere gives ln 2', () => {
  const out = new Float64Array(10).fill(0.5)
  const labels = new Uint8Array(10)
  assert.ok(Math.abs(meanBCE(out, labels, 10) - Math.log(2)) < 1e-12)
})

test('meanBCE: confident-correct outputs give ~0', () => {
  const out = new Float64Array([0.99, 0.01, 0.99])
  const labels = new Uint8Array([1, 0, 1])
  assert.ok(meanBCE(out, labels, 3) < 0.03)
})

test('accuracyBuf and accuracy agree (same buf reused, no allocation)', () => {
  const net = initMlp([2, 4, 1], mulberry32(3))
  const data = makeData(9, 'spiral', 100)
  const buf = makeBuf(net.sizes, 2 * 100)
  assert.equal(accuracyBuf(net, data, buf), accuracy(net, data))
})

test('stepsToReach: first index at/above target, or −1', () => {
  const hist = [0.9, 0.96, 0.9, 0.97]
  assert.equal(stepsToReach(hist, 0.95), 1)
  assert.equal(stepsToReach(hist, 0.97), 3)
  assert.equal(stepsToReach(hist, 0.99), -1)
  assert.equal(stepsToReach([], 0.5), -1)
})
