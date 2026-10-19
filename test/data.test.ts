import assert from 'node:assert/strict'
import { test } from 'node:test'
import { FRAME, makeData, type DataKind } from '../src/lab/engine/data.ts'

const KINDS: DataKind[] = ['spiral', 'moons']

for (const kind of KINDS) {
  test(`${kind}: deterministic for a fixed (seed, n)`, () => {
    const a = makeData(8241, kind, 150)
    const b = makeData(8241, kind, 150)
    assert.deepEqual(a.xy, b.xy)
    assert.deepEqual(a.labels, b.labels)
  })

  test(`${kind}: all points stay inside the [-FRAME, FRAME]² drawing frame`, () => {
    for (const n of [100, 150, 300]) {
      const d = makeData(4183, kind, n)
      for (let i = 0; i < 4 * n; i++) {
        assert.ok(Math.abs(d.xy[i]) <= FRAME, `xy[${i}] = ${d.xy[i]}`)
        assert.ok(Number.isFinite(d.xy[i]))
      }
    }
  })

  test(`${kind}: exactly n points per class, class 0 first then class 1`, () => {
    const n = 150
    const d = makeData(7, kind, n)
    assert.equal(d.labels.length, 2 * n)
    assert.equal(d.xy.length, 4 * n)
    for (let i = 0; i < n; i++) {
      assert.equal(d.labels[i], 0)
      assert.equal(d.labels[n + i], 1)
    }
  })

  test(`${kind}: n = 1 edge case (no NaNs)`, () => {
    const d = makeData(99, kind, 1)
    for (let i = 0; i < 4; i++) assert.ok(Number.isFinite(d.xy[i]))
    assert.deepEqual(Array.from(d.labels), [0, 1])
  })
}

test('different seeds give different data', () => {
  const a = makeData(1, 'spiral', 150)
  const b = makeData(2, 'spiral', 150)
  assert.notDeepEqual(a.xy, b.xy)
})

test('different kinds give different data for the same seed', () => {
  const a = makeData(1, 'spiral', 150)
  const b = makeData(1, 'moons', 150)
  assert.notDeepEqual(a.xy, b.xy)
})

test('spiral arms stay apart: class means are on opposite sides of the origin', () => {
  const d = makeData(4183, 'spiral', 300)
  const mean = (c: number) => {
    let x = 0
    let y = 0
    for (let k = 0; k < d.n; k++) {
      const i = (c * d.n + k) * 2
      x += d.xy[i]
      y += d.xy[i + 1]
    }
    return { x: x / d.n, y: y / d.n }
  }
  const m0 = mean(0)
  const m1 = mean(1)
  // Arms offset by π ⇒ opposite-mean dot product is negative.
  assert.ok(m0.x * m1.x + m0.y * m1.y < 0)
})
