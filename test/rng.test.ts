import assert from 'node:assert/strict'
import { test } from 'node:test'
import { gaussian, mulberry32, randomSeed } from '../src/lab/engine/rng.ts'

test('same seed produces the same sequence', () => {
  const a = mulberry32(42)
  const b = mulberry32(42)
  for (let i = 0; i < 100; i++) assert.equal(a(), b())
})

test('outputs stay in [0, 1)', () => {
  const rand = mulberry32(7)
  for (let i = 0; i < 1000; i++) {
    const v = rand()
    assert.ok(v >= 0 && v < 1, `out of range: ${v}`)
  }
})

test('different seeds produce different sequences', () => {
  const seq = (seed: number) => {
    const r = mulberry32(seed)
    return Array.from({ length: 16 }, () => r())
  }
  assert.notDeepEqual(seq(1), seq(2))
})

test('randomSeed is a safe non-negative int', () => {
  for (let i = 0; i < 1000; i++) {
    const s = randomSeed()
    assert.ok(Number.isSafeInteger(s) && s >= 0 && s < 2 ** 31)
  }
})

test('gaussian: mean ≈ 0, std ≈ 1 over 200k samples', () => {
  const rng = mulberry32(1234)
  const N = 200_000
  let sum = 0
  let sumSq = 0
  for (let i = 0; i < N; i++) {
    const x = gaussian(rng)
    assert.ok(Number.isFinite(x))
    sum += x
    sumSq += x * x
  }
  const mean = sum / N
  const std = Math.sqrt(sumSq / N - mean * mean)
  assert.ok(Math.abs(mean) < 0.05, `mean ${mean}`)
  assert.ok(Math.abs(std - 1) < 0.05, `std ${std}`)
})

test('gaussian consumes the rng (two streams diverge after one draw)', () => {
  const a = mulberry32(5)
  const b = mulberry32(5)
  gaussian(a)
  assert.notEqual(a(), b())
})
