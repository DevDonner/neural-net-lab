import assert from 'node:assert/strict'
import { test } from 'node:test'
import { DEFAULTS, LR_MAX, LR_MIN, N_POINTS, SPEED_MAX, SPEED_MIN, buildSearch, parseUrl, type UrlParams } from '../src/lab/engine/urlState.ts'

test('empty search yields defaults', () => {
  assert.deepEqual(parseUrl(''), { seed: null, ...DEFAULTS })
})

test('parses a full parameter set', () => {
  const p = parseUrl('?seed=42&data=moons&n=300&lr=0.1&speed=5&nets=mlp4,deep16')
  assert.equal(p.seed, 42)
  assert.equal(p.data, 'moons')
  assert.equal(p.n, 300)
  assert.equal(p.lr, 0.1)
  assert.equal(p.speed, 5)
  assert.deepEqual(p.nets, ['mlp4', 'deep16'])
})

test('invalid fields are dropped individually, never fatal', () => {
  const p = parseUrl('?seed=abc&data=x&n=99&lr=9&speed=0&nets=bogus')
  assert.deepEqual(p, { seed: null, ...DEFAULTS })
})

test('seed accepts only safe non-negative ints', () => {
  assert.equal(parseUrl('?seed=0').seed, 0)
  assert.equal(parseUrl('?seed=1048575').seed, 1048575)
  assert.equal(parseUrl('?seed=-1').seed, null)
  assert.equal(parseUrl('?seed=1e99').seed, null)
})

test('lr stays inside the Adam-scale range', () => {
  assert.equal(parseUrl(`?lr=${LR_MIN}`).lr, LR_MIN)
  assert.equal(parseUrl(`?lr=${LR_MAX}`).lr, LR_MAX)
  assert.equal(parseUrl('?lr=0.004').lr, DEFAULTS.lr)
  assert.equal(parseUrl('?lr=0.205').lr, DEFAULTS.lr)
})

test('n and speed stay inside their sets', () => {
  for (const n of N_POINTS) assert.equal(parseUrl(`?n=${n}`).n, n)
  assert.equal(parseUrl('?n=120').n, DEFAULTS.n)
  assert.equal(parseUrl(`?speed=${SPEED_MIN}`).speed, SPEED_MIN)
  assert.equal(parseUrl(`?speed=${SPEED_MAX}`).speed, SPEED_MAX)
  assert.equal(parseUrl('?speed=21').speed, DEFAULTS.speed)
  assert.equal(parseUrl('?speed=0').speed, DEFAULTS.speed)
})

test('nets are canonical-ordered and filtered to known ids', () => {
  assert.deepEqual(parseUrl('?nets=deep16,linear,zzz').nets, ['linear', 'deep16'])
  assert.deepEqual(parseUrl('?nets=zzz').nets, DEFAULTS.nets)
})

test('buildSearch omits every default', () => {
  assert.equal(buildSearch({ seed: null, ...DEFAULTS }), '')
  assert.equal(buildSearch({ seed: 8241, ...DEFAULTS }), '?seed=8241')
  assert.equal(buildSearch({ seed: null, ...DEFAULTS, lr: 0.1, speed: 4 }), '?lr=0.1&speed=4')
})

test('buildSearch → parseUrl round-trips', () => {
  const cases: UrlParams[] = [
    { seed: 1, ...DEFAULTS },
    { seed: null, ...DEFAULTS, data: 'moons' },
    { seed: 7, ...DEFAULTS, n: 300, lr: 0.005, speed: 20, nets: ['linear', 'deep8'] },
  ]
  for (const p of cases) {
    assert.deepEqual(parseUrl(buildSearch(p)), p)
  }
})

test('lr is rounded to the slider step (3 decimals)', () => {
  assert.equal(buildSearch({ seed: null, ...DEFAULTS, lr: 0.055 }), '?lr=0.055')
  assert.equal(buildSearch({ seed: null, ...DEFAULTS, lr: 0.0549 }), '?lr=0.055')
})
