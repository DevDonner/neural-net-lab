import assert from 'node:assert/strict'
import { test } from 'node:test'
import { makeData } from '../src/lab/engine/data.ts'
import { NET_ARCHS, STEPS, initMlp, laneSeed, runTraining, type RunResult } from '../src/lab/engine/net.ts'
import { mulberry32 } from '../src/lab/engine/rng.ts'

// The race, locked-in numbers (see DESIGN.md): seed 4183, n = 150, Adam
// lr 0.05, STEPS steps. Measured finals (true BCE gradients):
//   spiral: linear 0.657 / mlp4 0.663 / mlp16 0.657 / deep8 0.863 / deep16 1.000
//   moons:  linear 0.883 / mlp4 0.970 / mlp16 0.970 / deep8 0.977 / deep16 0.980
// Multi-seed (spiral, seeds 7/1234/999/31337): deep16 always wins (>= 0.940),
// flat nets always plateau ~0.65, deep8 is capacity-limited (0.660..0.983).
const SEED = 4183
const N = 150
const LR = 0.05

function lane(kind: 'spiral' | 'moons', l: number): RunResult {
  const data = makeData(SEED, kind, N)
  const arch = NET_ARCHS[l]
  const init = initMlp(arch.sizes, mulberry32(laneSeed(SEED, l, 0)))
  return runTraining(init, data.xy, data.labels, 2 * N, { kind: 'adam', lr: LR }, STEPS, mulberry32(laneSeed(SEED, l, 1)))
}

const finalAcc = (r: RunResult) => r.accs[STEPS - 1]

test('spiral: the deep net wins, flat nets plateau, and losses stay finite', () => {
  const flat = [0, 1, 2].map((l) => lane('spiral', l)) // linear, mlp4, mlp16
  const deep8 = lane('spiral', 3)
  const deep16 = lane('spiral', 4)
  for (const r of [...flat, deep8, deep16]) {
    for (let i = 0; i < STEPS; i++) {
      assert.ok(Number.isFinite(r.losses[i]) && Number.isFinite(r.fullLosses[i]))
    }
    assert.ok(r.losses[0] > 0.4, 'first batch loss should be near ln 2')
  }
  assert.ok(finalAcc(deep16) >= 0.97, `deep16 ${finalAcc(deep16)}`)
  // deep8 is the capacity-limited lane: clearly past the flat plateau,
  // but not guaranteed to fully separate the arms (0.863 on this seed).
  assert.ok(finalAcc(deep8) >= 0.8, `deep8 ${finalAcc(deep8)}`)
  for (const r of flat) assert.ok(finalAcc(r) <= 0.7, `flat ${finalAcc(r)}`)
  // The depth gap — the whole point of the lab.
  const gap = finalAcc(deep16) - Math.max(...flat.map(finalAcc))
  assert.ok(gap >= 0.3, `gap ${gap}`)
  // Flat nets never even pass 75 % at any point of the run.
  for (const r of flat) {
    let maxAcc = 0
    for (let i = 0; i < STEPS; i++) maxAcc = Math.max(maxAcc, r.accs[i])
    assert.ok(maxAcc < 0.75, `plateau peaked at ${maxAcc}`)
  }
})

test('spiral: deep16 reaches 95 % well inside the budget', () => {
  const r = lane('spiral', 4)
  let s95 = -1
  for (let i = 0; i < STEPS; i++) {
    if (r.accs[i] >= 0.95) {
      s95 = i + 1
      break
    }
  }
  assert.ok(s95 > 0 && s95 <= 1200, `95% at step ${s95}`)
})

test('moons: every hidden net wins, a line sits below 92 %', () => {
  const r0 = lane('moons', 0)
  const r1 = lane('moons', 1)
  const r2 = lane('moons', 2)
  const r3 = lane('moons', 3)
  const r4 = lane('moons', 4)
  assert.ok(finalAcc(r1) >= 0.95, `mlp4 ${finalAcc(r1)}`)
  assert.ok(finalAcc(r2) >= 0.95, `mlp16 ${finalAcc(r2)}`)
  assert.ok(finalAcc(r3) >= 0.95, `deep8 ${finalAcc(r3)}`)
  assert.ok(finalAcc(r4) >= 0.95, `deep16 ${finalAcc(r4)}`)
  assert.ok(finalAcc(r0) <= 0.92, `linear ${finalAcc(r0)}`)
  const gap = Math.max(finalAcc(r1), finalAcc(r2), finalAcc(r3), finalAcc(r4)) - finalAcc(r0)
  assert.ok(gap >= 0.05, `gap ${gap}`)
})
