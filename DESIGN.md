# Neural Net Lab — design document

**One interesting thing:** five tiny neural networks train on the *same*
seeded 2-D dataset, in lockstep, so you can *see* which architectures can
actually learn it. On an interleaved spiral, flat and wide nets plateau with
blob-shaped decision boundaries while the deep nets carve out the spiral
arms — depth-vs-width made visible. Flip the dataset to "moons" (easy) and
every net wins — the contrast is the lesson.

## Goals

1. **Honest engine.** A from-scratch MLP (Xavier init, tanh hidden, sigmoid
   out, mean-BCE, full-batch gradient descent) in pure TS. Deterministic:
   same seed → same data, same init, same training trajectory. Everything
   testable with `node --test`, no browser.
2. **Same data, fair race.** Every lane trains on the identical dataset with
   identical lr and step budget. Lanes differ only in architecture.
3. **Live, inspectable.** One global step counter driven by
   requestAnimationFrame; each lane shows its current decision boundary
   (colored regions) over the dataset plus a live loss curve. Pause, single-
   step, scrub, rerun.
4. **Shareable.** `?seed=N&data=spiral&n=150&lr=0.5&speed=2&nets=…`
   reproduces the exact race.
5. **Lift-safe.** `src/lab/` obeys the portfolio lab contract: default
   export, no props, no shell imports, host theme tokens + default Tailwind
   palette + arbitrary values only (canvas colors are drawn, never themed).

## Non-goals

- No backprop variants (mini-batches, momentum, Adam, weight decay) —
  vanilla full-batch GD is the *clearest* picture; tuning knobs stay
  minimal (lr only).
- No user editing of the dataset (no painting points) — the datasets are
  fixed generators (spiral, moons) with seeded noise.
- No persistence, no audio, no server.

## Lanes (fixed architectures)

| id       | label      | arch       | params | story                          |
| -------- | ---------- | ---------- | -----: | ------------------------------ |
| linear   | linear     | `[2,1]`    |      3 | can't bend — a single line     |
| mlp4     | mlp · 4    | `[2,4,1]`  |     17 | one hidden layer, too narrow   |
| mlp16    | mlp · 16   | `[2,16,1]` |     65 | one hidden layer, wide         |
| deep8    | deep · 8×8 | `[2,8,8,1]`|    105 | depth starts to carve          |
| deep16   | deep · 16×16 | `[2,16,16,1]` | 337 | the reference learner          |

## Datasets (pure generators, `src/lab/engine/data.ts`)

- **spiral** (default): two arms, `n` points each. Point `k` of class `c`:
  `t = k/(n-1)`, `r = 0.15 + 0.85t`, `θ = 4πt + cπ` (two full turns, arms
  offset by π), Gaussian noise σ = 0.05. The classic problem 2-layer nets
  famously plateau on.
- **moons**: two interleaved half-arcs (radius 0.9), class 1 shifted
  (+0.75, −0.6), Gaussian noise σ = 0.06. Easy — nearly separable.
- Both are drawn in the same fixed frame `[-1.7, 1.7]²` so lanes are
  directly comparable.

## Training model

- Full-batch gradient descent, mean binary cross-entropy.
- `STEPS = 1200` per run (the "race length").
- lr is live-tunable mid-run (the net keeps its weights — it's just SGD with
  a new step size; that's honest and interesting).
- Playback: the nets live in a ref and are advanced in place; a single
  `step` state counter drives re-renders at `speed` steps/frame. All lanes
  share the counter ⇒ perfect lockstep (same model as pathfinding-lab).
- Structural change (seed / dataset / n / net subset) ⇒ fresh init ⇒ step 0.

## UI

```
┌──────────────────────────────────────────────────────────────────────┐
│ neural net  ─ 5 nets, 1 dataset        seed 8241   [copy link]       │
│ nets: [x]linear [x]mlp·4 [x]mlp·16 [x]deep·8 [x]deep·16  data spiral │
│ points [S M L]  lr ────────●──── 0.50  speed ──●── 2/f  [new data]   │
├──────────────────────────────────────────────────────────────────────┤
│ linear      ▓▒░ spiral ░▒▓ line        loss 0.691 · acc 74%         │
│ ┌────────────────────┐  ╭────────────────────────╮                    │
│ │   boundary + pts   │  │ loss sparkline         │  (stacked at <lg) │
│ └────────────────────┘  ╰────────────────────────╯                    │
│ … one row per net …                                                  │
├──────────────────────────────────────────────────────────────────────┤
│ RESULTS  net      arch     params  final loss  acc  ≥95% in          │
│          deep·16  2-16-16-1  337    0.121      98%    412 steps  ⚡   │
│          linear   2-1        3      0.214      83%    —              │
└──────────────────────────────────────────────────────────────────────┘
```

- **Auto-start** on load (that's the demo). `Space` play/pause, `S`
  single-step, `R` rerun, `N` new dataset, `↑/↓` speed.
- **Boundary:** the net's sign over a coarse grid, painted per-class at low
  alpha (teal class 0 / pink class 1), points on top. Watch it *move*.
- **Loss sparkline:** full history (1 sample/step), linear scale.
- **Results:** per net — final loss, final acc, steps to first ≥ 95 % acc
  (or `—`), ⚡ on the best final accuracy.

## Engine (pure TS, `src/lab/engine/`)

- **`rng.ts`** — mulberry32 (+ seeded Box–Muller Gaussian), identical to the
  other labs.
- **`data.ts`** — `makeData({seed, kind, n}) → { xy: Float64Array, labels:
  Uint8Array, n, kind }`.
- **`net.ts`** — `Mlp { sizes, w: Float64Array[], b: Float64Array[] }`;
  `initMlp(sizes, rng)` (Xavier, σ = √(2/(fanIn+fanOut))); `forward` (caches
  pre/post activations); `trainStep(net, data, lr) → loss` (in-place GD);
  `runTraining(net, data, lr, steps)` (pure: clones then steps — used by
  tests and the seam scrub).
- **`metrics.ts`** — `accuracy(net, data)`, `paramCount(sizes)`, `stepsTo(
  lossAccHistory, target)`.
- **`urlState.ts`** — parse/build the shareable query; invalid fields dropped
  individually, never fatal.

## Tests (`node --test`, no browser)

- rng determinism/range; data generators (determinism, bounds, label
  balance, interleave sanity).
- net: init determinism, output ∈ (0,1), finiteness after long training,
  param counts.
- training sanity: on two Gaussian blobs, **linear** converges ≥ 99 %
  (the pipeline learns); loss trends down; full-run determinism (two runs →
  identical weights).
- **the race claim, locked in numbers:** default spiral, 1200 steps —
  deep16 ≥ 95 %, deep8 ≥ 93 %, linear ≥ 8 points below deep16; moons — all
  nets ≥ 95 % (the easy problem is won by everyone).
- URL: round-trip, garbage fields dropped, canonical form.

## Verification

- `npm test` green, `tsc --noEmit && vite build` green.
- Browser-verified at 1440 / 768 / 375 (race runs to completion, boundaries
  move, step/pause/scrub work, zero console errors), screenshots checked in.
- Lift check: copy into `portfolio/src/labs/neural-net-lab/`, host build
  green, revert.
