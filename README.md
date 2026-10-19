# Neural Net Lab

Five tiny networks — a line, two narrow nets, a wide net, and two deep nets —
train on the **same** seeded spiral, in lockstep, so you can *see* which
architectures can actually learn it. The flat nets plateau near coin-flip
loss while the deep one carves out the spiral arms. No library, no server —
the MLP, Adam, and the datasets are all written from scratch in this repo.

- **Live:** `https://devdonner.github.io/neural-net-lab/`
- **Source:** https://github.com/DevDonner/neural-net-lab

![1440 results](screenshots/1440-results.png)

## What it does

- **Same data, fair race.** Every lane trains on the identical seeded
  dataset (default: interleaved spiral, 150 points) with the same lr,
  optimizer, and step budget (1600 steps). Lanes differ only in
  architecture: `[2,1]` → `[2,4,1]` → `[2,16,1]` → `[2,8,8,1]` → `[2,16,16,1]`.
- **Live decision boundary.** Each lane's field is a live map: every pixel
  is fed through that lane's net and colored by its prediction. Watch the
  boundary deform as the net learns — the flat nets settle on a line, the
  deep net bends.
- **Loss sparkline per lane.** Batch loss per step; the dashed line is
  `ln 2`, where a net answering with a coin flip sits.
- **Verdicts at the end.** `learned ≥ 95% · partial 80–95% · plateau < 80%`
  — the results table prints each lane's final accuracy, loss, and verdict;
  the highest final accuracy is the winner.
- **Moons control experiment.** Flip the dataset to "moons" (nearly
  separable) and every net wins — the contrast is the lesson.
- **Deterministic + shareable.** Same `?seed=N&data=..&n=..&lr=..&speed=..`
  reproduces the exact race, bit for bit.

## Run it

```sh
npm install
npm run dev        # http://localhost:4183/neural-net-lab/  (base matches Pages)
npm test           # node --test over the pure engine (48 tests)
npm run build      # tsc --noEmit && vite build
```

## Architecture

`DESIGN.md` is the design doc; this is the tour.

```
src/lab/
├── engine/          pure TS — no DOM, no React, deterministic, unit-tested
│   ├── rng.ts        mulberry32, seeded gaussian, randomSeed()
│   ├── data.ts       spiral + moons generators (fixed drawing frame)
│   ├── net.ts        from-scratch MLP: Xavier init, forward, Adam step,
│   │                 the five lane architectures, training loop
│   ├── metrics.ts    meanBCE, accuracy, stepsToReach
│   └── urlState.ts   ?seed=&data=&n=&lr=&speed=&nets= parse/build
├── ui/
│   ├── Brief.tsx        "what are you looking at" explainer panel
│   ├── Controls.tsx     nets / data / points / lr / speed + playback
│   ├── Lane.tsx         field canvas (boundary + points) + loss sparkline
│   └── ResultsTable.tsx final per-lane numbers + verdicts
├── index.tsx        root: global step loop, per-lane refs, debug seam
├── meta.ts          LabMeta (portfolio contract)
└── types.ts         LabMeta type (self-contained copy)
```

**Training model:** Adam with mini-batches (batch ≈ `n/10`), mean
binary cross-entropy, sigmoid out, tanh hidden, Xavier init. One global
step counter advances `speed` steps per animation frame; each step records
the lr it used, so the debug seam's `setStep(n)` can replay the exact same
trajectory — same stepping code as the live loop ⇒ bit-identical state.

**Determinism:** data, init, shuffling, and Adam state all derive from the
seed (plus a stable per-lane salt), so a shared URL reproduces the race
exactly.

**Debug seam:** `window.__NETLAB__ = { getState, setStep, play, pause,
stepOnce, rerun }` — used by the verification pass.

## Lifting into the portfolio

Copy `src/lab/` to `portfolio/src/labs/neural-net-lab/` — zero changes
required (see `portfolio/LABS.md`). The lab uses only host theme tokens,
the default Tailwind palette, and arbitrary values, so it renders under the
host's own theme setup. `meta.ts` may keep the local `types.ts` or switch
to the `@/labs/types` alias.

## Verification

`tsc --noEmit && vite build` green, 48/48 `node --test` passing (data
generators, hand-checked forward/backward passes, XOR learnability, full
race determinism, URL round-trips), browser-verified at 1440 (see
`screenshots/`), shareable-URL replay, GitHub Pages deploy on push.
