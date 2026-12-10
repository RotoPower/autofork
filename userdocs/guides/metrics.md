# Reading the metrics

`autofork.train` returns a `TrainResult`. This page explains what its numbers
mean and which ones to look at first.

## First: did it learn anything?

```python
result = autofork.train(matrix)

if not result.verdict.beats_baseline:
    raise SystemExit(result.message)
```

The baseline is a predictor that ignores the strain readings and always
answers the average angle and the average load. `beats_baseline` is `True`
only when the model beats it on **both** angle and load.

Both, because load is easy and angle is hard. A model can predict load almost
perfectly while knowing nothing about angle, and a single combined score would
call that a success.

A model that fails the gate is still returned. Nothing is hidden from you —
but do not use it.

## The scores

All scores are measured on rows the model never trained on.

| Key | Meaning | Unit |
|---|---|---|
| `mae_angle`, `mae_load` | Mean absolute error — the typical miss | degrees, kN |
| `rmse_angle`, `rmse_load` | Root mean squared error — penalises large misses more | degrees, kN |
| `max_err_angle`, `max_err_load` | The single worst miss | degrees, kN |
| `r2_angle`, `r2_load` | Share of variation explained: 1 is perfect, 0 is no better than the average, negative is worse than the average | — |
| `r2_test` | The two R² values combined. Kept for compatibility; prefer the per-target ones | — |

`result.baseline` holds the same keys for the average-only predictor, so you
can compare directly.

Start with `mae_angle` and `mae_load`: they are in the units you set the
machine in.

## How the held-out rows are chosen

Whole **angle levels** are held out — every row at, say, 20 and 45 degrees —
not rows picked at random.

This matters. Bench data is a grid. Hold out random rows and each one still
has its immediate neighbours in the training set, so the score measures how
well the model reproduces the grid it saw. Holding out whole levels measures
what you actually need: how well it interpolates to an angle it has not seen.

Two consequences:

- The scores are lower than a random split would give. They are also more
  honest.
- **The load error is measured at load levels the model has seen.** Between
  load levels the error is larger — see [Limitations](../limitations.md).

With fewer than four distinct angle levels there is nothing to group, and the
split falls back to random rows. `matrix.warnings` says when this applies.

## The verdict

`result.verdict.state` describes how training ended.

The PCR tier fits in one step, so its state is always `converged`. For PCR,
`beats_baseline` is the part of the verdict that tells you something.

The hybrid tier trains by epochs and can end in any of four states:

| State | Meaning | What to do |
|---|---|---|
| `converged` | Loss fell and levelled off | Nothing. |
| `plateau` | Loss stopped falling early, without falling far | Try other hyperparameters or [tune](tuning.md). |
| `still_improving` | Stopped at the epoch limit while still improving | Raise `epochs`. |
| `diverging` | Loss rose | Lower `lr`. |

For either tier, `result.message` puts the verdict into a sentence.

## A good score on synthetic data means little

A model trained on a matrix from `generate_matrix` scores against a formula,
not a fork. `result.data_source` is `"synthetic"`, `train` emits a
`SyntheticDataWarning`, and every recommendation from that model carries
`synthetic=True`. Use such scores to check your pipeline, never to judge
accuracy on a real part.

## Reproducibility

The same matrix, tier, seed and hyperparameters give the same model and the
same scores. Change `seed` to see how much the scores move with a different
choice of held-out levels. On a small matrix that spread can be large, and it
is the real uncertainty of your result.
