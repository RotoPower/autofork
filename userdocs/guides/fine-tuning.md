# Fine-tuning

Fine-tuning adapts a model that is already trained to new data, instead of
starting again. The main use is this:

1. **Pre-train** on plentiful data — synthetic data, or an earlier campaign.
2. **Fine-tune** on a small set of measurements from the bench in front of you.

```python
import autofork

# Somewhere with lots of data (envelope and reference as in the Quickstart):
synthetic = autofork.generate_matrix(envelope, reference, seed=0)
pretrained = autofork.train(synthetic).model
autofork.save_model(pretrained, "pretrained", include_training_data=True)

# Later, at the bench:
measured = autofork.load_matrix("bench.csv")
result = autofork.finetune(autofork.load_model("pretrained"), measured)

print(result.accepted, result.message)
model = result.model
```

## A fine-tuned model must earn its place

`finetune` sets aside whole angle levels of the new data and never trains on
them. The fine-tuned model is kept only if, on those held-out rows, **both**
are true:

1. Its error is lower than the base model's.
2. It beats a predictor that always answers the average angle and load, on
   both angle and load.

Otherwise `result.accepted` is `False`, `result.model` is the **base model,
unchanged**, and `result.message` says which condition failed and gives the
numbers. Always check `accepted` — do not assume fine-tuning helped.

The two errors that were compared are in `result.metrics["holdout_loss"]` and
`result.metrics["base_holdout_loss"]`. The base model is never modified,
whatever the outcome.

## What happens for each tier

**PCR** is refitted from scratch on the base data plus the new training rows,
with the base model's hyperparameters. It therefore **needs the base data**.

**Hybrid** continues training from the base model's weights, gently:

| Option | Default | Meaning |
|---|---|---|
| `lr_scale` | `0.1` | The learning rate is the base model's times this. |
| `epochs` | a quarter of the base model's, at least 20 | Epoch budget. |
| `freeze_conv` | `False` | Hold the convolution branch fixed; adapt only the dense branch and the head. Worth trying when the new set is very small. |
| `replay_fraction` | `0.3` | Share of the fine-tuning set drawn from the base data, so the model does not forget what it knew. `0` disables it. |

These four options are ignored for PCR.

The hybrid model keeps the base model's input and output scaling. The new
data is read on the same scale the weights were trained at.

A hybrid model can be fine-tuned without its base data — the weights carry
what the base data taught — but then nothing is replayed.

## Supplying the base data

There are three ways the base data reaches `finetune`:

1. **Same process.** A model returned by `train` carries its data. Nothing to
   do.
2. **Saved with the model.** `save_model(model, folder,
   include_training_data=True)` writes `training_matrix.csv` beside the model,
   and `load_model` picks it up.
3. **Passed in.** `finetune(model, new_matrix, base_matrix)`.

Saving the data with the model is **off by default**, because the folder then
carries bench data wherever it is copied. Turn it on when that is what you
want.

Every model records a hash of its training data. A `base_matrix` you pass in
is checked against it, and the wrong matrix is refused with an error rather
than silently used.

## The new data must have the model's columns

`new_matrix` must carry every strain column the model reads
(`model.meta.features`). Extra columns are not used. New data with fewer gauges
is refused with a `MatrixError`: a fine-tuned model is kept only if it beats
the base model on the new data, and the base model cannot be scored without
its columns. To get a model on the gauges both sets share, train a new one on
the two sets concatenated — see
[Sets with different gauge counts](bench-data.md#sets-with-different-gauge-counts).

## How much new data

At least 10 rows. Aim for at least 4 distinct angle levels: with fewer, whole
levels cannot be held out and the comparison falls back to a weaker random
split. More levels give a more trustworthy accept-or-reject decision: with
only a handful, the held-out set is two angle levels and the comparison is
noisy.

## The synthetic flag survives

A model fine-tuned from a synthetic base is still flagged synthetic, and so is
every recommendation it makes — even when the new data was measured. The model
still stands on synthetic rows (PCR) or on weights learned from them (hybrid).

Where the data came from is recorded in the lineage of an accepted model. A
rejected result returns the base model, which has no fine-tuning record:

```python
if result.accepted:
    lineage = result.model.meta.lineage
    print(lineage["base_data_source"], "->", lineage["new_data_source"])
    print(result.model.meta.parent_model_id)
```

A model is flagged measured only when both its base data and the new data were
measured.
