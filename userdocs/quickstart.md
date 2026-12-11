# Quickstart

This page walks through the whole flow: load bench data, train a model, ask
for a recommendation, and save the model. Every code block on this page is run
by the test suite, top to bottom, so it works as written.

It needs only the core install (`pip install autofork`).

## 1. Get some data

Bench data is a CSV or XLSX file with one row per bench point and the columns
`angle`, `load`, `SG1` .. `SG10`. See [Bench data format](guides/bench-data.md).

To have a file to work with here, the quickstart writes a **synthetic** one.
In real use you skip this step and point `load_matrix` at your own file.

```python
import autofork

envelope = autofork.Envelope(
    angle_min=0.0, angle_max=60.0, angle_inc=5.0,   # degrees
    load_min=0.0, load_max=10.0, load_inc=2.0,      # kN
)
reference = [120.0, 135.0, 150.0, 165.0, 180.0, 195.0, 210.0, 225.0, 240.0, 255.0]

stand_in = autofork.generate_matrix(envelope, reference, seed=0)
stand_in.data.to_csv("bench.csv", index=False)
```

## 2. Load it

```python
matrix = autofork.load_matrix("bench.csv")

print(len(matrix), "rows,", matrix.source)
for warning in matrix.warnings:
    print("warning:", warning)
```

`load_matrix` validates the data before it loads. A missing column, a value
that is not a finite number, a negative load or a repeated row raises
`MatrixError`, and the message names the row and column. Things that are
suspicious but usable — few rows, irregular spacing, outliers — come back in
`matrix.warnings` instead. To see every finding without loading, call
`autofork.validate_matrix("bench.csv")`.

A matrix loaded from a file is flagged `source="measured"`.

## 3. Train

```python
result = autofork.train(matrix)

print(result.message)
print("angle error:", round(result.metrics["mae_angle"], 2), "degrees")
print("load error: ", round(result.metrics["mae_load"], 2), "kN")
```

Before using the model, check that it learned something:

```python
assert result.verdict.beats_baseline, result.message
```

`beats_baseline` is False when the model does no better than always answering
the average angle and load. Such a model is returned — nothing is hidden — but
it must not be used. See [Reading the metrics](guides/metrics.md).

## 4. Ask for a recommendation

Give the model the strain vector you want to reach, and the settings the
machine can actually be set to. The target is one finite value per strain
column the model reads (`model.meta.features`), in microstrain, as a list in
that order or as a `{column: value}` mapping; anything else raises
`TargetError`. For this generated matrix that is ten positive values, SG1 to
SG10.

```python
target = [float(value) for value in matrix.data.loc[30, "SG1":"SG10"]]

rec = autofork.recommend(result.model, target, envelope)

print("set angle to", rec.angle, "degrees and load to", rec.load, "kN")
print("model's own answer:", round(rec.raw_angle, 2), round(rec.raw_load, 2))
```

`rec.angle` and `rec.load` are the model's answer rounded to the nearest whole
number. Pass `snap=True` to move them to the envelope's grid instead. Three
flags travel with every recommendation:

```python
print("inside the envelope:", rec.in_envelope)
print("gauges outside the training data:", rec.out_of_range)
print("model trained on synthetic data:", rec.synthetic)
```

- `in_envelope` is False when the model's own answer fell outside the envelope.
  It is returned as predicted, not pulled back to the edge, unless you asked
  for `snap=True`.
- `out_of_range` names each gauge whose target is beyond anything the model
  saw in training. The model is extrapolating there; treat the recommendation
  with suspicion.
- `synthetic` is True when the model was trained on generated data.

## 5. Save and reload

```python
folder = autofork.save_model(result.model, "fork-model")

model = autofork.load_model(folder)
again = autofork.recommend(model, target, envelope)
assert (again.angle, again.load) == (rec.angle, rec.load)
```

!!! danger "Only load model folders you trust"

    A saved PCR model is a pickle file. Loading it runs code from the file.
    Never load a model folder from a source you do not trust.

## What next

- Better accuracy: [Hyperparameters and tuning](guides/tuning.md) and
  [Choosing a model tier](guides/choosing-a-tier.md).
- A model pre-trained elsewhere and a small set of your own measurements:
  [Fine-tuning](guides/fine-tuning.md).
