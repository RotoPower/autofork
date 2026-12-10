# Hyperparameters and tuning

Hyperparameters are the settings of a model that are chosen before training
rather than learned from the data. You pass them to `autofork.train` as
keyword arguments. Any you leave out take their default.

```python
result = autofork.train(matrix, "pcr", poly_degree=2, head="ridge", alpha=0.01)
```

An unknown name or a value outside the allowed range raises `HyperparamError`,
and `error.field` names the offending parameter. Nothing is trained on a bad
value.

## PCR

| Name | Default | Allowed | What it does |
|---|---|---|---|
| `n_components` | `"auto"` | `"auto"`, 1–10 | How many principal components to keep. `"auto"` tries each and keeps the best by cross-validation. |
| `head` | `"linear"` | `"linear"`, `"ridge"`, `"kernel-ridge"` | The regression fitted on the components. `kernel-ridge` can follow curves the others cannot. |
| `alpha` | `0.001` | 0.0001–100 | Regularisation strength. Used by `ridge` and `kernel-ridge`. |
| `gamma` | `0.1` | 0.001–10 | Kernel width. Used by `kernel-ridge` only. |
| `scaler` | `"standard"` | `"standard"`, `"robust"`, `"minmax"` | How the readings are scaled first. `robust` tolerates outliers. |
| `whiten` | `False` | `True`, `False` | Rescale the components to equal variance. |
| `poly_degree` | `1` | 1, 2 | 2 adds squares and pairwise products of the readings before compression. |

## Hybrid

The most useful ones:

| Name | Default | Allowed | What it does |
|---|---|---|---|
| `lr` | `0.001` | 0.0001–0.01 | Learning rate. |
| `epochs` | `300` | 50–500 | Maximum passes over the data. Training stops early when it stops improving. |
| `batch_size` | `16` | 8, 16, 32, 64 | Rows per gradient step. |
| `optimizer` | `"adam"` | `"adam"`, `"adamw"`, `"sgd"` | The algorithm that updates the weights. |
| `weight_decay` | `0.0` | 0–0.01 | Regularisation. |
| `mlp_units` | `64` | 16–256 | Width of the first dense layer. |
| `mlp_n_layers` | `2` | 1–3 | Dense layers. |
| `conv_channels` | `16` | 8, 16, 32 | Channels of the first convolution. |
| `kernel_size` | `3` | 2, 3, 5 | How many neighbouring gauges one convolution sees. |
| `fusion_hidden` | `32` | 0, 16, 32, 64 | Width of the layer joining the two branches; 0 removes it. |

The remaining architecture switches (`activation`, `scheduler`,
`n_conv_layers`, `conv_batchnorm`, `conv_dropout`, `pooling`, `mlp_dropout`,
`mlp_batchnorm`, `branch_proj_dim`, `fusion_dropout`) default to the plainest
network: no dropout, no batch normalisation, no pooling. The one exception is
`scheduler`, which defaults to `"plateau"`: the learning rate is lowered when
the loss stops improving.

## Searching instead of guessing

`autofork.tune` tries many configurations and proposes the best. It needs the
`tune` extra (`pip install "autofork[tune]"`).

```python
tuned = autofork.tune(matrix, "pcr", seed=0)

print(tuned.hyperparams)       # the winning configuration, complete
print(tuned.score)             # its validation loss — lower is better
print(len(tuned.trials))       # everything it tried

result = autofork.train(matrix, "pcr", seed=0, **tuned.hyperparams)
```

`tune` returns a proposal, not a model. Train with the proposal to get one.

Use the **same seed** for `tune` and `train`. The search then only ever sees
the rows that `train` will train on, and the held-out rows stay unseen until
the final score.

### How much it searches

By default the number of configurations scales with the size of the matrix:

| Rows | Configurations |
|---|---|
| under 100 | 15 |
| under 500 | 30 |
| under 2,000 | 50 |
| 2,000 or more | 80 |

Set `n_configs` to override. Below about five, the search has not gathered
enough results to steer itself and is effectively random.

### Holding a setting fixed

```python
tuned = autofork.tune(matrix, "pcr", fixed={"head": "ridge"})
```

Everything else is searched; `head` stays `"ridge"`.

### Progress and cancelling

```python
def on_trial(index, total, record):
    print(f"{index}/{total}")

tuned = autofork.tune(matrix, "hybrid-mlp-cnn", on_trial=on_trial,
                      should_stop=lambda: False)
```

`should_stop` is polled during the search; return `True` to cancel. A cancelled
search still returns the best configuration found so far, with
`tuned.cancelled` set.

## Do not chase small differences

On a small matrix, several configurations score within noise of each other.
Two searches with different seeds can pick different winners that perform the
same. That is expected, and it is a reason not to read meaning into which
exact value won.
