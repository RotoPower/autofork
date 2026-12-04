# Choosing a model tier

AutoFork has two kinds of model, called tiers. You choose with the `tier`
argument of `autofork.train`.

| | `"pcr"` (default) | `"hybrid-mlp-cnn"` |
|---|---|---|
| What it is | Principal component regression: scale, optionally expand, compress with PCA, then a regression head | A small neural network: a 1-D convolution branch and a dense branch, fused |
| Install | core | `autofork[hybrid]` (PyTorch) |
| Training time | Under a second | Seconds to minutes |
| Parameters | Tens to a few hundred | Thousands |
| Saved as | `model.joblib` (a pickle) | `model.pt` + `model_arch.json` |
| Fine-tuning | Refit on base data plus new data | Continue training from the saved weights |

## Start with PCR

PCR is the default because it is small, fast, and hard to overfit on the few
dozen to few hundred rows a bench campaign produces. Train it first and look
at the numbers.

```python
result = autofork.train(matrix)                 # tier="pcr"
```

If the angle error is too high, the first things to try are still PCR — a
polynomial expansion and a non-linear head:

```python
result = autofork.train(matrix, poly_degree=2, head="kernel-ridge")
```

or let the search choose: see [Hyperparameters and tuning](tuning.md).

## When to try the hybrid tier

Try it when PCR has plateaued and you have enough data to support a larger
model — several hundred rows is a reasonable point to start looking.

```python
result = autofork.train(matrix, "hybrid-mlp-cnn", seed=0)
```

Two things to know before you rely on it:

- **It has far more parameters than a small matrix has rows.** On a
  78-row grid its default network has about 9,000. It can still score well,
  but it has more room to memorise.
- **Its convolution branch assumes neighbouring gauge numbers are physical
  neighbours on the fork.** If SG4 and SG5 are not next to each other on the
  real part, that assumption is false and the branch is working from a wrong
  picture. See [Limitations](../limitations.md).

## Watching a long run

Both tiers report progress through `on_epoch`. Return `False` from the
callback to stop early; the best weights seen so far are kept.

```python
def progress(update):
    print(update.epoch, round(update.loss, 5))
    return True          # False stops the run

result = autofork.train(matrix, "hybrid-mlp-cnn", on_epoch=progress)
```

For PCR there are no epochs: the callback is called once per candidate number
of components, and `update.epoch` is that number.

## One model per fork type and jig setup

Whichever tier you choose, a model describes one fork design on one jig. A
different fork, a re-bonded gauge, or a changed fixture is a different
relationship between strain and setting, and needs its own model.
