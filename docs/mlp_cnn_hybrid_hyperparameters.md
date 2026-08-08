# MLP + CNN Hybrid — Hyperparameter Search Space

Inverse model: 10 strain gauge readings → 2 Cartesian targets (Fx, Fy).
Framework: PyTorch + Optuna (TPE sampler), same `KFold` object and same target encoding as the other six models.

---

## 1. Architecture the search space assumes

```
x : (batch, 10)  [standardized]
 ├── CNN branch:  x.unsqueeze(1) → (batch, 1, 10)
 │                 [Conv1d → (BN) → act → (pool) → (dropout)] × n_conv_layers
 │                 flatten → (batch, C_flat)      # C_flat from dummy forward pass
 ├── MLP branch:  [Linear → act → dropout] × mlp_n_layers
 │                 → (batch, U_last)
 └── Fusion:      concat([cnn_flat, mlp_out]) → (fusion head) → Linear(→ 2)
```

The two branches see the **same standardized input tensor**. They are not fed different feature sets — the point of the hybrid is that the conv branch encodes local adjacency between neighbouring gauges while the dense branch keeps a global, unconstrained view.

**Assumption to verify:** the Conv1d branch only carries information if the 10 gauge channels are ordered by physical position on the fork. If the column order in the dataset is arbitrary, the conv branch degenerates into an oddly-constrained MLP and the hybrid has no reason to beat the plain MLP. Fix the column order once, at load time, and keep it identical across all seven models.

---

## 2. Tier legend

| Tier | Meaning |
|---|---|
| **1** | Always searched. The baseline study runs with only these. |
| **2** | Extended search. Unlocked in a second study seeded from the Tier-1 best region. |
| **3** | Fixed. Not searched — stated here so the config is fully reproducible. |

---

## 3. Shared training hyperparameters

| Parameter | Tier | Optuna call | Range / values | Rationale |
|---|---|---|---|---|
| `lr` | 1 | `trial.suggest_float("lr", 1e-4, 1e-2, log=True)` | 1e-4 – 1e-2 | Dominant knob for every neural model here. Log scale because the useful region spans two orders of magnitude. |
| `batch_size` | 1 | `trial.suggest_categorical("batch_size", [8, 16, 32])` | 8 / 16 / 32 | Training folds are only ~45 rows. 32 is already near full-batch; anything larger removes gradient noise entirely. |
| `mlp_dropout` | 1 | `trial.suggest_float("mlp_dropout", 0.0, 0.4)` | 0.0 – 0.4 | Main regularizer for the dense branch. Capped at 0.4 because it stacks with `fusion_dropout`. |
| `fusion_dropout` | 1 | `trial.suggest_float("fusion_dropout", 0.0, 0.3)` | 0.0 – 0.3 | Applied after concatenation, where the model has the most parameters and the most opportunity to memorize. |
| `weight_decay` | 2 | `trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)` | 1e-6 – 1e-2 | Second regularizer. Correlated with dropout, so searching both in Tier 1 wastes trials. |
| `optimizer` | 2 | `trial.suggest_categorical("optimizer", ["adam", "adamw"])` | adam / adamw | Only matters once `weight_decay` is in play — AdamW decouples it from the gradient. |
| `activation` | 2 | `trial.suggest_categorical("activation", ["relu", "gelu", "tanh"])` | relu / gelu / tanh | `tanh` is a genuine contender on a small smooth regression problem; keep it in. One activation is shared by both branches. |
| `scheduler` | 2 | `trial.suggest_categorical("scheduler", ["none", "cosine", "plateau"])` | — | Rarely decisive at this data scale, but cheap to test once the rest is settled. |
| `epochs` | 3 | — | 300 max | With early stopping this is a ceiling, not a target. |
| `early_stop_patience` | 3 | — | 30 | Measured on the fold's validation loss. |
| `loss` | 3 | — | MSE on standardized (Fx, Fy) | Identical to the other neural models so objective values are comparable. |
| `grad_clip` | 3 | — | 1.0 (L2 norm) | Cheap insurance against a single bad batch destroying a trial. |
| `seed` | 3 | — | fixed per trial | Same seed for weight init and DataLoader shuffling; variance between trials should come from hyperparameters, not luck. |

---

## 4. CNN branch

| Parameter | Tier | Optuna call | Range / values | Rationale |
|---|---|---|---|---|
| `n_conv_layers` | 1 | `trial.suggest_int("n_conv_layers", 1, 2)` | 1 – 2 | The signal is 10 samples long. A third layer sees a receptive field wider than the input and adds parameters with no new information. |
| `conv_channels_l{i}` | 1 | `trial.suggest_categorical(f"conv_channels_l{i}", [8, 16, 32])` | 8 / 16 / 32 | Suggested per layer. 32 channels × length 10 already gives a 320-dim flatten — the upper bound is set by the fusion layer's parameter count, not by expressiveness. |
| `kernel_size` | 1 | `trial.suggest_categorical("kernel_size", [2, 3, 5])` | 2 / 3 / 5 | Same set as the standalone CNN doc, so results transfer. One kernel size shared across layers. |
| `conv_batchnorm` | 2 | `trial.suggest_categorical("conv_batchnorm", [True, False])` | — | BatchNorm with batch size 8 estimates statistics from 8 samples; it can help or badly destabilize. Worth testing, not worth assuming. |
| `pooling` | 2 | `trial.suggest_categorical("pooling", ["none", "max2", "avg2"])` | — | Pooling halves the length (10 → 5 → 2) and shrinks the flatten dim, which is a regularizer in itself. On a 10-point signal it also throws away half the spatial resolution. |
| `conv_dropout` | 2 | `trial.suggest_float("conv_dropout", 0.0, 0.3)` | 0.0 – 0.3 | Use `nn.Dropout1d` (channel-wise), not `nn.Dropout` — dropping individual timesteps on a length-10 signal is close to deleting gauges. |
| `padding` | 3 | — | `"same"` | Keeps length at 10 regardless of kernel size, so no (kernel, depth) combination can produce a zero-length tensor and crash a trial. |
| `stride` | 3 | — | 1 | Downsampling is handled by `pooling` alone; two mechanisms for the same thing wastes search budget. |
| `conv_bias` | 3 | — | `not conv_batchnorm` | Bias is redundant when BatchNorm follows. |

**Flatten dimension:** derive with the dummy forward pass rather than computing it by hand — the `padding`/`pooling`/`n_conv_layers` combinations make the closed form easy to get wrong.

```python
with torch.no_grad():
    C_flat = self.conv_stack(torch.zeros(1, 1, 10)).flatten(1).shape[1]
```

---

## 5. MLP branch

| Parameter | Tier | Optuna call | Range / values | Rationale |
|---|---|---|---|---|
| `mlp_n_layers` | 1 | `trial.suggest_int("mlp_n_layers", 1, 3)` | 1 – 3 | 1 layer makes the branch a learned linear projection; 3 is already deep for 10 inputs. |
| `mlp_units_l{i}` | 1 | `trial.suggest_int(f"mlp_units_l{i}", 16, prev_units, log=True)` | 16 – 256, non-increasing | Per-layer, with the previous layer's width as the upper bound. Enforcing a taper halves the effective search space and rules out the funnel-then-expand shapes that never win here. First layer's bound is 256. |
| `mlp_batchnorm` | 2 | `trial.suggest_categorical("mlp_batchnorm", [True, False])` | — | Same small-batch caveat as the conv branch. |
| `mlp_input` | 3 | — | raw standardized `x` | The dense branch sees the same tensor as the conv branch, not the conv features. |

---

## 6. Fusion head

This is the only part of the search space that doesn't exist in the standalone MLP or CNN docs.

| Parameter | Tier | Optuna call | Range / values | Rationale |
|---|---|---|---|---|
| `fusion_hidden` | 1 | `trial.suggest_categorical("fusion_hidden", [0, 16, 32, 64])` | 0 / 16 / 32 / 64 | `0` means concat goes straight to `Linear(C_flat + U_last, 2)`. Include it — on this dataset the direct path is a serious contender, and it's the cheapest way to find out whether the fusion head is doing anything. |
| `branch_proj_dim` | 2 | `trial.suggest_categorical("branch_proj_dim", [0, 16, 32])` | 0 / 16 / 32 | `0` = concat raw. Otherwise each branch gets its own `Linear(→ d)` before concat. This matters because an unprojected concat of a 320-dim conv flatten with a 16-unit MLP output lets the conv branch dominate the fusion weights purely by dimensionality. |
| `fusion_mode` | 2 | `trial.suggest_categorical("fusion_mode", ["concat", "gated"])` | — | `gated` learns a scalar or per-dim sigmoid gate on each branch, letting the model shut one branch off. Requires `branch_proj_dim > 0`. Prune the invalid combination rather than encoding a conditional space. |
| `output_layer` | 3 | — | `Linear(→ 2)`, no activation | Targets are standardized Cartesian components — an output activation would bound them incorrectly. |

---

## 7. Optuna study configuration

| Setting | Value | Note |
|---|---|---|
| Sampler | `TPESampler(seed=..., n_startup_trials=20)` | More startup trials than the standalone models — the space is larger, so random warm-up needs to be longer before TPE starts exploiting. |
| Pruner | `MedianPruner(n_startup_trials=10, n_warmup_steps=40)` | Report the running fold-mean validation loss each epoch. |
| `n_trials` (Tier 1) | 100 | ~9 searched parameters. |
| `n_trials` (Tier 2) | +150, `study.enqueue_trial(tier1_best)` | Seed the extended study with the Tier-1 winner so it doesn't start from scratch. |
| Objective | mean validation MSE across the shared `KFold` splits | Must be the same folds, same encoding, same standardization-inside-the-fold as all seven models, or the comparison table is meaningless. |

### Parameter budget guard

Add this before training in the objective. On ~45 training rows a hybrid can easily instantiate 50k parameters, and those trials burn wall-clock time to produce a guaranteed overfit.

```python
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
if n_params > 20_000:
    raise optuna.TrialPruned()
```

The threshold is a judgement call, not a theorem — 20k is roughly 400× the training set size, already generous. Log `n_params` as a trial user attribute either way so the parameters-vs-CV-error relationship is visible afterwards.

---

## 8. Reporting

Report three CV numbers for the selected configuration, not one:

| Fold scheme | What it tells you |
|---|---|
| Random K-fold | Interpolation within the factorial grid. Optimistic. |
| Angle-grouped | Generalization to an unseen angle at known loads. |
| Load-grouped | Generalization to an unseen load at known angles. |

Select hyperparameters on the random K-fold objective (consistent with the other six models), then report all three. A hybrid that wins on random folds and collapses on load-grouped folds is memorizing the grid, and that outcome is worth publishing in the comparison table rather than hiding behind a single number.

---

## 9. Expectation setting

On a ~54-row factorial grid, this is the highest-capacity model in the set and therefore the most likely to lose to RidgeCV or PCR under grouped folds. The ranges above are deliberately capped for that reason. If the hybrid does win, the margin over the standalone MLP is the number that justifies the extra complexity — if that margin is inside the fold-to-fold standard deviation, the standalone MLP is the better answer.
