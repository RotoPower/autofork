# Copyright 2026 RotoPower
# SPDX-License-Identifier: Apache-2.0
"""PRD M6 — Hybrid MLP+CNN (PyTorch) regressor. Implements the Regressor seam.

Conv1d branch over the 10 gauge readings + an MLP branch over the same tensor →
a fusion head → (angle, load). Coexists with PCRRegressor; F3 code is untouched
by the swap (ML-1). While strain is stubbed the metrics are PLACEHOLDER.

The architecture is configured by hyperparameters rather than fixed, so the knobs
a practitioner tunes on an MLP or a CNN are searchable. Membership and ranges of
that space come from conventional practice and
`docs/mlp_cnn_hybrid_hyperparameters.md`, never from measurements on the current
78-row grid — the seed-to-seed spread there is as wide as most of the effects,
so selecting knobs on it writes an artefact of the strain stub into the schema.

**The conv branch assumes the ten channels are ordered by physical position on
the fork** (reference document, line 22). Today that ordering is whatever
`generate_strain()` produces. At M5 the column order must be mapped to real gauge
positions and fixed once at load time; until then the branch's inductive bias is
assumed, not established.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from autofork.core.errors import missing_extra

# torch is the `hybrid` extra. The imports stay literal statements (never
# importlib.import_module) so PyInstaller's bytecode scan still collects torch.
try:
    import torch
    from torch import nn
except ModuleNotFoundError as exc:
    raise missing_extra(
        exc, "torch", "hybrid", "The hybrid-mlp-cnn model tier"
    ) from exc

from autofork.core.training import (
    EarlyStopper,
    EpochCallback,
    EpochUpdate,
    split_validation,
)

HYBRID_TIER = "hybrid-mlp-cnn"
N_FEATURES = 10
N_TARGETS = 2

# Tier 3 — constants, never searched.
GRAD_CLIP = 1.0
# Well below core.training.PATIENCE (the early-stop patience), so the rate decays
# a few times before the run can end. They were 5 against 20, which halved the
# rate roughly four times before early stopping first considered stopping: the
# model froze before it converged.
PLATEAU_PATIENCE = 10
PLATEAU_FACTOR = 0.5
SGD_MOMENTUM = 0.9
# The taper floor for MLP widths, and the ceiling for conv channels. A conv stack
# conventionally widens as it deepens and a dense stack narrows; 32 is the top of
# the reference document's channel choices.
MIN_MLP_UNITS = 16
MAX_CONV_CHANNELS = 32
# Fine-tuning budget when the caller names none: a quarter of the base epochs,
# floored so a short base run still gets enough steps to move at a reduced rate.
FINETUNE_EPOCH_FRACTION = 0.25
MIN_FINETUNE_EPOCHS = 20

_ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}
_POOLS = {"max2": nn.MaxPool1d, "avg2": nn.AvgPool1d}

# The hyperparameters `_Net` reads. Everything else configures the training loop,
# not the graph — save/load round-trips this subset to rebuild the same network.
ARCH_KEYS = (
    "activation",
    "n_conv_layers",
    "conv_channels",
    "kernel_size",
    "conv_batchnorm",
    "conv_dropout",
    "pooling",
    "mlp_n_layers",
    "mlp_units",
    "mlp_dropout",
    "mlp_batchnorm",
    "branch_proj_dim",
    "fusion_hidden",
    "fusion_dropout",
)


def finetune_epochs(base_epochs: int) -> int:
    """The default fine-tuning budget for a model trained for `base_epochs`."""
    return max(MIN_FINETUNE_EPOCHS, int(base_epochs * FINETUNE_EPOCH_FRACTION))


def arch_of(hyperparams: dict) -> dict:
    """The architecture subset of a validated hyperparameter dict."""
    return {key: hyperparams[key] for key in ARCH_KEYS if key in hyperparams}


class _Net(nn.Module):
    """[conv stack] + [dense stack] → [projections] → fusion head → 2 outputs.

    Both branches read the same standardised tensor. The conv branch encodes
    local adjacency between neighbouring gauges; the dense branch keeps a global,
    unconstrained view.
    """

    def __init__(self, n_features: int = N_FEATURES, **arch) -> None:
        super().__init__()
        from autofork.core.hyperparams import merge_defaults

        cfg = merge_defaults(HYBRID_TIER, arch)
        act = _ACTIVATIONS[cfg["activation"]]
        # The input width is the matrix's strain-column count: ten for a
        # generated matrix, whatever the bench exported for a measured one.
        self.n_features = int(n_features)

        # --- conv branch: Conv1d over the feature positions ----------------
        # Channels widen with depth (8 → 16 → capped at 32), the conventional
        # CNN shape and what the fixed architecture did before it was searchable.
        # `padding="same"` keeps the length at 10 whatever the kernel, so no
        # (kernel, depth) pair can produce a zero-length tensor and crash a trial.
        layers: list[nn.Module] = []
        channels_in, channels = 1, int(cfg["conv_channels"])
        length = self.n_features
        for _ in range(int(cfg["n_conv_layers"])):
            layers.append(nn.Conv1d(
                channels_in, channels,
                kernel_size=int(cfg["kernel_size"]),
                padding="same",
                # Bias is redundant when BatchNorm follows.
                bias=not cfg["conv_batchnorm"],
            ))
            if cfg["conv_batchnorm"]:
                layers.append(nn.BatchNorm1d(channels))
            layers.append(act())
            if cfg["pooling"] != "none" and length >= 2:
                # A pool over a length-1 signal has nothing to halve and raises.
                # Ten positions survive three pools (10, 5, 2, 1); a narrower
                # measured matrix would not, so the pool is skipped once the
                # signal is down to one position.
                layers.append(_POOLS[cfg["pooling"]](kernel_size=2))
                length //= 2
            if cfg["conv_dropout"] > 0:
                # Dropout1d is channel-wise. Dropping individual timesteps on a
                # length-10 signal is close to deleting gauges.
                layers.append(nn.Dropout1d(float(cfg["conv_dropout"])))
            channels_in = channels
            channels = min(MAX_CONV_CHANNELS, channels * 2)
        layers.append(nn.Flatten())
        self.cnn = nn.Sequential(*layers)

        # The padding/pooling/depth combinations make the closed form easy to get
        # wrong, so measure it (reference document, line 70).
        with torch.no_grad():
            self.eval()
            cnn_out = self.cnn(torch.zeros(1, 1, self.n_features)).shape[1]
            self.train()

        # --- dense branch --------------------------------------------------
        # Widths taper (//2, floored), which forbids the funnel-then-widen shapes
        # the reference document rules out with its non-increasing per-layer
        # bound — without needing a spec per layer, which a static schema cannot
        # express.
        dense: list[nn.Module] = []
        width_in, width = self.n_features, int(cfg["mlp_units"])
        for _ in range(int(cfg["mlp_n_layers"])):
            dense.append(nn.Linear(width_in, width))
            if cfg["mlp_batchnorm"]:
                dense.append(nn.BatchNorm1d(width))
            dense.append(act())
            if cfg["mlp_dropout"] > 0:
                dense.append(nn.Dropout(float(cfg["mlp_dropout"])))
            width_in = width
            width = max(MIN_MLP_UNITS, width // 2)
        self.mlp = nn.Sequential(*dense)
        mlp_out = width_in

        # --- optional per-branch projection --------------------------------
        # An unprojected concat of a 320-dim conv flatten with a 16-unit dense
        # output lets the conv branch dominate the fusion weights by dimension
        # alone. 0 means concat raw.
        proj = int(cfg["branch_proj_dim"])
        if proj:
            self.cnn_proj = nn.Sequential(nn.Linear(cnn_out, proj), act())
            self.mlp_proj = nn.Sequential(nn.Linear(mlp_out, proj), act())
            fused = proj * 2
        else:
            self.cnn_proj = self.mlp_proj = nn.Identity()
            fused = cnn_out + mlp_out

        # --- fusion head ---------------------------------------------------
        # 0 means concat straight to Linear(→2); the direct path is a serious
        # contender and the cheapest way to learn whether the head does anything.
        head: list[nn.Module] = []
        if cfg["fusion_dropout"] > 0:
            head.append(nn.Dropout(float(cfg["fusion_dropout"])))
        hidden = int(cfg["fusion_hidden"])
        if hidden:
            head += [nn.Linear(fused, hidden), act()]
            fused = hidden
        # No output activation: the targets are standardised Cartesian
        # components and any bound would be the wrong one.
        head.append(nn.Linear(fused, N_TARGETS))
        self.head = nn.Sequential(*head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        signal = x.view(-1, 1, self.n_features)
        branches = [self.cnn_proj(self.cnn(signal)), self.mlp_proj(self.mlp(x))]
        return self.head(torch.cat(branches, dim=1))


class HybridMLPCNN:
    """Hybrid MLP+CNN regressor behind the fit/predict/save/load interface."""

    def __init__(self, seed: int = 0, **hyperparams) -> None:
        from autofork.core.hyperparams import merge_defaults

        self.tier = HYBRID_TIER
        self.model_type = "HybridMLPCNN"
        self.seed = int(seed)
        # One source of truth for every default, so the constructor cannot drift
        # out of sync with the schema the way `batch_size` did (64 here against
        # 32 in the schema, for as long as both existed).
        #
        # `merge_defaults`, not `validate_hyperparams`: the ladder hands its rung
        # budget straight here and those epoch counts are below the schema
        # minimum by design. Range-checking is the panel's and the worker's job,
        # upstream of this.
        self.hp = merge_defaults(HYBRID_TIER, hyperparams)
        # Named attributes the rest of the app already reads.
        self.epochs = int(self.hp["epochs"])
        self.lr = float(self.hp["lr"])
        self.batch_size = int(self.hp["batch_size"])
        self.weight_decay = float(self.hp["weight_decay"])
        self._net: _Net | None = None
        # Standardization buffers (filled at fit); predict reuses them.
        self._x_mean = self._x_std = None
        self._y_mean = self._y_std = None

    # ---- internal helpers ------------------------------------------------
    def _standardize_fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._x_mean, self._x_std = X.mean(0), X.std(0) + 1e-8
        self._y_mean, self._y_std = y.mean(0), y.std(0) + 1e-8

    def _xz(self, X):
        return (X - self._x_mean) / self._x_std

    def _yz(self, y):
        return (y - self._y_mean) / self._y_std

    def _y_inv(self, z):
        return z * self._y_std + self._y_mean

    def _make_optimizer(self, parameters):
        name = self.hp["optimizer"]
        if name == "sgd":
            return torch.optim.SGD(
                parameters, lr=self.lr, momentum=SGD_MOMENTUM,
                weight_decay=self.weight_decay,
            )
        # AdamW decouples the decay from the gradient; Adam folds it in. The
        # choice only bites once weight_decay is non-zero, which is why the two
        # are searched together.
        factory = torch.optim.AdamW if name == "adamw" else torch.optim.Adam
        return factory(parameters, lr=self.lr, weight_decay=self.weight_decay)

    def _make_scheduler(self, opt):
        name = self.hp["scheduler"]
        if name == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        if name == "plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt, factor=PLATEAU_FACTOR, patience=PLATEAU_PATIENCE
            )
        return None

    # ---- Regressor protocol ---------------------------------------------
    def fit(self, X, y, on_epoch: EpochCallback | None = None) -> None:
        """Mini-batch training with an LR scheduler and reported early stopping.

        Mini-batching makes each epoch more expensive than the previous
        full-batch step, but early stopping fires far sooner: measured on a
        651-row grid, batch_size=64 finishes in 2.3 s against 16.8 s before.
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        torch.manual_seed(self.seed)

        self._standardize_fit(X, y)
        Xz = torch.tensor(self._xz(X), dtype=torch.float32)
        yz = torch.tensor(self._yz(y), dtype=torch.float32)

        self._net = _Net(n_features=X.shape[1], **arch_of(self.hp))
        self._run_epochs(Xz, yz, on_epoch)

    def finetune(
        self,
        X,
        y,
        on_epoch: EpochCallback | None = None,
        *,
        lr_scale: float = 0.1,
        epochs: int | None = None,
        freeze_conv: bool = False,
    ) -> "HybridMLPCNN":
        """Continue training a copy of this model on new data; `self` is untouched.

        The copy keeps this model's weights as its starting point and **this
        model's standardisation** (`x_mean`/`x_std`/`y_mean`/`y_std`). Refitting
        the scaling to a small new set would hand the trained weights inputs on
        a different scale than the one they learned, which undoes the
        pre-training before the first step.

        Trains at `lr * lr_scale` for `epochs` (default: a quarter of the base
        budget, at least `MIN_FINETUNE_EPOCHS`). `freeze_conv` holds the conv
        branch fixed, weights and BatchNorm statistics alike, so only the dense
        branch and the head move.

        The returned model keeps the base hyperparameters in `hp` — they
        describe the network — so the reduced rate and budget are the caller's
        to record.
        """
        if self._net is None:
            raise RuntimeError("model is not fitted")
        if not lr_scale > 0:
            raise ValueError(f"lr_scale must be positive, got {lr_scale!r}")
        budget = finetune_epochs(self.epochs) if epochs is None else int(epochs)
        if budget < 1:
            raise ValueError(f"epochs must be at least 1, got {epochs!r}")

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        tuned = copy.deepcopy(self)
        torch.manual_seed(tuned.seed)
        Xz = torch.tensor(tuned._xz(X), dtype=torch.float32)
        yz = torch.tensor(tuned._yz(y), dtype=torch.float32)

        for parameter in tuned._net.cnn.parameters():
            parameter.requires_grad_(not freeze_conv)
        base_lr, base_epochs = tuned.lr, tuned.epochs
        tuned.lr, tuned.epochs = base_lr * float(lr_scale), budget
        try:
            tuned._run_epochs(Xz, yz, on_epoch, freeze_conv=freeze_conv)
        finally:
            tuned.lr, tuned.epochs = base_lr, base_epochs
            for parameter in tuned._net.cnn.parameters():
                parameter.requires_grad_(True)
        tuned._net.eval()
        return tuned

    def _run_epochs(
        self,
        Xz: "torch.Tensor",
        yz: "torch.Tensor",
        on_epoch: EpochCallback | None,
        freeze_conv: bool = False,
    ) -> None:
        """The epoch loop on `self._net`, shared by `fit` and `finetune`.

        Reads `self.lr` and `self.epochs`. Everything that draws from torch's
        global generator happens in the caller, before this runs, in the order
        `fit` always did it — so a fit stays reproducible to the bit (NFR-2).
        """
        train_idx, val_idx = split_validation(len(Xz), self.seed)
        train_t = torch.tensor(np.asarray(train_idx), dtype=torch.long)
        val_t = torch.tensor(np.asarray(val_idx), dtype=torch.long)

        trainable = [p for p in self._net.parameters() if p.requires_grad]
        opt = self._make_optimizer(trainable)
        scheduler = self._make_scheduler(opt)
        plateau = self.hp["scheduler"] == "plateau"
        loss_fn = nn.MSELoss()
        stopper = EarlyStopper()
        best_state = None
        shuffle = torch.Generator().manual_seed(self.seed)

        for epoch in range(1, self.epochs + 1):
            self._net.train()
            if freeze_conv:
                # train() would let a frozen branch's BatchNorm keep re-estimating
                # its running statistics from the new data, and its dropout fire.
                self._net.cnn.eval()
            order = train_t[torch.randperm(len(train_t), generator=shuffle)]
            running = 0.0
            for start in range(0, len(order), self.batch_size):
                batch = order[start : start + self.batch_size]
                if len(batch) < 2 and self._has_batchnorm():
                    # BatchNorm cannot estimate a variance from one sample.
                    continue
                opt.zero_grad()
                loss = loss_fn(self._net(Xz[batch]), yz[batch])
                loss.backward()
                # Cheap insurance against one bad batch destroying a trial.
                nn.utils.clip_grad_norm_(trainable, GRAD_CLIP)
                opt.step()
                running += float(loss.detach()) * len(batch)
            train_loss = running / max(1, len(order))

            val_loss = None
            if len(val_t):
                self._net.eval()
                with torch.no_grad():
                    val_loss = float(loss_fn(self._net(Xz[val_t]), yz[val_t]))

            monitored = train_loss if val_loss is None else val_loss
            if scheduler is not None:
                scheduler.step(monitored) if plateau else scheduler.step()
            should_stop = stopper.update(epoch, monitored)
            if stopper.improved:
                best_state = {
                    key: value.clone()
                    for key, value in self._net.state_dict().items()
                }

            update = EpochUpdate(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                lr=float(opt.param_groups[0]["lr"]),
            )
            if on_epoch is not None and on_epoch(update) is False:
                break
            if should_stop:
                break

        if best_state is not None:
            self._net.load_state_dict(best_state)

    def _has_batchnorm(self) -> bool:
        return bool(self.hp["conv_batchnorm"]) or bool(self.hp["mlp_batchnorm"])

    def predict(self, X) -> np.ndarray:
        if self._net is None:
            raise RuntimeError("model is not fitted")
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if X.shape[1] != self._net.n_features:
            # view() would otherwise refold a wrong-width batch into a different
            # number of rows whenever the sizes happen to divide.
            raise ValueError(
                f"model expects {self._net.n_features} strain values per row, "
                f"got {X.shape[1]}"
            )
        self._net.eval()
        with torch.no_grad():
            z = self._net(torch.tensor(self._xz(X), dtype=torch.float32)).numpy()
        return np.atleast_2d(self._y_inv(z))

    # ---- persistence -----------------------------------------------------
    def save(self, folder) -> None:
        folder = Path(folder)
        torch.save(self._net.state_dict(), folder / "model.pt")
        (folder / "model_arch.json").write_text(json.dumps({
            "tier": self.tier,
            "seed": self.seed,
            "hyperparams": self.hp,
            "n_features": self._net.n_features,
            "x_mean": self._x_mean.tolist(), "x_std": self._x_std.tolist(),
            "y_mean": self._y_mean.tolist(), "y_std": self._y_std.tolist(),
        }, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder) -> "HybridMLPCNN":
        folder = Path(folder)
        cfg = json.loads((folder / "model_arch.json").read_text(encoding="utf-8"))
        if "grid_shape" in cfg or "hyperparams" not in cfg:
            # Pre-Conv1d format. Its state_dict holds Conv2d weights over a
            # synthetic 2x5 gauge grid and there is no route from those into a
            # Conv1d net, so fail by name rather than let load_state_dict raise
            # something no engineer can act on. The matrix, metrics.json and
            # run_meta.json in the run folder stay readable.
            raise ValueError(
                "this model was trained before the hybrid tier moved to Conv1d; "
                "retrain it to load it"
            )
        m = cls(seed=cfg["seed"], **cfg["hyperparams"])
        m._x_mean = np.array(cfg["x_mean"]); m._x_std = np.array(cfg["x_std"])
        m._y_mean = np.array(cfg["y_mean"]); m._y_std = np.array(cfg["y_std"])
        # Files written before the width was recorded hold ten-wide buffers,
        # so the length of x_mean is the width either way.
        m._net = _Net(
            n_features=int(cfg.get("n_features", len(cfg["x_mean"]))),
            **arch_of(m.hp),
        )
        # weights_only: a state_dict is tensors and nothing else, so refuse
        # to unpickle anything more from a file that may have come from outside.
        m._net.load_state_dict(
            torch.load(folder / "model.pt", weights_only=True, map_location="cpu")
        )
        m._net.eval()
        return m
