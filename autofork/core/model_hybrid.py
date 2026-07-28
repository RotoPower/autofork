"""PRD M6 — Hybrid MLP+CNN (PyTorch) regressor. Implements the Regressor seam.

CNN branch over SG1..10 reshaped to a small 2D grid + an MLP branch → a shared
regression head → (angle, load). Coexists with SklearnPlaceholder; F3 code is
untouched by the swap (ML-1). While strain is stubbed the metrics are PLACEHOLDER.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from autofork.core.training import (
    EarlyStopper,
    EpochCallback,
    EpochUpdate,
    split_validation,
)

# Single seam for the 10→2D reshape (PRD R5). One-line change to switch layout
# or plug a real gauge map at M5.
SG_GRID_SHAPE: tuple[int, int] = (2, 5)
HYBRID_TIER = "hybrid-mlp-cnn"
N_FEATURES = 10
N_TARGETS = 2

_MLP_H1, _MLP_H2 = 32, 16
_CNN_C1, _CNN_C2 = 8, 16
_HEAD_H = 32
# The validation fraction and patience live in core/training so both tiers
# agree on what "stopped improving" means.


class _Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        r, c = SG_GRID_SHAPE
        self.cnn = nn.Sequential(
            nn.Conv2d(1, _CNN_C1, kernel_size=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(_CNN_C1, _CNN_C2, kernel_size=2),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            cnn_out = self.cnn(torch.zeros(1, 1, r, c)).shape[1]
        self.mlp = nn.Sequential(
            nn.Linear(N_FEATURES, _MLP_H1), nn.ReLU(),
            nn.Linear(_MLP_H1, _MLP_H2), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(cnn_out + _MLP_H2, _HEAD_H), nn.ReLU(),
            nn.Linear(_HEAD_H, N_TARGETS),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r, c = SG_GRID_SHAPE
        grid = x.view(-1, 1, r, c)
        return self.head(torch.cat([self.cnn(grid), self.mlp(x)], dim=1))


class HybridMLPCNN:
    """Hybrid MLP+CNN regressor behind the fit/predict/save/load interface."""

    def __init__(
        self,
        seed: int = 0,
        epochs: int = 200,
        lr: float = 0.001,
        batch_size: int = 64,
        weight_decay: float = 1e-5,
        **_,
    ) -> None:
        self.tier = HYBRID_TIER
        self.model_type = "HybridMLPCNN"
        self.seed = int(seed)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.weight_decay = float(weight_decay)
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

        train_idx, val_idx = split_validation(len(X), self.seed)
        train_t = torch.tensor(np.asarray(train_idx), dtype=torch.long)
        val_t = torch.tensor(np.asarray(val_idx), dtype=torch.long)

        self._net = _Net()
        opt = torch.optim.Adam(
            self._net.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, factor=0.5, patience=5
        )
        loss_fn = nn.MSELoss()
        stopper = EarlyStopper()
        best_state = None
        shuffle = torch.Generator().manual_seed(self.seed)

        for epoch in range(1, self.epochs + 1):
            self._net.train()
            order = train_t[torch.randperm(len(train_t), generator=shuffle)]
            running = 0.0
            for start in range(0, len(order), self.batch_size):
                batch = order[start : start + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self._net(Xz[batch]), yz[batch])
                loss.backward()
                opt.step()
                running += float(loss.detach()) * len(batch)
            train_loss = running / max(1, len(order))

            val_loss = None
            if len(val_t):
                self._net.eval()
                with torch.no_grad():
                    val_loss = float(loss_fn(self._net(Xz[val_t]), yz[val_t]))

            monitored = train_loss if val_loss is None else val_loss
            scheduler.step(monitored)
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

    def predict(self, X) -> np.ndarray:
        if self._net is None:
            raise RuntimeError("model is not fitted")
        X = np.asarray(X, dtype=float)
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
            "grid_shape": list(SG_GRID_SHAPE),
            "seed": self.seed, "epochs": self.epochs, "lr": self.lr,
            "batch_size": self.batch_size, "weight_decay": self.weight_decay,
            "x_mean": self._x_mean.tolist(), "x_std": self._x_std.tolist(),
            "y_mean": self._y_mean.tolist(), "y_std": self._y_std.tolist(),
        }, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder) -> "HybridMLPCNN":
        folder = Path(folder)
        cfg = json.loads((folder / "model_arch.json").read_text(encoding="utf-8"))
        # .get() keeps runs saved before batch_size/weight_decay loadable.
        m = cls(
            seed=cfg["seed"], epochs=cfg["epochs"], lr=cfg["lr"],
            batch_size=cfg.get("batch_size", 64),
            weight_decay=cfg.get("weight_decay", 1e-5),
        )
        m._x_mean = np.array(cfg["x_mean"]); m._x_std = np.array(cfg["x_std"])
        m._y_mean = np.array(cfg["y_mean"]); m._y_std = np.array(cfg["y_std"])
        m._net = _Net()
        m._net.load_state_dict(torch.load(folder / "model.pt"))
        m._net.eval()
        return m
