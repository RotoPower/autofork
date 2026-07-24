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

# Single seam for the 10→2D reshape (PRD R5). One-line change to switch layout
# or plug a real gauge map at M5.
SG_GRID_SHAPE: tuple[int, int] = (2, 5)
HYBRID_TIER = "hybrid-mlp-cnn"
N_FEATURES = 10
N_TARGETS = 2

_MLP_H1, _MLP_H2 = 32, 16
_CNN_C1, _CNN_C2 = 8, 16
_HEAD_H = 32
_VAL_FRACTION = 0.15
_PATIENCE = 20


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

    def __init__(self, seed: int = 0, epochs: int = 200, lr: float = 0.01, **_) -> None:
        self.tier = HYBRID_TIER
        self.model_type = "HybridMLPCNN"
        self.seed = int(seed)
        self.epochs = int(epochs)
        self.lr = float(lr)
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
    def fit(self, X, y) -> None:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        self._standardize_fit(X, y)
        Xz = torch.tensor(self._xz(X), dtype=torch.float32)
        yz = torch.tensor(self._yz(y), dtype=torch.float32)

        n = len(X)
        idx = rng.permutation(n)
        n_val = max(1, int(n * _VAL_FRACTION)) if n > 4 else 0
        val_idx, tr_idx = idx[:n_val], idx[n_val:]

        self._net = _Net()
        opt = torch.optim.Adam(self._net.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        best_val = float("inf")
        best_state = None
        wait = 0
        for _ in range(self.epochs):
            self._net.train()
            opt.zero_grad()
            pred = self._net(Xz[tr_idx])
            loss = loss_fn(pred, yz[tr_idx])
            loss.backward()
            opt.step()
            if n_val:
                self._net.eval()
                with torch.no_grad():
                    vloss = float(loss_fn(self._net(Xz[val_idx]), yz[val_idx]))
                if vloss < best_val - 1e-6:
                    best_val, best_state, wait = vloss, self._net.state_dict(), 0
                else:
                    wait += 1
                    if wait >= _PATIENCE:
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
            "x_mean": self._x_mean.tolist(), "x_std": self._x_std.tolist(),
            "y_mean": self._y_mean.tolist(), "y_std": self._y_std.tolist(),
        }, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder) -> "HybridMLPCNN":
        folder = Path(folder)
        cfg = json.loads((folder / "model_arch.json").read_text(encoding="utf-8"))
        m = cls(seed=cfg["seed"], epochs=cfg["epochs"], lr=cfg["lr"])
        m._x_mean = np.array(cfg["x_mean"]); m._x_std = np.array(cfg["x_std"])
        m._y_mean = np.array(cfg["y_mean"]); m._y_std = np.array(cfg["y_std"])
        m._net = _Net()
        m._net.load_state_dict(torch.load(folder / "model.pt"))
        m._net.eval()
        return m
