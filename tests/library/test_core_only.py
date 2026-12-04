# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""The core installs and works without torch, optuna, PySide6 or matplotlib."""
from tests.library.blocked import OPTIONAL_MODULES, run_blocked

TRAIN_AND_PREDICT = """
import autofork
from autofork.core.envelope import Envelope
from autofork.core.matrix import build_matrix
from autofork.core.model import MODEL_TIERS, make_regressor, split_matrix

# Every core module must import: each used to reach torch through model.py.
import autofork.core.diagnostics
import autofork.core.hyperparams
import autofork.core.matrix_import
import autofork.core.recommend
import autofork.core.training
import autofork.core.tuning

envelope = Envelope(0.0, 60.0, 5.0, 0.0, 10.0, 2.0)
target = [100.0 + 10.0 * k for k in range(10)]
matrix = build_matrix(envelope, target, seed=0)

X_train, X_test, y_train, y_test = split_matrix(matrix, seed=0)
model = make_regressor("pcr", seed=0)
model.fit(X_train, y_train)
predicted = model.predict(X_test)
assert predicted.shape == (len(X_test), 2), predicted.shape

# Listing the tiers is free; only fetching the hybrid class would import torch.
assert list(MODEL_TIERS) == ["pcr", "hybrid-mlp-cnn"]
assert "hybrid-mlp-cnn" in MODEL_TIERS

loaded = sorted(name for name in BLOCKED if name in sys.modules)
assert not loaded, loaded
print("CORE_ONLY_OK")
"""


PUBLIC_API = """
import tempfile, warnings
import autofork

envelope = autofork.Envelope(0.0, 60.0, 5.0, 0.0, 10.0, 2.0)
target = [100.0 + 10.0 * k for k in range(10)]
matrix = autofork.generate_matrix(envelope, target, seed=0)

with warnings.catch_warnings():
    warnings.simplefilter("ignore", autofork.SyntheticDataWarning)
    result = autofork.train(matrix)

with tempfile.TemporaryDirectory() as folder:
    model = autofork.load_model(autofork.save_model(result.model, folder))
rec = autofork.recommend(model, target, envelope)
assert rec.synthetic is True

try:
    autofork.train(matrix, "hybrid-mlp-cnn")
except autofork.MissingExtraError as exc:
    assert exc.extra == "hybrid", exc.extra
else:
    raise AssertionError("the hybrid tier trained without torch")

try:
    autofork.tune(matrix)
except autofork.MissingExtraError as exc:
    assert exc.extra == "tune", exc.extra
else:
    raise AssertionError("tune ran without optuna")

loaded = sorted(name for name in BLOCKED if name in sys.modules)
assert not loaded, loaded
print("PUBLIC_API_OK")
"""


def test_core_trains_and_predicts_with_every_optional_package_blocked():
    result = run_blocked(TRAIN_AND_PREDICT)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "CORE_ONLY_OK"


def test_public_api_works_with_every_optional_package_blocked():
    """Generate, train, save, load and recommend on the core install alone."""
    result = run_blocked(PUBLIC_API)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "PUBLIC_API_OK"


def test_the_blocker_really_blocks():
    """Guards the test above: a blocker that blocks nothing would pass it."""
    for module in OPTIONAL_MODULES:
        result = run_blocked(f"import {module}")
        assert result.returncode != 0, module
        assert "ModuleNotFoundError" in result.stderr, module
