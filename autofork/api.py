"""The public AutoFork library API.

Train, tune and query a model that maps ten strain-gauge readings (SG1..SG10,
microstrain) to a machine setting (angle in degrees, load in kN)::

    import autofork

    matrix = autofork.load_matrix("bench.csv")
    result = autofork.train(matrix)
    rec = autofork.recommend(result.model, target, matrix.envelope)

Everything here is a thin, typed layer over ``autofork.core`` — the same code
the desktop app runs. Nothing in this module talks to hardware: the library
recommends, and the caller's own system decides and acts.

Import these names from the package root (``autofork.train``), not from this
module; the root is the supported surface.
"""
from __future__ import annotations

import hashlib
import json
import uuid
import warnings
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import pandas as pd

from autofork.core.envelope import Envelope, EnvelopeError
from autofork.core.errors import AutoForkError, MatrixError, MissingExtraError
from autofork.core.hyperparams import HyperparamError, HyperparamSpec
from autofork.core.matrix import MATRIX_COLUMNS, SG_COLUMNS, build_matrix
from autofork.core.matrix_import import (
    format_error_report,
    load_matrix_file,
    parse_frame,
)
from autofork.core.model import MODEL_TIERS, Regressor
from autofork.core.pipeline import split_for_training, train_matrix
from autofork.core.recommend import Recommendation, feature_range_of
from autofork.core.recommend import recommend as _core_recommend
from autofork.core.strain import TargetError, validate_target
from autofork.core.training import ConvergenceVerdict, EpochCallback, EpochUpdate

DataSource = Literal["measured", "synthetic"]

MODEL_META_FILE = "model_meta.json"
# Bumped when model_meta.json changes shape in a way a reader must know about.
META_FORMAT = 1
# Significant digits (after the first) a data hash keeps. Far below float64's
# ~16, so a last-bit parsing difference cannot move it; far above any strain
# gauge's resolution, so two different measurements cannot share it.
HASH_DIGITS = 9


class SyntheticDataWarning(UserWarning):
    """A model is being trained on synthetic strain data.

    Synthetic strain comes from a formula, not a fork: a model trained on it
    can score well and still say nothing about a real bench. Pre-training on
    synthetic data and fine-tuning on measured data is a supported workflow;
    shipping a synthetic-only model is not.
    """


class ModelVersionWarning(UserWarning):
    """A saved model is missing metadata, or was saved by other library versions."""


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #


def _hash_matrix(df: pd.DataFrame) -> str:
    """SHA-256 over the rows that train a model: angle, load, SG1..SG10.

    The `index` column is excluded (it is a row counter, regenerated on import).
    Values are hashed at `HASH_DIGITS` significant digits, not as raw float64
    bytes: pandas' default CSV parser is not round-trip exact, so the same
    matrix written to a CSV and read back differs in the last bit of some
    values, and a byte-exact hash would call it different data. The hash
    answers "is this the same bench data", never "is this bit-identical".
    """
    values = df[["angle", "load", *SG_COLUMNS]].to_numpy(dtype=np.float64)
    digest = hashlib.sha256()
    digest.update(str(values.shape).encode("ascii"))
    for value in values.ravel():
        # `+ 0.0` folds -0.0 into 0.0, which format differently.
        digest.update(f"{value + 0.0:.{HASH_DIGITS}e};".encode("ascii"))
    return digest.hexdigest()


@dataclass(frozen=True, eq=False)
class Matrix:
    """A training matrix together with where it came from.

    Build one with :func:`load_matrix`, :func:`generate_matrix` or
    :meth:`Matrix.from_dataframe` rather than directly, so the data is validated.

    Attributes:
        data: One row per bench point, columns ``index, angle, load,
            SG1..SG10``. Angle in degrees, load in kN, strain in microstrain.
        source: ``"measured"`` for bench data, ``"synthetic"`` for generated
            data. Carried into every model trained on the matrix and every
            recommendation that model makes.
        warnings: Non-blocking findings about the data (few rows, irregular
            spacing, …). Worth showing to whoever supplied the file.
        notes: Neutral information (ignored extra columns, duplicate rows kept).
        envelope: The angle/load grid the data spans — exact for generated
            data, a best guess for imported data (check the increments).
    """

    data: pd.DataFrame
    source: DataSource
    warnings: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    envelope: Envelope | None = None
    data_hash: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        if self.source not in ("measured", "synthetic"):
            raise ValueError(
                f"source must be 'measured' or 'synthetic', got {self.source!r}"
            )
        if not self.data_hash:
            object.__setattr__(self, "data_hash", _hash_matrix(self.data))

    def __len__(self) -> int:
        return len(self.data)

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        *,
        source: DataSource,
        envelope: Envelope | None = None,
    ) -> "Matrix":
        """Wrap a DataFrame you already hold, with the same checks a file gets.

        Args:
            df: A table with columns ``angle``, ``load`` and ``SG1``..``SG10``
                (case-insensitive; extra columns are ignored and noted).
            source: ``"measured"`` or ``"synthetic"``. Required, never guessed:
                it decides how far a model trained on this data can be trusted.
            envelope: The angle/load grid, if known. Derived from the data
                when omitted.

        Returns:
            The validated matrix.

        Raises:
            MatrixError: A required column is missing or a cell is not a
                finite number. ``issues`` lists each problem.
        """
        return _matrix_from_import(
            parse_frame(df, filename="<DataFrame>"), source, envelope
        )


def _matrix_from_import(result, source: DataSource, envelope=None) -> Matrix:
    if result.errors:
        raise MatrixError(format_error_report(result.issues), issues=result.errors)
    return Matrix(
        data=result.df,
        source=source,
        warnings=tuple(issue.message for issue in result.warnings),
        notes=tuple(issue.message for issue in result.infos),
        envelope=envelope if envelope is not None else result.envelope_guess,
    )


def load_matrix(path: str | Path) -> Matrix:
    """Load measured bench data from a CSV or XLSX file.

    The file needs columns ``angle``, ``load`` and ``SG1``..``SG10``
    (case-insensitive, any order; extra columns are ignored). For a workbook,
    the first sheet is read. Values are kept exactly as read.

    Args:
        path: Path to a ``.csv`` or ``.xlsx`` file.

    Returns:
        The matrix, flagged ``source="measured"``. Check ``matrix.warnings``.

    Raises:
        MatrixError: The file cannot be read, a required column is missing, or
            a cell is not a finite number. The message names each offending
            row and column; ``issues`` carries them individually.
    """
    return _matrix_from_import(load_matrix_file(Path(path)), "measured")


def generate_matrix(
    envelope: Envelope, target: list[float], seed: int = 0
) -> Matrix:
    """Generate a synthetic matrix by sweeping an angle/load grid.

    Strain at each grid point comes from a synthetic model anchored on
    ``target``, not from a fork. Use it to try the library, or to pre-train a
    model that is later fine-tuned on measured data (:func:`finetune`).

    Args:
        envelope: The angle/load grid to sweep.
        target: Ten positive strain values (microstrain) the generator is
            anchored on.
        seed: Seed for the generator; the same inputs reproduce the matrix.

    Returns:
        The matrix, flagged ``source="synthetic"``.

    Raises:
        EnvelopeError: The envelope is invalid; ``field`` names the culprit.
        TargetError: The target is invalid; ``field`` names the culprit.
    """
    return Matrix(
        data=build_matrix(envelope, list(target), seed),
        source="synthetic",
        envelope=envelope,
    )


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #


def _installed_versions() -> dict[str, str | None]:
    """Versions that decide whether a saved model can be trusted to reload.

    Read from package metadata, so asking about torch does not import torch.
    """
    found: dict[str, str | None] = {}
    for name in ("autofork", "scikit-learn", "numpy", "torch"):
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


@dataclass(frozen=True)
class ModelMeta:
    """What a model is and where it came from. Saved as ``model_meta.json``.

    Attributes:
        model_id: Unique id of this model.
        tier: ``"pcr"`` or ``"hybrid-mlp-cnn"``.
        hyperparameters: The validated hyperparameters it was trained with.
        seed: The training seed.
        data_source: ``"measured"`` or ``"synthetic"``.
        data_hash: SHA-256 of the training data (see :attr:`Matrix.data_hash`).
        n_rows: Rows in the training data.
        feature_range: Per-gauge ``[min, max]`` of the training data; what
            :func:`recommend` checks a target against.
        parent_model_id: The model this one was fine-tuned from, if any.
        lineage: Fine-tuning record (base and new data hashes, options).
        versions: Library versions at training time.
        created_at: UTC timestamp, ISO 8601.
    """

    model_id: str
    tier: str
    hyperparameters: dict
    seed: int
    data_source: DataSource
    data_hash: str
    n_rows: int
    feature_range: dict[str, list[float]] | None
    parent_model_id: str | None = None
    lineage: dict = field(default_factory=dict)
    versions: dict = field(default_factory=dict)
    created_at: str = ""

    def to_dict(self) -> dict:
        """JSON-safe form, as written to ``model_meta.json``."""
        return {"format": META_FORMAT, **_json_safe(asdict(self))}

    @classmethod
    def from_dict(cls, payload: dict) -> "ModelMeta":
        """Rebuild from :meth:`to_dict` output, ignoring keys it does not know."""
        known = {name for name in cls.__dataclass_fields__}
        return cls(**{key: value for key, value in payload.items() if key in known})


@dataclass(frozen=True, eq=False)
class Model:
    """A trained regressor with its metadata.

    Attributes:
        regressor: The fitted estimator (``predict(X)`` → ``[angle, load]``).
        meta: Provenance — tier, hyperparameters, data source and hash, lineage.
    """

    regressor: Regressor
    meta: ModelMeta

    @property
    def tier(self) -> str:
        """The model tier, ``"pcr"`` or ``"hybrid-mlp-cnn"``."""
        return self.meta.tier

    @property
    def synthetic(self) -> bool:
        """True when the model was trained on synthetic data."""
        return self.meta.data_source == "synthetic"

    def predict(self, X) -> np.ndarray:
        """Predict ``[angle, load]`` for rows of ten gauge readings.

        Args:
            X: Array-like of shape ``(n, 10)``: SG1..SG10 in microstrain, in
                the same physical gauge order the model was trained with.

        Returns:
            Array of shape ``(n, 2)``: angle (degrees) and load (kN). These are
            raw predictions — not snapped to any envelope, not range-checked.
            Use :func:`recommend` for a setting to act on.
        """
        return np.atleast_2d(self.regressor.predict(np.asarray(X, dtype=float)))


@dataclass(frozen=True, eq=False)
class TrainResult:
    """The outcome of :func:`train` (and of fine-tuning).

    Attributes:
        model: The model to use.
        metrics: Held-out scores: ``r2_angle``, ``r2_load``, ``mae_angle``
            (degrees), ``mae_load`` (kN), ``rmse_*``, ``max_err_*``, row counts.
            Whole angle levels are held out, so these measure interpolation
            between angle levels, not reproduction of the grid.
        baseline: The same scores for a predictor that always answers the mean.
        verdict: Convergence state and the baseline gate.
            ``verdict.beats_baseline`` is False when the model fails to beat
            the mean predictor on **both** targets — it has learned nothing
            usable, whatever its other numbers say.
        data_source: ``"measured"`` or ``"synthetic"``.
        accepted: True when ``model`` is the newly trained model. Fine-tuning
            returns the base model with ``accepted=False`` when the new one is
            not an improvement.
        message: Plain-language summary of the verdict.
        epochs_run: Epochs (or, for PCR, component candidates) evaluated.
        duration_s: Wall-clock seconds spent fitting.
    """

    model: Model
    metrics: dict
    baseline: dict
    verdict: ConvergenceVerdict
    data_source: DataSource
    accepted: bool = True
    message: str = ""
    epochs_run: int = 0
    duration_s: float = 0.0


def _require_matrix(matrix: Any) -> Matrix:
    if not isinstance(matrix, Matrix):
        raise TypeError(
            "expected an autofork.Matrix (from load_matrix, generate_matrix or "
            f"Matrix.from_dataframe), got {type(matrix).__name__}"
        )
    return matrix


def _require_model(model: Any) -> Model:
    if not isinstance(model, Model):
        raise TypeError(
            "expected an autofork.Model (from train or load_model), got "
            f"{type(model).__name__}"
        )
    return model


def train(
    matrix: Matrix,
    tier: str = "pcr",
    seed: int = 0,
    on_epoch: EpochCallback | None = None,
    **hyperparams: Any,
) -> TrainResult:
    """Train a model that maps ten strain readings to (angle, load).

    Whole angle levels are held out for scoring. The result always carries a
    model; read ``result.verdict.beats_baseline`` before trusting it.

    Args:
        matrix: The training data.
        tier: ``"pcr"`` (default; closed-form, core install) or
            ``"hybrid-mlp-cnn"`` (PyTorch; needs ``autofork[hybrid]``).
        seed: Seed for the split and the fit. The same matrix, tier, seed and
            hyperparameters reproduce the model.
        on_epoch: Called with an :class:`EpochUpdate` per epoch (per component
            candidate for PCR). Return False to stop early and keep the best
            weights so far; any other return value continues.
        **hyperparams: Tier hyperparameters; omitted ones take their defaults.

    Returns:
        The trained model with its held-out metrics and verdict.

    Raises:
        HyperparamError: A hyperparameter is unknown or out of range;
            ``field`` names it.
        MatrixError: The matrix has too few rows to train on.
        MissingExtraError: The tier needs an extra that is not installed.

    Warns:
        SyntheticDataWarning: The matrix is synthetic.
    """
    matrix = _require_matrix(matrix)
    if matrix.source == "synthetic":
        warnings.warn(
            "Training on synthetic strain data: the metrics describe the "
            "generator's formula, not a real fork. Fine-tune on measured bench "
            "data before acting on this model's recommendations.",
            SyntheticDataWarning,
            stacklevel=2,
        )

    outcome = train_matrix(matrix.data, tier, seed, dict(hyperparams), on_epoch)
    meta = ModelMeta(
        model_id=uuid.uuid4().hex,
        tier=tier,
        hyperparameters=_json_safe(dict(outcome.hyperparams)),
        seed=int(seed),
        data_source=matrix.source,
        data_hash=matrix.data_hash,
        n_rows=len(matrix),
        feature_range=feature_range_of(matrix.data),
        versions=_installed_versions(),
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    verdict = outcome.verdict
    message = verdict.reason
    if not verdict.beats_baseline:
        message = (
            "The model does not beat a mean predictor on both angle and load — "
            "it has not learned a usable mapping from this data. " + message
        )
    return TrainResult(
        model=Model(regressor=outcome.model, meta=meta),
        metrics=dict(outcome.metrics),
        baseline=dict(outcome.baseline),
        verdict=verdict,
        data_source=matrix.source,
        accepted=True,
        message=message,
        epochs_run=outcome.epochs_run,
        duration_s=outcome.duration_s,
    )


def tune(
    matrix: Matrix,
    tier: str = "pcr",
    seed: int = 0,
    n_configs: int | None = None,
    specs: tuple[HyperparamSpec, ...] | None = None,
    fixed: dict | None = None,
    on_trial: Callable[[int, int, Any], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
):
    """Search for good hyperparameters. Needs ``autofork[tune]``.

    Returns a proposal, not a model: pass ``result.hyperparams`` to
    :func:`train`. The search only ever sees the training rows of the split
    that ``train`` will use with the same seed.

    Args:
        matrix: The training data.
        tier: The tier to search.
        seed: Seed for the split, the sampler and every trial.
        n_configs: Configurations to screen. Defaults to a budget scaled to
            the number of rows.
        specs: The search space, as narrowed ``HyperparamSpec`` objects.
            Defaults to the tier's standard space.
        fixed: Hyperparameters to hold at a chosen value instead of searching.
        on_trial: Called as ``on_trial(index, total, record)`` after each trial.
        should_stop: Polled during the search; return True to cancel.

    Returns:
        A ``TuningResult``: the winning ``hyperparams``, its ``score``, every
        trial, and whether the search was cancelled.

    Raises:
        MissingExtraError: Optuna (or, for the hybrid tier, torch) is missing.
        MatrixError: The matrix has too few rows.
        ValueError: The tier cannot be searched.
    """
    from autofork.core.tuning import configs_for_rows, quick_tune

    matrix = _require_matrix(matrix)
    X_train, _, y_train, _ = split_for_training(matrix.data, seed)
    if not n_configs:
        n_configs = configs_for_rows(len(matrix))
    return quick_tune(
        tier,
        X_train,
        y_train,
        seed=seed,
        n_configs=n_configs,
        on_trial=on_trial,
        should_stop=should_stop,
        specs=specs,
        n_train=len(X_train),
        fixed=fixed,
    )


def recommend(
    model: Model, target: list[float], envelope: Envelope
) -> Recommendation:
    """Recommend the machine setting for a target strain vector.

    The recommendation is advisory. It is snapped to the envelope grid, but the
    machine or PLC must enforce its own limits.

    Args:
        model: A trained model.
        target: Ten positive strain values (microstrain), SG1..SG10, in the
            same physical gauge order the model was trained with.
        envelope: The settings the machine can reach. The prediction is
            snapped to the nearest grid point (ties snap toward the minimum).

    Returns:
        The recommendation. ``angle``/``load`` are snapped; ``raw_angle``/
        ``raw_load`` are the model's own prediction; ``in_envelope`` says
        whether that raw prediction was inside the envelope; ``out_of_range``
        names gauges whose target lies outside the training data (the model is
        extrapolating there); ``synthetic`` is True for a model trained on
        synthetic data.

    Raises:
        TargetError: The target is not ten finite positive numbers.
        EnvelopeError: The envelope is invalid.

    Warns:
        ModelVersionWarning: The model has no recorded training range, so
            ``out_of_range`` could not be checked and is empty.
    """
    model = _require_model(model)
    target = [float(value) for value in target]
    validate_target(target)
    envelope.validate()
    if model.meta.feature_range is None:
        warnings.warn(
            "This model has no recorded training range, so targets cannot be "
            "checked against it: out_of_range is empty because it was not "
            "checked, not because the target is in range.",
            ModelVersionWarning,
            stacklevel=2,
        )
    return _core_recommend(
        model.regressor,
        target,
        envelope,
        synthetic=model.synthetic,
        feature_range=model.meta.feature_range,
    )


def save_model(model: Model, folder: str | Path) -> Path:
    """Save a model to a folder.

    Writes the tier's own files (``model.joblib`` for PCR; ``model.pt`` and
    ``model_arch.json`` for the hybrid tier) plus ``model_meta.json``.

    Args:
        model: The model to save.
        folder: Destination folder; created if needed.

    Returns:
        The folder path.
    """
    model = _require_model(model)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model.regressor.save(folder)
    (folder / MODEL_META_FILE).write_text(
        json.dumps(model.meta.to_dict(), indent=2), encoding="utf-8"
    )
    return folder


def load_model(folder: str | Path) -> Model:
    """Load a model saved by :func:`save_model`.

    A PCR model is a pickle (``model.joblib``): loading one executes code from
    the file. **Only load model folders you trust.**

    Args:
        folder: A folder written by :func:`save_model`.

    Returns:
        The model with its metadata.

    Raises:
        FileNotFoundError: The folder holds no model metadata.
        MissingExtraError: The model's tier needs an extra that is not installed.
    """
    folder = Path(folder)
    meta_path = folder / MODEL_META_FILE
    if not meta_path.is_file():
        raise FileNotFoundError(f"no {MODEL_META_FILE} in {folder}")
    meta = ModelMeta.from_dict(json.loads(meta_path.read_text(encoding="utf-8")))
    regressor = MODEL_TIERS[meta.tier].load(folder)
    return Model(regressor=regressor, meta=meta)


__all__ = [
    "AutoForkError",
    "Envelope",
    "EnvelopeError",
    "EpochUpdate",
    "HyperparamError",
    "Matrix",
    "MatrixError",
    "MissingExtraError",
    "Model",
    "ModelMeta",
    "ModelVersionWarning",
    "Recommendation",
    "SyntheticDataWarning",
    "TargetError",
    "TrainResult",
    "generate_matrix",
    "load_matrix",
    "load_model",
    "recommend",
    "save_model",
    "train",
    "tune",
]
