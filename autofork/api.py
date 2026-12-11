# Copyright 2026 RotoPower
# SPDX-License-Identifier: Apache-2.0
"""The public AutoFork library API.

Train, tune and query a model that maps strain-gauge readings (microstrain) to
a machine setting (angle in degrees, load in kN). A matrix carries its own
strain columns: SG1..SG10 for generated data, or whatever a bench export holds
(``la1_max, la1_min, ...``, any number of gauges)::

    import autofork

    matrix = autofork.load_matrix("bench.csv")
    result = autofork.train(matrix)
    envelope = autofork.Envelope(0.0, 60.0, 5.0, 0.0, 10.0, 2.0)
    rec = autofork.recommend(result.model, target, envelope)

Pass ``recommend`` an envelope built from what the machine can be set to:
``matrix.envelope`` describes the data, and its increments are a guess.

Everything here is a thin, typed layer over ``autofork.core`` — the same code
the desktop app runs. Nothing in this module talks to hardware: the library
recommends, and the caller's own system decides and acts.

Import these names from the package root (``autofork.train``), not from this
module; the root is the supported surface.
"""
from __future__ import annotations

import hashlib
import json
import time
import uuid
import functools
import warnings
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal

import numpy as np
import pandas as pd

from autofork.core.envelope import Envelope, EnvelopeError
from autofork.core.errors import AutoForkError, MatrixError, MissingExtraError
from autofork.core.hyperparams import (
    HYBRID_TIER,
    PCR_TIER,
    HyperparamError,
    HyperparamSpec,
    specs_for,
)
from autofork.core.matrix import SG_COLUMNS, build_matrix, feature_columns
from autofork.core.matrix_import import (
    ImportIssue,
    ImportResult,
    format_error_report,
    load_matrix_file,
    parse_frame,
)
from autofork.core.model import MODEL_TIERS, Regressor, make_regressor
from autofork.core.model_pcr import scaled_mse, target_scales
from autofork.core.pipeline import (
    assess_fitted,
    split_for_training,
    train_matrix,
)
from autofork.core.recommend import Recommendation, feature_range_of
from autofork.core.recommend import recommend as _core_recommend
from autofork.core.strain import TargetError, validate_reading, validate_target
from autofork.core.training import ConvergenceVerdict, EpochCallback, EpochUpdate

if TYPE_CHECKING:  # optuna is an optional extra; never import it for a type
    from autofork.core.tuning import TuningResult

DataSource = Literal["measured", "synthetic"]

MODEL_META_FILE = "model_meta.json"
# Written only on request (`save_model(..., include_training_data=True)`): a
# model folder that silently carried a customer's bench data would be a leak.
TRAINING_DATA_FILE = "training_matrix.csv"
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


def deprecated(since: str, removed_in: str, instead: str | None = None) -> Callable:
    """Mark a public function as deprecated; calling it warns, then runs it.

    The policy this implements: nothing public is removed or changes meaning
    without first spending at least one minor version emitting
    `DeprecationWarning`. `since` is the version that started warning and
    `removed_in` the earliest version that may drop it, so `removed_in` must
    be a later minor version than `since`.

        @deprecated(since="0.3", removed_in="0.4", instead="autofork.train")
        def fit(...): ...

    For maintainers of the library, not part of the public API.
    """
    def numeric(version: str) -> tuple[int, ...]:
        # Integers, not strings: "0.10" must sort after "0.9".
        return tuple(int(part) for part in version.split(".")[:2])

    if numeric(removed_in) <= numeric(since):
        raise ValueError(
            f"removed_in ({removed_in}) must be a later version than since ({since})"
        )

    def decorate(func: Callable) -> Callable:
        message = (
            f"autofork.{func.__name__} is deprecated since {since} "
            f"and will be removed in {removed_in}."
        )
        if instead:
            message += f" Use {instead} instead."

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            # stacklevel=2: the warning points at the caller's line, which is
            # the line that has to change.
            warnings.warn(message, DeprecationWarning, stacklevel=2)
            return func(*args, **kwargs)

        wrapper.__deprecated__ = message  # PEP 702's attribute, for tooling
        return wrapper

    return decorate


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #


def _hash_matrix(df: pd.DataFrame) -> str:
    """SHA-256 over the rows that train a model: angle, load, the strain columns.

    The `index` column is excluded (it is a row counter, regenerated on import).
    Values are hashed at `HASH_DIGITS` significant digits, not as raw float64
    bytes: pandas' default CSV parser is not round-trip exact, so the same
    matrix written to a CSV and read back differs in the last bit of some
    values, and a byte-exact hash would call it different data. The hash
    answers "is this the same bench data", never "is this bit-identical".

    Column names join the hash only for a layout other than SG1..SG10, so every
    hash recorded before other layouts existed still matches its data.
    """
    features = feature_columns(df)
    values = df[["angle", "load", *features]].to_numpy(dtype=np.float64)
    digest = hashlib.sha256()
    if features != SG_COLUMNS:
        digest.update(("|".join(features) + ";").encode("utf-8"))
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
        data: One row per bench point, columns ``index, angle, load`` and
            then the strain columns (:attr:`features`). Angle in degrees, load
            in kN, strain in microstrain.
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

    @property
    def features(self) -> tuple[str, ...]:
        """The strain columns, in order: what a model trained on this reads."""
        return tuple(feature_columns(self.data))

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
            df: A table in any layout :func:`load_matrix` reads. To train one
                model on sets of bench data with different gauge counts,
                concatenate them (``pd.concat``) and pass the result: a gauge
                column some rows lack is dropped, with a warning naming it.
            source: ``"measured"`` or ``"synthetic"``. Required, never guessed:
                it decides how far a model trained on this data can be trusted.
            envelope: The angle/load grid, if known. Derived from the data
                when omitted.

        Returns:
            The validated matrix.

        Raises:
            MatrixError: A required column is missing, a cell is not a
                finite number, or the values break one of the rules
                :func:`load_matrix` lists. ``issues`` lists each problem.
        """
        return _matrix_from_import(
            parse_frame(df, filename="<DataFrame>", layout="auto"),
            source, envelope,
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

    The file needs an ``angle`` column (or ``load_angle``), a ``load`` column
    (or ``target_load``) and its strain columns, case-insensitive and in any
    order. Strain columns are either ``SG1``..``SG10``, or one column per gauge
    reading named ``<letters><number>`` with an optional ``_max`` / ``_min``
    (``la1_max, la1_min, ...``), in any number from two up. Other columns are
    ignored and noted. A gauge column that is empty in some rows is dropped,
    with a warning, so a model trains only on gauges every row has. For a
    workbook, the first sheet is read. Values are kept exactly as read.

    Args:
        path: Path to a ``.csv`` or ``.xlsx`` file.

    Returns:
        The matrix, flagged ``source="measured"``. Check ``matrix.warnings``.

    Raises:
        MatrixError: The file cannot be read, a required column is missing, a
            cell is not a finite number, or the values break a rule no bench
            data can (a negative load, a repeated row, a cycle maximum below
            its minimum, a strain column that never changes). The message
            names each offending row and column; ``issues`` carries them
            individually. :func:`validate_matrix` returns the same findings
            without raising.
    """
    return _matrix_from_import(
        load_matrix_file(Path(path), layout="auto"), "measured"
    )


@dataclass(frozen=True)
class ValidationReport:
    """What :func:`validate_matrix` found in a file or table.

    Attributes:
        issues: Every finding, in the order the checks ran. Each has a
            ``kind`` (``"error"``, ``"warning"`` or ``"info"``), a ``message``,
            a ``check`` naming the rule (``"negative_load"``, ``"outlier"``,
            ...) and, where they apply, the spreadsheet ``row`` (the header is
            row 1) and the ``column``.
        rows: Data rows that would be loaded; 0 when the data is refused.
        features: The strain columns a model would read; empty when refused.
        name: The file name, or ``"<DataFrame>"``.
    """

    issues: tuple[ImportIssue, ...] = ()
    rows: int = 0
    features: tuple[str, ...] = ()
    name: str = ""

    def _of_kind(self, kind: str) -> tuple[ImportIssue, ...]:
        return tuple(i for i in self.issues if i.kind == kind)

    @property
    def ok(self) -> bool:
        """True when :func:`load_matrix` would accept this data."""
        return not self.errors

    @property
    def errors(self) -> tuple[ImportIssue, ...]:
        """Findings that refuse the load."""
        return self._of_kind("error")

    @property
    def warnings(self) -> tuple[ImportIssue, ...]:
        """Findings worth a look; the data loads anyway."""
        return self._of_kind("warning")

    @property
    def notes(self) -> tuple[ImportIssue, ...]:
        """Neutral information (ignored extra columns, repeated settings)."""
        return self._of_kind("info")

    def summary(self) -> str:
        """The whole report as text, one finding per line, ready to print."""
        if self.ok:
            head = (f"{self.name}: valid — {self.rows} rows, "
                    f"{len(self.features)} strain columns")
        else:
            head = f"{self.name}: refused — {len(self.errors)} error(s)"
        lines = [head]
        for label, found in (("error", self.errors),
                             ("warning", self.warnings),
                             ("note", self.notes)):
            lines += [f"  {label}: {issue.message}" for issue in found]
        return "\n".join(lines)


def _report_from_import(result: ImportResult) -> ValidationReport:
    return ValidationReport(
        issues=tuple(result.issues),
        rows=0 if result.df is None else len(result.df),
        features=tuple(result.features) if result.df is not None else (),
        name=result.filename,
    )


def validate_matrix(data: str | Path | pd.DataFrame) -> ValidationReport:
    """Check bench data without loading it.

    Runs exactly the checks :func:`load_matrix` and
    :meth:`Matrix.from_dataframe` run, and returns every finding instead of
    raising on the first refusal. Use it to show a file's problems to whoever
    supplied it, or to gate a pipeline step::

        report = autofork.validate_matrix("bench.csv")
        if not report.ok:
            print(report.summary())

    Refused (``report.ok`` is False): an unreadable or empty file, a missing or
    repeated column, a cell that is not a finite number, an empty row between
    data rows, a negative load, a row repeated value for value, a cycle
    maximum below its minimum (``la1_max < la1_min``), a strain column holding
    one value throughout. Warned about, and loaded anyway: few rows or angle
    levels, uneven level spacing, an angle x load combination with no row,
    strain values far from the rest of their column, a gauge column dropped
    because some rows lack it.

    It cannot see a wrong unit or two gauge columns swapped.

    Args:
        data: Path to a ``.csv`` or ``.xlsx`` file, or a DataFrame.

    Returns:
        The report. Never raises for what the data contains.
    """
    if isinstance(data, pd.DataFrame):
        result = parse_frame(data, filename="<DataFrame>", layout="auto")
    else:
        result = load_matrix_file(Path(data), layout="auto")
    return _report_from_import(result)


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
        feature_range: Per-column ``[min, max]`` of the training data, keyed
            by strain column in the order the model reads them; what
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

    @property
    def features(self) -> list[str]:
        """The strain columns the model reads, in order.

        Taken from ``feature_range``, whose keys are the training matrix's
        columns in order. A model with no recorded range predates other
        layouts, so it reads SG1..SG10.
        """
        return list(self.feature_range) if self.feature_range else list(SG_COLUMNS)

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
        training_data: The matrix the model was trained on, when it is at hand:
            always for a model trained in this process, and for a loaded model
            only if it was saved with ``include_training_data=True``.
            :func:`finetune` uses it as the base data.
    """

    regressor: Regressor
    meta: ModelMeta
    training_data: Matrix | None = field(default=None, repr=False)

    @property
    def tier(self) -> str:
        """The model tier, ``"pcr"`` or ``"hybrid-mlp-cnn"``."""
        return self.meta.tier

    @property
    def synthetic(self) -> bool:
        """True when the model was trained on synthetic data."""
        return self.meta.data_source == "synthetic"

    def predict(self, X: Any) -> np.ndarray:
        """Predict ``[angle, load]`` for rows of strain readings.

        Args:
            X: Array-like of shape ``(n, len(model.meta.features))``:
                microstrain, in the column order the model was trained with.

        Returns:
            Array of shape ``(n, 2)``: angle (degrees) and load (kN). These are
            raw predictions — not snapped to any envelope, not range-checked.
            Use :func:`recommend` for a setting to act on.

        Raises:
            ValueError: A row does not hold one value per strain column.
        """
        X = np.atleast_2d(np.asarray(X, dtype=float))
        width = len(self.meta.features)
        if X.shape[1] != width:
            raise ValueError(
                f"this model reads {width} strain values per row "
                f"({self.meta.features[0]}..{self.meta.features[-1]}), "
                f"got {X.shape[1]}"
            )
        return np.atleast_2d(self.regressor.predict(X))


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
    """Train a model that maps the matrix's strain readings to (angle, load).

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
        model=Model(regressor=outcome.model, meta=meta, training_data=matrix),
        metrics=dict(outcome.metrics),
        baseline=dict(outcome.baseline),
        verdict=verdict,
        data_source=matrix.source,
        accepted=True,
        message=message,
        epochs_run=outcome.epochs_run,
        duration_s=outcome.duration_s,
    )


def _base_data(model: Model, base_matrix: Matrix | None) -> Matrix | None:
    """The data `model` was trained on: supplied, attached, or unavailable."""
    if base_matrix is None:
        return model.training_data
    base_matrix = _require_matrix(base_matrix)
    expected = model.meta.data_hash
    if expected and base_matrix.data_hash != expected:
        raise AutoForkError(
            "base_matrix is not the data this model was trained on: its hash "
            f"is {base_matrix.data_hash[:12]}…, the model records "
            f"{expected[:12]}…. Pass the matrix the model was trained on, or "
            "save models with include_training_data=True so it travels with them."
        )
    return base_matrix


def _training_arrays(matrix: Matrix) -> tuple[np.ndarray, np.ndarray]:
    return (
        matrix.data[feature_columns(matrix.data)].to_numpy(dtype=float),
        matrix.data[["angle", "load"]].to_numpy(dtype=float),
    )


def _aligned(matrix: Matrix, names: list[str]) -> Matrix:
    """`matrix` cut down to the strain columns `names`, in that order."""
    if list(matrix.features) == list(names):
        return matrix
    return replace(
        matrix,
        data=matrix.data[["index", "angle", "load", *names]],
        data_hash="",
    )


def _finetune_features(model: Model, new_matrix: Matrix) -> list[str]:
    """The model's strain columns, once the new data is known to carry them all.

    Fine-tuning is accepted only when it beats the base model on held-out new
    data, and the base model cannot be scored on rows that lack a column it
    reads. So new data with fewer gauges is refused for both tiers; the way to
    a model on the shared gauges is to train one on the concatenated data,
    where `Matrix.from_dataframe` drops the gauges some rows lack. Extra
    columns in the new data are simply not used.
    """
    wanted = model.meta.features
    have = set(new_matrix.features)
    missing = [name for name in wanted if name not in have]
    if missing:
        raise MatrixError(
            "new_matrix lacks strain column(s) this model reads: "
            f"{', '.join(missing)}. A fine-tuned model is only kept if it "
            "beats the base model on the new data, and the base model cannot "
            "be scored without those columns. To use only the gauges both "
            "sets have, train a new model on the two sets concatenated "
            "(Matrix.from_dataframe drops the gauges some rows lack)."
        )
    return wanted


def _combined(base: Matrix | None, new: Matrix) -> Matrix:
    """Base rows followed by new rows: the data a fine-tuned model stands on."""
    if base is None:
        return new
    columns = ["angle", "load", *feature_columns(new.data)]
    frame = pd.concat([base.data[columns], new.data[columns]], ignore_index=True)
    frame.insert(0, "index", range(len(frame)))
    both_measured = base.source == "measured" and new.source == "measured"
    return Matrix(
        data=frame[["index", *columns]],
        source="measured" if both_measured else "synthetic",
    )


def finetune(
    model: Model,
    new_matrix: Matrix,
    base_matrix: Matrix | None = None,
    *,
    seed: int | None = None,
    on_epoch: EpochCallback | None = None,
    lr_scale: float = 0.1,
    epochs: int | None = None,
    freeze_conv: bool = False,
    replay_fraction: float = 0.3,
) -> TrainResult:
    """Adapt a trained model to new data, keeping it only if it got better.

    The headline use is pre-training on synthetic data and fine-tuning on a
    small measured set. Whole angle levels of ``new_matrix`` are held out; the
    fine-tuned model is kept only if, on those held-out rows, it (a) has a
    lower error than the base model and (b) beats a mean predictor on both
    angle and load. Otherwise the **base model is returned unchanged** with
    ``accepted=False`` and a ``message`` saying which condition failed.

    How each tier adapts:

    * ``"pcr"`` is refitted, with the base model's hyperparameters, on the base
      data plus the new training rows. It therefore needs the base data.
    * ``"hybrid-mlp-cnn"`` continues training from the base weights at a
      reduced learning rate, keeping the base model's input/output scaling.
      Base data is optional; when available, some of it is mixed in so the
      model does not forget what it knew.

    Args:
        model: The model to adapt. It is never modified.
        new_matrix: The new data, at least 10 rows.
        base_matrix: The data ``model`` was trained on. Not needed when the
            model carries it (trained in this process, or saved with
            ``include_training_data=True``). Checked against the hash the
            model recorded.
        seed: Seed for the hold-out split, the replay sample and training.
            Defaults to the base model's seed.
        on_epoch: Progress callback, as in :func:`train`.
        lr_scale: Hybrid only. Multiplies the base learning rate.
        epochs: Hybrid only. Epoch budget; defaults to a quarter of the base
            model's, at least 20.
        freeze_conv: Hybrid only. Hold the convolutional branch fixed and
            adapt only the dense branch and the head.
        replay_fraction: Hybrid only. Share of the fine-tuning set drawn from
            the base data (0 disables it; must be below 1).

    Returns:
        The result. ``model`` is the fine-tuned model when ``accepted`` is
        True, else the base model. ``metrics`` always describe the fine-tuned
        candidate on the held-out new rows, and carry ``holdout_loss`` and
        ``base_holdout_loss`` — the two numbers the decision compared.

        An accepted model is flagged ``"measured"`` only when both the base
        and the new data were measured; its ``meta.lineage`` records each
        source, both data hashes and the parent model id.

    Raises:
        AutoForkError: A PCR model has no base data to refit on, or
            ``base_matrix`` is not the data the model was trained on.
        MatrixError: ``new_matrix`` has too few rows.
        ValueError: ``replay_fraction``, ``lr_scale`` or ``epochs`` is out of
            range.

    Warns:
        SyntheticDataWarning: ``new_matrix`` is synthetic.
    """
    model = _require_model(model)
    new_matrix = _require_matrix(new_matrix)
    if not 0.0 <= replay_fraction < 1.0:
        raise ValueError(
            f"replay_fraction must be in [0, 1), got {replay_fraction!r}"
        )
    if new_matrix.source == "synthetic":
        warnings.warn(
            "Fine-tuning on synthetic strain data: the result describes the "
            "generator's formula, not a real fork.",
            SyntheticDataWarning,
            stacklevel=2,
        )
    seed = model.meta.seed if seed is None else int(seed)
    tier = model.tier
    hyperparams = dict(model.meta.hyperparameters)
    base = _base_data(model, base_matrix)
    names = _finetune_features(model, new_matrix)
    new_matrix = _aligned(new_matrix, names)
    base = None if base is None else _aligned(base, names)

    X_train, X_test, y_train, y_test = split_for_training(new_matrix.data, seed)
    fit_X, fit_y = X_train, y_train
    history: list[EpochUpdate] = []

    def record(update: EpochUpdate) -> bool:
        history.append(update)
        return True if on_epoch is None else on_epoch(update)

    options: dict[str, Any] = {}
    started = time.perf_counter()
    if tier == PCR_TIER:
        if base is None:
            raise AutoForkError(
                "A PCR model is fine-tuned by refitting on its base data plus "
                "the new data, and this model does not carry its base data. "
                "Pass base_matrix, or save models with "
                "include_training_data=True."
            )
        base_X, base_y = _training_arrays(base)
        fit_X = np.vstack([base_X, X_train])
        fit_y = np.vstack([base_y, y_train])
        candidate = make_regressor(tier, seed=seed, **hyperparams)
        candidate.fit(fit_X, fit_y, on_epoch=record)
    else:
        from autofork.core.model_hybrid import finetune_epochs

        replay_rows = 0
        if base is not None and replay_fraction > 0:
            base_X, base_y = _training_arrays(base)
            wanted = round(replay_fraction / (1.0 - replay_fraction) * len(X_train))
            replay_rows = min(len(base_X), wanted)
            picked = np.random.default_rng(seed).choice(
                len(base_X), size=replay_rows, replace=False
            )
            fit_X = np.vstack([X_train, base_X[picked]])
            fit_y = np.vstack([y_train, base_y[picked]])
        budget = (
            finetune_epochs(int(hyperparams.get("epochs", 0)))
            if epochs is None
            else int(epochs)
        )
        candidate = model.regressor.finetune(
            fit_X,
            fit_y,
            on_epoch=record,
            lr_scale=lr_scale,
            epochs=budget,
            freeze_conv=freeze_conv,
        )
        options = {
            "lr_scale": float(lr_scale),
            "epochs": budget,
            "freeze_conv": bool(freeze_conv),
            "replay_fraction": float(replay_fraction),
            "replay_rows": int(replay_rows),
        }
        hyperparams_run = {**hyperparams, "epochs": budget}
    duration = time.perf_counter() - started

    outcome = assess_fitted(
        candidate,
        (fit_X, X_test, fit_y, y_test),
        tier,
        hyperparams if tier == PCR_TIER else hyperparams_run,
        history,
        duration,
        baseline_train=(X_train, y_train),
    )

    # The same unit-free error PCR selects its components on, so degrees and
    # kilonewtons weigh equally and neither target decides alone.
    scales = target_scales(_training_arrays(new_matrix)[1])
    base_loss = scaled_mse(model.predict(X_test), y_test, scales)
    new_loss = scaled_mse(candidate.predict(X_test), y_test, scales)
    metrics = dict(outcome.metrics)
    metrics["holdout_loss"] = new_loss
    metrics["base_holdout_loss"] = base_loss

    verdict = outcome.verdict
    improved = new_loss < base_loss
    accepted = improved and verdict.beats_baseline
    if accepted:
        combined = _combined(base, new_matrix)
        meta = replace(
            model.meta,
            model_id=uuid.uuid4().hex,
            seed=seed,
            data_source=combined.source,
            data_hash=combined.data_hash,
            n_rows=len(combined),
            feature_range=feature_range_of(combined.data),
            parent_model_id=model.meta.model_id,
            lineage={
                "kind": "finetune",
                "base_data_hash": model.meta.data_hash,
                "base_data_source": model.meta.data_source,
                "base_data_used": base is not None,
                "new_data_hash": new_matrix.data_hash,
                "new_data_source": new_matrix.source,
                "new_rows": len(new_matrix),
                "options": options,
            },
            versions=_installed_versions(),
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        chosen = Model(regressor=candidate, meta=meta, training_data=combined)
        message = (
            f"Fine-tuned model accepted: on the held-out new data its error is "
            f"{new_loss:.4g} against the base model's {base_loss:.4g} "
            f"(scaled MSE, lower is better). {verdict.reason}"
        )
    else:
        chosen = model
        reasons = []
        if not improved:
            reasons.append(
                f"on the held-out new data its error is {new_loss:.4g} against "
                f"the base model's {base_loss:.4g} (scaled MSE, lower is "
                "better), so it is not an improvement"
            )
        if not verdict.beats_baseline:
            reasons.append(
                "it does not beat a mean predictor on both angle and load "
                f"(R² angle {metrics['r2_angle']:.3f} vs "
                f"{outcome.baseline['r2_angle']:.3f}, R² load "
                f"{metrics['r2_load']:.3f} vs {outcome.baseline['r2_load']:.3f})"
            )
        message = (
            "Fine-tuned model rejected; the base model is returned unchanged: "
            + "; and ".join(reasons)
            + "."
        )
    return TrainResult(
        model=chosen,
        metrics=metrics,
        baseline=dict(outcome.baseline),
        verdict=verdict,
        data_source=chosen.meta.data_source,
        accepted=accepted,
        message=message,
        epochs_run=outcome.epochs_run,
        duration_s=duration,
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
) -> "TuningResult":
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
        specs: Advanced. The search space, as narrowed ``HyperparamSpec``
            objects from ``autofork.core.hyperparams``. That module is
            internal and may change between releases. Defaults to the
            tier's standard space; use ``fixed`` to hold a value instead.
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


def _target_values(target, names: list[str]) -> list[float]:
    """A target as plain values in the model's column order.

    A mapping is matched by column name, ignoring case and surrounding spaces.
    A name the model reads and the mapping lacks is an error; a name the
    mapping has and the model does not read is ignored with a warning, since a
    target may carry gauges a model narrowed to shared gauges no longer uses.
    """
    if not isinstance(target, Mapping):
        return [float(value) for value in target]
    given = {str(key).strip().lower(): value for key, value in target.items()}
    values = []
    for name in names:
        if name.lower() not in given:
            raise TargetError(
                name,
                f"target has no value for {name} — this model reads "
                f"{', '.join(names)}",
            )
        values.append(float(given.pop(name.lower())))
    if given:
        warnings.warn(
            f"target value(s) ignored — this model does not read "
            f"{', '.join(sorted(given))}",
            UserWarning,
            stacklevel=3,
        )
    return values


def recommend(
    model: Model,
    target: list[float] | Mapping[str, float],
    envelope: Envelope,
    *,
    snap: bool = False,
) -> Recommendation:
    """Recommend the machine setting for a target strain vector.

    The recommendation is advisory: the model's own regression answer, rounded
    to the nearest whole degree and whole load unit. The envelope says whether
    that answer is a setting the machine can reach (``in_envelope``), but the
    machine or PLC must enforce its own limits.

    Args:
        model: A trained model.
        target: The strain values (microstrain) to reach: either a list, one
            value per column of ``model.meta.features`` in that order, or a
            mapping ``{column: value}`` (names are matched ignoring case;
            columns the model does not read are ignored with a warning).
            Values may be negative for a model trained on measured data; a
            model trained on generated data keeps the generator's rule of ten
            positive values.
        envelope: The settings the machine can reach. Used to report
            ``in_envelope``, and as the grid when ``snap=True``.
        snap: False (default) returns the regression answer rounded to the
            nearest whole number (a half rounds up), even when it lies outside
            the envelope. True moves it to the nearest envelope grid point
            instead (ties toward the minimum), as the desktop app does and as
            this function did before 0.3.

    Returns:
        The recommendation. ``angle``/``load`` are rounded (or snapped);
        ``raw_angle``/``raw_load`` are the model's own prediction, untouched;
        ``in_envelope`` says
        whether that raw prediction was inside the envelope; ``out_of_range``
        names strain columns whose target lies outside the training data (the
        model is extrapolating there, so do not act on it without widening the
        sweep); ``synthetic`` is True for a model trained on
        synthetic data.

    Raises:
        TargetError: The target does not hold one finite number per strain
            column the model reads. ``field`` names the offending column.
        EnvelopeError: The envelope is invalid.

    Warns:
        ModelVersionWarning: The model has no recorded training range, so
            ``out_of_range`` could not be checked and is empty.
    """
    model = _require_model(model)
    names = model.meta.features
    target = _target_values(target, names)
    if model.synthetic and names == SG_COLUMNS:
        validate_target(target)
    else:
        validate_reading(target, names)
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
        names=names,
        snap=snap,
    )


def save_model(
    model: Model, folder: str | Path, *, include_training_data: bool = False
) -> Path:
    """Save a model to a folder.

    Writes the tier's own files (``model.joblib`` for PCR; ``model.pt`` and
    ``model_arch.json`` for the hybrid tier) plus ``model_meta.json``.

    Args:
        model: The model to save.
        folder: Destination folder; created if needed.
        include_training_data: Also write the training data
            (``training_matrix.csv``), so the loaded model can be fine-tuned
            without supplying ``base_matrix``. Off by default: the folder
            would then carry the bench data wherever it is copied. The data
            hash is always recorded, so a matrix supplied later can be
            checked either way. When False, a ``training_matrix.csv`` left in
            ``folder`` by an earlier save is removed.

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
    data_path = folder / TRAINING_DATA_FILE
    if include_training_data:
        if model.training_data is None:
            raise AutoForkError(
                "include_training_data=True, but this model does not carry "
                "its training data (it was loaded from a folder saved "
                "without it)."
            )
        model.training_data.data.to_csv(data_path, index=False)
    elif data_path.exists():
        # Re-saving into a folder that held a copy: leaving the old file would
        # ship data the caller just declined to include, beside a model it may
        # not even belong to.
        data_path.unlink()
    return folder


# The package whose version decides whether each tier's saved file reloads
# faithfully: a PCR model is a pickled scikit-learn pipeline, a hybrid model a
# torch state_dict.
_TIER_RUNTIME = {PCR_TIER: "scikit-learn", HYBRID_TIER: "torch"}
RUN_META_FILE = "run_meta.json"
RUN_MATRIX_FILE = "matrix.csv"


def _major_minor(version: str | None) -> tuple[str, ...] | None:
    if not version:
        return None
    return tuple(version.split("+")[0].split(".")[:2])


def _warn_on_version_drift(meta: ModelMeta) -> None:
    """Warn when the tier's runtime differs in major.minor from the saved one.

    A patch release is expected to load a model unchanged; a minor release of
    scikit-learn makes no such promise about pickles, and says so itself.
    """
    package = _TIER_RUNTIME.get(meta.tier)
    saved = (meta.versions or {}).get(package) if package else None
    current = _installed_versions().get(package) if package else None
    if not saved or not current:
        return
    if _major_minor(saved) != _major_minor(current):
        warnings.warn(
            f"This model was saved with {package} {saved}; {package} {current} "
            "is installed. It may fail to load or predict differently. "
            f"Retrain it, or install {package} {'.'.join(_major_minor(saved))}.",
            ModelVersionWarning,
            stacklevel=3,
        )


def _folder_tier(folder: Path, run_meta: dict) -> str:
    """The tier of a folder with no model_meta.json, from what else is there."""
    recorded = run_meta.get("model_tier")
    if recorded in MODEL_TIERS:
        return recorded
    if (folder / "model.pt").is_file():
        return HYBRID_TIER
    if (folder / "model.joblib").is_file():
        return PCR_TIER
    raise FileNotFoundError(
        f"no model in {folder}: expected {MODEL_META_FILE}, or the model files "
        "of a run folder (model.joblib, or model.pt with model_arch.json)"
    )


def _regressor_hyperparams(tier: str, regressor) -> dict:
    """Hyperparameters read back off a fitted regressor.

    The hybrid tier keeps its full dict; PCR keeps one attribute per
    hyperparameter. A pickle older than a hyperparameter simply lacks the
    attribute, and the schema default then stands in for it — which is what
    that model was in fact built with.
    """
    stored = getattr(regressor, "hp", None)
    if stored:
        return dict(stored)
    return {
        spec.name: getattr(regressor, spec.name)
        for spec in specs_for(tier)
        if hasattr(regressor, spec.name)
    }


def _reconstructed_meta(folder: Path, tier: str, regressor, run_meta: dict) -> ModelMeta:
    """Best-effort metadata for a model saved without any.

    Run folders written by the desktop app hold `run_meta.json` and the
    training `matrix.csv`, which recover the seed, the data source, the data
    hash and the per-gauge training range. Anything else stays empty rather
    than guessed — except the data source, which falls back to "synthetic":
    an unknown model must not be presented as trained on measured data.
    """
    kind = (run_meta.get("source") or {}).get("kind")
    source: DataSource = "measured" if kind == "imported" else "synthetic"
    data_hash, n_rows, feature_range = "", int(run_meta.get("matrix_rows") or 0), None
    matrix_path = folder / RUN_MATRIX_FILE
    if matrix_path.is_file():
        result = load_matrix_file(matrix_path, layout="auto")
        if not result.errors:
            data_hash = _hash_matrix(result.df)
            n_rows = len(result.df)
            feature_range = feature_range_of(result.df)
    return ModelMeta(
        model_id=f"legacy-{run_meta.get('run_id') or folder.name}",
        tier=tier,
        hyperparameters=_json_safe(_regressor_hyperparams(tier, regressor)),
        seed=int(run_meta.get("seed", getattr(regressor, "seed", 0)) or 0),
        data_source=source,
        data_hash=data_hash,
        n_rows=n_rows,
        feature_range=feature_range,
        lineage={"kind": "reconstructed"},
        versions={},
        created_at=str(run_meta.get("created_at") or ""),
    )


def load_model(folder: str | Path) -> Model:
    """Load a model from a folder.

    Reads folders written by :func:`save_model`, and run folders written by
    the AutoFork desktop app (which have no ``model_meta.json``).

    A PCR model is a pickle (``model.joblib``): loading one executes code from
    the file. **Only load model folders you trust.**

    Args:
        folder: The model folder.

    Returns:
        The model with its metadata. For a folder without ``model_meta.json``
        the metadata is reconstructed from what the folder holds
        (``meta.lineage["kind"] == "reconstructed"``); it has no library
        versions, and its data source is ``"synthetic"`` unless the run
        recorded an imported matrix.

    Raises:
        FileNotFoundError: The folder holds no model.
        AutoForkError: The model file was written by a version of AutoFork and
            cannot be read by this one. Retrain it.
        ValueError: A hybrid model from before the tier moved to Conv1d.
        MissingExtraError: The model's tier needs an extra that is not installed.

    Warns:
        ModelVersionWarning: The folder has no ``model_meta.json``, or the
            model was saved with a different major.minor version of
            scikit-learn (PCR) or torch (hybrid).
    """
    folder = Path(folder)
    meta_path = folder / MODEL_META_FILE
    if meta_path.is_file():
        meta = ModelMeta.from_dict(json.loads(meta_path.read_text(encoding="utf-8")))
        _warn_on_version_drift(meta)
        regressor = _load_regressor(folder, meta.tier)
        return Model(
            regressor=regressor, meta=meta, training_data=_stored_data(folder, meta)
        )

    run_meta_path = folder / RUN_META_FILE
    run_meta = (
        json.loads(run_meta_path.read_text(encoding="utf-8"))
        if run_meta_path.is_file()
        else {}
    )
    tier = _folder_tier(folder, run_meta)
    regressor = _load_regressor(folder, tier)
    meta = _reconstructed_meta(folder, tier, regressor, run_meta)
    missing = [] if meta.feature_range else ["the training range"]
    warnings.warn(
        f"{folder} has no {MODEL_META_FILE}: it was not saved by "
        "autofork.save_model. The model is loaded, but the library versions it "
        "was trained with are unknown, so it cannot be checked against the "
        "installed ones"
        + ("".join(f", and {item} is unknown" for item in missing))
        + f". Its data is treated as {meta.data_source}. Save it again with "
        "save_model to give it metadata.",
        ModelVersionWarning,
        stacklevel=2,
    )
    return Model(regressor=regressor, meta=meta)


def _load_regressor(folder: Path, tier: str):
    """The tier's own loader, with an unreadable pickle reported by name."""
    try:
        regressor = MODEL_TIERS[tier].load(folder)
    except (AttributeError, ModuleNotFoundError, ImportError) as exc:
        if isinstance(exc, MissingExtraError):
            raise
        raise AutoForkError(
            f"The model in {folder} was written by a version of AutoFork or "
            f"its dependencies that this one cannot read ({exc}). Retrain it."
        ) from exc
    if not hasattr(regressor, "predict"):
        raise AutoForkError(f"The file in {folder} does not hold a model.")
    return regressor


def _stored_data(folder: Path, meta: ModelMeta) -> Matrix | None:
    """The training data saved beside a model, if any and if it is the right one."""
    path = folder / TRAINING_DATA_FILE
    if not path.is_file():
        return None
    try:
        stored = _matrix_from_import(
            load_matrix_file(path, layout="auto"), meta.data_source
        )
    except MatrixError as exc:
        warnings.warn(
            f"{TRAINING_DATA_FILE} beside this model could not be read and is "
            f"ignored: {exc}",
            ModelVersionWarning,
            stacklevel=3,
        )
        return None
    if meta.data_hash and stored.data_hash != meta.data_hash:
        warnings.warn(
            f"{TRAINING_DATA_FILE} beside this model is not the data it was "
            "trained on (hash mismatch) and is ignored.",
            ModelVersionWarning,
            stacklevel=3,
        )
        return None
    return stored


__all__ = [
    "AutoForkError",
    "Envelope",
    "EnvelopeError",
    "EpochUpdate",
    "HyperparamError",
    "ImportIssue",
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
    "ValidationReport",
    "finetune",
    "generate_matrix",
    "load_matrix",
    "load_model",
    "recommend",
    "save_model",
    "train",
    "tune",
    "validate_matrix",
]
