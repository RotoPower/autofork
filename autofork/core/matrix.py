# Copyright 2026 RotoPower
# SPDX-License-Identifier: Apache-2.0
"""F3.1/F3.3 — sweep the envelope grid and assemble the training matrix."""
from __future__ import annotations

import numpy as np
import pandas as pd

from autofork.core.envelope import Envelope
from autofork.core.strain import N_GAUGES, generate_strain, validate_target

SG_COLUMNS = [f"SG{k}" for k in range(1, N_GAUGES + 1)]
MATRIX_COLUMNS = ["index", "angle", "load", *SG_COLUMNS]
# Every matrix column that is not one of these is a feature (a strain reading).
RESERVED_COLUMNS = ("index", "angle", "load")


def feature_columns(df: pd.DataFrame) -> list[str]:
    """The strain columns of a matrix, in the order the matrix carries them.

    A generated matrix has SG1..SG10. A measured one carries whatever the bench
    exported (`la1_max, la1_min, ...`), so everything that trains on or reads a
    matrix asks this instead of assuming ten SG columns.
    """
    return [str(c) for c in df.columns if c not in RESERVED_COLUMNS]


def build_matrix(envelope: Envelope, target: list[float], seed: int) -> pd.DataFrame:
    """Sweep every (angle, load) node, populate SG1..SG10 via the stub, return a DataFrame."""
    envelope.validate()
    validate_target(target)
    rng = np.random.default_rng(seed)
    rows: list[list[float]] = []
    for i, (angle, load) in enumerate(envelope.grid()):
        strain = generate_strain(angle, load, target, rng)
        rows.append([i, angle, load, *strain])
    return pd.DataFrame(rows, columns=MATRIX_COLUMNS)
