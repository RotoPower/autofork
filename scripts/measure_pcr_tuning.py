# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""Measure tuned PCR against default PCR on the standard grid.

Not a test: the numbers move with the fold shuffle and pinning them would test
the shuffle. Run it, read it, and record the result in CLAUDE.md.

    ./.venv/Scripts/python.exe scripts/measure_pcr_tuning.py
"""
from autofork.import_bootstrap import preload_science_dependencies

preload_science_dependencies()

from autofork.core.diagnostics import compute_diagnostics  # noqa: E402
from autofork.core.envelope import Envelope  # noqa: E402
from autofork.core.hyperparams import defaults_for, searchable_specs  # noqa: E402
from autofork.core.matrix import build_matrix  # noqa: E402
from autofork.core.model import make_regressor, split_matrix  # noqa: E402
from autofork.core.tuning import quick_tune  # noqa: E402

SEEDS = (0, 1, 2, 3, 4)
CONFIGS = 15


def score(tier, hyperparams, split):
    X_train, X_test, y_train, y_test = split
    model = make_regressor(tier, seed=0, **hyperparams)
    model.fit(X_train, y_train)
    metrics = compute_diagnostics(model, X_train, X_test, y_train, y_test).metrics
    return metrics["mae_angle"], metrics["mae_load"]


def main() -> None:
    envelope = Envelope(30, 150, 10, 0, 100, 20)
    rows = []
    for seed in SEEDS:
        df = build_matrix(envelope, [100.0] * 10, seed=seed)
        split = split_matrix(df, seed=seed)
        X_train, _, y_train, _ = split

        base = score("pcr", defaults_for("pcr"), split)
        result = quick_tune(
            "pcr", X_train, y_train, seed=seed,
            n_configs=CONFIGS,
            specs=searchable_specs("pcr"),
            n_train=len(X_train),
        )
        tuned = score("pcr", result.hyperparams, split)
        rows.append((seed, base, tuned, result.hyperparams))
        print(
            f"seed {seed}: "
            f"default angle {base[0]:6.2f}° load {base[1]:5.2f} kN | "
            f"tuned angle {tuned[0]:6.2f}° load {tuned[1]:5.2f} kN | "
            f"{result.hyperparams}"
        )

    for label, index in (("angle", 0), ("load", 1)):
        base_mean = sum(row[1][index] for row in rows) / len(rows)
        tuned_mean = sum(row[2][index] for row in rows) / len(rows)
        print(
            f"mean {label} MAE: default {base_mean:.2f} -> tuned {tuned_mean:.2f} "
            f"({tuned_mean / base_mean:.2f}x)"
        )


if __name__ == "__main__":
    main()
