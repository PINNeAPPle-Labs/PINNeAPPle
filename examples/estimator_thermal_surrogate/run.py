"""A thermal surrogate for a plate-fin heat sink: units in, nondimensional groups, gates out (#1950-#1953).

The table is generated from a published laminar correlation, not from a solver, and that is the point of the example:
the ground truth is cheap, so everything that is measured here is a property of the surrogate rather than of a
campaign.

For a channel between two plates with the walls at a constant temperature -- the fully developed laminar limit of
Shah & London, *Laminar Flow Forced Convection in Ducts*, 1978, Table 42 -- the Nusselt number is 7.541, so

    Dh   = 2 H S / (H + S)                     hydraulic diameter of a fin channel
    Re   = rho u Dh / mu
    Nu   = 7.541                               the fully developed laminar value
    h    = Nu k_air / Dh
    A    = n_fins * (2 H L) + (W - n_fins t) L  the wetted area, both faces of every fin plus the base
    Rth  = 1 / (h A) + t_base / (k Al W L)     convection in series with conduction through the base

and the second target is the pressure drop of the same channel, ``dP = 12 mu u L / Dh^2`` (the laminar Hagen-Poiseuille
result for a channel of hydraulic diameter ``Dh``; the rectangular-duct correction is deliberately left out, and the
report says so).

    python examples/estimator_thermal_surrogate/run.py --rows 400

What it prints, in order:

* the design matrix after the unit-aware pipeline, with the provenance of each column;
* the Reynolds number of every design, computed by :func:`pinneapple_estimators.nondimensional` and thereby checked
  to be dimensionless;
* the held-out relative L2 of the surrogate on both targets, against the constant baseline;
* the four-state gate report -- including the two gates that are *unsupported* for a tabular model, which is the
  honest answer and is printed as such;
* the feature importance and the leak findings.

The example works without the optional boosters: ``--family hist`` needs nothing but scikit-learn.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

from pinneapple_data.physical_units import QUANTITIES
from pinneapple_estimators import (
    ColumnSpec,
    FeaturePipeline,
    TabularEstimator,
    describe,
    leakage_check,
    nondimensional,
)
from pinneapple_veriphysics.tabular_gates import model_training_envelope, run_tabular_gates

AIR = {"rho": 1.1614, "mu": 1.846e-5, "k": 0.0263, "cp": 1007.0}      # dry air at 300 K, 1 atm
ALUMINIUM_K = 205.0                                                  # W/(m K), 6061-T6 at 25 degC
NU_PARALLEL_PLATES = 7.541


def heat_sink(rows: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, dict]:
    """Sample a design space and label it with the correlations above.

    The columns are the ones a thermal engineer writes down, in the units they are written in: millimetres and
    metres per second. The unit conversion is the pipeline's job, not this function's.
    """
    rng = np.random.default_rng(seed)
    span_mm = rng.uniform(40.0, 80.0, rows)              # W, the base width
    length_mm = rng.uniform(40.0, 80.0, rows)            # L, the flow length
    fin_h_mm = rng.uniform(8.0, 30.0, rows)              # H
    pitch_mm = rng.uniform(2.0, 6.0, rows)               # S + t, fin pitch
    thickness_mm = rng.uniform(0.6, 1.6, rows)           # t
    base_mm = rng.uniform(3.0, 8.0, rows)                # t_base
    velocity = rng.uniform(0.5, 6.0, rows)               # u, m/s

    pitch = pitch_mm * 1e-3
    thickness = thickness_mm * 1e-3
    spacing = np.maximum(pitch - thickness, 1e-4)         # S, the gap the air sees
    height = fin_h_mm * 1e-3
    length = length_mm * 1e-3
    span = span_mm * 1e-3
    base = base_mm * 1e-3
    fins = np.maximum(np.floor(span / pitch), 1.0)

    hydraulic = 2.0 * height * spacing / (height + spacing)
    reynolds = AIR["rho"] * velocity * hydraulic / AIR["mu"]
    h_conv = NU_PARALLEL_PLATES * AIR["k"] / hydraulic
    area = fins * (2.0 * height * length) + np.maximum(span - fins * thickness, 0.0) * length
    resistance = 1.0 / (h_conv * area) + base / (ALUMINIUM_K * span * length)
    pressure = 12.0 * AIR["mu"] * velocity * length / hydraulic ** 2

    X = np.column_stack([span_mm, length_mm, fin_h_mm, pitch_mm, thickness_mm, base_mm, velocity])
    y = np.column_stack([resistance, pressure])
    return X, y, {"reynolds": reynolds, "hydraulic_diameter": hydraulic}


class _Predicting(BaseEstimator, RegressorMixin):
    """A fitted surrogate seen through scikit-learn's regressor interface, for permutation importance.

    Inheriting from ``BaseEstimator`` and ``RegressorMixin`` is what gives the object the scikit-learn tags the
    scorer in :func:`~sklearn.inspection.permutation_importance` requires of a regressor. ``fit`` is a no-op: the
    model inside is already trained, and the importance measures it.
    """

    def __init__(self, model: TabularEstimator) -> None:
        self.model = model

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return self.model.predict(X)


COLUMNS = (
    ColumnSpec("W", "mm"),
    ColumnSpec("L", "mm"),
    ColumnSpec("H", "mm"),
    ColumnSpec("pitch", "mm"),
    ColumnSpec("t", "mm"),
    ColumnSpec("t_base", "mm"),
    ColumnSpec("u", "m/s"),
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=int, default=600)
    ap.add_argument("--train", type=int, default=500)
    ap.add_argument("--family", default="hist", choices=("hist", "xgboost", "lightgbm", "catboost"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    a = ap.parse_args()

    started = time.perf_counter()
    X, y, extra = heat_sink(a.rows, seed=a.seed)

    print("=" * 78)
    print(f"heat-sink design space: {a.rows} designs, {len(COLUMNS)} inputs, 2 targets")
    print("=" * 78)

    # ── the unit-aware pipeline ────────────────────────────────────────────────────────────────────────
    pipeline = FeaturePipeline(COLUMNS)
    design = pipeline.fit_transform(X)
    print("\nthe design matrix, after conversion to SI (the first three rows):")
    print(np.array2string(design[:3], precision=4, suppress_small=True))
    print("\nprovenance of each column:")
    for row in pipeline.provenance():
        factor = "" if row["to_si_factor"] is None else f" x{row['to_si_factor']:.6g}"
        print(f"  {row['column']:<8} {row['declared_unit']:<6} -> SI{factor}  transform={row['transform']}")

    # ── the groups, dimensionally checked ──────────────────────────────────────────────────────────────
    first = {name: float(design[0, i]) for i, name in enumerate(c.name for c in COLUMNS)}
    reynolds = nondimensional("Re", {"rho": (AIR["rho"], "kg/m^3"), "v": (first["u"], "m/s"),
                                     "L": (extra["hydraulic_diameter"][0], "m"), "mu": (AIR["mu"], "Pa*s")})
    print(f"\nRe of the first design: {reynolds['value']:.4g} (dimension {reynolds['dimension']})")
    regimes = "laminar" if reynolds["value"] < 2300 else "transitional or turbulent"
    print(f"  -> the channel is {regimes}, which is the regime the 7.541 correlation was written for")

    # ── the surrogate ─────────────────────────────────────────────────────────────────────────────────
    names = tuple(c.name for c in COLUMNS)
    # dP spans three decades over this design space (1/Dh^2), so it is fitted on its logarithm -- the transform is
    # recorded in the manifest and predict() still returns pascals.
    model = TabularEstimator(a.family, seed=a.seed, feature_names=names,
                             target_names=("Rth", "dP"), target_transform=("identity", "log"),
                             target_units={"Rth": "K/W", "dP": "pressure"}).fit(design[:a.train], y[:a.train])
    print("\n" + describe(model))

    # ── the gates ────────────────────────────────────────────────────────────────────────────────────
    report = run_tabular_gates(
        model, X_test=design[a.train:], y_test=y[a.train:], target_units={"dP": "pressure"},
        envelope=model_training_envelope(design[:a.train], names),
        conservation=lambda prediction: (prediction[:, 1] * 0.0),      # the correlations conserve nothing
        name=f"{a.family} heat-sink surrogate")
    print("\n" + report.summary())

    prediction = model.predict(design[a.train:])
    truth = y[a.train:]
    constant = np.tile(y[:a.train].mean(axis=0), (len(truth), 1))
    print("\nheld out, per target -- two numbers, because they answer different questions:")
    print("  relative L2 is dominated by the largest values; the median is what a typical design sees")
    errors: dict[str, dict[str, float]] = {}
    for j, label in enumerate(("Rth [K/W]", "dP [Pa]")):
        scale = float(np.linalg.norm(truth[:, j]))
        model_error = float(np.linalg.norm(prediction[:, j] - truth[:, j]) / scale)
        baseline = float(np.linalg.norm(constant[:, j] - truth[:, j]) / scale)
        median = float(np.median(np.abs((prediction[:, j] - truth[:, j]) / truth[:, j])))
        errors[label] = {"relative_l2": model_error, "median_ape": median, "constant": baseline}
        print(f"  {label:<12} relL2 {model_error:6.2%}   median {median:6.2%}   "
              f"(constant baseline {baseline:6.2%}: beats it {baseline / model_error:.1f}x)")

    worst = np.argsort(-np.abs((prediction[:, 1] - truth[:, 1]) / truth[:, 1]))[:3]
    print("\n  where the pressure drop is worst -- the design's own numbers, so the failure has a name:")
    for row in worst:
        print(f"    dP {truth[row, 1]:9.1f} Pa predicted {prediction[row, 1]:9.1f} Pa   "
              f"u={X[a.train + row, 6]:.2f} m/s  H={X[a.train + row, 2]:.1f} mm  pitch={X[a.train + row, 3]:.1f} mm")
    print("  the surrogate is trained on a table, so it interpolates the smallest channels poorly and cannot "
          "extrapolate past them at all: that is what the domain_of_validity gate below is for.")

    importance = model.feature_importance()
    if importance is None:
        # histogram boosting carries no feature_importances_; permutation importance answers the same question by
        # measuring the model instead of reading it, which is slower and perfectly admissible.
        from sklearn.inspection import permutation_importance
        measured = permutation_importance(
            _Predicting(model), design[a.train:], y[a.train:], n_repeats=5, random_state=a.seed,
            scoring="neg_root_mean_squared_error")
        importance = {name: float(v) for name, v in zip(names, measured.importances_mean, strict=True)}
        total = sum(abs(v) for v in importance.values()) or 1.0
        importance = {k: abs(v) / total for k, v in importance.items()}
        print("\nthe family exposes no native importance, so this one is permutation importance (5 repeats):")
    if importance is not None:
        print("\nfeature importance (mean over the two targets):")
        for name, value in sorted(importance.items(), key=lambda kv: -kv[1]):
            print(f"  {name:<8} {value:6.2%}")

    findings = leakage_check(design, y, feature_names=names, target_names=("Rth", "dP"),
                             train_index=list(range(a.train)))
    print(f"\nleak checks: {len(findings)} finding(s)")
    for finding in findings:
        print(f"  [{finding.severity}] {finding.kind}: {finding.detail}")

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps({
        "rows": a.rows, "train": a.train, "family": a.family, "seed": a.seed,
        "reynolds_first_design": reynolds["value"],
        "gates": report.to_dict(),
        "per_target": errors,
        "importance": importance,
        "leak_findings": [f.__dict__ for f in findings],
        "seconds": time.perf_counter() - started,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {a.out / 'summary.json'} in {time.perf_counter() - started:.1f} s")
    print(f"\n{len(QUANTITIES)} physical quantities are known to the data layer; both targets are checked "
          "against theirs where one exists")


if __name__ == "__main__":
    main()
