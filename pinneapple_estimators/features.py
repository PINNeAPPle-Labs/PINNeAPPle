"""Unit-aware features and nondimensional groups, with the leak checks a physical table needs (#1952).

The columns of an engineering table arrive with units in their headers -- ``T_supply [°C]``, ``mdot [kg/h]`` -- and
almost every way a surrogate gets a good score by accident is a unit, a group or a leak:

* a model fitted on ``°C`` and served on ``K`` (or the reverse) is confidently wrong by 273.15;
* a gradient booster cannot see that ``Re = 40 000`` and ``Re = 90 000`` are the same regime if it is also given the
  ``m/s`` and the ``mm`` separately, so the nondimensional groups are features, not a later diagnostic;
* a column computed *from* the target (``efficiency`` next to ``power`` next to ``flow``) makes the held-out score a
  measurement of arithmetic rather than of physics.

This module is the three answers, in that order:

:class:`FeaturePipeline`
    a declared column list (name, unit, transform) that converts to SI, applies a stored transform, and records what
    it did in a provenance list that can be read back without re-running anything. ``inverse_transform`` undoes the
    model's output, which is the step where unit mistakes are usually introduced and are not visible.

:func:`nondimensional`
    Re, Pr, Nu, Bi, Pe, Gr, Ra and Ma as monomials over named input quantities, **dimensionally checked**: every
    exponent is applied to the dimension vector of the input's unit, and a group whose result is not dimensionless is
    refused with the symbol that made it so. A Reynolds number built from a diameter in mm and a viscosity in cP
    without conversion is the usual cause, and it is silent unless something like this is asked.

:func:`leakage_check`
    the findings that make a held-out score meaningless: a duplicated row across the split, a column that is constant
    (nothing to learn, so it hides in a fit), a feature that is the target under another name or a deterministic
    function of it, and overlapping time windows between train and test.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pinneapple_data.physical_units import DIMLESS, UnitError, parse_unit

__all__ = ["FeaturePipeline", "ColumnSpec", "nondimensional", "GROUPS", "GroupDefinition", "DimensionalError",
           "leakage_check", "LeakageFinding", "dimension_of"]


class DimensionalError(ValueError):
    """A group was built from quantities whose units do not cancel. The message names the symbol at fault."""


# ── the nondimensional groups ───────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class GroupDefinition:
    """A group as one or more monomials over symbols: ``prod(symbol ** exponent)``.

    ``alternatives`` are the ways of writing the same group (``Re = rho*v*L/mu`` or ``v*L/nu``); the first one whose
    symbols are all present is used, and a group whose inputs are present but dimensionally wrong raises instead of
    falling through.
    """

    name: str
    description: str
    alternatives: tuple[Mapping[str, float], ...]

    def requires(self) -> set[str]:
        return {symbol for alternative in self.alternatives for symbol in alternative}


GROUPS: dict[str, GroupDefinition] = {
    "Re": GroupDefinition(
        "Re", "Reynolds number: inertia over viscous force",
        ({"rho": 1, "v": 1, "L": 1, "mu": -1}, {"v": 1, "L": 1, "nu": -1})),
    "Pr": GroupDefinition(
        "Pr", "Prandtl number: momentum diffusivity over thermal diffusivity",
        ({"mu": 1, "cp": 1, "k": -1}, {"nu": 1, "alpha": -1})),
    "Nu": GroupDefinition(
        "Nu", "Nusselt number: convective over conductive heat transfer at the wall",
        ({"h": 1, "L": 1, "k": -1},)),
    "Bi": GroupDefinition(
        "Bi", "Biot number: internal conduction resistance over external convection resistance",
        ({"h": 1, "L": 1, "k_s": -1},)),
    "Pe": GroupDefinition(
        "Pe", "Peclet number: advection over diffusion",
        ({"v": 1, "L": 1, "alpha": -1}, {"Re": 1, "Pr": 1})),
    "Gr": GroupDefinition(
        "Gr", "Grashof number: buoyancy over viscous force",
        ({"g": 1, "beta": 1, "dT": 1, "L": 3, "nu": -2},)),
    "Ra": GroupDefinition(
        "Ra", "Rayleigh number: buoyant convection",
        ({"g": 1, "beta": 1, "dT": 1, "L": 3, "nu": -1, "alpha": -1}, {"Gr": 1, "Pr": 1})),
    "Ma": GroupDefinition(
        "Ma", "Mach number: flow speed over the speed of sound",
        ({"v": 1, "gamma": -0.5, "R": -0.5, "T": -0.5},)),
}


def dimension_of(unit: str) -> tuple[float, ...]:
    """The base-dimension vector of a unit string, in the order ``(m, kg, s, K, A, mol)``."""
    return tuple(float(x) for x in parse_unit(unit).dim)


def nondimensional(group: str, quantities: Mapping[str, tuple[float, str]], *,
                   assume_dimensionless: Sequence[str] | None = None) -> dict[str, Any]:
    """Evaluate one group from named ``(value, unit)`` inputs and prove it came out dimensionless.

    ``quantities`` are the **declared** values, in whatever unit they were measured in; the conversion to SI happens
    here, from the unit strings, which is the whole point: the caller does not have to remember which of them needed
    it. Only this group's own symbols are converted -- so ``{"Re": 99_800.0}`` is read as the dimensionless group it
    is, which is what lets ``Pe = Re * Pr`` be written from two groups already computed.
    """
    definition = GROUPS.get(group)
    if definition is None:
        raise ValueError(f"unknown group '{group}'; known: {', '.join(sorted(GROUPS))}")
    for alternative in definition.alternatives:
        if all(symbol in quantities for symbol in alternative):
            dimensionless = tuple(assume_dimensionless if assume_dimensionless is not None
                                  else _DIMENSIONLESS_SYMBOLS)
            return _evaluate(definition, alternative, quantities, dimensionless)
    missing = sorted(definition.requires() - set(quantities))
    raise KeyError(
        f"'{group}' needs {sorted(definition.requires())}; the alternatives are "
        f"{[sorted(a) for a in definition.alternatives]}, and this call is missing {missing}")


#: Symbols that carry no unit by construction: the ratio of specific heats and every group this module defines
#: (a Reynolds number in a Peclet number is not converted, it is used).
_DIMENSIONLESS_SYMBOLS: tuple[str, ...] = ("gamma", *GROUPS)


def _evaluate(definition: GroupDefinition, powers: Mapping[str, float],
              quantities: Mapping[str, tuple[float, str]], assume_dimensionless: Sequence[str]) -> dict[str, Any]:
    value = 1.0
    dimension = np.zeros(6)
    steps: list[dict[str, Any]] = []
    for symbol, exponent in powers.items():
        raw, unit = quantities[symbol]
        if symbol in assume_dimensionless:
            dimension_vector = np.zeros(6)
            si_value = float(raw)
        else:
            try:
                parsed = parse_unit(unit)
            except UnitError as exc:
                raise DimensionalError(f"'{symbol}' is given in '{unit}', which is not a unit this library reads: "
                                      f"{exc}") from None
            dimension_vector = np.asarray(parsed.dim, dtype=float)
            si_value = float(parsed.to_si(float(raw)))
        dimension = dimension + exponent * dimension_vector
        value *= si_value ** exponent
        steps.append({"symbol": symbol, "exponent": exponent, "value": float(raw), "unit": unit,
                      "si_value": si_value})
    residual = np.round(dimension - np.asarray(DIMLESS, dtype=float), 9)
    if np.any(np.abs(residual) > 1e-9):
        culprits = [s["symbol"] for s in steps if s["symbol"] not in assume_dimensionless]
        raise DimensionalError(
            f"'{definition.name}' came out with dimensions {tuple(float(x) for x in residual)} instead of none. "
            f"The inputs {culprits} with units {[quantities[c][1] for c in culprits]} do not cancel: "
            f"check which of them is in mm, cP, °C or per-hour rather than SI.")
    return {"group": definition.name, "value": float(value), "dimension": tuple(float(x) for x in residual),
            "description": definition.description, "steps": steps}


# ── the unit-aware feature pipeline ─────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class ColumnSpec:
    """One input column: what it is called, the unit it arrives in, and the transform to apply after SI.

    ``transform`` is ``identity``, ``log`` (natural, for a strictly positive quantity that spans decades), ``log10``,
    ``standardize`` (fitted mean and standard deviation, kept for inference) or ``scale`` with ``scale=`` supplied.
    """

    name: str
    unit: str = ""
    transform: str = "identity"
    scale: float | None = None
    difference: bool = False            # a temperature difference does not take the °C offset


@dataclass
class FeaturePipeline:
    """Convert declared columns to SI, transform them, and keep a record of both.

    The provenance is the deliverable as much as the matrix is: ``pipeline.provenance()`` returns, per column, the
    declared unit, the SI value of one example, the transform and the statistics it fitted. That is what a report
    cites when it says a model was trained on ``mdot`` in ``kg/s``.
    """

    columns: Sequence[ColumnSpec]
    stats_: dict[str, dict[str, float]] = field(default_factory=dict, init=False)
    fitted_: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if not self.columns:
            raise ValueError("a FeaturePipeline needs at least one ColumnSpec")
        names = [c.name for c in self.columns]
        duplicated = {n for n in names if names.count(n) > 1}
        if duplicated:
            raise ValueError(f"duplicated column names: {sorted(duplicated)}")
        for column in self.columns:
            if column.transform not in _TRANSFORMS:
                raise ValueError(f"unknown transform '{column.transform}' on '{column.name}'; known: "
                                 f"{', '.join(sorted(_TRANSFORMS))}")
            if column.transform == "scale" and not column.scale:
                raise ValueError(f"'{column.name}' asks for 'scale' without a scale=")

    # ── the contract scikit-learn users expect ─────────────────────────────────────────────────────────
    def fit(self, X: Any) -> FeaturePipeline:
        matrix = self._matrix_to_si(X)
        self.stats_ = {}
        for position, column in enumerate(self.columns):
            values = matrix[:, position]
            if column.transform == "standardize":
                mean = float(np.mean(values))
                std = float(np.std(values))
                self.stats_[column.name] = {"mean": mean, "std": std if std > 0 else 1.0}
            elif column.transform in ("log", "log10") and np.any(values <= 0):
                raise ValueError(f"'{column.name}' asks for a logarithm and holds values <= 0; use a shift, or "
                                 "leave the transform as identity")
        self.fitted_ = True
        return self

    def transform(self, X: Any) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("FeaturePipeline.transform before fit: the standardisation statistics would be the "
                               "column's own, which is the test set leaking into the training set")
        matrix = self._matrix_to_si(X)
        out = np.empty_like(matrix)
        for position, column in enumerate(self.columns):
            values = matrix[:, position]
            transform = _TRANSFORMS[column.transform]
            out[:, position] = transform(values, column, self.stats_.get(column.name, {}))
        return out

    def fit_transform(self, X: Any) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, matrix: Any) -> np.ndarray:
        """Undo the transforms (not the SI conversion): the model's output in the columns' own units."""
        array = np.asarray(matrix, dtype=np.float64)
        if array.ndim == 1:
            array = array.reshape(-1, 1)
        out = np.empty_like(array)
        for position, column in enumerate(self.columns):
            out[:, position] = _INVERSE[column.transform](array[:, position], column,
                                                         self.stats_.get(column.name, {}))
        return out

    @property
    def feature_names_out(self) -> tuple[str, ...]:
        return tuple(f"{c.name}" + (f"_{c.transform}" if c.transform != "identity" else "") for c in self.columns)

    def provenance(self) -> list[dict[str, Any]]:
        """One entry per column: the unit it was declared in, its SI factor, the transform and the fitted statistics.

        The factor is what makes the record usable: ``kg/h`` -> ``0.000278`` says the column was divided by 3600 on
        the way in, and that is the sentence a reader needs to reproduce the matrix.
        """
        out = []
        for column in self.columns:
            factor, offset, si_name = None, None, "(dimensionless)"
            if column.unit:
                try:
                    unit = parse_unit(column.unit)
                    factor, offset, si_name = unit.factor, unit.offset, unit.symbol
                except UnitError:
                    si_name = f"(unreadable: {column.unit})"
            out.append({"column": column.name, "declared_unit": column.unit or "(none)", "si_unit": si_name,
                        "to_si_factor": factor, "to_si_offset": offset,
                        "transform": column.transform, "fitted": dict(self.stats_.get(column.name, {}))})
        return out

    def _matrix_to_si(self, X: Any) -> np.ndarray:
        matrix = np.asarray(X, dtype=np.float64)
        if matrix.ndim == 1:
            matrix = matrix.reshape(-1, 1)
        if matrix.ndim != 2:
            raise ValueError(f"X must be 2-D; got shape {matrix.shape}")
        if matrix.shape[1] != len(self.columns):
            raise ValueError(f"X has {matrix.shape[1]} columns and the pipeline declares {len(self.columns)}")
        out = np.empty_like(matrix)
        for position, column in enumerate(self.columns):
            if not column.unit:
                out[:, position] = matrix[:, position]
                continue
            unit = parse_unit(column.unit)
            out[:, position] = unit.to_si(matrix[:, position], difference=column.difference)
        return out


def _identity(values: np.ndarray, column: ColumnSpec, stats: Mapping[str, float]) -> np.ndarray:
    return values


def _standardize(values: np.ndarray, column: ColumnSpec, stats: Mapping[str, float]) -> np.ndarray:
    return (values - stats.get("mean", 0.0)) / stats.get("std", 1.0)


def _unstandardize(values: np.ndarray, column: ColumnSpec, stats: Mapping[str, float]) -> np.ndarray:
    return values * stats.get("std", 1.0) + stats.get("mean", 0.0)


def _log(values: np.ndarray, column: ColumnSpec, stats: Mapping[str, float]) -> np.ndarray:
    return np.log(values)


def _exp(values: np.ndarray, column: ColumnSpec, stats: Mapping[str, float]) -> np.ndarray:
    return np.exp(values)


def _log10(values: np.ndarray, column: ColumnSpec, stats: Mapping[str, float]) -> np.ndarray:
    return np.log10(values)


def _pow10(values: np.ndarray, column: ColumnSpec, stats: Mapping[str, float]) -> np.ndarray:
    return 10.0 ** values


def _scale(values: np.ndarray, column: ColumnSpec, stats: Mapping[str, float]) -> np.ndarray:
    return values / float(column.scale or 1.0)


def _unscale(values: np.ndarray, column: ColumnSpec, stats: Mapping[str, float]) -> np.ndarray:
    return values * float(column.scale or 1.0)


_TRANSFORMS: dict[str, Callable[[np.ndarray, ColumnSpec, Mapping[str, float]], np.ndarray]] = {
    "identity": _identity, "standardize": _standardize, "log": _log, "log10": _log10, "scale": _scale,
}
_INVERSE: dict[str, Callable[[np.ndarray, ColumnSpec, Mapping[str, float]], np.ndarray]] = {
    "identity": _identity, "standardize": _unstandardize, "log": _exp, "log10": _pow10, "scale": _unscale,
}


# ── the leak checks ─────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class LeakageFinding:
    kind: str
    severity: str          # "error" (the score is meaningless) or "warning" (it is suspect)
    detail: str


def leakage_check(X: Any, y: Any, *, feature_names: Sequence[str] | None = None,
                  target_names: Sequence[str] | None = None, train_index: Sequence[int] | None = None,
                  time: Sequence[float] | None = None, train_times: Sequence[float] | None = None,
                  correlation_threshold: float = 0.999) -> list[LeakageFinding]:
    """The four ways a table leaks, each reported as a finding rather than raised.

    Pass ``train_index`` to compare the training rows with the rest; pass ``time`` (row timestamps) together with
    ``train_times`` to check that no test window overlaps a training window. Without either, the check still reports
    the structural findings (a target under another name, a deterministic feature, a constant column).
    """
    matrix = np.asarray(X, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    targets = np.asarray(y, dtype=np.float64)
    if targets.ndim == 1:
        targets = targets.reshape(-1, 1)
    features = tuple(feature_names or (f"x{i}" for i in range(matrix.shape[1])))
    labels = tuple(target_names or (f"y{i}" for i in range(targets.shape[1])))
    findings: list[LeakageFinding] = []

    # 1. a column that cannot teach anything, and that a fit will happily use to memorise a row
    for position, name in enumerate(features):
        if np.nanstd(matrix[:, position]) == 0.0:
            findings.append(LeakageFinding(
                "constant_feature", "warning",
                f"'{name}' is constant across the rows: it carries no information and hides the fact"))

    # 2. a feature that is a target, or a deterministic function of one
    for position, name in enumerate(features):
        column = matrix[:, position]
        for target_position, label in enumerate(labels):
            target = targets[:, target_position]
            if column.shape == target.shape and np.allclose(column, target, equal_nan=True):
                findings.append(LeakageFinding(
                    "feature_is_target", "error",
                    f"'{name}' is '{label}' under another name: the model is being asked to copy the answer"))
                continue
            correlation = _pearson(column, target)
            if correlation is not None and abs(correlation) >= correlation_threshold:
                findings.append(LeakageFinding(
                    "deterministic_feature", "error",
                    f"'{name}' is an affine function of '{label}' (|r| = {abs(correlation):.4f}): the held-out "
                    f"score measures arithmetic, not the physics"))

    # 3. the same row in the training half and in the held-out half
    if train_index is not None:
        index = np.asarray(train_index, dtype=int)
        rest = np.setdiff1d(np.arange(matrix.shape[0]), index)
        if rest.size and index.size:
            train_rows = {_row_key(matrix[i]) for i in index}
            duplicated = [int(i) for i in rest if _row_key(matrix[i]) in train_rows]
            if duplicated:
                findings.append(LeakageFinding(
                    "duplicate_across_split", "error",
                    f"{len(duplicated)} held-out row(s) repeat a training row exactly (first: index "
                    f"{duplicated[0]}): a memoriser scores perfectly on them"))

    # 4. time windows that overlap between the halves
    if time is not None and train_times is not None:
        stamps = np.asarray(time, dtype=float)
        train_stamps = np.asarray(train_times, dtype=float)
        if stamps.size and train_stamps.size:
            overlap = (stamps.min() <= train_stamps.max()) and (train_stamps.min() <= stamps.max())
            if overlap:
                findings.append(LeakageFinding(
                    "temporal_overlap", "error",
                    f"the evaluation window [{stamps.min():g}, {stamps.max():g}] overlaps the training window "
                    f"[{train_stamps.min():g}, {train_stamps.max():g}]"))
    return findings


def _row_key(row: np.ndarray) -> bytes:
    return np.round(np.nan_to_num(row, nan=-1e308), 12).tobytes()


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    finite = np.isfinite(a) & np.isfinite(b)
    if finite.sum() < 3:
        return None
    a, b = a[finite], b[finite]
    if np.std(a) == 0.0 or np.std(b) == 0.0:
        return None
    return float(np.corrcoef(a, b)[0, 1])
