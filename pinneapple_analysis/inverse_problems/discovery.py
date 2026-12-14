"""Discovering an equation from data, and the two checks a discovered equation has to survive.

A sparse regression over a library of candidate terms will always return *something*: give it enough columns
and it fits the noise, and give it a term whose units cannot possibly add up and it fits that too. The result
looks like physics -- ``du/dt = -1.2 u + 0.03 u^2`` -- which is exactly why it needs two checks before anyone
reads it as one.

**Independent data.** The terms are fitted on a part of the record and the equation is then evaluated on the
part it never saw. ``train_residual`` alone says the regression converged; ``holdout_residual`` says the equation
predicts, and when the second is much larger than the first the discovery is an interpolation and is reported as
such.

**Dimensional consistency.** Every candidate declares the dimensions of the contribution it makes to the
equation -- the term *including* whatever its coefficient carries, which is why ``u`` in metres enters ``du/dt``
in m/s as ``[m s^-1]`` with a rate constant ``1/s`` behind it. A sum is only physically meaningful if every
surviving term has the target's dimensions, so a candidate whose contribution is ``[m^2 s^-1]`` cannot appear in
an equation for ``[m s^-1]``, whatever the regression liked about it. Declaring the dimensions per column rather
than per state is what makes the check non-vacuous: a coefficient on its own has no unit to compare.

Both are reported as measurements, never as an assertion that the discovery is right. A consistent, predictive
equation can still be a coincidence; an inconsistent one cannot be a law.

    >>> import numpy as np
    >>> t = np.linspace(0, 4, 200)
    >>> u = 3.0 * np.exp(-1.2 * t)
    >>> eq = sindy([Term("u", u, {"m": 1, "s": -1})], -1.2 * u, target_dimensions={"m": 1, "s": -1})
    >>> round(float(eq.coefficients[0]), 3)
    -1.2
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["Term", "DiscoveredEquation", "sindy", "pde_find", "dimensional_check", "equation_string"]


@dataclass(frozen=True)
class Term:
    """One candidate on the right-hand side: its values at the samples, and the dimensions it contributes.

    ``dimensions`` are those of the *contribution*, coefficient included: a column of ``u`` in metres that enters
    an equation for ``du/dt`` in m/s is declared ``{"m": 1, "s": -1}``, because the rate constant behind it
    carries the 1/s. Declaring the column's dimension is the only way the check can compare anything -- a fitted
    coefficient is a number and numbers have no unit.
    """

    name: str
    values: np.ndarray
    dimensions: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", np.asarray(self.values, dtype=float).ravel())
        if not self.name:
            raise ValueError("a candidate term without a name cannot appear in an equation")

    def normalised(self) -> tuple[str, str]:
        dims = {k: int(v) for k, v in self.dimensions.items() if int(v) != 0}
        return self.name, " ".join(f"{k}^{v}" for k, v in sorted(dims.items())) or "dimensionless"


def _signature(dims: Mapping[str, int]) -> tuple[tuple[str, int], ...]:
    return tuple(sorted((k, int(v)) for k, v in dims.items() if int(v) != 0))


def dimensional_check(active: Sequence[Term], target_dimensions: Mapping[str, int]) -> list[str]:
    """Every surviving term must have the target's dimensions. Returns the problems, verbatim.

    ``[]`` means the equation is dimensionally consistent -- which is necessary and nowhere near sufficient.
    """
    want = _signature(target_dimensions)
    problems: list[str] = []
    for term in active:
        got = _signature(term.dimensions)
        if got != want:
            _, got_text = term.normalised()
            want_text = " ".join(f"{k}^{v}" for k, v in want) or "dimensionless"
            problems.append(f"the term {term.name!r} has dimensions [{got_text}] while the target has "
                            f"[{want_text}]")
    return problems


def equation_string(coefficients: np.ndarray, names: Sequence[str], *, target: str = "du/dt",
                    precision: int = 4) -> str:
    """``du/dt = -1.2 u + 2 sin(t)`` for the terms that survived, in the order they were given."""
    parts = []
    for c, name in zip(np.asarray(coefficients, dtype=float), names, strict=True):
        if c == 0.0:
            continue
        parts.append(f"{c:+.{precision}g} {name}")
    return f"{target} = " + (" ".join(parts) if parts else "0")


@dataclass
class DiscoveredEquation:
    """What the sparse regression found, and what the two checks measured about it."""

    names: tuple[str, ...]
    coefficients: np.ndarray
    terms: tuple[Term, ...]
    target_dimensions: Mapping[str, int]
    train_residual: float
    holdout_residual: float | None = None
    dimension_problems: list[str] = field(default_factory=list)
    n_train: int = 0
    n_holdout: int = 0
    method: str = "stridge"

    @property
    def active(self) -> list[Term]:
        return [t for t, c in zip(self.terms, self.coefficients, strict=True) if c != 0.0]

    @property
    def dimensionally_consistent(self) -> bool:
        return not self.dimension_problems

    @property
    def generalises(self) -> bool | None:
        """Whether the held-out residual is of the same size as the fitted one; ``None`` when nothing was held out."""
        if self.holdout_residual is None:
            return None
        scale = max(abs(self.train_residual), 1e-300)
        return bool(self.holdout_residual <= 10.0 * scale)

    def equation(self, *, target: str = "du/dt") -> str:
        return equation_string(self.coefficients, self.names, target=target)

    def to_dict(self) -> dict[str, Any]:
        return {"equation": self.equation(), "names": list(self.names),
                "coefficients": [float(c) for c in self.coefficients], "method": self.method,
                "train_residual": self.train_residual, "holdout_residual": self.holdout_residual,
                "n_train": self.n_train, "n_holdout": self.n_holdout,
                "dimensionally_consistent": self.dimensionally_consistent,
                "dimension_problems": list(self.dimension_problems),
                "generalises": self.generalises}


def _fit(terms: Sequence[Term], target: np.ndarray, *, method: str, threshold: float, alpha: float,
         iterations: int) -> tuple[np.ndarray, float]:
    from .missing_term import SINDyIdentifier

    theta = np.column_stack([t.values for t in terms])
    ids = SINDyIdentifier(threshold=threshold, max_iter=iterations, alpha=alpha, method=method)
    result = ids.fit(theta, target, term_names=[t.name for t in terms])
    coefficients = np.asarray(getattr(result, "coefficients", getattr(result, "xi", None)), dtype=float).ravel()
    if coefficients.size != len(terms):  # pragma: no cover - a different result shape would be a bug upstream
        raise RuntimeError(f"the identifier returned {coefficients.size} coefficients for {len(terms)} terms")
    predicted = theta @ coefficients
    residual = float(np.sqrt(np.mean((target - predicted) ** 2)))
    return coefficients, residual


SPLITS = ("chronological", "random")


def _split(n: int, holdout: float, seed: int, split: str) -> tuple[np.ndarray, np.ndarray | None]:
    """Which samples fit and which are held out.

    ``"chronological"`` holds out the last ``holdout`` fraction: for a trajectory the samples are not
    independent, and a random split puts a sample one time step away from its neighbour in the training set,
    which is a leak. ``"random"`` is for a record of unrelated samples.
    """
    if holdout <= 0:
        return np.arange(n), None
    if not 0.0 < holdout < 1.0:
        raise ValueError(f"holdout must be in (0, 1) or 0 for none, got {holdout}")
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    cut = int(round(holdout * n))
    if cut < 1 or n - cut < 2:
        raise ValueError(f"{n} samples cannot be split with holdout={holdout}")
    if split == "chronological":
        return np.arange(n - cut), np.arange(n - cut, n)
    order = np.random.default_rng(seed).permutation(n)
    return np.sort(order[cut:]), np.sort(order[:cut])


def sindy(terms: Sequence[Term], target: Any, *, target_dimensions: Mapping[str, int] | None = None,
          holdout: float = 0.3, seed: int = 0, split: str = "chronological", method: str = "stridge",
          threshold: float = 1e-3, alpha: float = 1e-5, iterations: int = 20) -> DiscoveredEquation:
    """Sparse regression of ``target`` onto ``terms``, with a held-out measurement and a dimensional check.

    Parameters
    ----------
    terms:
        The candidates, each with its values and its dimensions. They must all be sampled at the same instants
        as ``target``.
    target:
        The left-hand side, sampled at the same instants as the terms.
    holdout:
        Fraction held back from the fit and used to measure whether the equation predicts. ``0`` disables it,
        and then ``generalises`` is ``None`` rather than ``True``.
    split:
        ``"chronological"`` (default) holds out the end of the trajectory -- the honest split for a time series,
        where a sample and its neighbour must not sit on opposite sides; ``"random"`` for unrelated samples.
    target_dimensions:
        The dimensions of the left-hand side. Without them the dimensional check cannot run, and it says so
        instead of reporting consistency it did not test.

    Returns
    -------
    DiscoveredEquation
        The coefficients, the two residuals, and the dimensional problems -- which are reported, never repaired.
    """
    values = np.asarray(target, dtype=float).ravel()
    for term in terms:
        if term.values.size != values.size:
            raise ValueError(f"term {term.name!r} has {term.values.size} samples, the target has {values.size}")
    if target_dimensions is None:
        dimensions: Mapping[str, int] = {}
    else:
        dimensions = dict(target_dimensions)
    train, test = _split(values.size, holdout, seed, split)
    x_train = [Term(t.name, t.values[train], t.dimensions) for t in terms]
    coefficients, train_residual = _fit(x_train, values[train], method=method, threshold=threshold,
                                        alpha=alpha, iterations=iterations)
    holdout_residual = None
    if test is not None:
        theta_test = np.column_stack([t.values[test] for t in terms])
        holdout_residual = float(np.sqrt(np.mean((values[test] - theta_test @ coefficients) ** 2)))
    active = [t for t, c in zip(terms, coefficients, strict=True) if c != 0.0]
    problems = dimensional_check(active, dimensions) if dimensions else []
    if target_dimensions is None:
        problems = ["no dimensions were declared for the target, so dimensional consistency was NOT checked"]
    return DiscoveredEquation(names=tuple(t.name for t in terms), coefficients=coefficients, terms=tuple(terms),
                              target_dimensions=dimensions, train_residual=train_residual,
                              holdout_residual=holdout_residual, dimension_problems=list(problems),
                              n_train=int(train.size), n_holdout=int(0 if test is None else test.size),
                              method=method)


def pde_find(state_terms: Sequence[Term], derivatives: Sequence[Term], target: Any, *,
             target_dimensions: Mapping[str, int] | None = None, holdout: float = 0.3, seed: int = 0,
             split: str = "random", method: str = "stridge", threshold: float = 1e-3, alpha: float = 1e-5,
             iterations: int = 20) -> DiscoveredEquation:
    """PDE-FIND: the same sparse regression over states *and* their spatial derivatives.

    The derivatives are supplied, not estimated here: differentiating a noisy field is a modelling choice with a
    filter and a stencil behind it, and a discovery that quietly chose one would be reporting its own
    preprocessing as the equation. Build them with whatever scheme the data deserves and pass them as terms.
    """
    if not derivatives:
        raise ValueError("pde_find needs the spatial derivative terms: they are what separates it from sindy")
    both = list(state_terms) + list(derivatives)
    result = sindy(both, target, target_dimensions=target_dimensions, holdout=holdout, seed=seed, split=split,
                   method=method,
                   threshold=threshold, alpha=alpha, iterations=iterations)
    return result
