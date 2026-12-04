"""Surrogate fabric: fit several model families on one table and choose one family per target.

``pinneapple_tools.benchmark_suite.pipeline.model_selector.select_models`` filters architectures by
what they can consume, and ``pinneapple_neural.trainer.trainer.Trainer`` trains and checkpoints one
model. Neither answers the question an engineer with a table of simulations actually has, target by
target: *which family should carry this output* — polynomial, log-target polynomial, k-NN or a small
network — decided on the same rows, reproducibly, and written down.

This module fits every candidate on one seeded training split, scores every candidate on the same
held-out rows, and stores the comparison, the choice, the reason for it, a conformal prediction
interval with its measured coverage, and the validity envelope:

    >>> import numpy as np, pandas as pd
    >>> from pinneapple_neural.trainer.surrogate_fabric import fit
    >>> rng = np.random.default_rng(0)
    >>> d, v = rng.uniform(20.0, 300.0, 120), rng.uniform(0.5, 5.0, 120)
    >>> df = pd.DataFrame({"d_mm": d, "v_ms": v, "dp_kpa": 0.02 * d * v ** 2})
    >>> bundle = fit(df, ["d_mm", "v_ms"], ["dp_kpa"], seed=7)
    >>> bundle.selections["dp_kpa"].candidate
    'log_polynomial'
    >>> len(bundle.metrics["dp_kpa"])                     # every candidate is reported
    4

The score of a candidate on a target is the combined criterion

    combined = (median MAPE + MAPE) / 2

both terms being a fraction of the true value, so their mean is a fraction too. The median alone
ignores how the worst half of the rows is predicted; adding the mean keeps a family that is good on
the typical row and poor in the tail from winning. A candidate is only selectable when its held-out
R² is at least ``r2_floor``, which is the second guard the issue asks for: R² weights every row by
its squared error, so a family that explains the typical row but not the spread of the target is
rejected even when its combined criterion is the lowest.

Four families ship with no optional dependency (NumPy only): ``polynomial`` (degree-2 ridge),
``log_polynomial`` (the same in log space, for multiplicative responses such as pressure drop),
``knn`` (local interpolation) and ``small_net`` (one hidden layer of fixed random features with a
ridge readout, seeded).

Determinism: one ``seed`` drives the split, the per-candidate seeds and the split of the held-out
rows into calibration and check halves, so two runs with the same seed and the same table give the
same metrics, the same choice and the same predictions.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

__all__ = [
    "Candidate",
    "ConformalInterval",
    "FabricBundle",
    "Selection",
    "TargetMetrics",
    "ValidityEnvelope",
    "default_candidates",
    "fit",
    "register_family",
]

#: Ridge term of every linear readout, relative to the number of rows. It is there for numerical
#: conditioning only (a repeated input column makes the Gram matrix singular), not for shrinkage.
RIDGE = 1e-8

#: A relative error is only a measurement when the value is not zero: held-out values below this
#: fraction of the largest magnitude leave MAPE undefined instead of dividing by ~0.
ZERO_SCALE = 1e-9

#: Query rows per block in the k-NN distance matrix, so a large table does not allocate n*m floats.
_CHUNK = 512


# ---------------------------------------------------------------------------------------------
# estimators: the built-in families, each with a JSON-safe state
# ---------------------------------------------------------------------------------------------


def _matrix(a: Any, what: str) -> np.ndarray:
    out = np.asarray(a, dtype=np.float64)
    if out.ndim != 2:
        raise ValueError(f"{what} must be a 2-D array, got shape {out.shape}")
    if not np.isfinite(out).all():
        raise ValueError(f"{what} has NaN or infinite values; clean them before fitting")
    return out


def _ridge_solve(z: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Least squares with a tiny ridge, solved through an augmented system (never singular)."""
    n, p = z.shape
    aug = np.vstack([z, math.sqrt(RIDGE * max(n, 1)) * np.eye(p)])
    rhs = np.concatenate([t, np.zeros(p, dtype=np.float64)])
    return np.linalg.lstsq(aug, rhs, rcond=None)[0]


class _RidgePolynomial:
    """Degree-``degree`` polynomial in the (standardised) inputs, fitted by ridge least squares.

    ``log_target=True`` fits ``log y`` and predicts ``exp`` of the fit. ``log_inputs=True`` regresses
    on the logarithms of the inputs instead of the inputs themselves, which is what makes a power law
    ``y = C * x1**a * x2**b`` exactly linear — ``log y`` is then an affine function of
    ``(log x1, log x2)`` and the fit reproduces it, together with multiplicative scatter around it.
    """

    family = "ridge_polynomial"

    def __init__(self, degree: int = 2, log_target: bool = False, log_inputs: bool = False) -> None:
        self.degree = int(degree)
        self.log_target = bool(log_target)
        self.log_inputs = bool(log_inputs)
        self.mu = np.zeros(0)
        self.sd = np.ones(0)
        self.coef = np.zeros(0)

    def _transform(self, x: np.ndarray) -> np.ndarray:
        if not self.log_inputs:
            return x
        if np.any(x <= 0.0):
            raise ValueError("log inputs need strictly positive values")
        return np.log(x)

    def _terms(self, x: np.ndarray) -> np.ndarray:
        z = (self._transform(x) - self.mu) / self.sd
        blocks = [np.ones((len(z), 1), dtype=np.float64)]
        for power in range(1, self.degree + 1):
            blocks.append(z**power)
        if self.degree >= 2:
            for i in range(z.shape[1]):
                for j in range(i + 1, z.shape[1]):
                    blocks.append(z[:, [i]] * z[:, [j]])
        return np.hstack(blocks)

    def fit(self, x: np.ndarray, y: np.ndarray) -> _RidgePolynomial:
        x = _matrix(x, "x")
        y = np.asarray(y, dtype=np.float64).ravel()
        if self.log_target and np.any(y <= 0.0):
            raise ValueError("a log target needs strictly positive values")
        transformed = self._transform(x)
        self.mu = transformed.mean(axis=0)
        self.sd = transformed.std(axis=0)
        self.sd[self.sd == 0.0] = 1.0
        terms = self._terms(x)
        if terms.shape[1] > x.shape[0]:
            raise ValueError(
                f"degree-{self.degree} features need at least {terms.shape[1]} rows, "
                f"{x.shape[0]} available"
            )
        self.coef = _ridge_solve(terms, np.log(y) if self.log_target else y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        fit = self._terms(_matrix(x, "x")) @ self.coef
        return np.exp(fit) if self.log_target else fit

    def to_state(self) -> dict[str, Any]:
        return {
            "degree": self.degree,
            "log_target": self.log_target,
            "log_inputs": self.log_inputs,
            "mu": self.mu.tolist(),
            "sd": self.sd.tolist(),
            "coef": self.coef.tolist(),
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> _RidgePolynomial:
        out = cls(int(state["degree"]), bool(state["log_target"]), bool(state["log_inputs"]))
        out.mu = np.asarray(state["mu"], dtype=np.float64)
        out.sd = np.asarray(state["sd"], dtype=np.float64)
        out.coef = np.asarray(state["coef"], dtype=np.float64)
        return out


class _KNN:
    """Mean of the ``k`` nearest training rows in the standardised input space.

    It carries no model of the response, so it interpolates inside the sampled box and goes flat
    outside it, and it keeps its training rows — that is the state it serialises.
    """

    family = "knn"

    def __init__(self, k: int = 5) -> None:
        self.k = int(k)
        self.mu = np.zeros(0)
        self.sd = np.ones(0)
        self.x = np.zeros((0, 0))
        self.y = np.zeros(0)

    def fit(self, x: np.ndarray, y: np.ndarray) -> _KNN:
        x = _matrix(x, "x")
        y = np.asarray(y, dtype=np.float64).ravel()
        self.mu = x.mean(axis=0)
        self.sd = x.std(axis=0)
        self.sd[self.sd == 0.0] = 1.0
        self.x = (x - self.mu) / self.sd
        self.y = y
        self.k = max(1, min(self.k, len(self.y)))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        q = (_matrix(x, "x") - self.mu) / self.sd
        out = np.empty(len(q), dtype=np.float64)
        for start in range(0, len(q), _CHUNK):
            block = q[start : start + _CHUNK]
            dist = ((block[:, None, :] - self.x[None, :, :]) ** 2).sum(axis=-1)
            nearest = np.argsort(dist, axis=1, kind="stable")[:, : self.k]
            out[start : start + len(block)] = self.y[nearest].mean(axis=1)
        return out

    def to_state(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "mu": self.mu.tolist(),
            "sd": self.sd.tolist(),
            "x": self.x.tolist(),
            "y": self.y.tolist(),
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> _KNN:
        out = cls(int(state["k"]))
        out.mu = np.asarray(state["mu"], dtype=np.float64)
        out.sd = np.asarray(state["sd"], dtype=np.float64)
        stored = np.asarray(state["x"], dtype=np.float64)
        out.x = stored.reshape(-1, len(out.mu)) if stored.size else np.zeros((0, len(out.mu)))
        out.y = np.asarray(state["y"], dtype=np.float64)
        return out


class _RandomFeatureNet:
    """One hidden layer of ``n_features`` fixed random tanh units and a ridge readout.

    The input weights and biases are drawn once from ``seed`` and never trained, so the fit is a
    single least-squares solve: no epochs, no learning rate, and the same numbers on every run.
    Weights are ``N(0, 1/sqrt(d))`` for ``d`` inputs and biases ``U(-1, 1)``.
    """

    family = "random_feature_net"

    def __init__(self, n_features: int = 32, seed: int = 0) -> None:
        self.n_features = int(n_features)
        self.seed = int(seed)
        self.mu = np.zeros(0)
        self.sd = np.ones(0)
        self.w = np.zeros((0, 0))
        self.b = np.zeros(0)
        self.coef = np.zeros(0)

    def _hidden(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mu) / self.sd
        return np.hstack([np.ones((len(z), 1), dtype=np.float64), np.tanh(z @ self.w + self.b)])

    def fit(self, x: np.ndarray, y: np.ndarray) -> _RandomFeatureNet:
        x = _matrix(x, "x")
        y = np.asarray(y, dtype=np.float64).ravel()
        self.mu = x.mean(axis=0)
        self.sd = x.std(axis=0)
        self.sd[self.sd == 0.0] = 1.0
        rng = np.random.default_rng(self.seed)
        scale = 1.0 / math.sqrt(max(x.shape[1], 1))
        self.w = rng.normal(0.0, scale, size=(x.shape[1], self.n_features))
        self.b = rng.uniform(-1.0, 1.0, size=self.n_features)
        self.coef = _ridge_solve(self._hidden(x), y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self._hidden(_matrix(x, "x")) @ self.coef

    def to_state(self) -> dict[str, Any]:
        return {
            "n_features": self.n_features,
            "seed": self.seed,
            "mu": self.mu.tolist(),
            "sd": self.sd.tolist(),
            "w": self.w.tolist(),
            "b": self.b.tolist(),
            "coef": self.coef.tolist(),
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> _RandomFeatureNet:
        out = cls(int(state["n_features"]), int(state["seed"]))
        out.mu = np.asarray(state["mu"], dtype=np.float64)
        out.sd = np.asarray(state["sd"], dtype=np.float64)
        out.w = np.asarray(state["w"], dtype=np.float64).reshape(len(out.mu), out.n_features)
        out.b = np.asarray(state["b"], dtype=np.float64)
        out.coef = np.asarray(state["coef"], dtype=np.float64)
        return out


#: Family name -> class, used to rebuild a fitted model from ``FabricBundle.to_dict()``. An
#: estimator must offer ``fit(x, y)``, ``predict(x)``, ``to_state()`` and a ``from_state(state)``
#: classmethod to be reloadable.
_FAMILIES: dict[str, type] = {}


def register_family(name: str, cls: type) -> None:
    """Make a fitted estimator of class ``cls`` reloadable from a bundle dict under ``name``.

    Parameters
    ----------
    name : str
        Key written into the bundle next to the estimator's state.
    cls : type
        Class with ``fit(x, y)``, ``predict(x)``, ``to_state()`` and a ``from_state(state)``
        classmethod.

    Examples
    --------
    >>> register_family("my_model", MyModel)      # doctest: +SKIP
    """
    _FAMILIES[str(name)] = cls


register_family("ridge_polynomial", _RidgePolynomial)
register_family("knn", _KNN)
register_family("random_feature_net", _RandomFeatureNet)


# ---------------------------------------------------------------------------------------------
# candidates
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Candidate:
    """One model family offered to :func:`fit`, with the constraints under which it may be used.

    Parameters
    ----------
    name : str
        Key of this candidate in the bundle's metrics and selections.
    build : Callable[[int], Any]
        Called as ``build(seed)`` once per target; returns an unfit estimator with ``fit(x, y)``,
        ``predict(x)``, ``to_state()`` and ``from_state(state)``. The seed is derived from the
        ``seed`` given to :func:`fit`, so a rebuild repeats the run.
    min_rows : int, default 12
        Fewest training rows this family is allowed on. Below it the candidate is recorded as
        skipped with that reason instead of being fitted.
    requires_positive_target : bool, default False
        Set for a family that cannot see a zero or a negative value (a log target). A target with
        such training rows skips the candidate.
    requires_positive_inputs : bool, default False
        Set for a family that reads the logarithms of the inputs. An input column with a value at or
        below zero skips the candidate for every target.
    notes : str, default ""
        One line on when the family is the right choice, kept next to the definition so the
        catalogue documents itself.
    """

    name: str
    build: Callable[[int], Any]
    min_rows: int = 12
    requires_positive_target: bool = False
    requires_positive_inputs: bool = False
    notes: str = ""


def default_candidates() -> list[Candidate]:
    """The four families that ship without an optional dependency, in the order they are scored.

    Examples
    --------
    >>> [candidate.name for candidate in default_candidates()]
    ['polynomial', 'log_polynomial', 'knn', 'small_net']
    """
    return [
        Candidate(
            name="polynomial",
            build=lambda seed: _RidgePolynomial(degree=2),
            min_rows=12,
            notes="degree-2 ridge: smooth responses, any sign, quadratic extrapolation",
        ),
        Candidate(
            name="log_polynomial",
            build=lambda seed: _RidgePolynomial(degree=2, log_target=True, log_inputs=True),
            min_rows=12,
            requires_positive_target=True,
            requires_positive_inputs=True,
            notes="degree-2 ridge of log(y) on log(inputs): power laws and multiplicative scatter",
        ),
        Candidate(
            name="knn",
            build=lambda seed: _KNN(k=5),
            min_rows=12,
            notes="mean of the 5 nearest rows: local structure, flat outside the sampled box",
        ),
        Candidate(
            name="small_net",
            build=lambda seed: _RandomFeatureNet(n_features=32, seed=seed),
            min_rows=32,
            notes="32 fixed random tanh features + ridge readout: mild curvature, seeded",
        ),
    ]


# ---------------------------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TargetMetrics:
    """How one candidate scored on one target, on the held-out rows.

    Attributes
    ----------
    candidate : str
        Candidate name.
    status : str
        ``"ok"``, ``"skipped"`` (a use constraint from :class:`Candidate`) or ``"failed"`` (the
        estimator raised while fitting or predicting).
    reason : str
        Why it was skipped or failed; empty when ``status`` is ``"ok"``.
    mape_median, mape : float or None
        Median and mean of ``|error| / |value|`` on the held-out rows, as a fraction. ``None`` when
        a held-out value is within ``ZERO_SCALE`` of the largest magnitude, where the ratio has no
        scale to divide by.
    rmse : float or None
        Root mean squared error, in the units of the target.
    r2 : float or None
        ``1 - SS_res / SS_tot`` about the mean of the held-out target; ``None`` for a constant
        held-out target, where the ratio is undefined.
    combined : float or None
        ``(mape_median + mape) / 2``; ``None`` when either term is.
    eligible : bool
        Whether ``status == "ok"``, ``combined`` and ``r2`` are defined and ``r2 >= r2_floor``.
    """

    candidate: str
    status: str
    mape_median: float | None = None
    mape: float | None = None
    rmse: float | None = None
    r2: float | None = None
    combined: float | None = None
    eligible: bool = False
    reason: str = ""


@dataclass(frozen=True)
class Selection:
    """The candidate chosen for one target and why.

    Attributes
    ----------
    target : str
        Column the choice is for.
    candidate : str
        Chosen candidate name.
    floor_met : bool
        Whether the chosen candidate reached the R² floor. ``False`` means no candidate did: the
        highest-R² one is reported and flagged, and its predictions are not qualified for use.
    reason : str
        The decision in one sentence, with the numbers behind it.
    metrics : TargetMetrics
        The chosen candidate's row, repeated here so the decision reads on its own.
    """

    target: str
    candidate: str
    floor_met: bool
    reason: str
    metrics: TargetMetrics


@dataclass(frozen=True)
class ConformalInterval:
    """Split-conformal prediction interval of the selected model, and what it actually covered.

    The radius is the ``ceil((n + 1)(1 - alpha))``-th smallest absolute held-out residual of the
    selected model over ``n`` calibration rows (split conformal; Vovk, Gammerman & Shafer,
    *Algorithmic Learning in a Random World*, 2005). Under exchangeability of the calibration rows
    and the new row, ``P(|y - y_hat| <= radius) >= 1 - alpha``. The coverage below is measured on the
    check rows, which no radius was computed from, so it is an out-of-sample measurement and not
    ``1 - alpha`` by construction.

    Attributes
    ----------
    alpha : float
        Tail mass allowed outside the interval.
    nominal : float
        ``1 - alpha``.
    radius : float or None
        Half-width, in the units of the target; ``None`` when too few calibration rows make a
        finite quantile impossible.
    coverage : float or None
        Fraction of the check rows with ``|y - y_hat| <= radius``.
    n_calibration, n_check : int
        Held-out rows in each half.
    status : str
        ``"ok"`` or ``"skipped"``.
    reason : str
        Why it was skipped; empty otherwise.
    """

    alpha: float
    nominal: float
    radius: float | None = None
    coverage: float | None = None
    n_calibration: int = 0
    n_check: int = 0
    status: str = "ok"
    reason: str = ""


@dataclass(frozen=True)
class ValidityEnvelope:
    """The input box the selected model was fitted in; predictions outside it are extrapolation.

    Attributes
    ----------
    bounds : dict[str, tuple[float, float]]
        ``input -> (minimum, maximum)`` over the rows the model was fitted on.
    """

    bounds: dict[str, tuple[float, float]]

    def contains(self, df: Any) -> np.ndarray:
        """Boolean mask, one entry per row of ``df``, true where the row is inside every bound."""
        inside = np.ones(len(df), dtype=bool)
        for column, (low, high) in self.bounds.items():
            values = np.asarray(df[column], dtype=np.float64).ravel()
            inside &= (values >= low) & (values <= high)
        return inside


# ---------------------------------------------------------------------------------------------
# the comparison
# ---------------------------------------------------------------------------------------------


def _column_matrix(df: Any, columns: Sequence[str], what: str) -> np.ndarray:
    """Columns of a pandas DataFrame (or a mapping of name -> sequence) stacked into (n, k)."""
    available = getattr(df, "columns", None)
    if available is None and not isinstance(df, Mapping):
        raise TypeError(f"df must be a pandas DataFrame or a mapping of columns, got {type(df)}")
    keys = list(available) if available is not None else list(df)
    missing = [column for column in columns if column not in keys]
    if missing:
        raise KeyError(f"columns not in the table: {missing}")
    blocks = []
    for column in columns:
        values = np.asarray(df[column], dtype=np.float64).ravel()
        if values.ndim != 1:
            raise ValueError(f"column {column!r} is not one-dimensional")
        blocks.append(values)
    if len({len(block) for block in blocks}) > 1:
        raise ValueError(f"the columns {list(columns)} have different lengths")
    out = np.column_stack(blocks) if blocks else np.zeros((0, 0))
    if not np.isfinite(out).all():
        raise ValueError(f"{what} columns {list(columns)} have NaN or infinite values")
    return out


def _relative_errors(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float | None, float | None]:
    """``(mean, median)`` of ``|error| / |value|``, or ``(None, None)`` where the ratio has no scale.

    The ratio is defined for a target bounded away from zero. A held-out value that is zero — or
    within ``ZERO_SCALE`` of the largest magnitude in the sample — would divide by ~0, so no MAPE is
    reported for that target rather than a number that is an artefact of the division.
    """
    magnitude = float(np.abs(y_true).max()) if len(y_true) else 0.0
    if magnitude <= 0.0 or float(np.abs(y_true).min()) <= ZERO_SCALE * magnitude:
        return None, None
    rows = np.abs(y_pred - y_true) / np.abs(y_true)
    return float(rows.mean()), float(np.median(rows))


def _score(
    candidate: Candidate,
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_check: np.ndarray,
    y_check: np.ndarray,
    seed: int,
    blocked: str = "",
) -> tuple[TargetMetrics, Any]:
    """Fit one candidate on the training rows, score it on the held-out rows, keep the model."""
    if blocked:
        return TargetMetrics(candidate=candidate.name, status="skipped", reason=blocked), None
    if len(y_fit) < candidate.min_rows:
        return TargetMetrics(
            candidate=candidate.name,
            status="skipped",
            reason=f"needs at least {candidate.min_rows} training rows, {len(y_fit)} available",
        ), None
    if candidate.requires_positive_target and np.any(y_fit <= 0.0):
        count = int(np.sum(y_fit <= 0.0))
        return TargetMetrics(
            candidate=candidate.name,
            status="skipped",
            reason=f"needs a strictly positive target, {count} training row(s) are <= 0",
        ), None
    try:
        model = candidate.build(int(seed))
        model.fit(x_fit, y_fit)
        predicted = np.asarray(model.predict(x_check), dtype=np.float64).ravel()
        if predicted.shape != y_check.shape or not np.isfinite(predicted).all():
            raise ValueError("predict() returned a wrong shape or non-finite values")
    except Exception as exc:  # noqa: BLE001 - a family that cannot fit is recorded, not fatal
        return TargetMetrics(
            candidate=candidate.name, status="failed", reason=f"{type(exc).__name__}: {exc}"
        ), None
    errors = predicted - y_check
    rmse = float(np.sqrt(np.mean(errors**2)))
    mape, mape_median = _relative_errors(y_check, predicted)
    spread = float(np.sum((y_check - y_check.mean()) ** 2))
    r2 = None if spread <= 0.0 else float(1.0 - float(np.sum(errors**2)) / spread)
    combined = None if mape is None or mape_median is None else 0.5 * (mape + mape_median)
    return TargetMetrics(
        candidate=candidate.name,
        status="ok",
        mape_median=mape_median,
        mape=mape,
        rmse=rmse,
        r2=r2,
        combined=combined,
    ), (model, predicted)


def _fmt(value: float | None, digits: int = 4) -> str:
    return "undefined" if value is None else f"{value:.{digits}f}"


def _choose(target: str, rows: Sequence[TargetMetrics], r2_floor: float) -> Selection:
    """Selection rule: lowest combined criterion among the candidates that reach the R² floor.

    Ties break on the higher R², then on the candidate name, so the choice never depends on the
    order the candidates were offered. When nothing reaches the floor, the highest R² is reported
    and flagged: the bundle still says which family to look at, but not that it is fit to use.
    """
    passing = [row for row in rows if row.eligible]
    if passing:
        winner = min(passing, key=lambda row: (row.combined, -(row.r2 or 0.0), row.candidate))
        reason = (
            f"lowest combined criterion {winner.combined:.4f} = mean(median MAPE "
            f"{winner.mape_median:.4f}, MAPE {winner.mape:.4f}) with R2 {winner.r2:.4f} "
            f">= floor {r2_floor:.3f}"
        )
        return Selection(target, winner.candidate, True, reason, winner)
    measured = [row for row in rows if row.status == "ok" and row.r2 is not None]
    if measured:
        best = max(
            measured,
            key=lambda row: (
                row.r2,
                -(row.combined if row.combined is not None else math.inf),
                row.candidate,
            ),
        )
        reason = (
            f"no candidate reached the R2 floor {r2_floor:.3f}; the highest R2 "
            f"({best.r2:.4f}, {best.candidate}) is reported and flagged unqualified"
        )
        return Selection(target, best.candidate, False, reason, best)
    fitted = [row for row in rows if row.status == "ok"]
    if fitted:
        best = min(fitted, key=lambda row: (row.rmse or math.inf, row.candidate))
        reason = (
            "the combined criterion and R2 are undefined for this target (MAPE needs values "
            "bounded away from zero, R2 needs a held-out spread); the lowest RMSE is reported and "
            "flagged"
        )
        return Selection(target, best.candidate, False, reason, best)
    raise RuntimeError(
        f"no candidate could be fitted for target {target!r}: "
        + "; ".join(f"{row.candidate}: {row.reason}" for row in rows)
    )


def _conformal(
    y_check: np.ndarray, predicted: np.ndarray, alpha: float,
    calibration_rows: np.ndarray, measured_rows: np.ndarray,
) -> ConformalInterval:
    """Split-conformal radius from the calibration rows, coverage measured on the check rows."""
    n_calibration, n_check = len(calibration_rows), len(measured_rows)
    residual = np.abs(y_check - predicted)
    rank = math.ceil((n_calibration + 1) * (1.0 - alpha))
    if rank > n_calibration:
        return ConformalInterval(
            alpha=alpha,
            nominal=1.0 - alpha,
            n_calibration=n_calibration,
            n_check=n_check,
            status="skipped",
            reason=(
                "a finite quantile needs at least ceil((1-alpha)/alpha) = "
                f"{math.ceil((1.0 - alpha) / alpha)} calibration rows, {n_calibration} available"
            ),
        )
    radius = float(np.sort(residual[calibration_rows])[rank - 1])
    coverage = float(np.mean(residual[measured_rows] <= radius))
    return ConformalInterval(
        alpha=alpha,
        nominal=1.0 - alpha,
        radius=radius,
        coverage=coverage,
        n_calibration=n_calibration,
        n_check=n_check,
    )


@dataclass
class FabricBundle:
    """Every candidate scored per target, the choice per target, and the fitted chosen models.

    The bundle reloads from :meth:`to_dict` with no access to the training table: the chosen
    model's state, the interval radius and the envelope are all inside it, so :meth:`predict` and
    :meth:`predict_interval` give the same numbers after a JSON round trip.

    Attributes
    ----------
    inputs, targets : tuple of str
        Column names the models read and predict.
    seed : int
        Seed that produced the split, the per-candidate seeds and the calibration split.
    holdout_fraction : float
        Fraction of the rows kept out of every fit.
    alpha : float
        Tail mass of the conformal interval.
    r2_floor : float
        Smallest held-out R² a selectable candidate may have.
    train_index, holdout_index : tuple of int
        Row positions of the two splits, disjoint by construction.
    metrics : dict[str, tuple[TargetMetrics, ...]]
        Every candidate's score per target, the selected one first. Skipped and failed candidates
        stay in the list with their reason.
    selections : dict[str, Selection]
        The choice per target and the sentence behind it.
    conformal : dict[str, ConformalInterval]
        Interval of the selected model per target and its measured coverage.
    envelopes : dict[str, ValidityEnvelope]
        Input box of the selected model per target.
    models : dict[str, Any]
        Fitted chosen model per target, ready for prediction.
    candidates : tuple[str, ...]
        Candidate names that were offered, in the order they were scored.
    refit_on_all : bool
        Whether the stored models were refitted on every row after selection.
    """

    inputs: tuple[str, ...]
    targets: tuple[str, ...]
    seed: int
    holdout_fraction: float
    alpha: float
    r2_floor: float
    train_index: tuple[int, ...]
    holdout_index: tuple[int, ...]
    metrics: dict[str, tuple[TargetMetrics, ...]] = field(default_factory=dict)
    selections: dict[str, Selection] = field(default_factory=dict)
    conformal: dict[str, ConformalInterval] = field(default_factory=dict)
    envelopes: dict[str, ValidityEnvelope] = field(default_factory=dict)
    models: dict[str, Any] = field(default_factory=dict)
    candidates: tuple[str, ...] = ()
    refit_on_all: bool = False

    # -- prediction --------------------------------------------------------------------------

    def predict(self, df: Any) -> dict[str, np.ndarray]:
        """Predictions of the selected model for every target, in the units of the table."""
        x = _column_matrix(df, self.inputs, "input")
        return {
            target: np.asarray(self.models[target].predict(x), dtype=np.float64)
            for target in self.targets
        }

    def predict_interval(self, df: Any) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """``target -> (lower, upper)`` from the conformal radius, in the units of the target.

        Raises
        ------
        ValueError
            When the interval of that target could not be calibrated (see
            :attr:`ConformalInterval.reason`).
        """
        predicted = self.predict(df)
        out = {}
        for target in self.targets:
            interval = self.conformal[target]
            if interval.status != "ok" or interval.radius is None:
                raise ValueError(f"no conformal interval for {target!r}: {interval.reason}")
            out[target] = (
                predicted[target] - interval.radius,
                predicted[target] + interval.radius,
            )
        return out

    # -- serialisation -----------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict of the whole decision, including the fitted models' state."""
        models: dict[str, Any] = {}
        for target, model in self.models.items():
            family = getattr(model, "family", None)
            if family not in _FAMILIES or _FAMILIES[family] is not type(model):
                raise ValueError(
                    f"the fitted model of target {target!r} ({type(model).__name__}) is not "
                    "registered, so the bundle cannot be rebuilt; call "
                    "register_family(<name>, <class>, <family>) before fit()"
                )
            models[target] = {"family": family, "state": model.to_state()}
        return {
            "version": 1,
            "inputs": list(self.inputs),
            "targets": list(self.targets),
            "seed": self.seed,
            "holdout_fraction": self.holdout_fraction,
            "alpha": self.alpha,
            "r2_floor": self.r2_floor,
            "refit_on_all": self.refit_on_all,
            "candidates": list(self.candidates),
            "train_index": list(self.train_index),
            "holdout_index": list(self.holdout_index),
            "metrics": {
                target: [vars(row) for row in rows] for target, rows in self.metrics.items()
            },
            "selections": {
                target: {
                    "target": sel.target,
                    "candidate": sel.candidate,
                    "floor_met": sel.floor_met,
                    "reason": sel.reason,
                    "metrics": vars(sel.metrics),
                }
                for target, sel in self.selections.items()
            },
            "conformal": {target: vars(cov) for target, cov in self.conformal.items()},
            "envelopes": {
                target: {
                    "bounds": {name: list(bound) for name, bound in env.bounds.items()},
                }
                for target, env in self.envelopes.items()
            },
            "models": models,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> FabricBundle:
        """Rebuild a bundle written by :meth:`to_dict`; no training table is read."""
        if payload.get("version") != 1:
            raise ValueError(
                f"unknown bundle version {payload.get('version')!r}, this reader takes 1"
            )
        models: dict[str, Any] = {}
        for target, entry in payload["models"].items():
            family = entry["family"]
            if family not in _FAMILIES:
                raise ValueError(
                    f"family {family!r} of target {target!r} is not registered in this process; "
                    "call register_family(<name>, <class>) before from_dict()"
                )
            models[target] = _FAMILIES[family].from_state(entry["state"])
        metrics = {
            target: tuple(TargetMetrics(**row) for row in rows)
            for target, rows in payload["metrics"].items()
        }
        selections = {
            target: Selection(
                target=sel["target"],
                candidate=sel["candidate"],
                floor_met=bool(sel["floor_met"]),
                reason=sel["reason"],
                metrics=TargetMetrics(**sel["metrics"]),
            )
            for target, sel in payload["selections"].items()
        }
        conformal = {
            target: ConformalInterval(**entry) for target, entry in payload["conformal"].items()
        }
        envelopes = {
            target: ValidityEnvelope(
                bounds={name: (float(lo), float(hi)) for name, (lo, hi) in entry["bounds"].items()}
            )
            for target, entry in payload["envelopes"].items()
        }
        return cls(
            inputs=tuple(payload["inputs"]),
            targets=tuple(payload["targets"]),
            seed=int(payload["seed"]),
            holdout_fraction=float(payload["holdout_fraction"]),
            alpha=float(payload["alpha"]),
            r2_floor=float(payload["r2_floor"]),
            train_index=tuple(int(i) for i in payload["train_index"]),
            holdout_index=tuple(int(i) for i in payload["holdout_index"]),
            metrics=metrics,
            selections=selections,
            conformal=conformal,
            envelopes=envelopes,
            models=models,
            candidates=tuple(payload["candidates"]),
            refit_on_all=bool(payload.get("refit_on_all", False)),
        )

    def save(self, path: str | os.PathLike[str]) -> str:
        """Write the bundle as JSON (no NaN, no infinity) and return the path written."""
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, allow_nan=False)
        return str(path)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> FabricBundle:
        """Read a bundle written by :meth:`save`."""
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))


def fit(
    df: Any,
    inputs: Sequence[str],
    targets: Sequence[str],
    candidates: Sequence[Candidate] | None = None,
    *,
    seed: int = 42,
    holdout: float = 0.25,
    alpha: float = 0.1,
    r2_floor: float = 0.9,
    calibration_fraction: float = 0.5,
    refit_on_all: bool = False,
) -> FabricBundle:
    """Score every candidate on every target on one held-out split and choose one per target.

    Parameters
    ----------
    df : pandas.DataFrame or mapping of str -> sequence
        The table of simulations: one row per run, one column per variable. Extra columns are
        ignored; the used columns are read as floats and must be finite (clean them first).
    inputs : sequence of str
        Feature columns every candidate reads.
    targets : sequence of str
        Columns to predict, each decided separately. A target may not be an input.
    candidates : sequence of Candidate, optional
        Families to compare; defaults to :func:`default_candidates`.
    seed : int, default 42
        Drives the split, the per-candidate seeds and the calibration split.
    holdout : float, default 0.25
        Fraction of the rows kept out of every fit. At least 4 held-out rows and 8 training rows are
        required. A larger holdout costs fitting rows and buys a tighter conformal radius, which
        comes from ``round(holdout * calibration_fraction * n)`` rows.
    alpha : float, default 0.1
        Tail mass of the conformal interval, whose nominal coverage is ``1 - alpha``.
    r2_floor : float, default 0.9
        Smallest held-out R² a candidate may have and still be selected.
    calibration_fraction : float, default 0.5
        Part of the held-out rows used to compute the conformal radius; the rest measure its
        coverage, so the reported coverage is out of sample.
    refit_on_all : bool, default False
        Refit each chosen family on every row after selection. Left ``False`` so the stored model
        is exactly the one the metrics and the radius describe; with ``True`` the radius comes from
        the smaller fit and is therefore no longer the radius of the model being served.

    Returns
    -------
    FabricBundle
        Metrics of every candidate per target, the selection and its reason, the conformal interval
        with its measured coverage, the validity envelope and the fitted models.

    Raises
    ------
    KeyError
        A column of ``inputs`` or ``targets`` is not in ``df``.
    ValueError
        A used column has NaN or infinite values, the table is too small for the requested split, or
        a bound of ``fit`` was passed a value outside its range.
    RuntimeError
        No candidate could be fitted for a target; the message lists each candidate's reason.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> from pinneapple_neural.trainer.surrogate_fabric import fit
    >>> rng = np.random.default_rng(1)
    >>> r, v = rng.uniform(10.0, 60.0, 160), rng.uniform(0.5, 3.0, 160)
    >>> df = pd.DataFrame({"r_mm": r, "v_ms": v, "dp_kpa": 0.05 * r * v ** 2})
    >>> bundle = fit(df, ["r_mm", "v_ms"], ["dp_kpa"], seed=3)
    >>> bundle.selections["dp_kpa"].floor_met
    True
    >>> bundle.selections["dp_kpa"].candidate
    'log_polynomial'
    """
    input_names = tuple(str(name) for name in inputs)
    target_names = tuple(str(name) for name in targets)
    if not input_names:
        raise ValueError("inputs must name at least one column")
    if not target_names:
        raise ValueError("targets must name at least one column")
    if len(set(input_names)) != len(input_names) or len(set(target_names)) != len(target_names):
        raise ValueError("inputs and targets must not repeat a column")
    shared = sorted(set(input_names) & set(target_names))
    if shared:
        raise ValueError(f"a column cannot be both an input and a target: {shared}")
    if not 0.0 < holdout < 1.0:
        raise ValueError(f"holdout must be in (0, 1), got {holdout}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if not 0.0 < calibration_fraction < 1.0:
        raise ValueError(f"calibration_fraction must be in (0, 1), got {calibration_fraction}")
    if not -1.0 < r2_floor <= 1.0:
        raise ValueError(f"r2_floor must be in (-1, 1], got {r2_floor}")

    x_all = _column_matrix(df, input_names, "input")
    y_all = _column_matrix(df, target_names, "target")
    n_rows = len(x_all)
    n_holdout = int(round(holdout * n_rows))
    n_train = n_rows - n_holdout
    if n_holdout < 4 or n_train < 8:
        raise ValueError(
            f"a holdout of {n_holdout} and {n_train} training rows is too small: the table needs "
            "at least 8 training and 4 held-out rows at this holdout fraction"
        )

    offered = list(candidates) if candidates is not None else default_candidates()
    if not offered:
        raise ValueError("candidates must offer at least one family")
    offered_names = [candidate.name for candidate in offered]
    if len(set(offered_names)) != len(offered_names):
        raise ValueError(f"candidate names must be unique, got {offered_names}")

    split_seq, calibration_seq, candidate_seq = np.random.SeedSequence(seed).spawn(3)
    order = np.random.default_rng(split_seq).permutation(n_rows)
    holdout_index = tuple(int(i) for i in order[:n_holdout])
    train_index = tuple(int(i) for i in order[n_holdout:])
    candidate_seeds = np.random.default_rng(candidate_seq).integers(
        0, 2**31 - 1, size=(len(target_names), len(offered))
    )

    x_fit, y_fit = x_all[list(train_index)], y_all[list(train_index)]
    x_check, y_check = x_all[list(holdout_index)], y_all[list(holdout_index)]

    # The use constraints that depend only on the table are settled once, for every target: a
    # family that reads log inputs cannot be used at all when an input column reaches zero.
    blocked: dict[str, str] = {}
    for candidate in offered:
        if candidate.requires_positive_inputs:
            offending = [
                name for k, name in enumerate(input_names) if bool(np.any(x_all[:, k] <= 0.0))
            ]
            if offending:
                blocked[candidate.name] = (
                    f"needs strictly positive inputs, {offending} reach zero or below"
                )

    metrics: dict[str, tuple[TargetMetrics, ...]] = {}
    selections: dict[str, Selection] = {}
    conformal: dict[str, ConformalInterval] = {}
    envelopes: dict[str, ValidityEnvelope] = {}
    models: dict[str, Any] = {}

    for t_index, target in enumerate(target_names):
        rows: list[TargetMetrics] = []
        fitted: dict[str, Any] = {}
        predicted_holdout: dict[str, np.ndarray] = {}
        for c_index, candidate in enumerate(offered):
            scored, kept = _score(
                candidate,
                x_fit,
                y_fit[:, t_index],
                x_check,
                y_check[:, t_index],
                int(candidate_seeds[t_index, c_index]),
                blocked.get(candidate.name, ""),
            )
            rows.append(scored)
            if kept is not None:
                fitted[candidate.name], predicted_holdout[candidate.name] = kept
        rows.sort(
            key=lambda row: (
                row.combined is None,
                row.combined if row.combined is not None else 0.0,
                -(row.r2 if row.r2 is not None else -math.inf),
                row.candidate,
            )
        )
        rows = [
            replace(
                row,
                eligible=(
                    row.status == "ok"
                    and row.combined is not None
                    and row.r2 is not None
                    and row.r2 >= r2_floor
                ),
            )
            for row in rows
        ]
        choice = _choose(target, rows, r2_floor)

        halves = np.random.default_rng(
            [int(calibration_seq.entropy), t_index]
        ).permutation(n_holdout)
        n_calibration = min(max(1, int(round(calibration_fraction * n_holdout))), n_holdout - 1)
        conformal[target] = _conformal(
            y_check[:, t_index],
            predicted_holdout[choice.candidate],
            alpha,
            halves[:n_calibration],
            halves[n_calibration:],
        )

        if refit_on_all:
            seed = int(candidate_seeds[t_index, offered_names.index(choice.candidate)])
            model = next(c for c in offered if c.name == choice.candidate).build(seed)
            model.fit(x_all, y_all[:, t_index])
            rows_used = np.arange(n_rows)
        else:
            model = fitted[choice.candidate]
            rows_used = np.asarray(train_index)
        models[target] = model
        envelopes[target] = ValidityEnvelope(
            bounds={
                name: (float(x_all[rows_used, k].min()), float(x_all[rows_used, k].max()))
                for k, name in enumerate(input_names)
            }
        )
        metrics[target] = tuple(rows)
        selections[target] = choice

    return FabricBundle(
        inputs=input_names,
        targets=target_names,
        seed=int(seed),
        holdout_fraction=float(holdout),
        alpha=float(alpha),
        r2_floor=float(r2_floor),
        train_index=train_index,
        holdout_index=holdout_index,
        metrics=metrics,
        selections=selections,
        conformal=conformal,
        envelopes=envelopes,
        models=models,
        candidates=tuple(offered_names),
        refit_on_all=bool(refit_on_all),
    )
