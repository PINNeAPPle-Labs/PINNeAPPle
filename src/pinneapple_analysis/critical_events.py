"""Experimental screens for steepening and upper-bound violations.

Use consistent physical units on a fixed 1D grid. Repeat on refined grids
before interpreting a trend. A reciprocal-gradient fit assumes exponent one.
Neither screen proves singularity, uniqueness or safety.
"""
from dataclasses import dataclass
from math import isfinite
from typing import Callable, Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class GradientTrend:
    peak: float
    location: float
    growth: float | None
    r_squared: float | None
    candidate_time: float | None


def gradient_trend(times, x, fields, *, window=5, min_growth=2.0, min_r2=0.98):
    """Fit 1/max|du/dx| vs time on the last window of (time, space) fields.

    The location is the midpoint of the steepest final cell. A candidate
    requires strictly increasing peaks and a zero crossing in the future.
    Thresholds are screening heuristics. No periodic wrap is assumed.
    """
    t, x, u = (np.asarray(a, dtype=float) for a in (times, x, fields))
    if t.ndim != 1 or x.ndim != 1 or x.size < 2 or u.shape != (t.size, x.size):
        raise ValueError("expected vectors and fields shaped (time, space)")
    if not isinstance(window, int) or not 3 <= window <= t.size:
        raise ValueError("window must cover at least three available samples")
    if not isfinite(min_growth) or min_growth <= 1 or not 0 <= min_r2 <= 1:
        raise ValueError("invalid growth or fit threshold")
    if not all(np.isfinite(a).all() for a in (t, x, u)):
        raise ValueError("nonfinite data")
    if np.any(np.diff(t) <= 0) or np.any(np.diff(x) <= 0):
        raise ValueError("coordinates must increase strictly")

    with np.errstate(over="raise", divide="raise", invalid="raise"):
        slopes = np.abs(np.diff(u[-window:], axis=1) / np.diff(x))
        peaks = slopes.max(axis=1)
        i = int(slopes[-1].argmax())
        location = float(x[i] + (x[i + 1] - x[i]) / 2)
        growth = float(peaks[-1] / peaks[0]) if peaks[0] else None
        score = candidate = None
        if growth is not None and growth >= min_growth and np.all(np.diff(peaks) > 0):
            dt = t[-window:] - t[-1]
            y = peaks[0] / peaks
            slope, intercept = np.polyfit(dt, y, 1)
            residual = y - (slope * dt + intercept)
            score = float(1 - residual @ residual / np.sum((y - y.mean()) ** 2))
            if slope < 0 and intercept > 0 and score >= min_r2:
                root = float(t[-1] - intercept / slope)
                if isfinite(root) and root > t[-1]:
                    candidate = root
    return GradientTrend(float(peaks[-1]), location, growth, score, candidate)


@dataclass(frozen=True)
class BoundCheck:
    point: tuple[float, ...]
    predicted: float
    reference: float | None
    status: str


def screen_upper_bound(
    points: Iterable[Sequence[float]],
    predict: Callable[[tuple[float, ...]], float],
    limit: float,
    *,
    reference: Callable[[tuple[float, ...]], float] | None = None,
    budget: int = 1,
) -> list[BoundCheck]:
    """Rank distinct feasible samples and recheck the highest predictions.

    Supply an independent reference solver in the same units. Even predictions
    below the limit are eligible for rechecking. An empty or inconclusive
    search cannot certify the bound. Solver errors propagate to the caller.
    """
    if not isfinite(limit) or not isinstance(budget, int) or budget < 0:
        raise ValueError("expected finite limit and nonnegative integer budget")

    def evaluate(fn, point):
        value = float(fn(point))
        if not isfinite(value):
            raise ValueError("nonfinite solver output")
        return value

    values = {}
    dimension = None
    for sample in points:
        point = tuple(map(float, sample))
        if not point or not all(map(isfinite, point)) or dimension not in (None, len(point)):
            raise ValueError("expected finite points of equal positive dimension")
        dimension = len(point)
        if point not in values:
            values[point] = evaluate(predict, point)

    checks = []
    for rank, point in enumerate(sorted(values, key=values.__getitem__, reverse=True)):
        predicted = values[point]
        observed = None
        status = "candidate" if predicted > limit else "unchecked"
        if reference is not None and rank < budget:
            observed = evaluate(reference, point)
            status = "reference_exceeds" if observed > limit else "reference_within"
        checks.append(BoundCheck(point, predicted, observed, status))
    return checks


@dataclass(frozen=True)
class Crossing:
    left: float
    right: float
    direction: str
    mode: str


def stability_crossings(parameters, jacobians, *, tol=1e-8):
    """Bracket changes of linear stability on one continuous equilibrium branch.

    Supply real Jacobians of a continuous-time ODE, ordered by parameter.
    Neutral samples are included in brackets. Mode describes the unstable
    endpoint only. Neither Hopf nor pitchfork hypotheses are verified.
    """
    p = np.asarray(parameters, dtype=float)
    matrices = np.asarray(jacobians)
    if p.ndim != 1 or p.size < 2 or not np.isfinite(p).all() or np.any(np.diff(p) <= 0):
        raise ValueError("expected increasing finite parameters")
    if (matrices.ndim != 3 or matrices.shape[0] != p.size or
            matrices.shape[1] != matrices.shape[2] or not matrices.shape[1] or
            np.iscomplexobj(matrices) or not np.isfinite(matrices).all()):
        raise ValueError("expected one finite real square Jacobian per parameter")
    if not isfinite(tol) or tol < 0:
        raise ValueError("invalid spectral tolerance")
    spectrum = np.linalg.eigvals(matrices.astype(float))
    if not np.isfinite(spectrum).all():
        raise ValueError("nonfinite spectrum")
    growth = spectrum.real.max(axis=1)
    previous = None
    crossings = []
    for i, value in enumerate(growth):
        if abs(value) <= tol:
            continue
        if previous is not None and (growth[previous] > 0) != (value > 0):
            j = i if value > 0 else previous
            dominant = spectrum[j][spectrum[j].real >= growth[j] - tol]
            oscillates = abs(dominant.imag) > tol
            mode = "oscillatory" if oscillates.all() else "mixed" if oscillates.any() else "real"
            crossings.append(Crossing(float(p[previous]), float(p[i]),
                                      "loss" if value > 0 else "recovery", mode))
        previous = i
    return crossings


@dataclass(frozen=True)
class PeakTrend:
    relative_changes: tuple[float, ...]
    exponent: float | None
    within_tolerance: bool
    trend: str


def stress_peak_trend(mesh_sizes, peaks, *, tolerance):
    """Compare nonnegative stress maxima at the same feature, coarse to fine.

    Fit peak ~ h**(-exponent) for positive peaks. Check the last two
    relative changes against the finer values. Growth can also reflect
    under-resolution, changing geometry or solver error.
    """
    h, s = (np.asarray(v, dtype=float) for v in (mesh_sizes, peaks))
    if (h.ndim != 1 or h.size < 3 or s.shape != h.shape or not np.isfinite(h).all()
            or not np.isfinite(s).all() or np.any(h <= 0) or np.any(np.diff(h) >= 0)
            or np.any(s < 0) or not 0 <= tolerance < 1):
        raise ValueError("expected decreasing positive sizes, nonnegative peaks and 0 <= tolerance < 1")
    delta = abs(np.diff(s))
    changes = delta / np.where(s[1:] > 0, s[1:], np.where(delta > 0, delta, 1))
    exponent = float(-np.polyfit(np.log(h), np.log(s), 1)[0]) if np.all(s > 0) else None
    within = bool(np.all(changes[-2:] <= tolerance))
    trend = "plateau" if within else "growing" if np.all(np.diff(s) > 0) else "unresolved"
    return PeakTrend(tuple(map(float, changes)), exponent, within, trend)
