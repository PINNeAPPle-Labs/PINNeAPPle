"""The uncertainty budget: combined standard uncertainty, coverage factor, expanded uncertainty.

The program asks for GUM-compatible workflows, and the part of GUM that is arithmetic is small enough
to state exactly: a budget of independent contributions combines as the root sum of squares of their
sensitivity-weighted standard uncertainties, and the expanded uncertainty is that combined value times
a coverage factor chosen for the confidence asked for.

What this module refuses to do is the part that is not arithmetic:

- it does not assume independence. :func:`combined` takes the contributions it is given and states in
  its docstring that it is the independent case; a correlated budget needs the covariance terms, and
  :func:`combined` will not silently drop them — a caller with correlations gets a ``ValueError``
  naming the argument to use instead.
- it does not assume normality. The coverage factor comes from the normal distribution when the degrees
  of freedom are large or unknown, and from Student's t when they are small and given, which is the
  GUM's own rule (G.3, G.4) rather than a convenience.
- it does not decide what belongs in the budget. Every contribution carries its source, so a reader can
  see what was left out — the omissions are the usual reason an uncertainty is wrong.

    from pinneapple_analysis.uncertainty.gum import budget, combined, expanded

    b = budget([("resolution", 0.5, 1.0), ("calibration", 1.2, 1.0)])
    b["uc"]                      # the combined standard uncertainty
    expanded(b["uc"], confidence=0.95)["U"]

The numbers are checked against the GUM's own worked example in ``tests/test_uncertainty_budget.py``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

#: Two-sided coverage factors of the normal distribution, for the confidences a report usually quotes.
#: Interpolating between them would invent precision the table does not have, so a confidence that is
#: not here is computed from the quantile instead.
_NORMAL_K = {
    0.6827: 1.0000000000,
    0.90: 1.6448536269,
    0.95: 1.9599639845,
    0.99: 2.5758293035,
    0.9973: 3.0000000000,
}


@dataclass(frozen=True)
class Contribution:
    """One source of uncertainty: what it is, its standard uncertainty, and how strongly it acts."""

    source: str
    standard: float
    sensitivity: float = 1.0
    dof: float | None = None

    @property
    def weighted(self) -> float:
        """``c_i u_i``: the contribution to the combined standard uncertainty."""
        return abs(self.sensitivity) * self.standard

    @property
    def variance(self) -> float:
        return self.weighted ** 2


def _as_contributions(components) -> list[Contribution]:
    out: list[Contribution] = []
    for item in components:
        if isinstance(item, Contribution):
            out.append(item)
        elif isinstance(item, (tuple, list)) and len(item) in (2, 3):
            source, standard = item[0], float(item[1])
            sensitivity = float(item[2]) if len(item) == 3 else 1.0
            out.append(Contribution(str(source), standard, sensitivity))
        else:
            raise TypeError(f"a contribution is a Contribution or (source, u, c); got {item!r}")
    return out


def combined(components, *, correlated: bool = False) -> float:
    """The combined standard uncertainty ``u_c`` of independent contributions.

    ``correlated=True`` is refused rather than approximated: the covariance terms are not in the
    arguments, and a number computed without them would be smaller than the truth, which is the wrong
    direction for an uncertainty to be wrong in.
    """
    if correlated:
        raise ValueError(
            "a correlated budget needs the covariance terms, which this function does not take; "
            "combining the variances alone would understate u_c. Pass the correlations to a Monte "
            "Carlo propagation instead of approximating them away"
        )
    return math.sqrt(sum(item.variance for item in _as_contributions(components)))


def coverage_factor(confidence: float = 0.95, *, dof: float | None = None) -> float:
    """``k`` for a two-sided interval: normal when ``dof`` is None or large, Student's t when small."""
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1); got {confidence}")
    if dof is None or dof >= 30:
        if confidence in _NORMAL_K:
            return _NORMAL_K[confidence]
        # the normal quantile, without scipy: invert the two-sided tail by bisection on erf
        return _normal_quantile(confidence)
    return _student_t_quantile(confidence, dof)


def _normal_quantile(confidence: float) -> float:
    target = 0.5 + confidence / 2.0
    low, high = 0.0, 10.0
    for _ in range(200):
        mid = (low + high) / 2.0
        if 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0))) < target:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def _student_t_quantile(confidence: float, dof: float) -> float:
    """Two-sided Student-t quantile by bisection on the CDF, which needs the incomplete beta."""
    target = 0.5 + confidence / 2.0

    def cdf(t: float) -> float:
        x = dof / (dof + t * t)
        return 1.0 - 0.5 * _regularized_incomplete_beta(dof / 2.0, 0.5, x)

    low, high = 0.0, 100.0
    for _ in range(200):
        mid = (low + high) / 2.0
        if cdf(mid) < target:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """``I_x(a, b)`` by the continued fraction of Numerical Recipes 6.4, to double precision."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                 + a * math.log(x) + b * math.log(1.0 - x))
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(a, b, x) / a
    return 1.0 - front * _beta_continued_fraction(b, a, 1.0 - x) / b


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def expanded(uc: float, *, confidence: float = 0.95, dof: float | None = None) -> dict[str, float]:
    """``U = k u_c`` with the factor and the confidence it was chosen for, so the number travels with its meaning."""
    k = coverage_factor(confidence, dof=dof)
    return {"uc": uc, "k": k, "U": k * uc, "confidence": confidence}


def budget(components, *, confidence: float = 0.95, dof: float | None = None) -> dict:
    """The table a report shows: every source, its weighted contribution, its share, and the totals."""
    items = _as_contributions(components)
    uc = combined(items)
    total_variance = sum(item.variance for item in items)
    rows = []
    for item in items:
        share = 0.0 if total_variance == 0.0 else item.variance / total_variance
        rows.append({
            "source": item.source,
            "standard": item.standard,
            "sensitivity": item.sensitivity,
            "weighted": item.weighted,
            "share": share,
        })
    rows.sort(key=lambda row: row["share"], reverse=True)
    return {"components": rows, "uc": uc, **expanded(uc, confidence=confidence, dof=dof)}
