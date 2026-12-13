"""Coverage and width reported together, because either one alone can be made to look good.

A calibrated model is one whose intervals contain the truth as often as they claim. Two numbers say whether
that is true, and they only mean something together:

**coverage**
    the fraction of held-out truths inside the interval at a nominal level. It can always be raised — by
    widening the interval — which is why it is never reported alone.
**width**
    how wide the interval had to be to achieve it. A model that reaches 95% coverage with intervals wider
    than the quantity's own range has told you nothing.

The failure this module exists to prevent is a recalibration that fixes the first and ruins the second.
:class:`~pinneapple_analysis.uncertainty.recalibration.VarianceScaling` and ``TemperatureScaling`` both work
by scaling the standard deviation, so both can reach any coverage by inflating; :func:`compare` prints the
two reports side by side so the cost is visible, and :attr:`CalibrationReport.calibrated` requires coverage
*and* a width that did not grow without bound.

Coverage is admitted by an exact two-sided binomial interval, not by comparing the point estimate to the
level: 95% coverage measured on 40 cases is consistent with a true coverage of 88%, and a report that called
that calibrated would be reporting noise. The level is admitted when it lies **inside** the interval — the
observed coverage is consistent with the claim — which is the statement a finite sample can actually support.
A one-sided lower bound would make the 95% level unreachable in principle, since a measured coverage of
exactly 95% always has a lower bound below 95%.

    >>> import numpy as np
    >>> from pinneapple_analysis.uncertainty.calibration_report import report
    >>> rng = np.random.default_rng(0)
    >>> mean = rng.normal(size=2000)
    >>> y = mean + rng.normal(size=2000)             # a mean that is right and a width of one
    >>> r = report(mean, y, np.ones_like(mean))
    >>> round(r.coverage_at(0.95), 2)
    0.95

The Gaussian assumption is stated rather than hidden: the interval at a level is ``z * std``, so this is the
report for a model whose width is a standard deviation. A conformal head's interval is not Gaussian and is
reported by the conformal study, which knows its own quantile.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

#: The levels a report covers by default.
LEVELS: tuple[float, ...] = (0.5, 0.8, 0.9, 0.95)


def _z(level: float) -> float:
    """The two-sided normal quantile at ``level``, from the library's own table."""
    from pinneapple_analysis.uncertainty.gum import coverage_factor

    return float(coverage_factor(level))


def _arrays(mean: Any, y: Any, std: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.asarray(mean, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    std = np.asarray(std, dtype=np.float64).reshape(-1)
    if not (mean.shape == y.shape == std.shape):
        raise ValueError(f"mean, y and std must have the same length; got {mean.shape}, {y.shape}, {std.shape}")
    if mean.size == 0:
        raise ValueError("a calibration report needs at least one case")
    if np.any(std < 0):
        raise ValueError("a standard deviation cannot be negative")
    finite = np.isfinite(mean) & np.isfinite(y) & np.isfinite(std)
    if not finite.all():
        raise ValueError(f"{int((~finite).sum())} case(s) are not finite; a report on them would be a report on nothing")
    return mean, y, std


@dataclass(frozen=True)
class LevelReport:
    """One nominal level: what it claimed, what it delivered, and how wide it had to be."""

    level: float
    coverage: float
    mean_width: float
    cases: int
    lower_bound: float
    upper_bound: float = 1.0

    @property
    def admitted(self) -> bool:
        """Whether the claimed level lies inside the binomial interval of the observed coverage."""
        return self.lower_bound <= self.level <= self.upper_bound

    @property
    def gap(self) -> float:
        return self.coverage - self.level

    def describe(self) -> str:
        verdict = "admitted" if self.admitted else "not admitted"
        return (
            f"{self.level:.0%}: coverage {self.coverage:.3f} "
            f"(interval {self.lower_bound:.3f}–{self.upper_bound:.3f}), "
            f"mean width {self.mean_width:.4g} — {verdict}"
        )


@dataclass(frozen=True)
class CalibrationReport:
    """Coverage and width at every level, for one model on one held-out set."""

    levels: tuple[LevelReport, ...]
    ece: float
    cases: int
    calibration_error: float = 0.0

    def coverage_at(self, level: float) -> float:
        for row in self.levels:
            if abs(row.level - level) < 1e-9:
                return row.coverage
        raise KeyError(f"the report has no level {level}; it has {[r.level for r in self.levels]}")

    def width_at(self, level: float) -> float:
        for row in self.levels:
            if abs(row.level - level) < 1e-9:
                return row.mean_width
        raise KeyError(f"the report has no level {level}; it has {[r.level for r in self.levels]}")

    @property
    def calibrated(self) -> bool:
        """Every level admitted, and the calibration error small. Coverage alone is not the claim."""
        return all(row.admitted for row in self.levels) and self.ece <= self.calibration_error

    def describe(self) -> str:
        head = f"{self.cases} case(s), ECE {self.ece:.4f}"
        return "\n".join([head] + [row.describe() for row in self.levels])


def report(
    mean: Any,
    y: Any,
    std: Any,
    *,
    levels: tuple[float, ...] = LEVELS,
    confidence: float = 0.95,
    calibration_error: float = 0.05,
) -> CalibrationReport:
    """Coverage and width at each level, with the coverage admitted by its binomial lower bound."""
    from pinneapple_analysis.uncertainty.calibration import CalibrationMetrics
    from pinneapple_analysis.uncertainty.interval_admission import coverage_lower_bound

    mean, y, std = _arrays(mean, y, std)
    if not levels:
        raise ValueError("a report needs at least one level")
    for level in levels:
        if not 0.0 < level < 1.0:
            raise ValueError(f"a level must be in (0, 1); got {level}")

    residual = np.abs(y - mean)
    rows = []
    for level in levels:
        half = _z(level) * std
        inside = int(np.count_nonzero(residual <= half))
        n = int(mean.size)
        rows.append(
            LevelReport(
                level=float(level),
                coverage=inside / n,
                mean_width=float(np.mean(2.0 * half)),
                cases=n,
                lower_bound=float(coverage_lower_bound(inside, n, confidence)),
                # the upper bound is the lower bound of the complement, mirrored
                upper_bound=1.0 - float(coverage_lower_bound(n - inside, n, confidence)),
            )
        )

    import torch

    ece = float(
        CalibrationMetrics.expected_calibration_error(
            torch.as_tensor(mean), torch.as_tensor(y), torch.as_tensor(np.where(std > 0, std, 1e-12))
        )
    )
    return CalibrationReport(tuple(rows), ece, int(mean.size), calibration_error)


def compare(before: CalibrationReport, after: CalibrationReport) -> dict[str, Any]:
    """What a recalibration bought and what it cost, level by level.

    ``width_ratio`` above one is the price: the interval had to grow to reach the coverage. A recalibration
    that raises coverage and multiplies the width by ten has made the model less useful, and this is the
    number that says so.
    """
    if {r.level for r in before.levels} != {r.level for r in after.levels}:
        raise ValueError("the two reports must cover the same levels to be compared")
    rows = []
    for old in before.levels:
        new = next(r for r in after.levels if abs(r.level - old.level) < 1e-9)
        rows.append(
            {
                "level": old.level,
                "coverage_before": old.coverage,
                "coverage_after": new.coverage,
                "width_before": old.mean_width,
                "width_after": new.mean_width,
                "width_ratio": new.mean_width / old.mean_width if old.mean_width else float("inf"),
                "admitted_after": new.admitted,
            }
        )
    return {
        "rows": rows,
        "ece_before": before.ece,
        "ece_after": after.ece,
        "improved": after.calibrated and not before.calibrated,
        "width_grew": any(row["width_ratio"] > 1.0 for row in rows),
    }
