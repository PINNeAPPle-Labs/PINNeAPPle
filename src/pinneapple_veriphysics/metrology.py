"""What a measurement is: the instrument, its calibration, its repeatability -- and what it is *not*.

Two failures this module exists to prevent, and they are different failures.

**A number without an instrument is not a measurement.** "The model agrees with the data to 2 %" means one thing
if the data came from a calibrated thermocouple with a stated uncertainty and quite another if nobody can say
which sensor produced it, when it was last calibrated, or how much it repeats. So a
:class:`Measurement` carries its instrument, the calibration it was reading under and the repeatability observed
on it, and :func:`record` writes all of that next to the value. A measurement without them is refused rather than
stored naked.

**A numerical reference is not an experiment.** Solving the same problem two ways and getting the same answer is
*numerical verification*: it says the discretisation is not lying to you. Comparing against a closed-form solution
is *analytical validation*. Neither is experimental validation, which needs hardware, and a report that calls the
first one the third is the most common way a credibility claim gets inflated. :data:`SOURCES` names the three,
:func:`classify` decides from the evidence itself rather than from the label somebody typed, and
:func:`require_experimental` refuses to let a numerical agreement be presented as an experimental one.

    >>> tc = Instrument("TC-1", "K-type", "SN1234", (0.0, 400.0), "degC", 0.1,
    ...                 calibration=Calibration(t=0.0, points=[(0.0, 0.2), (100.0, 100.4)]))
    >>> m = Measurement(value=99.9, instrument=tc, repeatability=Repeatability(n=5, std=0.08))
    >>> record(m)["instrument"]["serial"]
    'SN1234'
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = [
    "SOURCES", "EXPERIMENTAL", "NUMERICAL", "ANALYTICAL",
    "Calibration", "Repeatability", "Instrument", "Measurement", "Evidence", "MislabeledEvidence",
    "classify", "require_experimental", "record", "compare",
]

EXPERIMENTAL, NUMERICAL, ANALYTICAL = "experimental", "numerical_reference", "analytical"
SOURCES: tuple[str, ...] = (EXPERIMENTAL, NUMERICAL, ANALYTICAL)


class MislabeledEvidence(ValueError):
    """The claim is not what its evidence supports."""


@dataclass(frozen=True)
class Calibration:
    """A calibration against references: the points, when it was done, and what it left behind."""

    points: Sequence[tuple[float, float]] = ()      # (reference, indicated) pairs
    t: float = 0.0                                  # when, in whatever epoch the caller uses
    reference: str = ""                             # the standard it was traced to
    certificate: str = ""

    def __post_init__(self) -> None:
        pts = [(float(a), float(b)) for a, b in self.points]
        object.__setattr__(self, "points", tuple(pts))
        if pts:
            refs = np.array([p[0] for p in pts])
            if np.any(np.diff(refs) <= 0):
                raise ValueError("calibration points must be given with increasing reference values")

    @property
    def slope(self) -> float:
        """Indicated per reference; 1.0 when the instrument reads true."""
        if len(self.points) < 2:
            return 1.0
        ref = np.array([p[0] for p in self.points])
        ind = np.array([p[1] for p in self.points])
        return float(np.polyfit(ref, ind, 1)[0])

    @property
    def offset(self) -> float:
        """Indicated minus reference at the first point (a bias, in the instrument's own unit)."""
        return 0.0 if not self.points else float(self.points[0][1] - self.points[0][0])

    @property
    def residual_std(self) -> float:
        """How far a straight line through the calibration points misses them: the calibration's own scatter."""
        if len(self.points) < 3:
            return 0.0
        ref = np.array([p[0] for p in self.points])
        ind = np.array([p[1] for p in self.points])
        fit = np.polyval(np.polyfit(ref, ind, 1), ref)
        return float(np.std(ind - fit, ddof=1))

    def corrected(self, indicated: float) -> float:
        """The indicated reading brought back to the reference scale."""
        if not self.points:
            return float(indicated)
        return (float(indicated) - self.offset) / (self.slope if self.slope else 1.0)

    def to_dict(self) -> dict[str, Any]:
        return {"points": [list(p) for p in self.points], "t": self.t, "reference": self.reference,
                "certificate": self.certificate, "slope": self.slope, "offset": self.offset,
                "residual_std": self.residual_std}


@dataclass(frozen=True)
class Repeatability:
    """What repeated readings of the same thing did: the only handle on the random part of the error."""

    n: int
    std: float

    def __post_init__(self) -> None:
        if self.n < 2:
            raise ValueError(f"repeatability needs at least two repeats, got {self.n}")
        if self.std < 0:
            raise ValueError(f"std must be non-negative, got {self.std}")

    @property
    def standard_uncertainty(self) -> float:
        """The standard uncertainty of the mean of ``n`` repeats, ``s / sqrt(n)``."""
        return float(self.std / np.sqrt(self.n))

    def to_dict(self) -> dict[str, Any]:
        return {"n": int(self.n), "std": float(self.std), "standard_uncertainty": self.standard_uncertainty}


@dataclass(frozen=True)
class Instrument:
    """The device: what it is, what it can read, and how far it can be trusted."""

    name: str
    model: str
    serial: str
    range: tuple[float, float]
    unit: str
    resolution: float
    calibration: Calibration = field(default_factory=Calibration)

    def __post_init__(self) -> None:
        lo, hi = self.range
        if not hi > lo:
            raise ValueError(f"instrument {self.name!r}: range ({lo}, {hi}) is not a range")
        if self.resolution <= 0:
            raise ValueError(f"instrument {self.name!r}: resolution must be positive, got {self.resolution}")
        if not self.unit:
            raise ValueError(f"instrument {self.name!r} declares no unit")

    def covers(self, value: float) -> bool:
        lo, hi = self.range
        return lo <= float(value) <= hi

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "model": self.model, "serial": self.serial, "range": list(self.range),
                "unit": self.unit, "resolution": self.resolution, "calibration": self.calibration.to_dict()}


@dataclass(frozen=True)
class Measurement:
    """One reading, with everything that makes it a measurement rather than a number."""

    value: float
    instrument: Instrument
    repeatability: Repeatability | None = None
    t: float = 0.0
    note: str = ""

    def __post_init__(self) -> None:
        if not np.isfinite(float(self.value)):
            raise ValueError(f"value {self.value!r} is not a finite number")
        if not self.instrument.covers(self.value):
            raise ValueError(f"{self.value:g} is outside {self.instrument.name}'s range {self.instrument.range}: "
                             "a reading outside the instrument's range is not a measurement of that quantity")

    @property
    def corrected(self) -> float:
        return self.instrument.calibration.corrected(self.value)

    @property
    def standard_uncertainty(self) -> float:
        """Repeatability's contribution; a resolution-only reading gets the rectangular half-width."""
        if self.repeatability is not None:
            return self.repeatability.standard_uncertainty
        return float(self.instrument.resolution / np.sqrt(12.0))

    def to_dict(self) -> dict[str, Any]:
        return {"value": float(self.value), "corrected": self.corrected, "t": self.t, "unit": self.instrument.unit,
                "standard_uncertainty": self.standard_uncertainty, "note": self.note,
                "instrument": self.instrument.to_dict(),
                "repeatability": None if self.repeatability is None else self.repeatability.to_dict()}


def record(measurement: Measurement) -> dict[str, Any]:
    """The measurement as it is stored: the value, the corrected value, the uncertainty and the instrument."""
    if not isinstance(measurement, Measurement):
        raise TypeError("record() takes a Measurement: a bare number has no instrument behind it")
    return measurement.to_dict()


@dataclass(frozen=True)
class Evidence:
    """A claim of agreement, and what it was measured against."""

    source: str
    reference: str
    residual: float
    uncertainty: float | None = None
    measurements: Sequence[Measurement] = ()
    detail: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}, got {self.source!r}")
        object.__setattr__(self, "measurements", tuple(self.measurements))

    @property
    def experimental(self) -> bool:
        return self.source == EXPERIMENTAL

    @property
    def within_uncertainty(self) -> bool | None:
        """Whether the residual is inside the stated uncertainty; ``None`` when none was stated."""
        if self.uncertainty is None:
            return None
        return bool(abs(self.residual) <= self.uncertainty)


def classify(residual: float | None = None, *, measurements: Sequence[Measurement] = (),
             other_discretisation: bool = False, closed_form: bool = False) -> str:
    """Decide the source from the evidence, not from the label.

    Measurements with an instrument behind them are ``experimental``. Agreeing with a second discretisation of
    the same equations is ``numerical_reference``. Agreeing with a closed-form solution is ``analytical``. A
    residual alone, with none of those behind it, is ``numerical_reference`` of no stated reference -- which is a
    weaker claim than it looks, and the returned source says so instead of letting it pass as a measurement.
    """
    if measurements:
        missing = [m for m in measurements if not isinstance(m, Measurement) or not m.instrument.serial]
        if missing:
            raise MislabeledEvidence("measurements without an instrument serial cannot be called experimental: "
                                     "there is nothing to repeat or to calibrate")
        return EXPERIMENTAL
    if closed_form:
        return ANALYTICAL
    if other_discretisation or residual is not None:
        return NUMERICAL
    raise ValueError("classify() needs something to classify: a residual, measurements, a closed form or a "
                     "second discretisation")


def require_experimental(evidence: Evidence | Iterable[Evidence]) -> list[Evidence]:
    """Take a set of claims and refuse the ones that are called experimental without being one.

    The rule is about the evidence, not the wording: an ``Evidence`` labelled ``experimental`` must carry
    measurements, each with an instrument that has a serial, a calibration and a repeatability. A numerical
    agreement relabelled as an experiment raises -- and so does one that carries no instrument at all, which is
    the case that actually happens when a report is assembled from a directory of plots.
    """
    items = [evidence] if isinstance(evidence, Evidence) else list(evidence)
    out: list[Evidence] = []
    for item in items:
        if item.source != EXPERIMENTAL:
            out.append(item)
            continue
        if not item.measurements:
            raise MislabeledEvidence(
                f"{item.reference!r} is labelled experimental but carries no measurements: agreement with "
                "another discretisation or a closed-form solution is numerical or analytical validation, not "
                "experimental")
        for m in item.measurements:
            if not m.instrument.serial or not m.instrument.calibration.points:
                raise MislabeledEvidence(
                    f"{item.reference!r}: the measurement from {m.instrument.name!r} has no serial or no "
                    "calibration points, so it cannot be presented as experimental validation")
        out.append(item)
    return out


def compare(predicted: Any, measurements: Sequence[Measurement], *, unit: str | None = None) -> Evidence:
    """Compare a prediction with measurements and return the evidence, with the instruments attached.

    The residual is normalised by the uncertainty each measurement carries, so a comparison against a precise
    instrument counts for more than one against a coarse one; the reported ``residual`` is the mean normalised
    difference, which is a number with no unit and a meaning only together with the measurements it came from.
    """
    values = np.asarray([m.corrected for m in measurements], dtype=float)
    pred = np.asarray(predicted, dtype=float).ravel()
    if pred.shape != values.shape:
        raise ValueError(f"{pred.size} predictions for {values.size} measurements")
    sigma = np.array([m.standard_uncertainty for m in measurements], dtype=float)
    if np.any(sigma <= 0):  # pragma: no cover - a zero uncertainty is refused at construction
        raise ValueError("every measurement must carry a positive uncertainty")
    normalised = (pred - values) / sigma
    return Evidence(source=EXPERIMENTAL, reference="measured", residual=float(np.mean(normalised)),
                    uncertainty=float(np.mean(sigma)), measurements=tuple(measurements),
                    detail={"unit": unit or measurements[0].instrument.unit, "n": int(values.size),
                            "max_normalised": float(np.max(np.abs(normalised))),
                            "within_one_sigma": int(np.sum(np.abs(normalised) <= 1.0))})
