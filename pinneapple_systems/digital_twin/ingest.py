"""Turning a raw sensor stream into observations a twin can be assimilated with, on the record.

:mod:`pinneapple_systems.digital_twin.conditioning` cleans one reading at a time: range, spike,
rate limit, lag. That is the right thing to do to a *reading*. It does not answer the three
questions that decide whether a state estimator is being fed the plant or a fiction:

1. **At which instants was the plant observed?** A field stream arrives at irregular, sometimes
   duplicated, sometimes out-of-order timestamps; a filter steps on a fixed grid. Putting a
   reading on a grid, or dropping it, is a decision -- so it is recorded per instant, not lost.
2. **Which values were measured, and which were filled in?** A filled value is a guess about the
   past. If it enters the assimilation as if it had been measured, the posterior is stated with a
   confidence nobody earned. Every value here carries its provenance: ``observed``, ``filled`` or
   ``gap``.
3. **Is the instrument lying?** A thermocouple drifts; the plant does not. Fitting that motion and
   subtracting it is legitimate, but only between the sensor and something that is not the sensor,
   and only on samples that were actually measured on both sides -- never through a filled value,
   which would fold the interpolation error into the calibration.

Nothing here invents an observation. A gap stays a gap (NaN) with the source label saying so, and
:func:`summarise` reports coverage, the longest hole and the number of filled instants so a
downstream report can state it.

Which protocols can actually be read is a probe, not a claim: :func:`capabilities` checks that the
stream class exists *and* that its client library imports, and calls a protocol whose class exists
but whose library is missing ``dependency_missing`` -- which is not the same as working, and not
the same as absent. Modbus, Kafka, HTTP polling, file watching, MQTT and OPC-UA streams all exist
in ``.io.stream``; a twin deployed against a plant uses one of them and never talks to a bare
socket.

    >>> grid = Grid(start=0.0, step=1.0, n_steps=3)
    >>> a = align([Reading(0.0, 1.0), Reading(1.0, None), Reading(2.2, 3.0)], grid, max_gap_s=0.5)
    >>> list(a.source)
    ['observed', 'gap', 'gap']
"""
from __future__ import annotations

import importlib.util
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

__all__ = [
    "Grid",
    "Reading",
    "Aligned",
    "Drift",
    "Capability",
    "align",
    "detect_drift",
    "correct_drift",
    "summarise",
    "capabilities",
    "ingest",
]

OBSERVED, FILLED, GAP = "observed", "filled", "gap"
SOURCES: tuple[str, ...] = (OBSERVED, FILLED, GAP)
METHODS: tuple[str, ...] = ("previous", "linear", "nearest")
DRIFT_MODELS: tuple[str, ...] = ("offset", "affine")


@dataclass(frozen=True)
class Grid:
    """The uniform time base a filter steps on."""

    start: float
    step: float
    n_steps: int

    def __post_init__(self) -> None:
        if self.step <= 0:
            raise ValueError(f"step must be positive, got {self.step}")
        if self.n_steps < 1:
            raise ValueError(f"n_steps must be at least 1, got {self.n_steps}")

    @property
    def times(self) -> np.ndarray:
        return self.start + self.step * np.arange(self.n_steps, dtype=np.float64)

    @property
    def stop(self) -> float:
        return self.start + self.step * (self.n_steps - 1)

    def __len__(self) -> int:
        return self.n_steps


@dataclass(frozen=True)
class Reading:
    """One reading from one instrument. ``value=None`` is a reading that carried no number."""

    t: float
    value: float | None = None
    sensor: str = ""

    @property
    def missing(self) -> bool:
        return self.value is None or not np.isfinite(self.value)


@dataclass
class Aligned:
    """A signal on a uniform grid, every instant labelled with where its value came from."""

    times: np.ndarray
    values: np.ndarray
    source: np.ndarray  # of the SOURCES strings, one per instant
    report: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.times)

    @property
    def observed(self) -> np.ndarray:
        """Mask of the instants that were measured."""
        return self.source == OBSERVED

    @property
    def usable(self) -> np.ndarray:
        """Mask of the instants that carry a finite number, measured or filled."""
        return np.isfinite(self.values)

    def coverage(self) -> float:
        """Fraction of instants that were measured, which is the only number a report can claim."""
        return float(self.observed.mean()) if len(self) else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "times": self.times.tolist(),
            "values": [None if not np.isfinite(v) else float(v) for v in self.values],
            "source": self.source.tolist(),
            "coverage": self.coverage(),
            "report": dict(self.report),
        }


def _as_arrays(readings: Iterable[Reading | Sequence[Any] | dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    ts, vs = [], []
    for r in readings:
        if isinstance(r, Reading):
            ts.append(float(r.t))
            vs.append(np.nan if r.missing else float(r.value))
        elif isinstance(r, dict):
            ts.append(float(r["t"]))
            v = r.get("value")
            vs.append(np.nan if v is None else float(v))
        else:
            t, v = r[0], r[1]
            ts.append(float(t))
            vs.append(np.nan if v is None else float(v))
    return np.asarray(ts, dtype=np.float64), np.asarray(vs, dtype=np.float64)


def align(
    readings: Iterable[Reading | Sequence[Any] | dict[str, Any]],
    grid: Grid,
    *,
    method: str = "previous",
    max_gap_s: float | None = None,
    tolerance: float = 1e-9,
) -> Aligned:
    """Put a stream of readings on ``grid``, deciding explicitly what each instant becomes.

    Parameters
    ----------
    readings:
        ``Reading`` objects, ``(t, value)`` pairs or ``{"t": ..., "value": ...}`` mappings.
        A missing value (``None`` / NaN) is a reading that arrived without a number.
    grid:
        The instants to fill.
    method:
        ``"previous"`` holds the last measured value forward, ``"linear"`` interpolates between
        the two measurements that bracket the instant, ``"nearest"`` takes the closest one.
        ``"linear"`` never extrapolates: an instant outside the measured span is a gap.
    max_gap_s:
        How far a value may be carried. Beyond it the instant is a gap, not a fill. ``None``
        carries without limit, which is only defensible for a signal that is constant.
    tolerance:
        Two timestamps closer than this are the same instant; the later reading wins.

    Returns
    -------
    Aligned
        ``source`` is ``observed`` for an instant that has its own measured reading, ``filled``
        for a value the method supplied, and ``gap`` (value NaN) for one nothing covers. The
        report counts each of those, plus repeated, out-of-order and out-of-span readings.

    Raises
    ------
    ValueError
        On an unknown method, or on an empty stream with a non-empty grid (which would silently
        become all gaps -- callers should know their stream was empty).
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    raw_t, raw_v = _as_arrays(readings)
    finite_t = np.isfinite(raw_t)
    n_bad_t = int((~finite_t).sum())
    raw_t, raw_v = raw_t[finite_t], raw_v[finite_t]

    report: dict[str, Any] = {
        "n_readings": int(raw_t.size),
        "n_bad_timestamp": n_bad_t,
        "n_repeated": 0,
        "n_out_of_order": 0,
        "n_out_of_span": 0,
        "n_missing_value": int(np.isnan(raw_v).sum()),
        "method": method,
        "max_gap_s": max_gap_s,
    }
    if raw_t.size == 0:
        raise ValueError("no readings with a finite timestamp; aligning nothing would report gaps only")

    report["n_out_of_order"] = int(np.sum(np.diff(raw_t) < 0)) if raw_t.size > 1 else 0
    order = np.argsort(raw_t, kind="stable")
    raw_t, raw_v = raw_t[order], raw_v[order]

    # the later reading of a repeated timestamp wins: it is the corrected value, if any
    keep = np.ones(raw_t.size, dtype=bool)
    keep[:-1] = np.diff(raw_t) > tolerance
    report["n_repeated"] = int((~keep).sum())
    raw_t, raw_v = raw_t[keep], raw_v[keep]

    # a measurement without a number is not a measurement
    measured = np.isfinite(raw_v)
    meas_t, meas_v = raw_t[measured], raw_v[measured]
    if meas_t.size == 0:
        raise ValueError("no reading carried a finite value; aligning would report gaps only")

    times = grid.times
    values = np.full(times.size, np.nan)
    source = np.full(times.size, GAP, dtype=f"<U{max(len(s) for s in SOURCES)}")
    report["n_out_of_span"] = int(np.sum((raw_t < grid.start - tolerance) | (raw_t > grid.stop + tolerance)))

    for i, g in enumerate(times):
        hit = np.flatnonzero(np.abs(meas_t - g) <= tolerance)
        if hit.size:
            values[i], source[i] = meas_v[hit[-1]], OBSERVED
            continue
        left = np.flatnonzero(meas_t < g)
        right = np.flatnonzero(meas_t > g)
        if method == "linear":
            if left.size and right.size:
                a, b = left[-1], right[0]
                span = meas_t[b] - meas_t[a]
                here = min(g - meas_t[a], meas_t[b] - g)
                if max_gap_s is None or here <= max_gap_s:
                    w = (g - meas_t[a]) / span if span > 0 else 1.0
                    values[i], source[i] = float(meas_v[a] + w * (meas_v[b] - meas_v[a])), FILLED
            continue
        candidates: list[int] = []
        if method == "previous" and left.size:
            candidates = [int(left[-1])]
        elif method == "nearest":
            candidates = ([int(left[-1])] if left.size else []) + ([int(right[0])] if right.size else [])
        if not candidates:
            continue
        j = min(candidates, key=lambda k: abs(meas_t[k] - g))
        if max_gap_s is not None and abs(meas_t[j] - g) > max_gap_s:
            continue
        values[i], source[i] = float(meas_v[j]), FILLED

    counts = {s: int((source == s).sum()) for s in SOURCES}
    report.update(
        n_observed=counts[OBSERVED],
        n_filled=counts[FILLED],
        n_gap=counts[GAP],
        coverage=counts[OBSERVED] / max(1, times.size),
        longest_gap_steps=_longest_run(source == GAP),
        first_measured=float(meas_t[0]),
        last_measured=float(meas_t[-1]),
    )
    return Aligned(times=times, values=values, source=source, report=report)


def _longest_run(mask: np.ndarray) -> int:
    longest = run = 0
    for flag in mask:
        run = run + 1 if flag else 0
        longest = max(longest, run)
    return int(longest)


@dataclass(frozen=True)
class Drift:
    """A fitted disagreement between an instrument and a reference, as a function of time."""

    kind: str
    offset: float
    rate: float  # units per second
    t_ref: float
    n: int
    residual_rmse: float
    span: tuple[float, float]

    def __call__(self, times: np.ndarray) -> np.ndarray:
        return self.offset + self.rate * (np.asarray(times, dtype=np.float64) - self.t_ref)

    def describe(self) -> str:
        kind = "offset" if self.kind == "offset" else "offset+rate"
        return (
            f"{kind} drift {self.offset:+.4g}"
            + ("" if self.kind == "offset" else f" {self.rate:+.3g}/s")
            + f" fitted on {self.n} measured samples over {self.span[1] - self.span[0]:.3g} s "
            f"(residual {self.residual_rmse:.3g})"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "offset": self.offset,
            "rate": self.rate,
            "t_ref": self.t_ref,
            "n": self.n,
            "residual_rmse": self.residual_rmse,
            "span": list(self.span),
        }


def detect_drift(
    measured: Aligned,
    reference: Aligned,
    *,
    kind: str = "affine",
    max_residual: float | None = None,
) -> Drift:
    """Fit ``measured - reference`` as an offset (and a rate), using measured samples only.

    Both signals must be on the same grid; :func:`align` them first. Only instants that are
    ``observed`` on **both** sides are used -- a filled value is an interpolation, and fitting
    through it would put the interpolator's error into the calibration.

    Parameters
    ----------
    kind:
        ``"offset"`` for a constant bias, ``"affine"`` for a bias with a rate.
    max_residual:
        Refuse the fit if it does not explain the disagreement this well. A drift model that
        leaves a large residual is not a drift; it is a wrong model, and correcting by it would
        corrupt the signal.

    Raises
    ------
    ValueError
        On mismatched grids, on too few measured samples, or when the fit does not meet
        ``max_residual``.
    """
    if kind not in DRIFT_MODELS:
        raise ValueError(f"kind must be one of {DRIFT_MODELS}, got {kind!r}")
    if measured.times.shape != reference.times.shape or not np.allclose(measured.times, reference.times):
        raise ValueError("measured and reference are on different grids; align them to the same Grid first")
    mask = measured.observed & reference.observed & measured.usable & reference.usable
    need = 1 if kind == "offset" else 2
    if int(mask.sum()) < need:
        raise ValueError(
            f"{kind} drift needs {need} instants measured on both sides, got {int(mask.sum())}; "
            "a calibration cannot be fitted to filled values"
        )
    t = measured.times[mask]
    d = measured.values[mask] - reference.values[mask]
    t_ref = float(t.mean())
    if kind == "offset":
        offset, rate = float(d.mean()), 0.0
    else:
        A = np.column_stack([np.ones_like(t), t - t_ref])
        (offset, rate), *_ = np.linalg.lstsq(A, d, rcond=None)
        offset, rate = float(offset), float(rate)
    residual = d - (offset + rate * (t - t_ref))
    rmse = float(np.sqrt(np.mean(residual ** 2)))
    if max_residual is not None and rmse > max_residual:
        raise ValueError(
            f"the {kind} model leaves a residual of {rmse:.4g} > {max_residual:.4g}; "
            "this is not drift, it is a different disagreement"
        )
    return Drift(kind=kind, offset=offset, rate=rate, t_ref=t_ref, n=int(mask.sum()),
                 residual_rmse=rmse, span=(float(t.min()), float(t.max())))


def correct_drift(signal: Aligned, drift: Drift) -> Aligned:
    """Subtract a fitted drift, keeping every provenance label and recording the correction.

    Filled values are corrected too: they interpolate the same instrument, so they carry the same
    bias. They stay labelled ``filled`` -- the correction removes a bias, it does not turn a guess
    into a measurement.
    """
    values = signal.values - drift(signal.times)
    report = dict(signal.report)
    report["drift"] = drift.to_dict()
    return replace(signal, values=values, report=report)


def summarise(signal: Aligned) -> str:
    """One line a report can print: how much of this signal is a measurement."""
    r = signal.report
    text = (
        f"{r.get('n_observed', 0)} of {len(signal)} instants measured "
        f"({100 * signal.coverage():.1f}%), {r.get('n_filled', 0)} filled, {r.get('n_gap', 0)} gap, "
        f"longest hole {r.get('longest_gap_steps', 0)} step(s)"
    )
    if "drift" in r:
        d = r["drift"]
        text += f"; drift removed: {d['offset']:+.4g}" + ("" if d["kind"] == "offset" else f" {d['rate']:+.3g}/s")
    return text


# ---------------------------------------------------------------------------
# What can actually be read from a plant, probed rather than claimed
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Capability:
    """Whether one ingestion protocol can be used here, and why not if it cannot."""

    protocol: str
    stream_class: str
    requires: str | None
    state: str  # "ready" | "dependency_missing" | "not_implemented"
    note: str

    @property
    def available(self) -> bool:
        return self.state == "ready"

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol": self.protocol,
            "stream_class": self.stream_class,
            "requires": self.requires,
            "state": self.state,
            "available": self.available,
            "note": self.note,
        }


_PROTOCOLS: tuple[tuple[str, str, str | None, str], ...] = (
    ("mqtt", "MQTTStream", "paho.mqtt.client",
     "sensor gateway or an embedded broker (io.mqtt_broker); JSON payload per topic"),
    ("opcua", "OPCUAStream", "asyncua",
     "polled node reads against a real OPC-UA server; node ids must be known, they are not guessed"),
    ("modbus", "ModbusStream", "pymodbus", "holding registers of a Modbus TCP server"),
    ("kafka", "KafkaStream", "kafka", "JSON messages on a topic, consumer group per twin"),
    ("http", "HTTPPollStream", None, "periodic GET of a REST endpoint"),
    ("file", "FileWatchStream", None, "a directory of files dropped by another process"),
)


def capabilities() -> dict[str, Capability]:
    """Probe which ingestion protocols work in this environment.

    ``ready`` needs both the stream class and its client library to be present. A class whose
    library is missing is ``dependency_missing``: the code path exists and cannot run here,
    which is a different statement from a protocol nobody implemented.
    """
    from .io import stream as stream_module

    out: dict[str, Capability] = {}
    for protocol, cls_name, requires, note in _PROTOCOLS:
        has_class = hasattr(stream_module, cls_name)
        has_lib = requires is None or importlib.util.find_spec(requires) is not None
        if not has_class:
            state, why = "not_implemented", f"no {cls_name} in pinneapple_systems.digital_twin.io.stream"
        elif not has_lib:
            state, why = "dependency_missing", f"{cls_name} exists but {requires} is not installed"
        else:
            state, why = "ready", f"{cls_name} with {requires or 'the standard library'}"
        out[protocol] = Capability(protocol=protocol, stream_class=cls_name, requires=requires,
                                   state=state, note=f"{why}; {note}")
    return out


def ingest(
    readings: Iterable[Reading | Sequence[Any] | dict[str, Any]],
    grid: Grid,
    *,
    reference: Aligned | None = None,
    drift: Drift | None = None,
    kind: str = "affine",
    method: str = "previous",
    max_gap_s: float | None = None,
    max_residual: float | None = None,
) -> Aligned:
    """Align a stream, then optionally remove the instrument's drift against a reference.

    ``reference`` is a second alignment of whatever does not share the instrument's bias -- a
    redundant sensor, or the twin's own prediction on the same grid. Supplying ``drift`` applies
    a calibration fitted earlier; supplying ``reference`` fits one here. Both are recorded in
    the report, so a posterior built on this signal can state what was done to the input.
    """
    if drift is not None and reference is not None:
        raise ValueError("pass either a fitted drift or a reference to fit one against, not both")
    signal = align(readings, grid, method=method, max_gap_s=max_gap_s)
    if reference is not None:
        drift = detect_drift(signal, reference, kind=kind, max_residual=max_residual)
    if drift is not None:
        signal = correct_drift(signal, drift)
    return signal
