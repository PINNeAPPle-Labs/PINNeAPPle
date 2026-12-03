"""From an operating record to a usable twin: choose the structure, calibrate, validate out of sample, state the
validity envelope, and export a package that answers scenarios without the original dataset.

The runtime (:class:`~pinneapple_systems.digital_twin.twin.DigitalTwin`) fuses a model with live data; it does not
say where the model came from. This module is that path, on a record of operating history -- one row per sample, a
column per measured input and one target column::

    package = build_twin(record, structure="linear", target="flow", inputs=["valve", "head"])
    scenario = package.predict({"valve": [0.35, 0.80], "head": [12.0, 12.0]})
    scenario.values        # target in its own unit
    scenario.extrapolated  # [False, True]: the second row leaves the calibration range

Structures (``STRUCTURES``; units in brackets)
----------------------------------------------
``"stationary_gain"`` -- one input ``u`` [u], a reference operating point and a steady-state gain ``K`` [y/u]:
``y = level + K (u - reference)``. The gain is the least-squares slope of ``y`` against ``u``; ``level`` is the
target at ``reference``, the median of ``u`` over the calibration rows.
``"linear"`` -- ``y = intercept + sum_i a_i u_i`` [y], one coefficient per input, by least squares on
``[1, u_1, ..., u_k]``. The multivariable steady-state model; with one input it spans the same family as
``"stationary_gain"``, reported as a coefficient instead of a gain about an operating point.
``"power_law"`` -- ``y = scale * prod_i u_i ** b_i`` [y], fitted by least squares on the logarithms (positive inputs
and positive target only: ``scale`` has the unit of ``y`` when every ``u_i`` is dimensionless).
A user structure -- a :class:`Structure` carrying its own ``predict(columns, params)`` and ``fit(columns, y)``, or a
bare callable ``f(columns) -> y`` used as a fixed model with no parameters. Its parameters must be JSON numbers, and
its functions do not travel inside the package: pass the same structure back to :meth:`TwinPackage.load`.

Three parts of the record, never mixed
--------------------------------------
The rows are split in time order (``split="chronological"``, the last ``holdout_fraction`` of the record) or at
random with a seed. The training part fits the parameters. The conformal calibration part -- the second half of
what is left -- supplies the absolute residuals whose finite-sample quantile
(:func:`pinneapple_analysis.uncertainty.conformal.conformal_quantile`) is the half-width of the prediction interval,
so the interval is not measured on the rows it was fitted on. The holdout is touched by nothing but the metrics,
which is what makes them out-of-sample:

* ``rmse`` [y], ``mape_median`` [%] (the median of ``|y - y_hat| / |y|`` over the holdout rows with a non-zero
  target, so one near-zero row cannot dominate) and ``r2`` [-] (against the holdout mean);
* ``coverage`` [-]: the fraction of holdout rows inside the conformal interval, to compare with ``level``;
* ``usable``: ``r2 >= MIN_R2_TO_PUBLISH`` on the holdout. Nothing here calls a twin validated; it says whether the
  structure reproduced the record well enough to be published as usable.

Validity envelope
-----------------
``envelope`` holds, per input, the range the parameters were calibrated on [u] (the training and conformal parts,
never the holdout) plus an optional ``margin`` (a fraction of that range). Every prediction carries one flag per
input and one per row: a scenario outside the range is still answered -- the twin extrapolates -- but it is marked,
and ``values`` never travel without ``extrapolated``.

The package
-----------
``twin.json`` holds the structure name, the parameters, the envelope, the metrics and the units -- no row of the
record. It reloads with :meth:`TwinPackage.load` and predicts point for point identically to the package it came
from (every number is a JSON float round-tripped at full precision), so a twin built on the machine that owns the
history runs on a machine that never sees it.

Integration with ``DigitalTwin`` (real-time operation)
-----------------------------------------------------
:meth:`TwinPackage.as_model` turns the package into the ``model`` a
:class:`~pinneapple_systems.digital_twin.twin.DigitalTwin` calls, with the input order of ``package.inputs`` as the
coordinate order. The twin then re-evaluates the calibrated structure on the domain grid at every tick, fuses sensor
readings through its assimilation filter, and raises its anomaly detectors on the innovation::

    from pinneapple_systems.digital_twin import DigitalTwin, DigitalTwinConfig

    model = package.as_model()
    runtime = DigitalTwin(model, field_names=[package.target], coord_names=list(package.inputs),
                          config=DigitalTwinConfig(device="cpu", update_interval=0.5))
    runtime.set_domain_coords({"valve": grid, "head": head})
    runtime.on_state_update(lambda state: alarms.append(model.last.extrapolated.any()))
    runtime.add_stream(sensor_stream)      # any BaseStream: MQTT, OPC, Kafka, a file watch, a mock
    runtime.start()

where ``alarms`` is the caller's own list or the call into its own monitoring. The model object returned by
``as_model()`` keeps ``.last``, the last :class:`TwinPrediction`, so a state callback can stop the twin (or send the
scenario to the high-fidelity solver) when the operating point leaves the envelope. ``as_model()`` logs a warning
when the package is not usable, because a twin in operation should not be fed by a structure that failed its own
holdout.

Example
-------
>>> import numpy as np
>>> from pinneapple_systems.digital_twin.builder import build_twin

>>> u = np.linspace(10.0, 20.0, 200)                       # the input, in m3/h
>>> y = 40.0 + 2.5 * (u - 12.0)                            # the plant: a steady-state gain of 2.5 bar per m3/h
>>> twin = build_twin({"u": u, "y": y}, "stationary_gain", target="y", inputs=["u"])
>>> round(twin.params["gain"], 6)
2.5
>>> twin.validation.r2
1.0
>>> twin.usable
True
>>> twin.predict({"u": 15.0}).extrapolated[0]
False
>>> twin.predict({"u": 25.0}).extrapolated[0]             # past the end of the record
True
>>> path = twin.save("twin.json")                          # no dataset inside: the record is not needed to predict
"""
from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pinneapple_analysis.uncertainty.conformal import conformal_quantile, conformal_quantile_valid

logger = logging.getLogger(__name__)

__all__ = [
    "CALIBRATION_FRACTION",
    "FORMAT",
    "HOLDOUT_FRACTION",
    "LEVEL",
    "MIN_R2_TO_PUBLISH",
    "MIN_RECORDS",
    "STRUCTURES",
    "Structure",
    "TwinPackage",
    "TwinPrediction",
    "ValidationMetrics",
    "ValidityEnvelope",
    "build_twin",
    "load_twin",
]

FORMAT = "pinneapple.digital_twin.package"
VERSION = 1

#: Holdout R^2 a twin needs before it may be published as usable (issue #948, acceptance criterion 2).
MIN_R2_TO_PUBLISH = 0.9
#: Fraction of the record kept out of every fit, for the metrics only.
HOLDOUT_FRACTION = 0.3
#: Fraction of what is left after the holdout that supplies the conformal scores.
CALIBRATION_FRACTION = 0.5
#: Default coverage of the conformal prediction interval.
LEVEL = 0.9
#: Shortest record the three-way split can be taken from (a training part, a conformal part and a holdout).
MIN_RECORDS = 8


# ---------------------------------------------------------------------------
# Structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Structure:
    """A candidate model structure: how the target answers the inputs, and how its parameters are calibrated.

    Parameters
    ----------
    name : str
        Identifier written to ``twin.json``; the key it is found under in :data:`STRUCTURES` when reloading.
    predict : callable
        ``predict(columns, params) -> y``. ``columns`` maps each input name to a float array of shape ``(n,)`` in
        that input's unit; ``params`` holds the calibrated parameters; the return is the target in the target's
        unit, shape ``(n,)``.
    fit : callable
        ``fit(columns, y) -> params``: least-squares-calibrate the parameters on complete rows, ``y`` in the
        target's unit. The returned dict holds JSON-serialisable floats only -- it is what the package stores.
    n_inputs : int, optional
        Exact number of inputs the structure accepts; ``None`` (the default) accepts any number.
    positive : bool
        Whether every input and the target must be strictly positive to be calibrated (a power law).
    note : str
        One line on what the structure assumes, quoted in the error for a record it cannot take.
    """
    name: str
    predict: Callable[[Mapping[str, np.ndarray], Mapping[str, float]], np.ndarray]
    fit: Callable[[Mapping[str, np.ndarray], np.ndarray], dict[str, float]]
    n_inputs: int | None = None
    positive: bool = False
    note: str = ""


def _only_input(columns: Mapping[str, np.ndarray]) -> tuple[str, np.ndarray]:
    """The single column of a one-input structure."""
    if len(columns) != 1:
        raise ValueError(f"this structure takes exactly one input, {len(columns)} were given: {list(columns)}")
    (name, values), = columns.items()
    return name, np.asarray(values, dtype=float)


def _fit_stationary_gain(columns: Mapping[str, np.ndarray], y: np.ndarray) -> dict[str, float]:
    """Least-squares ``level``, ``gain`` and ``reference`` (median of the input) of ``level + gain (u - reference)``."""
    _, u = _only_input(columns)
    if u.size < 2 or float(np.ptp(u)) == 0.0:
        raise ValueError("the input never varies over the training rows: a steady-state gain is not identifiable")
    u_mean = float(u.mean())
    sxx = float(np.sum((u - u_mean) ** 2))
    gain = float(np.sum((u - u_mean) * (y - float(y.mean()))) / sxx)
    reference = float(np.median(u))
    return {"gain": gain, "level": float(y.mean()) + gain * (reference - u_mean), "reference": reference}


def _predict_stationary_gain(columns: Mapping[str, np.ndarray], params: Mapping[str, float]) -> np.ndarray:
    _, u = _only_input(columns)
    return params["level"] + params["gain"] * (u - params["reference"])


def _fit_linear(columns: Mapping[str, np.ndarray], y: np.ndarray) -> dict[str, float]:
    """Least squares on ``[1, u_1, ..., u_k]``: the intercept and one coefficient per input."""
    if "intercept" in columns:
        raise ValueError("an input named 'intercept' collides with the fitted intercept of the linear structure")
    design = np.column_stack([np.ones_like(y)] + [np.asarray(columns[k], dtype=float) for k in columns])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    params = {"intercept": float(coef[0])}
    params.update({name: float(c) for name, c in zip(columns, coef[1:], strict=True)})
    return params


def _predict_linear(columns: Mapping[str, np.ndarray], params: Mapping[str, float]) -> np.ndarray:
    out = np.full_like(np.asarray(next(iter(columns.values())), dtype=float), params["intercept"])
    for name, values in columns.items():
        out = out + params[name] * np.asarray(values, dtype=float)
    return out


def _fit_power_law(columns: Mapping[str, np.ndarray], y: np.ndarray) -> dict[str, float]:
    """Least squares on ``ln y = ln scale + sum_i b_i ln u_i``."""
    if "scale" in columns:
        raise ValueError("an input named 'scale' collides with the fitted scale of the power law")
    if np.any(y <= 0.0):
        raise ValueError("the power law needs a strictly positive target to be calibrated on logarithms")
    logs = []
    for name, values in columns.items():
        u = np.asarray(values, dtype=float)
        if np.any(u <= 0.0):
            raise ValueError(f"the power law needs a strictly positive input ('{name}' is not)")
        logs.append(np.log(u))
    design = np.column_stack([np.ones_like(y)] + logs)
    coef, *_ = np.linalg.lstsq(design, np.log(y), rcond=None)
    params = {"scale": float(np.exp(coef[0]))}
    params.update({name: float(b) for name, b in zip(columns, coef[1:], strict=True)})
    return params


def _predict_power_law(columns: Mapping[str, np.ndarray], params: Mapping[str, float]) -> np.ndarray:
    out = np.full_like(np.asarray(next(iter(columns.values())), dtype=float), params["scale"])
    for name, values in columns.items():
        out = out * np.asarray(values, dtype=float) ** params[name]
    return out


#: The built-in structures by the name ``build_twin`` and ``twin.json`` use. Register a user structure here to have
#: packages written with it load by name; the parameters must still be JSON numbers.
STRUCTURES: dict[str, Structure] = {
    "stationary_gain": Structure(
        name="stationary_gain",
        predict=_predict_stationary_gain,
        fit=_fit_stationary_gain,
        n_inputs=1,
        note="one input, a linear steady-state gain about an operating point",
    ),
    "linear": Structure(
        name="linear",
        predict=_predict_linear,
        fit=_fit_linear,
        note="an intercept and one coefficient per input (multivariable steady state)",
    ),
    "power_law": Structure(
        name="power_law",
        predict=_predict_power_law,
        fit=_fit_power_law,
        positive=True,
        note="scale * prod u_i ** b_i, calibrated on logarithms (positive inputs and target)",
    ),
}


def _resolve_structure(structure: Any) -> Structure:
    """A structure name, a :class:`Structure` or a bare callable as a fixed (parameter-free) user model."""
    if isinstance(structure, Structure):
        return structure
    if isinstance(structure, str):
        if structure not in STRUCTURES:
            raise ValueError(f"unknown structure {structure!r}; known structures are {sorted(STRUCTURES)}")
        return STRUCTURES[structure]
    if callable(structure):
        name = getattr(structure, "__name__", "user_function")

        def _fit(columns: Mapping[str, np.ndarray], y: np.ndarray) -> dict[str, float]:
            return {}

        def _predict(columns: Mapping[str, np.ndarray], params: Mapping[str, float]) -> np.ndarray:
            return np.asarray(structure(columns), dtype=float)

        return Structure(name=str(name), predict=_predict, fit=_fit,
                         note="a user function used as-is, with no parameters to calibrate")
    raise TypeError("structure must be a name in STRUCTURES, a Structure, or a callable f(columns) -> y, "
                    f"not {type(structure).__name__}")


# ---------------------------------------------------------------------------
# Envelope, metrics, prediction
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ValidityEnvelope:
    """The operating range of every input the twin was calibrated on, and the rule that flags a scenario outside it.

    ``lo`` and ``hi`` are the minimum and maximum of each input over the calibration rows (the training and
    conformal parts of the record, never the holdout), in that input's unit. ``margin`` widens both ends by that
    fraction of the calibration span of the input, so ``margin=0.1`` accepts ten percent more on each side; ``0``
    (the default) makes the envelope exactly the calibration range.
    """

    lo: dict[str, float]
    hi: dict[str, float]
    margin: float = 0.0

    def __post_init__(self) -> None:
        if set(self.lo) != set(self.hi):
            raise ValueError("the envelope needs the same inputs in lo and hi")
        if self.margin < 0.0:
            raise ValueError(f"margin is a fraction of the calibration range and cannot be negative ({self.margin})")
        for name, low in self.lo.items():
            if self.hi[name] < low:
                raise ValueError(f"input '{name}': hi {self.hi[name]} is below lo {low}")

    @property
    def inputs(self) -> tuple[str, ...]:
        """The input names the envelope covers, in the order they were given."""
        return tuple(self.lo)

    def bounds(self, name: str) -> tuple[float, float]:
        """The accepted range of one input, margin applied, in that input's unit."""
        low, high = float(self.lo[name]), float(self.hi[name])
        pad = self.margin * (high - low)
        return low - pad, high + pad

    def outside(self, columns: Mapping[str, Any]) -> dict[str, np.ndarray]:
        """One boolean array per input: ``True`` where that input leaves its accepted range."""
        flags: dict[str, np.ndarray] = {}
        for name in self.lo:
            if name not in columns:
                raise ValueError(f"input '{name}' is missing from the scenario")
            values = np.atleast_1d(np.asarray(columns[name], dtype=float)).reshape(-1)
            low, high = self.bounds(name)
            flags[name] = (values < low) | (values > high)
        return flags

    def extrapolated(self, columns: Mapping[str, Any]) -> np.ndarray:
        """One boolean per row: ``True`` when any input leaves its range (the twin is extrapolating)."""
        flags = self.outside(columns)
        if not flags:
            return np.zeros(0, dtype=bool)
        return np.logical_or.reduce([np.asarray(f, dtype=bool) for f in flags.values()])

    def to_dict(self) -> dict[str, Any]:
        """The envelope as stored in ``twin.json`` (inputs, bounds in their own units, the margin fraction)."""
        return {"lo": dict(self.lo), "hi": dict(self.hi), "margin": float(self.margin)}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ValidityEnvelope:
        """Read an envelope back from ``twin.json``."""
        return cls(lo={str(k): float(v) for k, v in payload["lo"].items()},
                   hi={str(k): float(v) for k, v in payload["hi"].items()},
                   margin=float(payload.get("margin", 0.0)))

    @classmethod
    def from_columns(cls, columns: Mapping[str, Any], names: Sequence[str], margin: float = 0.0) -> ValidityEnvelope:
        """The range of every named column over the rows given (the calibration rows of the record)."""
        lo, hi = {}, {}
        for name in names:
            values = np.asarray(columns[name], dtype=float)
            if values.size == 0:
                raise ValueError(f"input '{name}' has no calibration rows")
            lo[name] = float(values.min())
            hi[name] = float(values.max())
        return cls(lo=lo, hi=hi, margin=margin)


@dataclass(frozen=True)
class ValidationMetrics:
    """What the holdout said, and the conformal interval the twin carries.

    ``rmse`` is in the target's unit, ``mape_median`` in percent (``2.0`` means two percent, and ``nan`` when no
    holdout row has a non-zero target), ``r2`` and ``coverage`` are dimensionless fractions, ``half_width`` is the
    conformal half-width in the target's unit. ``n_fit``, ``n_calibration`` and ``n_holdout`` count the three parts
    of the record; the metrics come from ``n_holdout`` rows only.
    """

    rmse: float
    mape_median: float
    r2: float
    half_width: float
    coverage: float
    level: float
    conformal_valid: bool
    n_fit: int
    n_calibration: int
    n_holdout: int

    def to_dict(self) -> dict[str, Any]:
        """The metrics as stored in ``twin.json`` (``mape_median`` is ``None`` where it is undefined, so the file
        stays strict JSON)."""
        return {
            "rmse": float(self.rmse), "r2": float(self.r2),
            "mape_median": float(self.mape_median) if np.isfinite(self.mape_median) else None,
            "half_width": float(self.half_width), "coverage": float(self.coverage), "level": float(self.level),
            "conformal_valid": bool(self.conformal_valid), "n_fit": int(self.n_fit),
            "n_calibration": int(self.n_calibration), "n_holdout": int(self.n_holdout),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ValidationMetrics:
        """Read the metrics back from ``twin.json`` (a ``None`` median MAPE becomes ``nan``)."""
        mape = payload["mape_median"]
        return cls(rmse=float(payload["rmse"]),
                   mape_median=float("nan") if mape is None else float(mape),
                   r2=float(payload["r2"]), half_width=float(payload["half_width"]),
                   coverage=float(payload["coverage"]), level=float(payload["level"]),
                   conformal_valid=bool(payload["conformal_valid"]), n_fit=int(payload["n_fit"]),
                   n_calibration=int(payload["n_calibration"]), n_holdout=int(payload["n_holdout"]))


@dataclass(eq=False)
class TwinPrediction:
    """The answer to a scenario: the target, its conformal interval, and where the scenario extrapolated.

    ``values``, ``lower`` and ``upper`` are arrays of shape ``(n,)`` in the target's unit; ``extrapolated`` is
    ``True`` on the rows where any input left the validity envelope, and ``outside`` holds the per-input flags.
    A flagged row is answered, never hidden: the flag is what says the answer is an extrapolation.
    """

    values: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    extrapolated: np.ndarray
    outside: dict[str, np.ndarray]

    @property
    def n_rows(self) -> int:
        """How many scenarios were answered."""
        return int(np.asarray(self.values).size)

    def to_dict(self) -> dict[str, Any]:
        """The prediction as plain lists, safe to serialise into a report."""
        return {
            "values": np.asarray(self.values, dtype=float).tolist(),
            "lower": np.asarray(self.lower, dtype=float).tolist(),
            "upper": np.asarray(self.upper, dtype=float).tolist(),
            "extrapolated": np.asarray(self.extrapolated, dtype=bool).tolist(),
            "outside": {k: np.asarray(v, dtype=bool).tolist() for k, v in self.outside.items()},
        }


# ---------------------------------------------------------------------------
# The package
# ---------------------------------------------------------------------------

class _TwinModel:
    """A :class:`TwinPackage` as the ``model`` of a ``DigitalTwin``: ``X`` is ``(n, k)`` in ``package.inputs`` order.

    ``last`` holds the :class:`TwinPrediction` of the most recent call, so a state callback can act on
    ``last.extrapolated``. The return is ``(n, 1)``, the target in its own unit.
    """

    def __init__(self, package: TwinPackage) -> None:
        self.package = package
        self.last: TwinPrediction | None = None

    def __call__(self, X: Any) -> np.ndarray:
        values = np.asarray(X, dtype=float)
        n_inputs = len(self.package.inputs)
        if values.ndim == 1:
            values = values.reshape(-1, n_inputs) if n_inputs > 1 else values.reshape(-1, 1)
        if values.ndim != 2 or values.shape[1] != n_inputs:
            raise ValueError(f"the twin model takes (n, {n_inputs}) columns, one per input "
                             f"{list(self.package.inputs)}; got shape {values.shape}")
        self.last = self.package.predict({name: values[:, i] for i, name in enumerate(self.package.inputs)})
        return np.asarray(self.last.values, dtype=float).reshape(-1, 1)

    def __repr__(self) -> str:
        return f"_TwinModel({self.package.structure_name}, target={self.package.target!r})"


@dataclass(frozen=True)
class TwinPackage:
    """A calibrated twin: the structure, its parameters, the validity envelope and the metrics -- no record.

    Build it with :func:`build_twin`. Predict a scenario with :meth:`predict`, save it with :meth:`save` and read it
    back with :meth:`load`; call it from a
    :class:`~pinneapple_systems.digital_twin.twin.DigitalTwin` through :meth:`as_model`.
    """

    structure: Structure
    params: dict[str, float]
    inputs: tuple[str, ...]
    target: str
    envelope: ValidityEnvelope
    validation: ValidationMetrics
    units: dict[str, str] = field(default_factory=dict)
    n_records: int = 0

    @property
    def structure_name(self) -> str:
        """The name the structure is stored under (the ``structure`` key of ``twin.json``)."""
        return self.structure.name

    @property
    def half_width(self) -> float:
        """The conformal half-width of the prediction interval, in the target's unit."""
        return float(self.validation.half_width)

    @property
    def usable(self) -> bool:
        """Whether the holdout R^2 reaches :data:`MIN_R2_TO_PUBLISH`: a twin below it is built, not publishable."""
        return bool(self.validation.r2 >= MIN_R2_TO_PUBLISH)

    def predict(self, scenario: Mapping[str, Any]) -> TwinPrediction:
        """Answer a scenario: one value per input (or one array per input), all in their own units.

        Every row outside the validity envelope is flagged in ``extrapolated`` (and per input in ``outside``); the
        interval is ``value +- half_width``, the conformal half-width carried by the package.
        """
        columns = self._scenario_columns(scenario)
        values = np.asarray(self.structure.predict(columns, self.params), dtype=float).reshape(-1)
        half = self.half_width
        return TwinPrediction(values=values, lower=values - half, upper=values + half,
                              extrapolated=self.envelope.extrapolated(columns),
                              outside=self.envelope.outside(columns))

    def _scenario_columns(self, scenario: Mapping[str, Any]) -> dict[str, np.ndarray]:
        """The scenario as one float array per input name (a scalar becomes one row, a length-1 array broadcasts)."""
        if not isinstance(scenario, Mapping):
            raise TypeError(f"a scenario is a mapping of input name to value, not {type(scenario).__name__}")
        columns: dict[str, np.ndarray] = {}
        for name in self.inputs:
            if name not in scenario:
                raise ValueError(f"input '{name}' is missing from the scenario; the twin takes {list(self.inputs)}")
            columns[name] = np.atleast_1d(np.asarray(scenario[name], dtype=float)).reshape(-1)
        sizes = {len(v) for v in columns.values()}
        n = max(sizes)
        for name, values in columns.items():
            if values.size == n:
                continue
            if values.size == 1:
                columns[name] = np.full(n, float(values[0]))
                continue
            raise ValueError(f"input '{name}' has {values.size} values while another has {n}")
        for name, values in columns.items():
            if not np.all(np.isfinite(values)):
                raise ValueError(f"input '{name}' has a missing or infinite value: the twin cannot answer it")
        return columns

    def as_model(self) -> Callable[[Any], np.ndarray]:
        """The package as the ``model`` of a ``DigitalTwin`` (``X`` in ``inputs`` order, target out).

        The returned object keeps ``.last`` (the last :class:`TwinPrediction`); see the module docstring for the
        real-time wiring.
        """
        if not self.usable:
            logger.warning("%s twin on '%s': holdout R2 %.3f is below %.2f -- operating on it extrapolates in "
                           "quality as well as in range", self.structure_name, self.target,
                           self.validation.r2, MIN_R2_TO_PUBLISH)
        return _TwinModel(self)

    def to_dict(self) -> dict[str, Any]:
        """The whole package as ``twin.json`` holds it: parameters, envelope, metrics and units, no record."""
        return {
            "format": FORMAT,
            "version": VERSION,
            "structure": self.structure_name,
            "builtin": _is_builtin(self.structure),
            "params": {str(k): float(v) for k, v in self.params.items()},
            "inputs": list(self.inputs),
            "target": self.target,
            "units": dict(self.units),
            "n_records": int(self.n_records),
            "envelope": self.envelope.to_dict(),
            "validation": self.validation.to_dict(),
            "usable": self.usable,
            "min_r2_to_publish": MIN_R2_TO_PUBLISH,
        }

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
        *,
        structure: Structure | Callable[..., Any] | str | None = None,
    ) -> TwinPackage:
        """Read a package from the ``twin.json`` payload.

        ``structure`` is only needed for a package built with a user-defined structure (its functions are code, not
        data, and are not stored); a built-in one is resolved from :data:`STRUCTURES` by name. ``usable`` is
        recomputed from the metrics, so a hand-edited ``twin.json`` cannot declare itself publishable.
        """
        if payload.get("format") != FORMAT:
            raise ValueError(f"not a twin package: format {payload.get('format')!r}, expected {FORMAT!r}")
        if int(payload.get("version", 0)) > VERSION:
            raise ValueError(f"twin package version {payload.get('version')} is newer than this reader ({VERSION})")
        name = str(payload["structure"])
        resolved = _resolve_structure(structure) if structure is not None else STRUCTURES.get(name)
        if resolved is None:
            raise ValueError(f"the package was built with the user-defined structure {name!r}, which is not in "
                             "STRUCTURES and whose functions are not stored in twin.json: pass "
                             "structure=<the same Structure> to load it")
        if resolved.name != name:
            raise ValueError(f"the structure passed back is {resolved.name!r} while the package was built with "
                             f"{name!r}: loading it would answer with a different model")
        units = {str(k): str(v) for k, v in dict(payload.get("units") or {}).items()}
        return cls(structure=resolved, params={str(k): float(v) for k, v in payload["params"].items()},
                   inputs=tuple(str(i) for i in payload["inputs"]), target=str(payload["target"]),
                   envelope=ValidityEnvelope.from_dict(payload["envelope"]),
                   validation=ValidationMetrics.from_dict(payload["validation"]),
                   units=units, n_records=int(payload.get("n_records", 0)))

    def save(self, path: str | Path) -> Path:
        """Write ``twin.json`` at ``path`` and return the file it wrote (UTF-8 JSON, floats at full precision).

        A ``path`` without a suffix gets ``.json`` appended (``save("out/twin")`` writes ``out/twin.json``); the
        parent folder is created when it does not exist.
        """
        out = Path(path)
        if out.suffix == "":
            out = out.with_name(out.name + ".json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        structure: Structure | Callable[..., Any] | str | None = None,
    ) -> TwinPackage:
        """Read a ``twin.json`` written by :meth:`save` and return the package that predicts from it."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload, structure=structure)


def load_twin(path: str | Path, *, structure: Structure | Callable[..., Any] | str | None = None) -> TwinPackage:
    """Read a ``twin.json`` written by :meth:`TwinPackage.save` (the module-level shorthand for it)."""
    return TwinPackage.load(path, structure=structure)


def _is_builtin(structure: Structure) -> bool:
    """Whether ``structure`` is the one registered under its name in :data:`STRUCTURES`."""
    return STRUCTURES.get(structure.name) is structure


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------

def build_twin(
    data: Any,
    structure: str | Structure | Callable[..., Any],
    target: str,
    inputs: str | Sequence[str],
    *,
    holdout_fraction: float = HOLDOUT_FRACTION,
    calibration_fraction: float = CALIBRATION_FRACTION,
    split: str = "chronological",
    seed: int = 0,
    level: float = LEVEL,
    envelope_margin: float = 0.0,
    units: Mapping[str, str] | None = None,
) -> TwinPackage:
    """Calibrate a twin from an operating record: choose the structure, fit, validate out of sample, wrap it up.

    Parameters
    ----------
    data : mapping of column name to values, or a pandas DataFrame
        The operating history, one row per sample. Every column named in ``inputs`` and ``target`` is read as a
        float array of the same length; a missing or non-finite entry is an error, not a gap to fill silently.
    structure : str, Structure or callable
        A name in :data:`STRUCTURES` (``"stationary_gain"``, ``"linear"``, ``"power_law"``), a :class:`Structure`
        with your own ``predict`` and ``fit``, or a callable ``f(columns) -> y`` used as a fixed model.
    target : str
        The column the twin predicts, in its own unit.
    inputs : str or sequence of str
        The columns the twin reads, in the order the model takes them.
    holdout_fraction : float, default 0.3
        Fraction of the record the metrics are measured on; the last rows when ``split="chronological"``.
    calibration_fraction : float, default 0.5
        Fraction of what is left after the holdout that supplies the conformal scores (the rest fits the
        parameters).
    split : {"chronological", "random"}
        ``"chronological"`` keeps the most recent ``holdout_fraction`` of the record as the holdout, which is the
        honest test for a history; ``"random"`` permutes the rows with ``seed`` (for a record of unrelated samples).
    seed : int
        Seed of the permutation when ``split="random"``.
    level : float, default 0.9
        Coverage of the conformal prediction interval (``0.9`` is a 90 % interval).
    envelope_margin : float, default 0.0
        Widening of the validity envelope on each side, as a fraction of each input's calibration span.
    units : mapping of column name to str, optional
        Units of the inputs and the target (``{"flow": "m3/h"}``); carried in the package for the report.

    Returns
    -------
    TwinPackage
        The structure with its parameters, the validity envelope, the holdout metrics and the conformal interval;
        ``package.usable`` says whether the holdout R^2 reached :data:`MIN_R2_TO_PUBLISH`.

    Raises
    ------
    ValueError
        When the record is too short for a three-way split, when a column is missing or not finite, when the
        structure cannot take the inputs it was given, or when the split fractions are out of range.
    """
    names = (inputs,) if isinstance(inputs, str) else tuple(str(name) for name in inputs)
    if not names:
        raise ValueError("inputs is empty: a twin needs at least one input")
    if len(set(names)) != len(names):
        raise ValueError(f"the inputs repeat a name: {list(names)}")
    if target in names:
        raise ValueError(f"the target '{target}' is listed among the inputs")
    struct = _resolve_structure(structure)
    if struct.n_inputs is not None and len(names) != struct.n_inputs:
        raise ValueError(f"the {struct.name!r} structure takes {struct.n_inputs} input(s), {len(names)} were given "
                         f"({list(names)}): {struct.note}")
    if not 0.0 < holdout_fraction < 1.0:
        raise ValueError(f"holdout_fraction is a fraction of the record in (0, 1), not {holdout_fraction}")
    if not 0.0 < calibration_fraction < 1.0:
        raise ValueError(f"calibration_fraction is a fraction in (0, 1), not {calibration_fraction}")
    if not 0.0 < level < 1.0:
        raise ValueError(f"level is the coverage of the interval, in (0, 1), not {level}")
    if split not in ("chronological", "random"):
        raise ValueError(f"split is 'chronological' or 'random', not {split!r}")

    columns = _record_columns(data, [*names, target], struct)
    y = columns.pop(target)
    n = int(y.size)
    if n < MIN_RECORDS:
        raise ValueError(f"an operating record of {n} rows is too short for a three-way split: the builder needs at "
                         f"least {MIN_RECORDS} (a training part, a conformal part and a holdout)")

    n_holdout = min(max(int(round(holdout_fraction * n)), 1), n - 2)
    n_pool = n - n_holdout
    n_fit = min(max(int(round((1.0 - calibration_fraction) * n_pool)), 1), n_pool - 1)
    if n_fit < len(names) + 1:
        raise ValueError(f"the training part would hold {n_fit} rows for {len(names)} input(s): at least "
                         f"{len(names) + 1} are needed to fit the {struct.name!r} structure -- a smaller "
                         "holdout_fraction, more history, or fewer inputs")

    order = np.arange(n) if split == "chronological" else np.random.default_rng(seed).permutation(n)
    fit_rows = order[:n_fit]
    cal_rows = order[n_fit:n_pool]
    hold_rows = order[n_pool:]

    train = {name: columns[name][fit_rows] for name in names}
    params = {str(k): float(v) for k, v in struct.fit(train, y[fit_rows]).items()}

    cal = {name: columns[name][cal_rows] for name in names}
    scores = np.abs(y[cal_rows] - np.asarray(struct.predict(cal, params), dtype=float))
    half_width = float(conformal_quantile(scores, 1.0 - level)) if scores.size else 0.0

    hold = {name: columns[name][hold_rows] for name in names}
    predicted = np.asarray(struct.predict(hold, params), dtype=float)
    observed = y[hold_rows]
    metrics = _metrics(observed, predicted, half_width=half_width, level=level, n_fit=int(fit_rows.size),
                       n_calibration=int(cal_rows.size))

    envelope = ValidityEnvelope.from_columns({name: columns[name][order[:n_pool]] for name in names},
                                             names, margin=envelope_margin)

    package = TwinPackage(
        structure=struct,
        params=params,
        inputs=names,
        target=target,
        envelope=envelope,
        validation=metrics,
        units={str(k): str(v) for k, v in (units or {}).items()},
        n_records=n,
    )
    if not package.usable:
        logger.warning("%s twin on '%s': holdout R2 %.3f is below %.2f -- built, but not publishable as usable",
                       struct.name, target, metrics.r2, MIN_R2_TO_PUBLISH)
    return package


def _record_columns(data: Any, names: Sequence[str], struct: Structure) -> dict[str, np.ndarray]:
    """The named columns of the record as float arrays of one length, or a ``ValueError`` saying what is wrong."""
    columns: dict[str, np.ndarray] = {}
    frame_columns = set(getattr(data, "columns", ())) if hasattr(data, "columns") else None
    for name in names:
        if frame_columns is not None and name in frame_columns:
            column = data[name]
            values = np.asarray(column.to_numpy() if hasattr(column, "to_numpy") else column, dtype=float)
        elif isinstance(data, Mapping):
            if name not in data:
                raise ValueError(f"column '{name}' is not in the record; it has {sorted(map(str, data))}")
            values = np.asarray(data[name], dtype=float)
        else:
            raise TypeError("data must be a mapping of column name to values or a pandas DataFrame, not "
                            f"{type(data).__name__}")
        values = values.reshape(-1)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"column '{name}' has {int((~np.isfinite(values)).sum())} missing or infinite "
                             "entr(ies): complete the record before building a twin on it")
        columns[name] = values
    lengths = {name: values.size for name, values in columns.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"the columns of the record have different lengths: {lengths}")
    if struct.positive:
        for name in names:
            if np.any(columns[name] <= 0.0):
                raise ValueError(f"the {struct.name!r} structure needs a strictly positive column, and '{name}' is "
                                 f"not: {struct.note}")
    return columns


def _metrics(observed: np.ndarray, predicted: np.ndarray, *, half_width: float, level: float, n_fit: int,
             n_calibration: int) -> ValidationMetrics:
    """Holdout RMSE, median MAPE, R^2 and interval coverage -- every statistic measured on the holdout only."""
    residual = np.asarray(observed, dtype=float) - np.asarray(predicted, dtype=float)
    n = int(residual.size)
    rmse = float(np.sqrt(np.mean(residual**2)))
    non_zero = observed != 0.0
    mape_median = (float(np.median(np.abs(residual[non_zero] / observed[non_zero])) * 100.0)
                   if bool(np.any(non_zero)) else float("nan"))
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((observed - observed.mean()) ** 2))
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 0.0 else (1.0 if ss_res == 0.0 else 0.0)
    coverage = float(np.mean(np.abs(residual) <= half_width))
    return ValidationMetrics(rmse=rmse, mape_median=mape_median, r2=float(r2), half_width=float(half_width),
                             coverage=coverage, level=float(level),
                             conformal_valid=bool(conformal_quantile_valid(n_calibration, 1.0 - level)),
                             n_fit=n_fit, n_calibration=n_calibration, n_holdout=n)
