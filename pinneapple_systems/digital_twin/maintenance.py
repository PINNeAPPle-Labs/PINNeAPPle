"""Physics-informed condition monitoring for rotating equipment: degradation state, alerts, RUL.

Where this lives, and why here
------------------------------
This module belongs to :mod:`pinneapple_systems.digital_twin` because that package already owns every piece the
problem is made of: the anomaly detectors and their score log (``monitoring/anomaly.py``), the health-indicator
series and the trend-based RUL estimator (``prognostics.py``), the sensor-failure modes and the decision cost matrix
(``benchmark.py``), and the streaming/conditioning layer the readings arrive through (``io``, ``conditioning``).
:mod:`pinneapple_systems.time_series` forecasts a series; :mod:`pinneapple_autolab` designs and qualifies
experiments. Neither of them owns *equipment condition*, so neither gets this. What the package did **not** have is a
single object that turns raw sensor readings of one machine into a condition state with an uncertainty, an alert
with its numbers, and an RUL that refuses when the data cannot support one -- that is what is added here.

What it does
------------
:class:`PumpConditionMonitor` consumes one reading at a time --
``flow`` [m3/s], ``p_suction``/``p_discharge`` [Pa] and ``vibration`` [mm/s RMS] -- and produces

1. a **degradation state**: the normalised wear coordinate ``u`` (0 = as commissioned, 1 = end of life) with its
   standard deviation, together with the drift ``du/dt`` and *its* standard deviation (a two-state Kalman filter on
   the wear measurement, :class:`DegradationState`);
2. **alerts**, each one carrying the rule that fired and the numbers behind it, in an append-only
   :class:`AuditTrail`;
3. an **RUL estimate with a stated validity**, and a refusal (``status="cannot_predict"``) with the reason whenever
   the record cannot support one -- never a number without it (:class:`RULView`).

Every number this module reports is attached to the split it came from; :func:`evaluate_chronological` only ever
scores a *chronological* holdout.

Physics: from a reading to a wear coordinate
--------------------------------------------
The equipment is a centrifugal pump on a fixed system. The health indicator is not a synthetic decay, it is the
head deficit at the measured flow::

    H_meas(t) = (p_discharge(t) - p_suction(t)) / (rho g) + (z_d - z_s)          [m]
    DI(t)     = 1 - H_meas(t) / H_cat(q_meas(t), wear=0)

``H_cat`` is the commissioned (catalogue) head curve, a quadratic through the catalogue points
(:func:`pinneapple_physics.closed_form.pump_npsh.fit_quadratic`); ``DI`` is therefore dimensionless and zero for a
new machine. The wear mechanism modelled is **impeller / wear-ring clearance growth**, whose first-order effect is a
head loss at equal flow -- the worn head curve is the commissioned one scaled by ``(1 - k_w w)``, with ``w`` the wear
coordinate and ``k_w`` (:attr:`PumpSpec.head_loss_per_wear`) a *stated* first-order coefficient, not a validated
correlation. Clearance growth itself follows **Archard's wear law** (volume removed proportional to sliding distance
under a constant load, Archard 1953), i.e. approximately linear in operating time, which is why the RUL section of
``prognostics`` is asked for a ``"linear"`` degradation path here.

The end of life is *computed from the pump and the system*, not declared in wear units: :meth:`PumpSpec.end_of_life`
solves, by bisection over the wear coordinate and with
:func:`pinneapple_physics.closed_form.pump_npsh.duty_point` for each candidate curve, the wear at which the duty-point
flow has dropped by ``flow_margin`` below the commissioned flow. The head deficit at that point is reported with it,
because on a steep system curve a small flow loss is a large head deficit and the reader must see both numbers.

The second channel, vibration velocity, is the mechanical signature: ISO 10816-3 gives the zone boundaries of an
industrial pump on rigid supports (A/B 2.3 mm/s, B/C 4.5 mm/s, C/D 7.1 mm/s RMS velocity) and the monitor takes the
A/B boundary as the healthy reference and B/C as the mechanical alarm. Vibration is a *corroborating* indication
here, not a second independent wear measurement: it responds to unbalance and bearing condition, so its rise is
reported alongside the hydraulic state and used in the audit trail, while the state estimate runs on the hydraulic
deficit, which has a physical model behind it.

Sensor faults are not degradation
---------------------------------
A reading that *lies* (a biased pressure transducer, a stuck flowmeter) must never be ingested as wear. Each channel
passes a guard before it reaches the filter (:class:`_ChannelGuard`): a value out of its declared envelope, a value
frozen for ``stuck_window`` readings, or a one-reading jump larger than the declared instrument limit **and** larger
than any wear this machine could physically accumulate in one sample period is a jump the wear model cannot explain.
The channel is quarantined; if the offset persists beyond what wear could produce over the same window, the monitor
raises a ``sensor_fault`` alert (with the offset and the limit that was exceeded) and keeps the channel out until it
returns. The degradation state is *held* while the hydraulic channel is out -- its uncertainty is inflated, its level
is not moved -- so a broken instrument never looks like a worn pump.

Honesty labels
--------------
``STAGE = "MVP"`` and ``VALIDATED = False``. Nothing here has been checked against a measured run-to-failure record
of a real machine; every number this module reports is a number about a *simulated* pump, or about whatever record the
caller supplies, and :data:`LIMITATIONS` travels with every report so that it cannot be separated from the result.
The equipment condition is *estimated*, not guaranteed: there is no warranty on an RUL, and
:class:`RULView` refuses rather than extrapolates when the state has no significant drift, too few points, or a fit
the ``prognostics`` module itself calls unreliable.

Example
-------
>>> from pinneapple_systems.digital_twin.maintenance import (
...     PumpConditionMonitor, example_pump, simulate_pump_wear)
>>> spec = example_pump()
>>> record, truth = simulate_pump_wear(spec, n_readings=1200, seed=3)
>>> monitor = PumpConditionMonitor(spec)
>>> report = monitor.run(record)
>>> report.state.level, report.state.level_sd, truth.level[-1]     # doctest: +SKIP
>>> report.rul.status, report.rul.reason                           # doctest: +SKIP
>>> [a.kind for a in report.alerts]                                # doctest: +SKIP

References
----------
Archard, J.F., "Contact and rubbing of flat surfaces", *Journal of Applied Physics* 24 (1953) 981-988 -- wear volume
    proportional to load and sliding distance.
ISO 10816-3:2009 (now ISO 20816-3:2022), *Mechanical vibration -- Evaluation of machine vibration by measurements on
    non-rotating parts -- Part 3: Industrial machines with nominal power above 15 kW* -- vibration zone boundaries used
    for the healthy reference and the mechanical alarm.
Coble, J. & Hines, J.W., "Applying the General Path Model to Estimation of Remaining Useful Life", *International
    Journal of Prognostics and Health Management* 2(1) (2011) -- the trend-to-threshold RUL the ``prognostics`` module
    implements for this one.
Kalman, R.E., "A new approach to linear filtering and prediction problems", *Journal of Basic Engineering* 82 (1960)
    35-45 -- the two-state filter that carries the wear level and its drift.
Karassik, I.J. et al., *Pump Handbook*, 3rd ed., McGraw-Hill, 2001, ch. 2 -- pump and system curves, duty point,
    clearance effects on head.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from pinneapple_physics.closed_form.pump_npsh import duty_point

from .prognostics import estimate_rul

__all__ = [
    "Alert",
    "AuditTrail",
    "Calibration",
    "ChronologicalEvaluation",
    "DegradationState",
    "LIMITATIONS",
    "MaintenanceReport",
    "MonitorConfig",
    "MonitorStep",
    "PumpConditionMonitor",
    "PumpSpec",
    "RULView",
    "STAGE",
    "SensorRecord",
    "VALIDATED",
    "WearTruth",
    "calibrate",
    "evaluate_chronological",
    "example_pump",
    "simulate_pump_wear",
]

G = 9.80665

STAGE = "MVP"
VALIDATED = False

LIMITATIONS: tuple[str, ...] = (
    "MVP, not validated: the estimator, the pump degradation model and the end-of-life criterion have not been "
    "checked against a measured run-to-failure record of a real machine. validated=False is not a formality.",
    "The wear-to-head relation (H_worn = (1 - k_w w) H_cat) is a stated first-order model with a coefficient chosen "
    "for the case, not a correlation fitted to clearance measurements. The wear coordinate is therefore normalised "
    "by the case's own end of life, and absolute wear in micrometres is not reported.",
    "The process and measurement noise of the Kalman filter are declared (measurement noise is estimated from the "
    "commissioning window); the reported standard deviations are conditional on those choices, and they are not a "
    "confidence statement about the physical wear of any particular machine.",
    "A slow instrument bias below the per-reading jump limit cannot be separated from fast wear by this monitor: "
    "the hydraulic channel and the pump model are one measurement of one quantity. Detecting it needs a second "
    "independent measurement of the head, which this MVP does not have.",
    "The RUL is a linear extrapolation to a computed end-of-life criterion. It assumes the degradation mechanism "
    "and its rate stay as observed, which is exactly what a real machine does not promise. It is a maintenance "
    "planning number with an interval, never a guarantee of remaining life.",
    "The baseline comes from the commissioning window and every level is measured against it: a window that is not "
    "healthy absorbs part of the wear and biases every later level low by about half of it. The monitor reports the "
    "wear it finds in its own window (calibration.window_contains_wear), but it cannot repair a baseline measured "
    "on the wrong run -- only a re-calibration on a known-healthy run can.",
    "Vibration is reported as a corroborating indication against the ISO 10816-3 zone boundaries for a class of "
    "machines; it is not used as an independent measurement of wear, and no bearing or rotor fault is diagnosed "
    "from it here.",
)


# ---------------------------------------------------------------------------
# Equipment: the pump and its system
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PumpSpec:
    """A centrifugal pump on a fixed system, in SI units, with the solidity of the case stated.

    Parameters
    ----------
    head_coef : (float, float, float)
        Commissioned head curve ``H_cat(q) = c0 + c1 q + c2 q**2`` [m], ``q`` in m3/s, from the catalogue points
        (:func:`pinneapple_physics.closed_form.pump_npsh.fit_quadratic` returns exactly this triplet).
    h_static : float
        Static head of the system [m].
    system_k : float
        Friction coefficient of the system curve, ``H_sys(q) = h_static + system_k q**2`` [s2/m5].
    q_max : float
        Upper bracket of the duty-point bisection [m3/s]; must be beyond shut-off flow of the worn curve.
    flow_margin : float
        End of life when the duty-point flow has dropped this fraction below the commissioned flow (default 5 %).
    head_loss_per_wear : float
        First-order coefficient of the wear-to-head model, ``H_worn(q) = (1 - head_loss_per_wear * w) H_cat(q)``.
    elevation_gain : float
        ``z_discharge - z_suction`` [m], added to the pressure head. Default 0.
    density : float
        Density of the pumped liquid [kg/m3]. Default 998.2 (water at 20 C).
    vibration_reference, vibration_alarm : float
        Healthy reference and alarm level of casing vibration velocity [mm/s RMS]. Defaults are the ISO 10816-3
        zone A/B and B/C boundaries for an industrial pump of 15 kW to 300 kW on rigid supports.
    vibration_full_scale : float
        Vibration rise this case attributes to one unit of the wear coordinate [mm/s]; used by the simulator and by
        the sensor guard to bound a plausible per-reading vibration jump.
    """

    head_coef: tuple[float, float, float]
    h_static: float
    system_k: float
    q_max: float
    flow_margin: float = 0.05
    head_loss_per_wear: float = 0.15
    elevation_gain: float = 0.0
    density: float = 998.2
    vibration_reference: float = 2.3
    vibration_alarm: float = 4.5
    vibration_full_scale: float = 3.0

    def __post_init__(self) -> None:
        if len(self.head_coef) != 3:
            raise ValueError("head_coef must be the (c0, c1, c2) of H = c0 + c1*q + c2*q**2")
        if not 0.0 < self.flow_margin < 1.0:
            raise ValueError("flow_margin must be in (0, 1)")
        if not 0.0 < self.head_loss_per_wear < 1.0:
            raise ValueError("head_loss_per_wear must be in (0, 1): it is the head loss per unit of wear")
        if self.q_max <= 0.0:
            raise ValueError("q_max must be positive")
        if self.vibration_alarm <= self.vibration_reference:
            raise ValueError("vibration_alarm must be above vibration_reference")
        if self.density <= 0.0:
            raise ValueError("density must be positive")

    # -- curves -----------------------------------------------------------------
    def head(self, q: float, wear: float = 0.0) -> float:
        """Head of the pump at flow ``q`` with the impeller at wear coordinate ``wear`` [m]."""
        c0, c1, c2 = self.head_coef
        return float((1.0 - self.head_loss_per_wear * wear) * (c0 + c1 * q + c2 * q * q))

    def system_head(self, q: float) -> float:
        """Head the system requires at flow ``q`` [m]."""
        return float(self.h_static + self.system_k * q * q)

    def duty_flow(self, wear: float = 0.0) -> float:
        """Duty-point flow of a pump at wear coordinate ``wear`` on this system [m3/s].

        Solved with :func:`pinneapple_physics.closed_form.pump_npsh.duty_point`; the worn head curve is the
        commissioned one scaled by ``1 - head_loss_per_wear * wear``.
        """
        scale = 1.0 - self.head_loss_per_wear * wear
        if scale <= 0.0:
            raise ValueError(f"wear {wear} is beyond the model: the head curve has no head left")
        coef = tuple(scale * c for c in self.head_coef)
        try:
            return float(duty_point(np.asarray(coef, dtype=float), self.h_static,
                                    lambda q: self.system_k * q * q, self.q_max))
        except ValueError:
            # the worn shut-off head is below the static head: the pump delivers nothing, which is a flow of zero
            # and not an error -- it is the far end of the wear range, past any end-of-life criterion
            return 0.0

    # -- the case's end of life -------------------------------------------------
    @property
    def design_flow(self) -> float:
        """Commissioned duty-point flow [m3/s]."""
        return self.duty_flow(0.0)

    @property
    def design_head(self) -> float:
        """Commissioned duty-point head [m]."""
        return self.head(self.design_flow, 0.0)

    def end_of_life(self) -> dict[str, float]:
        """Wear coordinate at which the duty-point flow falls ``flow_margin`` below the commissioned flow.

        Solved by bisection on the duty point of the worn curve, so the criterion is the pump and the system rather
        than a number in wear units. Returns the wear coordinate and, so the reader can see what it means, the head
        deficit and the vibration rise it implies.

        Raises
        ------
        ValueError
            When the commissioned pump cannot deliver the commissioned flow at all (a mis-specified case), or when
            the flow margin is not reached anywhere inside the modelled wear range (the case would need a wear
            coordinate beyond ``1 / head_loss_per_wear``, where the head curve has no head left).
        """
        q0 = self.design_flow
        if not math.isfinite(q0) or q0 <= 0.0:
            raise ValueError("the commissioned pump delivers no flow on this system: check head_coef and the system")
        target = (1.0 - self.flow_margin) * q0
        lo = 0.0
        hi = 0.95 / self.head_loss_per_wear
        c0 = self.head_coef[0]
        if c0 > self.h_static:                  # stop the bracket where the worn shut-off head meets the static head
            hi = min(hi, 0.99 * (1.0 - self.h_static / c0) / self.head_loss_per_wear)
        if self.duty_flow(hi) > target:
            raise ValueError(
                f"the duty flow has not dropped by {self.flow_margin:.0%} even at wear {hi:.3f} "
                f"(flow {self.duty_flow(hi):.6g} m3/s against a target of {target:.6g}): this case's system is too "
                f"steep or head_loss_per_wear too small for a flow-based end of life. Raise flow_margin, or lower "
                f"system_k, or use a head-based criterion explicitly."
            )
        for _ in range(200):          # bisection: duty_flow is continuous and decreasing in wear
            mid = 0.5 * (lo + hi)
            if self.duty_flow(mid) > target:
                lo = mid
            else:
                hi = mid
            if hi - lo < 1e-12:
                break
        wear = 0.5 * (lo + hi)
        return {"wear": float(wear),
                "flow": float(self.duty_flow(wear)),
                "design_flow": float(q0),
                "flow_loss": float(1.0 - self.duty_flow(wear) / q0),
                "head_deficit": float(self.head_loss_per_wear * wear),
                "head_at_design_flow": float(self.head(q0, wear)),
                "design_head": float(self.head(q0, 0.0)),
                "vibration_at_end_of_life": float(self.vibration_reference
                                                  + self.vibration_full_scale * wear)}

    def summary(self) -> dict[str, float]:
        """The case in numbers: design point, end of life and what it implies. Travels with every report."""
        eol = self.end_of_life()
        return {"design_flow_m3_s": self.design_flow, "design_head_m": self.design_head,
                "static_head_m": float(self.h_static), "flow_margin": float(self.flow_margin),
                "head_loss_per_wear": float(self.head_loss_per_wear),
                "end_of_life_wear": eol["wear"], "end_of_life_head_deficit": eol["head_deficit"],
                "end_of_life_flow_loss": eol["flow_loss"],
                "end_of_life_vibration_mm_s": eol["vibration_at_end_of_life"],
                "vibration_reference_mm_s": float(self.vibration_reference),
                "vibration_alarm_mm_s": float(self.vibration_alarm),
                "density_kg_m3": float(self.density)}


def example_pump() -> PumpSpec:
    """The pump the MVP's example and tests use: 52 m3/h at 31.7 m, friction-dominated system.

    Catalogue head curve through (0, 45 m), (36 m3/h, 31.6 m) and (72 m3/h, 0.2 m), fitted by
    :func:`pinneapple_physics.closed_form.pump_npsh.fit_quadratic` to ``45 - 4.0e4 q**2``; system ``5 m + 8.0e4 q**2``
    (a friction-dominated loop, which is the common industrial case and the one where clearance growth shows up as
    flow loss). ``head_loss_per_wear=0.15`` and a 5 % flow margin put the end of life at a ~11 % head deficit, which
    :meth:`PumpSpec.end_of_life` measures rather than assumes.
    """
    return PumpSpec(head_coef=(45.0, 0.0, -4.0e4), h_static=5.0, system_k=8.0e4, q_max=0.03)


# ---------------------------------------------------------------------------
# Sensor record
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SensorRecord:
    """One machine's readings, in SI units, at a uniform sample period.

    Attributes
    ----------
    time : np.ndarray, shape (N,)
        Reading times [s], strictly increasing.
    flow : np.ndarray, shape (N,)
        Volumetric flow [m3/s].
    p_suction, p_discharge : np.ndarray, shape (N,)
        Absolute pressures at the pump inlet and outlet flanges [Pa].
    vibration : np.ndarray, shape (N,)
        Casing vibration velocity, RMS [mm/s].
    """

    time: np.ndarray
    flow: np.ndarray
    p_suction: np.ndarray
    p_discharge: np.ndarray
    vibration: np.ndarray

    def __post_init__(self) -> None:
        for name in ("time", "flow", "p_suction", "p_discharge", "vibration"):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=np.float64))
        n = self.time.shape[0]
        if n < 2:
            raise ValueError(f"a record needs at least 2 readings, got {n}")
        for name in ("flow", "p_suction", "p_discharge", "vibration"):
            if getattr(self, name).shape != self.time.shape:
                raise ValueError(f"{name} has shape {getattr(self, name).shape}, time has {self.time.shape}")
        if np.any(np.diff(self.time) <= 0.0):
            raise ValueError("time must be strictly increasing: a record is in the order it was read")

    def __len__(self) -> int:
        return int(self.time.shape[0])

    @property
    def sample_period(self) -> float:
        """Mean sample period [s] of this record."""
        return float(np.mean(np.diff(self.time)))

    @property
    def channels(self) -> tuple[str, ...]:
        return ("flow", "p_suction", "p_discharge", "vibration")

    def slice(self, start: int, stop: int | None = None) -> SensorRecord:
        """Readings ``[start:stop]`` as a record of its own (the only way a split is taken in this module)."""
        stop = len(self) if stop is None else stop
        return SensorRecord(time=self.time[start:stop], flow=self.flow[start:stop],
                            p_suction=self.p_suction[start:stop], p_discharge=self.p_discharge[start:stop],
                            vibration=self.vibration[start:stop])

    def value(self, channel: str, i: int) -> float:
        return float(getattr(self, channel)[i])


@dataclass(frozen=True)
class WearTruth:
    """The simulated wear behind a record: what the monitor is scored against.

    ``level`` is the wear coordinate normalised by the case's end of life, i.e. the quantity the monitor estimates;
    1.0 is the end-of-life criterion, not a physical limit.
    """

    time: np.ndarray
    wear: np.ndarray
    level: np.ndarray
    flow: np.ndarray
    head: np.ndarray
    end_of_life_wear: float
    sample_period: float

    def to_dict(self) -> dict[str, Any]:
        return {"end_of_life_wear": self.end_of_life_wear, "sample_period": self.sample_period,
                "readings": int(self.level.shape[0]),
                "final_level": float(self.level[-1]), "final_wear": float(self.wear[-1]),
                "flow_loss_final": float(1.0 - self.flow[-1] / self.flow[0])}


# ---------------------------------------------------------------------------
# Degradation state and its estimator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DegradationState:
    """The estimated condition of the machine at one reading: wear level with its uncertainty, and the drift.

    Attributes
    ----------
    level : float
        Normalised wear coordinate ``u`` (0 = as commissioned, 1 = the case's computed end of life).
    level_sd : float
        Standard deviation of ``level`` from the filter covariance. It is conditional on the declared process and
        measurement noise (see :data:`LIMITATIONS`); it is not a physical confidence statement on its own.
    drift : float
        Estimated ``du/dt`` [1/s].
    drift_sd : float
        Standard deviation of ``drift`` [1/s], the quantity the RUL refusal is decided on.
    head_deficit : float
        The measured head deficit at the current flow, ``1 - H_meas/H_cat(q)`` [dimensionless].
    vibration : float
        The vibration velocity at this reading [mm/s], echoed for the audit trail.
    """

    time: float
    reading: int
    level: float
    level_sd: float
    drift: float
    drift_sd: float
    head_deficit: float
    vibration: float
    n_measurements: int
    n_rejected: int

    def interval(self, z: float = 1.96) -> tuple[float, float]:
        """Two-sided ``z``-sigma interval on ``level``, clipped at 0 (wear does not go negative)."""
        return (max(0.0, self.level - z * self.level_sd), self.level + z * self.level_sd)

    def drift_significant(self, z: float) -> bool:
        """Whether the drift is more than ``z`` standard deviations away from zero."""
        return bool(abs(self.drift) > z * self.drift_sd)

    def to_dict(self) -> dict[str, float]:
        lo, hi = self.interval()
        return {"time_s": self.time, "reading": self.reading, "level": self.level,
                "level_sd": self.level_sd, "level_interval": (lo, hi),
                "drift_per_s": self.drift, "drift_sd_per_s": self.drift_sd,
                "head_deficit": self.head_deficit, "vibration_mm_s": self.vibration,
                "n_measurements": self.n_measurements, "n_rejected": self.n_rejected}


class _WearKalman:
    """Two-state Kalman filter on the normalised wear: level and drift, random walk with a drifting rate.

    State ``x = [u, du/dreading]``; ``F = [[1, 1], [0, 1]]``; the measurement is ``u`` alone. The process noise is
    declared per reading (``q_level``, ``q_drift``), the measurement noise is the commissioning estimate unless the
    caller overrides it in :class:`MonitorConfig`. Units: the drift is per *reading* inside the filter and converted
    to per second when it is reported, so that the tuning does not silently depend on the sample period.
    """

    def __init__(self, *, q_level: float, q_drift: float, r: float) -> None:
        self.q = np.array([[q_level * q_level, 0.0], [0.0, q_drift * q_drift]], dtype=float)
        self.r = float(r * r)
        self.x = np.zeros(2, dtype=float)
        self.p = np.diag([1.0, 1e-6])        # diffuse prior on the level, vague on the drift
        self.started = False

    def predict(self) -> None:
        f = np.array([[1.0, 1.0], [0.0, 1.0]])
        self.x = f @ self.x
        self.p = f @ self.p @ f.T + self.q

    def innovation(self, y: float) -> tuple[float, float]:
        """Innovation ``y - H x-`` and its standard deviation, without updating."""
        return float(y - self.x[0]), float(math.sqrt(max(self.p[0, 0] + self.r, 1e-300)))

    def update(self, y: float) -> None:
        if not self.started:                 # first measurement: initialise the level on it
            self.x = np.array([y, 0.0])
            self.p = np.array([[self.r, 0.0], [0.0, 1e-6]])
            self.started = True
            return
        s = self.p[0, 0] + self.r
        k = self.p[:, 0] / s
        self.x = self.x + k * (y - self.x[0])
        self.p = self.p - np.outer(k, self.p[0, :])
        self.p = 0.5 * (self.p + self.p.T)   # keep it symmetric against round-off

    def hold(self, inflation: float = 1.0) -> None:
        """A reading that was not ingested: the state does not move, and the process noise of one reading is
        credited to its covariance -- the wear could have moved by that much while nobody measured it."""
        self.p = self.p + self.q * float(inflation)


# ---------------------------------------------------------------------------
# Calibration (commissioning window) -- the only data the monitor ever fits
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Calibration:
    """What the monitor learnt from the commissioning window, and where that window was.

    Attributes
    ----------
    head_deficit : float
        Median head deficit over the window, i.e. the *bias of the instruments at commissioning*. Subtracted from
        every later deficit, so a transducer offset at installation is not read as wear.
    head_deficit_scale : float
        Robust standard deviation of the deficit over the window (1.4826 x MAD), the measurement noise of the
        hydraulic channel.
    vibration, vibration_scale : float
        Median and robust deviation of the vibration channel over the same window.
    n_readings : int
        Readings used. **Every reading at or after this index was excluded from the fit** -- that is the whole point
        of :func:`calibrate`, and what :func:`evaluate_chronological` asserts.
    """

    head_deficit: float
    head_deficit_scale: float
    vibration: float
    vibration_scale: float
    n_readings: int
    period: float
    source: str = "commissioning"
    flow_scale: float = float("nan")
    p_suction_scale: float = float("nan")
    p_discharge_scale: float = float("nan")
    head_deficit_change: float = float("nan")

    def to_dict(self) -> dict[str, Any]:
        return {"head_deficit": self.head_deficit, "head_deficit_scale": self.head_deficit_scale,
                "vibration": self.vibration, "vibration_scale": self.vibration_scale,
                "flow_scale": self.flow_scale, "p_suction_scale": self.p_suction_scale,
                "p_discharge_scale": self.p_discharge_scale,
                "head_deficit_change": self.head_deficit_change,
                "n_readings": self.n_readings, "period_s": self.period, "source": self.source}


def _robust_scale(values: np.ndarray) -> float:
    """1.4826 x median absolute deviation -- a scale that a single excursion cannot inflate."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return float("nan")
    med = float(np.median(v))
    return float(1.4826 * np.median(np.abs(v - med)))


def _ols_slope(t: Sequence[float], y: Sequence[float]) -> tuple[float, float, float]:
    """Ordinary least squares ``y = a + b t``: returns ``(b, standard_error_of_b, R**2)``.

    The slope's standard error here is the usual OLS one, and it understates the true uncertainty of a *filtered*
    series because the filter's residuals are not independent; the trend refusal therefore also requires the slope
    to clear a physical floor (:attr:`MonitorConfig.drift_floor_per_reading`), not only this standard error.
    """
    tt = np.asarray(t, dtype=float)
    yy = np.asarray(y, dtype=float)
    n = tt.shape[0]
    if n < 3:
        return float("nan"), float("nan"), float("nan")
    design = np.column_stack([np.ones(n), tt])
    beta, *_ = np.linalg.lstsq(design, yy, rcond=None)
    resid = yy - design @ beta
    sse = float(resid @ resid)
    dof = n - 2
    sst = float(((yy - yy.mean()) ** 2).sum())
    r2 = 1.0 - sse / sst if sst > 1e-300 else 0.0
    xtx_inv = np.linalg.inv(design.T @ design)
    se = float(math.sqrt(max(sse / dof * xtx_inv[1, 1], 0.0)))
    return float(beta[1]), se, float(r2)


def _window_change(values: np.ndarray) -> float:
    """Median of the last third of a window minus the median of its first third.

    The check a commissioning window needs: a window that is *healthy* looks the same at its end as at its start, and
    a window that already contains wear does not. Medians of thirds are used, not a fitted slope, because the change
    over the window is what matters and a slope over a short window is dominated by the noise of its own fit.
    """
    v = np.asarray(values, dtype=float)
    if v.size < 6:
        return float("nan")
    third = max(1, v.size // 3)
    return float(np.median(v[-third:]) - np.median(v[:third]))


def head_deficit(spec: PumpSpec, flow: float, p_suction: float, p_discharge: float) -> float:
    """Head deficit ``1 - H_meas/H_cat(q)`` from one reading [dimensionless]; NaN when the reading is unusable.

    ``H_meas = (p_d - p_s)/(rho g) + (z_d - z_s)``. Returns NaN for a non-finite reading, for a non-positive flow
    (below the flowmeter's usable range) or where the commissioned curve has no head left, rather than a number the
    caller cannot use.
    """
    try:
        q = float(flow)
        dp = float(p_discharge) - float(p_suction)
    except (TypeError, ValueError):
        return float("nan")
    if not (math.isfinite(q) and math.isfinite(dp)) or q <= 0.0:
        return float("nan")
    h_meas = dp / (spec.density * G) + spec.elevation_gain
    h_cat = spec.head(q, 0.0)
    if not math.isfinite(h_meas) or h_cat <= 0.0:
        return float("nan")
    return float(1.0 - h_meas / h_cat)


def calibrate(record: SensorRecord, spec: PumpSpec, *, stop: int | None = None,
              source: str = "commissioning") -> Calibration:
    """Measure the commissioning baseline on ``record[:stop]`` and *nothing after it*.

    The monitor takes from here only what a commissioning run can give: the instrument offsets (median deficit,
    median vibration) and the noise scale of each channel. Every threshold that decides an alert comes from the pump
    or from :class:`MonitorConfig`, never from the record, so the baseline is the single fitted object and its window
    is the single thing a chronological split has to guard.

    ``head_deficit_change`` is the check on the window itself: a commissioning window that already contains wear
    absorbs part of it into the baseline and biases every later level low by roughly half of what it absorbed. The
    monitor reports it (``calibration.window_contains_wear``) rather than pretending the window was healthy.
    """
    stop = len(record) if stop is None else int(stop)
    if stop < 2:
        raise ValueError(f"a calibration needs at least 2 readings, got {stop}")
    window = record.slice(0, stop)
    d = np.array([head_deficit(spec, window.flow[i], window.p_suction[i], window.p_discharge[i])
                  for i in range(len(window))])
    finite = np.isfinite(d)
    if finite.sum() < 2:
        raise ValueError("no usable head deficit in the calibration window: check the pressures and the head curve")
    return Calibration(head_deficit=float(np.median(d[finite])),
                       head_deficit_scale=float(_robust_scale(d[finite])),
                       vibration=float(np.nanmedian(window.vibration)),
                       vibration_scale=float(_robust_scale(window.vibration)),
                       n_readings=int(stop), period=window.sample_period, source=source,
                       flow_scale=float(_robust_scale(window.flow)),
                       p_suction_scale=float(_robust_scale(window.p_suction)),
                       p_discharge_scale=float(_robust_scale(window.p_discharge)),
                       head_deficit_change=float(_window_change(d[finite])))


# ---------------------------------------------------------------------------
# Alerts and the audit trail
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Alert:
    """One alert, with the rule that fired and the numbers it fired on. Never a message without numbers."""

    kind: Literal["degradation", "sensor_fault", "recovered", "calibration"]
    severity: Literal["info", "warning", "critical"]
    time: float
    reading: int
    rule: str
    message: str
    numbers: Mapping[str, float] = field(default_factory=dict)
    channel: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "severity": self.severity, "time_s": self.time,
                "reading": self.reading, "rule": self.rule, "message": self.message,
                "channel": self.channel, "numbers": {k: float(v) for k, v in self.numbers.items()}}


class AuditTrail:
    """Append-only record of every alert, in the order it was raised.

    The trail is the evidence: it carries the alert, the monitor configuration that produced it and the calibration
    it was based on, so that a later reader can say *why* the machine was flagged and with which numbers. It is not
    editable -- only :meth:`append` exists -- and :meth:`to_dict` is what a maintenance log or a report stores.
    """

    def __init__(self, *, config: MonitorConfig | None = None,
                 calibration: Calibration | None = None) -> None:
        self._alerts: list[Alert] = []
        self._config = config
        self._calibration = calibration

    def append(self, alert: Alert) -> Alert:
        self._alerts.append(alert)
        return alert

    def __len__(self) -> int:
        return len(self._alerts)

    def __iter__(self):
        return iter(self._alerts)

    def __getitem__(self, i: int) -> Alert:
        return self._alerts[i]

    @property
    def alerts(self) -> tuple[Alert, ...]:
        return tuple(self._alerts)

    def of_kind(self, kind: str) -> tuple[Alert, ...]:
        return tuple(a for a in self._alerts if a.kind == kind)

    def set_calibration(self, calibration: Calibration) -> None:
        """Record the calibration the alerts are based on (set once, when the commissioning window is measured)."""
        self._calibration = calibration

    def to_dict(self) -> dict[str, Any]:
        return {"entries": [a.to_dict() for a in self._alerts],
                "count": len(self._alerts),
                "config": (self._config.to_dict() if self._config is not None else None),
                "calibration": (self._calibration.to_dict() if self._calibration is not None else None),
                "stage": STAGE, "validated": VALIDATED}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MonitorConfig:
    """Thresholds, filter tuning and guard limits. Everything the monitor needs before it sees a reading.

    The alert levels are fractions of the case's computed end of life: ``warn_level=0.5`` is half of the useful wear
    margin left, ``alarm_level=0.8`` leaves a fifth. They are declared engineering thresholds for this MVP, not
    measured optimums, and they are the same for every record so nothing about them can leak from a holdout.

    ``calibration_wear_tolerance`` is how much of the wear range the commissioning window may itself contain before
    the monitor says the window was not a healthy one (``calibration.window_contains_wear``).

    ``min_life_readings`` is the fastest this monitor believes this machine *can* wear out: it sets the per-reading
    jump that a wear model can explain, and therefore the jump above which a channel is treated as an instrument
    fault rather than fast degradation. ``drift_floor_per_reading`` is the slowest wear it will extrapolate at all:
    1e-4 of the wear range per reading is a life of 10 000 readings, and anything slower is reported as "no
    measurable wear" rather than as a very long remaining life.
    """

    warn_level: float = 0.5
    alarm_level: float = 0.8
    clear_level: float = 0.35
    min_life_readings: int = 300
    rul_every: int = 25
    rul_min_points: int = 25
    rul_window: int = 400
    rul_confidence: float = 0.90
    drift_significance: float = 3.0
    drift_floor_per_reading: float = 1e-4
    process_noise_level: float = 0.004
    process_noise_drift: float = 5e-5
    measurement_noise: float | None = None
    innovation_gate: float = 4.0
    stuck_window: int = 10
    stuck_tolerance: float = 1e-12
    confirm_after: int = 5
    recover_after: int = 30
    fault_offset_sigmas: float = 3.0    # offsets above this many (per-window) sigmas are called a fault
    pressure_jump_fraction: float = 0.03      # of the pressure head at the design point (about 4 sigma here)
    flow_jump_fraction: float = 0.05          # of the design flow
    vibration_jump_fraction: float = 0.30     # of (alarm - reference)
    hold_inflation: float = 1.0
    calibration_wear_tolerance: float = 0.05   # of the wear range: more than this in the baseline is reported
    burn_in: int = 40

    def __post_init__(self) -> None:
        if not 0.0 < self.warn_level < self.alarm_level:
            raise ValueError("the levels must satisfy 0 < warn_level < alarm_level")
        if not 0.0 <= self.clear_level < self.warn_level:
            raise ValueError("clear_level must be below warn_level (it is the hysteresis that re-arms the alert)")
        if self.min_life_readings < 1:
            raise ValueError("min_life_readings must be positive")
        if self.rul_min_points < 2:
            raise ValueError("rul_min_points must be at least 2")
        if self.drift_significance <= 0.0:
            raise ValueError("drift_significance must be positive")
        if self.drift_floor_per_reading <= 0.0:
            raise ValueError("drift_floor_per_reading must be positive")
        if self.rul_window < 3:
            raise ValueError("rul_window must be at least 3 readings")
        if self.stuck_window < 2:
            raise ValueError("stuck_window must be at least 2")

    @property
    def max_level_per_reading(self) -> float:
        """The largest rise of the normalised wear in one reading that this monitor treats as wear, not as a fault."""
        return 4.0 / float(self.min_life_readings)

    def to_dict(self) -> dict[str, Any]:
        out = {k: getattr(self, k) for k in self.__dataclass_fields__}
        out["max_level_per_reading"] = self.max_level_per_reading
        return out


# ---------------------------------------------------------------------------
# RUL with a stated validity
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RULView:
    """An RUL estimate *or* the reason there is none. There is no third state and no number without a status.

    Attributes
    ----------
    status : {"ok", "cannot_predict", "at_end_of_life"}
        ``"cannot_predict"`` means exactly that: :attr:`readings_to_failure` is ``None`` and :attr:`reason` says
        what the data could not support. ``"at_end_of_life"`` is the estimate of a machine already past the
        criterion, and it is not a prediction either.
    readings_to_failure, seconds_to_failure : float or None
        Point estimate, in readings and in seconds, only when ``status == "ok"``.
    interval : (float, float) or None
        The ``rul_confidence`` interval of ``prognostics.estimate_rul`` on the same quantity, in readings.
    reason : str
        Why there is no estimate (empty when ``status == "ok"``).
    """

    status: Literal["ok", "cannot_predict", "at_end_of_life"]
    readings_to_failure: float | None
    seconds_to_failure: float | None
    interval: tuple[float, float] | None
    reason: str
    n_points: int
    window: int = 0
    drift: float = float("nan")
    drift_sd: float = float("nan")
    fit_quality: float = float("nan")
    level: float = float("nan")

    @property
    def has_estimate(self) -> bool:
        return self.status == "ok" and self.readings_to_failure is not None

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "readings_to_failure": self.readings_to_failure,
                "seconds_to_failure": self.seconds_to_failure, "interval_readings": self.interval,
                "reason": self.reason, "n_points": self.n_points, "window": self.window,
                "drift_per_s": self.drift,
                "drift_sd_per_s": self.drift_sd, "fit_quality": self.fit_quality, "level": self.level,
                "stage": STAGE, "validated": VALIDATED}


# ---------------------------------------------------------------------------
# Channel guard
# ---------------------------------------------------------------------------

class _ChannelGuard:
    """Per-channel instrument checks: envelope, freeze, jump, quarantine and confirmation.

    A jump the wear model cannot explain does not get ingested and does not get forgotten: the channel is
    quarantined, and the decision between *a spike* (the offset is gone a few readings later), *fast but real
    degradation* (a persistent offset the machine could have worn) and *a broken instrument* (a persistent offset it
    could not) is taken on the median of the window after it, not on the single reading that triggered it -- one
    sample cannot tell a 4-sigma noise excursion from a step.

    Verdicts: ``"ok"``, ``"missing"``, ``"out_of_range"``, ``"stuck"``, ``"jump"`` (the reading that tripped the
    guard) and ``"quarantined"`` (every reading while the channel is held out).
    """

    def __init__(self, name: str, *, jump_limit: float, stuck_window: int, stuck_tolerance: float,
                 confirm_after: int, recover_after: int, low: float = -math.inf,
                 high: float = math.inf) -> None:
        self.name = name
        self.jump_limit = float(jump_limit)
        # the offset the channel has to come back inside before monitoring resumes on it; the monitor replaces it
        # with the offset tolerance its own noise justifies, once the commissioning window has been measured
        self.release_tolerance = float(jump_limit)
        self.stuck_window = int(stuck_window)
        self.stuck_tolerance = float(stuck_tolerance)
        self.confirm_after = int(confirm_after)
        self.recover_after = int(recover_after)
        self.low, self.high = float(low), float(high)
        self.just_recovered = False
        self._recent: list[float] = []
        self._reference: float | None = None      # median of the window before the jump
        self._after: list[float] = []                # values since the jump
        self._suspect_since: int | None = None
        self._frozen = False

    def _median(self, values: Sequence[float]) -> float:
        return float(np.median(np.asarray(values, dtype=float)))

    @property
    def quarantined(self) -> bool:
        return self._suspect_since is not None

    def offset(self) -> float | None:
        """Median offset of the quarantined channel against its pre-jump reference, once the window is full."""
        if not self.quarantined or len(self._after) < self.confirm_after:
            return None
        return self._median(self._after) - float(self._reference or 0.0)

    def _release(self, value: float) -> None:
        self._suspect_since = None
        self._after = []
        self._reference = None
        self._recent = [value]
        self.just_recovered = True

    def force_quarantine(self, i: int) -> bool:
        """Hold the channel out from reading ``i`` on, as if it had tripped its own jump limit.

        Used when the *derived* quantity (the head deficit, or the wear level) jumped in a way this machine cannot
        wear: the reading is not ingested, and the channel goes through the same confirmation window as a raw
        jump, so the monitor still has to show that the offset persisted before it calls the instrument faulty.
        Returns ``True`` when the channel could be quarantined (it needs a window to compare against).
        """
        if self.quarantined or not self._recent:
            return False
        self._reference = self._median(self._recent)
        self._suspect_since = int(i)
        self._after = []
        return True

    def verdict(self, i: int, value: float) -> str:
        """Check one reading and update the guard. Returns the verdict name."""
        self.just_recovered = False
        if not math.isfinite(value):
            return "missing"
        if value < self.low or value > self.high:
            return "out_of_range"
        if self.quarantined:
            self._after.append(value)
            offset = self.offset()
            if (offset is not None and abs(offset) <= self.release_tolerance
                    and len(self._after) >= self.recover_after):
                self._release(value)      # the offset has come back: a spike, or a reading that recovered
                return "ok"
            return "quarantined"

        if self._recent:
            frozen = (len(self._recent) >= self.stuck_window
                      and max(self._recent) - min(self._recent) <= self.stuck_tolerance
                      and abs(value - self._recent[-1]) <= self.stuck_tolerance)
            if frozen and not self._frozen:
                self._frozen = True
                self._recent = (self._recent + [value])[-self.stuck_window:]
                return "stuck"
            if not frozen and self._frozen:
                self._frozen = False
                self.just_recovered = True
            if abs(value - self._recent[-1]) > self.jump_limit:
                self._reference = self._median(self._recent)
                self._suspect_since = int(i)
                self._after = [value]
                return "jump"
        self._recent = (self._recent + [value])[-self.stuck_window:]
        return "ok"


# ---------------------------------------------------------------------------
# Steps and report
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MonitorStep:
    """What one reading produced: the state, whether it was ingested, the alerts and (sometimes) the RUL."""

    reading: int
    time: float
    state: DegradationState | None
    measurement: float | None
    accepted: bool
    alerts: tuple[Alert, ...] = ()
    rul: RULView | None = None
    channel_verdicts: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class MaintenanceReport:
    """The monitor's answer for a machine, with the labels and the limitations attached to it."""

    state: DegradationState | None
    rul: RULView
    alerts: tuple[Alert, ...]
    audit: Mapping[str, Any]
    calibration: Calibration | None
    spec: Mapping[str, float]
    readings: int
    channel_verdicts: Mapping[str, int] = field(default_factory=dict)
    stage: str = STAGE
    validated: bool = VALIDATED
    limitations: tuple[str, ...] = LIMITATIONS

    def to_dict(self) -> dict[str, Any]:
        return {"state": (self.state.to_dict() if self.state is not None else None),
                "rul": self.rul.to_dict(),
                "alerts": [a.to_dict() for a in self.alerts],
                "audit": dict(self.audit),
                "calibration": (self.calibration.to_dict() if self.calibration is not None else None),
                "spec": dict(self.spec), "readings": self.readings,
                "channel_verdicts": dict(self.channel_verdicts),
                "stage": self.stage, "validated": self.validated,
                "limitations": list(self.limitations)}


# ---------------------------------------------------------------------------
# The monitor
# ---------------------------------------------------------------------------

class PumpConditionMonitor:
    """Sensor readings in, degradation state and alerts out, for one pump on one system.

    The monitor is causal by construction: :meth:`observe` uses the reading it is given and the history before it,
    never a later reading, so the same object scores a record in the order the plant produced it -- which is the only
    honest way to measure detection delay.

    Parameters
    ----------
    spec : PumpSpec
        The machine and its system; every physical number comes from here.
    config : MonitorConfig, optional
        Thresholds, filter tuning and guard limits.
    calibration : Calibration, optional
        The commissioning baseline. Give it explicitly when the baseline must come from a window that a holdout
        must not touch (that is what :func:`evaluate_chronological` does); when it is omitted, :meth:`run` measures
        it on the first ``config.burn_in`` readings and monitoring starts after them.

    Example
    -------
    >>> spec = example_pump()                                     # doctest: +SKIP
    >>> m = PumpConditionMonitor(spec)                            # doctest: +SKIP
    >>> for i, t in enumerate(record.time):                       # doctest: +SKIP
    ...     step = m.observe(t, flow=record.flow[i], p_suction=record.p_suction[i],
    ...                      p_discharge=record.p_discharge[i], vibration=record.vibration[i])
    """

    def __init__(self, spec: PumpSpec, config: MonitorConfig | None = None, *,
                 calibration: Calibration | None = None) -> None:
        self.spec = spec
        self.config = config or MonitorConfig()
        self.calibration = calibration
        self._eol = spec.end_of_life()
        self._wear_scale = float(spec.head_loss_per_wear * self._eol["wear"])   # deficit per unit of level
        self._sigma = self._noise_from(calibration)
        self._filter = _WearKalman(q_level=self.config.process_noise_level,
                                   q_drift=self.config.process_noise_drift, r=self._sigma)
        self._audit = AuditTrail(config=self.config, calibration=calibration)
        self._steps: list[MonitorStep] = []
        self._history_t: list[float] = []
        self._history_level: list[float] = []
        self._state: DegradationState | None = None
        self._n_measurements = 0
        self._n_rejected = 0
        self._zone = "normal"        # "normal" | "warned" | "alarmed", with hysteresis
        self._per_reading_limit = self.config.max_level_per_reading * self._wear_scale   # in deficit units
        head = self.spec.design_head
        guards = {
            "flow": (self.config.flow_jump_fraction * self.spec.design_flow,
                     max(0.0, 0.05 * self.spec.design_flow), 3.0 * self.spec.design_flow),
            "p_suction": (self.config.pressure_jump_fraction * head * self.spec.density * G,
                          0.0, 5.0 * head * self.spec.density * G),
            "p_discharge": (self.config.pressure_jump_fraction * head * self.spec.density * G,
                            0.0, 5.0 * head * self.spec.density * G),
            "vibration": (self.config.vibration_jump_fraction * (self.spec.vibration_alarm
                                                                - self.spec.vibration_reference),
                          0.0, 10.0 * self.spec.vibration_alarm),
        }
        self._guards = {
            name: _ChannelGuard(name, jump_limit=jump, stuck_window=self.config.stuck_window,
                                stuck_tolerance=self.config.stuck_tolerance,
                                confirm_after=self.config.confirm_after,
                                recover_after=self.config.recover_after, low=lo, high=hi)
            for name, (jump, lo, hi) in guards.items()
        }
        for name, guard in self._guards.items():
            guard.release_tolerance = self._offset_tolerance(name)
        self._reported_faults: set[tuple[str, str]] = set()
        self._index_offset = 0
        self._note_calibration_health()
        self._hydraulic_suspended = False

    # -- construction helpers ---------------------------------------------------
    def _noise_from(self, calibration: Calibration | None) -> float:
        """Measurement noise of the level, in normalised wear units."""
        if self.config.measurement_noise is not None:
            return float(self.config.measurement_noise)
        if calibration is None:
            return 0.05          # a starting value until the commissioning window is measured
        scale = calibration.head_deficit_scale
        if not math.isfinite(scale) or scale <= 0.0:
            return 0.05
        return float(max(scale / self._wear_scale, 1e-6))

    def _refit_noise(self, calibration: Calibration) -> None:
        self.calibration = calibration
        sigma = self._noise_from(calibration)
        if sigma != self._sigma:
            self._sigma = sigma
            self._filter.r = float(sigma * sigma)
        for name, guard in self._guards.items():
            guard.release_tolerance = self._offset_tolerance(name)
        self._note_calibration_health()

    def _note_calibration_health(self) -> None:
        """Say out loud when the commissioning window was not healthy: it biases every level that follows."""
        cal = self.calibration
        if cal is None or not math.isfinite(cal.head_deficit_change):
            return
        contained = abs(cal.head_deficit_change) / self._wear_scale
        if contained <= self.config.calibration_wear_tolerance:
            return
        self._audit.append(Alert(
            kind="calibration", severity="warning", time=cal.n_readings * cal.period,
            reading=max(0, cal.n_readings - 1), rule="calibration.window_contains_wear",
            channel=None,
            message=(f"the commissioning window already contains {contained:.1%} of the wear range: the baseline "
                     f"has absorbed part of it and every later level is biased low by about half of that. Re-"
                     f"calibrate on a known-healthy run"),
            numbers={"contained_level": contained, "head_deficit_change": cal.head_deficit_change,
                     "tolerance": self.config.calibration_wear_tolerance,
                     "n_readings": float(cal.n_readings)}))

    # -- provider state ---------------------------------------------------------
    @property
    def state(self) -> DegradationState | None:
        return self._state

    @property
    def audit(self) -> AuditTrail:
        return self._audit

    @property
    def steps(self) -> tuple[MonitorStep, ...]:
        return tuple(self._steps)

    @property
    def warnings(self) -> int:
        return len(self._audit.of_kind("degradation"))

    # -- the reading loop -------------------------------------------------------
    def observe(self, time: float, *, flow: float, p_suction: float, p_discharge: float,
                vibration: float) -> MonitorStep:
        """Feed one reading and get back the state, the alerts it raised and (every ``rul_every``) the RUL."""
        i = self._index_offset + len(self._steps)
        alerts: list[Alert] = []
        values = {"flow": float(flow), "p_suction": float(p_suction),
                  "p_discharge": float(p_discharge), "vibration": float(vibration)}
        verdicts = {name: self._guards[name].verdict(i, values[name]) for name in values}
        alerts.extend(self._sensor_alerts(i, float(time), values, verdicts))

        hydraulic_ok = verdicts["flow"] == "ok" and verdicts["p_discharge"] == "ok" and \
            verdicts["p_suction"] == "ok"

        # -- the wear measurement of this reading
        measurement: float | None = None
        deficit = head_deficit(self.spec, flow, p_suction, p_discharge) if hydraulic_ok else float("nan")
        if hydraulic_ok and math.isfinite(deficit):
            base = self.calibration.head_deficit if self.calibration is not None else 0.0
            level = (deficit - base) / self._wear_scale
            if self._state is None:
                measurement = float(level)
            else:
                jump = abs(level - self._state.level)
                gate = self.config.innovation_gate * math.hypot(max(self._state.level_sd, self._sigma),
                                                               self._sigma)
                if jump > gate:
                    alerts.append(Alert(
                        kind="sensor_fault", severity="info", time=float(time), reading=i,
                        rule="hydraulic.jump", channel="p_discharge",
                        message=(f"the head deficit moved {jump:.3f} of the wear range in one reading, beyond "
                                 f"{gate:.3f} of its own uncertainty; the reading is held out rather than "
                                 f"ingested as wear"),
                        numbers={"level_reading": level, "level_state": self._state.level, "jump": jump,
                                 "gate": gate,
                                 "wear_possible_in_one_reading": self._per_reading_limit}))
                    for name in ("p_discharge", "p_suction"):
                        self._guards[name].force_quarantine(i)
                    hydraulic_ok = False
                else:
                    measurement = float(level)
        self._hydraulic_suspended = not hydraulic_ok

        # -- filter. A reading that was not ingested does not move the state forward either: the wear is *held*
        # where it was last measured and only its uncertainty grows, so a broken instrument can never look like a
        # machine that kept wearing while nobody was looking.
        if measurement is not None:
            self._filter.predict()
            self._filter.update(measurement)
            self._n_measurements += 1
        else:
            self._filter.hold(self.config.hold_inflation)
            self._n_rejected += 1

        period = self._last_period(time)
        level_now = float(np.clip(self._filter.x[0], 0.0, 10.0))
        self._state = DegradationState(
            time=float(time), reading=i, level=level_now,
            level_sd=float(math.sqrt(max(self._filter.p[0, 0], 0.0))),
            drift=float(self._filter.x[1] / period) if period > 0 else float("nan"),
            drift_sd=float(math.sqrt(max(self._filter.p[1, 1], 0.0)) / period) if period > 0 else float("nan"),
            head_deficit=float(deficit - (self.calibration.head_deficit if self.calibration else 0.0))
            if math.isfinite(deficit) else float("nan"),
            vibration=values["vibration"],
            n_measurements=self._n_measurements, n_rejected=self._n_rejected)
        self._history_t.append(float(time))
        self._history_level.append(level_now)

        # -- degradation alerts, with hysteresis so one excursion is one alert
        alerts.extend(self._degradation_alerts(self._state))

        # -- RUL every rul_every readings
        rul: RULView | None = None
        if i % max(1, self.config.rul_every) == 0:
            rul = self.rul_view()
        step = MonitorStep(reading=i, time=float(time), state=self._state, measurement=measurement,
                           accepted=not self._hydraulic_suspended, alerts=tuple(alerts), rul=rul,
                           channel_verdicts=dict(verdicts))
        for alert in alerts:
            self._audit.append(alert)
        self._steps.append(step)
        return step

    def _channel_noise(self, name: str) -> float:
        """Robust per-reading noise of a channel, from the commissioning window when there is one."""
        if self.calibration is not None:
            scale = getattr(self.calibration, f"{name}_scale", float("nan"))
            if math.isfinite(scale) and scale > 0.0:
                return float(scale)
        return max(self._guards[name].jump_limit / 4.0, 1e-12)

    def _sensor_alerts(self, i: int, time: float, values: Mapping[str, float],
                       verdicts: Mapping[str, str]) -> list[Alert]:
        """Turn the channel guards' verdicts into alerts -- one alert per event, never one per reading.

        A reading that tripped a guard is reported at ``info`` (it was held out); a *confirmed* offset is reported
        at ``warning`` as a sensor fault, with the offset and the tolerance it exceeded. The confirmation matters:
        one reading can be a noise excursion, and only a persistent offset that the instrument's own noise cannot
        explain is called a broken channel.
        """
        cfg = self.config
        out: list[Alert] = []
        for name, verdict in verdicts.items():
            guard = self._guards[name]
            if verdict == "missing":
                out.append(Alert(kind="sensor_fault", severity="info", time=time, reading=i,
                                 rule="sensor.missing", channel=name,
                                 message=f"{name} reading is not a finite number; the condition estimate skips it",
                                 numbers={"value": values[name]}))
            elif verdict == "out_of_range":
                out.append(Alert(kind="sensor_fault", severity="warning", time=time, reading=i,
                                 rule="sensor.out_of_range", channel=name,
                                 message=f"{name} reading is outside its declared envelope; the estimate skips it",
                                 numbers={"value": values[name], "low": guard.low, "high": guard.high}))
            elif verdict == "stuck":
                out.append(Alert(kind="sensor_fault", severity="warning", time=time, reading=i,
                                 rule="sensor.stuck", channel=name,
                                 message=(f"{name} has repeated the same value for {cfg.stuck_window} readings: a "
                                          f"frozen channel is not a steady machine"),
                                 numbers={"value": values[name], "window": float(cfg.stuck_window),
                                          "tolerance": cfg.stuck_tolerance}))
            elif verdict == "jump":
                out.append(Alert(kind="sensor_fault", severity="info", time=time, reading=i,
                                 rule="sensor.jump", channel=name,
                                 message=(f"{name} moved further in one reading than its own limit "
                                          f"{guard.jump_limit:.4g}; the channel is held out while the offset is "
                                          f"confirmed"),
                                 numbers={"value": values[name], "jump_limit": guard.jump_limit}))
            elif verdict == "quarantined":
                offset = guard.offset()
                key = (name, "sustained_offset")
                if offset is not None and key not in self._reported_faults:
                    tolerance = self._offset_tolerance(name)
                    if abs(offset) > tolerance:
                        self._reported_faults.add(key)
                        out.append(Alert(
                            kind="sensor_fault", severity="warning", time=time, reading=i,
                            rule="sensor.sustained_offset", channel=name,
                            message=(f"{name} has held a {offset:+.4g} offset for {cfg.confirm_after} readings -- "
                                     f"beyond the {tolerance:.4g} its own noise can explain. That is an instrument "
                                     f"fault or a change in the system the monitor was calibrated on; either way it "
                                     f"is NOT ingested as degradation"),
                            numbers={"offset": offset, "tolerance": tolerance,
                                     "noise": self._channel_noise(name),
                                     "window": float(cfg.confirm_after),
                                     "quarantine_readings": float(i - (guard._suspect_since or i))}))
            elif verdict == "ok" and guard.just_recovered:
                for key in [k for k in self._reported_faults if k[0] == name]:
                    self._reported_faults.discard(key)
                out.append(Alert(kind="recovered", severity="info", time=time, reading=i,
                                 rule="sensor.recovered", channel=name,
                                 message=f"{name} is readable again; the condition estimate resumes on it",
                                 numbers={"value": values[name]}))
        return out

    def _offset_tolerance(self, name: str) -> float:
        """Offset a healthy channel can show over the confirmation window: its noise, and any wear it carries."""
        cfg = self.config
        noise_term = cfg.fault_offset_sigmas * self._channel_noise(name) / math.sqrt(float(cfg.confirm_after))
        if name == "vibration":         # vibration does rise with wear, so a rise is not automatically a fault
            wear_term = self.spec.vibration_full_scale * cfg.max_level_per_reading * float(cfg.confirm_after)
            return float(noise_term + wear_term)
        return float(noise_term)

    def _last_period(self, time: float) -> float:
        if len(self._history_t) == 0:
            return float(self.calibration.period) if self.calibration is not None else 1.0
        dt = float(time) - self._history_t[-1]
        return dt if dt > 0 else (float(self.calibration.period) if self.calibration is not None else 1.0)

    def _degradation_alerts(self, state: DegradationState) -> list[Alert]:
        cfg = self.config
        out: list[Alert] = []
        level = state.level
        numbers = {"level": level, "level_sd": state.level_sd,
                   "level_interval_low": state.interval()[0], "level_interval_high": state.interval()[1],
                   "warn_level": cfg.warn_level, "alarm_level": cfg.alarm_level,
                   "head_deficit": state.head_deficit, "vibration_mm_s": state.vibration,
                   "drift_per_s": state.drift, "drift_sd_per_s": state.drift_sd,
                   "n_measurements": float(state.n_measurements)}
        if level >= cfg.alarm_level and self._zone != "alarmed":
            self._zone = "alarmed"
            out.append(Alert(kind="degradation", severity="critical", time=state.time, reading=state.reading,
                             rule="wear.at_alarm_level",
                             message=(f"wear estimate {level:.3f} of the range to end of life (alarm at "
                                      f"{cfg.alarm_level:.2f}); plan the overhaul now"),
                             numbers=dict(numbers)))
        elif level >= cfg.warn_level and self._zone == "normal":
            self._zone = "warned"
            out.append(Alert(kind="degradation", severity="warning", time=state.time, reading=state.reading,
                             rule="wear.at_warn_level",
                             message=(f"wear estimate {level:.3f} of the range to end of life (warn at "
                                      f"{cfg.warn_level:.2f})"),
                             numbers=dict(numbers)))
        elif level < cfg.clear_level and self._zone != "normal":
            self._zone = "normal"
            out.append(Alert(kind="recovered", severity="info", time=state.time, reading=state.reading,
                             rule="wear.below_clear_level",
                             message=(f"wear estimate {level:.3f} is back below {cfg.clear_level:.2f}; the alert is "
                                      f"re-armed"),
                             numbers=dict(numbers)))
        return out

    # -- RUL --------------------------------------------------------------------
    def rul_view(self) -> RULView:
        """The RUL estimate of the state so far, or the reason there is none.

        Delegates to :func:`rul_from_history`, which is the one place the estimate is computed, so a checkpoint of
        an evaluation and an in-line estimate can never disagree.
        """
        return rul_from_history(self._history_t, self._history_level, self._state, self.config,
                                float(self.calibration.period) if self.calibration is not None else 1.0,
                                suspended=self._hydraulic_suspended)

    # -- whole records ----------------------------------------------------------
    def run(self, record: SensorRecord, *, start: int | None = None) -> MaintenanceReport:
        """Run the monitor over a record and return the report.

        When no calibration was given at construction, it is measured on the first ``config.burn_in`` readings and
        monitoring starts at the reading right after that window, so the baseline never overlaps the readings it is
        used to judge.
        """
        begin = 0 if start is not None else None
        if self.calibration is None:
            burn = min(self.config.burn_in, len(record) - 2)
            if burn < 2:
                raise ValueError("the record is too short to calibrate: at least 4 readings are needed")
            self._refit_noise(calibrate(record, self.spec, stop=burn, source=f"record[0:{burn}]"))
            self._audit.set_calibration(self.calibration)
            begin = burn if begin is None else max(begin, burn)
        begin = 0 if begin is None else int(begin)
        self._index_offset = begin        # alerts quote the record's own reading index, whatever the start
        for i in range(begin, len(record)):
            self.observe(record.time[i], flow=record.flow[i], p_suction=record.p_suction[i],
                         p_discharge=record.p_discharge[i], vibration=record.vibration[i])
        return self.report()

    def report(self) -> MaintenanceReport:
        """The report for what has been observed so far."""
        counts: dict[str, int] = {}
        for step in self._steps:
            for name, verdict in step.channel_verdicts.items():
                if verdict != "ok":
                    counts[f"{name}:{verdict}"] = counts.get(f"{name}:{verdict}", 0) + 1
        return MaintenanceReport(state=self._state, rul=self.rul_view(), alerts=self._audit.alerts,
                                 audit=self._audit.to_dict(), calibration=self.calibration,
                                 spec=self.spec.summary(), readings=len(self._steps),
                                 channel_verdicts=counts)


# ---------------------------------------------------------------------------
# A reproducible, deterministic pump case
# ---------------------------------------------------------------------------

def simulate_pump_wear(spec: PumpSpec, *, n_readings: int = 1200, period: float = 60.0,
                       wear_start: float = 0.2, wear_end: float | None = None, seed: int = 0,
                       flow_noise: float = 0.01, pressure_noise: float = 0.0025,
                       vibration_noise: float = 0.05, suction_pressure: float = 1.5e5) -> tuple[SensorRecord, WearTruth]:
    """Simulate a pump wearing out on its system, with the readings a real installation would give.

    The wear coordinate grows **linearly** with operating time (Archard's law under a constant load and speed) from
    0 at ``wear_start`` of the record to ``wear_end`` (default: the case's end-of-life wear) at the last reading.
    Before that the machine runs as commissioned. At each wear level the duty point is solved from the worn head
    curve with :func:`pinneapple_physics.closed_form.pump_npsh.duty_point`, so the flow really does fall as the head
    falls -- the sensor traces are consequences of the pump and the system, not of a decay curve written by hand.

    Sensor noise is Gaussian with the stated relative magnitudes: flow 1 % of the reading, each pressure 0.25 % of
    the pressure head at the design point, vibration 5 % of the reference. Deterministic for a given ``seed``.

    Returns
    -------
    (SensorRecord, WearTruth)
        The readings the monitor sees, and the truth it is scored against.
    """
    eol = spec.end_of_life()
    if wear_end is None:
        wear_end = float(eol["wear"])
    if not 0.0 <= wear_start < 1.0:
        raise ValueError("wear_start must be in [0, 1)")
    if n_readings < 4:
        raise ValueError("n_readings must be at least 4")
    rng = np.random.default_rng(seed)
    t = np.arange(n_readings, dtype=float) * float(period)
    start = int(wear_start * n_readings)
    wear = np.zeros(n_readings, dtype=float)
    if start < n_readings - 1:
        wear[start:] = np.linspace(0.0, float(wear_end), n_readings - start)
    flow = np.empty(n_readings)
    head = np.empty(n_readings)
    for i in range(n_readings):
        flow[i] = spec.duty_flow(wear[i])
        head[i] = spec.head(flow[i], wear[i])
    head_scale = spec.design_head
    p_suction = np.full(n_readings, float(suction_pressure)) + rng.normal(
        scale=pressure_noise * head_scale * spec.density * G, size=n_readings)
    p_discharge = p_suction + head * spec.density * G + rng.normal(
        scale=pressure_noise * head_scale * spec.density * G, size=n_readings)
    flow_meas = flow * (1.0 + rng.normal(scale=flow_noise, size=n_readings))
    vibration = spec.vibration_reference + spec.vibration_full_scale * wear + rng.normal(
        scale=vibration_noise * spec.vibration_reference, size=n_readings)
    record = SensorRecord(time=t, flow=flow_meas, p_suction=p_suction, p_discharge=p_discharge,
                          vibration=vibration)
    truth = WearTruth(time=t, wear=wear, level=wear / eol["wear"], flow=flow, head=head,
                      end_of_life_wear=float(eol["wear"]), sample_period=float(period))
    return record, truth


# ---------------------------------------------------------------------------
# Chronological evaluation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ChronologicalEvaluation:
    """Scores of one monitor against one simulated record, on a chronological holdout and nowhere else.

    Every field is a number about ``record[split:end]``. The calibration that produced it was fitted on
    ``record[0:split]`` and on nothing else (``train_readings`` and ``test_readings`` say where the line was drawn),
    which is the property the leakage test checks.

    Alert accounting: an alert is an episode (the monitor debounces with hysteresis, so one excursion is one alert).
    It is a true detection when the true wear level at that reading is within ``alert_early_tolerance`` of the warn
    level or above it -- a warning that arrives a few readings early is an early warning, and calling it a false
    alarm would reward a monitor for being late. ``alert_recall`` is 1 when the holdout's single true crossing was
    detected at all, ``alert_precision`` is the fraction of episodes that were true detections, and
    ``false_alarms_per_1000`` is per 1000 readings in the holdout that were genuinely below the warn zone.
    """

    split_label: str
    split_index: int
    train_readings: int
    test_readings: int
    calibration: Calibration
    state_rmse: float
    state_bias: float
    state_coverage: float
    detection_reading: int | None
    detection_delay_readings: int | None
    detection_delay_seconds: float | None
    true_warn_reading: int | None
    false_alarm_episodes: int
    alert_precision: float
    alert_recall: float
    false_alarms_per_1000: float
    rul_checkpoints: int
    rul_scored: int
    rul_refusals: int
    rul_abs_error_readings_median: float | None
    rul_relative_error_median: float | None
    rul_rows: tuple[Mapping[str, Any], ...]
    alert_early_tolerance: float = 0.05
    stage: str = STAGE
    validated: bool = VALIDATED

    def to_dict(self) -> dict[str, Any]:
        return {
            "split": self.split_label, "split_index": self.split_index,
            "train_readings": self.train_readings, "test_readings": self.test_readings,
            "calibration": self.calibration.to_dict(),
            "state_rmse_level": self.state_rmse, "state_bias_level": self.state_bias,
            "state_coverage_95": self.state_coverage,
            "detection_reading": self.detection_reading,
            "detection_delay_readings": self.detection_delay_readings,
            "detection_delay_seconds": self.detection_delay_seconds,
            "true_warn_reading": self.true_warn_reading,
            "false_alarm_episodes": self.false_alarm_episodes,
            "alert_precision": self.alert_precision, "alert_recall": self.alert_recall,
            "false_alarms_per_1000": self.false_alarms_per_1000,
            "rul_checkpoints": self.rul_checkpoints, "rul_scored": self.rul_scored,
            "rul_refusals": self.rul_refusals,
            "rul_abs_error_readings_median": self.rul_abs_error_readings_median,
            "rul_relative_error_median": self.rul_relative_error_median,
            "rul_rows": [dict(r) for r in self.rul_rows],
            "alert_early_tolerance": self.alert_early_tolerance,
            "stage": self.stage, "validated": self.validated}


def evaluate_chronological(record: SensorRecord, truth: WearTruth, spec: PumpSpec, *,
                           split: float = 0.5, config: MonitorConfig | None = None,
                           baseline_fraction: float = 0.1, n_rul_checkpoints: int = 8,
                           ) -> ChronologicalEvaluation:
    """Fit on the first ``split`` of the record and score on the rest -- in time order, never shuffled.

    The train part is used only to measure the commissioning baseline (:func:`calibrate`), and only on its first
    ``baseline_fraction``. That window must be a *healthy* one: a baseline measured over readings the machine was
    already wearing on absorbs part of the wear, and every later level is then biased low by half of it. The
    calibration reports ``head_deficit_drift_per_reading`` for exactly this check -- it is the wear the commissioning
    window itself contains, and a value that is not near zero means the window was not commissioning any more. The monitor then runs forward through the *whole* record, because that is what a plant
    does, but only readings from ``split`` on are scored: state error, alert precision/recall and detection delay,
    and the RUL at checkpoints spread over the holdout.

    An RUL checkpoint counts only where the end of life actually happens inside the record; a checkpoint whose
    failure is right-censored is skipped and counted in ``rul_checkpoints - rul_scored``, because scoring it against
    the end of the record would be scoring nothing.

    Raises
    ------
    ValueError
        When the split leaves fewer than two readings on either side.
    """
    cfg = config or MonitorConfig()
    n = len(record)
    k = int(round(split * n))
    if k < 2 or n - k < 2:
        raise ValueError(f"the split at {split:.2f} leaves {k} train and {n - k} holdout readings: both need >= 2")
    base_stop = max(2, min(k, int(round(baseline_fraction * k))))
    calibration = calibrate(record, spec, stop=base_stop, source=f"record[0:{base_stop}] of {n}")
    monitor = PumpConditionMonitor(spec, cfg, calibration=calibration)
    warn = cfg.warn_level

    # the monitor sees the whole record in order; nothing after `base_stop` can change the calibration
    states: list[DegradationState | None] = []
    for i in range(n):
        step = monitor.observe(record.time[i], flow=record.flow[i], p_suction=record.p_suction[i],
                               p_discharge=record.p_discharge[i], vibration=record.vibration[i])
        states.append(step.state)

    hold = range(k, n)
    level_true = truth.level
    # -- state error and interval coverage on the holdout
    err = np.array([states[i].level - level_true[i] for i in hold])
    covered = np.array([states[i].interval()[0] <= level_true[i] <= states[i].interval()[1] for i in hold])
    state_rmse = float(np.sqrt(np.mean(err * err)))
    state_bias = float(np.mean(err))
    coverage = float(np.mean(covered))

    # -- alerts: episodes, so one excursion is one alert (the monitor debounces with hysteresis already)
    degradation = [a for a in monitor.audit.of_kind("degradation") if a.reading >= k]
    first_true = next((i for i in hold if level_true[i] >= warn), None)
    detection = degradation[0].reading if degradation else None
    delay = (detection - first_true) if (detection is not None and first_true is not None) else None
    # an alert that fires while the truth is within `early_tolerance` of the wear range below the warn level is an
    # early warning, not a false alarm: the state estimate leads the truth by a few readings by construction
    early_tolerance = 0.05
    false_episodes = sum(1 for a in degradation
                         if level_true[a.reading] < warn - early_tolerance)
    true_episodes = 1 if first_true is not None else 0
    precision = (float(len(degradation) - false_episodes) / len(degradation)) if degradation else float("nan")
    recall = (1.0 if (true_episodes and detection is not None) else 0.0) if true_episodes else float("nan")
    healthy_readings = sum(1 for i in hold if level_true[i] < warn - early_tolerance)
    fa_rate = 1000.0 * false_episodes / healthy_readings if healthy_readings else float("nan")

    # -- RUL at checkpoints of the holdout, only where the failure is inside the record
    fail_in_record = next((i for i in range(n) if level_true[i] >= 1.0), None)
    checkpoints = sorted({int(round(k + f * (n - 1 - k))) for f in np.linspace(0.1, 0.95, n_rul_checkpoints)})
    rows = []
    for i in checkpoints:
        level_i = states[i].level
        view = monitor_states_rul(states, i, cfg, calibration)
        true_left = (float(fail_in_record - i) if fail_in_record is not None else float("nan"))
        row: dict[str, Any] = {"reading": i, "level_estimate": level_i, "level_true": float(level_true[i]),
                               "rul_status": view.status, "rul_readings": view.readings_to_failure,
                               "rul_true_readings": true_left, "reason": view.reason,
                               "drift_per_s": view.drift, "drift_sd_per_s": view.drift_sd}
        if view.has_estimate and fail_in_record is not None and true_left > 0:
            abs_err = abs(float(view.readings_to_failure) - true_left)
            row["abs_error_readings"] = abs_err
            row["relative_error"] = abs_err / true_left
        rows.append(row)
    scored = [r for r in rows if "abs_error_readings" in r]
    abs_med = float(np.median([r["abs_error_readings"] for r in scored])) if scored else None
    rel_med = float(np.median([r["relative_error"] for r in scored])) if scored else None

    period = record.sample_period
    return ChronologicalEvaluation(
        split_label=f"chronological: calibration on readings 0..{base_stop - 1} (of {k} in train), "
                    f"scored on readings {k}..{n - 1}",
        split_index=k, train_readings=k, test_readings=n - k, calibration=calibration,
        state_rmse=state_rmse, state_bias=state_bias, state_coverage=coverage,
        detection_reading=detection, detection_delay_readings=delay,
        detection_delay_seconds=(float(delay * period) if delay is not None else None),
        true_warn_reading=first_true, false_alarm_episodes=int(false_episodes),
        alert_precision=precision, alert_recall=recall, false_alarms_per_1000=fa_rate,
        rul_checkpoints=len(rows), rul_scored=len(scored),
        rul_refusals=sum(1 for r in rows if r["rul_status"] == "cannot_predict"),
        rul_abs_error_readings_median=abs_med, rul_relative_error_median=rel_med,
        rul_rows=tuple(rows), alert_early_tolerance=early_tolerance)


def rul_from_history(times: Sequence[float], levels: Sequence[float], state: DegradationState | None,
                     cfg: MonitorConfig, period: float, *, suspended: bool = False) -> RULView:
    """The RUL of a filtered wear history, or the stated reason there is none.

    The estimate is :func:`pinneapple_systems.digital_twin.prognostics.estimate_rul` on the **recent**
    ``cfg.rul_window`` readings -- not on the whole history, and that choice is the difference between a number and
    a wrong number: before the wear starts the indicator is flat by definition, and a fit that spends most of its
    points on the flat part extrapolates a slope of nothing. Against the end-of-life criterion ``level = 1`` with a
    ``"linear"`` path, which is the shape Archard's law gives wear.

    It is **refused**, with the reason and no number, when ``cfg.drift_floor_per_reading`` says the machine is not
    wearing measurably, when the fitted slope does not clear ``cfg.drift_significance`` times its own standard error,
    when the history is too short, when the hydraulic channel is out (a held state is not a measurement), or when
    ``prognostics`` itself flags the extrapolation (its R-squared, its sample size or its crossing) as unreliable.

    The two drift tests are deliberately redundant. The filter's own drift variance is set by the process noise the
    filter is tuned with -- raise it to track a ramp and the drift becomes "insignificant" by construction -- so the
    significance of the trend is decided on the fitted slope of the recent window, and the floor decides whether any
    slope at all is worth extrapolating. A quiet record fails the floor; a noisy one fails the standard error.
    """
    n = len(levels)
    level_now = float(state.level) if state is not None else float("nan")
    if state is None or n < 2:
        return RULView(status="cannot_predict", readings_to_failure=None, seconds_to_failure=None, interval=None,
                       reason="no readings yet", n_points=n)

    def refuse(reason: str, fit: float = float("nan")) -> RULView:
        return RULView(status="cannot_predict", readings_to_failure=None, seconds_to_failure=None, interval=None,
                       reason=reason, n_points=n, window=0, fit_quality=fit,
                       drift=state.drift, drift_sd=state.drift_sd, level=level_now)

    if suspended:
        return refuse("the hydraulic channel is out at this reading: the state is held, not measured")
    if n < cfg.rul_min_points:
        return refuse(f"only {n} readings of history (need {cfg.rul_min_points})")

    window = min(n, int(cfg.rul_window))
    t_win = np.asarray(list(times)[-window:], dtype=float)
    l_win = np.asarray(list(levels)[-window:], dtype=float)
    period = period if period > 0 else 1.0
    slope, slope_se, _ = _ols_slope(t_win, l_win)
    if state.level >= 1.0:
        return RULView(status="at_end_of_life", readings_to_failure=0.0, seconds_to_failure=0.0, interval=None,
                       reason="the estimated wear is already at or past the end-of-life criterion",
                       n_points=n, window=window, drift=state.drift, drift_sd=state.drift_sd, level=level_now)
    # the trend has to be a trend twice over: a rate this MVP is willing to extrapolate at all, and a slope that is
    # larger than the standard error of the fit it came from. Neither test alone survives a quiet record.
    floor = float(cfg.drift_floor_per_reading) / period        # per second, like the fitted slope
    if not math.isfinite(slope) or abs(slope) <= floor:
        return refuse(
            f"the fitted slope {slope * period:+.3e} of the wear range per reading is below the {floor / period:.3e} "
            f"per reading this MVP is willing to extrapolate (over the last {window} readings): the machine is not "
            f"wearing measurably, so there is no trend to extrapolate")
    if abs(slope) <= cfg.drift_significance * slope_se:
        return refuse(
            f"the fitted slope {slope * period:+.3e} of the wear range per reading is not larger than "
            f"{cfg.drift_significance:g} times its own standard error ({slope_se * period:.3e}): the trend is not "
            f"distinguishable from noise over the last {window} readings")
    try:
        est = estimate_rul(l_win, timestamps=t_win, failure_threshold=1.0, model="linear",
                           confidence_level=cfg.rul_confidence, min_points=min(cfg.rul_min_points, window))
    except ValueError as exc:
        return refuse(f"the trend could not be fitted: {exc}")
    if not est.is_extrapolation_reliable:
        return refuse("the trend-based estimate is not reliable: " + "; ".join(est.reliability_reasons),
                      fit=float(est.fit_quality))
    seconds = float(est.estimated_rul)
    readings = seconds / period if period > 0 else float("nan")
    ci = est.rul_confidence_interval
    interval = ((ci[0] / period, ci[1] / period) if period > 0 else (float("nan"), float("nan")))
    return RULView(status="ok", readings_to_failure=readings, seconds_to_failure=seconds,
                   interval=tuple(interval), reason="", n_points=window, window=window,
                   fit_quality=float(est.fit_quality), drift=state.drift, drift_sd=state.drift_sd,
                   level=level_now)


def monitor_states_rul(states: Sequence[DegradationState | None], i: int,
                       cfg: MonitorConfig, calibration: Calibration) -> RULView:
    """The RUL the monitor would have reported at reading ``i``, reconstructed from its own states.

    ``evaluate_chronological`` calls it at the checkpoints it chooses; it is :func:`rul_from_history` on the states
    up to ``i``, so a checkpoint and an in-line estimate never disagree.
    """
    state = states[i]
    if state is None:
        return RULView(status="cannot_predict", readings_to_failure=None, seconds_to_failure=None, interval=None,
                       reason="no state at this reading", n_points=0)
    prior = [s for s in states[:i + 1] if s is not None]
    return rul_from_history([s.time for s in prior], [s.level for s in prior], state, cfg,
                            float(calibration.period))
