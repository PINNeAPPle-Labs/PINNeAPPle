"""Identify a mass-spring-damper from vibration data, and locate damage in a chain from its measured modes.

Two different inverse problems, and the second is the one with an industrial use.

**The parameters of one component.** :class:`MassSpringDamperModel` gives the library's inverse machinery
(:func:`~.recovery.recover`, :func:`~.identifiability.analyze_identifiability`) the forward model of a free-vibration
record, so that a measured displacement history becomes intervals on the parameters, with the Cramer-Rao bound and the
dead directions that say whether those intervals mean anything.

**The damage in a chain.** :func:`identify_damage` takes the measured modes of a structure and asks which element lost
how much stiffness -- the structural-health-monitoring question of Doebling et al. (1996). It searches the candidates
and ranks them, and it reports the candidates that fit *as well*, because the interesting answer is usually not the
best one.

What the data cannot see, said before anyone fits anything
----------------------------------------------------------
*From one displacement record, ``M``, ``C`` and ``K`` are not three parameters.* The response depends on them only
through ``omega_n = sqrt(K/M)`` and ``zeta = C/(2 sqrt(K M))``. Multiplying all three by any factor leaves both
unchanged, so the Fisher information has an exact zero eigenvalue along ``(ln M, ln C, ln K) = (1, 1, 1)``: the data
measure the ratios, and an interval quoted for the mass alone is a statement about the units, not about the part. This
module refuses to pretend otherwise -- :func:`identify_mass_spring_damper` with ``unknown=("mass", "damping",
"stiffness")`` returns the dead direction, and :func:`pinneapple_veriphysics.structural_dynamics.identification_agreement`
fails on it. What makes the three separable is information the displacement does not carry: the mass from a weighing,
a known force with a load cell, or two tests at different amplitudes in a nonlinear fixture.

*From the natural frequencies alone, damage is not localised.* A chain that is symmetric about its centre has pairs of
elements that a frequency measurement cannot tell apart: damaging element ``e`` and damaging its mirror element give
the same three or four natural frequencies to numerical precision. And a small loss of stiffness in one element can
produce almost the same frequencies as a larger loss in another. Both ambiguities are measured here rather than
asserted: :func:`identify_damage` returns every candidate within ``resolution`` of the best fit, and what breaks the
tie is shape information at the sensors -- which is why a real monitoring system measures more than one channel.

References
----------
* Doebling, S.W., Farrar, C.R., Prime, M.B. and Shevitz, D.W., "Damage identification and health monitoring of
  structural and mechanical systems from changes in their vibration characteristics: a literature review", LA-13070-MS,
  Los Alamos National Laboratory, 1996 -- the frequency/shape damage-identification family and its ambiguities.
* Farrar, C.R. and Worden, K., *Structural Health Monitoring: A Machine Learning Perspective*, Wiley, 2013, ch. 5 --
  why a frequency shift alone is a weak feature and what a mode shape adds.
* Raue, A. et al., "Structural and practical identifiability analysis of partially observed dynamical models by
  exploiting the profile likelihood", *Bioinformatics* 25(15), 2009 -- the dead-direction reading the parameter study
  reports.
* Salawu, O.S., "Detection of structural damage through changes in frequency: a review", *Engineering Structures*
  19(9), 1997, 718-723 -- the sensitivity of the natural frequencies to a local stiffness loss, and its limits.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pinneapple_physics.mechanical import ChainSystem, Damage, MassSpringDamper

from .forward import ForwardModel, Observations, Parameter, ParameterSet
from .recovery import RecoveryResult, recover

__all__ = ["OBSERVABLES", "MassSpringDamperModel", "synthetic_observations", "identify_mass_spring_damper",
           "damage_candidates", "DamageFit", "DamageIdentification", "identify_damage", "modal_signature"]

#: The channels a :class:`MassSpringDamperModel` can predict.
OBSERVABLES = ("displacement", "velocity", "acceleration")

_UNITS = {"mass": "kg", "damping": "N.s/m", "stiffness": "N/m",
          "initial_displacement": "m", "initial_velocity": "m/s"}


def _default_bounds(name: str, value: float) -> tuple[float, float]:
    """A positive parameter gets a factor-100 window around its nominal value, a signed one a symmetric window."""
    if name == "damping":
        return (max(abs(value) * 1e-3, 1e-12), max(abs(value) * 100.0, 1e-3))
    if name in ("mass", "stiffness"):
        return (abs(value) * 1e-2, abs(value) * 1e2)
    span = abs(value) if value != 0 else 1.0
    return (-10.0 * span, 10.0 * span)


class MassSpringDamperModel(ForwardModel):
    """The free (or loaded) response of one mass-spring-damper as a :class:`~.forward.ForwardModel`.

    ``unknown`` names the parameters to be identified -- any of ``mass``, ``damping``, ``stiffness``,
    ``initial_displacement``, ``initial_velocity``; the rest are held at the base ``system``'s values and reported as
    fixed. ``truth`` fills :attr:`Parameter.truth` for a synthetic study, which is the only place it is used: the
    estimators never see it.
    """

    inputs = ("t",)
    cost = "cheap"

    def __init__(self, system: MassSpringDamper | None = None, *, unknown: Sequence[str] = ("stiffness", "damping"),
                 bounds: Mapping[str, tuple[float, float]] | None = None, truth: Mapping[str, float] | None = None,
                 observables: Sequence[str] = ("displacement",), name: str | None = None,
                 description: str | None = None):
        self.system = system if system is not None else MassSpringDamper()
        unknown = tuple(unknown)
        bad = [u for u in unknown if u not in _UNITS]
        if bad:
            raise KeyError(f"unknown parameter(s) {bad}; choose from {sorted(_UNITS)}")
        if not unknown:
            raise ValueError("give at least one unknown parameter")
        bad_obs = [o for o in observables if o not in OBSERVABLES]
        if bad_obs:
            raise KeyError(f"observable(s) {bad_obs}; choose from {OBSERVABLES}")
        self.unknown = unknown
        self.outputs = list(observables)
        self.bounds = dict(bounds or {})
        self.truth = dict(truth or {})
        self.name = name or f"msd:{'+'.join(unknown)}"
        self.description = (description or
                            f"{', '.join(unknown)} of a mass-spring-damper, observing {', '.join(self.outputs)}")
        if self.system.force is not None:
            self.cost = "moderate"

    def default_parameters(self) -> list[Parameter]:
        out = []
        for name in _UNITS:
            value = float(getattr(self.system, name))
            lo, hi = self.bounds.get(name, _default_bounds(name, value))
            if name in self.unknown:
                value = float(np.clip(value, lo, hi))
            out.append(Parameter(name, value, lo, hi, unit=_UNITS[name], fixed=name not in self.unknown,
                                 truth=self.truth.get(name),
                                 description=f"{name} of the component" if name in self.unknown
                                 else f"{name} held at {value:g} {_UNITS[name]}"))
        return out

    def predict(self, theta: Mapping[str, float], inputs: Mapping[str, np.ndarray],
                observable: np.ndarray | None = None) -> np.ndarray:
        t = np.asarray(inputs["t"], dtype=float).ravel()
        system = self.system.with_parameters(**{k: float(v) for k, v in theta.items() if k in _UNITS})
        unique, inverse = np.unique(t, return_inverse=True)
        response = system.free_response(unique) if system.force is None else system.response(unique, method="rk4")
        labels = np.asarray(observable, dtype=object) if observable is not None \
            else np.array([self.outputs[0]] * t.size, dtype=object)
        out = np.empty(t.size)
        for label in np.unique(labels):
            name = str(label) or self.outputs[0]
            channel = getattr(response, name, None)
            if channel is None:
                raise KeyError(f"the response has no channel {name!r}")
            mask = labels == label
            out[mask] = np.asarray(channel, dtype=float)[inverse][mask]
        return out

    def describe(self) -> dict[str, Any]:
        base = super().describe()
        base["system"] = self.system.describe()
        base["unknown"] = list(self.unknown)
        return base


def synthetic_observations(system: MassSpringDamper, t: np.ndarray, *, noise: float = 0.02, seed: int = 0,
                           observables: Sequence[str] = ("displacement",)) -> Observations:
    """A measured-looking dataset: the exact response plus Gaussian noise of ``noise`` times its peak.

    The noise is *relative to the signal* and stated as such, so the intervals the inversion quotes can be read against
    the noise level that produced them.
    """
    tt = np.asarray(t, dtype=float).ravel()
    response = system.free_response(tt) if system.force is None else system.response(tt, method="rk4")
    rng = np.random.default_rng(seed)
    values, labels, sigmas = [], [], []
    for name in observables:
        channel = np.asarray(getattr(response, name), dtype=float)
        peak = float(np.max(np.abs(channel)))
        if peak <= 0:
            raise ValueError(f"the {name} channel is identically zero: there is nothing to measure")
        values.append(channel + rng.normal(0.0, noise * peak, tt.size))
        labels.extend([name] * tt.size)
        sigmas.append(np.full(tt.size, max(noise * peak, 1e-12)))
    return Observations({"t": np.tile(tt, len(observables))}, np.concatenate(sigmas),
                        np.concatenate(values), np.array(labels, dtype=object),
                        meta={"noise": noise, "seed": seed, "system": system.describe()})


def identify_mass_spring_damper(observations: Observations, *,
                                unknown: Sequence[str] = ("stiffness", "damping"),
                                model: MassSpringDamperModel | None = None,
                                bounds: Mapping[str, tuple[float, float]] | None = None,
                                level: float = 0.95, interval: str = "linear",
                                **fit_kwargs: Any) -> RecoveryResult:
    """Fit ``unknown`` and return the intervals, the dead directions and the warnings -- in that order of importance.

    ``interval="profile"`` re-fits the others over a grid instead of trusting the linearisation, which is the interval to
    quote when the model is even slightly nonlinear in the parameter (``zeta`` near 1, for instance, or ``K`` when the
    record is shorter than one period).
    """
    model = model or MassSpringDamperModel(unknown=unknown, bounds=bounds)
    params = ParameterSet(model.default_parameters())
    return recover(model, params, observations, level=level, interval=interval, **fit_kwargs)


# --------------------------------------------------------------------------- damage identification
def modal_signature(system: ChainSystem, n_modes: int | None = None, *,
                    sensors: Sequence[int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``(frequencies_Hz, shapes)`` of the chain: the first ``n_modes`` modes, shapes restricted to ``sensors``.

    ``shapes`` has one **row per mode and one column per sensor**. The shapes come back normalised to unit peak
    amplitude with the sign set so that the largest component is positive -- the form a measurement produces (an
    accelerometer gives amplitude and a sign convention, not a mass-normalised eigenvector), and the only form in which
    a measured shape and a computed one can be compared.
    """
    n = system.n_dof if n_modes is None else int(n_modes)
    n = max(1, min(n, system.n_dof))
    w = system.omega_n()[:n] / (2.0 * math.pi)
    phi = system.mode_shapes()[:, :n]
    if sensors is not None:
        phi = phi[list(sensors), :]
    phi = phi / np.max(np.abs(phi), axis=0, keepdims=True)
    for j in range(phi.shape[1]):
        if phi[int(np.argmax(np.abs(phi[:, j]))), j] < 0:
            phi[:, j] = -phi[:, j]
    return w, np.ascontiguousarray(phi.T)


def damage_candidates(n_elements: int, severities: Iterable[float] = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
                      ) -> list[Damage]:
    """Every (element, severity) pair a search will try, in a fixed order so a report is reproducible."""
    return [Damage(e, s) for s in severities for e in range(int(n_elements))]


@dataclass(frozen=True)
class DamageFit:
    """One candidate and how far it is from the measurement, with the two terms separated."""

    damage: Damage
    misfit: float
    frequency_error: float
    shape_error: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"damage": self.damage.describe(), "misfit": self.misfit,
                "frequency_error": self.frequency_error, "shape_error": self.shape_error}


@dataclass
class DamageIdentification:
    """The ranked candidates, the ones that fit as well as the best, and what the measurements can support."""

    baseline: ChainSystem
    measured_frequencies: np.ndarray
    n_modes: int
    ranking: tuple[DamageFit, ...]
    resolution: float = 0.05
    shape_used: bool = False
    notes: tuple[str, ...] = field(default=())

    @property
    def best(self) -> Damage:
        return self.ranking[0].damage

    @property
    def alternatives(self) -> tuple[DamageFit, ...]:
        """The candidates whose misfit is within ``resolution`` (relative) of the best -- the honest answer."""
        if not self.ranking:
            return ()
        best = self.ranking[0].misfit
        limit = best * (1.0 + self.resolution) if best > 0 else self.resolution
        return tuple(f for f in self.ranking[1:] if f.misfit <= limit)

    @property
    def unambiguous(self) -> bool:
        """True only when no other candidate fits within the resolution of the best one."""
        return len(self.alternatives) == 0

    def to_dict(self) -> dict[str, Any]:
        return {"best": self.best.describe(), "unambiguous": self.unambiguous, "n_modes": self.n_modes,
                "shape_used": self.shape_used, "resolution": self.resolution,
                "measured_frequencies_hz": [float(x) for x in self.measured_frequencies],
                "ranking": [f.to_dict() for f in self.ranking], "notes": list(self.notes)}

    def to_markdown(self, top: int = 5) -> str:
        rows = ["| element | severity | misfit | frequency error | shape error |", "|---|---|---|---|---|"]
        for fit in self.ranking[:top]:
            shape = "-" if fit.shape_error is None else f"{fit.shape_error:.3%}"
            rows.append(f"| {fit.damage.element} | {fit.damage.severity:.0%} | {fit.misfit:.3%} | "
                        f"{fit.frequency_error:.3%} | {shape} |")
        head = (f"**best: element {self.best.element} at {self.best.severity:.0%} stiffness loss** -- "
                f"{'unambiguous' if self.unambiguous else str(len(self.alternatives)) + ' other candidate(s) fit as well'}")
        body = "\n".join(rows)
        if self.notes:
            body += "\n\n" + "\n".join(f"- {n}" for n in self.notes)
        return f"{head}\n\n{body}"

    def __str__(self) -> str:
        verdict = "unambiguous" if self.unambiguous else f"{len(self.alternatives)} alternative(s) fit as well"
        return (f"DamageIdentification(element {self.best.element}, severity {self.best.severity:.0%}, "
                f"misfit {self.ranking[0].misfit:.3%}, {verdict})")


def identify_damage(baseline: ChainSystem, measured_frequencies: Sequence[float], *,
                    candidates: Sequence[Damage] | None = None,
                    severities: Iterable[float] = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5),
                    measured_shapes: np.ndarray | None = None, sensors: Sequence[int] | None = None,
                    shape_weight: float = 1.0, resolution: float = 0.05) -> DamageIdentification:
    """Which element lost how much stiffness? Search every candidate and keep the ones that fit, not only the best.

    The misfit is the mean relative frequency error over the measured modes, plus ``shape_weight`` times the mean
    absolute difference of the (unit-peak) mode shapes when ``measured_shapes`` is given. ``resolution`` is how much
    worse than the best a candidate may be and still be reported as an alternative: 5 % by default, which is the order
    of the difference a real measurement's own noise produces.

    ``measured_frequencies`` are the modes of the *damaged* structure, in Hz, ascending; ``measured_shapes`` (``n_modes x
    n_sensors``) is optional and is what breaks the symmetry of a frequency-only identification.
    """
    f_meas = np.asarray(measured_frequencies, dtype=float).ravel()
    if f_meas.size < 1 or np.any(f_meas <= 0):
        raise ValueError("measured frequencies must be positive")
    n_modes = f_meas.size
    if measured_shapes is not None:
        shapes = np.asarray(measured_shapes, dtype=float)
        if shapes.shape[0] != n_modes:
            raise ValueError(f"measured_shapes has {shapes.shape[0]} modes for {n_modes} frequencies")
        if sensors is not None and shapes.shape[1] != len(sensors):
            if shapes.shape[1] != baseline.n_dof:
                raise ValueError(f"measured_shapes has {shapes.shape[1]} columns, {len(sensors)} sensors and "
                                 f"{baseline.n_dof} degrees of freedom: give one column per sensor, or one per DOF")
            shapes = shapes[:, list(sensors)]
        # one row per mode, one column per sensor: normalise and fix the sign **within each mode**
        shapes = shapes / np.max(np.abs(shapes), axis=1, keepdims=True)
        for j in range(shapes.shape[0]):
            if shapes[j, int(np.argmax(np.abs(shapes[j])))] < 0:
                shapes[j] = -shapes[j]
    else:
        shapes = None
    pool = list(candidates) if candidates is not None else damage_candidates(baseline.n_dof + 1, severities)

    fits: list[DamageFit] = []
    for damage in pool:
        model = baseline.with_damage(damage.element, damage.severity)
        f_pred, shape_pred = modal_signature(model, n_modes, sensors=sensors)
        freq_error = float(np.mean(np.abs(f_pred - f_meas) / f_meas))
        shape_error = None
        misfit = freq_error
        if shapes is not None:
            shape_error = float(np.mean(np.abs(shape_pred - shapes)))
            misfit = freq_error + shape_weight * shape_error
        fits.append(DamageFit(damage, misfit, freq_error, shape_error))
    fits.sort(key=lambda f: (f.misfit, f.damage.element, f.damage.severity))

    notes = [
        "the search covers every (element, severity) pair given; a candidate outside that grid cannot be reported",
        "an alternative is a candidate whose misfit is within "
        f"{resolution:.0%} of the best: the measurement does not separate them",
    ]
    if shapes is None:
        notes.append("no mode shapes were given: a symmetric chain has mirror elements that produce identical "
                     "frequencies, so a frequency-only identification of a symmetric structure cannot localise damage "
                     "to one side")
    return DamageIdentification(baseline=baseline, measured_frequencies=f_meas, n_modes=n_modes,
                                ranking=tuple(fits), resolution=resolution, shape_used=shapes is not None,
                                notes=tuple(notes))
