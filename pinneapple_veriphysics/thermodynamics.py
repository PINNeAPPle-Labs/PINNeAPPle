"""Thermodynamic verification: the laws checked from outside the model, not assumed inside it.

A model can carry the second law in its architecture -- a TANN, a generalised standard material, any network built
from a free energy and a dissipation potential -- and still be wrong. The point of this module is that **the check
does not care how the model was built**: stress, strain rate, free energy and internal variables go in, and the
inequalities a material has to satisfy come out, with the residual kept as a map so a violation can be located in
time instead of only counted.

For small strains and isothermal conditions, with the free energy per unit volume, the inequality is

.. math::

    \\mathcal{D} = \\boldsymbol{\\sigma} : \\dot{\\boldsymbol{\\varepsilon}} - \\dot{\\psi} \\ge 0

and the checks below are the pieces of it an engineer can act on: non-negative dissipation, non-negative entropy
production, a stress that is the derivative of the declared free energy, and internal variables that only move in
the direction the physics says they can.

Three rules, the same as everywhere else in this package:

* **a check that could not run is ``not run``**, not a pass -- a model with no declared free energy gets no
  dissipation verdict, and the report says so and lowers its coverage;
* **a violation is not a verdict on the model** -- it says the property did not hold on this path;
* **nothing here is a proof** -- passing is evidence about the states the path visited.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from .check_record import CheckReport, CheckResult
from .findings import FAIL, NOT_RUN, PASS

__all__ = ["double_dot", "deviator", "dissipation", "clausius_duhem", "second_law", "first_law",
           "entropy_production", "stress_from_free_energy", "monotone_internal_variable",
           "ThermodynamicPath", "scan_path", "DEFAULT_TOL"]

#: Relative tolerance of every inequality here, as a share of the largest term in the balance.
DEFAULT_TOL = 1e-3


# ---------------------------------------------------------------------------------------------- tensor helpers
def _tensor(values: object, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3 or arr.shape[1] != arr.shape[2]:
        raise ValueError(f"{name} must be (n, 3, 3) or (3, 3), got shape {arr.shape}")
    return arr


def double_dot(a: object, b: object) -> np.ndarray:
    """``a : b`` for a stack of second-order tensors, one scalar per state."""
    a3, b3 = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a3.ndim == 2:
        a3 = a3[None]
    if b3.ndim == 2:
        b3 = b3[None]
    return np.einsum("nij,nij->n", a3, b3)


def deviator(a: object) -> np.ndarray:
    a3 = np.asarray(a, dtype=float)
    single = a3.ndim == 2
    if single:
        a3 = a3[None]
    trace = np.einsum("nii->n", a3) / 3.0
    out = a3 - trace[:, None, None] * np.eye(3)
    return out[0] if single else out


def _scale(*terms: np.ndarray) -> float:
    """The scale a relative tolerance is measured against: the mean magnitude of the terms in the balance."""
    magnitudes = [float(np.mean(np.abs(t))) for t in terms if t.size]
    return max([m for m in magnitudes if m > 0], default=0.0)


def _worst(values: np.ndarray) -> float:
    """The smallest (most negative) entry: an inequality holds everywhere only if its minimum is non-negative."""
    return float(np.min(values)) if values.size else 0.0


# ---------------------------------------------------------------------------------------------- the checks
def dissipation(stress: object, strain_rate: object, free_energy_rate: object) -> np.ndarray:
    """``D = σ : ε̇ - ψ̇`` per state. The map itself, so a violation has a time and a place."""
    return double_dot(stress, strain_rate) - np.asarray(free_energy_rate, dtype=float)


def clausius_duhem(stress: object, strain_rate: object, free_energy_rate: object, *,
                   tol: float = DEFAULT_TOL) -> CheckResult:
    """The dissipation inequality on a path: ``σ : ε̇ - ψ̇ >= 0`` at every state.

    Reported relative to the mean magnitude of the two terms, because a stress-strain product in Pa and a
    free-energy rate in Pa/s differ by orders of magnitude between materials.
    """
    s, e = _tensor(stress, "stress"), _tensor(strain_rate, "strain_rate")
    rate = np.asarray(free_energy_rate, dtype=float)
    if not (len(s) == len(e) == len(rate)):
        raise ValueError("stress, strain rate and free-energy rate must describe the same states")
    d = dissipation(s, e, rate)
    scale = _scale(double_dot(s, e), rate)
    if scale == 0.0:
        return CheckResult("Clausius-Duhem (dissipation >= 0)", NOT_RUN,
                           message="every term of the balance is zero on this path: nothing to check")
    worst = _worst(d)
    relative = max(0.0, -worst / scale)
    failed = relative > tol
    return CheckResult("Clausius-Duhem (dissipation >= 0)",
                       FAIL if failed else PASS, value=relative, threshold=tol,
                       message=(f"worst dissipation {worst:.6g} against a scale of {scale:.6g} "
                                f"(relative violation {relative:.3g}); {int(np.sum(d < -tol * scale))} of "
                                f"{len(d)} state(s) violate the inequality" if failed else
                                f"minimum dissipation {worst:.6g} over {len(d)} state(s), relative to a scale of "
                                f"{scale:.6g}"))


def second_law(entropy_production: object, *, tol: float = DEFAULT_TOL) -> CheckResult:
    """Entropy production must not be negative. Takes the rate the caller measured, in W/(m³·K) or any unit, as
    long as it is the same one throughout."""
    rate = np.asarray(entropy_production, dtype=float)
    if rate.size == 0:
        return CheckResult("second law (entropy production >= 0)", NOT_RUN, message="no entropy production recorded")
    scale = _scale(rate)
    if scale == 0.0:
        return CheckResult("second law (entropy production >= 0)", NOT_RUN,
                           message="entropy production is identically zero on this path")
    worst = _worst(rate)
    relative = max(0.0, -worst / scale)
    failed = relative > tol
    return CheckResult("second law (entropy production >= 0)", FAIL if failed else PASS,
                       value=relative, threshold=tol,
                       message=f"minimum production {worst:.6g} against a scale of {scale:.6g}")


def entropy_production(heat_flux: object, temperature_gradient: object, temperature: object) -> np.ndarray:
    """``-q · ∇T / T²`` per state: the entropy a heat flux produces against a temperature gradient.

    Fourier conduction gives a non-negative value by construction, so a negative one means the sign convention, the
    temperature scale or the units of the inputs are wrong -- which is exactly the kind of error this catches.
    """
    q = np.asarray(heat_flux, dtype=float)
    grad = np.asarray(temperature_gradient, dtype=float)
    temp = np.asarray(temperature, dtype=float)
    if q.shape != grad.shape:
        raise ValueError(f"heat flux {q.shape} and temperature gradient {grad.shape} must have the same shape")
    if np.any(temp <= 0):
        raise ValueError("absolute temperature must be positive")
    dot = np.einsum("ni,ni->n", q, grad) if q.ndim == 2 else float(np.dot(q, grad))
    return -dot / np.asarray(temp, dtype=float) ** 2


def first_law(stress: object, strain_rate: object, internal_energy_rate: object, *,
              heat_flux_divergence: object | None = None, heat_source: object | None = None,
              density: float = 1.0, tol: float = DEFAULT_TOL) -> CheckResult:
    """``ρ ė = σ : ε̇ - div q + r`` per unit volume.

    The thermal terms are optional, and leaving them out is not a pass: the message says which balance was checked.
    A caller that omits ``div q`` is checking the adiabatic, source-free balance only.
    """
    s, e = _tensor(stress, "stress"), _tensor(strain_rate, "strain_rate")
    e_rate = np.asarray(internal_energy_rate, dtype=float)
    mechanical = double_dot(s, e)
    thermal = np.zeros_like(mechanical)
    declared = []
    if heat_flux_divergence is not None:
        thermal = thermal - np.asarray(heat_flux_divergence, dtype=float)
        declared.append("-div q")
    if heat_source is not None:
        thermal = thermal + np.asarray(heat_source, dtype=float)
        declared.append("+ r")
    residual = density * e_rate - mechanical - thermal
    scale = _scale(density * e_rate, mechanical, thermal)
    if scale == 0.0:
        return CheckResult("first law (energy balance)", NOT_RUN, message="every term of the balance is zero")
    relative = float(np.mean(np.abs(residual))) / scale
    status = PASS if relative <= tol else FAIL
    balance = "mechanical" + ("".join(f" {d}" for d in declared) if declared else " only (no thermal term declared)")
    return CheckResult("first law (energy balance)", status, value=relative, threshold=tol,
                       message=f"{balance} balance, {len(e_rate)} state(s)")


def stress_from_free_energy(stress: object, free_energy_gradient: object, *, tol: float = DEFAULT_TOL) -> CheckResult:
    """``σ = ∂ψ/∂ε``: the stress must be the derivative of the free energy the model declares.

    Both sides in the same units and the same symmetrisation; the comparison is relative to the largest stress entry.
    """
    s = _tensor(stress, "stress")
    grad = _tensor(free_energy_gradient, "free_energy_gradient")
    if s.shape != grad.shape:
        raise ValueError(f"stress {s.shape} and free-energy gradient {grad.shape} must have the same shape")
    scale = _scale(s, grad)
    if scale == 0.0:
        return CheckResult("stress equals the free-energy derivative", NOT_RUN,
                           message="stress and free-energy gradient are both zero")
    residual = double_dot(s - grad, s - grad) / (scale * scale)
    magnitude = float(np.sqrt(np.mean(residual)))
    return CheckResult("stress equals the free-energy derivative", PASS if magnitude <= tol else FAIL,
                       value=magnitude, threshold=tol,
                       message=f"norm of the residual, relative to a scale of {scale:.6g}")


def monotone_internal_variable(values: object, *, name: str, tol: float = DEFAULT_TOL) -> CheckResult:
    """A dissipative internal variable that can only grow (accumulated plastic strain, damage, cycles) must not
    decrease along a path. A model that unloads it is reversing an irreversible process."""
    v = np.asarray(values, dtype=float)
    if v.size < 2:
        return CheckResult(f"monotone {name}", NOT_RUN, message="a monotonicity check needs at least two states")
    drops = np.diff(v)
    scale = max(float(np.max(np.abs(v))), 1e-12)
    worst = float(np.min(drops)) if drops.size else 0.0
    relative = max(0.0, -worst / scale)
    failed = relative > tol
    return CheckResult(f"monotone {name}", FAIL if failed else PASS, value=relative, threshold=tol,
                       message=(f"{int(np.sum(drops < -tol * scale))} decrease(s), worst {worst:.6g} on a range of "
                                f"{scale:.6g}" if failed else f"non-decreasing over {len(v)} state(s)"))


# ---------------------------------------------------------------------------------------------- a scanned path
@dataclass
class ThermodynamicPath:
    """What one integration over a strain path produced, and the checks that could be run on it."""

    strain: np.ndarray
    stress: np.ndarray
    strain_rate: np.ndarray
    free_energy: np.ndarray | None = None
    dissipation: np.ndarray | None = None
    internal: Mapping[str, np.ndarray] = field(default_factory=dict)
    results: tuple[CheckResult, ...] = ()
    hypotheses: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    def report(self) -> CheckReport:
        coverage_note = ("A thermodynamic check that could not run is not a pass: the model has to expose the "
                         "quantity the check compares, or the check stays 'not run'.")
        return CheckReport.of("Thermodynamic verification", self.results,
                              subject=f"{len(self.strain)} state(s)", notes=(*self.notes, coverage_note))

    def worst_dissipation_index(self) -> int | None:
        """Where the dissipation is smallest -- the state a reviewer should look at first."""
        if self.dissipation is None or self.dissipation.size == 0:
            return None
        return int(np.argmin(self.dissipation))


def scan_path(model: object, strains: object, *, free_energy: Callable[..., float] | None = None,
              state: Mapping[str, np.ndarray] | None = None, times: object | None = None,
              monotone: Sequence[str] = (), hypotheses: Sequence[str] = (),
              tol: float = DEFAULT_TOL, internal: Mapping[str, np.ndarray] | None = None) -> ThermodynamicPath:
    """Integrate a model over a strain path and run every thermodynamic check its declarations allow.

    ``strains`` is ``(n, 3, 3)``, the **absolute** state at each point of the path. A stateless adapter is called
    per state through ``predict``; a stateful one through ``step``, in order, starting from ``state`` -- each call
    receives the absolute input of that state, so an incremental law derives its increment from the strain it
    already carries. ``free_energy(strain, state)`` returns ψ per unit volume for the same symmetrisation as the
    stress; without it the dissipation cannot be computed, and the report says ``not run`` instead of guessing a
    free energy for the model.

    ``monotone`` names internal variables that can only grow. ``times`` gives the physical time of each state
    (default: unit steps), which fixes the meaning of every rate here.
    """
    s = _tensor(strains, "strains")
    n = len(s)
    if n < 2:
        raise ValueError("a path needs at least two states to have a rate")
    t = np.arange(float(n)) if times is None else np.asarray(times, dtype=float)
    if t.shape != (n,):
        raise ValueError(f"times must have {n} entries, got {t.shape}")

    flat = s.reshape(n, 9)
    stresses = np.empty((n, 3, 3))
    states: list[Mapping[str, np.ndarray]] = []
    current = dict(state or {})
    if getattr(model, "can_predict", False):
        out = np.asarray(model.predict(flat), dtype=float)
        if out.shape[1] != 9:
            raise ValueError(f"the model must return 9 stress components per state, got {out.shape[1]}")
        stresses = out.reshape(n, 3, 3)
        states = [current] * n
    else:
        for i in range(n):
            current, out = model.step(current, flat[i:i + 1])
            stresses[i] = np.asarray(out, dtype=float).reshape(3, 3)
            states.append(current)

    psi_full = None if free_energy is None else np.array([float(free_energy(s[i], states[i])) for i in range(n)])

    # Backward differences over each increment: the state is the end of the increment, which is the convention an
    # implicit integrator uses. Central differences smear the elastic-to-plastic transition over two states and
    # invent a violation there that the model did not commit.
    dt = np.diff(t)
    rate = np.diff(s, axis=0) / dt[:, None, None]
    s, stresses = s[1:], stresses[1:]
    states = states[1:] if len(states) > 1 else states
    n = len(s)

    psi, psi_rate = None, None
    if psi_full is not None:
        psi_rate = np.diff(psi_full) / dt
        psi = psi_full[1:]

    results: list[CheckResult] = []
    if psi is None:
        results.append(CheckResult("Clausius-Duhem (dissipation >= 0)", NOT_RUN,
                                   message="no free energy was declared for this model: the dissipation cannot be "
                                           "computed from the outside"))
    else:
        results.append(clausius_duhem(stresses, rate, psi_rate, tol=tol))

    if getattr(model, "contract", None) is not None and not model.contract.white_box:
        results.append(CheckResult("analytic tangent", NOT_RUN,
                                   message="black-box model: no tangent was declared, so solver compatibility "
                                           "cannot be assessed"))

    collected: dict[str, np.ndarray] = {k: np.asarray(v, dtype=float) for k, v in (internal or {}).items()}
    for name in monotone:
        values = collected.get(name)
        if values is None and states and name in states[0]:
            values = np.array([st[name] for st in states]).reshape(n, -1)[:, 0]
        if values is None:
            results.append(CheckResult(f"monotone {name}", NOT_RUN,
                                       message=f"no recorded evolution for {name!r} on this path"))
            continue
        collected[name] = values
        results.append(monotone_internal_variable(values, name=name, tol=tol))

    notes = []
    if free_energy is None:
        notes.append("no free energy declared: the dissipation inequality was not checked")

    return ThermodynamicPath(strain=s, stress=stresses, strain_rate=rate, free_energy=psi,
                             dissipation=None if psi is None else dissipation(stresses, rate, psi_rate),
                             internal=collected, results=tuple(results), hypotheses=tuple(hypotheses),
                             notes=tuple(notes))
