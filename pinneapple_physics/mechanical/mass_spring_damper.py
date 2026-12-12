"""The mass-spring-damper as a physical component: parameters, the exact free response, energy and the residuals.

The equation is the one every structural-dynamics text starts from,

.. math::  M \\ddot u + C \\dot u + K u = F(t),

with ``M``, ``C`` and ``K`` already reduced to one degree of freedom (a single mass on a spring and a viscous dashpot).
:class:`MassSpringDamper` is the **component**, not a solver: it carries the parameters, says which regime they put the
system in, and returns the exact free response, so that any numerical method -- Runge-Kutta, Newmark-beta, a PINN, a
surrogate -- has a reference to be measured against instead of another approximation to be compared with.

What is exact here
------------------
The free response (``F = 0``) with initial displacement ``u0`` and velocity ``v0`` has a closed form in all three
regimes, and this module returns it together with its exact first and second derivatives, so the three columns of a
:class:`~.response.Response` are consistent by construction rather than by a finite difference:

======================  ==========================================================================
``zeta < 1``            ``u = e^{-zeta w t} (u0 cos(w_d t) + ((v0 + zeta w u0)/w_d) sin(w_d t))``
``zeta = 1``            ``u = e^{-w t} (u0 + (v0 + w u0) t)``
``zeta > 1``            ``u = A e^{r1 t} + B e^{r2 t}``, ``r12 = -zeta w +- w sqrt(zeta^2 - 1)``
======================  ==========================================================================

``w = sqrt(K/M)`` is the undamped natural frequency and ``w_d = w sqrt(1 - zeta^2)`` the damped one.

The energy, and the honest reading of it
----------------------------------------
The mechanical energy of a passive linear system is ``E = 1/2 M v^2 + 1/2 K u^2`` and the balance is

.. math::  \\frac{dE}{dt} = F(t)\\,\\dot u - C \\dot u^2 .

It is tempting to count that as an independent check of a numerical solution. It is not: substituting the equation of
motion gives ``dE/dt = -v (M a + C v + K u - F)``, so **the energy defect is the equation-of-motion residual weighted by
the velocity** -- the same information, in watts, and blind wherever the response crosses zero velocity. It is still
worth reporting, because it is the form in which an engineer sees a divergence and because it degenerates differently:
the residual is large where the acceleration is, the energy defect where the velocity is. What it is not is a second,
independent piece of evidence, and :mod:`pinneapple_veriphysics.structural_dynamics` says so in the report instead of
counting it twice.

References
----------
* Thomson, W.T. and Dahleh, M.D., *Theory of Vibration with Applications*, 5th ed., Prentice Hall, 1998, ch. 2 -- the
  three regimes and their closed forms.
* Craig, R.R. and Kurdila, A.J., *Fundamentals of Structural Dynamics*, 2nd ed., Wiley, 2006, ch. 2-4 -- the SDOF
  response and the energy balance.
* Chopra, A.K., *Dynamics of Structures*, 4th ed., Prentice Hall, 2012, ch. 2 -- logarithmic decrement and the reading
  of damping from a measured decay.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np

from .response import Response
from .time_integration import newmark_beta, rk4

__all__ = ["REGIMES", "MassSpringDamper"]

#: The three regimes, in the order of increasing damping ratio.
REGIMES = ("underdamped", "critically damped", "overdamped")

_TOL = 1e-12


@dataclass(frozen=True)
class MassSpringDamper:
    """One degree of freedom: ``M u'' + C u' + K u = F(t)``, in SI units (kg, N.s/m, N/m, m, m/s).

    ``force`` is an optional callable ``t -> F`` (or ``t -> array`` for a vectorised evaluation) used only when a
    response with a load is asked for; the free response never needs it.
    """

    mass: float = 1.0
    damping: float = 0.5
    stiffness: float = 10.0
    initial_displacement: float = 1.0
    initial_velocity: float = 0.0
    force: Callable[[Any], Any] | None = None
    name: str = "mass-spring-damper"

    def __post_init__(self) -> None:
        for field_name in ("mass", "damping", "stiffness", "initial_displacement", "initial_velocity"):
            value = float(getattr(self, field_name))
            if not math.isfinite(value):
                raise ValueError(f"{field_name} must be finite, got {value!r}")
            object.__setattr__(self, field_name, value)
        if self.mass <= 0:
            raise ValueError(f"mass must be positive, got {self.mass}")
        if self.stiffness <= 0:
            raise ValueError(f"stiffness must be positive (a free mass has no natural frequency), got {self.stiffness}")
        if self.damping < 0:
            raise ValueError(f"damping must be non-negative, got {self.damping}")

    # -- parameters -------------------------------------------------------------------------------
    @property
    def natural_frequency(self) -> float:
        """``w_n = sqrt(K/M)`` [rad/s] -- undamped."""
        return math.sqrt(self.stiffness / self.mass)

    @property
    def natural_frequency_hz(self) -> float:
        return self.natural_frequency / (2.0 * math.pi)

    @property
    def critical_damping(self) -> float:
        """``C_c = 2 sqrt(K M)`` [N.s/m]: the damping that separates oscillation from decay."""
        return 2.0 * math.sqrt(self.stiffness * self.mass)

    @property
    def damping_ratio(self) -> float:
        """``zeta = C / C_c`` [dimensionless]."""
        return self.damping / self.critical_damping

    @property
    def damped_frequency(self) -> float:
        """``w_d = w_n sqrt(1 - zeta^2)`` [rad/s]; ``0`` when the system does not oscillate."""
        z = self.damping_ratio
        return self.natural_frequency * math.sqrt(1.0 - z * z) if z < 1.0 else 0.0

    @property
    def regime(self) -> str:
        z = self.damping_ratio
        if abs(z - 1.0) <= _TOL:
            return "critically damped"
        return "underdamped" if z < 1.0 else "overdamped"

    @property
    def logarithmic_decrement(self) -> float:
        """``delta = 2 pi zeta / sqrt(1 - zeta^2)``; ``nan`` when the system does not oscillate."""
        z = self.damping_ratio
        if z >= 1.0:
            return float("nan")
        if z == 0.0:
            return 0.0
        return 2.0 * math.pi * z / math.sqrt(1.0 - z * z)

    @property
    def static_compliance(self) -> float:
        """``1/K`` [m/N]: the deflection a unit static force produces."""
        return 1.0 / self.stiffness

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mass": self.mass, "damping": self.damping, "stiffness": self.stiffness,
            "initial_displacement": self.initial_displacement, "initial_velocity": self.initial_velocity,
            "natural_frequency": self.natural_frequency,
            "natural_frequency_hz": self.natural_frequency_hz,
            "critical_damping": self.critical_damping,
            "damping_ratio": self.damping_ratio,
            "damped_frequency": self.damped_frequency,
            "regime": self.regime,
            "logarithmic_decrement": self.logarithmic_decrement,
            "has_force": self.force is not None,
            "units": {"mass": "kg", "damping": "N.s/m", "stiffness": "N/m",
                      "initial_displacement": "m", "initial_velocity": "m/s"},
        }

    def with_parameters(self, **changes: Any) -> MassSpringDamper:
        """A revised copy (the component is immutable, so an evidence record can point at the version it used)."""
        known = {f.name for f in fields(self)}
        unknown = set(changes) - known
        if unknown:
            raise TypeError(f"unknown parameter(s) {sorted(unknown)}; the component's fields are {sorted(known)}")
        return replace(self, **changes)

    # -- the load -----------------------------------------------------------------------------------
    def force_at(self, t: Any) -> np.ndarray:
        """``F(t)`` [N]; zero when the component carries no load."""
        t = np.asarray(t, dtype=float)
        if self.force is None:
            return np.zeros_like(t)
        return np.broadcast_to(np.asarray(self.force(t), dtype=float), t.shape)

    # -- exact free response ------------------------------------------------------------------------
    def free_response(self, t: np.ndarray) -> Response:
        """The closed-form free vibration and its exact derivatives.

        All three regimes, including ``zeta = 1`` exactly (where the underdamped and overdamped forms both divide by
        zero). The acceleration is differentiated analytically, not from the displacement.
        """
        tt = np.asarray(t, dtype=float).ravel()
        w = self.natural_frequency
        z = self.damping_ratio
        u0, v0 = self.initial_displacement, self.initial_velocity

        if abs(z - 1.0) <= _TOL:                                   # critically damped
            e = np.exp(-w * tt)
            b = v0 + w * u0
            u = e * (u0 + b * tt)
            v = e * (b - w * (u0 + b * tt))
            a = e * (-2.0 * w * b + w * w * (u0 + b * tt))
        elif z < 1.0:                                              # underdamped
            wd = self.damped_frequency
            e = np.exp(-z * w * tt)
            c, s = np.cos(wd * tt), np.sin(wd * tt)
            A, B = u0, (v0 + z * w * u0) / wd
            # u = e (A c + B s);  v = e ((B wd - z w A) c - (A wd + z w B) s)
            u = e * (A * c + B * s)
            v = e * ((B * wd - z * w * A) * c - (A * wd + z * w * B) * s)
            a = e * ((z * z * w * w * A - 2.0 * z * w * B * wd - wd * wd * A) * c
                     + (z * z * w * w * B + 2.0 * z * w * A * wd - wd * wd * B) * s)
        else:                                                      # overdamped
            root = w * math.sqrt(z * z - 1.0)
            r1, r2 = -z * w + root, -z * w - root
            A = (v0 - r2 * u0) / (r1 - r2)
            B = u0 - A
            e1, e2 = np.exp(r1 * tt), np.exp(r2 * tt)
            u = A * e1 + B * e2
            v = A * r1 * e1 + B * r2 * e2
            a = A * r1 * r1 * e1 + B * r2 * r2 * e2

        return Response(tt, u, v, a, label="analytic",
                        meta={"regime": self.regime, "damping_ratio": z, "natural_frequency": w,
                              "method": "closed form"})

    def response(self, t: np.ndarray, *, method: str = "analytic", force: Callable[[Any], Any] | None = None,
                 **options: Any) -> Response:
        """``method="analytic"`` (free only), ``"rk4"`` or ``"newmark"`` (any load).

        The numerical methods integrate with the load this component carries, or with ``force`` when one is passed
        here (a load that is not the component's own is a what-if, and the response's ``meta`` records it).
        """
        tt = np.asarray(t, dtype=float).ravel()
        if method == "analytic":
            if force is not None or self.force is not None:
                raise ValueError("the closed form here is the free response only; use method='rk4' or 'newmark' "
                                 "for a loaded system")
            return self.free_response(tt)
        load = force if force is not None else self.force
        m, c, k = self.mass, self.damping, self.stiffness
        if method == "rk4":
            res = rk4(m, c, k, load, tt, u0=self.initial_displacement, v0=self.initial_velocity, **options)
        elif method == "newmark":
            res = newmark_beta(m, c, k, load, tt, u0=self.initial_displacement, v0=self.initial_velocity, **options)
        else:
            raise ValueError(f"method must be 'analytic', 'rk4' or 'newmark', got {method!r}")
        out = res.channel(0)
        return Response(out.t, out.displacement, out.velocity, out.acceleration, label=method,
                        meta={**out.meta, "regime": self.regime, "damping_ratio": self.damping_ratio})

    # -- residuals the verification reads -----------------------------------------------------------
    def equation_residual(self, response: Response, *, force: Callable[[Any], Any] | None = None) -> np.ndarray:
        """``M a + C v + K u - F(t)`` at every point of ``response`` [N].

        The response must carry all three channels: a residual computed from a finite difference of the displacement
        measures the difference scheme, not the solution.
        """
        load = self.force_at(response.t) if force is None else np.broadcast_to(
            np.asarray(force(response.t), dtype=float), response.t.shape)
        return (self.mass * response.acceleration + self.damping * response.velocity
                + self.stiffness * response.displacement - load)

    def force_scale(self, response: Response) -> float:
        """The scale a residual should be read against: the largest of the three terms and the load.

        A residual in newtons means nothing without it: ``1 N`` is exact for a 1 kN system and a failure for a 1 N one.
        """
        load = np.abs(self.force_at(response.t))
        terms = np.array([np.max(np.abs(self.mass * response.acceleration)),
                          np.max(np.abs(self.damping * response.velocity)),
                          np.max(np.abs(self.stiffness * response.displacement)),
                          float(np.max(load)) if load.size else 0.0])
        scale = float(np.max(terms))
        return scale if scale > 0 else 1.0

    def relative_residual(self, response: Response, *, force: Callable[[Any], Any] | None = None) -> float:
        """``max|residual| / scale`` -- dimensionless, and what a threshold can be set on."""
        return float(np.max(np.abs(self.equation_residual(response, force=force)))) / self.force_scale(response)

    def energy(self, response: Response) -> np.ndarray:
        """``1/2 M v^2 + 1/2 K u^2`` [J]."""
        return response.energy(self.mass, self.stiffness)

    def energy_balance_defect(self, response: Response, *,
                              force: Callable[[Any], Any] | None = None) -> np.ndarray:
        """``dE/dt - (F v - C v^2)`` [W]: the balance the component should satisfy, and how far it does not.

        This is ``-v * (M a + C v + K u - F)`` -- the residual weighted by the velocity (see the module docstring), so
        it is reported next to the residual, never in place of it.
        """
        load = self.force_at(response.t) if force is None else np.broadcast_to(
            np.asarray(force(response.t), dtype=float), response.t.shape)
        dE = self.mass * response.velocity * response.acceleration + self.stiffness * response.displacement * \
            response.velocity
        return dE - (load * response.velocity - self.damping * response.velocity**2)

    def energy_rate_scale(self, response: Response) -> float:
        """The scale for :meth:`energy_balance_defect` [W]: the largest of the load power, the dissipation and the
        rate of change of the stored energy."""
        load = np.abs(self.force_at(response.t) * response.velocity)
        terms = np.array([
            np.max(load) if load.size else 0.0,
            np.max(self.damping * response.velocity**2),
            np.max(np.abs(self.mass * response.velocity * response.acceleration)),
            np.max(np.abs(self.stiffness * response.displacement * response.velocity)),
        ])
        scale = float(np.max(terms))
        return scale if scale > 0 else 1.0

    def relative_energy_defect(self, response: Response, *,
                              force: Callable[[Any], Any] | None = None) -> float:
        defect = np.max(np.abs(self.energy_balance_defect(response, force=force)))
        return float(defect) / self.energy_rate_scale(response)

    # -- what a damage/loss state does to the parameters ---------------------------------------------
    def undamped_period(self) -> float:
        """``T_n = 2 pi / w_n`` [s]."""
        return 2.0 * math.pi / self.natural_frequency

    def __str__(self) -> str:
        return (f"MassSpringDamper(M={self.mass:g} kg, C={self.damping:g} N.s/m, K={self.stiffness:g} N/m) -- "
                f"{self.natural_frequency_hz:.4g} Hz, zeta={self.damping_ratio:.4g}, {self.regime}")
