"""The response of a structural-dynamics model on a time grid, and the quantities a verification reads from it.

A :class:`Response` carries **displacement, velocity and acceleration on the same time grid, in SI units**, plus the
label of what produced it (``"analytic"``, ``"rk4"``, ``"newmark"``, ``"pinn"``, ...). Keeping all three is what makes
the equation of motion checkable at every point instead of only at the points a solver chose to report: the residual
``M a + C v + K u - F(t)`` needs exactly these three columns and nothing else.

It computes only what the three arrays already carry -- the mechanical energy, the dissipated power, the peak, the
frequency from the zero crossings, the energy decay rate, and the difference to another response in the library's own
metrics convention (:mod:`pinneapple_physics.metrics`). It decides nothing: the thresholds live in
:mod:`pinneapple_veriphysics.structural_dynamics`.

Two conventions worth knowing before reading a number:

* the **grid may be non-uniform**, and then the finite differences a check would take from ``u`` are not the ``v`` and
  ``a`` reported here -- which is why a response always carries all three columns rather than one;
* the **frequency from the zero crossings** is the damped frequency (:math:`\\omega_d = \\omega_n\\sqrt{1-\\zeta^2}`),
  not the undamped one, so comparing it with :math:`\\omega_n` reports the damping as a frequency error when there is
  none.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from pinneapple_physics.metrics import max_abs, relative_l2

__all__ = ["Response"]


def _flat(name: str, a: Any) -> np.ndarray:
    arr = np.asarray(a, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError(f"{name} is empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} has a non-finite value")
    return arr


@dataclass(frozen=True)
class Response:
    """``u(t)``, ``v(t)``, ``a(t)`` on one time grid, in metres, metres per second and metres per second squared."""

    t: np.ndarray
    displacement: np.ndarray
    velocity: np.ndarray | None = None
    acceleration: np.ndarray | None = None
    label: str = ""
    meta: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        t = _flat("t", self.t)
        if t.size < 2:
            raise ValueError("a response needs at least two time points")
        if np.any(np.diff(t) <= 0):
            raise ValueError("t must be strictly increasing")
        u = _flat("displacement", self.displacement)
        if u.size != t.size:
            raise ValueError(f"displacement has {u.size} points and t has {t.size}")
        object.__setattr__(self, "t", t)
        object.__setattr__(self, "displacement", u)
        for name in ("velocity", "acceleration"):
            a = getattr(self, name)
            if a is not None:
                a = _flat(name, a)
                if a.size != t.size:
                    raise ValueError(f"{name} has {a.size} points and t has {t.size}")
                object.__setattr__(self, name, a)
        if self.meta is not None:
            object.__setattr__(self, "meta", dict(self.meta))

    # -- shape -----------------------------------------------------------------------------------
    def __len__(self) -> int:
        return int(self.t.size)

    @property
    def dt(self) -> float:
        """The step; ``nan`` when the grid is not uniform (use :meth:`spacing` for that case)."""
        d = np.diff(self.t)
        return float(d[0]) if np.allclose(d, d[0], rtol=1e-12, atol=0.0) else float("nan")

    def spacing(self) -> np.ndarray:
        """``t[i+1] - t[i]``, one value per interval."""
        return np.diff(self.t)

    def _need(self, name: str) -> np.ndarray:
        a = getattr(self, name)
        if a is None:
            raise ValueError(f"this response does not carry {name}; rebuild it with that channel")
        return a

    # -- energy ---------------------------------------------------------------------------------
    def kinetic_energy(self, mass: float) -> np.ndarray:
        """``1/2 M v^2`` [J]."""
        return 0.5 * float(mass) * self._need("velocity") ** 2

    def potential_energy(self, stiffness: float) -> np.ndarray:
        """``1/2 K u^2`` [J]."""
        return 0.5 * float(stiffness) * self.displacement**2

    def energy(self, mass: float, stiffness: float) -> np.ndarray:
        """The mechanical energy ``E = 1/2 M v^2 + 1/2 K u^2`` [J] (kinetic + elastic; gravity is not in it)."""
        return self.kinetic_energy(mass) + self.potential_energy(stiffness)

    def dissipated_power(self, damping: float) -> np.ndarray:
        """``C v^2`` [W]: what the viscous damper removes from the mechanical energy, always non-negative."""
        return float(damping) * self._need("velocity") ** 2

    # -- scalars a report quotes ----------------------------------------------------------------
    @property
    def peak_displacement(self) -> float:
        return float(np.max(np.abs(self.displacement)))

    @property
    def peak_time(self) -> float:
        return float(self.t[int(np.argmax(np.abs(self.displacement)))])

    def rms_displacement(self) -> float:
        return float(np.sqrt(np.mean(self.displacement**2)))

    def zero_crossings(self) -> np.ndarray:
        """Times at which ``u`` changes sign, interpolated linearly inside the bracketing interval."""
        u = self.displacement
        idx = np.where(np.signbit(u[1:]) != np.signbit(u[:-1]))[0]
        if idx.size == 0:
            return np.empty(0)
        t0, t1 = self.t[idx], self.t[idx + 1]
        u0, u1 = u[idx], u[idx + 1]
        return t0 - u0 * (t1 - t0) / (u1 - u0)

    def frequency_estimate(self, *, hz: bool = True) -> float:
        """Frequency from the zero crossings -- the **damped** frequency, ``nan`` when there are fewer than two.

        This is a measurement of the signal, not of the model: a signal that is not oscillatory (critically damped,
        overdamped) has no crossings and returns ``nan`` instead of a number read off noise.
        """
        c = self.zero_crossings()
        if c.size < 2:
            return float("nan")
        half_period = float(np.median(np.diff(c)))
        if not half_period > 0:
            return float("nan")
        w = math.pi / half_period
        return w / (2.0 * math.pi) if hz else w

    def energy_decay_rate(self, mass: float, stiffness: float, *, floor: float = 0.01) -> float:
        """The rate at which the mechanical energy falls, fitted on the part above ``floor`` of its peak [1/s].

        For a linear passive SDOF system the envelope is ``E(t) = E0 exp(-2 zeta omega_n t)``, so the fitted slope is
        ``2 zeta omega_n`` and this returns ``zeta omega_n``. It is a fit of the signal against an exponential -- say so
        when quoting it -- and it returns ``nan`` when the window or the decay is too small to fit.
        """
        e = self.energy(mass, stiffness)
        peak = float(np.max(e))
        if not peak > 0:
            return float("nan")
        keep = e > floor * peak
        if int(np.count_nonzero(keep)) < 4:
            return float("nan")
        slope, _ = np.polyfit(self.t[keep], np.log(e[keep]), 1)
        return float(-slope / 2.0)

    # -- comparison -----------------------------------------------------------------------------
    def compare(self, other: Response, *, channels: tuple[str, ...] = ("displacement", "velocity",
                                                                      "acceleration")) -> dict[str, float]:
        """Relative L2 and max absolute difference per channel against ``other`` (same grid required).

        The convention is the library's (:mod:`pinneapple_physics.metrics`): a relative error divides by the norm of
        the reference *for that channel*, and is ``nan`` when that norm is zero. A channel missing from either
        response is skipped, not reported as a pass.
        """
        if self.t.shape != other.t.shape or not np.allclose(self.t, other.t, rtol=0, atol=1e-12):
            raise ValueError("compare needs the two responses on the same time grid")
        out: dict[str, float] = {}
        for c in channels:
            a, b = getattr(self, c), getattr(other, c)
            if a is None or b is None:
                continue
            out[f"{c}_relative_l2"] = float(relative_l2(b, a))
            out[f"{c}_max_abs"] = float(max_abs(b, a))
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "n": len(self),
            "t": [float(self.t[0]), float(self.t[-1])],
            "peak_displacement": self.peak_displacement,
            "peak_time": self.peak_time,
            "frequency_hz": self.frequency_estimate(),
            "has_velocity": self.velocity is not None,
            "has_acceleration": self.acceleration is not None,
            "meta": dict(self.meta or {}),
        }

    def __str__(self) -> str:
        head = f"Response({self.label or 'unlabelled'}, {len(self)} points, t in [{self.t[0]:.4g}, {self.t[-1]:.4g}])"
        f = self.frequency_estimate()
        tail = f", peak {self.peak_displacement:.4g} m, {f:.4g} Hz" if f == f else f", peak {self.peak_displacement:.4g} m"
        return head + tail
