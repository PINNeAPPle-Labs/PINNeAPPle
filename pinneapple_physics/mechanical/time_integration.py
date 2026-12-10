"""Two numerical integrators for ``M u'' + C u' + K u = F(t)``, in the general matrix form (any number of DOF).

They exist to be the **independent numerical reference** of the structural-dynamics checks: a different method from
the one that produced a result, on the same time grid, so that the difference between the two is a measurement of the
integration error and not a restatement of the same discretisation.

* :func:`rk4` -- the classical fourth-order Runge-Kutta on the state-space form ``y = [u, u']``. General purpose, no
  stability guarantee for stiff systems: it is the baseline, not the recommended production integrator.
* :func:`newmark_beta` -- Newmark-beta for second-order systems, average acceleration by default (``beta=1/4``,
  ``gamma=1/2``), which is unconditionally stable and second-order accurate for a linear system. It is the method a
  structural engineer would run, so it is the second reference rather than another general-purpose ODE solver.

Both take ``M``, ``C`` and ``K`` as a scalar or a dense array (any number of degrees of freedom) and return an
:class:`IntegrationResult` with all three channels, because the equation of motion is only checkable when ``u``, ``v``
and ``a`` are consistent on the same grid.

References
----------
* Newmark, N.M., "A method of computation for structural dynamics", *Journal of the Engineering Mechanics Division*,
  ASCE 85(3), 1959, 67-94 -- the method and its family of parameters.
* Chopra, A.K., *Dynamics of Structures: Theory and Applications to Earthquake Engineering*, 4th ed., Prentice Hall,
  2012, ch. 5 -- the step-by-step form of Newmark-beta used here (with the modified stiffness and the initial
  acceleration from equilibrium).
* Butcher, J.C., *Numerical Methods for Ordinary Differential Equations*, 3rd ed., Wiley, 2016 -- the Runge-Kutta
  scheme and its order.
* Bathe, K.-J., *Finite Element Procedures*, 2nd ed., Prentice Hall, 2014, ch. 9 -- stability of the Newmark family.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .response import Response

__all__ = ["IntegrationResult", "rk4", "newmark_beta"]


def _matrix(name: str, a: Any, n: int) -> np.ndarray:
    m = np.asarray(a, dtype=float)
    if m.ndim == 0:
        m = np.eye(n) * float(m)
    if m.shape != (n, n):
        raise ValueError(f"{name} must be a scalar or an ({n}, {n}) array, got {m.shape}")
    return m


def _system(mass: Any, damping: Any, stiffness: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The three matrices at the same size: the largest array given sets the number of degrees of freedom."""
    given = [np.asarray(a, dtype=float) for a in (mass, damping, stiffness)]
    sizes = {g.shape[0] for g in given if g.ndim == 2}
    if len(sizes) > 1:
        raise ValueError(f"mass, damping and stiffness disagree in size: {sorted(sizes)}")
    n = sizes.pop() if sizes else 1
    return tuple(_matrix(name, a, n) for name, a in zip(("mass", "damping", "stiffness"), given, strict=True))


def _load(force: Callable[[float], Any] | np.ndarray | None, n: int) -> Callable[[float], np.ndarray]:
    """The force as ``t -> array(n)``; ``None`` is the free response."""
    if force is None:
        return lambda t: np.zeros(n)
    if isinstance(force, np.ndarray):
        f = np.asarray(force, dtype=float)
        if f.ndim == 1 and f.size == n:
            return lambda t: f.copy()
        raise ValueError("a force given as an array must have one value per degree of freedom")
    return lambda t: np.broadcast_to(np.asarray(force(t), dtype=float).ravel(), (n,)).copy()


@dataclass(frozen=True)
class IntegrationResult:
    """``u``, ``v`` and ``a`` with shape ``(n_t, n_dof)`` on the time grid that produced them."""

    t: np.ndarray
    displacement: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    label: str = ""
    meta: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        t = np.asarray(self.t, dtype=float).ravel()
        if t.size < 2 or np.any(np.diff(t) <= 0):
            raise ValueError("t must be strictly increasing with at least two points")
        object.__setattr__(self, "t", t)
        u = np.asarray(self.displacement, dtype=float)
        if u.ndim == 1:
            u = u[:, None]
        shape = u.shape
        for name in ("displacement", "velocity", "acceleration"):
            a = np.asarray(getattr(self, name), dtype=float)
            if a.ndim == 1:
                a = a[:, None]
            if a.shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {a.shape}")
            if not np.all(np.isfinite(a)):
                raise ValueError(f"{name} has a non-finite value (the integration blew up)")
            object.__setattr__(self, name, a)

    @property
    def n_dof(self) -> int:
        return int(self.displacement.shape[1])

    def __len__(self) -> int:
        return int(self.t.size)

    def channel(self, i: int = 0) -> Response:
        """One degree of freedom as a :class:`~.response.Response`."""
        return Response(self.t, self.displacement[:, i], self.velocity[:, i], self.acceleration[:, i],
                        label=self.label, meta={"dof": i, **(self.meta or {})})

    def energy(self, mass: np.ndarray, stiffness: np.ndarray) -> np.ndarray:
        """``1/2 v' M v + 1/2 u' K u`` at every time [J]."""
        m = np.atleast_2d(np.asarray(mass, dtype=float))
        k = np.atleast_2d(np.asarray(stiffness, dtype=float))
        kin = 0.5 * np.einsum("ti,ij,tj->t", self.velocity, m, self.velocity)
        pot = 0.5 * np.einsum("ti,ij,tj->t", self.displacement, k, self.displacement)
        return kin + pot

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label, "n": int(self.t.size), "n_dof": self.n_dof,
                "t": [float(self.t[0]), float(self.t[-1])], "meta": dict(self.meta or {})}


def rk4(mass: Any, damping: Any, stiffness: Any, force: Callable[[float], Any] | np.ndarray | None,
         t_eval: np.ndarray, *, u0: Any, v0: Any, label: str = "rk4") -> IntegrationResult:
    """Classical RK4 on ``y = [u, v]``, ``y' = [v, M^-1 (F(t) - C v - K u)]``, with the measured ``a`` at every point.

    The acceleration stored is the one the scheme evaluated at the accepted state (``M^-1 (F - C v - K u)``), not a
    second difference of ``u``: on a non-uniform grid those are different quantities.
    """
    t = np.asarray(t_eval, dtype=float).ravel()
    if t.size < 2 or np.any(np.diff(t) <= 0):
        raise ValueError("t_eval must be strictly increasing with at least two points")
    m, c, k = _system(mass, damping, stiffness)
    n = m.shape[0]
    m_inv = np.linalg.inv(m)
    load = _load(force, n)

    u = np.zeros((t.size, n))
    v = np.zeros((t.size, n))
    a = np.zeros((t.size, n))
    u[0] = np.broadcast_to(np.asarray(u0, dtype=float).ravel(), (n,))
    v[0] = np.broadcast_to(np.asarray(v0, dtype=float).ravel(), (n,))
    a[0] = m_inv @ (load(t[0]) - c @ v[0] - k @ u[0])

    def rhs(ti: float, ui: np.ndarray, vi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return vi, m_inv @ (load(ti) - c @ vi - k @ ui)

    for i in range(t.size - 1):
        h = float(t[i + 1] - t[i])
        t0, u_i, v_i = float(t[i]), u[i], v[i]
        k1u, k1v = rhs(t0, u_i, v_i)
        k2u, k2v = rhs(t0 + 0.5 * h, u_i + 0.5 * h * k1u, v_i + 0.5 * h * k1v)
        k3u, k3v = rhs(t0 + 0.5 * h, u_i + 0.5 * h * k2u, v_i + 0.5 * h * k2v)
        k4u, k4v = rhs(t0 + h, u_i + h * k3u, v_i + h * k3v)
        u[i + 1] = u_i + h / 6.0 * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
        v[i + 1] = v_i + h / 6.0 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        a[i + 1] = m_inv @ (load(float(t[i + 1])) - c @ v[i + 1] - k @ u[i + 1])

    return IntegrationResult(t, u, v, a, label=label,
                             meta={"method": "rk4", "order": 4, "force": force is not None})


def newmark_beta(mass: Any, damping: Any, stiffness: Any, force: Callable[[float], Any] | np.ndarray | None,
                 t_eval: np.ndarray, *, u0: Any, v0: Any, beta: float = 0.25, gamma: float = 0.5,
                 label: str = "newmark") -> IntegrationResult:
    """Newmark-beta for the second-order system; ``beta=1/4, gamma=1/2`` is average acceleration.

    ``beta=1/4`` with ``gamma=1/2`` is unconditionally stable and second-order accurate for a linear system; the pair
    is reported in ``meta`` so a result never has to be trusted as "Newmark" without saying which member of the family
    ran. The initial acceleration comes from equilibrium at ``t[0]``.
    """
    if not 0.0 < beta <= 0.5:
        raise ValueError("beta must be in (0, 0.5] for a second-order accurate, stable member")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    t = np.asarray(t_eval, dtype=float).ravel()
    if t.size < 2 or np.any(np.diff(t) <= 0):
        raise ValueError("t_eval must be strictly increasing with at least two points")
    m, c, k = _system(mass, damping, stiffness)
    n = m.shape[0]
    load = _load(force, n)

    u = np.zeros((t.size, n))
    v = np.zeros((t.size, n))
    a = np.zeros((t.size, n))
    u[0] = np.broadcast_to(np.asarray(u0, dtype=float).ravel(), (n,))
    v[0] = np.broadcast_to(np.asarray(v0, dtype=float).ravel(), (n,))
    a[0] = np.linalg.solve(m, load(t[0]) - c @ v[0] - k @ u[0])

    for i in range(t.size - 1):
        dt = float(t[i + 1] - t[i])
        k_eff = k + (gamma / (beta * dt)) * c + (1.0 / (beta * dt * dt)) * m
        rhs = (load(float(t[i + 1]))
               + m @ (u[i] / (beta * dt * dt) + v[i] / (beta * dt) + (1.0 / (2.0 * beta) - 1.0) * a[i])
               + c @ (gamma * u[i] / (beta * dt) + (gamma / beta - 1.0) * v[i]
                      + dt * (gamma / (2.0 * beta) - 1.0) * a[i]))
        u[i + 1] = np.linalg.solve(k_eff, rhs)
        a[i + 1] = (u[i + 1] - u[i]) / (beta * dt * dt) - v[i] / (beta * dt) - (1.0 / (2.0 * beta) - 1.0) * a[i]
        v[i + 1] = v[i] + dt * ((1.0 - gamma) * a[i] + gamma * a[i + 1])

    return IntegrationResult(t, u, v, a, label=label,
                             meta={"method": "newmark_beta", "beta": beta, "gamma": gamma,
                                   "force": force is not None})
