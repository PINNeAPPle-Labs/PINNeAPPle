"""A chain of masses: several degrees of freedom, the matrix form of the same component, and localised damage.

The same element as :class:`~.mass_spring_damper.MassSpringDamper`, written once and used ``n`` times: ``n`` masses
connected in series by ``n + 1`` springs, the first to a fixed support and the last to another fixed support (a shear
frame, a rotor train, a stack of storeys). The equation is the matrix form of the same law,

.. math::  M \\ddot u + C \\dot u + K u = F(t), \\qquad M = \\mathrm{diag}(m_i), \\quad K \\text{ tridiagonal},

and everything the one-degree-of-freedom component offered still holds in the modal coordinates: with proportional
(Rayleigh) damping, ``C = alpha M + beta K``, the modes decouple exactly, so the **reference response is the
superposition of the closed-form SDOF responses** and not another integrator. That is what makes the multi-DOF case
checkable the same way: modal superposition is the exact reference, Runge-Kutta and Newmark-beta are two numerical
methods, and a learned model is measured against all three.

Damage
------
A **localised stiffness reduction** -- a cracked weld, a loosened bolt, a fatigued storey -- is modelled the way the
structural-health-monitoring literature models it: element ``e`` keeps ``(1 - severity)`` of its stiffness and the mass
does not change. That is a model, with its assumption stated: it says the damage is a loss of elastic stiffness with no
added mass, no change of damping and no nonlinearity, which is the linear damage hypothesis every modal method relies
on. What the reduced stiffness does to the frequencies and to the mode shapes is what an identification from vibration
measurements can see -- and, as :mod:`pinneapple_analysis.inverse_problems.structural_dynamics` shows, not always
uniquely.

References
----------
* Clough, R.W. and Penzien, J., *Dynamics of Structures*, 2nd ed., McGraw-Hill, 1993, ch. 11-13 -- the shear-building
  chain, classical (proportional) damping and modal superposition.
* Caughey, T.K. and O'Kelly, M.E.J., "Classical normal modes in damped linear dynamic systems", *Journal of Applied
  Mechanics* 32(3), 1965, 583-588 -- the condition under which the modes of a damped system are real and decouple.
* Doebling, S.W., Farrar, C.R., Prime, M.B. and Shevitz, D.W., "Damage identification and health monitoring of
  structural and mechanical systems from changes in their vibration characteristics: a literature review", Los Alamos
  National Laboratory, LA-13070-MS, 1996 -- the stiffness-reduction model and what vibration measurements can localise.
* Farrar, C.R. and Worden, K., *Structural Health Monitoring: A Machine Learning Perspective*, Wiley, 2013 -- why a
  frequency shift alone rarely locates damage, and what does.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from .mass_spring_damper import MassSpringDamper
from .time_integration import IntegrationResult, newmark_beta, rk4

if TYPE_CHECKING:                                     # the import itself is deferred, see ``modal``
    from pinneapple_analysis.linalg import ModalAnalysis

__all__ = ["Damage", "ChainSystem", "NodeCoupling"]


@dataclass(frozen=True)
class Damage:
    """A localised loss of stiffness: element ``element`` keeps ``1 - severity`` of its stiffness."""

    element: int
    severity: float

    def __post_init__(self) -> None:
        if not isinstance(self.element, (int, np.integer)) or self.element < 0:
            raise ValueError(f"element must be a non-negative integer, got {self.element!r}")
        object.__setattr__(self, "element", int(self.element))
        severity = float(self.severity)
        if not 0.0 < severity < 1.0:
            raise ValueError(f"severity must be in (0, 1): 0 is undamaged and 1 is a severed element, got {severity}")
        object.__setattr__(self, "severity", severity)

    @property
    def factor(self) -> float:
        """What is left of the element's stiffness: ``1 - severity``."""
        return 1.0 - self.severity

    def describe(self) -> dict[str, Any]:
        return {"element": self.element, "severity": self.severity, "factor": self.factor}


@dataclass(frozen=True)
class ChainSystem:
    """``n`` masses in series with ``n + 1`` springs, both ends fixed, proportional damping from modal ratios.

    ``damping_ratios`` gives the damping ratio of the lowest modes (one or two values). Two values fit the Rayleigh
    coefficients ``alpha`` and ``beta`` exactly; one value is used for a single-degree-of-freedom chain, where a
    mass-proportional damping ``C = 2 zeta w_1 M`` is exact by construction; more than two is refused rather than
    silently fitted to the first two.
    """

    masses: tuple[float, ...]
    stiffnesses: tuple[float, ...]
    damping_ratios: tuple[float, ...] = (0.02,)
    damage: Damage | None = None
    name: str = "chain"

    def __post_init__(self) -> None:
        masses = tuple(float(m) for m in self.masses)
        stiffnesses = tuple(float(k) for k in self.stiffnesses)
        ratios = tuple(float(z) for z in self.damping_ratios)
        if len(masses) < 1:
            raise ValueError("a chain needs at least one mass")
        if len(stiffnesses) != len(masses) + 1:
            raise ValueError(f"a chain of {len(masses)} masses needs {len(masses) + 1} springs "
                             f"(both ends fixed), got {len(stiffnesses)}")
        if any(m <= 0 or not math.isfinite(m) for m in masses):
            raise ValueError("every mass must be positive and finite")
        if any(k <= 0 or not math.isfinite(k) for k in stiffnesses):
            raise ValueError("every stiffness must be positive and finite")
        if not 0.0 <= min(ratios) or max(ratios) >= 1.0:
            raise ValueError("every damping ratio must be in [0, 1)")
        if len(ratios) > 2:
            raise ValueError("give one damping ratio (single DOF) or two (Rayleigh fit); more is not fitted here")
        if self.damage is not None and self.damage.element >= len(stiffnesses):
            raise ValueError(f"damage on element {self.damage.element}, but the chain has {len(stiffnesses)} elements")
        object.__setattr__(self, "masses", masses)
        object.__setattr__(self, "stiffnesses", stiffnesses)
        object.__setattr__(self, "damping_ratios", ratios)

    # -- constructors -------------------------------------------------------------------------------
    @classmethod
    def uniform(cls, n: int, *, mass: float = 1.0, stiffness: float = 100.0,
                damping_ratios: tuple[float, ...] = (0.02, 0.02), name: str = "chain") -> ChainSystem:
        """``n`` equal masses and ``n + 1`` equal springs.

        Both ends are fixed, so a single-mass chain has *two* springs working in parallel: its effective stiffness is
        ``2 * stiffness``, not ``stiffness``.
        """
        return cls(tuple([float(mass)] * n), tuple([float(stiffness)] * (n + 1)), damping_ratios, name=name)

    # -- matrices -----------------------------------------------------------------------------------
    @property
    def n_dof(self) -> int:
        return len(self.masses)

    def mass_matrix(self) -> np.ndarray:
        return np.diag(np.asarray(self.masses, dtype=float))

    def stiffness_matrix(self) -> np.ndarray:
        """Tridiagonal: ``K[i,i] = k_i + k_{i+1}``, ``K[i,i+1] = K[i+1,i] = -k_{i+1}``."""
        n = self.n_dof
        k = np.asarray(self.stiffnesses, dtype=float)
        K = np.zeros((n, n))
        for i in range(n):
            K[i, i] = k[i] + k[i + 1]
            if i + 1 < n:
                K[i, i + 1] = K[i + 1, i] = -k[i + 1]
        return K

    def rayleigh(self) -> tuple[float, float]:
        """``(alpha, beta)`` of ``C = alpha M + beta K`` fitted to the given modal damping ratios [1/s, s]."""
        z = self.damping_ratios
        w = self.omega_n()
        if len(z) == 1 or self.n_dof == 1:
            z1 = z[0]
            return 2.0 * z1 * w[0], 0.0
        w1, w2 = w[0], w[1]
        if abs(w2 * w2 - w1 * w1) < 1e-14 * max(w1 * w1, 1.0):
            return 2.0 * z[0] * w1, 0.0
        beta = 2.0 * (z[1] * w2 - z[0] * w1) / (w2 * w2 - w1 * w1)
        alpha = 2.0 * z[0] * w1 - beta * w1 * w1
        return float(alpha), float(beta)

    def damping_matrix(self) -> np.ndarray:
        alpha, beta = self.rayleigh()
        return alpha * self.mass_matrix() + beta * self.stiffness_matrix()

    # -- modes --------------------------------------------------------------------------------------
    def omega_n(self) -> np.ndarray:
        """The undamped natural frequencies [rad/s], ascending, from ``K phi = w^2 M phi``."""
        w2 = np.linalg.eigvalsh(np.linalg.solve(self.mass_matrix(), self.stiffness_matrix()))
        return np.sqrt(np.clip(w2, 0.0, None))

    def mode_shapes(self) -> np.ndarray:
        """The real mode shapes, one per column, mass-normalised (``phi^T M phi = I``).

        Real because the damping is proportional (Caughey-O'Kelly); a non-proportional ``C`` would need the complex
        modes of :meth:`modal`, and the two would no longer agree.
        """
        w2, phi = np.linalg.eigh(np.linalg.solve(self.mass_matrix(), self.stiffness_matrix()))
        order = np.argsort(w2)
        phi = phi[:, order]
        m = self.mass_matrix()
        for j in range(phi.shape[1]):
            s = math.sqrt(float(phi[:, j] @ m @ phi[:, j]))
            phi[:, j] /= s
        return phi

    def modal(self, *, frequencies_in_hz: bool = True) -> ModalAnalysis:
        """The spectrum of the state-space matrix, with the condition number that says whether it can be quoted.

        Delegates to :func:`pinneapple_analysis.linalg.modal_analysis`, so a near-defective system reports its
        eigenvalues as ill-conditioned instead of quoting them as frequencies. The import is made here and not at the
        top of the module because ``pinneapple_analysis`` imports the inverse-problem package, which imports this one:
        at module scope the two would import each other before either finished.
        """
        from pinneapple_analysis.linalg import modal_analysis

        m, c, k = self.mass_matrix(), self.damping_matrix(), self.stiffness_matrix()
        n = self.n_dof
        A = np.block([[np.zeros((n, n)), np.eye(n)], [-np.linalg.solve(m, k), -np.linalg.solve(m, c)]])
        return modal_analysis(A, frequencies_in_hz=frequencies_in_hz)

    def modal_damping_ratios(self) -> np.ndarray:
        """The damping ratio of each of the ``n`` lowest modes (``-Re(lambda) / |lambda|``).

        The state-space spectrum lists a conjugate pair per oscillatory mode and comes out in no guaranteed order, so
        one of each pair (``Im(lambda) >= 0``) is kept and the rest sorted by frequency ascending.
        """
        modes = [m for m in self.modal().modes if m.eigenvalue.imag >= 0]
        modes.sort(key=lambda m: m.frequency)
        return np.array([m.damping_ratio for m in modes[: self.n_dof]])

    def describe(self) -> dict[str, Any]:
        w = self.omega_n()
        alpha, beta = self.rayleigh()
        return {
            "name": self.name, "n_dof": self.n_dof, "masses": list(self.masses),
            "stiffnesses": list(self.stiffnesses), "damping_ratios": list(self.damping_ratios),
            "damage": None if self.damage is None else self.damage.describe(),
            "natural_frequencies_hz": [float(x) / (2.0 * math.pi) for x in w],
            "rayleigh": {"alpha": alpha, "beta": beta},
            "units": {"masses": "kg", "stiffnesses": "N/m", "damping_ratios": "-"},
        }

    # -- damage -------------------------------------------------------------------------------------
    def with_damage(self, element: int, severity: float) -> ChainSystem:
        """The same chain with element ``element`` keeping ``1 - severity`` of its stiffness (mass unchanged)."""
        damage = Damage(element, severity)
        if damage.element >= len(self.stiffnesses):
            raise ValueError(f"element {element} out of range: the chain has {len(self.stiffnesses)} elements")
        k = list(self.stiffnesses)
        k[damage.element] = k[damage.element] * damage.factor
        return replace(self, stiffnesses=tuple(k), damage=damage)

    def undamaged(self) -> ChainSystem:
        """The same chain without the damage (the baseline an identification is measured against)."""
        if self.damage is None:
            return self
        k = list(self.stiffnesses)
        k[self.damage.element] /= self.damage.factor
        return replace(self, stiffnesses=tuple(k), damage=None)

    def frequency_shift(self, other: ChainSystem) -> np.ndarray:
        """Relative frequency change of each mode against ``other``: ``(w - w_other) / w_other``."""
        a, b = self.omega_n(), other.omega_n()
        return (a - b) / b

    # -- response -----------------------------------------------------------------------------------
    def modal_response(self, t: np.ndarray, *, u0: Any = None, v0: Any = None) -> IntegrationResult:
        """The **exact** free response by modal superposition, for the proportional damping this chain carries.

        Each mode is an independent :class:`~.mass_spring_damper.MassSpringDamper` with unit modal mass, ``w = w_i`` and
        ``zeta = zeta_i``; the response is ``u(t) = Phi q(t)``. No integration error is involved, which is why it is
        the reference the other methods are compared with -- and it is only valid because ``C`` is proportional: a
        chain whose damping does not commute with ``M`` and ``K`` would need the complex modes.
        """
        tt = np.asarray(t, dtype=float).ravel()
        phi = self.mode_shapes()
        m = self.mass_matrix()
        n = self.n_dof
        u0 = np.zeros(n) if u0 is None else np.broadcast_to(np.asarray(u0, dtype=float).ravel(), (n,))
        v0 = np.zeros(n) if v0 is None else np.broadcast_to(np.asarray(v0, dtype=float).ravel(), (n,))
        q0 = phi.T @ m @ u0
        qd0 = phi.T @ m @ v0
        alpha, beta = self.rayleigh()
        w = self.omega_n()
        u = np.zeros((tt.size, n))
        v = np.zeros((tt.size, n))
        a = np.zeros((tt.size, n))
        for i in range(n):
            zeta = 0.5 * (alpha / w[i] + beta * w[i]) if w[i] > 0 else 0.0
            sdof = MassSpringDamper(mass=1.0, damping=2.0 * zeta * w[i], stiffness=w[i] ** 2,
                                    initial_displacement=float(q0[i]), initial_velocity=float(qd0[i]))
            r = sdof.free_response(tt)
            u += np.outer(r.displacement, phi[:, i])
            v += np.outer(r.velocity, phi[:, i])
            a += np.outer(r.acceleration, phi[:, i])
        return IntegrationResult(tt, u, v, a, label="modal",
                                 meta={"method": "modal superposition", "n_modes": n, "damage": self.damage})

    def integrate(self, t: np.ndarray, *, method: str = "newmark", u0: Any = None, v0: Any = None,
                  force: Callable[[float], Any] | np.ndarray | None = None, **options: Any) -> IntegrationResult:
        """Free or forced response by ``"newmark"`` or ``"rk4"`` -- the independent numerical references."""
        tt = np.asarray(t, dtype=float).ravel()
        n = self.n_dof
        u0 = np.zeros(n) if u0 is None else np.broadcast_to(np.asarray(u0, dtype=float).ravel(), (n,))
        v0 = np.zeros(n) if v0 is None else np.broadcast_to(np.asarray(v0, dtype=float).ravel(), (n,))
        args = (self.mass_matrix(), self.damping_matrix(), self.stiffness_matrix(), force, tt)
        if method == "newmark":
            return newmark_beta(*args, u0=u0, v0=v0, **options)
        if method == "rk4":
            return rk4(*args, u0=u0, v0=v0, **options)
        raise ValueError(f"method must be 'newmark' or 'rk4' (the exact reference is modal_response), got {method!r}")

    def equation_residual(self, response: IntegrationResult, *,
                          force: Callable[[float], Any] | np.ndarray | None = None) -> np.ndarray:
        """``M a + C v + K u - F(t)`` at every point, one column of residuals per degree of freedom [N]."""
        tt = response.t
        if force is None:
            load = np.zeros_like(response.displacement)
        elif isinstance(force, np.ndarray):
            load = np.broadcast_to(np.asarray(force, dtype=float), response.displacement.shape)
        else:
            load = np.stack([np.broadcast_to(np.asarray(force(float(ti)), dtype=float).ravel(), (self.n_dof,))
                             for ti in tt])
        return (response.acceleration @ self.mass_matrix().T + response.velocity @ self.damping_matrix().T
                + response.displacement @ self.stiffness_matrix().T - load)

    def relative_residual(self, response: IntegrationResult, *,
                          force: Callable[[float], Any] | np.ndarray | None = None) -> float:
        """``max|residual|`` over the largest force scale of the response -- dimensionless."""
        res = self.equation_residual(response, force=force)
        scale = max(
            float(np.max(np.abs(response.acceleration @ self.mass_matrix().T))),
            float(np.max(np.abs(response.velocity @ self.damping_matrix().T))),
            float(np.max(np.abs(response.displacement @ self.stiffness_matrix().T))),
            1e-300,
        )
        return float(np.max(np.abs(res))) / scale

    # -- energy -------------------------------------------------------------------------------------
    def energy(self, response: IntegrationResult) -> np.ndarray:
        """``1/2 v' M v + 1/2 u' K u`` at every point [J]."""
        return response.energy(self.mass_matrix(), self.stiffness_matrix())

    def energy_balance_defect(self, response: IntegrationResult, *,
                              force: Callable[[float], Any] | np.ndarray | None = None) -> np.ndarray:
        """``dE/dt - (v'F - v'C v)`` [W] -- which is ``-v' (M a + C v + K u - F)``, the residual weighted by velocity.

        The same caveat as in :mod:`~.mass_spring_damper`: it is a second *reading* of the same defect, in watts,
        and not independent evidence.
        """
        m, c, k = self.mass_matrix(), self.damping_matrix(), self.stiffness_matrix()
        tt = response.t
        if force is None:
            load = np.zeros_like(response.displacement)
        elif isinstance(force, np.ndarray):
            load = np.broadcast_to(np.asarray(force, dtype=float), response.displacement.shape)
        else:
            load = np.stack([np.broadcast_to(np.asarray(force(float(ti)), dtype=float).ravel(), (self.n_dof,))
                             for ti in tt])
        dE = np.einsum("ti,ti->t", response.velocity, response.acceleration @ m.T
                       + response.displacement @ k.T)
        supplied = np.einsum("ti,ti->t", response.velocity, load)
        dissipated = np.einsum("ti,ti->t", response.velocity, response.velocity @ c.T)
        return dE - (supplied - dissipated)

    def relative_energy_defect(self, response: IntegrationResult, *,
                               force: Callable[[float], Any] | np.ndarray | None = None) -> float:
        defect = np.max(np.abs(self.energy_balance_defect(response, force=force)))
        m, c, k = self.mass_matrix(), self.damping_matrix(), self.stiffness_matrix()
        v, u, a = response.velocity, response.displacement, response.acceleration
        scale = max(
            float(np.max(np.abs(np.einsum("ti,ti->t", v, v @ c.T)))),
            float(np.max(np.abs(np.einsum("ti,ti->t", v, a @ m.T + u @ k.T)))),
            1e-300,
        )
        return float(defect) / scale

    def couplings(self) -> tuple[NodeCoupling, ...]:
        """One :class:`NodeCoupling` per degree of freedom -- the junctions the chain is assembled from."""
        return tuple(NodeCoupling(self, i) for i in range(self.n_dof))

    def __str__(self) -> str:
        w = self.omega_n() / (2.0 * math.pi)
        dmg = "" if self.damage is None else f", damaged element {self.damage.element} (-{self.damage.severity:.0%})"
        return f"ChainSystem({self.n_dof} DOF, first mode {w[0]:.4g} Hz{dmg})"


def _matrix(values: Any) -> np.ndarray:
    """A response channel as ``(n_t, n_dof)``, whatever it was stored as."""
    a = np.asarray(values, dtype=float)
    return a[:, None] if a.ndim == 1 else a


@dataclass(frozen=True)
class NodeCoupling:
    """The junction at one degree of freedom of a :class:`ChainSystem` -- an entity in its own right.

    Two springs meet at node ``i``: element ``i`` comes in from node ``i - 1`` (the fixed support when ``i = 0``) and
    element ``i + 1`` goes out to node ``i + 1`` (the fixed support when ``i = n - 1``). The balance at the junction is

    .. math::  m_i \\ddot u_i + \\alpha m_i \\dot u_i + \\sum_e \\left[ k_e (u_i - u_j) + \\beta k_e (\\dot u_i - \\dot u_j) \\right] = 0

    -- the node's own inertia and its mass-proportional damper against ground on one side, the two elements' spring and
    stiffness-proportional damper forces on the other. Written out, it is row ``i`` of the assembled residual; the point
    of keeping it apart is that a junction is what a substructure model, a coupling scheme or a damage localisation
    actually exchanges, and that a stiffness lost in one element shows up at the two junctions it touches before it
    shows up in any global quantity.

    ``C = alpha M + beta K`` is what makes the split exact: the ``alpha M`` part is a damper to ground and belongs to the
    node, the ``beta K`` part is a damper between nodes and belongs to the element. A non-proportional ``C`` could not be
    taken apart this way, and this class says so rather than approximating it.
    """

    chain: ChainSystem
    node: int

    def __post_init__(self) -> None:
        if not 0 <= int(self.node) < self.chain.n_dof:
            raise ValueError(f"node {self.node} is not a degree of freedom of a chain with {self.chain.n_dof}")

    @property
    def name(self) -> str:
        return f"{self.chain.name}/node{self.node}"

    @property
    def elements(self) -> tuple[int, int]:
        """The element indices meeting here: ``node`` on the left and ``node + 1`` on the right."""
        return (int(self.node), int(self.node) + 1)

    def describe(self) -> dict[str, Any]:
        i = int(self.node)
        return {"name": self.name, "kind": "node coupling", "node": i, "elements": list(self.elements),
                "stiffnesses": [self.chain.stiffnesses[e] for e in self.elements],
                "mass": self.chain.masses[i], "chain": self.chain.describe()}

    def dependencies(self) -> tuple[Any, ...]:
        """The chain the junction belongs to: its evidence is what the balance here is measured against."""
        return (self.chain,)

    def response(self, t: Any, *, u0: Any = None, v0: Any = None) -> IntegrationResult:
        """The chain's exact modal response -- the motion the junction is asked to balance."""
        return self.chain.modal_response(t, u0=u0, v0=v0)

    def _element_force(self, response: IntegrationResult, element: int) -> np.ndarray:
        """The force ``element`` puts on this node: its spring plus its stiffness-proportional damper [N]."""
        i = int(self.node)
        other = element - 1 if element == i else element
        u = _matrix(response.displacement)
        v = _matrix(response.velocity)
        inside = 0 <= other < self.chain.n_dof
        du = u[:, i] - (u[:, other] if inside else 0.0)
        dv = v[:, i] - (v[:, other] if inside else 0.0)
        k = self.chain.stiffnesses[element]
        return k * du + self.chain.rayleigh()[1] * k * dv

    def residual(self, response: IntegrationResult) -> np.ndarray:
        """The balance at the junction, one value per time [N]; zero for a response that satisfies the equations."""
        i = int(self.node)
        a, v = _matrix(response.acceleration), _matrix(response.velocity)
        alpha, _ = self.chain.rayleigh()
        mass = self.chain.masses[i]
        out = mass * a[:, i] + alpha * mass * v[:, i]
        for element in self.elements:
            out = out + self._element_force(response, element)
        return out

    def relative_residual(self, response: IntegrationResult) -> float:
        """``max|residual|`` over the largest force acting at this node -- dimensionless."""
        i = int(self.node)
        a, v = _matrix(response.acceleration), _matrix(response.velocity)
        alpha, _ = self.chain.rayleigh()
        mass = self.chain.masses[i]
        scale = max(
            float(np.max(np.abs(mass * a[:, i]))),
            float(np.max(np.abs(alpha * mass * v[:, i]))),
            *(float(np.max(np.abs(self._element_force(response, e)))) for e in self.elements),
            1e-300,
        )
        return float(np.max(np.abs(self.residual(response)))) / scale

    def __str__(self) -> str:
        k = ", ".join(f"{self.chain.stiffnesses[e]:.4g}" for e in self.elements)
        return f"NodeCoupling({self.name}: elements {self.elements[0]}|{self.elements[1]}, k = {k} N/m)"
