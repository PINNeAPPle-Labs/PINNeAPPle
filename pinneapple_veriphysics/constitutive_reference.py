"""Reference constitutive laws, used as the oracle the checks are developed and demonstrated against.

A verification layer needs something known-good to be verified against, the way the sensitivity studies have their
analytic test functions. This module starts the reference library with the one every discussion about history starts
with: **small-strain von Mises elastoplasticity with linear isotropic and kinematic hardening**, integrated by a
radial return, with the free energy written out so the dissipation can be computed independently of the model.

The state is exactly the three things the history checks are about:

============  ==================================================================================
``strain``    total strain, ``(3, 3)``
``eps_p``     plastic strain, ``(3, 3)``, deviatoric
``p``         accumulated plastic strain (the isotropic hardening variable)
``alpha``     backstress, ``(3, 3)``, deviatoric (Prager linear kinematic hardening)
============  ==================================================================================

with the free energy per unit volume

.. math::

    \\psi = \\tfrac12 (\\varepsilon - \\varepsilon^p) : \\mathbb{C} : (\\varepsilon - \\varepsilon^p)
           + \\tfrac12 H p^2 + \\frac{3\\,\\boldsymbol{\\alpha}:\\boldsymbol{\\alpha}}{4 C_k}

and the yield surface :math:`\\| \\mathrm{dev}\\,\\sigma - \\alpha \\| = \\sqrt{2/3}\\,(\\sigma_{y0} + H p)`.

This is a *reference*, not a production material library: one linear hardening law, small strains, isothermal. It is
deliberately simple enough that every number it produces can be checked by hand, which is what makes it useful as an
oracle -- and it is the seed of the reference library described in
``docs/strategy/history_aware_verification.md`` §5.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import sqrt

import numpy as np

from .model_adapter import PhysicsModel, from_stateful
from .thermodynamics import deviator

__all__ = ["J2Material", "J2_SQRT23"]

J2_SQRT23 = sqrt(2.0 / 3.0)


@dataclass(frozen=True)
class J2Material:
    """Small-strain J2 plasticity with linear isotropic (``H``) and kinematic (``C_kin``) hardening."""

    E: float = 210e9
    nu: float = 0.3
    sigma_y0: float = 250e6
    H: float = 1e9
    C_kin: float = 5e9

    def __post_init__(self) -> None:
        if not (self.E > 0 and -1.0 < self.nu < 0.5 and self.sigma_y0 > 0):
            raise ValueError("E > 0, -1 < nu < 0.5 and sigma_y0 > 0 are required")
        if self.H < 0 or self.C_kin < 0:
            raise ValueError("hardening moduli must be non-negative")

    # ---- elastic behaviour -------------------------------------------------
    @property
    def lam(self) -> float:
        return self.E * self.nu / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu))

    @property
    def mu(self) -> float:
        return self.E / (2.0 * (1.0 + self.nu))

    def elastic_stress(self, strain: np.ndarray, eps_p: np.ndarray) -> np.ndarray:
        e = np.asarray(strain, dtype=float) - np.asarray(eps_p, dtype=float)
        return self.lam * np.trace(e) * np.eye(3) + 2.0 * self.mu * e

    # ---- the state ---------------------------------------------------------
    def initial_state(self) -> dict[str, np.ndarray]:
        return {"strain": np.zeros((3, 3)), "eps_p": np.zeros((3, 3)), "p": np.zeros(1), "alpha": np.zeros((3, 3))}

    def stress(self, state: Mapping[str, np.ndarray]) -> np.ndarray:
        return self.elastic_stress(np.asarray(state["strain"]), np.asarray(state["eps_p"]))

    def free_energy(self, strain: np.ndarray, state: Mapping[str, np.ndarray] | None = None) -> float:
        """ψ per unit volume of a state, from the strain and the internal variables the model carries.

        This is the *declared* free energy: the thermodynamic checks compare the model's stress and rate against the
        derivative of this quantity, and a model whose stress is not its derivative is caught by
        :func:`pinneapple_veriphysics.thermodynamics.stress_from_free_energy`.
        """
        eps_p = np.zeros((3, 3)) if state is None else np.asarray(state["eps_p"])
        p = 0.0 if state is None else float(np.asarray(state["p"]).reshape(-1)[0])
        alpha = np.zeros((3, 3)) if state is None else np.asarray(state["alpha"])
        e = np.asarray(strain, dtype=float) - eps_p
        elastic = 0.5 * (self.lam * np.trace(e) ** 2 + 2.0 * self.mu * float(np.sum(e * e)))
        isotropic = 0.5 * self.H * p * p
        kinematic = 3.0 * float(np.sum(alpha * alpha)) / (4.0 * self.C_kin) if self.C_kin > 0 else 0.0
        return float(elastic + isotropic + kinematic)

    def free_energy_gradient(self, strain: np.ndarray, state: Mapping[str, np.ndarray] | None = None) -> np.ndarray:
        """∂ψ/∂ε, analytically: for this law it is the stress, which is the point of writing ψ down."""
        return self.elastic_stress(strain, np.zeros((3, 3)) if state is None else np.asarray(state["eps_p"]))

    # ---- integration -------------------------------------------------------
    def integrate(self, state: Mapping[str, np.ndarray], dstrain: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """One increment: radial return, then the stress from the updated plastic strain."""
        eps_p = np.asarray(state["eps_p"], dtype=float)
        alpha = np.asarray(state["alpha"], dtype=float)
        p = float(np.asarray(state["p"]).reshape(-1)[0])
        strain = np.asarray(state["strain"], dtype=float) + np.asarray(dstrain, dtype=float)

        trial = self.elastic_stress(strain, eps_p)
        eta_trial = deviator(trial) - alpha
        norm_eta = float(np.sqrt(np.sum(eta_trial * eta_trial)))
        f = norm_eta - J2_SQRT23 * (self.sigma_y0 + self.H * p)

        if f <= 0.0:
            return ({"strain": strain, "eps_p": eps_p, "p": np.array([p]), "alpha": alpha}, trial)

        direction = eta_trial / norm_eta
        d_lambda = f / ((3.0 * self.mu + self.C_kin) + J2_SQRT23 * self.H)
        eps_p = eps_p + 1.5 * d_lambda * direction
        alpha = alpha + self.C_kin * d_lambda * direction
        p = p + d_lambda
        sigma = self.elastic_stress(strain, eps_p)
        return ({"strain": strain, "eps_p": eps_p, "p": np.array([p]), "alpha": alpha}, sigma)

    def yield_function(self, state: Mapping[str, np.ndarray]) -> float:
        """``f = ||dev σ - α|| - sqrt(2/3)(σy0 + H p)``; zero on the surface, negative inside."""
        sigma = self.stress(state)
        norm = float(np.sqrt(np.sum((deviator(sigma) - np.asarray(state["alpha"])) ** 2)))
        p = float(np.asarray(state["p"]).reshape(-1)[0])
        return norm - J2_SQRT23 * (self.sigma_y0 + self.H * p)

    # ---- test protocols ----------------------------------------------------
    def uniaxial_stress_step(self, state: Mapping[str, np.ndarray], d_eps_11: float, *,
                             iterations: int = 80) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """One increment of a **uniaxial stress** test: the axial strain is prescribed and the lateral strain is
        solved so that ``σ22 = σ33 = 0``, which is what a testing machine does and what the closed-form answer below
        assumes. Strain control alone would be uniaxial *strain*, a different (and much stiffer) problem.

        The lateral strain is monotone in the lateral stress, so a bisection settles it; the result is returned with
        the stress of the converged increment.
        """
        lo, hi = -10.0 * abs(d_eps_11) - 1e-9, 10.0 * abs(d_eps_11) + 1e-9

        def lateral(strain_lat: float):
            increment = np.zeros((3, 3))
            increment[0, 0] = d_eps_11
            increment[1, 1] = strain_lat
            increment[2, 2] = strain_lat
            return self.integrate(state, increment)

        _, sigma_lo = lateral(lo)
        _, sigma_hi = lateral(hi)
        if not (sigma_lo[1, 1] < 0.0 < sigma_hi[1, 1]):
            raise ValueError("the lateral stress does not bracket zero: the increment is too large for a "
                             "uniaxial-stress step")
        best = None
        for _ in range(iterations):
            mid = 0.5 * (lo + hi)
            candidate, sigma = lateral(mid)
            best = (candidate, sigma)
            if sigma[1, 1] > 0.0:
                hi = mid
            else:
                lo = mid
        return best

    # ---- adapter -----------------------------------------------------------
    def as_model(self) -> PhysicsModel:
        """The law as a stateful :class:`~pinneapple_veriphysics.model_adapter.PhysicsModel`, so every check that
        consumes an adapter can run on it, with its provenance recorded."""

        def step(state: Mapping[str, np.ndarray], x: np.ndarray):
            new_states, stresses = [], []
            for row in np.asarray(x, dtype=float):
                strain = np.asarray(row, dtype=float).reshape(3, 3)
                state, sigma = self.integrate(state, strain - np.asarray(state["strain"], dtype=float))
                new_states.append(state)
                stresses.append(sigma.reshape(-1))
            return new_states[-1], np.asarray(stresses)

        model = from_stateful(step, input_names=[f"strain{i}" for i in range(9)],
                              output_names=[f"stress{i}" for i in range(9)],
                              state_names=("strain", "eps_p", "p", "alpha"), framework="j2-reference",
                              units={f"strain{i}": "-" for i in range(9)} |
                                    {f"stress{i}": "Pa" for i in range(9)},
                              source=f"J2 E={self.E:g} nu={self.nu:g} sy={self.sigma_y0:g} H={self.H:g}")
        return model

    def uniaxial_stress_analytic(self, plastic_strain: float) -> float:
        """The closed-form uniaxial answer on the yield surface, for monotonic tension after yield:

        ``σ = σy0 + H p + C_kin sqrt(3/2) p``

        with ``p`` the **isotropic variable** (``state["p"]``), whose relation to the axial plastic strain in this
        flow convention is ``εp_ax = sqrt(3/2) p``. It is an oracle only for that protocol, which is what makes it
        useful: it says nothing about a cyclic or non-proportional path.
        """
        return self.sigma_y0 + self.H * plastic_strain + self.C_kin * sqrt(1.5) * plastic_strain
