"""Scoped binary equilibrium and nonisothermal solid-state kinetics.

Two equal-curvature convex phenomenological Gibbs branches yield the exact
global convex hull; user coefficients are not a CALPHAD database. A half-slab
heat equation is coupled one-way to local relaxation. No latent heat, solute
transport between cells, grain morphology or steel-grade calibration.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded

R_GAS = 8.314462618
LIMITATIONS = (
    "Illustrative two-phase, binary, equal-curvature Gibbs model (mole fractions, J/mol); "
    "not Fe-C CALPHAD or a material database. Local first-order Arrhenius relaxation "
    "with instantaneous constrained partitioning; no nucleation, grain/morphology, "
    "diffusion between cells, transformation heat feedback or stress. Half-slab sensible "
    "thermal finite volume, uniform transverse conditions; no field/industrial validation."
)


@dataclass(frozen=True)
class BinaryGibbs:
    """g_alpha=k/2(x-a)^2; g_beta=k/2(x-b)^2 - ds*(T-T0).

    Temperature and composition range are explicit. A valid model must have
    interior common-tangent endpoints throughout its declared temperature range.
    Pure-phase extents are evaluated on the closed composition interval [0,1].
    """

    curvature_j_mol: float = 30000.0
    alpha_minimum: float = 0.18
    beta_minimum: float = 0.62
    entropy_j_mol_k: float = 6.0
    transition_k: float = 900.0
    min_temperature_k: float = 600.0
    max_temperature_k: float = 1200.0

    def __post_init__(self):
        vals = np.asarray(list(self.__dict__.values()), float)
        if not np.isfinite(vals).all() or not (
            self.curvature_j_mol > 0
            and 0 < self.alpha_minimum < self.beta_minimum < 1
            and self.entropy_j_mol_k > 0
            and 0 < self.min_temperature_k < self.transition_k < self.max_temperature_k
        ):
            raise ValueError("invalid Gibbs parameters")
        self.tie_line(np.array([self.min_temperature_k, self.max_temperature_k]))

    def tie_line(self, T):
        T = np.asarray(T, float)
        if not np.isfinite(T).all() or np.any(
            (T < self.min_temperature_k) | (T > self.max_temperature_k)
        ):
            raise ValueError("temperature outside declared Gibbs model")
        slope = (
            -self.entropy_j_mol_k
            * (T - self.transition_k)
            / (self.beta_minimum - self.alpha_minimum)
        )
        a = self.alpha_minimum + slope / self.curvature_j_mol
        b = self.beta_minimum + slope / self.curvature_j_mol
        if np.any((a < 0) | (b > 1)):
            raise ValueError("common tangent leaves composition domain")
        return a, b, slope

    def energies(self, T, x):
        T, x = np.broadcast_arrays(np.asarray(T, float), np.asarray(x, float))
        self.tie_line(T)
        if not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
            raise ValueError("composition must lie in [0,1]")
        return (
            0.5 * self.curvature_j_mol * (x - self.alpha_minimum) ** 2,
            0.5 * self.curvature_j_mol * (x - self.beta_minimum) ** 2
            - self.entropy_j_mol_k * (T - self.transition_k),
        )

    def equilibrium(self, T, x):
        """Exact global minimum on the convex hull, with lever-rule fractions."""
        T, x = np.broadcast_arrays(np.asarray(T, float), np.asarray(x, float))
        a, b, _ = self.tie_line(T)
        if not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
            raise ValueError("composition must lie in [0,1]")
        beta = np.clip((x - a) / (b - a), 0.0, 1.0)
        xa = np.minimum(a, x)
        xb = np.maximum(b, x)
        ga, _ = self.energies(T, xa)
        _, gb = self.energies(T, xb)
        return beta, xa, xb, (1 - beta) * ga + beta * gb

    def constrained_partition(self, T, x, beta):
        """Minimise total Gibbs at a fixed kinetic beta fraction and bulk x.

        Solve convex quadratic with equality constraint and closed box bounds.
        Composition of an absent phase is only a virtual minimizer, not a
        measurable physical phase composition.
        """
        T, x, beta = np.broadcast_arrays(
            np.asarray(T, float), np.asarray(x, float), np.asarray(beta, float)
        )
        self.tie_line(T)
        if (
            not np.isfinite(x).all()
            or not np.isfinite(beta).all()
            or np.any((x < 0) | (x > 1) | (beta < 0) | (beta > 1))
        ):
            raise ValueError("invalid partition composition/fraction")
        # Eliminate phase composition difference d. Positive difference is
        # optimal, capped by both physical bounds. At endpoints avoid divide by zero.
        delta = np.full_like(beta, self.beta_minimum - self.alpha_minimum)
        da = np.divide(x, beta, out=np.full_like(beta, np.inf), where=beta > 0)
        db = np.divide(1 - x, 1 - beta, out=np.full_like(beta, np.inf), where=beta < 1)
        d = np.minimum(delta, np.minimum(da, db))
        xa = x - beta * d
        xb = x + (1 - beta) * d
        # Roundoff-only protection of endpoints in constrained minimizer.
        xa = np.maximum(0.0, xa)
        xb = np.minimum(1.0, xb)
        ga, _ = self.energies(T, xa)
        _, gb = self.energies(T, xb)
        return xa, xb, (1 - beta) * ga + beta * gb


@dataclass(frozen=True)
class HeatTreatmentConfig:
    half_thickness_m: float = 0.02
    width_m: float = 0.1
    length_m: float = 0.2
    bulk_b_mole_fraction: float = 0.34
    initial_k: float = 650.0
    peak_furnace_k: float = 1100.0
    final_furnace_k: float = 650.0
    heat_duration_s: float = 180.0
    soak_duration_s: float = 150.0
    cool_duration_s: float = 300.0
    film_w_m2k: float = 180.0
    conductivity_w_mk: float = 30.0
    volumetric_heat_capacity_j_m3k: float = 4.5e6
    rate_at_reference_per_s: float = 0.035
    activation_energy_j_mol: float = 42000.0
    reference_temperature_k: float = 900.0
    cells: int = 24
    steps_per_stage: int = 80
    gibbs: BinaryGibbs = BinaryGibbs()

    def __post_init__(self):
        vals = [v for k, v in self.__dict__.items() if k != "gibbs"]
        if not np.isfinite(vals).all() or min(vals) <= 0 or self.bulk_b_mole_fraction >= 1:
            raise ValueError("invalid positive heat treatment parameters")
        if (
            not isinstance(self.cells, int)
            or not isinstance(self.steps_per_stage, int)
            or min(self.cells, self.steps_per_stage) < 2
        ):
            raise ValueError("integer cell/time resolution >=2 required")
        if not (
            self.initial_k < self.peak_furnace_k and self.final_furnace_k < self.peak_furnace_k
        ):
            raise ValueError("expected heat-soak-cool schedule")
        self.gibbs.tie_line(
            [
                self.initial_k,
                self.peak_furnace_k,
                self.final_furnace_k,
                self.reference_temperature_k,
            ]
        )

    @property
    def area_m2(self):
        return self.width_m * self.length_m


@dataclass(frozen=True)
class HeatTreatmentResult:
    time_s: np.ndarray
    x_m: np.ndarray
    furnace_temperature_k: np.ndarray
    temperature_k: np.ndarray
    beta_fraction: np.ndarray
    alpha_composition: np.ndarray
    beta_composition: np.ndarray
    beta_equilibrium: np.ndarray
    gibbs_j_mol: np.ndarray
    equilibrium_gibbs_j_mol: np.ndarray
    surface_heat_w: np.ndarray
    cumulative_heat_j: np.ndarray
    sensible_inventory_j: np.ndarray

    def diagnostics(self, c):
        mass = (
            1 - self.beta_fraction
        ) * self.alpha_composition + self.beta_fraction * self.beta_composition
        heat = self.sensible_inventory_j - self.sensible_inventory_j[0] - self.cumulative_heat_j
        return {
            "max_composition_residual": float(np.max(abs(mass - c.bulk_b_mole_fraction))),
            "max_relative_sensible_energy_residual": float(
                np.max(abs(heat)) / max(np.max(abs(self.cumulative_heat_j)), 1.0)
            ),
            "min_gibbs_excess_j_mol": float(
                np.min(self.gibbs_j_mol - self.equilibrium_gibbs_j_mol)
            ),
        }


def schedule(c):
    n = c.steps_per_stage
    t = np.r_[
        np.linspace(0, c.heat_duration_s, n + 1),
        c.heat_duration_s + np.linspace(0, c.soak_duration_s, n + 1)[1:],
        c.heat_duration_s + c.soak_duration_s + np.linspace(0, c.cool_duration_s, n + 1)[1:],
    ]
    gas = np.r_[
        np.linspace(c.initial_k, c.peak_furnace_k, n + 1),
        np.full(n, c.peak_furnace_k),
        np.linspace(c.peak_furnace_k, c.final_furnace_k, n + 1)[1:],
    ]
    return t, gas


def solve_heat_treatment(c: HeatTreatmentConfig):
    """Implicit conservative heat FV and exact frozen-endpoint kinetic update."""
    time, gas = schedule(c)
    n = c.cells
    dx = c.half_thickness_m / n
    x = (np.arange(n) + 0.5) * dx
    storage = c.volumetric_heat_capacity_j_m3k * c.area_m2 * dx
    interior = c.conductivity_w_mk * c.area_m2 / dx
    film = c.area_m2 / (dx / (2 * c.conductivity_w_mk) + 1 / c.film_w_m2k)
    temp = np.empty((len(time), n))
    temp[0] = c.initial_k
    beta = np.empty_like(temp)
    eq = np.empty_like(temp)
    xa = np.empty_like(temp)
    xb = np.empty_like(temp)
    energy = np.empty_like(temp)
    eq_energy = np.empty_like(temp)
    heat = np.zeros(len(time))
    ledger = np.zeros(len(time))
    eq[0], _, _, eq_energy[0] = c.gibbs.equilibrium(temp[0], c.bulk_b_mole_fraction)
    beta[0] = eq[0]
    xa[0], xb[0], energy[0] = c.gibbs.constrained_partition(
        temp[0], c.bulk_b_mole_fraction, beta[0]
    )
    for i, dt in enumerate(np.diff(time), 1):
        bands = np.zeros((3, n))
        bands[0, 1:] = -interior
        bands[2, :-1] = -interior
        bands[1] = storage / dt + 2 * interior
        bands[1, 0] -= interior
        bands[1, -1] += film - interior
        rhs = storage / dt * temp[i - 1]
        rhs[-1] += film * gas[i]
        temp[i] = solve_banded((1, 1), bands, rhs)
        heat[i] = film * (gas[i] - temp[i, -1])
        ledger[i] = ledger[i - 1] + dt * heat[i]
        eq[i], _, _, eq_energy[i] = c.gibbs.equilibrium(temp[i], c.bulk_b_mole_fraction)
        rate = c.rate_at_reference_per_s * np.exp(
            -c.activation_energy_j_mol / R_GAS * (1 / temp[i] - 1 / c.reference_temperature_k)
        )
        weight = -np.expm1(-rate * dt)
        beta[i] = beta[i - 1] + weight * (eq[i] - beta[i - 1])
        xa[i], xb[i], energy[i] = c.gibbs.constrained_partition(
            temp[i], c.bulk_b_mole_fraction, beta[i]
        )
    result = HeatTreatmentResult(
        time, x, gas, temp, beta, xa, xb, eq, energy, eq_energy, heat, ledger, storage * temp.sum(1)
    )
    d = result.diagnostics(c)
    if (
        d["max_composition_residual"] > 1e-12
        or d["max_relative_sensible_energy_residual"] > 1e-9
        or d["min_gibbs_excess_j_mol"] < -1e-8
        or not np.isfinite(temp).all()
        or np.any((beta < 0) | (beta > 1))
    ):
        raise RuntimeError(f"native heat-treatment ledger failed: {d}")
    return result
