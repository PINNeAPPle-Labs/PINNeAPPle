"""Layered one-dimensional oedometric Biot consolidation.

Incremental small-strain quasi-static vertical mechanics is eliminated exactly:
epsilon=(alpha*delta_p-delta_L)/M, tensile strain positive; total compressive
stress increment equals applied load delta_L. Fluid content increment is
alpha*epsilon+S*delta_p. A conservative implicit FV solves this coupled
storage using harmonic Darcy face transmissivity, top drained pressure and
a no-flow bottom. Not a basin-scale, nonlinear rock/fault or field-calibrated model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded

LIMITATIONS = (
    "One-dimensional layered oedometric incremental linear saturated Biot model; "
    "laterally constrained, constant permeability and constrained modulus, no gravity "
    "increment, fault, fracture, plasticity, changing geometry, multiphase, 3-D basin "
    "subsidence or field calibration/qualification. Incremental small strains relative "
    "to an initial equilibrium; fluid-content change is a linearized volume measure."
)


@dataclass(frozen=True)
class BiotConfig:
    thickness_m: float = 50.0
    area_m2: float = 400.0
    lower_fraction: float = 0.55
    lower_modulus_pa: float = 2.5e9
    upper_modulus_pa: float = 1.8e9
    lower_biot: float = 0.80
    upper_biot: float = 0.90
    lower_storage_per_pa: float = 1.2e-10
    upper_storage_per_pa: float = 1.8e-10
    lower_permeability_m2: float = 7e-16
    upper_permeability_m2: float = 1.6e-15
    fluid_viscosity_pa_s: float = 0.001
    initial_pressure_pa: float = 12e6
    depletion_pa: float = 3e6
    load_increment_pa: float = 0.7e6
    depletion_ramp_s: float = 3 * 86400.0
    hold_s: float = 20 * 86400.0
    recovery_s: float = 12 * 86400.0
    recovery_overpressure_fraction: float = 0.20
    cells_per_layer: int = 24
    steps_per_stage: int = 60

    def __post_init__(self):
        vals = np.array(list(self.__dict__.values()), float)
        if not np.isfinite(vals).all() or min(vals) < 0:
            raise ValueError("finite nonnegative Biot parameters required")
        positive = [
            self.thickness_m,
            self.area_m2,
            self.lower_modulus_pa,
            self.upper_modulus_pa,
            self.lower_storage_per_pa,
            self.upper_storage_per_pa,
            self.lower_permeability_m2,
            self.upper_permeability_m2,
            self.fluid_viscosity_pa_s,
            self.initial_pressure_pa,
            self.depletion_ramp_s,
            self.hold_s,
            self.recovery_s,
        ]
        if (
            min(positive) <= 0
            or not 0.1 < self.lower_fraction < 0.9
            or not 0 < self.lower_biot <= 1
            or not 0 < self.upper_biot <= 1
            or not 0 <= self.depletion_pa < self.initial_pressure_pa
            or not 0 <= self.recovery_overpressure_fraction <= 1
            or not isinstance(self.cells_per_layer, int)
            or not 4 <= self.cells_per_layer <= 300
            or not isinstance(self.steps_per_stage, int)
            or not 5 <= self.steps_per_stage <= 1000
        ):
            raise ValueError("outside declared oedometric model domain")

    @property
    def edges_m(self):
        lower = self.thickness_m * self.lower_fraction
        return np.r_[
            np.linspace(0, lower, self.cells_per_layer + 1),
            np.linspace(lower, self.thickness_m, self.cells_per_layer + 1)[1:],
        ]

    @property
    def dz_m(self):
        return np.diff(self.edges_m)

    @property
    def centres_m(self):
        z = self.edges_m
        return 0.5 * (z[:-1] + z[1:])

    def layer_values(self, a, b):
        return np.repeat([a, b], self.cells_per_layer)

    @property
    def material(self):
        M = self.layer_values(self.lower_modulus_pa, self.upper_modulus_pa)
        alpha = self.layer_values(self.lower_biot, self.upper_biot)
        S = self.layer_values(self.lower_storage_per_pa, self.upper_storage_per_pa)
        k = self.layer_values(self.lower_permeability_m2, self.upper_permeability_m2)
        return M, alpha, S, k


@dataclass(frozen=True)
class BiotSchedule:
    """Time, top-pressure increment and applied compressive-load increment."""

    time_s: np.ndarray
    top_pressure_increment_pa: np.ndarray
    load_increment_pa: np.ndarray

    def arrays(self):
        t, p, L = map(
            lambda v: np.asarray(v, dtype=float),
            (self.time_s, self.top_pressure_increment_pa, self.load_increment_pa),
        )
        if (
            t.ndim != 1
            or t.size < 2
            or p.shape != t.shape
            or L.shape != t.shape
            or not all(np.isfinite(v).all() for v in (t, p, L))
            or t[0] != 0
            or np.any(np.diff(t) <= 0)
        ):
            raise ValueError("invalid Biot boundary/load schedule")
        return t, p, L


def depletion_schedule(c: BiotConfig):
    n = c.steps_per_stage
    t = np.r_[
        np.linspace(0, c.depletion_ramp_s, n + 1),
        c.depletion_ramp_s + np.linspace(0, c.hold_s, n + 1)[1:],
        c.depletion_ramp_s + c.hold_s + np.linspace(0, c.recovery_s, n + 1)[1:],
    ]
    boundary = np.r_[
        np.linspace(0, -c.depletion_pa, n + 1),
        np.full(n, -c.depletion_pa),
        np.linspace(-c.depletion_pa, c.recovery_overpressure_fraction * c.depletion_pa, n + 1)[1:],
    ]
    load = np.r_[np.linspace(0, c.load_increment_pa, n + 1), np.full(2 * n, c.load_increment_pa)]
    return BiotSchedule(t, boundary, load)


@dataclass(frozen=True)
class BiotResult:
    time_s: np.ndarray
    edges_m: np.ndarray
    top_pressure_increment_pa: np.ndarray
    applied_load_increment_pa: np.ndarray
    pressure_increment_pa: np.ndarray
    strain: np.ndarray
    displacement_faces_m: np.ndarray
    effective_compression_increment_pa: np.ndarray
    fluid_content_increment: np.ndarray
    darcy_flux_faces_m_s: np.ndarray
    cumulative_top_outflow_m3: np.ndarray
    fluid_inventory_increment_m3: np.ndarray

    @property
    def compaction_m(self):
        return -self.displacement_faces_m[:, -1]

    def diagnostics(self, c):
        _, alpha, _, _ = c.material
        total = self.effective_compression_increment_pa + alpha * self.pressure_increment_pa
        stress = float(
            np.max(abs(total - self.applied_load_increment_pa[:, None]))
            / max(float(np.max(abs(self.applied_load_increment_pa))), 1.0)
        )
        mass = (
            self.fluid_inventory_increment_m3
            - self.fluid_inventory_increment_m3[0]
            + self.cumulative_top_outflow_m3
        )
        scale = max(
            float(
                np.max(
                    abs(self.fluid_inventory_increment_m3 - self.fluid_inventory_increment_m3[0])
                )
            ),
            float(np.max(abs(self.cumulative_top_outflow_m3))),
            1.0,
        )
        return {
            "max_relative_fluid_content_residual": float(np.max(abs(mass)) / scale),
            "max_relative_force_balance_residual": stress,
            "maximum_compaction_m": float(self.compaction_m.max()),
            "final_compaction_m": float(self.compaction_m[-1]),
            "final_cumulative_top_outflow_m3": float(self.cumulative_top_outflow_m3[-1]),
        }


def solve_biot(c: BiotConfig, *, schedule=None, initial_pressure_increment_pa=0.0):
    """Actual implicit conservative two-layer FV with exact elastic equilibrium.

    A custom initial excess pressure/load can represent a sudden undrained
    load before t=0 for the classical consolidation limit. All pressures are
    increments; physical absolute pore pressure must remain positive.
    """
    if schedule is None:
        schedule = depletion_schedule(c)
    t, pb, L = schedule.arrays()
    dz = c.dz_m
    M, alpha, S, k = c.material
    n = len(dz)
    if np.any(c.initial_pressure_pa + pb <= 0):
        raise ValueError("nonpositive boundary absolute pressure")
    # Effective storage derived by eliminating quasi-static mechanics.
    C = S + alpha**2 / M
    # Conductance per unit area across half-cell resistances.
    lam = k / c.fluid_viscosity_pa_s
    G = 1 / (dz[:-1] / (2 * lam[:-1]) + dz[1:] / (2 * lam[1:]))
    top = 2 * lam[-1] / dz[-1]
    p = np.empty((len(t), n))
    p[0] = np.broadcast_to(np.asarray(initial_pressure_increment_pa, float), (n,))
    if not np.isfinite(p[0]).all() or np.any(c.initial_pressure_pa + p[0] <= 0):
        raise ValueError("invalid initial pore pressure")
    flux = np.zeros((len(t), n + 1))

    def face_flux(q, boundary):
        return np.r_[0.0, G * (q[:-1] - q[1:]), top * (q[-1] - boundary)]

    flux[0] = face_flux(p[0], pb[0])
    for i, dt in enumerate(np.diff(t), 1):
        # C dz Δp/dt + div Darcy flux = alpha dz/M ΔL/dt.
        storage = C * dz / dt
        bands = np.zeros((3, n))
        bands[0, 1:] = -G
        bands[2, :-1] = -G
        bands[1] = storage
        bands[1, :-1] += G
        bands[1, 1:] += G
        bands[1, -1] += top
        rhs = storage * p[i - 1] + alpha * dz / M * (L[i] - L[i - 1]) / dt
        rhs[-1] += top * pb[i]
        p[i] = solve_banded((1, 1), bands, rhs)
        flux[i] = face_flux(p[i], pb[i])
    eps = (alpha * p - L[:, None]) / M
    if (
        not np.isfinite(p).all()
        or np.any(c.initial_pressure_pa + p <= 0)
        or np.max(abs(eps)) > 0.02
    ):
        raise RuntimeError("native pressure or small-strain scope violated")
    displacement = np.column_stack((np.zeros(len(t)), np.cumsum(eps * dz, axis=1)))
    eff = -M * eps
    fluid = alpha * eps + S * p
    inventory = c.area_m2 * (fluid * dz).sum(1)
    cumulative = np.r_[0.0, np.cumsum(np.diff(t) * flux[1:, -1] * c.area_m2)]
    result = BiotResult(
        t, c.edges_m, pb, L, p, eps, displacement, eff, fluid, flux, cumulative, inventory
    )
    d = result.diagnostics(c)
    if (
        max(d["max_relative_fluid_content_residual"], d["max_relative_force_balance_residual"])
        > 1e-9
    ):
        raise RuntimeError(f"Biot native balance failed: {d}")
    return result


def terzaghi_excess_pressure(z, t, H, diffusivity, p_initial, terms=400):
    """Homogeneous analytical limit: bottom sealed, top drained, initial
    uniform excess pressure; eigenfunction solution at positive times.
    """
    z = np.asarray(z, float)
    t = np.asarray(t, float)
    if (
        np.any(t <= 0)
        or np.any((z < 0) | (z > H))
        or min(H, diffusivity, p_initial) <= 0
        or terms < 1
    ):
        raise ValueError("invalid analytic consolidation query")
    n = np.arange(terms)
    k = (n + 0.5) * np.pi / H
    coefficients = 2 * (-1.0) ** n / (k * H)
    return p_initial * np.einsum(
        "...n,zn,n->...z",
        np.exp(-diffusivity * t[..., None] * k * k),
        np.cos(z[:, None] * k),
        coefficients,
    )
