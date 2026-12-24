"""Conservative 3-D thermal/solidification reference for a civil steel billet.

Eulerian rectangular control volume, constant prescribed strand velocity,
density and conductivity. The nonlinear, piecewise-linear enthalpy law
accounts for latent heat across a specified freezing interval.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

LIMITATIONS = (
    "Straight, filled rectangular strand with prescribed plug advection and "
    "effective homogeneous steel properties. Boundary film coefficients represent "
    "mould, spray and downstream cooling zones, not conjugate cooling hardware. "
    "No fluid convection/turbulence, dynamic mould/meniscus, shrinkage, deformation, "
    "curved caster, segregation, steel-grade calibration, or experimental/plant validation."
)
ZONE_NAMES = ("mould", "secondary_spray", "downstream")


@dataclass(frozen=True)
class CastingConfig:
    width_m: float = 0.16
    thickness_m: float = 0.12
    length_m: float = 2.5
    nx: int = 8
    ny: int = 8
    nz: int = 20
    speed_m_s: float = 0.02
    duration_s: float = 100.0
    snapshots: int = 11
    density_kg_m3: float = 7400.0
    heat_capacity_j_kg_k: float = 700.0
    conductivity_w_m_k: float = 30.0
    latent_heat_j_kg: float = 270000.0
    solidus_k: float = 1700.0
    liquidus_k: float = 1770.0
    inlet_temperature_k: float = 1810.0
    initial_temperature_k: float = 1810.0
    mould_end_fraction: float = 0.25
    secondary_end_fraction: float = 0.75
    mould_film_w_m2_k: float = 850.0
    spray_film_w_m2_k: float = 250.0
    downstream_film_w_m2_k: float = 35.0
    mould_coolant_k: float = 330.0
    spray_coolant_k: float = 310.0
    downstream_coolant_k: float = 330.0
    max_step_s: float = 0.5
    stability_fraction: float = 0.8

    def __post_init__(self):
        for n in ("nx", "ny", "nz", "snapshots"):
            x = getattr(self, n)
            if type(x) is not int or x < 2:
                raise ValueError(f"{n} must be integer >= 2")
        if not all(math.isfinite(x) for x in vars(self).values()):
            raise ValueError("all inputs must be finite")
        positive = (
            "width_m",
            "thickness_m",
            "length_m",
            "duration_s",
            "density_kg_m3",
            "heat_capacity_j_kg_k",
            "conductivity_w_m_k",
            "latent_heat_j_kg",
            "max_step_s",
        )
        if any(getattr(self, n) <= 0 for n in positive):
            raise ValueError("positive geometry, time, and material constants required")
        if self.speed_m_s < 0 or min(self.film_coefficients) < 0:
            raise ValueError("nonnegative speed and film coefficients required")
        if not 0 < self.mould_end_fraction < self.secondary_end_fraction < 1:
            raise ValueError("cooling zone endpoints must be strictly ordered in (0,1)")
        if not 300.0 <= self.solidus_k < self.liquidus_k <= 2200.0:
            raise ValueError("invalid freezing interval")
        if not all(
            250.0 <= v <= 2300.0
            for v in (*self.coolants, self.inlet_temperature_k, self.initial_temperature_k)
        ):
            raise ValueError("temperature outside declared research domain")
        if max(self.coolants) > min(self.initial_temperature_k, self.inlet_temperature_k):
            raise ValueError("coolant hotter than declared initial/inlet temperature")
        if not 0 < self.stability_fraction <= 1.0:
            raise ValueError("stability fraction must be in (0,1]")
        if self.nx * self.ny * self.nz > 2_000_000:
            raise ValueError("native cell count exceeds reference implementation limit")

    @property
    def film_coefficients(self):
        return self.mould_film_w_m2_k, self.spray_film_w_m2_k, self.downstream_film_w_m2_k

    @property
    def coolants(self):
        return self.mould_coolant_k, self.spray_coolant_k, self.downstream_coolant_k

    @property
    def cell_volume_m3(self):
        return self.width_m * self.thickness_m * self.length_m / (self.nx * self.ny * self.nz)


def phase_from_temperature(c: CastingConfig, temperature):
    """Equilibrium liquid mass fraction over the declared mushy interval."""
    t = np.asarray(temperature, dtype=float)
    # The bounded piecewise constitutive law is not numerical clipping of a prediction.
    return np.minimum(1.0, np.maximum(0.0, (t - c.solidus_k) / (c.liquidus_k - c.solidus_k)))


def specific_enthalpy(c: CastingConfig, temperature):
    """J/kg with zero sensible datum at 0 K; latent contribution L*f_l."""
    t = np.asarray(temperature, dtype=float)
    return c.heat_capacity_j_kg_k * t + c.latent_heat_j_kg * phase_from_temperature(c, t)


def temperature_from_enthalpy(c: CastingConfig, enthalpy):
    """Exact analytic inverse of the monotone piecewise-linear enthalpy law."""
    h = np.asarray(enthalpy, dtype=float)
    cp, latent = c.heat_capacity_j_kg_k, c.latent_heat_j_kg
    hs, hl = cp * c.solidus_k, cp * c.liquidus_k + latent
    mushy_cp = cp + latent / (c.liquidus_k - c.solidus_k)
    return np.where(
        h < hs, h / cp, np.where(h > hl, (h - latent) / cp, c.solidus_k + (h - hs) / mushy_cp)
    )


def zone_overlap(c, z_edges):
    """Fraction of each axial side-face length belonging to each cooling zone."""
    edges = c.length_m * np.array([0.0, c.mould_end_fraction, c.secondary_end_fraction, 1.0])
    lo, hi = z_edges[:-1], z_edges[1:]
    overlap = np.maximum(
        0.0, np.minimum(hi[:, None], edges[1:]) - np.maximum(lo[:, None], edges[:-1])
    )
    return overlap / (hi - lo)[:, None]


@dataclass(frozen=True)
class CastingResult:
    config: CastingConfig
    axes_m: tuple[np.ndarray, np.ndarray, np.ndarray]
    time_s: np.ndarray
    enthalpy_j_kg: np.ndarray
    temperature_k: np.ndarray
    liquid_fraction: np.ndarray
    total_energy_j: np.ndarray
    cumulative_advective_in_j: np.ndarray
    cumulative_advective_out_j: np.ndarray
    cumulative_wall_heat_out_j: np.ndarray
    step_time_s: np.ndarray
    face_heat_rate_w: np.ndarray
    advective_heat_rate_w: np.ndarray
    side_temperature_sum_x_k: np.ndarray
    side_temperature_sum_y_k: np.ndarray
    outlet_enthalpy_sum_j_kg: np.ndarray
    relative_residual: np.ndarray

    @property
    def steps(self):
        return len(self.step_time_s) - 1

    @property
    def coordinates_m(self):
        centers = [(x[1:] + x[:-1]) / 2 for x in self.axes_m]
        return np.stack(np.meshgrid(*centers, indexing="ij"), axis=-1)

    def diagnostics(self):
        c = self.config
        return {
            "native_cell_count": c.nx * c.ny * c.nz,
            "steps": self.steps,
            "max_relative_energy_closure": float(np.max(np.abs(self.relative_residual))),
            "temperature_range_k": [
                float(self.temperature_k.min()),
                float(self.temperature_k.max()),
            ],
            "liquid_fraction_range": [
                float(self.liquid_fraction.min()),
                float(self.liquid_fraction.max()),
            ],
            "final_wall_heat_removed_j": dict(
                zip(ZONE_NAMES, self.cumulative_wall_heat_out_j[-1].tolist(), strict=True)
            ),
            "nominal_residence_s": c.length_m / c.speed_m_s if c.speed_m_s > 0 else None,
            "limitations": LIMITATIONS,
            "validated": False,
        }


def solve_continuous_casting(config: CastingConfig | None = None):
    """Explicit conservative cell-integrated enthalpy with plug-flow advection.

    Pairwise conductive face fluxes cancel exactly between neighboring cells.
    Fixed feed enthalpy at z=0, upwind outflow at z=L; diffusive axial faces
    insulated. Four transverse side walls have zonewise Robin films including
    the half-cell conduction resistance. Zone overlap is exact for each
    rectangular side face. The step ledger records actual boundary powers
    used in the update, including separate cooling zones.
    """
    c = CastingConfig() if config is None else config
    if not isinstance(c, CastingConfig):
        raise TypeError("config must be CastingConfig")
    axes = tuple(
        np.linspace(0, length, n + 1)
        for length, n in ((c.width_m, c.nx), (c.thickness_m, c.ny), (c.length_m, c.nz))
    )
    dx, dy, dz = (a[1] - a[0] for a in axes)
    mass = c.density_kg_m3 * dx * dy * dz
    k = c.conductivity_w_m_k
    h = np.asarray(c.film_coefficients)
    coolants = np.asarray(c.coolants)
    fractions = zone_overlap(c, axes[2])
    # Half-cell normal conduction and film thermal resistance in series,
    # independently for x- and y-normal faces and each zone segment.
    hx = h / (1 + h * dx / (2 * k))
    hy = h / (1 + h * dy / (2 * k))
    gx = fractions * hx * dy * dz
    gy = fractions * hy * dx * dz
    conductances = np.array([k * dy * dz / dx, k * dx * dz / dy, k * dx * dy / dz])
    mdot = c.density_kg_m3 * c.speed_m_s * dx * dy
    # Overbounds every cell's total outflow/conductive/Robin derivative.
    # dh/dT >= cp, so this sufficient CFL bound ensures a monotone update.
    rate = mdot / mass + (2 * conductances.sum() + gx.sum(axis=1).max() + gy.sum(axis=1).max()) / (
        mass * c.heat_capacity_j_kg_k
    )
    step_max = min(c.max_step_s, c.stability_fraction / rate)
    times = np.linspace(0, c.duration_s, c.snapshots)
    counts = [math.ceil((b - a) / step_max) for a, b in zip(times[:-1], times[1:], strict=True)]
    if sum(counts) * c.nx * c.ny * c.nz > 300_000_000:
        raise ValueError("requested explicit simulation exceeds work budget")
    e = np.full((c.nx, c.ny, c.nz), specific_enthalpy(c, c.initial_temperature_k))
    feed = float(specific_enthalpy(c, c.inlet_temperature_k))
    history = [e.copy()]
    totals = [float(mass * e.sum())]
    inflow, outflow = [0.0], [0.0]
    wall = [np.zeros(3)]
    step_times, face_rates, advection_rates = [0.0], [], []
    side_x, side_y, outlet_h = [], [], []
    minimum = min(c.initial_temperature_k, c.inlet_temperature_k, *c.coolants)
    maximum = max(c.initial_temperature_k, c.inlet_temperature_k)
    ti, to, tw = 0.0, 0.0, np.zeros(3)
    for n, count in enumerate(counts):
        dt = (times[n + 1] - times[n]) / count
        for step in range(count):
            t = temperature_from_enthalpy(c, e)
            power = np.zeros_like(e)
            # Pairwise conductance; positive flux means left -> right.
            for axis, g in enumerate(conductances):
                left = [slice(None)] * 3
                right = left.copy()
                left[axis] = slice(None, -1)
                right[axis] = slice(1, None)
                il, ir = tuple(left), tuple(right)
                q = g * (t[il] - t[ir])
                power[il] -= q
                power[ir] += q
            # Donor-cell advective enthalpy flux.
            qadv = mdot * (
                np.concatenate((np.full((c.nx, c.ny, 1), feed), e[:, :, :-1]), axis=-1) - e
            )
            power += qadv
            qin = float(mdot * c.nx * c.ny * feed)
            qout = float(mdot * e[:, :, -1].sum())
            # Raw pre-update boundary state reductions: the linear Robin and
            # donor-face fluxes can be reconstructed independently from these.
            side_x.append((t[0, :, :] + t[-1, :, :]).sum(axis=0))
            side_y.append((t[:, 0, :] + t[:, -1, :]).sum(axis=0))
            outlet_h.append(float(e[:, :, -1].sum()))
            zones = np.zeros(3)
            for idx in (0, -1):
                qx = (t[idx, :, :, None] - coolants) * gx
                qy = (t[:, idx, :, None] - coolants) * gy
                power[idx, :, :] -= qx.sum(axis=-1)
                power[:, idx, :] -= qy.sum(axis=-1)
                zones += qx.sum(axis=(0, 1)) + qy.sum(axis=(0, 1))
            e += dt * power / mass
            next_t = temperature_from_enthalpy(c, e)
            if (
                not np.isfinite(e).all()
                or next_t.min() < minimum - 1e-7
                or next_t.max() > maximum + 1e-7
            ):
                raise RuntimeError("thermal maximum principle failed; no clipping or fallback")
            ti += dt * qin
            to += dt * qout
            tw += dt * zones
            step_times.append(float(times[n] + (step + 1) * dt))
            face_rates.append(zones.copy())
            advection_rates.append((qin, qout))
        history.append(e.copy())
        totals.append(float(mass * e.sum()))
        inflow.append(ti)
        outflow.append(to)
        wall.append(tw.copy())
    H, E = np.asarray(history), np.asarray(totals)
    T = temperature_from_enthalpy(c, H)
    f = phase_from_temperature(c, T)
    inflow, outflow, wall = np.asarray(inflow), np.asarray(outflow), np.asarray(wall)
    res = E - E[0] - inflow + outflow + wall.sum(axis=1)
    scale = np.maximum(1.0, abs(E[0]) + abs(inflow) + abs(outflow) + abs(wall).sum(axis=1))
    relative = res / scale
    if np.max(np.abs(relative)) > 1e-9:
        raise RuntimeError("native energy ledger failed")
    return CastingResult(
        c,
        axes,
        times,
        H,
        T,
        f,
        E,
        inflow,
        outflow,
        wall,
        np.asarray(step_times),
        np.asarray(face_rates),
        np.asarray(advection_rates),
        np.asarray(side_x),
        np.asarray(side_y),
        np.asarray(outlet_h),
        relative,
    )
