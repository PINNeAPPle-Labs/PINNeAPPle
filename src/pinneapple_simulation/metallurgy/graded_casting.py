"""Graded 3-D enthalpy finite-volume casting reference.

Straight rectangular strand, prescribed plug velocity and effective steel
properties; nonuniform transverse control volumes concentrate cells near the
four cooling walls. Facewise area-averaged films vary smoothly *within* each
zone in axial direction and across each face. Zone discontinuities are
explicit; no actual spray CFD or mould hardware. Solidification is equilibrium
enthalpy, not fluid flow, shell deformation or grade/plant calibration.
"""

import math
from dataclasses import dataclass

import numpy as np

from .continuous_casting import (
    ZONE_NAMES,
    CastingConfig,
    phase_from_temperature,
    specific_enthalpy,
    temperature_from_enthalpy,
)


@dataclass(frozen=True)
class GradedCastingConfig(CastingConfig):
    nx: int = 16
    ny: int = 16
    nz: int = 40
    transverse_grading: float = 0.45
    transverse_film_variation: float = 0.35
    axial_film_variation: float = 0.3

    def __post_init__(self):
        super().__post_init__()
        if not 0 <= self.transverse_grading <= 0.8:
            raise ValueError("transverse grading must be in [0,.8]")
        if (
            not 0 <= self.transverse_film_variation <= 0.9
            or not 0 <= self.axial_film_variation <= 0.9
        ):
            raise ValueError("film variations must be in [0,.9]")


def graded_axes(c):
    def grade(length, n):
        u = np.linspace(0, 1, n + 1)
        return length * (u - c.transverse_grading * np.sin(2 * np.pi * u) / (2 * np.pi))

    return grade(c.width_m, c.nx), grade(c.thickness_m, c.ny), np.linspace(0, c.length_m, c.nz + 1)


def face_conductances(c, axes):
    """Each lateral face and cooling-zone segment in W/K, including half-cell resistance.

    Film varies by a mean-one parabolic transverse profile and linear axial
    profile. Compute the exact segment-average film coefficient, then use
    constant segment-average Robin film in series with half-cell conduction.
    """
    x, y, z = axes
    dx, dy = np.diff(x), np.diff(y)
    edges = c.length_m * np.array([0.0, c.mould_end_fraction, c.secondary_end_fraction, 1.0])
    lo = np.maximum(z[:-1, None], edges[:-1])
    hi = np.maximum(lo, np.minimum(z[1:, None], edges[1:]))
    overlap = hi - lo
    u = ((lo + hi) / 2 - edges[:-1]) / np.diff(edges)
    axial = np.where(overlap > 0, 1 + c.axial_film_variation * (1 - 2 * u), 1.0)

    def transverse(edges):
        u, v = edges[:-1] / edges[-1], edges[1:] / edges[-1]
        # Mean of 6s(1-s)-1 on each transverse cell interval.
        return 1 + c.transverse_film_variation * (3 * (v + u) - 2 * (v * v + u * v + u * u) - 1)

    h = np.array(c.film_coefficients)

    def conduct(edges, dnormal):
        film = transverse(edges)[:, None, None] * axial[None, :, :] * h
        return (
            film
            / (1 + film * dnormal / (2 * c.conductivity_w_m_k))
            * np.diff(edges)[:, None, None]
            * overlap[None, :, :]
        )

    return conduct(y, dx[0]), conduct(y, dx[-1]), conduct(x, dy[0]), conduct(x, dy[-1])


@dataclass(frozen=True)
class GradedCastingResult:
    config: GradedCastingConfig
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
    # Actual pre-update side temperatures and outlet cell enthalpies permit an
    # independent face-by-face replay even with nonuniform mesh and films.
    x_lo_k: np.ndarray
    x_hi_k: np.ndarray
    y_lo_k: np.ndarray
    y_hi_k: np.ndarray
    outlet_h_j_kg: np.ndarray
    relative_residual: np.ndarray

    @property
    def steps(self):
        return self.step_time_s.size - 1

    @property
    def coordinates_m(self):
        centers = [(a[1:] + a[:-1]) / 2 for a in self.axes_m]
        return np.stack(np.meshgrid(*centers, indexing="ij"), axis=-1)

    @property
    def cell_volumes_m3(self):
        dx, dy, dz = map(np.diff, self.axes_m)
        return dx[:, None, None] * dy[None, :, None] * dz[None, None, :]

    @property
    def solid_mass_fraction(self):
        return ((1 - self.liquid_fraction) * self.cell_volumes_m3).sum(
            axis=(1, 2, 3)
        ) / self.cell_volumes_m3.sum()

    def diagnostics(self):
        return {
            "native_cell_count": int(np.prod(self.cell_volumes_m3.shape)),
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
            "final_solid_mass_fraction": float(self.solid_mass_fraction[-1]),
            "outlet_solid_mass_fraction": float(
                np.average(
                    1 - self.liquid_fraction[-1, :, :, -1], weights=self.cell_volumes_m3[:, :, -1]
                )
            ),
            "final_wall_heat_removed_j": dict(
                zip(ZONE_NAMES, self.cumulative_wall_heat_out_j[-1].tolist(), strict=True)
            ),
            "nominal_residence_s": self.config.length_m / self.config.speed_m_s
            if self.config.speed_m_s
            else None,
            "limitations": __doc__,
            "validated": False,
        }


def solve_graded_casting(config=None):
    """Explicit shared-face FV enthalpy transport over a graded Cartesian mesh."""
    c = GradedCastingConfig() if config is None else config
    if not isinstance(c, GradedCastingConfig):
        raise TypeError("config must be GradedCastingConfig")
    axes = graded_axes(c)
    dx, dy, dz = map(np.diff, axes)
    shapes = (c.nx, c.ny, c.nz)
    volume = dx[:, None, None] * dy[None, :, None] * dz[None, None, :]
    mass = c.density_kg_m3 * volume
    k = c.conductivity_w_m_k
    gs = []
    # Interior conductances use distance between cell centroids with adjacent
    # transverse face dimensions. Constant conductivity.
    gs.append(k * dy[None, :, None] * dz[None, None, :] / ((dx[:-1] + dx[1:]) / 2)[:, None, None])
    gs.append(k * dx[:, None, None] * dz[None, None, :] / ((dy[:-1] + dy[1:]) / 2)[None, :, None])
    gs.append(k * dx[:, None, None] * dy[None, :, None] / ((dz[:-1] + dz[1:]) / 2)[None, None, :])
    gx0, gx1, gy0, gy1 = face_conductances(c, axes)
    mdot = c.density_kg_m3 * c.speed_m_s * dx[:, None] * dy[None, :]
    # Local outflow rate overbounds dH/dT using minimum sensible cp, including
    # each cell's actual faces (no uniform-mesh approximation).
    conductance = np.zeros(shapes)
    pairs = []
    for i, g in enumerate(gs):
        left = [slice(None)] * 3
        right = left.copy()
        left[i] = slice(None, -1)
        right[i] = slice(1, None)
        il, ir = tuple(left), tuple(right)
        pairs.append((il, ir, g))
        conductance[il] += g
        conductance[ir] += g
    side_slices = (
        (0, slice(None), slice(None)),
        (-1, slice(None), slice(None)),
        (slice(None), 0, slice(None)),
        (slice(None), -1, slice(None)),
    )
    for loc, g in zip(side_slices, (gx0, gx1, gy0, gy1), strict=True):
        conductance[loc] += g.sum(axis=-1)
    rate = np.max((mdot[..., None] + conductance / c.heat_capacity_j_kg_k) / mass)
    maxdt = min(c.max_step_s, c.stability_fraction / rate) if rate > 0 else c.max_step_s
    times = np.linspace(0, c.duration_s, c.snapshots)
    counts = [math.ceil((b - a) / maxdt) for a, b in zip(times[:-1], times[1:], strict=True)]
    if sum(counts) * np.prod(shapes) > 300_000_000:
        raise ValueError("requested simulation exceeds explicit work budget")
    e = np.full(shapes, specific_enthalpy(c, c.initial_temperature_k))
    feed = float(specific_enthalpy(c, c.inlet_temperature_k))
    history = [e.copy()]
    totals = [float((mass * e).sum())]
    ins = [0.0]
    outs = [0.0]
    walls = [np.zeros(3)]
    ti, to, tw = 0.0, 0.0, np.zeros(3)
    step_times = [0.0]
    face_rates = []
    adv_rates = []
    side_hist = [[], [], [], []]
    outlet_hist = []
    coolants = np.array(c.coolants)
    minimum = min(c.initial_temperature_k, c.inlet_temperature_k, *c.coolants)
    maximum = max(c.initial_temperature_k, c.inlet_temperature_k)
    for n, count in enumerate(counts):
        dt = (times[n + 1] - times[n]) / count
        for step in range(count):
            t = temperature_from_enthalpy(c, e)
            power = np.zeros_like(e)
            for il, ir, g in pairs:
                q = g * (t[il] - t[ir])
                power[il] -= q
                power[ir] += q
            power += mdot[..., None] * (
                np.concatenate((np.full((c.nx, c.ny, 1), feed), e[:, :, :-1]), axis=-1) - e
            )
            qin = float(mdot.sum() * feed)
            qout = float((mdot * e[:, :, -1]).sum())
            outlet_hist.append(e[:, :, -1].copy())
            zones = np.zeros(3)
            for loc, g, sh in zip(side_slices, (gx0, gx1, gy0, gy1), side_hist, strict=True):
                sh.append(t[loc].copy())
                q = (t[loc][..., None] - coolants) * g
                power[loc] -= q.sum(axis=-1)
                zones += q.sum(axis=(0, 1))
            e += dt * power / mass
            next_t = temperature_from_enthalpy(c, e)
            if (
                not np.isfinite(e).all()
                or next_t.min() < minimum - 1e-7
                or next_t.max() > maximum + 1e-7
            ):
                raise RuntimeError("thermal maximum principle failed; no clipping")
            ti += dt * qin
            to += dt * qout
            tw += dt * zones
            step_times.append(float(times[n] + (step + 1) * dt))
            face_rates.append(zones.copy())
            adv_rates.append((qin, qout))
        history.append(e.copy())
        totals.append(float((mass * e).sum()))
        ins.append(ti)
        outs.append(to)
        walls.append(tw.copy())
    H, E = np.asarray(history), np.asarray(totals)
    T = temperature_from_enthalpy(c, H)
    f = phase_from_temperature(c, T)
    ins, outs, walls = np.asarray(ins), np.asarray(outs), np.asarray(walls)
    residual = (E - E[0] - ins + outs + walls.sum(axis=1)) / np.maximum(
        1.0, abs(E[0]) + abs(ins) + abs(outs) + abs(walls).sum(axis=1)
    )
    if np.max(np.abs(residual)) > 1e-9:
        raise RuntimeError("native energy ledger failed")
    return GradedCastingResult(
        c,
        axes,
        times,
        H,
        T,
        f,
        E,
        ins,
        outs,
        walls,
        np.array(step_times),
        np.array(face_rates),
        np.array(adv_rates),
        *[np.array(sh) for sh in side_hist],
        np.array(outlet_hist),
        residual,
    )
