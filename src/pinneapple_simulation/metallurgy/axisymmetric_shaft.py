"""Axisymmetric r-z reference for countercurrent solid-state iron reduction.

No coke, raceway, slag, melting, pressure solve or resolved pellet reactions.
Annular FV radial effective gas dispersion and solid heat diffusion; Robin
wall exchange to prescribed ambient. Illustrative coefficients, not
experimentally calibrated. Inlet/exit fluxes and signed wall heat are audited.
"""

import math
from dataclasses import dataclass

import numpy as np

from .reduction_shaft import (
    STATE,
    R,
    ShaftConfig,
    ShaftResult,
    _feed,
    invariant_matrix,
)


@dataclass(frozen=True)
class AxisymmetricShaftConfig(ShaftConfig):
    radial_cells: int = 8
    gas_radial_diffusivity_m2_s: float = 0.02
    solid_radial_diffusivity_m2_s: float = 2e-5
    wall_h_w_m2_k: float = 15.0
    wall_ambient_k: float = 450.0

    def __post_init__(self):
        super().__post_init__()
        if type(self.radial_cells) is not int or self.radial_cells < 2:
            raise ValueError("radial_cells must be integer >= 2")
        if (
            min(
                self.gas_radial_diffusivity_m2_s,
                self.solid_radial_diffusivity_m2_s,
                self.wall_h_w_m2_k,
            )
            < 0
            or not 250 <= self.wall_ambient_k <= 1800
        ):
            raise ValueError("invalid radial transport or wall boundary")


@dataclass(frozen=True)
class AxisymmetricShaftResult(ShaftResult):
    r_edges_m: np.ndarray
    cumulative_wall_heat_j: np.ndarray

    @property
    def r_m(self):
        a, b = self.r_edges_m[:-1], self.r_edges_m[1:]
        return 2 / 3 * (b**3 - a**3) / (b**2 - a**2)

    @property
    def annular_average_state(self):
        weights = np.diff(self.r_edges_m**2)
        return np.average(self.state, axis=-2, weights=weights)

    def diagnostics(self):
        result = super().diagnostics()
        result.update(
            radial_cells=self.config.radial_cells,
            axial_cells=self.config.cells,
            wall_heat_j=float(self.cumulative_wall_heat_j[-1]),
            wall_center_solid_temperature_difference_k=float(
                np.max(np.abs(self.solid_temperature_k[..., 0] - self.solid_temperature_k[..., -1]))
            ),
            limitations=__doc__,
        )
        return result


def solve_axisymmetric_shaft(config=None):
    """First-order split conservative annular finite-volume reference."""
    c = AxisymmetricShaftConfig() if config is None else config
    if not isinstance(c, AxisymmetricShaftConfig):
        raise TypeError("config must be AxisymmetricShaftConfig")
    edges = np.linspace(0.0, c.length_m, c.cells + 1)
    times = np.linspace(0.0, c.duration_s, c.snapshots)
    dx = c.length_m / c.cells
    r = np.linspace(0, c.radius_m, c.radial_cells + 1)
    ring_area = np.pi * np.diff(r**2)
    vol = ring_area * dx
    dr = r[1] - r[0]
    # Annular face conductance/volume for the radial diffusion operator.
    face = 2 * np.pi * r[1:-1] * dx / dr
    conductance = np.zeros(c.radial_cells)
    conductance[:-1] += face
    conductance[1:] += face
    wall_area = 2 * np.pi * c.radius_m * dx
    wall_rate = np.zeros_like(conductance)
    wall_rate[-1] = c.wall_h_w_m2_k * wall_area / (vol[-1] * c.solid_capacity_j_m3_k)
    radial_rate = max(
        np.max(c.gas_radial_diffusivity_m2_s * conductance / vol),
        np.max(c.solid_radial_diffusivity_m2_s * conductance / vol + wall_rate),
    )
    cg, cs = c.gas_capacity, c.solid_capacity_j_m3_k
    gas_cols, solid_cols = [0, 1, 2, 3, 4, 7], [5, 6, 8]
    vg, vs = c.gas_speed_m_s, c.solid_speed_m_s
    dt_max = min(c.cfl * dx / max(vg, vs), c.max_step_s)
    if radial_rate > 0:
        dt_max = min(dt_max, c.cfl / radial_rate)
    if c.duration_s / dt_max > 5_000_000:
        raise ValueError("requested explicit solve exceeds supported step count")
    feed = _feed(c)
    # Initially inlet gas composition everywhere, but both phases at solid inlet T.
    a = np.tile(feed, (c.cells, c.radial_cells, 1))
    a[..., 7] = cg * c.solid_inlet_k
    matrix = invariant_matrix(c)
    initial = (a * vol[None, :, None]).sum(axis=(0, 1)) @ matrix.T
    incoming, outgoing = np.zeros(len(STATE)), np.zeros(len(STATE))
    reacted = np.zeros(2)
    wall_energy = 0.0
    wall_hist = [wall_energy]
    hist, ins, outs, reaction_hist = (
        [a.copy()],
        [incoming.copy()],
        [outgoing.copy()],
        [reacted.copy()],
    )
    steps = 0
    for k in range(1, len(times)):
        count = math.ceil((times[k] - times[k - 1]) / dt_max)
        dt = (times[k] - times[k - 1]) / count
        fg, fs = dt * vg / dx, dt * vs / dx
        exchange = -math.expm1(-c.heat_exchange_w_m3_k * (1 / cg + 1 / cs) * dt)
        for _ in range(count):
            # Upwind boundaries are the actual donor values at this timestep.
            incoming[gas_cols] += dt * vg * c.area_m2 * feed[gas_cols]
            outgoing[gas_cols] += dt * vg * (a[-1][:, gas_cols] * ring_area[:, None]).sum(axis=0)
            incoming[solid_cols] += dt * vs * c.area_m2 * feed[solid_cols]
            outgoing[solid_cols] += dt * vs * (a[0][:, solid_cols] * ring_area[:, None]).sum(axis=0)
            g, s = a[..., gas_cols].copy(), a[..., solid_cols].copy()
            a[..., gas_cols] = (1 - fg) * g + fg * np.concatenate(
                [np.tile(feed[gas_cols], (1, c.radial_cells, 1)), g[:-1]], axis=0
            )
            a[..., solid_cols] = (1 - fs) * s + fs * np.concatenate(
                [s[1:], np.tile(feed[solid_cols], (1, c.radial_cells, 1))], axis=0
            )
            # Radial flux is a shared face, equal/opposite for adjacent annuli.
            # All gas inventories use the same effective radial diffusivity.
            # Solid Fe/O do not mix radially; only solid sensible heat diffuses.
            g = a[..., gas_cols].copy()
            q = dt * c.gas_radial_diffusivity_m2_s * face[None, :, None] * (g[:, :-1] - g[:, 1:])
            a[:, :-1, gas_cols] -= q / vol[None, :-1, None]
            a[:, 1:, gas_cols] += q / vol[None, 1:, None]
            e = a[..., 8].copy()
            q_s = dt * c.solid_radial_diffusivity_m2_s * face[None, :] * (e[:, :-1] - e[:, 1:])
            a[:, :-1, 8] -= q_s / vol[None, :-1]
            a[:, 1:, 8] += q_s / vol[None, 1:]
            q_wall = dt * c.wall_h_w_m2_k * wall_area * (e[:, -1] / cs - c.wall_ambient_k)
            a[:, -1, 8] -= q_wall / vol[-1]
            wall_energy += q_wall.sum()
            # Local first-order effective kinetics; not equilibrium chemistry.
            ts = a[..., 8] / cs
            oxygen = a[..., 6] / (c.inlet_oxygen_per_fe * a[..., 5])
            t_factor = 1 / R * (1 / c.kinetic_reference_k - 1 / ts)
            h = (
                c.rate_h2_s
                * np.exp(c.activation_h2_j_mol * t_factor)
                * oxygen
                / (1 + c.product_inhibition * a[..., 1] / c.gas_inventory_mol_m3)
            )
            co = (
                c.rate_co_s
                * np.exp(c.activation_co_j_mol * t_factor)
                * oxygen
                / (1 + c.product_inhibition * a[..., 3] / c.gas_inventory_mol_m3)
            )
            extent_h = a[..., 0] * (-np.expm1(-h * dt))
            extent_co = a[..., 2] * (-np.expm1(-co * dt))
            total = extent_h + extent_co
            factor = np.ones_like(total)
            np.divide(a[..., 6], total, out=factor, where=total > a[..., 6])
            extent_h *= factor
            extent_co *= factor
            a[..., 0] -= extent_h
            a[..., 1] += extent_h
            a[..., 2] -= extent_co
            a[..., 3] += extent_co
            a[..., 6] -= extent_h + extent_co
            a[..., 8] -= c.enthalpy_h2_j_mol_o * extent_h + c.enthalpy_co_j_mol_o * extent_co
            reacted += np.array([(extent_h * vol).sum(), (extent_co * vol).sum()])
            heat = (a[..., 7] / cg - a[..., 8] / cs) * exchange / (1 / cg + 1 / cs)
            a[..., 7] -= heat
            a[..., 8] += heat
            if (
                not np.isfinite(a).all()
                or np.min(a[..., :7]) < -1e-10
                or not (250.0 <= (a[..., 7] / cg).min() <= (a[..., 7] / cg).max() <= 1800.0)
                or not (250.0 <= (a[..., 8] / cs).min() <= (a[..., 8] / cs).max() <= 1800.0)
            ):
                raise RuntimeError("state outside declared research domain; no clipping/fallback")
            steps += 1
        hist.append(a.copy())
        ins.append(incoming.copy())
        outs.append(outgoing.copy())
        reaction_hist.append(reacted.copy())
        wall_hist.append(wall_energy)
    states, inlets, outlets = np.array(hist), np.array(ins), np.array(outs)
    inventory = (states * vol[None, None, :, None]).sum(axis=(1, 2)) @ matrix.T
    flux_in, flux_out = inlets @ matrix.T, outlets @ matrix.T
    residual = inventory - initial - flux_in + flux_out
    residual[:, -1] += wall_hist
    scale = np.maximum(1.0, np.abs(initial) + np.abs(flux_in) + np.abs(flux_out))
    scale[:, -1] += np.abs(wall_hist)
    rel = residual / scale
    if np.abs(rel).max() > 1e-9:
        raise RuntimeError("elemental/energy closure failed; no result admitted")
    return AxisymmetricShaftResult(
        c,
        edges,
        times,
        states,
        inlets,
        outlets,
        np.array(reaction_hist),
        inventory,
        residual,
        rel,
        steps,
        r,
        np.array(wall_hist),
    )
