"""Civil pipe integrity research: axial hydraulics, energy and wall degradation.

Weakly compressible laminar reference-density flux, moving inner wall and
conservative sensible thermal transport. Pressure-only Lamé sections and
illustrative complete-cycle Miner index; no operational or safety claims.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

R = 8.31446261815324
LIMITATIONS = (
    "Straight civil thick-walled tube, weakly compressible laminar reference-density mass flux, no "
    "momentum inertia/water hammer, multiphase flow, drill string or wellbore geology. Axial fluid "
    "advection and radial wall conduction, no axial wall conduction, pressure/viscous/reaction heat "
    "or temperature-dependent density. Illustrative Arrhenius wall loss and complete prescribed-cycle "
    "Miner index, pressure-only elastic Lamé sections, no thermoelastic stress, plasticity, "
    "crack growth, pitting, weld, collapse, buckling, fatigue calibration or allowable pressure/life prediction."
)


@dataclass(frozen=True)
class PipeIntegrityConfig:
    length_m: float = 240.0
    inner_radius_m: float = 0.035
    wall_thickness_m: float = 0.012
    axial_cells: int = 8
    radial_cells: int = 5
    pressure_reference_pa: float = 8.0e6
    external_pressure_pa: float = 2.0e6
    pressure_head_pa: float = 30000.0
    pressure_amplitude_pa: float = 8.0e5
    fluid_density_kg_m3: float = 880.0
    fluid_bulk_modulus_pa: float = 1.4e9
    fluid_viscosity_pa_s: float = 1.4
    fluid_cp_j_kg_k: float = 2100.0
    wall_k_w_m_k: float = 28.0
    wall_capacity_j_m3_k: float = 3.8e6
    inner_film_w_m2_k: float = 180.0
    outer_film_w_m2_k: float = 12.0
    fluid_initial_k: float = 380.0
    wall_initial_k: float = 350.0
    inlet_mean_k: float = 410.0
    inlet_amplitude_k: float = 20.0
    outlet_reservoir_k: float = 380.0
    ambient_k: float = 300.0
    corrosion_rate_ref_m_s: float = 1.2e-8
    activation_j_mol: float = 22000.0
    corrosion_reference_k: float = 370.0
    corrosion_activity: float = 1.0
    remaining_threshold_fraction: float = 0.98
    cycles: int = 4
    cycle_s: float = 3600.0
    step_s: float = 30.0
    sn_reference_range_pa: float = 10e6
    sn_reference_cycles: float = 10000.0
    sn_exponent: float = 3.0

    def __post_init__(self):
        if not all(math.isfinite(v) for v in vars(self).values()):
            raise ValueError("finite physical configuration required")
        if (
            type(self.axial_cells) is not int
            or type(self.radial_cells) is not int
            or not 2 <= self.axial_cells <= 100
            or not 2 <= self.radial_cells <= 50
        ):
            raise ValueError("invalid axial/radial mesh")
        if type(self.cycles) is not int or not 1 <= self.cycles <= 1000:
            raise ValueError("invalid number of cycles")
        positives = (
            "length_m",
            "inner_radius_m",
            "wall_thickness_m",
            "pressure_reference_pa",
            "fluid_density_kg_m3",
            "fluid_bulk_modulus_pa",
            "fluid_viscosity_pa_s",
            "fluid_cp_j_kg_k",
            "wall_k_w_m_k",
            "wall_capacity_j_m3_k",
            "inner_film_w_m2_k",
            "outer_film_w_m2_k",
            "cycle_s",
            "step_s",
            "sn_reference_range_pa",
            "sn_reference_cycles",
            "sn_exponent",
        )
        if any(getattr(self, k) <= 0 for k in positives):
            raise ValueError("positive geometry, properties and time required")
        nonnegative = (
            "external_pressure_pa",
            "pressure_amplitude_pa",
            "corrosion_rate_ref_m_s",
            "activation_j_mol",
            "corrosion_activity",
            "inlet_amplitude_k",
        )
        if any(getattr(self, k) < 0 for k in nonnegative):
            raise ValueError("negative corrosion, thermal or load amplitude")
        if not 0.80 < self.remaining_threshold_fraction < 1:
            raise ValueError("illustrative threshold outside geometry scope")
        if not all(
            250.0 <= x <= 700.0
            for x in (
                self.fluid_initial_k,
                self.wall_initial_k,
                self.inlet_mean_k - self.inlet_amplitude_k,
                self.inlet_mean_k + self.inlet_amplitude_k,
                self.outlet_reservoir_k,
                self.ambient_k,
                self.corrosion_reference_k,
            )
        ):
            raise ValueError("temperature outside reference range")
        if (
            min(
                self.pressure_reference_pa - self.pressure_amplitude_pa,
                self.pressure_reference_pa + self.pressure_head_pa - self.pressure_amplitude_pa,
            )
            <= 0
        ):
            raise ValueError("nonpositive reservoir pressure")
        if (
            abs(self.pressure_head_pa) + self.pressure_amplitude_pa
        ) / self.fluid_bulk_modulus_pa > 0.03:
            raise ValueError("linear weak-compressibility scope exceeded")
        if (
            self.cycles
            * math.ceil(self.cycle_s / self.step_s)
            * self.axial_cells
            * self.radial_cells
            > 10_000_000
        ):
            raise ValueError("native work budget exceeded")

    @property
    def outer_radius_m(self):
        return self.inner_radius_m + self.wall_thickness_m

    @property
    def dx_m(self):
        return self.length_m / self.axial_cells

    @property
    def duration_s(self):
        return self.cycles * self.cycle_s


def controls(c, t):
    cycle = 2 * np.pi * t / c.cycle_s
    p = c.pressure_reference_pa + c.pressure_amplitude_pa * np.sin(cycle)
    return (
        p + c.pressure_head_pa,
        p,
        c.inlet_mean_k + c.inlet_amplitude_k * np.sin(cycle),
        c.outlet_reservoir_k,
    )


def lame_stress(pi, po, ri, ro, r):
    """Exact local pressure-only closed-end elastic thick-cylinder stresses."""
    A = (pi * ri**2 - po * ro**2) / (ro**2 - ri**2)
    B = (pi - po) * ri**2 * ro**2 / (ro**2 - ri**2)
    radial = A - B / r**2
    hoop = A + B / r**2
    axial = np.broadcast_to(A, np.shape(radial))
    vm = np.sqrt(0.5 * ((radial - hoop) ** 2 + (hoop - axial) ** 2 + (axial - radial) ** 2))
    return radial, hoop, axial, vm


def radial_edges(c, ri):
    return ri[:, None] + (c.outer_radius_m - ri[:, None]) * np.linspace(0, 1, c.radial_cells + 1)


def volumes(c, edges):
    return np.pi * c.dx_m * np.diff(edges**2, axis=1)


def corrosion_velocity(c, tf):
    x = (np.arange(c.axial_cells) + 0.5) / c.axial_cells
    activity = c.corrosion_activity * (1 + 0.20 * np.sin(2 * np.pi * x))
    return (
        c.corrosion_rate_ref_m_s
        * activity
        * np.exp(c.activation_j_mol / R * (1 / c.corrosion_reference_k - 1 / tf))
    )


def _hydraulic(c, ri, old_mass, pin, pout, dt):
    """Linear slightly-compressible mass storage and laminar resistance.

    Flux is reference-density volumetric Poiseuille flux; actual storage is
    density(p) times current volume. New inner radius affects both storage
    and transmissibility. Both reservoirs are prescribed-pressure endpoints.
    """
    V = np.pi * c.dx_m * ri**2
    mref = c.fluid_density_kg_m3 * V
    C = mref / c.fluid_bulk_modulus_pa
    half = 8 * c.fluid_viscosity_pa_s * (c.dx_m / 2) / (np.pi * ri**4)
    resistance = np.r_[half[0], half[:-1] + half[1:], half[-1]]
    G = c.fluid_density_kg_m3 / resistance
    diag = C / dt + G[:-1] + G[1:]
    A = np.diag(diag) + np.diag(-G[1:-1], 1) + np.diag(-G[1:-1], -1)
    rhs = (old_mass - mref) / dt
    rhs[0] += G[0] * (pin - c.pressure_reference_pa)
    rhs[-1] += G[-1] * (pout - c.pressure_reference_pa)
    dp = np.linalg.solve(A, rhs)
    p = c.pressure_reference_pa + dp
    mass = mref + C * dp
    faces = np.r_[pin - c.pressure_reference_pa, dp, pout - c.pressure_reference_pa]
    flux = G * (faces[:-1] - faces[1:])
    if (
        not np.isfinite(p).all()
        or np.min(mass) <= 0
        or p.min() <= 0
        or np.max(np.abs(dp)) / c.fluid_bulk_modulus_pa > 0.04
    ):
        raise RuntimeError("hydraulic pressure outside weakly compressible scope")
    # The model does not extend its laminar resistance to turbulent flow.
    if (
        np.max(
            2
            * np.maximum(np.abs(flux[:-1]), np.abs(flux[1:]))
            / (np.pi * ri * c.fluid_viscosity_pa_s)
        )
        >= 2100
    ):
        raise RuntimeError("laminar flow scope exceeded")
    if np.max(np.abs(mass - old_mass - dt * (flux[:-1] - flux[1:]))) > 1e-7:
        raise RuntimeError("native fluid mass recurrence failed")
    return p, mass, flux


def _remap(c, old_edges, new_edges, old_wall_t):
    """Exact overlap in cylindrical volume; removed wall sensible energy leaves."""
    lo = np.maximum(new_edges[:, :-1, None], old_edges[:, None, :-1])
    hi = np.minimum(new_edges[:, 1:, None], old_edges[:, None, 1:])
    overlap = np.pi * c.dx_m * np.maximum(0.0, hi**2 - lo**2)
    Vnew = volumes(c, new_edges)
    if not np.allclose(overlap.sum(axis=2), Vnew, rtol=1e-10, atol=1e-12):
        raise RuntimeError("native moving-wall overlap mismatch")
    retained = np.einsum("ijk,ik->ij", overlap, old_wall_t) * c.wall_capacity_j_m3_k
    removed = (
        np.pi
        * c.dx_m
        * (new_edges[:, 0] ** 2 - old_edges[:, 0] ** 2)
        * c.wall_capacity_j_m3_k
        * old_wall_t[:, 0]
    )
    return retained, removed


def _thermal(c, edges, old_mass, new_mass, flux, old_fluid, retained, tin, tout, dt):
    """Backward Euler sensible heat, signed axial upwind advection and radial FV."""
    nx, nr = c.axial_cells, c.radial_cells
    n = nx * (nr + 1)
    ids = np.arange(n).reshape(nx, nr + 1)
    fluid = ids[:, 0]
    wall = ids[:, 1:]
    wall_cap = c.wall_capacity_j_m3_k * volumes(c, edges)
    cap = np.column_stack((new_mass * c.fluid_cp_j_kg_k, wall_cap)).ravel()
    previous = np.column_stack((old_mass * c.fluid_cp_j_kg_k * old_fluid, retained)).ravel()
    A = np.diag(cap / dt)
    rhs = previous / dt
    mid = 0.5 * (edges[:, :-1] + edges[:, 1:])
    fact = 2 * np.pi * c.dx_m
    rin = 1 / (fact * edges[:, 0] * c.inner_film_w_m2_k) + np.log(mid[:, 0] / edges[:, 0]) / (
        fact * c.wall_k_w_m_k
    )
    rout = np.log(edges[:, -1] / mid[:, -1]) / (fact * c.wall_k_w_m_k) + 1 / (
        fact * edges[:, -1] * c.outer_film_w_m2_k
    )
    G = fact * c.wall_k_w_m_k / np.log(mid[:, 1:] / mid[:, :-1])

    def exchange(a, b, g):
        A[a, a] += g
        A[b, b] += g
        A[a, b] -= g
        A[b, a] -= g

    for i in range(nx):
        exchange(fluid[i], wall[i, 0], 1 / rin[i])
        for j in range(nr - 1):
            exchange(wall[i, j], wall[i, j + 1], G[i, j])
        A[wall[i, -1], wall[i, -1]] += 1 / rout[i]
        rhs[wall[i, -1]] += c.ambient_k / rout[i]
    cp = c.fluid_cp_j_kg_k
    for i, q in enumerate(flux[1:-1]):
        donor, receiver = (fluid[i], fluid[i + 1]) if q >= 0 else (fluid[i + 1], fluid[i])
        A[donor, donor] += abs(q) * cp
        A[receiver, donor] -= abs(q) * cp
    if flux[0] >= 0:
        rhs[fluid[0]] += flux[0] * cp * tin
    else:
        A[fluid[0], fluid[0]] -= flux[0] * cp
    if flux[-1] >= 0:
        A[fluid[-1], fluid[-1]] += flux[-1] * cp
    else:
        rhs[fluid[-1]] -= flux[-1] * cp * tout
    T = np.linalg.solve(A, rhs).reshape(nx, nr + 1)
    fluid_t, wall_t = T[:, 0], T[:, 1:]
    qi = flux[0] * cp * (tin if flux[0] >= 0 else fluid_t[0])
    qo = flux[-1] * cp * (fluid_t[-1] if flux[-1] >= 0 else tout)
    loss = (wall_t[:, -1] - c.ambient_k) / rout
    if not np.isfinite(T).all() or T.min() < 250.0 or T.max() > 700.0:
        raise RuntimeError("native thermal domain violated")
    return fluid_t, wall_t, qi, qo, loss


@dataclass(frozen=True)
class PipeIntegrityResult:
    config: PipeIntegrityConfig
    time_s: np.ndarray
    pressure_pa: np.ndarray
    fluid_mass_kg: np.ndarray
    fluid_temperature_k: np.ndarray
    wall_temperature_k: np.ndarray
    inner_radius_m: np.ndarray
    inner_hoop_pa: np.ndarray
    inner_vm_pa: np.ndarray
    damage_index: np.ndarray
    cycle_stress_range_pa: np.ndarray
    threshold_observed: np.ndarray
    threshold_observation_time_s: np.ndarray
    step_boundary_values: np.ndarray
    step_mass_flux_kg_s: np.ndarray
    step_corrosion_rate_m_s: np.ndarray
    step_wall_removed_energy_j: np.ndarray
    step_boundary_heat_w: np.ndarray
    step_outer_heat_w: np.ndarray
    mass_residual: np.ndarray
    energy_residual: np.ndarray

    @property
    def remaining_thickness_m(self):
        return self.config.outer_radius_m - self.inner_radius_m

    def diagnostics(self):
        return {
            "steps": len(self.time_s) - 1,
            "pressure_range_pa": [float(self.pressure_pa.min()), float(self.pressure_pa.max())],
            "fluid_temperature_range_k": [
                float(self.fluid_temperature_k.min()),
                float(self.fluid_temperature_k.max()),
            ],
            "wall_temperature_range_k": [
                float(self.wall_temperature_k.min()),
                float(self.wall_temperature_k.max()),
            ],
            "minimum_remaining_thickness_m": float(self.remaining_thickness_m[-1].min()),
            "max_removed_depth_m": float((self.inner_radius_m[-1] - self.inner_radius_m[0]).max()),
            "max_inner_hoop_pa": float(np.abs(self.inner_hoop_pa).max()),
            "max_inner_vm_pa": float(self.inner_vm_pa.max()),
            "max_damage_index": float(self.damage_index[-1].max()),
            "threshold_observed_cells": int(self.threshold_observed.sum()),
            "censored_cells": int((~self.threshold_observed).sum()),
            "mass_closure": float(np.abs(self.mass_residual).max()),
            "sensible_energy_closure": float(np.abs(self.energy_residual).max()),
            "limitations": LIMITATIONS,
            "validated": False,
        }


def solve_pipe_integrity(config: PipeIntegrityConfig | None = None):
    c = PipeIntegrityConfig() if config is None else config
    if not isinstance(c, PipeIntegrityConfig):
        raise TypeError("config must be PipeIntegrityConfig")
    nx, nr = c.axial_cells, c.radial_cells
    ri = np.full(nx, c.inner_radius_m)
    P = np.full(nx, c.pressure_reference_pa)
    mass = c.fluid_density_kg_m3 * np.pi * c.dx_m * ri**2
    Tf = np.full(nx, c.fluid_initial_k)
    Tw = np.full((nx, nr), c.wall_initial_k)
    edges = radial_edges(c, ri)
    _, hoop, _, vm = lame_stress(P, c.external_pressure_pa, ri, c.outer_radius_m, ri)
    damage = np.zeros(nx)
    m0 = mass.sum()
    E0 = float(
        mass @ Tf * c.fluid_cp_j_kg_k + (volumes(c, edges) * Tw).sum() * c.wall_capacity_j_m3_k
    )
    times, ps, ms, ft, wt, rs, hs, vs, ds = (
        [0.0],
        [P.copy()],
        [mass.copy()],
        [Tf.copy()],
        [Tw.copy()],
        [ri.copy()],
        [hoop.copy()],
        [vm.copy()],
        [damage.copy()],
    )
    histories, flows, rates, removeds, heats, outer_losses = [], [], [], [], [], []
    ranges = []
    observed = np.zeros(nx, dtype=bool)
    event = np.full(nx, c.duration_s)
    threshold = c.outer_radius_m - c.remaining_threshold_fraction * c.wall_thickness_m
    min_h, max_h = hoop.copy(), hoop.copy()
    cum_mass, cum_heat, cum_removed = 0.0, 0.0, 0.0
    mr, er = [0.0], [0.0]
    for cycle in range(c.cycles):
        count = math.ceil(c.cycle_s / c.step_s)
        dt = c.cycle_s / count
        for j in range(count):
            end = cycle * c.cycle_s + (j + 1) * dt
            pin, pout, tin, tout = controls(c, end)
            rate = corrosion_velocity(c, Tf)
            new_ri = ri + dt * rate
            if np.any(new_ri - ri > 0.25 * (edges[:, 1] - edges[:, 0])) or np.any(
                c.outer_radius_m - new_ri < 0.8 * c.wall_thickness_m
            ):
                raise RuntimeError("moving wall beyond declared small-recession scope")
            crossed = (~observed) & (ri < threshold) & (new_ri >= threshold)
            event[crossed] = times[-1] + (threshold - ri[crossed]) / rate[crossed]
            observed |= crossed
            new_edges = radial_edges(c, new_ri)
            retained, removed = _remap(c, edges, new_edges, Tw)
            new_P, new_mass, flux = _hydraulic(c, new_ri, mass, pin, pout, dt)
            new_Tf, new_Tw, qi, qo, loss = _thermal(
                c, new_edges, mass, new_mass, flux, Tf, retained, tin, tout, dt
            )
            ri, edges, P, mass, Tf, Tw = new_ri, new_edges, new_P, new_mass, new_Tf, new_Tw
            _, hoop, _, vm = lame_stress(P, c.external_pressure_pa, ri, c.outer_radius_m, ri)
            min_h = np.minimum(min_h, hoop)
            max_h = np.maximum(max_h, hoop)
            if j == count - 1:
                stress_range = max_h - min_h
                ranges.append(stress_range.copy())
                damage += (
                    stress_range / c.sn_reference_range_pa
                ) ** c.sn_exponent / c.sn_reference_cycles
                min_h, max_h = hoop.copy(), hoop.copy()
            cum_mass += dt * (flux[0] - flux[-1])
            cum_heat += dt * (qi - qo - loss.sum())
            cum_removed += removed.sum()
            E = float(
                mass @ Tf * c.fluid_cp_j_kg_k
                + (volumes(c, edges) * Tw).sum() * c.wall_capacity_j_m3_k
            )
            mr.append((mass.sum() - m0 - cum_mass) / max(1.0, abs(m0) + abs(cum_mass)))
            er.append(
                (E - E0 - cum_heat + cum_removed)
                / max(1.0, abs(E0) + abs(cum_heat) + abs(cum_removed))
            )
            times.append(end)
            ps.append(P.copy())
            ms.append(mass.copy())
            ft.append(Tf.copy())
            wt.append(Tw.copy())
            rs.append(ri.copy())
            hs.append(hoop.copy())
            vs.append(vm.copy())
            ds.append(damage.copy())
            histories.append((pin, pout, tin, tout))
            flows.append(flux.copy())
            rates.append(rate.copy())
            removeds.append(removed.copy())
            heats.append((qi, qo))
            outer_losses.append(loss.copy())
    if max(np.abs(mr).max(), np.abs(er).max()) > 1e-9:
        raise RuntimeError("native pipe mass or sensible-energy balance failed")
    return PipeIntegrityResult(
        c,
        *map(
            np.asarray,
            (
                times,
                ps,
                ms,
                ft,
                wt,
                rs,
                hs,
                vs,
                ds,
                ranges,
                observed,
                event,
                histories,
                flows,
                rates,
                removeds,
                heats,
                outer_losses,
                mr,
                er,
            ),
        ),
    )
