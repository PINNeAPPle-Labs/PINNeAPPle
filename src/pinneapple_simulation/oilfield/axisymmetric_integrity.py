"""Civil short-spool axisymmetric integrity: moving FV thermal mesh and Q4 FEM.

Small-strain one-way sequential thermoelasticity on a reconstructed tube
mesh, with pressure traction and end thrust. Illustrative distributed
corrosion and cycle index: no material life, collapse, fatigue qualification
or operational allowable-load inference. No mechanical feedback into flow.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, lil_matrix
from scipy.sparse.linalg import spsolve

from .pipe_integrity import PipeIntegrityConfig, _hydraulic, _remap, controls, volumes

LIMITATIONS = (
    "Civil homogeneous isotropic axisymmetric short test spool; weakly compressible laminar "
    "quasisteady flow; sensible energy only, 2-D wall conduction, illustrative corrosion; "
    "small-strain one-way linear thermoelastic Q4 FEM, pressure traction and equivalent closed-end "
    "thrust, left end axial datum. Not a well completion/drill-string model, not plasticity, "
    "collapse, weld, pitting, fracture, calibrated fatigue, allowable pressure or life certification."
)


@dataclass(frozen=True)
class AxisymmetricIntegrityConfig(PipeIntegrityConfig):
    length_m: float = 0.8
    axial_cells: int = 24
    radial_cells: int = 8
    pressure_head_pa: float = 150.0
    pressure_amplitude_pa: float = 4e5
    fluid_viscosity_pa_s: float = 1.4
    cycles: int = 2
    cycle_s: float = 180.0
    step_s: float = 3.0
    corrosion_rate_ref_m_s: float = 2.0e-7
    taper_fraction: float = 0.12
    ambient_variation_k: float = 12.0
    young_pa: float = 185e9
    poisson: float = 0.29
    thermal_expansion_k_inv: float = 12e-6
    stress_free_temperature_k: float = 350.0

    def __post_init__(self):
        super().__post_init__()
        if not 0 <= self.taper_fraction <= 0.25 or not 0 <= self.ambient_variation_k <= 30:
            raise ValueError("taper or exposure outside scope")
        if self.young_pa <= 0 or not 0 < self.poisson < 0.49 or self.thermal_expansion_k_inv < 0:
            raise ValueError("invalid linear thermoelastic parameters")
        if not 250 <= self.stress_free_temperature_k <= 700:
            raise ValueError("invalid stress-free temperature")


def profiles(c):
    x = (np.arange(c.axial_cells) + 0.5) / c.axial_cells
    ri = np.full(c.axial_cells, c.inner_radius_m)
    thickness = c.wall_thickness_m * (1 + c.taper_fraction * np.cos(2 * np.pi * x))
    ambient = c.ambient_k + c.ambient_variation_k * np.cos(2 * np.pi * x)
    return ri, ri + thickness, ambient


def edges_for(c, ri, ro):
    return ri[:, None] + (ro - ri)[:, None] * np.linspace(0, 1, c.radial_cells + 1)


def thermal_2d(c, edges, old_mass, new_mass, flux, old_fluid, retained, tin, tout, ambient, dt):
    """Implicit annular FV, conservative paired radial and overlapping axial faces."""
    nx, nr = c.axial_cells, c.radial_cells
    ids = np.arange(nx * (nr + 1)).reshape(nx, nr + 1)
    fluid = ids[:, 0]
    wall = ids[:, 1:]
    cap = np.column_stack(
        (new_mass * c.fluid_cp_j_kg_k, c.wall_capacity_j_m3_k * volumes(c, edges))
    ).ravel()
    previous = np.column_stack((old_mass * c.fluid_cp_j_kg_k * old_fluid, retained)).ravel()
    n = len(cap)
    A = lil_matrix((n, n))
    A.setdiag(cap / dt)
    rhs = previous / dt
    mid = 0.5 * (edges[:, 1:] + edges[:, :-1])
    fact = 2 * np.pi * c.dx_m
    rin = 1 / (fact * edges[:, 0] * c.inner_film_w_m2_k) + np.log(mid[:, 0] / edges[:, 0]) / (
        fact * c.wall_k_w_m_k
    )
    rout = np.log(edges[:, -1] / mid[:, -1]) / (fact * c.wall_k_w_m_k) + 1 / (
        fact * edges[:, -1] * c.outer_film_w_m2_k
    )
    radial = fact * c.wall_k_w_m_k / np.log(mid[:, 1:] / mid[:, :-1])

    def exchange(a, b, g):
        A[a, a] += g
        A[b, b] += g
        A[a, b] -= g
        A[b, a] -= g

    overlaps = []
    for i in range(nx):
        exchange(fluid[i], wall[i, 0], 1 / rin[i])
        for j in range(nr - 1):
            exchange(wall[i, j], wall[i, j + 1], radial[i, j])
        A[wall[i, -1], wall[i, -1]] += 1 / rout[i]
        rhs[wall[i, -1]] += ambient[i] / rout[i]
        if i < nx - 1:
            lo = np.maximum(edges[i, :-1, None], edges[i + 1, None, :-1])
            hi = np.minimum(edges[i, 1:, None], edges[i + 1, None, 1:])
            cross = np.pi * np.maximum(0, hi * hi - lo * lo)
            ii, jj = np.nonzero(cross)
            for j, k in zip(ii, jj, strict=True):
                g = c.wall_k_w_m_k * cross[j, k] / c.dx_m
                exchange(wall[i, j], wall[i + 1, k], g)
                overlaps.append((i, j, k, g))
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
    B = A.tocsr()
    result = spsolve(B, rhs)
    if not np.isfinite(result).all() or result.min() < 250 or result.max() > 700:
        raise RuntimeError("thermal domain")
    T = result.reshape(nx, nr + 1)
    Tf, Tw = T[:, 0], T[:, 1:]
    qi = flux[0] * cp * (tin if flux[0] >= 0 else Tf[0])
    qo = flux[-1] * cp * (Tf[-1] if flux[-1] >= 0 else tout)
    loss = (Tw[:, -1] - ambient) / rout
    axial = np.zeros(nx + 1)
    for i, j, k, g in overlaps:
        axial[i + 1] += g * (Tw[i, j] - Tw[i + 1, k])
    residual = np.max(np.abs(B @ result - rhs) / np.maximum(1.0, np.abs(rhs)))
    return Tf, Tw, qi, qo, loss, axial, float(residual)


def mechanical_mesh(c, ri, ro):
    # Actual continuous Q4 mesh reconstructed from FV center profiles.
    def faces(v):
        return np.r_[v[0], 0.5 * (v[:-1] + v[1:]), v[-1]]

    rf, of = faces(ri), faces(ro)
    z = np.linspace(0, c.length_m, c.axial_cells + 1)
    r = rf[:, None] + (of - rf)[:, None] * np.linspace(0, 1, c.radial_cells + 1)
    nodes = np.stack((r, np.broadcast_to(z[:, None], r.shape)), axis=-1).reshape(-1, 2)
    ix = np.arange(len(nodes)).reshape(c.axial_cells + 1, c.radial_cells + 1)
    elements = np.stack((ix[:-1, :-1], ix[:-1, 1:], ix[1:, 1:], ix[1:, :-1]), axis=-1).reshape(
        -1, 4
    )
    return nodes, elements, ix


def elasticity(c):
    mu = c.young_pa / (2 * (1 + c.poisson))
    lam = c.young_pa * c.poisson / ((1 + c.poisson) * (1 - 2 * c.poisson))
    D = np.zeros((4, 4))
    D[:3, :3] = lam
    D[:3, :3] += np.eye(3) * 2 * mu
    D[3, 3] = mu
    return D


def q4_B(coords, xi, eta):
    N = 0.25 * np.array(
        [(1 - xi) * (1 - eta), (1 + xi) * (1 - eta), (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)]
    )
    dN = 0.25 * np.array(
        [
            [-(1 - eta), -(1 - xi)],
            [(1 - eta), -(1 + xi)],
            [(1 + eta), (1 + xi)],
            [-(1 + eta), (1 - xi)],
        ]
    )
    J = np.einsum("eai,aj->eij", coords, dN)
    det = np.linalg.det(J)
    if np.any(det <= 0):
        raise RuntimeError("inverted Q4 element")
    grad = np.einsum("aj,eji->eai", dN, np.linalg.inv(J))
    r = coords[:, :, 0] @ N
    B = np.zeros((len(coords), 4, 8))
    B[:, 0, 0::2] = grad[:, :, 0]
    B[:, 1, 1::2] = grad[:, :, 1]
    B[:, 2, 0::2] = N[None, :] / r[:, None]
    B[:, 3, 0::2] = grad[:, :, 1]
    B[:, 3, 1::2] = grad[:, :, 0]
    return B, 2 * np.pi * r * det, N


def thermoelastic(c, ri, ro, P, Tw):
    """Actual Q4 linear axisymmetric FE, elementwise FV temperature load.

    Stress order rr, zz, theta-theta, rz; 2x2 Gauss integration; solve all
    radial/axial displacement DOFs except axial datum at left end. Both
    pressure surfaces are traction loaded using exact line quadrature. The
    right annular end carries equivalent closed-end pressure thrust.
    """
    nodes, elems, ix = mechanical_mesh(c, ri, ro)
    coords = nodes[elems]
    dof = np.stack((2 * elems, 2 * elems + 1), axis=-1).reshape(-1, 8)
    D = elasticity(c)
    therm = (
        (Tw.ravel() - c.stress_free_temperature_k)[:, None]
        * c.thermal_expansion_k_inv
        * np.array([1, 1, 1, 0])
    )
    ne = len(elems)
    ke = np.zeros((ne, 8, 8))
    fe = np.zeros((ne, 8))
    gps = []
    for xi in (-1 / math.sqrt(3), 1 / math.sqrt(3)):
        for eta in (-1 / math.sqrt(3), 1 / math.sqrt(3)):
            B, w, _ = q4_B(coords, xi, eta)
            gps.append((B, w))
            ke += np.einsum("eai,ab,ebj,e->eij", B, D, B, w)
            fe += np.einsum("eai,ab,eb,e->ei", B, D, therm, w)
    ii = np.broadcast_to(dof[:, :, None], ke.shape).ravel()
    jj = np.broadcast_to(dof[:, None, :], ke.shape).ravel()
    nd = 2 * len(nodes)
    K = coo_matrix((ke.ravel(), (ii, jj)), shape=(nd, nd)).tocsr()
    thermal = np.bincount(dof.ravel(), weights=fe.ravel(), minlength=nd)
    load = np.zeros(nd)
    # Integrate pressure along inner/outer sloping edges; circumferential
    # integration gives 2*pi*r. Pressure traction points into material.
    for side, pressure, sign in ((0, P, 1), (-1, np.full(len(P), c.external_pressure_pa), -1)):
        a, b = ix[:-1, side], ix[1:, side]
        ab = nodes[b] - nodes[a]
        for xi in (-1 / math.sqrt(3), 1 / math.sqrt(3)):
            N = np.array([(1 - xi) / 2, (1 + xi) / 2])
            r = N[0] * nodes[a, 0] + N[1] * nodes[b, 0]
            vec = (
                sign
                * pressure[:, None]
                * np.stack((ab[:, 1], -ab[:, 0]), axis=1)
                * np.pi
                * r[:, None]
            )
            for k, n in enumerate((a, b)):
                np.add.at(load, 2 * n, N[k] * vec[:, 0])
                np.add.at(load, 2 * n + 1, N[k] * vec[:, 1])
    ri_end = nodes[ix[-1, 0], 0]
    ro_end = nodes[ix[-1, -1], 0]
    thrust = (P[-1] * ri_end**2 - c.external_pressure_pa * ro_end**2) / (ro_end**2 - ri_end**2)
    a, b = ix[-1, :-1], ix[-1, 1:]
    for xi in (-1 / math.sqrt(3), 1 / math.sqrt(3)):
        N = np.array([(1 - xi) / 2, (1 + xi) / 2])
        r = N[0] * nodes[a, 0] + N[1] * nodes[b, 0]
        val = thrust * np.pi * r * (nodes[b, 0] - nodes[a, 0])
        np.add.at(load, 2 * a + 1, N[0] * val)
        np.add.at(load, 2 * b + 1, N[1] * val)
    fixed = 2 * ix[0] + 1
    free = np.setdiff1d(np.arange(nd), fixed)
    rhs = load + thermal
    u = np.zeros(nd)
    u[free] = spsolve(K[free][:, free], rhs[free])
    residual = K @ u - rhs
    scale = max(1.0, np.max(np.abs(rhs)), np.max(np.abs(K @ u)))
    algebraic = np.max(np.abs(residual[free])) / scale
    reaction = float(residual[fixed].sum())
    force_closure = abs(reaction + load[1::2].sum()) / max(
        1.0, abs(reaction) + np.abs(load[1::2]).sum()
    )
    B, _, _ = q4_B(coords, 0.0, 0.0)
    strain = np.einsum("eai,ei->ea", B, u[dof])
    sigma = np.einsum("ab,eb->ea", D, strain - therm)
    rr, zz, hh, rz = sigma.T
    vm = np.sqrt(0.5 * ((rr - zz) ** 2 + (zz - hh) ** 2 + (hh - rr) ** 2) + 3 * rz * rz)
    # Integrated strain energy and full stress virtual work as independent
    # consistency checks, not transient mechanical energy conservation.
    internal = np.zeros(nd)
    elastic_j = 0.0
    for B, w in gps:
        elastic_strain = np.einsum("eai,ei->ea", B, u[dof]) - therm
        stress = np.einsum("ab,eb->ea", D, elastic_strain)
        ef = np.einsum("eai,ea,e->ei", B, stress, w)
        internal += np.bincount(dof.ravel(), weights=ef.ravel(), minlength=nd)
        elastic_j += float(0.5 * np.einsum("ea,ea,e->", elastic_strain, stress, w))
    weak = float(np.max(np.abs((internal - load)[free])) / scale)
    if not np.isfinite(u).all() or max(algebraic, force_closure, weak) > 1e-7:
        raise RuntimeError("thermoelastic force closure failed")
    shape = (c.axial_cells, c.radial_cells)
    return (
        nodes,
        elems,
        u.reshape(-1, 2),
        strain.reshape(*shape, 4),
        sigma.reshape(*shape, 4),
        vm.reshape(shape),
        np.array([algebraic, force_closure, weak, reaction, load[1::2].sum(), elastic_j]),
    )


@dataclass(frozen=True)
class AxisymmetricIntegrityResult:
    config: AxisymmetricIntegrityConfig
    time_s: np.ndarray
    outer_radius_m: np.ndarray
    ambient_k: np.ndarray
    inner_radius_m: np.ndarray
    pressure_pa: np.ndarray
    fluid_mass_kg: np.ndarray
    fluid_temperature_k: np.ndarray
    wall_temperature_k: np.ndarray
    nodes_rz_m: np.ndarray
    elements: np.ndarray
    displacement_rz_m: np.ndarray
    strain: np.ndarray
    stress_pa: np.ndarray
    von_mises_pa: np.ndarray
    mechanical_ledger: np.ndarray
    step_boundary_values: np.ndarray
    step_mass_flux_kg_s: np.ndarray
    step_wall_removed_energy_j: np.ndarray
    step_boundary_heat_w: np.ndarray
    step_outer_heat_w: np.ndarray
    step_axial_heat_w: np.ndarray
    thermal_linear_residual: np.ndarray
    damage_index: np.ndarray
    cycle_stress_range_pa: np.ndarray
    threshold_observed: np.ndarray
    threshold_observation_time_s: np.ndarray

    def diagnostics(self):
        return {
            "steps": len(self.time_s) - 1,
            "wall_cells": self.config.axial_cells * self.config.radial_cells,
            "pressure_range_pa": [float(self.pressure_pa.min()), float(self.pressure_pa.max())],
            "wall_temperature_range_k": [
                float(self.wall_temperature_k.min()),
                float(self.wall_temperature_k.max()),
            ],
            "max_loss_m": float(np.max(self.inner_radius_m[-1] - self.inner_radius_m[0])),
            "min_remaining_m": float(np.min(self.outer_radius_m - self.inner_radius_m[-1])),
            "max_von_mises_pa": float(self.von_mises_pa.max()),
            "max_inner_element_hoop_pa": float(np.abs(self.stress_pa[:, :, 0, 2]).max()),
            "max_displacement_m": float(np.abs(self.displacement_rz_m).max()),
            "max_damage_index": float(self.damage_index[-1].max()),
            "threshold_observed": int(self.threshold_observed.sum()),
            "threshold_censored": int((~self.threshold_observed).sum()),
            "closure": audit_axisymmetric(self),
            "limitations": LIMITATIONS,
            "validated": False,
        }


def audit_axisymmetric(r):
    c = r.config
    dt = np.diff(r.time_s)
    mass = r.fluid_mass_kg
    md = np.diff(mass, axis=0) - dt[:, None] * np.diff(-r.step_mass_flux_kg_s, axis=1)
    mass_error = np.max(np.abs(md) / np.maximum(1, np.abs(mass[:-1]) + np.abs(mass[1:])))
    V = np.pi * c.dx_m * r.inner_radius_m**2
    predicted_mass = (
        c.fluid_density_kg_m3
        * V
        * (1 + (r.pressure_pa - c.pressure_reference_pa) / c.fluid_bulk_modulus_pa)
    )
    eos = np.max(np.abs(predicted_mass - mass) / np.maximum(1, np.abs(mass)))
    edges = r.inner_radius_m[:, :, None] + (r.outer_radius_m[None, :] - r.inner_radius_m)[
        :, :, None
    ] * np.linspace(0, 1, c.radial_cells + 1)
    cap = c.wall_capacity_j_m3_k * np.pi * c.dx_m * np.diff(edges**2, axis=2)
    E = mass * r.fluid_temperature_k * c.fluid_cp_j_kg_k + np.sum(
        cap * r.wall_temperature_k, axis=2
    )
    q = r.step_mass_flux_kg_s
    tf = r.fluid_temperature_k[1:]
    hh = np.empty_like(q)
    hh[:, 0] = r.step_boundary_heat_w[:, 0]
    hh[:, -1] = r.step_boundary_heat_w[:, 1]
    hh[:, 1:-1] = q[:, 1:-1] * c.fluid_cp_j_kg_k * np.where(q[:, 1:-1] >= 0, tf[:, :-1], tf[:, 1:])
    heat = (
        dt[:, None]
        * (
            hh[:, :-1]
            - hh[:, 1:]
            - r.step_outer_heat_w
            + r.step_axial_heat_w[:, :-1]
            - r.step_axial_heat_w[:, 1:]
        )
        - r.step_wall_removed_energy_j
    )
    ee = np.diff(E, axis=0) - heat
    energy_error = np.max(np.abs(ee) / np.maximum(1, np.abs(E[:-1]) + np.abs(E[1:])))
    cumulative = np.r_[0, np.cumsum(heat.sum(axis=1))]
    total = E.sum(axis=1)
    total_error = np.max(
        np.abs(total - total[0] - cumulative)
        / np.maximum(1, abs(total[0]) + abs(total) + abs(cumulative))
    )
    thermal = (
        (r.wall_temperature_k - c.stress_free_temperature_k)[..., None]
        * c.thermal_expansion_k_inv
        * np.array([1, 1, 1, 0])
    )
    # Check constitutive relation independently from archived strain.
    expected = np.einsum("ab,tijb->tija", elasticity(c), r.strain - thermal)
    constitutive = np.max(
        np.abs(expected - r.stress_pa) / np.maximum(1, np.abs(expected) + np.abs(r.stress_pa))
    )
    reaction = np.max(
        np.abs(r.mechanical_ledger[:, 3] + r.mechanical_ledger[:, 4])
        / np.maximum(1, np.abs(r.mechanical_ledger[:, 3]) + np.abs(r.mechanical_ledger[:, 4]))
    )
    return {
        "mass": float(mass_error),
        "mass_eos": float(eos),
        "local_energy": float(energy_error),
        "global_energy": float(total_error),
        "thermal_equation": float(r.thermal_linear_residual.max()),
        "constitutive": float(constitutive),
        "axial_resultant": float(reaction),
        "weak_form": float(r.mechanical_ledger[:, :3].max()),
    }


def solve_axisymmetric_integrity(config=None):
    c = AxisymmetricIntegrityConfig() if config is None else config
    if not isinstance(c, AxisymmetricIntegrityConfig):
        raise TypeError("config must be AxisymmetricIntegrityConfig")
    ri, ro, ambient = profiles(c)
    initial = ro - ri
    nx, nr = c.axial_cells, c.radial_cells
    edges = edges_for(c, ri, ro)
    P = np.full(nx, c.pressure_reference_pa)
    mass = c.fluid_density_kg_m3 * np.pi * c.dx_m * ri**2
    Tf = np.full(nx, c.fluid_initial_k)
    Tw = np.full((nx, nr), c.wall_initial_k)
    damage = np.zeros(nx)
    count = math.ceil(c.cycle_s / c.step_s)
    dt = c.cycle_s / count
    observed = np.zeros(nx, dtype=bool)
    event = np.full(nx, float(c.duration_s))
    threshold = ro - c.remaining_threshold_fraction * initial
    mech = thermoelastic(c, ri, ro, P, Tw)
    nodes, elems, u, eps, sigma, vm, ml = mech
    min_h = max_h = sigma[:, 0, 2].copy()
    times = [0.0]
    histories = [[a.copy()] for a in (ri, P, mass, Tf, Tw, nodes, u, eps, sigma, vm, ml)]
    loads = []
    flows = []
    removeds = []
    heats = []
    outer = []
    axial = []
    thermal_res = []
    damages = [damage.copy()]
    ranges = []
    x = (np.arange(nx) + 0.5) / nx
    for k in range(c.cycles * count):
        end = (k + 1) * dt
        pin, pout, tin, tout = controls(c, end)
        rate = (
            c.corrosion_rate_ref_m_s
            * c.corrosion_activity
            * (1 + 0.2 * np.sin(2 * np.pi * x))
            * np.exp(
                c.activation_j_mol / 8.31446261815324 * (1 / c.corrosion_reference_k - 1 / Tw[:, 0])
            )
        )
        nri = ri + dt * rate
        if np.any(nri - ri > 0.25 * (edges[:, 1] - edges[:, 0])) or np.any(
            ro - nri < 0.8 * initial
        ):
            raise RuntimeError("small recession limit")
        crossed = (~observed) & (ri < threshold) & (nri >= threshold)
        event[crossed] = times[-1] + (threshold[crossed] - ri[crossed]) / rate[crossed]
        observed |= crossed
        nedges = edges_for(c, nri, ro)
        retained, removed = _remap(c, edges, nedges, Tw)
        nP, nmass, flux = _hydraulic(c, nri, mass, pin, pout, dt)
        nTf, nTw, qi, qo, loss, ax, res = thermal_2d(
            c, nedges, mass, nmass, flux, Tf, retained, tin, tout, ambient, dt
        )
        ri, edges, P, mass, Tf, Tw = nri, nedges, nP, nmass, nTf, nTw
        nodes, _, u, eps, sigma, vm, ml = thermoelastic(c, ri, ro, P, Tw)
        min_h = np.minimum(min_h, sigma[:, 0, 2])
        max_h = np.maximum(max_h, sigma[:, 0, 2])
        if (k + 1) % count == 0:
            span = max_h - min_h
            damage += (span / c.sn_reference_range_pa) ** c.sn_exponent / c.sn_reference_cycles
            ranges.append(span.copy())
            min_h = max_h = sigma[:, 0, 2].copy()
        for hist, value in zip(
            histories, (ri, P, mass, Tf, Tw, nodes, u, eps, sigma, vm, ml), strict=True
        ):
            hist.append(value.copy())
        times.append(end)
        loads.append((pin, pout, tin, tout))
        flows.append(flux)
        removeds.append(removed)
        heats.append((qi, qo))
        outer.append(loss)
        axial.append(ax)
        thermal_res.append(res)
        damages.append(damage.copy())
    h = list(map(np.asarray, histories))
    r = AxisymmetricIntegrityResult(
        c,
        np.asarray(times),
        ro,
        ambient,
        *h[:6],
        elems,
        *h[6:],
        *map(
            np.asarray,
            (
                loads,
                flows,
                removeds,
                heats,
                outer,
                axial,
                thermal_res,
                damages,
                ranges,
                observed,
                event,
            ),
        ),
    )
    if max(audit_axisymmetric(r).values()) > 1e-7:
        raise RuntimeError("independent integrity recurrence failed")
    return r
