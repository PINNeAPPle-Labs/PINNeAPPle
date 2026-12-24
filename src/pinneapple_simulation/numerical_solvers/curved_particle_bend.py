"""Civil viscous slurry bend: developed curved Stokes flow and dilute particles.

The velocity has only an azimuthal component on a true circular toroidal
sector. The azimuthal creeping-flow equation includes curvature, but no
Dean secondary flow, entrance effects, turbulent dispersion or feedback.
Wall-impact exposure is a research indicator, not wall-loss qualification.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay
from scipy.stats import qmc

LIMITATIONS = (
    "Stationary civilian process piping; isothermal incompressible developed low-Re "
    "curved Stokes (azimuthal flow, no entrance/secondary flow), dilute one-way "
    "spherical first-contact particles with gravity and Stokes drag only; no "
    "rebound, resuspension, concentration feedback, turbulence, calibrated erosion, "
    "remaining life, code compliance or service qualification."
)


@dataclass(frozen=True)
class CurvedBendConfig:
    diameter_m: float = 0.04
    radius_ratio: float = 2.0
    bend_angle_deg: float = 90.0
    mean_velocity_m_s: float = 0.025
    liquid_density_kg_m3: float = 1000.0
    liquid_viscosity_pa_s: float = 1.2
    particle_density_kg_m3: float = 2600.0
    particle_diameter_m: float = 0.001
    solids_rate_kg_s: float = 1e-6
    radial_cells: int = 10
    theta_cells: int = 40
    arc_cells: int = 24
    particle_count: int = 1024
    time_step_s: float = 0.025
    max_residence_multiples: float = 8.0


def validate(c):
    vals = np.asarray(
        [
            c.diameter_m,
            c.radius_ratio,
            c.bend_angle_deg,
            c.mean_velocity_m_s,
            c.liquid_density_kg_m3,
            c.liquid_viscosity_pa_s,
            c.particle_density_kg_m3,
            c.particle_diameter_m,
            c.solids_rate_kg_s,
            c.time_step_s,
            c.max_residence_multiples,
        ]
    )
    if not np.isfinite(vals).all() or np.any(vals <= 0):
        raise ValueError("Positive finite configuration required")
    if (
        c.radius_ratio <= 0.75
        or not 15 <= c.bend_angle_deg <= 120
        or c.radial_cells < 3
        or c.theta_cells < 12
        or c.arc_cells < 4
        or c.particle_count < 64
        or c.particle_count & (c.particle_count - 1)
        or c.particle_diameter_m >= 0.1 * c.diameter_m
    ):
        raise ValueError("Invalid geometry, discretization or dilute particle size")
    re = c.liquid_density_kg_m3 * c.mean_velocity_m_s * c.diameter_m / c.liquid_viscosity_pa_s
    if re > 2:
        raise ValueError("Reference restricted to low Reynolds number <= 2; not general CFD")
    if (
        c.solids_rate_kg_s
        / (c.liquid_density_kg_m3 * c.mean_velocity_m_s * np.pi * c.diameter_m**2 / 4)
        > 0.001
    ):
        raise ValueError("Dilute one-way particle assumption exceeds declared loading")


def cross_mesh(c):
    a = c.diameter_m / 2
    theta = 2 * np.pi * np.arange(c.theta_cells) / c.theta_cells
    rr = a * np.arange(1, c.radial_cells + 1) / c.radial_cells
    points = np.vstack(
        (
            [[0.0, 0.0]],
            np.column_stack(
                ((rr[:, None] * np.cos(theta)).ravel(), (rr[:, None] * np.sin(theta)).ravel())
            ),
        )
    )
    mesh = Delaunay(points)
    boundary = np.arange(len(points) - c.theta_cells, len(points))
    return points, mesh, boundary


def assemble(c, points, triangles):
    """P1 Galerkin: integral rho grad(u).grad(v)+u*v/rho = G/mu integral v.

    rho=R+x. Three degree-2 quadrature points account for radial metric
    and azimuthal vector-Laplacian curvature term; unit radian axial span.
    """
    xyz = points[triangles]
    x0, x1, x2 = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    area = 0.5 * np.abs(
        (x1[:, 0] - x0[:, 0]) * (x2[:, 1] - x0[:, 1])
        - (x1[:, 1] - x0[:, 1]) * (x2[:, 0] - x0[:, 0])
    )
    basis = np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])
    M = np.concatenate((np.ones((len(xyz), 3, 1)), xyz), axis=2)
    gradients = np.linalg.inv(M)[:, 1:, :]
    rho = c.radius_ratio * c.diameter_m + np.einsum("qi,ti->tq", basis, xyz[:, :, 0])
    K = area[:, None, None] * (
        np.mean(rho, axis=1)[:, None, None] * np.einsum("tki,tkj->tij", gradients, gradients)
        + np.einsum("qi,qj,tq->tij", basis, basis, 1 / rho) / 3
    )
    n = len(points)
    matrix = coo_matrix(
        (K.ravel(), (np.repeat(triangles, 3, axis=1).ravel(), np.tile(triangles, (1, 3)).ravel())),
        shape=(n, n),
    ).tocsr()
    load = np.bincount(triangles.ravel(), weights=np.repeat(area / 3, 3), minlength=n)
    return matrix, load, area


def carrier(c):
    validate(c)
    points, mesh, boundary = cross_mesh(c)
    K, b, area = assemble(c, points, mesh.simplices)
    free = np.setdiff1d(np.arange(len(points)), boundary)
    u = np.zeros(len(points))
    u[free] = spsolve(K[free][:, free], b[free])
    q = c.mean_velocity_m_s * np.pi * c.diameter_m**2 / 4
    scale = q / (b @ u)
    u *= scale
    return points, mesh, boundary, u, scale * c.liquid_viscosity_pa_s, area


def interpolate(mesh, u, p):
    simplex = mesh.find_simplex(p)
    ok = simplex >= 0
    result = np.zeros(len(p))
    transform = mesh.transform[simplex[ok]]
    ab = np.einsum("nij,nj->ni", transform[:, :2, :], p[ok] - transform[:, 2, :])
    weights = np.column_stack((ab, 1 - ab.sum(axis=1)))
    result[ok] = np.sum(weights * u[mesh.simplices[simplex[ok]]], axis=1)
    return result


def sample(c, mesh, u):
    """Deterministic Sobol inlet area sampling with flux-weighted parcels."""
    a = c.diameter_m / 2
    p = qmc.Sobol(2, scramble=True, seed=1729).random_base2(int(np.log2(c.particle_count)))
    r = a * np.sqrt(p[:, 0])
    th = 2 * np.pi * p[:, 1]
    cross = np.column_stack((r * np.cos(th), r * np.sin(th)))
    speed = interpolate(mesh, u, cross)
    if speed.sum() <= 0:
        raise ValueError("No inlet flux")
    mass = c.solids_rate_kg_s * speed / speed.sum()
    R = c.radius_ratio * c.diameter_m
    x = np.column_stack((R + cross[:, 0], np.zeros(len(r)), cross[:, 1]))
    v = np.column_stack((np.zeros(len(r)), speed, np.zeros(len(r))))
    return x, v, mass


def track(c, mesh, u):
    """Frozen-local-velocity exponential Stokes update; first-event interpolation.

    Gravity/buoyancy acts vertically. Center-wall contact approximates point
    particles (finite radius exclusion omitted). Exit and unresolved inventory
    separately conserved. No impact energy extrapolation to material life.
    """
    x, v, mass = sample(c, mesh, u)
    R = c.radius_ratio * c.diameter_m
    a = c.diameter_m / 2
    angle = np.deg2rad(c.bend_angle_deg)
    tau = c.particle_density_kg_m3 * c.particle_diameter_m**2 / (18 * c.liquid_viscosity_pa_s)
    grav = np.array([0.0, 0.0, -9.80665 * (1 - c.liquid_density_kg_m3 / c.particle_density_kg_m3)])
    end = c.max_residence_multiples * R * angle / c.mean_velocity_m_s
    state = np.zeros(len(x), np.int8)  # 0 unresolved; 1 contact; 2 outlet; 3 inlet
    elapsed = np.zeros(len(x))
    max_particle_re = 0.0

    def coordinates(p):
        rho = np.hypot(p[:, 0], p[:, 1])
        phi = np.arctan2(p[:, 1], p[:, 0])
        cross = np.column_stack((rho - R, p[:, 2]))
        return cross, phi

    steps = int(np.ceil(end / c.time_step_s))
    for it in range(steps):
        ids = np.flatnonzero(state == 0)
        if not len(ids):
            break
        dt = min(c.time_step_s, end - it * c.time_step_s)
        old = x[ids]
        vv = v[ids]
        cross, phi = coordinates(old)
        us = interpolate(mesh, u, cross)
        fluid = np.column_stack((-us * np.sin(phi), us * np.cos(phi), np.zeros(len(ids))))
        slip = vv - fluid
        max_particle_re = max(
            max_particle_re,
            float(
                np.max(
                    np.linalg.norm(slip, axis=1)
                    * c.liquid_density_kg_m3
                    * c.particle_diameter_m
                    / c.liquid_viscosity_pa_s
                )
            ),
        )
        terminal = fluid + tau * grav
        decay = np.exp(-dt / tau)
        integral = -tau * np.expm1(-dt / tau)
        vn = terminal + (vv - terminal) * decay
        new = old + terminal * dt + (vv - terminal) * integral
        cr, ph = coordinates(new)
        hit = np.linalg.norm(cr, axis=1) >= a
        out = ph >= angle
        back = ph < -1e-10
        crossed = hit | out | back
        fractions = np.ones(len(ids))
        if crossed.any():
            k = np.flatnonzero(crossed)
            # Choose earliest boundary event by bisection on the actual substep trajectory.
            lo = np.zeros(len(k))
            hi = np.ones(len(k))
            for _ in range(30):
                t = (lo + hi) * dt / 2
                pos = (
                    old[k]
                    + terminal[k] * t[:, None]
                    + (vv[k] - terminal[k]) * (-tau * np.expm1(-t / tau))[:, None]
                )
                qr, qp = coordinates(pos)
                outside = (np.linalg.norm(qr, axis=1) >= a) | (qp >= angle) | (qp < -1e-10)
                hi = np.where(outside, (lo + hi) / 2, hi)
                lo = np.where(outside, lo, (lo + hi) / 2)
            t = hi * dt
            new[k] = (
                old[k]
                + terminal[k] * t[:, None]
                + (vv[k] - terminal[k]) * (-tau * np.expm1(-t / tau))[:, None]
            )
            vn[k] = terminal[k] + (vv[k] - terminal[k]) * np.exp(-t[:, None] / tau)
            qr, qp = coordinates(new[k])
            state[ids[k]] = np.where(qp >= angle, 2, np.where(qp < -1e-10, 3, 1))
            fractions[k] = hi
        x[ids] = new
        v[ids] = vn
        elapsed[ids] += dt * fractions
    if max_particle_re > 0.1:
        raise ValueError("Particle Reynolds number exceeds Stokes drag scope")
    return x, v, mass, state, elapsed, max_particle_re, steps


def surface(c):
    R = c.radius_ratio * c.diameter_m
    a = c.diameter_m / 2
    pe = np.linspace(0, np.deg2rad(c.bend_angle_deg), c.arc_cells + 1)
    te = np.linspace(0, 2 * np.pi, c.theta_cells + 1)
    ph, th = np.meshgrid((pe[:-1] + pe[1:]) / 2, (te[:-1] + te[1:]) / 2, indexing="ij")
    rho = R + a * np.cos(th)
    p = np.stack((rho * np.cos(ph), rho * np.sin(ph), a * np.sin(th)), axis=-1).reshape(-1, 3)
    n = np.stack((np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), np.sin(th)), axis=-1).reshape(
        -1, 3
    )
    area = a * np.diff(pe)[:, None] * (R * np.diff(te) + a * np.diff(np.sin(te)))[None, :]
    P, T = np.meshgrid(pe, te[:-1], indexing="ij")
    v = np.stack(
        ((R + a * np.cos(T)) * np.cos(P), (R + a * np.cos(T)) * np.sin(P), a * np.sin(T)), axis=-1
    ).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(c.arc_cells), np.arange(c.theta_cells), indexing="ij")
    a0 = (i * c.theta_cells + j).ravel()
    b0 = (i * c.theta_cells + (j + 1) % c.theta_cells).ravel()
    tri = np.vstack(
        (
            np.column_stack((a0, b0, b0 + c.theta_cells)),
            np.column_stack((a0, b0 + c.theta_cells, a0 + c.theta_cells)),
        )
    )
    return p, n, area.ravel(), v, tri, ph.ravel()


def wall_maps(c, x, v, mass, state):
    p, n, area, vertices, tri, phi = surface(c)
    hit = state == 1
    R = c.radius_ratio * c.diameter_m
    ph = np.arctan2(x[hit, 1], x[hit, 0])
    th = np.mod(np.arctan2(x[hit, 2], np.hypot(x[hit, 0], x[hit, 1]) - R), 2 * np.pi)
    i = np.minimum((ph / np.deg2rad(c.bend_angle_deg) * c.arc_cells).astype(int), c.arc_cells - 1)
    j = np.minimum((th / (2 * np.pi) * c.theta_cells).astype(int), c.theta_cells - 1)
    idx = i * c.theta_cells + j
    impact_n = np.column_stack((np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), np.sin(th)))
    vn = np.sum(v[hit] * impact_n, axis=1)
    # First-contact mass and incident kinetic power, no empirical erosion rate.
    deposition = np.bincount(idx, weights=mass[hit], minlength=len(area)) / area
    power = (
        np.bincount(idx, weights=0.5 * mass[hit] * np.sum(v[hit] ** 2, axis=1), minlength=len(area))
        / area
    )
    normal_power = np.bincount(idx, weights=0.5 * mass[hit] * vn**2, minlength=len(area)) / area
    return p, n, area, vertices, tri, phi, deposition, power, normal_power


def solve(c=CurvedBendConfig()):
    points, mesh, boundary, u, G, area = carrier(c)
    x, v, mass, state, elapsed, re, steps = track(c, mesh, u)
    p, n, wa, vertices, tri, phi, dep, powr, npow = wall_maps(c, x, v, mass, state)
    return dict(
        cross_nodes_m=points,
        cross_triangles=mesh.simplices,
        wall_nodes=boundary,
        cross_area_m2=area,
        carrier_speed_m_s=u,
        pressure_gradient_pa_rad=np.array(G),
        parcel_position_m=x,
        parcel_velocity_m_s=v,
        parcel_mass_rate_kg_s=mass,
        parcel_state=state,
        parcel_elapsed_s=elapsed,
        particle_re_max=np.array(re),
        time_steps=np.array(steps),
        wall_points_m=p,
        wall_normals=n,
        wall_area_m2=wa,
        vertices_m=vertices,
        surface_triangles=tri,
        pressure_loss_pa=G * phi,
        contact_mass_flux_kg_m2_s=dep,
        impact_power_w_m2=powr,
        normal_impact_power_w_m2=npow,
    )


def audit(c, r):
    """Reconstruct independent pressure-work, weak-form and particle ledgers."""
    validate(c)
    p = r["cross_nodes_m"]
    t = r["cross_triangles"]
    u = r["carrier_speed_m_s"]
    points, mesh, boundary = cross_mesh(c)
    if (
        not np.array_equal(p, points)
        or not np.array_equal(t, mesh.simplices)
        or not np.array_equal(r["wall_nodes"], boundary)
    ):
        raise ValueError("Native carrier geometry mismatch")
    K, b, _ = assemble(c, p, t)
    G = float(r["pressure_gradient_pa_rad"])
    _, _, expected_mass = sample(c, mesh, u)
    if not np.allclose(r["parcel_mass_rate_kg_s"], expected_mass, rtol=1e-12, atol=1e-24):
        raise ValueError("Native inlet particle weights mismatch")
    free = np.setdiff1d(np.arange(len(p)), r["wall_nodes"])
    q = c.mean_velocity_m_s * np.pi * c.diameter_m**2 / 4
    angle = np.deg2rad(c.bend_angle_deg)
    mass = r["parcel_mass_rate_kg_s"]
    state = r["parcel_state"]
    if (
        not np.isin(state, [0, 1, 2, 3]).all()
        or len(state) != c.particle_count
        or np.any(mass < 0)
        or np.any(u < -1e-12)
        or not all(np.isfinite(a).all() for a in r.values())
    ):
        raise ValueError("Invalid native fields")
    x = r["parcel_position_m"]
    v = r["parcel_velocity_m_s"]
    hit = state == 1
    rho = np.hypot(x[:, 0], x[:, 1])
    phi = np.arctan2(x[:, 1], x[:, 0])
    radial = np.hypot(rho - c.radius_ratio * c.diameter_m, x[:, 2])
    p2, n, area, vertices, tri, ph, dep, powr, npow = wall_maps(c, x, v, mass, state)
    for key, val in (
        ("wall_points_m", p2),
        ("wall_normals", n),
        ("wall_area_m2", area),
        ("vertices_m", vertices),
        ("surface_triangles", tri),
        ("pressure_loss_pa", G * ph),
        ("contact_mass_flux_kg_m2_s", dep),
        ("impact_power_w_m2", powr),
        ("normal_impact_power_w_m2", npow),
    ):
        if not np.allclose(r[key], val, rtol=1e-11, atol=1e-14):
            raise ValueError(f"Tampered native {key}")
    power = G * angle * q
    eps = angle * c.liquid_viscosity_pa_s * float(u @ K @ u)
    weak = np.linalg.norm((K @ u - G / c.liquid_viscosity_pa_s * b)[free]) / max(
        np.linalg.norm((G / c.liquid_viscosity_pa_s * b)[free]), 1e-30
    )
    md = {str(k): float(mass[state == k].sum()) for k in range(4)}
    errors = dict(
        flow_relative=abs(float(b @ u) / q - 1),
        pressure_work_relative=abs(eps / power - 1),
        weak_relative=float(weak),
        parcel_mass_relative=abs(float(mass.sum()) / c.solids_rate_kg_s - 1),
        wall_mass_relative=abs(float(area @ dep) - md["1"]) / c.solids_rate_kg_s,
        impact_power_relative=abs(
            float(area @ powr) - float(0.5 * np.sum(mass[hit] * np.sum(v[hit] ** 2, axis=1)))
        )
        / max(float(area @ powr), 1e-30),
        wall_event_relative=float(
            np.max(abs(radial[hit] - c.diameter_m / 2), initial=0) / c.diameter_m
        ),
        outlet_event_rad=float(np.max(abs(phi[state == 2] - angle), initial=0)),
        no_slip_m_s=float(np.max(abs(u[r["wall_nodes"]]), initial=0)),
    )
    if (
        max(errors.values()) > 1e-6
        or np.any(npow > powr + 1e-14)
        or float(r["particle_re_max"]) > 0.1
        or np.any(radial > (c.diameter_m / 2) * (1 + 1e-6))
        or np.any(phi > angle + 1e-6)
        or np.any(phi < -1e-6)
    ):
        raise ValueError(f"Native balance/event failure: {errors}")
    return {
        **errors,
        "pressure_drop_pa": G * angle,
        "pressure_work_w": power,
        "viscous_dissipation_w": eps,
        "peak_carrier_speed_m_s": float(u.max()),
        "deposition_fraction": md["1"] / c.solids_rate_kg_s,
        "exit_fraction": md["2"] / c.solids_rate_kg_s,
        "unresolved_fraction": md["0"] / c.solids_rate_kg_s,
        "inlet_return_fraction": md["3"] / c.solids_rate_kg_s,
        "impact_power_w": float(area @ powr),
        "normal_impact_power_w": float(area @ npow),
        "peak_contact_flux_kg_m2_s": float(dep.max()),
        "particle_re_max": float(r["particle_re_max"]),
        "cross_triangles": len(t),
        "surface_cells": len(area),
        "particles": len(mass),
        "time_steps": int(r["time_steps"]),
    }
