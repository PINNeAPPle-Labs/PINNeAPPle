"""Civil centrifugal pump meridional passage: conservative potential-flow reference.

Actual axisymmetric annular suction eye, curved meridional turn and radial
outlet. Mixed RT0 flux finite elements minimize meridional kinetic energy
subject to exact local volume conservation and specified inlet/outlet flow.
The prescribed swirl and Euler-work closure reconstructs a single-phase
Bernoulli/rothalpy pressure screen; this is NOT a resolved blade CFD or a
self-consistent rotating momentum solve. Vapor-pressure threshold is an
inception flag only, not cavitation physics or NPSH3, and out-of-domain
single-phase fields must not become training labels. No performance or
pressure certification, blade optimization, erosion or pump duty guarantee.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi

import numpy as np
from scipy.sparse import bmat, coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve

from pinneapple_physics.closed_form.pump_npsh import (
    G,
    atmosphere,
    iapws97_psat,
    pipe_loss,
    water_density,
)

LIMITATIONS = (
    "Axisymmetric mixed RT0 conservative meridional potential flow. Prescribed swirl, Euler-work and "
    "Darcy/minor-loss closure reconstruct pressure; not resolved rotating Navier-Stokes, blade flow, "
    "cavitation or experimentally calibrated NPSH3. Vapor threshold is inception screening only; "
    "no industrial operating or pressure certification."
)


@dataclass(frozen=True)
class PumpMeridionalConfig:
    eye_radius_m: float = 0.052
    eye_half_width_m: float = 0.024
    outlet_radius_m: float = 0.165
    outlet_half_width_m: float = 0.011
    inlet_length_m: float = 0.105
    bend_radius_m: float = 0.065
    flow_m3_s: float = 0.022
    omega_rad_s: float = 160.0
    swirl_fraction: float = 0.72
    water_temp_c: float = 32.0
    altitude_m: float = 500.0
    suction_lift_m: float = 2.5
    suction_pipe_diameter_m: float = 0.155
    suction_pipe_length_m: float = 10.0
    suction_minor_k: float = 2.0
    roughness_m: float = 4.5e-5
    internal_loss_k: float = 0.8
    axial_cells: int = 48
    cross_cells: int = 12
    straight_only: bool = False

    def __post_init__(self):
        a = np.asarray(
            [
                self.eye_radius_m,
                self.eye_half_width_m,
                self.outlet_radius_m,
                self.outlet_half_width_m,
                self.inlet_length_m,
                self.bend_radius_m,
                self.flow_m3_s,
                self.suction_pipe_diameter_m,
                self.suction_pipe_length_m,
            ]
        )
        if (
            not np.isfinite(a).all()
            or a.min() <= 0
            or not np.isfinite(
                [
                    self.omega_rad_s,
                    self.swirl_fraction,
                    self.water_temp_c,
                    self.altitude_m,
                    self.suction_lift_m,
                    self.suction_minor_k,
                    self.roughness_m,
                    self.internal_loss_k,
                ]
            ).all()
        ):
            raise ValueError("Finite positive passage geometry required")
        if not (
            self.eye_radius_m > self.eye_half_width_m
            and self.bend_radius_m > self.eye_half_width_m
            and self.outlet_radius_m > self.eye_radius_m + self.bend_radius_m
            and self.outlet_half_width_m < self.eye_half_width_m
            and 0 <= self.omega_rad_s <= 400
            and 0 <= self.swirl_fraction <= 1
            and 0 <= self.water_temp_c <= 85
            and 0 <= self.altitude_m <= 3000
            and -3 <= self.suction_lift_m <= 7
            and min(self.suction_minor_k, self.roughness_m, self.internal_loss_k) >= 0
            and type(self.axial_cells) is int
            and 12 <= self.axial_cells <= 240
            and type(self.cross_cells) is int
            and 4 <= self.cross_cells <= 72
        ):
            raise ValueError("Outside declared civil annular passage domain")
        if self.straight_only and self.omega_rad_s != 0:
            raise ValueError("Straight analytical limit requires no rotational work")


def passage(c):
    """Body-fitted (axial elevation z, radius r) triangular mesh, actual CAD dimensions."""
    if c.straight_only:
        s = np.linspace(0, c.inlet_length_m, c.axial_cells + 1)
        z = s
        r = np.full_like(s, c.eye_radius_m)
        theta = np.zeros_like(s)
        width = np.full_like(s, c.eye_half_width_m)
        progress = np.zeros_like(s)
    else:
        lengths = np.array(
            [
                c.inlet_length_m,
                pi * c.bend_radius_m / 2,
                c.outlet_radius_m - c.eye_radius_m - c.bend_radius_m,
            ]
        )
        # Deterministic allocation preserving each geometric break point.
        n = np.maximum(2, np.floor(c.axial_cells * lengths / lengths.sum()).astype(int))
        while n.sum() < c.axial_cells:
            n[int(np.argmax(lengths / n))] += 1
        while n.sum() > c.axial_cells:
            n[int(np.argmax(np.where(n > 2, n / lengths, -1)))] -= 1
        s = np.r_[
            np.linspace(0, lengths[0], n[0] + 1),
            lengths[0] + np.linspace(0, lengths[1], n[1] + 1)[1:],
            lengths[:2].sum() + np.linspace(0, lengths[2], n[2] + 1)[1:],
        ]
        dist = np.maximum(s - lengths[0], 0)
        theta = np.clip(dist / c.bend_radius_m, 0, pi / 2)
        z = np.minimum(s, lengths[0]) + c.bend_radius_m * np.sin(theta)
        r = (
            c.eye_radius_m
            + c.bend_radius_m * (1 - np.cos(theta))
            + np.maximum(dist - lengths[1], 0)
        )
        progress = np.clip(dist / lengths[1:].sum(), 0.0, 1.0)
        sm = progress**2 * (3 - 2 * progress)
        width = c.eye_half_width_m + (c.outlet_half_width_m - c.eye_half_width_m) * sm
    eta = np.linspace(-1.0, 1.0, c.cross_cells + 1)
    nodes = np.stack(
        (
            z[:, None] - width[:, None] * np.sin(theta[:, None]) * eta,
            r[:, None] + width[:, None] * np.cos(theta[:, None]) * eta,
        ),
        axis=-1,
    ).reshape(-1, 2)
    grid = np.arange(len(nodes)).reshape(len(s), len(eta))
    tris = np.stack(
        (
            np.stack((grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:]), -1),
            np.stack((grid[:-1, :-1], grid[1:, 1:], grid[:-1, 1:]), -1),
        ),
        axis=-2,
    ).reshape(-1, 3)
    p = nodes[tris]
    twice = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (
        p[:, 2, 0] - p[:, 0, 0]
    )
    if np.any(abs(twice) < 1e-14) or nodes[:, 1].min() <= 0:
        raise ValueError("Invalid meridional mesh")
    tris[twice < 0] = tris[twice < 0][:, [0, 2, 1]]
    centers = nodes[tris].mean(1)
    row_progress = np.repeat(progress, len(eta))
    return nodes, tris, centers, grid, row_progress[tris].mean(1)


def topology(nodes, tris, grid):
    """Global edge flux orientation is first owning cell's outward direction."""
    ids = {}
    edges = []
    owners = []
    ci = np.empty((len(tris), 3), int)
    sign = np.empty_like(ci)
    for cell, t in enumerate(tris):
        for j in range(3):
            e = tuple(sorted((int(t[(j + 1) % 3]), int(t[(j + 2) % 3]))))
            if e not in ids:
                ids[e] = len(edges)
                edges.append(e)
                owners.append([cell, -1])
                sg = 1
            else:
                eid = ids[e]
                if owners[eid][1] != -1:
                    raise ValueError("Nonmanifold meridional mesh")
                owners[eid][1] = cell
                sg = -1
            ci[cell, j] = ids[e]
            sign[cell, j] = sg
    edges = np.asarray(edges)
    owners = np.asarray(owners)
    shore = np.zeros(len(edges), int)
    flat = np.arange(len(nodes)) // grid.shape[1]
    boundary = owners[:, 1] < 0
    shore[boundary] = 3
    shore[boundary & np.all(flat[edges] == 0, axis=1)] = 1
    shore[boundary & np.all(flat[edges] == grid.shape[0] - 1, axis=1)] = 2
    ev = nodes[edges]
    face_area = 2 * pi * np.linalg.norm(ev[:, 1] - ev[:, 0], axis=1) * ev[:, :, 1].mean(1)
    return edges, owners, ci, sign, shore, face_area


def assemble(c, nodes, tris, ci, sign, shore, face_area):
    """RT0 local basis has unit outward integrated meridional volume flux.
    M = integral F_i F_j/(2*pi*r), B = signed integrated divergence.
    """
    v = nodes[tris]
    delta = v[:, 1] - v[:, 0]
    delta2 = v[:, 2] - v[:, 0]
    area = 0.5 * (delta[:, 0] * delta2[:, 1] - delta[:, 1] * delta2[:, 0])
    bary = np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])
    xq = np.einsum("qi,cid->cqd", bary, v)
    basis = (xq[:, :, None, :] - v[:, None, :, :]) / (2 * area[:, None, None, None])
    basis *= sign[:, None, :, None]
    local = np.einsum("cqid,cqjd,cq->cij", basis, basis, area[:, None] / (3 * 2 * pi * xq[:, :, 1]))
    nedge = len(shore)
    ncell = len(tris)
    rr = np.repeat(ci, 3, axis=1).ravel()
    cc = np.tile(ci, (1, 3)).ravel()
    M = coo_matrix((local.ravel(), (rr, cc)), shape=(nedge, nedge)).tocsr()
    B = coo_matrix(
        (sign.ravel(), (np.repeat(np.arange(ncell), 3), ci.ravel())), shape=(ncell, nedge)
    ).tocsr()
    flux = np.zeros(nedge)
    for kind, direction in ((1, -1), (2, 1)):
        mask = shore == kind
        flux[mask] = direction * c.flow_m3_s * face_area[mask] / face_area[mask].sum()
    free = np.flatnonzero(shore == 0)
    fixed = np.flatnonzero(shore != 0)
    # One potential multiplier gauge is removed; all cell balances retained.
    Bf = B[:-1, free]
    saddle = bmat(
        [[M[free][:, free], Bf.T], [Bf, csr_matrix((ncell - 1, ncell - 1))]], format="csc"
    )
    rhs = np.r_[-M[free][:, fixed] @ flux[fixed], -B[:-1][:, fixed] @ flux[fixed]]
    sol = spsolve(saddle, rhs)
    flux[free] = sol[: len(free)]
    lam = np.r_[sol[len(free) :], 0.0]
    centers = v.mean(1)
    fcell = np.sum(
        (flux[ci] * sign)[:, :, None] * (centers[:, None, :] - v) / (2 * area[:, None, None]),
        axis=1,
    )
    vel = fcell / (2 * pi * centers[:, 1, None])
    return flux, lam, vel, area


def closure(c, centers, progress, velocity, face_area, shore):
    """Separate pressure screen with prescribed angular momentum and Euler work."""
    w = water_density(c.water_temp_c)
    rho = w["rho"]
    pv = iapws97_psat(c.water_temp_c)
    patm = atmosphere(c.altitude_m)
    loss = pipe_loss(
        c.flow_m3_s,
        c.suction_pipe_diameter_m,
        c.suction_pipe_length_m,
        c.suction_minor_k,
        c.roughness_m,
        rho,
        w["mu"],
    )["h"]
    r = centers[:, 1]
    z = centers[:, 0]
    ramp = progress**2 * (3 - 2 * progress)
    swirl = c.swirl_fraction * c.omega_rad_s * r * ramp
    work = c.omega_rad_s * r * swirl
    outarea = face_area[shore == 2].sum()
    internal = c.internal_loss_k * (c.flow_m3_s / outarea) ** 2 / 2 * ramp
    total = patm - rho * G * loss + rho * (work - internal)
    p = (
        total
        - rho * G * (c.suction_lift_m + z)
        - rho / 2 * (np.sum(velocity**2, axis=1) + swirl**2)
    )
    return dict(
        pressure_abs_pa=p,
        pressure_margin_pa=p - pv,
        swirl_m_s=swirl,
        work_j_kg=work,
        internal_loss_j_kg=internal,
        total_mechanical_pressure_pa=total,
        rho_kg_m3=rho,
        p_vapor_pa=pv,
        atmospheric_pa=patm,
        upstream_loss_m=loss,
        npsh_available_m=(patm - pv) / (rho * G) - c.suction_lift_m - loss,
    )


def solve(c):
    nodes, tris, centers, grid, progress = passage(c)
    edges, owners, ci, sign, shore, fa = topology(nodes, tris, grid)
    flux, potential, velocity, area = assemble(c, nodes, tris, ci, sign, shore, fa)
    fields = closure(c, centers, progress, velocity, fa, shore)
    if not all(
        np.isfinite(v).all() for v in (flux, potential, velocity, area, fields["pressure_abs_pa"])
    ):
        raise ValueError("Nonfinite meridional potential reference")
    return dict(
        nodes_zr_m=nodes,
        triangles=tris,
        centres_zr_m=centers,
        grid=grid,
        progress=progress,
        edges=edges,
        owners=owners,
        cell_edges=ci,
        edge_sign=sign,
        boundary_kind=shore,
        edge_area_m2=fa,
        edge_volume_flux_m3_s=flux,
        cell_potential=potential,
        meridional_velocity_m_s=velocity,
        area_m2=area,
        **fields,
    )


def audit(c, r):
    """Independent conservation and RT0 variational/pressure energy replay."""
    nodes, tris, centers, grid, progress = passage(c)
    edges, owners, ci, sign, shore, fa = topology(nodes, tris, grid)
    for k, v in (
        ("nodes_zr_m", nodes),
        ("triangles", tris),
        ("centres_zr_m", centers),
        ("grid", grid),
        ("progress", progress),
        ("edges", edges),
        ("owners", owners),
        ("cell_edges", ci),
        ("edge_sign", sign),
        ("boundary_kind", shore),
        ("edge_area_m2", fa),
    ):
        if not np.allclose(r[k], v, rtol=1e-11, atol=1e-12):
            raise ValueError(f"Native mesh mismatch {k}")
    flux = np.asarray(r["edge_volume_flux_m3_s"])
    lam = np.asarray(r["cell_potential"])
    if (
        flux.shape != shore.shape
        or lam.shape != (len(tris),)
        or not np.isfinite(flux).all()
        or not np.isfinite(lam).all()
    ):
        raise ValueError("Invalid native mixed flux or multiplier")
    local = flux[ci] * sign
    divergence = float(np.max(abs(local.sum(1))) / c.flow_m3_s)
    boundary = 0.0
    for k, sg in ((1, -1), (2, 1), (3, 0)):
        mask = shore == k
        exact = sg * c.flow_m3_s * fa[mask] / max(fa[mask].sum(), 1e-30)
        boundary = max(boundary, float(np.max(abs(flux[mask] - exact)) / c.flow_m3_s))
    # Independent through-section sum from edges with equal axial mesh row.
    section = []
    flat = np.arange(len(nodes)) // grid.shape[1]
    cell_row = np.min(flat[tris], axis=1)
    for i in range(grid.shape[0]):
        mask = np.flatnonzero(np.all(flat[edges] == i, axis=1))
        if i == 0:
            fac = -np.ones(len(mask))
        elif i == grid.shape[0] - 1:
            fac = np.ones(len(mask))
        else:
            fac = np.where(cell_row[owners[mask, 0]] < i, 1.0, -1.0)
        section.append(float(flux[mask] @ fac))
    section_error = float(np.max(abs(np.asarray(section) - c.flow_m3_s)) / c.flow_m3_s)
    v = nodes[tris]
    A = 0.5 * abs(
        (v[:, 1, 0] - v[:, 0, 0]) * (v[:, 2, 1] - v[:, 0, 1])
        - (v[:, 1, 1] - v[:, 0, 1]) * (v[:, 2, 0] - v[:, 0, 0])
    )
    V = (local[:, :, None] * (centers[:, None, :] - v) / (2 * A[:, None, None])).sum(1) / (
        2 * pi * centers[:, 1, None]
    )
    if not np.allclose(V, r["meridional_velocity_m_s"], rtol=1e-10, atol=1e-10) or not np.allclose(
        A, r["area_m2"]
    ):
        raise ValueError("Native meridional velocity reconstruction mismatch")
    # Reassemble free-edge stationarity by explicitly integrating F dot each
    # test basis at barycentric points, then scatter; no reuse of solver M.
    variational = np.zeros(len(edges))
    terms = np.zeros(len(edges))
    for weights in ((2 / 3, 1 / 6, 1 / 6), (1 / 6, 2 / 3, 1 / 6), (1 / 6, 1 / 6, 2 / 3)):
        xq = np.sum(v * np.asarray(weights)[None, :, None], axis=1)
        b = (xq[:, None, :] - v) / (2 * A[:, None, None])
        F = (local[:, :, None] * b).sum(1)
        contrib = np.sum(b * F[:, None, :], axis=2) * A[:, None] / (3 * 2 * pi * xq[:, 1, None])
        np.add.at(variational, ci.ravel(), (contrib * sign).ravel())
        np.add.at(terms, ci.ravel(), abs(contrib).ravel())
    np.add.at(variational, ci.ravel(), (lam[:, None] * sign).ravel())
    scale = max(float(terms.max()), float(abs(lam).max()), 1e-12)
    stationarity = float(np.max(abs(variational[shore == 0])) / scale)
    expected = closure(c, centers, progress, V, fa, shore)
    for k, v in expected.items():
        if not np.allclose(r[k], v, rtol=1e-10, atol=1e-7):
            raise ValueError(f"Pressure screen mismatch {k}")
    rho = float(expected["rho_kg_m3"])
    total = (
        r["pressure_abs_pa"]
        + rho * G * (c.suction_lift_m + centers[:, 0])
        + rho / 2 * (np.sum(V * V, axis=1) + r["swirl_m_s"] ** 2)
    )
    head_error = float(
        np.max(
            abs(
                total
                - (
                    float(expected["atmospheric_pa"])
                    - rho * G * float(expected["upstream_loss_m"])
                    + rho * (r["work_j_kg"] - r["internal_loss_j_kg"])
                )
            )
        )
        / max(float(abs(total).max()), 1.0)
    )
    if max(divergence, boundary, section_error, stationarity, head_error) > 1e-8:
        raise ValueError("Conservative mixed meridional flow or head reconstruction ledger failed")
    # Independently integrate cross-section mechanical energy with actual RT0
    # face flow weights. This checks the prescribed Euler-work closure, not
    # a measured head rise or rotating momentum prediction.
    ii = owners[shore == 1, 0]
    oo = owners[shore == 2, 0]
    wi = abs(flux[shore == 1]) / c.flow_m3_s
    wo = abs(flux[shore == 2]) / c.flow_m3_s
    rise = float((total[oo] @ wo - total[ii] @ wi) / (rho * G))
    prescribed = (
        (r["work_j_kg"][oo] - r["internal_loss_j_kg"][oo]) @ wo
        - (r["work_j_kg"][ii] - r["internal_loss_j_kg"][ii]) @ wi
    ) / G
    head_section_error = float(abs(rise - prescribed) / max(abs(prescribed), 1.0))
    if head_section_error > 1e-8:
        raise ValueError("Sectional mechanical head identity failed")
    # This is a single-phase pressure screen, not cavitation volume or NPSH3.
    margin = float(np.min(expected["pressure_margin_pa"]))
    return dict(
        local_mass_relative=divergence,
        boundary_flux_relative=boundary,
        section_flux_relative=section_error,
        mixed_stationarity_relative=stationarity,
        mechanical_head_identity_relative=head_error,
        section_head_identity_relative=head_section_error,
        flow_weighted_prescribed_head_rise_m=rise,
        min_pressure_abs_pa=float(np.min(expected["pressure_abs_pa"])),
        min_vapor_margin_pa=margin,
        vapor_pressure_pa=float(expected["p_vapor_pa"]),
        npsh_available_m=float(expected["npsh_available_m"]),
        single_phase_screen_valid=bool(margin > 0),
        max_meridional_velocity_m_s=float(np.max(np.linalg.norm(V, axis=1))),
        max_prescribed_euler_head_m=float(np.max(r["work_j_kg"]) / G),
        outlet_flow_m3_s=float(section[-1]),
        cells=len(tris),
    )
