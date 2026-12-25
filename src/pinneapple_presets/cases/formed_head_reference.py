"""Civil stationary formed-head vessel: full meridional Q4 solid elasticity.

Prescribed modest static uniform pressure, ideal continuous homogeneous
shell/heads, no welds/nozzles/saddles, plasticity, instability, fatigue,
allowable-pressure, code compliance, or qualification. Axisymmetric solid
elastic reference; 3D display is a revolution of solved meridional fields.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from pinneapple_simulation.oilfield.axisymmetric_integrity import elasticity, q4_B

LIMITATIONS = (
    "Civil stationary industrial vessel, prescribed modest static pressure, homogeneous isotropic "
    "small-strain linear elasticity, full axisymmetric solid shell and smooth formed heads. "
    "No nozzle openings, weld detail, saddle/support/gravity loads, thermal gradient, buckling, plasticity, "
    "fatigue, rupture, hazardous payload, allowable pressure, ASME qualification or industrial certification."
)


@dataclass(frozen=True)
class FormedHeadConfig:
    radius_m: float = 0.75
    shell_length_m: float = 4.5
    thickness_m: float = 0.022
    head_depth_ratio: float = 0.5
    prescribed_pressure_pa: float = 2e5
    young_pa: float = 200e9
    poisson: float = 0.3
    shell_cells: int = 48
    head_cells: int = 24
    through_cells: int = 4

    def __post_init__(self):
        if not all(math.isfinite(x) for x in vars(self).values()):
            raise ValueError("finite inputs required")
        if not 0.25 <= self.radius_m <= 1.5 or not 2 <= self.shell_length_m / self.radius_m <= 10:
            raise ValueError("stationary specimen geometry outside domain")
        if not 0.012 <= self.thickness_m <= 0.05 or not 0.5 <= self.head_depth_ratio <= 1.0:
            raise ValueError("thickness/head domain")
        if not 0 <= self.prescribed_pressure_pa <= 4e5:
            raise ValueError("reference modest prescribed pressure domain, not allowable load")
        if not 150e9 <= self.young_pa <= 220e9 or not 0.23 <= self.poisson <= 0.35:
            raise ValueError("illustrative isotropic elastic material domain")
        if (
            type(self.shell_cells) is not int
            or self.shell_cells % 2
            or not 8 <= self.shell_cells <= 240
            or type(self.head_cells) is not int
            or not 6 <= self.head_cells <= 120
            or type(self.through_cells) is not int
            or not 2 <= self.through_cells <= 24
        ):
            raise ValueError("invalid mesh resolution")


def formed_mesh(c):
    """Normal-offset inner meridian + thickness, continuous tangent junctions.

    Ellipsoid semiaxes radius and depth_ratio*radius; axis nodes are
    distinct along thickness, quadrature points have r>0. Conforming Q4
    topology joins both formed heads to the cylindrical shell.
    """
    R = c.radius_m
    b = c.head_depth_ratio * R
    L = c.shell_length_m
    phi = np.linspace(np.pi / 2, 0, c.head_cells + 1)
    lower = np.column_stack((R * np.cos(phi), -L / 2 - b * np.sin(phi)))
    normal = np.column_stack((np.cos(phi) / R, -np.sin(phi) / b))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    lower[0, 0] = 0.0
    normal[0, 0] = 0.0
    shell = np.column_stack(
        (np.full(c.shell_cells + 1, R), np.linspace(-L / 2, L / 2, c.shell_cells + 1))
    )
    upper = lower[::-1].copy()
    upper[:, 1] *= -1
    un = normal[::-1].copy()
    un[:, 1] *= -1
    profile = np.vstack((lower[:-1], shell, upper[1:]))
    n = np.vstack((normal[:-1], np.tile([1.0, 0.0], (len(shell), 1)), un[1:]))
    grid = (
        profile[:, None, :]
        + c.thickness_m * np.linspace(0, 1, c.through_cells + 1)[None, :, None] * n[:, None, :]
    )
    nodes = grid.reshape(-1, 2)
    ids = np.arange(len(nodes)).reshape(grid.shape[:2])
    elems = np.stack((ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]), axis=-1).reshape(
        -1, 4
    )
    return nodes, elems, ids


def pressure_load(c, nodes, ids):
    """Consistent traction into metal on inner meridian, integrated by 2-point Gauss."""
    a, b = ids[:-1, 0], ids[1:, 0]
    ab = nodes[b] - nodes[a]
    f = np.zeros(2 * len(nodes))
    axial = np.zeros(len(a))
    p = c.prescribed_pressure_pa
    for xi in (-1 / math.sqrt(3), 1 / math.sqrt(3)):
        N = np.array([(1 - xi) / 2, (1 + xi) / 2])
        r = N[0] * nodes[a, 0] + N[1] * nodes[b, 0]
        vec = p * np.pi * r[:, None] * np.stack((ab[:, 1], -ab[:, 0]), axis=1)
        axial += vec[:, 1]
        for k, node in enumerate((a, b)):
            np.add.at(f, 2 * node, N[k] * vec[:, 0])
            np.add.at(f, 2 * node + 1, N[k] * vec[:, 1])
    return f, axial


def closed_lame(c, r):
    ri = c.radius_m
    ro = ri + c.thickness_m
    p = c.prescribed_pressure_pa
    A = p * ri * ri / (ro * ro - ri * ri)
    B = A * ro * ro
    rr = A - B / r**2
    hh = A + B / r**2
    zz = np.full_like(r, A)
    ur = ((1 - 2 * c.poisson) * A * r + (1 + c.poisson) * B / r) / c.young_pa
    return rr, zz, hh, ur


@dataclass(frozen=True)
class FormedHeadResult:
    config: FormedHeadConfig
    nodes_rz_m: np.ndarray
    elements: np.ndarray
    ids: np.ndarray
    displacement_rz_m: np.ndarray
    strain: np.ndarray
    stress_pa: np.ndarray
    von_mises_pa: np.ndarray
    gauss_stress_pa: np.ndarray
    pressure_load_n: np.ndarray
    support_reaction_n: np.ndarray
    axial_pressure_by_face_n: np.ndarray
    strain_energy_j: float
    volume_m3: float
    balance: dict

    @property
    def centers_rz_m(self):
        return self.nodes_rz_m[self.elements].mean(axis=1)

    def diagnostics(self):
        c = self.config
        mid = c.head_cells + c.shell_cells // 2
        nei = np.arange((mid - 1) * c.through_cells, (mid + 1) * c.through_cells)
        radii = self.centers_rz_m[nei, 0]
        rr, zz, hh, _ = closed_lame(c, radii)
        ref = np.column_stack((rr, zz, hh))
        measured = self.stress_pa[nei, :3]
        lame = float(np.linalg.norm(measured - ref) / max(1, np.linalg.norm(ref)))
        return {
            "elements": len(self.elements),
            "nodes": len(self.nodes_rz_m),
            "max_von_mises_pa": float(self.von_mises_pa.max()),
            "max_displacement_m": float(np.linalg.norm(self.displacement_rz_m, axis=1).max()),
            "midplane_lame_relative_l2": lame,
            "strain_energy_j": self.strain_energy_j,
            "volume_m3": self.volume_m3,
            "balance": self.balance,
            "limitations": LIMITATIONS,
            "validated": False,
        }


def solve_formed_head(config=None):
    c = FormedHeadConfig() if config is None else config
    if not isinstance(c, FormedHeadConfig):
        raise TypeError("config must be FormedHeadConfig")
    nodes, elems, ids = formed_mesh(c)
    coords = nodes[elems]
    dof = np.stack((2 * elems, 2 * elems + 1), axis=-1).reshape(-1, 8)
    D = elasticity(c)
    ke = np.zeros((len(elems), 8, 8))
    gps = []
    for xi in (-1 / math.sqrt(3), 1 / math.sqrt(3)):
        for eta in (-1 / math.sqrt(3), 1 / math.sqrt(3)):
            B, w, _ = q4_B(coords, xi, eta)
            gps.append((B, w))
            ke += np.einsum("eai,ab,ebj,e->eij", B, D, B, w)
    ii = np.broadcast_to(dof[:, :, None], ke.shape).ravel()
    jj = np.broadcast_to(dof[:, None, :], ke.shape).ravel()
    nd = 2 * len(nodes)
    K = coo_matrix((ke.ravel(), (ii, jj)), shape=(nd, nd)).tocsr()
    load, axial = pressure_load(c, nodes, ids)
    # Axis regularity at both poles; axial symmetry datum at the exact
    # central shell section. The full vessel is solved, not mirrored fields.
    axis = np.r_[ids[0], ids[-1]]
    mid = c.head_cells + c.shell_cells // 2
    fixed = np.unique(np.r_[2 * axis, 2 * ids[mid] + 1])
    free = np.setdiff1d(np.arange(nd), fixed)
    u = np.zeros(nd)
    u[free] = spsolve(K[free][:, free], load[free])
    residual = K @ u - load
    B, _, _ = q4_B(coords, 0.0, 0.0)
    strain = np.einsum("eai,ei->ea", B, u[dof])
    stress = np.einsum("ab,eb->ea", D, strain)
    rr, zz, hh, rz = stress.T
    vm = np.sqrt(0.5 * ((rr - zz) ** 2 + (zz - hh) ** 2 + (hh - rr) ** 2) + 3 * rz * rz)
    internal = np.zeros(nd)
    energy = 0.0
    volume = 0.0
    gauss = []
    for B, w in gps:
        ep = np.einsum("eai,ei->ea", B, u[dof])
        sig = np.einsum("ab,eb->ea", D, ep)
        gauss.append(sig)
        energy += float(0.5 * np.einsum("ea,ea,e->", ep, sig, w))
        volume += float(w.sum())
        fe = np.einsum("eai,ea,e->ei", B, sig, w)
        internal += np.bincount(dof.ravel(), weights=fe.ravel(), minlength=nd)
    thrust = np.pi * c.radius_m**2 * c.prescribed_pressure_pa
    # Axial thrust integrated separately on each actual head inner face.
    thrust_error = max(abs(axial[:mid].sum() + thrust), abs(axial[mid:].sum() - thrust)) / max(
        1, thrust
    )
    # Independent section stress integration on the lower side of the symmetric plane.
    chosen = np.arange((mid - 1) * c.through_cells, mid * c.through_cells)
    section = 0.0
    for xi in (-1 / math.sqrt(3), 1 / math.sqrt(3)):
        bb, _, N = q4_B(coords[chosen], xi, 1.0)
        sig = np.einsum("ab,eb->ea", D, np.einsum("eai,ei->ea", bb, u[dof[chosen]]))
        r = coords[chosen, :, 0] @ N
        dr = coords[chosen, 2, 0] - coords[chosen, 3, 0]
        section += float(np.sum(sig[:, 1] * np.pi * r * dr))
    scale = max(1.0, np.max(np.abs(load)), np.max(np.abs(K @ u)))
    balance = {
        "algebraic_free": float(np.max(np.abs(residual[free])) / scale),
        "virtual_work_free": float(np.max(np.abs((internal - load)[free])) / scale),
        "pressure_axial_thrust": float(thrust_error),
        "axial_global": float(
            abs(residual[1::2].sum() + load[1::2].sum()) / max(1.0, np.abs(load[1::2]).sum())
        ),
        "energy_clapeyron": float(abs(2 * energy - u @ load) / max(1.0, 2 * energy, abs(u @ load))),
        "section_axial_thrust_relative_error": float(abs(section - thrust) / max(1.0, thrust)),
        "section_axial_thrust_n": section,
        "analytic_thrust_n": thrust,
    }
    if (
        not np.isfinite(u).all()
        or max(
            balance[k]
            for k in (
                "algebraic_free",
                "virtual_work_free",
                "pressure_axial_thrust",
                "axial_global",
                "energy_clapeyron",
            )
        )
        > 1e-7
    ):
        raise RuntimeError("native formed-head equilibrium failed")
    return FormedHeadResult(
        c,
        nodes,
        elems,
        ids,
        u.reshape(-1, 2),
        strain,
        stress,
        vm,
        np.stack(gauss, axis=1),
        load.reshape(-1, 2),
        residual.reshape(-1, 2),
        axial,
        energy,
        volume,
        balance,
    )
