"""Civil low-current DC straight-wire classroom magnetostatics.

A scalar translation-invariant mathematical cross section, prescribed uniform
current <=0.5 A and nonmagnetic surroundings. No RF, pulsed fields, hardware
design, actuators, thermal or current rating. A_z gauge zero at circular outer
reference, unlike legacy square with gauge at conductor radius.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

MU0 = 4e-7 * np.pi


@dataclass(frozen=True)
class StaticWireConfig:
    radius_m: float = 0.008
    reference_radius_m: float = 0.032
    current_a: float = 0.25
    angular: int = 48
    core_rings: int = 6
    outer_rings: int = 8

    def __post_init__(self):
        if not (
            0.005 <= self.radius_m <= 0.01
            and 0.025 <= self.reference_radius_m <= 0.04
            and 0.05 <= self.current_a <= 0.5
            and 12 <= self.angular <= 192
            and 2 <= self.core_rings <= 24
            and 3 <= self.outer_rings <= 32
        ):
            raise ValueError("Outside low-current classroom scope")

    @property
    def ratio(self):
        return self.radius_m / self.reference_radius_m


def exact(c, p):
    """Independent Ampere integration, A/(mu0 I), grad in normalized coords."""
    r = np.linalg.norm(p, axis=-1)
    a = c.ratio
    u = np.where(
        r <= a,
        (np.log(1 / a) + (1 - r * r / a**2) / 2) / (2 * np.pi),
        -np.log(np.maximum(r, 1e-300)) / (2 * np.pi),
    )
    coeff = -1 / (2 * np.pi * np.maximum(r, a) ** 2)
    g = coeff[:, None] * p
    return u, g


def assemble(c):
    n = c.angular
    radial = np.r_[
        np.linspace(0, c.ratio, c.core_rings + 1)[1:],
        np.linspace(c.ratio, 1, c.outer_rings + 1)[1:],
    ]
    t = 2 * np.pi * np.arange(n) / n
    p = np.vstack(
        (
            [0.0, 0.0],
            (radial[:, None, None] * np.stack((np.cos(t), np.sin(t)), axis=1)[None, :, :]).reshape(
                -1, 2
            ),
        )
    )
    ids = np.arange(1, len(p)).reshape(len(radial), n)
    j = np.arange(n)
    k = (j + 1) % n
    triangles = [np.column_stack((np.zeros(n, int), ids[0, j], ids[0, k]))]
    ring_cells = [np.zeros(n, int)]
    for i in range(1, len(radial)):
        triangles.extend(
            (
                np.column_stack((ids[i - 1, j], ids[i, j], ids[i, k])),
                np.column_stack((ids[i - 1, j], ids[i, k], ids[i - 1, k])),
            )
        )
        ring_cells.extend((np.full(n, i, int), np.full(n, i, int)))
    tri = np.concatenate(triangles)
    core = np.concatenate(ring_cells) < c.core_rings
    v = p[tri]
    m = np.concatenate((np.ones((*v.shape[:2], 1)), v), axis=-1)
    area = np.linalg.det(m) / 2
    grad = np.linalg.inv(m)[:, 1:, :].transpose(0, 2, 1)
    ke = area[:, None, None] * (grad @ grad.transpose(0, 2, 1))
    K = coo_matrix(
        (ke.ravel(), (np.repeat(tri, 3, axis=1).ravel(), np.tile(tri, (1, 3)).ravel())),
        shape=(len(p), len(p)),
    ).tocsr()
    source = core.astype(float) / (np.pi * c.ratio**2)
    f = np.bincount(tri.ravel(), weights=np.repeat(area * source / 3, 3), minlength=len(p))
    fix = ids[-1]
    return p, tri, core, area, grad, K, f, fix, ids


def solve(c):
    p, tri, core, area, grad, K, f, fix, ids = assemble(c)
    u = np.zeros(len(p))
    free = np.setdiff1d(np.arange(len(p)), fix)
    u[free] = spsolve(K[free][:, free], f[free])
    r = K @ u - f
    g = np.einsum("eij,ei->ej", grad, u[tri])
    return dict(
        points=p,
        triangles=tri,
        core=core,
        area=area,
        potential_normalized=u,
        gradient_normalized=g,
        load=f,
        reaction=r,
        boundary=fix,
        ring_nodes=ids,
    )


def circle_circulation(c, p, g, ids, ring):
    """Direct P1 interior-element trace on polygon edge, normalized by I."""
    n = c.angular
    a = p[ids[ring]]
    b = np.roll(a, -1, axis=0)
    edge = b - a
    measure_normal = np.column_stack((edge[:, 1], -edge[:, 0]))
    start = 0 if ring == 0 else n + (ring - 1) * 2 * n
    return float(-np.sum(g[start : start + n] * measure_normal))


def audit(c, r):
    p, tri, core, area, grad, K, f, fix, ids = assemble(c)
    for key, val in (
        ("points", p),
        ("triangles", tri),
        ("core", core),
        ("area", area),
        ("load", f),
        ("boundary", fix),
        ("ring_nodes", ids),
    ):
        if not np.array_equal(r[key], val):
            raise ValueError(f"Archived {key} differs from reconstructed source/mesh")
    u = r["potential_normalized"]
    if u.shape != (len(p),) or not np.all(np.isfinite(u)):
        raise ValueError("Invalid static scalar potential")
    react = K @ u - f
    g = np.einsum("eij,ei->ej", grad, u[tri])
    if not np.array_equal(react, r["reaction"]) or not np.array_equal(g, r["gradient_normalized"]):
        raise ValueError("Archived reaction/gradient inconsistent")
    free = np.setdiff1d(np.arange(len(p)), fix)
    load = float(f.sum())
    energy = float(np.sum(area * np.sum(g * g, axis=1)) / 2)
    work = float(u @ f / 2)
    # Continuous high-order quadrature within fitted triangles.
    z, w = np.polynomial.legendre.leggauss(5)
    z, w = (z + 1) / 2, w / 2
    a, b = np.meshgrid(z, z, indexing="ij")
    q = np.stack((1 - a - (1 - a) * b, a, (1 - a) * b), axis=-1).reshape(-1, 3)
    qw = (2 * w[:, None] * w[None, :] * (1 - a)).ravel()
    qp = np.einsum("qi,eij->eqj", q, p[tri])
    ue, ge = exact(c, qp.reshape(-1, 2))
    ue = ue.reshape(len(tri), -1)
    ge = ge.reshape(len(tri), -1, 2)
    wt = area[:, None] * qw
    err = float(np.sqrt(np.sum(wt * (u[tri] @ q.T - ue) ** 2) / np.sum(wt * ue**2)))
    grad_err = float(
        np.sqrt(
            np.sum(wt * np.sum((g[:, None, :] - ge) ** 2, axis=-1))
            / np.sum(wt * np.sum(ge**2, axis=-1))
        )
    )
    # Direct flux trace, not discrete reaction; polygon chord error explicit.
    core_circ = circle_circulation(c, p, g, ids, c.core_rings - 1)
    outer_circ = circle_circulation(c, p, g, ids, len(ids) - 1)
    return {
        "weak_relative": float(np.linalg.norm(react[free]) / load),
        "gauge_max": float(np.max(abs(u[fix]))),
        "global_ampere_reaction_relative": float(abs(react[fix].sum() + load) / load),
        "energy_relative": abs(energy - work) / max(energy, work, 1e-30),
        "polygon_current_relative": abs(load - 1),
        "polygon_area_relative": float(abs(area.sum() - np.pi) / np.pi),
        "continuous_l2": err,
        "continuous_h1": grad_err,
        "core_circulation_relative": abs(core_circ - load) / load,
        "outer_circulation_relative": abs(outer_circ - load) / load,
        "mesh_current_a": load * c.current_a,
        "core_direct_circulation_a": core_circ * c.current_a,
        "outer_direct_circulation_a": outer_circ * c.current_a,
        "peak_potential_wb_m": float(u.max() * MU0 * c.current_a),
        "normalized_weak_energy": energy,
    }
