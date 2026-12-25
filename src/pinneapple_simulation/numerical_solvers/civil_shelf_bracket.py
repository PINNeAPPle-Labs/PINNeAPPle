"""Ordinary civilian static L-shaped shelf support, native 3D hexahedral FEA.

Conforming rectangular block mesh with true nonconvex L geometry. Small-strain
isotropic linear elasticity, fixed mounting face, uniformly distributed
downward traction on free arm end. Uses coupon's verified Q1 B and constitutive
operators; independent loading and reaction moment, energy and affine patch
test on same geometry. Illustrative structural mechanics, not design certification.
"""

from dataclasses import dataclass
from itertools import product
from types import SimpleNamespace

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from pinneapple_simulation.numerical_solvers.civil_static_elasticity_coupon import (
    constitutive,
    shape_b,
)


@dataclass(frozen=True)
class BracketConfig:
    span_m: float = 0.42
    mount_m: float = 0.10
    arm_m: float = 0.08
    upright_m: float = 0.25
    depth_m: float = 0.12
    E: float = 70e9
    nu: float = 0.28
    traction_pa: float = 4e5
    n: int = 4

    def __post_init__(self):
        if not (
            0.25 <= self.span_m <= 0.65
            and 0.06 <= self.mount_m <= 0.15
            and 0.06 <= self.arm_m <= 0.12
            and 0.15 <= self.upright_m <= 0.4
            and 0.08 <= self.depth_m <= 0.2
            and 20e9 <= self.E <= 220e9
            and 0 <= self.nu <= 0.4
            and 0 <= self.traction_pa <= 1.2e6
            and isinstance(self.n, int)
            and 2 <= self.n <= 10
        ):
            raise ValueError("Outside illustrative civilian bracket scope")


# Natural tensor-product ordering from the verified coupon element.
OFFSETS = np.array(list(product((0, 1), repeat=3)))
SIDES = (
    (0, -1, (0, 1, 3, 2)),
    (0, 1, (4, 6, 7, 5)),
    (1, -1, (0, 4, 5, 1)),
    (1, 1, (2, 3, 7, 6)),
    (2, -1, (0, 2, 6, 4)),
    (2, 1, (1, 5, 7, 3)),
)


def mesh(c):
    n = c.n
    x = np.r_[np.linspace(0, c.mount_m, n + 1), c.mount_m + np.linspace(0, c.span_m, n + 1)[1:]]
    y = np.linspace(-c.depth_m / 2, c.depth_m / 2, n + 1)
    z = np.r_[np.linspace(0, c.arm_m, n + 1), c.arm_m + np.linspace(0, c.upright_m, n + 1)[1:]]
    points = np.stack(np.meshgrid(x, y, z, indexing="ij"), axis=-1).reshape(-1, 3)
    ids = np.arange(len(points)).reshape((2 * n + 1, n + 1, 2 * n + 1))
    active = {(i, j, k) for i, j, k in np.ndindex((2 * n, n, 2 * n)) if i < n or k < n}
    cells = []
    groups = []
    surface = []
    tags = []
    for a in sorted(active):
        i, j, k = a
        v = ids[tuple((np.array(a) + OFFSETS).T)]
        cells.append(v)
        groups.append((i >= n) * 2 + (k >= n))
        for axis, sign, face in SIDES:
            other = list(a)
            other[axis] += sign
            if tuple(other) in active:
                continue
            surface.append(v[list(face)])
            tags.append(
                1
                if axis == 0 and sign == -1 and i == 0
                else 2
                if axis == 0 and sign == 1 and i == 2 * n - 1
                else 0
            )
    cells = np.array(cells)
    surface = np.array(surface)
    used = np.unique(cells)
    remap = np.full(len(points), -1, int)
    remap[used] = np.arange(len(used))
    points = points[used]
    cells = remap[cells]
    surface = remap[surface]
    return points, cells, np.array(groups), surface, np.array(tags)


def assemble(c):
    p, cells, g, faces, tags = mesh(c)
    D = constitutive(c)
    Bs = np.empty((len(cells), 8, 6, 24))
    det = np.empty(len(cells))
    ke = np.empty((len(cells), 24, 24))
    for group in np.unique(g):
        ix = np.where(g == group)[0]
        h = [
            (c.span_m if group == 2 else c.mount_m) / c.n,
            c.depth_m / c.n,
            (c.upright_m if group == 1 else c.arm_m) / c.n,
        ]
        geom = SimpleNamespace(width=h[0], depth=h[1], length=h[2], nx=1, ny=1, nz=1)
        B = np.array(
            [shape_b(geom, v) for v in product((-1 / np.sqrt(3), 1 / np.sqrt(3)), repeat=3)]
        )
        jac = np.prod(h) / 8
        Bs[ix] = B
        det[ix] = jac
        ke[ix] = sum(b.T @ D @ b * jac for b in B)
    dofs = (3 * cells[:, :, None] + np.arange(3)).reshape(len(cells), 24)
    K = coo_matrix(
        (ke.ravel(), (np.repeat(dofs, 24, axis=1).ravel(), np.tile(dofs, (1, 24)).ravel())),
        shape=(3 * len(p), 3 * len(p)),
    ).tocsr()
    f = np.zeros(3 * len(p))
    loaded = faces[tags == 2]
    for face in loaded:
        # Actual consistent uniform traction quadrilateral contribution.
        area = np.linalg.norm(np.cross(p[face[1]] - p[face[0]], p[face[3]] - p[face[0]]))
        f[3 * face + 2] -= c.traction_pa * area / 4
    fixed = (3 * np.unique(faces[tags == 1])[:, None] + np.arange(3)).ravel()
    return p, cells, g, faces, tags, K, f, fixed, dofs, Bs, det, D


def solve(c):
    p, cells, g, faces, tags, K, f, fixed, dofs, Bs, det, D = assemble(c)
    free = np.setdiff1d(np.arange(len(f)), fixed)
    u = np.zeros_like(f)
    u[free] = spsolve(K[free][:, free], f[free])
    if not np.all(np.isfinite(u)):
        raise ValueError("Nonfinite bracket solve")
    strain = np.einsum("egij,ej->egi", Bs, u[dofs])
    stress = strain @ D.T
    return dict(
        points=p,
        cells=cells,
        element_group=g,
        boundary_faces=faces,
        boundary_tags=tags,
        displacement=u.reshape(-1, 3),
        strain=strain,
        stress=stress,
        applied_force=f.reshape(-1, 3),
        reaction=(K @ u - f).reshape(-1, 3),
        fixed_dofs=fixed,
        gauss_det=det,
    )


def diagnostics(c, u):
    p, cells, g, faces, tags, K, f, fixed, dofs, Bs, det, D = assemble(c)
    u = np.asarray(u)
    if u.shape != (len(p), 3) or not np.all(np.isfinite(u)):
        raise ValueError("Full finite nodal displacement required")
    flat = u.ravel()
    reaction = K @ flat - f
    free = np.setdiff1d(np.arange(len(f)), fixed)
    strain = np.einsum("egij,ej->egi", Bs, flat[dofs])
    # Independent isotropic constitutive energy from Lamé constants.
    mu = c.E / (2 * (1 + c.nu))
    lam = c.E * c.nu / ((1 + c.nu) * (1 - 2 * c.nu))
    trace = strain[:, :, :3].sum(axis=2)
    energy = float(
        np.sum(
            (
                0.5 * lam * trace**2
                + mu
                * (
                    np.sum(strain[:, :, :3] ** 2, axis=2)
                    + 0.5 * np.sum(strain[:, :, 3:] ** 2, axis=2)
                )
            )
            * det[:, None]
        )
    )
    work = float(0.5 * flat @ f)
    support = np.zeros_like(f)
    support[fixed] = reaction[fixed]
    total = (support + f).reshape(-1, 3)
    expected = c.traction_pa * c.arm_m * c.depth_m
    scale = max(expected, 1.0)
    F = f.reshape(-1, 3)
    L = c.mount_m + c.span_m
    exact_f = np.array([0.0, 0.0, -expected])
    exact_m = np.array([0.0, L * expected, 0.0])
    tip = float(-u[np.unique(faces[tags == 2]), 2].mean())
    vol = float(8 * np.sum(det))
    exact_vol = (L * c.arm_m + c.mount_m * c.upright_m) * c.depth_m
    stress = strain @ D.T
    normal = stress[:, :, :3]
    shear = stress[:, :, 3:]
    vm = np.sqrt(
        0.5
        * (
            (normal[:, :, 0] - normal[:, :, 1]) ** 2
            + (normal[:, :, 1] - normal[:, :, 2]) ** 2
            + (normal[:, :, 2] - normal[:, :, 0]) ** 2
        )
        + 3 * np.sum(shear**2, axis=2)
    )
    return {
        "free_residual_relative": float(np.linalg.norm(reaction[free]) / scale),
        "force_relative": float(np.linalg.norm(total.sum(axis=0)) / scale),
        "moment_relative": float(np.linalg.norm(np.cross(p, total).sum(axis=0)) / (scale * L)),
        "applied_force_relative": float(np.linalg.norm(F.sum(axis=0) - exact_f) / scale),
        "applied_moment_relative": float(
            np.linalg.norm(np.cross(p, F).sum(axis=0) - exact_m) / (scale * L)
        ),
        "volume_relative": abs(vol - exact_vol) / exact_vol,
        "fixed_relative": float(np.max(abs(flat[fixed])) / max(np.max(abs(flat)), 1e-12)),
        "energy_relative": abs(energy - work) / max(abs(energy), abs(work), 1e-12),
        "constitutive_energy_j": energy,
        "work_j": work,
        "mean_tip_displacement_m": tip,
        "max_displacement_m": float(np.max(np.linalg.norm(u, axis=1))),
        "peak_gauss_vm_pa": float(np.max(vm)),
        "material_volume_m3": vol,
        "force_n": expected,
    }


def audit(c, r):
    p, cells, g, faces, tags, K, f, fixed, dofs, Bs, det, D = assemble(c)
    for key, expected in (
        ("points", p),
        ("cells", cells),
        ("element_group", g),
        ("boundary_faces", faces),
        ("boundary_tags", tags),
        ("fixed_dofs", fixed),
        ("gauss_det", det),
        ("applied_force", f.reshape(-1, 3)),
    ):
        if not np.array_equal(r[key], expected):
            raise ValueError(f"Archived {key} mismatch")
    u = r["displacement"]
    flat = u.ravel()
    strain = np.einsum("egij,ej->egi", Bs, flat[dofs])
    mu = c.E / (2 * (1 + c.nu))
    lam = c.E * c.nu / ((1 + c.nu) * (1 - 2 * c.nu))
    stress = np.empty_like(strain)
    stress[:, :, :3] = 2 * mu * strain[:, :, :3] + lam * strain[:, :, :3].sum(axis=2)[:, :, None]
    stress[:, :, 3:] = mu * strain[:, :, 3:]
    for k, expected in (
        ("strain", strain),
        ("stress", stress),
        ("reaction", (K @ flat - f).reshape(-1, 3)),
    ):
        if not np.allclose(r[k], expected, rtol=1e-10, atol=1e-14 if k == "strain" else 1e-7):
            raise ValueError(f"Archived {k} mismatch")
    return diagnostics(c, u)


def affine_patch_test(c):
    """Independent manufactured affine displacement Dirichlet patch on L mesh.

    Constant strain implies divergence of stress zero, including at the
    nonconvex shelf corner; solve interior DOFs, not prescribed labels.
    """
    p, cells, g, faces, tags, K, f, fixed, dofs, Bs, det, D = assemble(c)
    A = np.array([[1.1e-4, 3e-5, 0.0], [-2e-5, -0.7e-4, 2e-5], [2e-5, 1e-5, 0.5e-4]])
    expected = (p @ A.T).ravel()
    boundary = (3 * np.unique(faces)[:, None] + np.arange(3)).ravel()
    interior = np.setdiff1d(np.arange(len(expected)), boundary)
    if not len(interior):
        raise ValueError("Manufactured test lacks interior nodes")
    u = np.zeros_like(expected)
    u[boundary] = expected[boundary]
    u[interior] = spsolve(K[interior][:, interior], -(K[interior][:, boundary] @ u[boundary]))
    strain = np.einsum("egij,ej->egi", Bs, u[dofs])
    exact = np.array(
        [A[0, 0], A[1, 1], A[2, 2], A[0, 1] + A[1, 0], A[1, 2] + A[2, 1], A[0, 2] + A[2, 0]]
    )
    return {
        "displacement_relative": float(np.linalg.norm(u - expected) / np.linalg.norm(expected)),
        "max_strain_absolute": float(np.max(abs(strain - exact))),
        "interior_nodes": len(interior) // 3,
    }
