"""Civil rectangular plane-strain specimen with a circular section opening.

Native full-integration mapped Q4 FEA for small-strain isotropic elasticity.
Per-unit out-of-plane thickness, eps_zz=0 and nonzero sigma_zz. Left mount
fixed, right uniform horizontal traction, remaining edges traction-free.
No actual structural certification, cracking or failure prediction.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class PlaneStrainConfig:
    width_m: float = 0.8
    height_m: float = 0.4
    radius_m: float = 0.08
    E: float = 70e9
    nu: float = 0.29
    traction_pa: float = 1e6
    n: int = 8

    def __post_init__(self):
        if not (
            0.5 <= self.width_m <= 1.2
            and 0.3 <= self.height_m <= 0.7
            and 0.04 <= self.radius_m <= 0.15
            and self.radius_m < 0.4 * min(self.width_m, self.height_m)
            and 20e9 <= self.E <= 220e9
            and 0 <= self.nu <= 0.4
            and 0 <= self.traction_pa <= 2e6
            and isinstance(self.n, int)
            and 4 <= self.n <= 32
        ):
            raise ValueError("Outside ordinary civil plane-strain specimen scope")


def mesh(c):
    n = c.n
    w = c.width_m / 2
    h = c.height_m / 2
    corners = np.array([[-w, -h], [w, -h], [w, h], [-w, h]])
    t = np.arange(n) / n
    outer = np.vstack(
        [corners[i] + t[:, None] * (corners[(i + 1) % 4] - corners[i]) for i in range(4)]
    )
    inner = outer / np.linalg.norm(outer, axis=1)[:, None] * c.radius_m
    radial = np.linspace(0, 1, n + 1) ** 1.35
    p = inner[None, :, :] + radial[:, None, None] * (outer - inner)[None, :, :]
    ids = np.arange(p.shape[0] * p.shape[1]).reshape(n + 1, 4 * n)
    cells = np.array(
        [
            [ids[i, j], ids[i + 1, j], ids[i + 1, (j + 1) % (4 * n)], ids[i, (j + 1) % (4 * n)]]
            for i in range(n)
            for j in range(4 * n)
        ]
    )
    # Inner clockwise, outer counterclockwise; tag 1 fixed x=-W/2,
    # tag 2 loaded x=+W/2, 3 hole, 0 free external.
    edges = []
    tags = []
    for j in range(4 * n):
        k = (j + 1) % (4 * n)
        edges.extend(([ids[0, k], ids[0, j]], [ids[-1, j], ids[-1, k]]))
        tags.extend((3, 2 if n <= j < 2 * n else 1 if 3 * n <= j < 4 * n else 0))
    return p.reshape(-1, 2), cells, np.array(edges), np.array(tags)


def material(c):
    mu = c.E / (2 * (1 + c.nu))
    lam = c.E * c.nu / ((1 + c.nu) * (1 - 2 * c.nu))
    D = np.array([[lam + 2 * mu, lam, 0], [lam, lam + 2 * mu, 0], [0, 0, mu]])
    return D, lam, mu


def q4_operators(p, cells, D, thickness=1.0):
    """Shared full-integration mapped Q4 operator; det is geometric area."""
    xyz = p[cells]
    signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    bs = []
    dets = []
    for xi in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
        for eta in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
            der = (
                np.column_stack(
                    (signs[:, 0] * (1 + signs[:, 1] * eta), signs[:, 1] * (1 + signs[:, 0] * xi))
                )
                / 4
            )
            J = np.einsum("ia,eib->eab", der, xyz)
            det = np.linalg.det(J)
            if np.min(det) <= 0:
                raise ValueError("Inverted mapped quadrilateral")
            grad = np.einsum("ia,eab->eib", der, np.linalg.inv(J).transpose(0, 2, 1))
            B = np.zeros((len(cells), 3, 8))
            B[:, 0, 0::2] = grad[:, :, 0]
            B[:, 1, 1::2] = grad[:, :, 1]
            B[:, 2, 0::2] = grad[:, :, 1]
            B[:, 2, 1::2] = grad[:, :, 0]
            bs.append(B)
            dets.append(det)
    Bs = np.stack(bs, axis=1)
    det = np.stack(dets, axis=1)
    ke = np.einsum("egia,ij,egjb,eg->eab", Bs, D, Bs, det * thickness)
    dofs = (2 * cells[:, :, None] + np.arange(2)).reshape(len(cells), 8)
    K = coo_matrix(
        (ke.ravel(), (np.repeat(dofs, 8, axis=1).ravel(), np.tile(dofs, (1, 8)).ravel())),
        shape=(2 * len(p), 2 * len(p)),
    ).tocsr()
    return K, dofs, Bs, det


def assemble(c):
    p, cells, edges, tags = mesh(c)
    D, lam, mu = material(c)
    K, dofs, Bs, det = q4_operators(p, cells, D)
    f = np.zeros(2 * len(p))
    loaded = edges[tags == 2]
    for edge in loaded:
        length = np.linalg.norm(p[edge[1]] - p[edge[0]])
        f[2 * edge] += c.traction_pa * length / 2
    fixed = (2 * np.unique(edges[tags == 1])[:, None] + np.arange(2)).ravel()
    return p, cells, edges, tags, K, f, fixed, dofs, Bs, det, D


def stress_plane_strain(c, strain):
    _, lam, mu = material(c)
    tr = strain[:, :, :2].sum(axis=2)
    # sigma_xx,sigma_yy,sigma_zz,tau_xy, not a plane-stress approximation.
    return np.stack(
        (
            2 * mu * strain[:, :, 0] + lam * tr,
            2 * mu * strain[:, :, 1] + lam * tr,
            lam * tr,
            mu * strain[:, :, 2],
        ),
        axis=2,
    )


def solve(c):
    p, cells, edges, tags, K, f, fixed, dofs, Bs, det, D = assemble(c)
    free = np.setdiff1d(np.arange(len(f)), fixed)
    u = np.zeros_like(f)
    u[free] = spsolve(K[free][:, free], f[free])
    if not np.all(np.isfinite(u)):
        raise ValueError("Nonfinite plane-strain solve")
    strain = np.einsum("egij,ej->egi", Bs, u[dofs])
    stress = stress_plane_strain(c, strain)
    return dict(
        points=p,
        cells=cells,
        boundary_edges=edges,
        boundary_tags=tags,
        displacement=u.reshape(-1, 2),
        strain=strain,
        stress=stress,
        applied_force=f.reshape(-1, 2),
        reaction=(K @ u - f).reshape(-1, 2),
        fixed_dofs=fixed,
        gauss_det=det,
    )


def moment(p, f):
    return float(np.sum(p[:, 0] * f[:, 1] - p[:, 1] * f[:, 0]))


def diagnostics(c, u):
    p, cells, edges, tags, K, f, fixed, dofs, Bs, det, D = assemble(c)
    u = np.asarray(u)
    if u.shape != (len(p), 2) or not np.all(np.isfinite(u)):
        raise ValueError("Complete finite plane-strain displacement required")
    flat = u.ravel()
    R = K @ flat - f
    free = np.setdiff1d(np.arange(len(f)), fixed)
    strain = np.einsum("egij,ej->egi", Bs, flat[dofs])
    _, lam, mu = material(c)
    tr = strain[:, :, :2].sum(axis=2)
    energy = float(
        np.sum(
            (
                0.5 * lam * tr**2
                + mu * (strain[:, :, 0] ** 2 + strain[:, :, 1] ** 2 + 0.5 * strain[:, :, 2] ** 2)
            )
            * det
        )
    )
    work = float(0.5 * flat @ f)
    support = np.zeros_like(f)
    support[fixed] = R[fixed]
    F = f.reshape(-1, 2)
    total = (support + f).reshape(-1, 2)
    scale = max(c.traction_pa * c.height_m, 1.0)
    expected = np.array([c.traction_pa * c.height_m, 0.0])
    # Load moment about the geometric center is exactly zero by symmetry.
    sigma = stress_plane_strain(c, strain)
    a, b, z, t = np.moveaxis(sigma, 2, 0)
    vm = np.sqrt(0.5 * ((a - b) ** 2 + (b - z) ** 2 + (z - a) ** 2) + 3 * t * t)
    # Exact polygon hole area independently calculated from inner edges.
    inner = p[edges[tags == 3]]
    hole = 0.5 * abs(np.sum(inner[:, 0, 0] * inner[:, 1, 1] - inner[:, 0, 1] * inner[:, 1, 0]))
    area = float(det.sum())
    polygon_area = c.width_m * c.height_m - hole
    circle_area = c.width_m * c.height_m - np.pi * c.radius_m**2
    right = edges[tags == 2]
    length = np.linalg.norm(p[right[:, 1]] - p[right[:, 0]], axis=1)
    mean_right = float(np.dot(length, u[right, 0].mean(axis=1)) / length.sum())
    return {
        "free_residual_relative": float(np.linalg.norm(R[free]) / scale),
        "force_relative": float(np.linalg.norm(total.sum(axis=0)) / scale),
        "moment_relative": abs(moment(p, total)) / (scale * c.width_m),
        "applied_force_relative": float(np.linalg.norm(F.sum(axis=0) - expected) / scale),
        "applied_moment_relative": abs(moment(p, F)) / (scale * c.width_m),
        "fixed_relative": float(np.max(abs(flat[fixed])) / max(np.max(abs(flat)), 1e-12)),
        "energy_relative": abs(energy - work) / max(abs(energy), abs(work), 1e-12),
        "polygon_area_relative": abs(area - polygon_area) / polygon_area,
        "circle_area_relative": abs(area - circle_area) / circle_area,
        "constitutive_energy_j_per_m": energy,
        "work_j_per_m": work,
        "mean_right_displacement_m": mean_right,
        "maximum_displacement_m": float(np.max(np.linalg.norm(u, axis=1))),
        "peak_gauss_vm_pa": float(np.max(vm)),
        "peak_abs_sigma_zz_pa": float(np.max(abs(z))),
        "area_m2": area,
        "force_n_per_m": float(expected[0]),
    }


def audit(c, r):
    p, cells, edges, tags, K, f, fixed, dofs, Bs, det, D = assemble(c)
    for k, v in (
        ("points", p),
        ("cells", cells),
        ("boundary_edges", edges),
        ("boundary_tags", tags),
        ("fixed_dofs", fixed),
        ("gauss_det", det),
        ("applied_force", f.reshape(-1, 2)),
    ):
        if not np.array_equal(r[k], v):
            raise ValueError(f"Archived {k} mismatch")
    u = r["displacement"]
    flat = u.ravel()
    strain = np.einsum("egij,ej->egi", Bs, flat[dofs])
    # Independent matrix plane-strain in-plane constitutive + sigma_zz.
    stress3 = strain @ D.T
    _, lam, _ = material(c)
    stress = np.stack(
        (
            stress3[:, :, 0],
            stress3[:, :, 1],
            lam * (strain[:, :, 0] + strain[:, :, 1]),
            stress3[:, :, 2],
        ),
        axis=2,
    )
    for k, v in (
        ("strain", strain),
        ("stress", stress),
        ("reaction", (K @ flat - f).reshape(-1, 2)),
    ):
        if not np.allclose(r[k], v, rtol=1e-10, atol=1e-14 if k == "strain" else 1e-7):
            raise ValueError(f"Archived {k} mismatch")
    return diagnostics(c, u)


def affine_patch_test(c):
    """Independent constant-strain manufactured solution on the same hole mesh."""
    p, cells, edges, tags, K, f, fixed, dofs, Bs, det, D = assemble(c)
    A = np.array([[1.3e-4, 4e-5], [-2e-5, -0.7e-4]])
    expected = (p @ A.T).ravel()
    boundary = (2 * np.unique(edges)[:, None] + np.arange(2)).ravel()
    free = np.setdiff1d(np.arange(len(expected)), boundary)
    if not len(free):
        raise ValueError("Manufactured test requires interior nodes")
    u = np.zeros_like(expected)
    u[boundary] = expected[boundary]
    u[free] = spsolve(K[free][:, free], -K[free][:, boundary] @ u[boundary])
    strain = np.einsum("egij,ej->egi", Bs, u[dofs])
    exact = np.array([A[0, 0], A[1, 1], A[0, 1] + A[1, 0]])
    sigma = stress_plane_strain(c, strain)
    expected_zz = c.E * c.nu / ((1 + c.nu) * (1 - 2 * c.nu)) * (A[0, 0] + A[1, 1])
    return {
        "displacement_relative": float(np.linalg.norm(u - expected) / np.linalg.norm(expected)),
        "strain_max_absolute": float(np.max(abs(strain - exact))),
        "sigma_zz_error_pa": float(np.max(abs(sigma[:, :, 2] - expected_zz))),
        "interior_nodes": len(free) // 2,
    }
