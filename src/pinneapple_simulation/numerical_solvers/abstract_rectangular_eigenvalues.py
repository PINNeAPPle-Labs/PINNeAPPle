"""Pure dimensionless rectangular Dirichlet Laplacian eigenproblem.

Numerical P1 generalized eigensystem and analytic sine-products. No physical
frequency conversion, fields/equipment, sources, propagation or applications.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh


@dataclass(frozen=True)
class RectEigenConfig:
    width: float = 1.0
    height: float = 1.0
    height_scale: float = 1.0
    nx: int = 24
    ny: int = 24

    @property
    def actual_height(self):
        return self.height * self.height_scale

    def validate(self):
        if (
            not np.isfinite([self.width, self.height, self.height_scale]).all()
            or min(self.width, self.height, self.height_scale) <= 0
            or not 0.75 <= self.actual_height / self.width <= 1.35
            or self.nx < 6
            or self.ny < 6
        ):
            raise ValueError("Unsupported abstract rectangular eigenproblem")


def mesh(c):
    c.validate()
    x = np.linspace(0, c.width, c.nx + 1)
    y = np.linspace(0, c.actual_height, c.ny + 1)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    pts = np.column_stack((xx.ravel(), yy.ravel()))
    ids = np.arange(len(pts)).reshape(c.nx + 1, c.ny + 1)
    tri = []
    for i in range(c.nx):
        for j in range(c.ny):
            a, b, d, e = ids[i, j], ids[i + 1, j], ids[i, j + 1], ids[i + 1, j + 1]
            if (i + j) % 2 == 0:
                tri.extend(((a, b, e), (a, e, d)))
            else:
                tri.extend(((a, b, d), (b, e, d)))
    boundary = (xx == 0) | (xx == c.width) | (yy == 0) | (yy == c.actual_height)
    return dict(points=pts, triangles=np.array(tri, int), boundary=boundary.ravel())


def assemble(c, g):
    pts = g["points"]
    tri = g["triangles"]
    v = pts[tri]
    x, y = v[..., 0], v[..., 1]
    area = 0.5 * (
        (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    )
    if np.any(area <= 0):
        raise ValueError("Invalid dimensionless triangle")
    grad = np.stack(
        (
            np.roll(y, -1, axis=1) - np.roll(y, 1, axis=1),
            np.roll(x, 1, axis=1) - np.roll(x, -1, axis=1),
        ),
        axis=-1,
    ) / (2 * area[:, None, None])
    stiffness = area[:, None, None] * np.einsum("eia,eja->eij", grad, grad)
    mass = area[:, None, None] * (np.ones((3, 3)) + np.eye(3))[None] / 12
    row = np.repeat(tri, 3, axis=1).ravel()
    col = np.tile(tri, (1, 3)).ravel()
    shape = (len(pts), len(pts))
    K = coo_matrix((stiffness.ravel(), (row, col)), shape=shape).tocsr()
    M = coo_matrix((mass.ravel(), (row, col)), shape=shape).tocsr()
    return K, M, area


def analytical(c, count=6):
    c.validate()
    seq = sorted(
        (np.pi**2 * ((i / c.width) ** 2 + (j / c.actual_height) ** 2), i, j)
        for i in range(1, 10)
        for j in range(1, 10)
    )
    return np.array([a[0] for a in seq[:count]]), np.array([a[1:] for a in seq[:count]], int)


def sine_modes(c, points, indices):
    return (
        2
        / np.sqrt(c.width * c.actual_height)
        * np.sin(np.pi * points[:, 0, None] * indices[None, :, 0] / c.width)
        * np.sin(np.pi * points[:, 1, None] * indices[None, :, 1] / c.actual_height)
    )


def queries(c):
    x, y = np.meshgrid(
        np.linspace(0, c.width, 29), np.linspace(0, c.actual_height, 29), indexing="ij"
    )
    return np.column_stack((x.ravel(), y.ravel()))


def evaluate(c, g, fields, q):
    # Exact piecewise P1 interpolation at declared query points.
    x = np.clip(q[:, 0] / c.width * c.nx, 0, c.nx)
    y = np.clip(q[:, 1] / c.actual_height * c.ny, 0, c.ny)
    i = np.minimum(np.floor(x).astype(int), c.nx - 1)
    j = np.minimum(np.floor(y).astype(int), c.ny - 1)
    u = x - i
    v = y - j
    a = i * (c.ny + 1) + j
    b = a + c.ny + 1
    d = a + 1
    e = b + 1
    # Alternating cell diagonals. Weights in physical affine triangles.
    even = (i + j) % 2 == 0
    one = even & (v <= u)
    two = even & ~one
    three = ~even & (u + v <= 1)
    four = ~even & ~three
    result = np.empty((len(q), fields.shape[1]))
    for mask, ind, w in (
        (one, (a, b, e), (1 - u, u - v, v)),
        (two, (a, e, d), (1 - v, u, v - u)),
        (three, (a, b, d), (1 - u - v, u, v)),
        (four, (b, e, d), (1 - v, u + v - 1, 1 - u)),
    ):
        result[mask] = sum(fields[z[mask]] * ww[mask, None] for z, ww in zip(ind, w, strict=True))
    return result


def solve(c):
    g = mesh(c)
    K, M, _ = assemble(c, g)
    free = ~g["boundary"]
    k = K[free][:, free]
    m = M[free][:, free]
    # Deterministic starting vector, independent of exact eigenfunctions.
    v0 = np.sin(np.arange(free.sum()) * 0.731) + 1.2
    val, vec = eigsh(k, k=6, M=m, sigma=0.0, which="LM", v0=v0, tol=1e-11)
    idx = np.argsort(val)
    val = val[idx]
    vec = vec[:, idx]
    u = np.zeros((len(free), len(val)))
    u[free] = vec
    # Fundamental sign fixed by positive integral, no analytical field used.
    if np.sum(M @ u[:, 0]) < 0:
        u[:, 0] *= -1
    # Other individual basis signs fixed deterministically; pair density
    # is basis invariant and not sensitive to a degenerate rotation.
    for j in range(1, u.shape[1]):
        if u[np.argmax(abs(u[:, j])), j] < 0:
            u[:, j] *= -1
    q = queries(c)
    uq = evaluate(c, g, u, q)
    exact, indices = analytical(c)
    ref = sine_modes(c, q, indices)
    return {
        **g,
        "eigenvalues": val,
        "eigenvectors": u,
        "query": q,
        "query_eigenvectors": uq,
        "exact_eigenvalues": exact,
        "exact_indices": indices,
        "query_exact_modes": ref,
    }


def audit(c, r):
    g = mesh(c)
    K, M, area = assemble(c, g)
    for key, value in g.items():
        if not np.array_equal(r[key], value):
            raise ValueError(f"Abstract mesh mismatch: {key}")
    u = r["eigenvectors"]
    val = r["eigenvalues"]
    q = queries(c)
    exact, indices = analytical(c)
    if (
        u.shape != (len(g["points"]), 6)
        or val.shape != (6,)
        or not np.isfinite(u).all()
        or not np.isfinite(val).all()
        or np.any(val <= 0)
        or np.any(np.diff(val) < 0)
        or np.any(u[g["boundary"]])
        or not np.array_equal(q, r["query"])
        or not np.array_equal(exact, r["exact_eigenvalues"])
        or not np.array_equal(indices, r["exact_indices"])
    ):
        raise ValueError("Invalid abstract eigenpair archive")
    uq = evaluate(c, g, u, q)
    ref = sine_modes(c, q, indices)
    if not np.allclose(uq, r["query_eigenvectors"], rtol=1e-12, atol=1e-12) or not np.allclose(
        ref, r["query_exact_modes"], rtol=1e-12, atol=1e-12
    ):
        raise ValueError("Abstract field archive mismatch")
    Mu = M @ u
    Ku = K @ u
    free = ~g["boundary"]
    residual = np.linalg.norm((Ku - Mu * val)[free], axis=0) / np.maximum(
        np.linalg.norm(Ku[free], axis=0), 1e-30
    )
    gram = u.T @ Mu
    # Independently evaluate sine products at 3-point triangle quadrature.
    bary = (np.ones((3, 3)) + 3 * np.eye(3)) / 6
    tri = g["triangles"]
    qp = np.einsum("qi,eia->eqa", bary, g["points"][tri]).reshape(-1, 2)
    up = np.einsum("qi,eim->eqm", bary, u[tri]).reshape(-1, 6)
    ex = sine_modes(c, qp, indices)
    w = np.repeat(area / 3, 3)
    fund = np.sqrt(np.sum(w * (up[:, 0] - ex[:, 0]) ** 2) / np.sum(w * ex[:, 0] ** 2))
    density = up[:, 1] ** 2 + up[:, 2] ** 2
    den_exact = ex[:, 1] ** 2 + ex[:, 2] ** 2
    pair = np.sqrt(np.sum(w * (density - den_exact) ** 2) / np.sum(w * den_exact**2))
    # Pair subspace comparison with independent analytic nodal basis in the
    # discrete mass metric; principal angles are rotation invariant.
    v = sine_modes(c, g["points"], indices[1:3])
    mgram = v.T @ (M @ v)
    ev, evec = np.linalg.eigh(mgram)
    v = v @ evec @ np.diag(ev**-0.5) @ evec.T
    cs = np.linalg.svd(u[:, 1:3].T @ (M @ v), compute_uv=False)
    sin_angle = np.sqrt(max(0.0, 1 - min(1.0, float(cs.min())) ** 2))
    ray = np.diag(u.T @ Ku) / np.diag(gram)
    return {
        "equation_relative": float(residual.max()),
        "mass_orthogonality_max": float(np.max(abs(gram - np.eye(6)))),
        "rayleigh_relative": float(np.max(abs(ray - val) / val)),
        "mesh_area_relative": float(
            abs(area.sum() - c.width * c.actual_height) / (c.width * c.actual_height)
        ),
        "eigenvalue_max_relative": float(np.max(abs(val - exact) / exact)),
        "eigenvalue_first_relative": float(abs(val[0] - exact[0]) / exact[0]),
        "fundamental_continuous_l2": float(fund),
        "pair_density_continuous_l2": float(pair),
        "pair_principal_sin_angle": float(sin_angle),
        "pair_gap_relative": float((val[2] - val[1]) / val[1]),
        "fundamental_sign_violation": float(max(0.0, -np.min(u[:, 0]))),
        "nodes": len(g["points"]),
        "triangles": len(tri),
    }


def independent_separable_fd(c):
    """Independent second-order fixed-end finite difference eigenvalues."""
    hx = c.width / c.nx
    hy = c.actual_height / c.ny
    seq = sorted(
        4 * np.sin(np.pi * i / (2 * c.nx)) ** 2 / hx**2
        + 4 * np.sin(np.pi * j / (2 * c.ny)) ** 2 / hy**2
        for i in range(1, c.nx)
        for j in range(1, c.ny)
    )
    return np.array(seq[:6])
