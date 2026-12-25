"""Visible-light educational dielectric microrod: near-field E_z scalar FEM.

Lossless nonmagnetic glass-like circular rod, fixed optical plane illumination.
Coordinates internally normalized by visible wavelength. No far-field metrics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.special import h1vp, hankel1, jv, jvp


@dataclass(frozen=True)
class VisibleGlassRod:
    wavelength_m: float = 550e-9
    radius_m: float = 175e-9
    refractive_index: float = 1.49
    outer_waves: float = 1.8
    theta_cells: int = 64
    inner_rings: int = 5
    outer_rings: int = 22
    boundary: str = "robin"

    def validate(self):
        if (
            not np.isfinite(
                [self.wavelength_m, self.radius_m, self.refractive_index, self.outer_waves]
            ).all()
            or not 450e-9 <= self.wavelength_m <= 700e-9
            or not 0.15 <= self.radius_m / self.wavelength_m <= 0.6
            or not 1 <= self.refractive_index <= 1.65
            or not 1.4 <= self.outer_waves <= 4.0
            or self.theta_cells < 24
            or self.inner_rings < 2
            or self.outer_rings < 8
            or self.boundary not in ("robin", "exact_dirichlet", "analytic_robin")
        ):
            raise ValueError("Only visible-light glass microrod educational scope")


def incident(points):
    return np.exp(2j * np.pi * points[:, 0])


def analytical(c, points, modes=24):
    """Independent regular/outgoing separation-of-variables transmission.

    Scalar axial E_z with equal permeability, continuous E_z and radial
    derivative across a lossless circular dielectric interface.
    """
    c.validate()
    p = np.asarray(points)
    r = np.linalg.norm(p, axis=1)
    theta = np.arctan2(p[:, 1], p[:, 0])
    a = c.radius_m / c.wavelength_m
    k = 2 * np.pi
    n = c.refractive_index
    if n == 1:
        return incident(p)
    inside = r <= a
    out = np.zeros(len(p), complex)
    out[~inside] = incident(p[~inside])
    for m in range(-modes, modes + 1):
        x = k * a
        aa, bb = np.linalg.solve(
            np.array([[hankel1(m, x), -jv(m, n * x)], [h1vp(m, x), -n * jvp(m, n * x)]], complex),
            -(1j**m) * np.array([jv(m, x), jvp(m, x)], complex),
        )
        phase = np.exp(1j * m * theta)
        out[inside] += bb * jv(m, n * k * r[inside]) * phase[inside]
        out[~inside] += aa * hankel1(m, k * r[~inside]) * phase[~inside]
    return out


def mesh(c):
    c.validate()
    a = c.radius_m / c.wavelength_m
    rings = np.r_[
        np.linspace(0, a, c.inner_rings + 1)[1:],
        np.linspace(a, c.outer_waves, c.outer_rings + 1)[1:],
    ]
    th = np.arange(c.theta_cells) * 2 * np.pi / c.theta_cells
    xx, yy = np.meshgrid(rings, th, indexing="ij")
    points = np.vstack(
        ([0.0, 0.0], np.column_stack(((xx * np.cos(yy)).ravel(), (xx * np.sin(yy)).ravel())))
    )
    nt = c.theta_cells
    tri = []
    region = []
    for j in range(nt):
        tri.append((0, 1 + j, 1 + (j + 1) % nt))
        region.append(1)
    for i in range(len(rings) - 1):
        lo = 1 + i * nt
        hi = lo + nt
        for j in range(nt):
            k = (j + 1) % nt
            tri.extend(((lo + j, hi + j, hi + k), (lo + j, hi + k, lo + k)))
            region.extend((int(i + 1 < c.inner_rings),) * 2)
    outer = 1 + (len(rings) - 1) * nt + np.arange(nt)
    interface = 1 + (c.inner_rings - 1) * nt + np.arange(nt)
    return dict(
        points_waves=points,
        triangles=np.array(tri, int),
        material_id=np.array(region, int),
        outer_edges=np.column_stack((outer, np.roll(outer, -1))),
        interface_nodes=interface,
    )


def boundary_trace(c, qp, normal, modes=24):
    """Differentiate the independent exterior optical series analytically."""
    beta = 2j * np.pi - 1 / (2 * c.outer_waves)
    shape = qp.shape[:-1]
    x = qp.reshape(-1, 2)
    nvec = np.broadcast_to(normal[:, None, :], qp.shape).reshape(-1, 2)
    rr = np.linalg.norm(x, axis=1)
    theta = np.arctan2(x[:, 1], x[:, 0])
    nr = np.sum(nvec * x / rr[:, None], axis=1)
    nt = np.sum(nvec * np.column_stack((-x[:, 1], x[:, 0])) / rr[:, None], axis=1)
    k = 2 * np.pi
    index = c.refractive_index
    a = c.radius_m / c.wavelength_m
    ans = np.zeros(len(x), complex)
    if index == 1:
        return ans.reshape(shape)
    for m in range(-modes, modes + 1):
        v = k * a
        aa, _ = np.linalg.solve(
            np.array(
                [[hankel1(m, v), -jv(m, index * v)], [h1vp(m, v), -index * jvp(m, index * v)]],
                complex,
            ),
            -(1j**m) * np.array([jv(m, v), jvp(m, v)], complex),
        )
        h = hankel1(m, k * rr)
        phase = np.exp(1j * m * theta)
        ans += aa * phase * (nr * k * h1vp(m, k * rr) + nt * 1j * m * h / rr - beta * h)
    return ans.reshape(shape)


def assemble(c, g):
    p = g["points_waves"]
    tri = g["triangles"]
    ve = p[tri]
    x = ve[..., 0]
    y = ve[..., 1]
    area = 0.5 * (
        (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    )
    if np.any(area <= 0):
        raise ValueError("Invalid oriented optical mesh")
    grad = np.stack(
        (
            np.roll(y, -1, axis=1) - np.roll(y, 1, axis=1),
            np.roll(x, 1, axis=1) - np.roll(x, -1, axis=1),
        ),
        axis=-1,
    ) / (2 * area[:, None, None])
    k = 2 * np.pi
    eps = np.where(g["material_id"] == 1, c.refractive_index**2, 1.0)
    mass = (
        np.broadcast_to((np.ones((3, 3)) + np.eye(3)) / 12, (len(tri), 3, 3)) * area[:, None, None]
    )
    local = (
        area[:, None, None] * np.einsum("eia,eja->eij", grad, grad)
        - k * k * eps[:, None, None] * mass
    )
    row = np.repeat(tri, 3, axis=1).ravel()
    col = np.tile(tri, (1, 3)).ravel()
    A = coo_matrix((local.ravel(), (row, col)), shape=(len(p), len(p))).astype(complex).tocsr()
    # Three-point barycentric quadrature of incident optical source.
    bary = (np.ones((3, 3)) + 3 * np.eye(3)) / 6
    qp = np.einsum("qi,eia->eqa", bary, ve)
    inc = np.exp(2j * np.pi * qp[..., 0])
    local_f = (k * k * (eps - 1) * area / 3)[:, None] * (inc @ bary)
    rhs = np.zeros(len(p), complex)
    np.add.at(rhs, tri.ravel(), local_f.ravel())
    e = g["outer_edges"]
    length = np.linalg.norm(p[e[:, 1]] - p[e[:, 0]], axis=1)
    bmass = length[:, None, None] * np.array([[2.0, 1.0], [1.0, 2.0]])[None] / 6
    B = coo_matrix(
        (bmass.ravel(), (np.repeat(e, 2, axis=1).ravel(), np.tile(e, (1, 2)).ravel())),
        shape=A.shape,
    ).tocsr()
    beta = 2j * np.pi - 1 / (2 * c.outer_waves)
    if c.boundary != "exact_dirichlet":
        A = A - beta * B
    if c.boundary == "analytic_robin":
        v = p[e]
        tangent = v[:, 1] - v[:, 0]
        normal = np.column_stack((tangent[:, 1], -tangent[:, 0])) / length[:, None]
        w = np.array([0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3)])
        qp = (1 - w)[None, :, None] * v[:, 0, None] + w[None, :, None] * v[:, 1, None]
        trace = boundary_trace(c, qp, normal)
        basis = np.column_stack((1 - w, w))
        add = length[:, None] / 2 * (trace @ basis)
        np.add.at(rhs, e.ravel(), add.ravel())
    return A, rhs, B, area, grad


def evaluate(g, values, q):
    # Barycentric interpolation on the actual fitted triangulation, not a
    # separately fitted interpolant crossing the dielectric interface.
    import matplotlib.tri as mtri

    p = g["points_waves"]
    tri = g["triangles"]
    triang = mtri.Triangulation(p[:, 0], p[:, 1], triangles=tri)
    found = triang.get_trifinder()(q[:, 0], q[:, 1])
    if np.any(found < 0):
        raise ValueError("Near-field query outside mesh")
    v = p[tri[found]]
    mat = np.stack((v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=-1)
    w = np.linalg.solve(mat, (q - v[:, 0])[..., None])[..., 0]
    bary = np.column_stack((1 - w.sum(axis=1), w))
    return np.sum(values[tri[found]] * bary, axis=1)


def queries():
    x = np.linspace(-1.05, 1.05, 37)
    xx, yy = np.meshgrid(x, x, indexing="ij")
    mask = xx * xx + yy * yy <= 1.05**2 + 1e-12
    return np.column_stack((xx[mask], yy[mask]))


def solve(c):
    g = mesh(c)
    p = g["points_waves"]
    A, rhs, B, area, grad = assemble(c, g)
    boundary = np.unique(g["outer_edges"])
    free = np.ones(len(p), bool)
    free[boundary] = False
    if c.boundary != "exact_dirichlet":
        u = spsolve(A, rhs)
    else:
        u = np.zeros(len(p), complex)
        u[boundary] = analytical(c, p[boundary]) - incident(p[boundary])
        u[free] = spsolve(A[free][:, free], rhs[free] - A[free][:, boundary] @ u[boundary])
    if not np.isfinite(u).all():
        raise ValueError("Nonfinite optical FEM field")
    total = u + incident(p)
    q = queries()
    val = evaluate(g, u, q) + incident(q)
    return {
        **g,
        "scattered_field": u,
        "total_field": total,
        "query_waves": q,
        "query_total_field": val,
        "query_exact_field": analytical(c, q),
    }


def audit(c, r):
    g = mesh(c)
    p = g["points_waves"]
    A, rhs, B, area, grad = assemble(c, g)
    for k, v in g.items():
        if not np.array_equal(v, r[k]):
            raise ValueError(f"Optical mesh mismatch: {k}")
    u = r["scattered_field"]
    total = u + incident(p)
    q = queries()
    if (
        not np.isfinite(u).all()
        or u.shape != (len(p),)
        or not np.array_equal(total, r["total_field"])
        or not np.array_equal(q, r["query_waves"])
    ):
        raise ValueError("Native optical field mismatch")
    val = evaluate(g, u, q) + incident(q)
    exact = analytical(c, q)
    if not np.allclose(val, r["query_total_field"], rtol=1e-12, atol=1e-12) or not np.allclose(
        exact, r["query_exact_field"], rtol=1e-12, atol=1e-12
    ):
        raise ValueError("Native optical near-field archive mismatch")
    res = A @ u - rhs
    boundary = np.unique(g["outer_edges"])
    free = np.ones(len(p), bool)
    free[boundary] = False
    mask = np.ones(len(p), bool) if c.boundary != "exact_dirichlet" else free
    eq = float(np.linalg.norm(res[mask]) / max(np.linalg.norm(rhs), np.linalg.norm(A @ u), 1.0))
    # Independent dimensional normal flux on actual polygon boundary using
    # edge quadrature. Robin condition applies to scattered field only.
    edge = g["outer_edges"]
    v = p[edge]
    tangent = v[:, 1] - v[:, 0]
    length = np.linalg.norm(tangent, axis=1)
    normal = np.column_stack((tangent[:, 1], -tangent[:, 0])) / length[:, None]
    weights = np.array([0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3)])
    qp = (1 - weights)[None, :, None] * v[:, 0, None] + weights[None, :, None] * v[:, 1, None]
    uq = (1 - weights)[None] * u[edge[:, 0], None] + weights[None] * u[edge[:, 1], None]
    iq = np.exp(2j * np.pi * qp[..., 0])
    dn_i = 2j * np.pi * normal[:, 0, None] * iq
    trace_error = 0.0
    if c.boundary != "exact_dirichlet":
        dn_u = (2j * np.pi - 1 / (2 * c.outer_waves)) * uq
        if c.boundary == "analytic_robin":
            trace = boundary_trace(c, qp, normal)
            finer = boundary_trace(c, qp, normal, modes=32)
            trace_error = float(np.linalg.norm(trace - finer) / max(np.linalg.norm(finer), 1.0))
            dn_u += trace
        absorption_identity = abs(
            np.imag(np.vdot(u, rhs)) + 2 * np.pi * np.real(np.vdot(u, B @ u))
        ) / max(abs(np.imag(np.vdot(u, rhs))), 2 * np.pi * abs(np.vdot(u, B @ u)), 1.0)
        exact_bc_error = 0.0
    else:
        # Piecewise FE gradient in adjacent boundary triangle for diagnostic;
        # Dirichlet reaction is not a prescribed normal derivative.
        tri = g["triangles"]
        grad_u = np.einsum("ei,eia->ea", u[tri], grad)
        lookup = {
            tuple(sorted((a, b))): i
            for i, t in enumerate(tri)
            for a, b in zip(t, np.roll(t, -1), strict=True)
        }
        adjacent = np.array([lookup[tuple(sorted(e))] for e in edge])
        dn_u = np.sum(grad_u[adjacent] * normal, axis=1)[:, None]
        absorption_identity = 0.0
        exact_bc_error = float(np.max(abs(total[boundary] - analytical(c, p[boundary]))))
    flux = np.sum(length[:, None] / 2 * np.imag(np.conjugate(uq + iq) * (dn_u + dn_i)))
    # Normalized net flux should be zero for lossless total field. Diagnostic
    # reference is incident k times contour perimeter, not a far-field metric.
    net = float(abs(flux) / (2 * np.pi * length.sum()))
    rodarea = area[g["material_id"] == 1].sum()
    a = c.radius_m / c.wavelength_m
    # Exact area of fitted polygon and continuum circular geometry discrepancy.
    polygon = 0.5 * c.theta_cells * a * a * np.sin(2 * np.pi / c.theta_cells)
    return {
        "weak_residual_relative": eq,
        "robin_imaginary_identity_relative": float(absorption_identity),
        "total_boundary_net_flux_normalized": net,
        "exact_dirichlet_error": exact_bc_error,
        "analytic_robin_trace_refinement_relative": trace_error,
        "polygon_area_relative": float(abs(rodarea - polygon) / polygon),
        "circle_area_relative": float(abs(rodarea - np.pi * a * a) / (np.pi * a * a)),
        "near_field_complex_relative_l2": float(
            np.linalg.norm(val - exact) / np.linalg.norm(exact)
        ),
        "near_field_intensity_relative_l2": float(
            np.linalg.norm(abs(val) ** 2 - abs(exact) ** 2) / np.linalg.norm(abs(exact) ** 2)
        ),
        "analytical_truncation_relative": float(
            np.linalg.norm(analytical(c, q, 32) - exact) / np.linalg.norm(exact)
        ),
        "nodes": len(p),
        "triangles": len(g["triangles"]),
    }
