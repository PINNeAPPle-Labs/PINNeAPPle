"""Experimental boundary-integrated GFDM for Laplace(p) = f in convex polygons or polyhedra.

Inspired by Bezić, Bašić, Bašić & Peng, doi:10.1016/j.jcp.2026.115665.
Independent quadratic reconstruction, not the paper's LDD/FIRM formula.
Use strictly interior sites and one Plane per wall. Plane data are scalars
or callables of a single physical coordinate vector. Optional exposed-site surface detection.
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from .stencils import monomials


@dataclass(frozen=True)
class Plane:
    """Interior n @ x < offset (unit outward n); Robin means dp/dn + alpha*p = data."""

    normal: tuple[float, ...]
    offset: float
    kind: str
    data: float | Callable[[np.ndarray], float]
    alpha: float = 0.0


def assemble_poisson(points, source, walls, h, *, ghosts=False, free_surface=None):
    """Return CSR A, b for A @ p = b. Use scipy.sparse.linalg.spsolve.

    h is the poly6 support radius (try 2.5 times site spacing).
    Source is scalar or one value per point. Requires a value anchor.
    Each local Taylor fit satisfies wall constraints at the normal feet
    exactly. For oblique corners the data must extend along each line.
    Set free_surface to a scalar or nodal target to use LDD sum away
    from walls, GFDM near walls and value rows at exposed samples.
    With ghosts=True, supplement the constraints with single reflections
    using midpoint wall values and centred fluxes. No corner double images.
    """
    x = np.asarray(points, dtype=float)
    if x.ndim != 2 or x.shape[1] not in (2, 3) or not len(x) or not np.isfinite(x).all():
        raise ValueError("expected finite (N, 2) or (N, 3) sites")
    if not np.isfinite(h) or h <= 0 or len(np.unique(x, axis=0)) != len(x):
        raise ValueError("need positive radius and distinct sites")
    rhs = np.broadcast_to(np.asarray(source, float), (len(x),)).copy()
    if not np.isfinite(rhs).all():
        raise ValueError("nonfinite source")
    dim = x.shape[1]
    walls = tuple(walls)
    planes = []
    for w in walls:
        n = np.asarray(w.normal, float)
        if n.shape != (dim,) or not np.isclose(n @ n, 1, rtol=1e-12, atol=1e-12):
            raise ValueError("expected unit normal")
        if w.kind not in ("dirichlet", "neumann", "robin"):
            raise ValueError("unknown boundary kind")
        if not np.isfinite([w.alpha, w.offset]).all() or w.alpha < 0 or (w.kind != "robin" and w.alpha):
            raise ValueError("invalid plane or Robin coefficient")
        dist = w.offset - x @ n
        if (dist <= 0).any() or dist.min() >= h:
            raise ValueError("sites must be interior and sample every wall")
        planes.append((w, n, dist))
    cloud = None
    if free_surface is not None:
        from .ldd import ldd_sum

        cloud = ldd_sum(x, h, walls=walls)
        target = np.broadcast_to(np.asarray(free_surface, float), (len(x),))
        if not np.isfinite(target[cloud.surface]).all():
            raise ValueError("nonfinite surface target")
    elif not any(w.kind == "dirichlet" or w.alpha for w, _, _ in planes):
        raise ValueError("pure Neumann requires a gauge and compatibility check")

    powers = np.array(monomials(dim, 2)[1:])
    lap = 2.0 * (powers == 2).any(axis=1) / h**2
    tree = cKDTree(x)
    rows, cols, values = [], [], []
    for i, center in enumerate(x):
        if cloud is not None:
            if cloud.surface[i]:
                rows.append(i)
                cols.append(i)
                values.append(1.0)
                rhs[i] = target[i]
                continue
            if all(dist[i] >= h for _, _, dist in planes):
                row = cloud.lap.getrow(i)
                rows.extend([i] * row.nnz)
                cols.extend(row.indices)
                values.extend(row.data)
                continue
        ids = np.asarray(tree.query_ball_point(center, h))
        z = (x[ids] - center) / h
        r2 = np.sum(z**2, axis=1)
        keep = (ids != i) & (r2 < 1)
        ids, z = ids[keep], z[keep]
        factors = np.ones(len(ids))
        shifts = np.zeros(len(ids))
        if ghosts:
            # Reflect real samples only. A mirror value is factor*p_j + shift.
            real = np.append(ids, i)
            for w, n, distances in planes:
                if distances[i] >= h:
                    continue
                feet = x[real] + distances[real, None] * n
                images = (2 * feet - x[real] - center) / h
                mask = np.sum(images**2, axis=1) < 1
                js = real[mask]
                if not len(js):
                    continue
                d = distances[js]
                g = np.array([float(w.data(q) if callable(w.data) else w.data) for q in feet[mask]])
                if not np.isfinite(g).all():
                    raise ValueError("nonfinite image datum")
                if w.kind == "dirichlet":
                    factor, shift = -np.ones_like(d), 2 * g
                else:
                    factor = (1 - w.alpha * d) / (1 + w.alpha * d)
                    shift = 2 * d * g / (1 + w.alpha * d)
                ids = np.concatenate((ids, js))
                z = np.vstack((z, images[mask]))
                factors = np.concatenate((factors, factor))
                shifts = np.concatenate((shifts, shift))
        weight = (1 - np.sum(z**2, axis=1)) ** 1.5
        design = np.prod(z[:, None, :] ** powers, axis=2) * weight[:, None]
        constraints, data, diag = [], [], []
        for w, n, distances in planes:
            d = distances[i]
            if d >= h:
                continue
            foot = center + d * n
            g = float(w.data(foot) if callable(w.data) else w.data)
            if not np.isfinite(g):
                raise ValueError("nonfinite boundary datum")
            # Along the normal each monomial is a power of d/h.
            t = d / h
            direction = np.prod(n**powers, axis=1)
            degree = powers.sum(axis=1)
            value = direction * t**degree
            if w.kind == "dirichlet":
                constraints.append(value)
                data.append(g)
                diag.append(1.0)
            else:
                constraints.append(direction * degree * t**(degree - 1) + h * w.alpha * value)
                data.append(h * g)
                diag.append(h * w.alpha)

        # Eliminate constrained Taylor components before fitting the rest.
        # SVD avoids squaring the condition number in the Gram inverse.
        c = np.asarray(constraints).reshape(-1, len(lap))
        _, singular, vt = np.linalg.svd(c, full_matrices=True)
        if len(c) > len(lap) or (len(c) and singular[-1] <= 1e-12 * singular[0]):
            raise ValueError(f"dependent wall constraints at site {i}")
        tangent = vt[len(c):].T
        coeff, _, rank, _ = np.linalg.lstsq((design @ tangent).T, lap @ tangent, rcond=1e-12)
        if rank != tangent.shape[1]:
            raise ValueError(f"deficient support at site {i}, increase h")
        boundary = (lap - coeff @ design) @ np.linalg.pinv(c, rcond=1e-12)
        a = coeff * weight
        rows.extend([i] * (len(ids) + 1))
        cols.extend([*ids, i])
        values.extend([*(a * factors), -a.sum() - boundary @ diag])
        rhs[i] -= boundary @ data + a @ shifts
    return csr_matrix((values, (rows, cols)), shape=(len(x), len(x))), rhs
