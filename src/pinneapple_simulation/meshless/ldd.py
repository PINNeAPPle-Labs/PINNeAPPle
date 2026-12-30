"""Experimental 2D/3D LDD sum operators and zero-trace pressure projection.

Bašić, Degiuli & Ban (JCP 354, 2018), sum formula as transcribed in
arXiv:2509.20056, An Overview of Meshfree Collocation Methods, equations 88-89.
The exposed-site detector and boundary rows are independent of FIRM.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import ConvexHull, cKDTree


@dataclass(frozen=True)
class Operators:
    lap: csr_matrix
    gradient: tuple[csr_matrix, ...]
    surface: np.ndarray
    mixed: bool = False

    def grad(self, p):
        return np.column_stack([g @ p for g in self.gradient])

    def div(self, velocity):
        v = np.asarray(velocity, float)
        if v.shape != (self.lap.shape[0], len(self.gradient)) or not np.isfinite(v).all():
            raise ValueError("expected finite velocity per site and dimension")
        return sum(g @ v[:, k] for k, g in enumerate(self.gradient))



    def hodge_walls(self, velocity, fixed):
        """Project onto zero discrete divergence and zero wall-normal velocity.

        fixed[i,k] marks sampled wall components (all incident axes at
        corners). Uses the discrete adjoint, not the scalar LDD Laplacian.
        """
        from .projection import slip_project

        return slip_project(self.gradient, velocity, fixed)

    def poisson(self, source, target=0.0):
        """Solve Laplace(p)=source with prescribed values on exposed sites."""
        if self.mixed:
            raise ValueError("use assemble_poisson for wall conditions")
        n = len(self.surface)
        rhs = np.broadcast_to(np.asarray(source, float), (n,)).copy()
        rhs[self.surface] = np.broadcast_to(target, (n,))[self.surface]
        if not np.isfinite(rhs).all():
            raise ValueError("nonfinite Poisson data")
        matrix = self.lap.tolil()
        for i in np.flatnonzero(self.surface):
            matrix.rows[i] = [i]
            matrix.data[i] = [1.0]
        p = spsolve(matrix.tocsr(), rhs)
        if not np.isfinite(p).all():
            raise ValueError("singular pressure system")
        return p

    def hodge(self, velocity):
        """Single pressure correction. Return corrected field, potential and div.

        On interior sites the returned divergence equals (lap - div grad)p
        up to solve error. Boundary divergence is unconstrained.
        """
        p = self.poisson(self.div(velocity))
        corrected = velocity - self.grad(p)
        return corrected, p, self.div(corrected)


def _exposed(z):
    # A supporting half-space exists iff the origin is not strictly
    # inside the convex hull of neighbor directions.
    directions = z / np.linalg.norm(z, axis=1)[:, None]
    if np.linalg.matrix_rank(directions - directions[0]) < z.shape[1]:
        return True
    return np.max(ConvexHull(directions).equations[:, -1]) >= -128 * np.finfo(float).eps


def ldd_sum(points, h, *, surface=None, walls=()):
    """Compatibility entry point for the LDD sum method."""
    return ldd(points, h, surface=surface, walls=walls)


def ldd(points, h, *, surface=None, walls=(), method="sum"):
    """Build sparse operators with poly6 support on distinct 2D or 3D sites.

    trace corrects the full second moment of the radial trace stencil.
    trace_radial preserves the previous scalar-only normalization.
    A site is exposed if it is not strictly inside its neighbors' convex
    hull. This assumes boundary samples, unlike the off-wall GFDM solver.
    Optional off-site Plane walls suppress exposure in their outward
    directions. Use assemble_poisson for mixed wall solves, since the
    returned differential operators alone do not impose wall data.
    Supply a boolean surface mask instead for known boundary samples.
    """
    if method not in ("sum", "inversion", "trace", "trace_radial"):
        raise ValueError("unknown LDD normalization")
    x = np.asarray(points, float)
    if x.ndim != 2 or x.shape[1] not in (2, 3) or not len(x) or not np.isfinite(x).all():
        raise ValueError("expected finite 2D or 3D sites")
    n, dim = x.shape
    if not np.isfinite(h) or h <= 0 or len(np.unique(x, axis=0)) != n:
        raise ValueError("need positive radius and distinct sites")
    mask = np.zeros(n, bool) if surface is None else np.asarray(surface).copy()
    if mask.shape != (n,) or mask.dtype != bool:
        raise ValueError("expected a boolean surface mask")
    planes = []
    for wall in walls:
        normal = np.asarray(wall.normal, float)
        if normal.shape != (dim,) or not np.isclose(normal @ normal, 1):
            raise ValueError("expected a unit wall normal")
        distance = wall.offset - x @ normal
        if not np.isfinite(distance).all() or (distance <= 0).any():
            raise ValueError("sites must lie inside walls")
        planes.append((normal, distance))
    tree = cKDTree(x)
    rows, cols, blocks = [], [], []
    eps = 128 * np.finfo(float).eps
    for i, center in enumerate(x):
        ids = np.asarray(tree.query_ball_point(center, h))
        z = (x[ids] - center) / h
        r2 = np.sum(z*z, axis=1)
        keep = (ids != i) & (r2 < 1)
        ids, z, r2 = ids[keep], z[keep], r2[keep]
        w = (1 - r2)**3
        moment = z.T @ (w[:, None] * z)
        if np.linalg.cond(moment) >= 1 / eps:
            raise ValueError(f"deficient support at site {i}")
        if surface is None:
            covered = [normal for normal, dist in planes if 2 * dist[i] < h]
            mask[i] = _exposed(np.vstack([z, *covered]))
        grad = np.linalg.solve(moment, (w[:, None] * z).T)
        if method == "inversion":
            # Full inversion, Halada et al. (90-93): remove the linear
            # fit from both the squared offsets and field differences.
            q = z*z - z @ (grad @ (z*z))
            second = q.T @ (w[:, None]*q)
            if np.linalg.cond(second) >= 1/eps:
                raise ValueError(f"singular inversion at site {i}")
            a = 2*w*(q @ np.linalg.solve(second, np.ones(dim)))
            lap = (a - (a @ z) @ grad)/h**2
        else:
            # Independent trace variant: correct the naive radial weights
            # then normalize the trace of the corrected second moment.
            weights = w if method == "sum" else w/r2
            a = weights - (weights @ z) @ grad
            scale = a @ r2
            if abs(scale) <= eps * (weights @ r2):
                raise ValueError(f"degenerate {method} normalization at site {i}")
            lap = 2 * dim * a / scale
            if method == "trace":
                # Preserve the first moment and trace while removing
                # directional bias. sqrt(2) makes the packed quadratic
                # basis isometric to symmetric matrices (Frobenius norm).
                u, v = np.triu_indices(dim)
                products = z[:, u]*z[:, v]*np.where(u == v, 1., np.sqrt(2.))
                basis = np.column_stack((z, products))
                target = np.r_[np.zeros(dim), 2.*(u == v)]
                root = np.sqrt(weights)
                delta, _, rank, _ = np.linalg.lstsq(
                    basis.T*root, target - lap @ basis, rcond=1e-10)
                if rank < len(target):
                    raise ValueError(f"deficient trace moments at site {i}, increase h")
                lap += root*delta
            lap /= h*h
        block = np.vstack((lap, grad / h))
        blocks.append(np.column_stack((block, -block.sum(axis=1))))
        rows.extend([i] * (len(ids) + 1))
        cols.extend([*ids, i])
    matrices = [csr_matrix((v, (rows, cols)), shape=(n, n)) for v in np.hstack(blocks)]
    count, labels = connected_components(matrices[0], directed=False)
    if mask.all() or len(np.unique(labels[mask])) != count:
        raise ValueError("need interior sites and a surface anchor per component")
    return Operators(matrices[0], tuple(matrices[1:]), mask, bool(planes))
