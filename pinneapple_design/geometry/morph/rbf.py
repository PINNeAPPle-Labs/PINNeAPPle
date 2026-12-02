"""RBF morphing: handlers on chosen surface points, and a radial-basis displacement field between them.

Where FFD moves a region through a lattice that knows nothing about the body, RBF morphing moves exactly the points the
engineer names — the trailing edge, the top of the roof, the lip of an inlet — and interpolates the displacement to
every other vertex, with the points that must not move held at zero. The field is

    u(x) = sum_i w_i phi(|x - h_i|) + a_0 + a_1 x + a_2 y + a_3 z

with the weights and the affine part solved from the handle values, one linear system per component. The polynomial
part is not decoration: without it the interpolant cannot reproduce a translation or a rotation, and a handle set that
is only moved rigidly would still bend the mesh. With it, a rigid motion of the handles reproduces the rigid motion
exactly, which is one of the tests.

The kernel is the thin-plate spline ``phi(r) = r^2 log r`` by default — the minimum-bending interpolant, which is the
reason a handful of handles can move a large smooth surface without the ripples a Gaussian leaves — and
``multiquadric``, ``gaussian`` and ``linear`` are available.

Those four kernels are globally supported: every handle bends the whole body a little, which is what an engineer
usually wants and what makes the field smooth everywhere. ``wendland`` is the compact one, and it answers a different
question (#580): moving a control point should deform the surface around it and leave the rest of the tessellation
*untouched*, so a shape optimization can act directly on an STL that has no CAD behind it. Its influence is exactly
zero at a distance ``support``, and with it the polynomial part has to go — an affine tail is a non-zero displacement
arbitrarily far from any control point, which is the one thing this kernel exists to avoid. The price is exactness for
rigid motions: a rigid motion of the handles of a compact field produces a smooth bump, not a rigid motion. ``jacobian``
and ``invertible`` report ``det(I + grad u)`` — the check that the deformation did not turn a neighbourhood inside out,
which for a compact field can only go wrong near the control points.

Cost: the interpolation matrix depends on the handle positions alone, so it is factorised once when the handles are
fitted; a new design is then one matrix product ``(n_vertices, 3 n_handles) x (3 n_handles,)``. With the road car and
ten handles that is 0.33 M flops, measured at the same order as one FFD evaluation.
"""
from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["RBFMorph"]

KERNELS = ("tps", "multiquadric", "gaussian", "linear", "wendland")
COMPACT_KERNELS = ("wendland",)


def _kernel(name: str, r: np.ndarray, c: float, support: float | None = None) -> np.ndarray:
    if name == "tps":
        return np.where(r > 0, r * r * np.log(np.maximum(r, 1e-300)), 0.0)
    if name == "multiquadric":
        return np.sqrt(r * r + c * c)
    if name == "gaussian":
        return np.exp(-0.5 * (r / max(c, 1e-300)) ** 2)
    if name == "linear":
        return r
    if name == "wendland":
        # Wendland's C2 kernel psi_3,1, positive definite in 3-D: zero, with zero slope, at r = support
        q = r / support
        return np.maximum(1.0 - q, 0.0) ** 4 * (4.0 * q + 1.0)
    raise ValueError(f"RBFMorph: unknown kernel {name!r} (one of {', '.join(KERNELS)})")


def _dkernel(name: str, r: np.ndarray, c: float, support: float | None = None) -> np.ndarray:
    """``d phi / dr``: the radial derivative the gradient of the field (and so the Jacobian) is built from."""
    if name == "tps":
        return np.where(r > 0, 2 * r * np.log(np.maximum(r, 1e-300)) + r, 0.0)
    if name == "multiquadric":
        return r / np.sqrt(r * r + c * c)
    if name == "gaussian":
        return -r / max(c, 1e-300) ** 2 * np.exp(-0.5 * (r / max(c, 1e-300)) ** 2)
    if name == "linear":
        return np.ones_like(r)
    if name == "wendland":
        q = r / support
        return np.where(q < 1.0, -20.0 * q * np.maximum(1.0 - q, 0.0) ** 3 / support, 0.0)
    raise ValueError(f"RBFMorph: unknown kernel {name!r} (one of {', '.join(KERNELS)})")


class RBFMorph:
    """Handles on a surface and the radial-basis field that follows them.

    Parameters
    ----------
    handles: the moving points, either indices into the reference vertices or explicit ``(m, 3)`` coordinates.
    fixed: points that must not move — indices or coordinates. They enter the interpolation as handles with zero
        displacement, which is what keeps a mounting face flat instead of letting the field shear it.
    kernel: ``"tps"`` (default), ``"multiquadric"``, ``"gaussian"``, ``"linear"`` or ``"wendland"`` (compact support).
    support: the radius at which a compact kernel stops. Absolute length, required by ``"wendland"`` and ignored by
        the globally supported kernels. It is not derived from the handle positions: the locality of the deformation
        is the design decision, and a default would hide it.
    smoothing: Tikhonov term added to the diagonal. Zero (the default) interpolates the handles exactly; a small
        positive value trades that exactness for a smoother field when the handles are noisy.
    """

    def __init__(self, handles: Any, *, fixed: Any = (), kernel: str = "tps", support: float | None = None,
                 smoothing: float = 0.0, ridge: float | None = None):
        if kernel not in KERNELS:
            raise ValueError(f"RBFMorph: unknown kernel {kernel!r} (one of {', '.join(KERNELS)})")
        self.handles = np.asarray(handles, dtype=float).reshape(-1, 3) if not _is_index_list(handles) else handles
        self.fixed = fixed
        self.kernel = kernel
        self.support = None if support is None else float(support)
        if kernel in COMPACT_KERNELS:
            if self.support is None or self.support <= 0:
                raise ValueError("RBFMorph: the wendland kernel has a finite support, so it needs a positive "
                                 "support=<length> — the radius at which its influence is exactly zero. It is the "
                                 "design decision that makes the morphing local, so it is not derived from the "
                                 "handle positions.")
        self.smoothing = float(smoothing)
        self.ridge = ridge
        self.reference: np.ndarray | None = None
        self._eval: np.ndarray | None = None       # (n_vertices, n_moving, 3) displacement per parameter
        self._centres: np.ndarray | None = None

    # ------------------------------------------------------------------------------------- construction
    def fit(self, vertices: Any, handles: Any = None, *, fixed: Any = None) -> RBFMorph:
        """Resolve the handle positions against ``vertices`` and factorise the system once."""
        V = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
        self.reference = V
        h = self.handles if handles is None else handles
        self.handle_ids = np.asarray(h, dtype=np.int64) if _is_index_list(h) else np.arange(len(np.asarray(h)))
        self.handle_points = V[self.handle_ids] if _is_index_list(h) else np.asarray(h, dtype=float).reshape(-1, 3)
        f = self.fixed if fixed is None else fixed
        if _is_index_list(f) and len(np.asarray(f).reshape(-1)):
            self.fixed_ids = np.asarray(f, dtype=np.int64)
            self.fixed_points = V[self.fixed_ids]
        else:
            self.fixed_points = np.asarray(f, dtype=float).reshape(-1, 3) if np.size(f) else np.zeros((0, 3))
            self.fixed_ids = np.zeros(0, dtype=np.int64)
        if not len(self.handle_points):
            raise ValueError("RBFMorph: at least one handle is required")
        ctrl = np.vstack([self.handle_points, self.fixed_points])
        self.n_parameters = 3 * len(self.handle_points)
        self._centres = ctrl
        self._compact = self.kernel in COMPACT_KERNELS
        scale = float(np.linalg.norm(V.max(0) - V.min(0))) if len(V) else 1.0
        c = float(np.median(_pdist(ctrl))) if len(ctrl) > 1 else scale
        self._c = max(c * 1e-6, 1e-9 * scale) if self.kernel in ("multiquadric", "gaussian") else 0.0
        self._support = self.support
        K = _kernel(self.kernel, _pdist_mat(ctrl, ctrl), self._c, self._support)
        if self.smoothing:
            K = K + self.smoothing * np.eye(len(ctrl))
        if self._compact:
            if np.linalg.matrix_rank(K) < len(K):
                raise ValueError("RBFMorph: two control points coincide — a compact kernel has no polynomial part to "
                                 "absorb it, so the interpolant is singular; move one of them")
            # unit displacement at a centre -> the weights of that component: the same for x, y and z
            self._sol = np.repeat(np.linalg.solve(K, np.eye(len(ctrl)))[:, :, None], 3, axis=2).reshape(len(ctrl), -1)
            self._eval = self._activation(V)[:, :self.n_parameters].reshape(len(V), -1, 3)
            return self
        P = np.hstack([np.ones((len(ctrl), 1)), ctrl])
        M = np.zeros((len(ctrl) + 4, len(ctrl) + 4))
        M[:len(ctrl), :len(ctrl)] = K
        M[:len(ctrl), len(ctrl):] = P
        M[len(ctrl):, :len(ctrl)] = P.T
        rhs = np.zeros((len(ctrl) + 4, 3 * len(ctrl)))
        for k in range(3 * len(ctrl)):
            rhs[k // 3, k] = 1.0                 # a unit handle displacement in one component
        rhs[len(ctrl):, :] = 0.0
        if len(ctrl) < 4:
            raise ValueError(
                f"RBFMorph: {len(ctrl)} handles/fixed points are not enough for a linear polynomial part in 3-D "
                "(4 are: the interpolation system is rank deficient below that, and the field would reproduce a "
                "rigid motion only on the plane through the handles). Add a handle, or pin one more point with "
                "fixed=.")
        if np.linalg.matrix_rank(M) < len(M):
            raise ValueError("RBFMorph: the handle system is rank deficient — the handles (and fixed points) are "
                             "coincident or coplanar; move one of them")
        try:
            self._sol = np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            self._sol = np.linalg.lstsq(M, rhs, rcond=None)[0]
        self._eval = self._activation(V)[:, :self.n_parameters].reshape(len(V), -1, 3)
        return self

    def _activation(self, points: np.ndarray) -> np.ndarray:
        """The ``(n_points, 3 n_centres)`` matrix that turns the centre displacements into the displacement there.

        For the globally supported kernels that is ``[K P] M^-1``, polynomial columns included; for a compact kernel
        there is no polynomial block and the columns are ``K_p K^-1``, which is exactly zero beyond the support."""
        Kx = _kernel(self.kernel, _pdist_mat(points, self._centres), self._c, self._support)
        if self._compact:
            return Kx @ self._sol
        Px = np.hstack([np.ones((len(points), 1)), points])
        return np.hstack([Kx, Px]) @ self._sol

    # ------------------------------------------------------------------------------------- parameters
    @property
    def names(self) -> list[str]:
        return [f"rbf.h{i}.{ax}" for i in range(len(self.handle_points)) for ax in "xyz"]

    def bounds(self, scale: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
        """A band of ``scale`` times the body size on every handle direction."""
        size = float(np.linalg.norm(self.reference.max(0) - self.reference.min(0))) if self.reference is not None else 1.0
        mag = np.full(self.n_parameters, scale * size)
        return -mag, mag

    def deform(self, x: Any, vertices: Any = None) -> np.ndarray:
        """The deformed vertices for handle displacements ``x`` (length ``3 n_handles``, zeros: unchanged).

        ``vertices=`` evaluates the same field at other points inside the influence region (a volume mesh, a probe
        cloud), by re-evaluating the kernel against the handle centres."""
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self.n_parameters:
            raise ValueError(f"RBFMorph: expected {self.n_parameters} parameters, got {x.size}")
        if vertices is None:
            return self.reference + np.einsum("vic,ic->vc", self._eval, x.reshape(-1, 3))
        V = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
        full = np.zeros(3 * len(self._centres))
        full[:self.n_parameters] = x
        E = self._activation(V).reshape(len(V), -1, 3)
        return V + np.einsum("vic,ic->vc", E, full.reshape(-1, 3))

    def displacement(self, x: Any) -> np.ndarray:
        """The displacement field alone, at the reference vertices."""
        return np.einsum("vic,ic->vc", self._eval, np.asarray(x, dtype=float).reshape(-1, 3))

    def jacobian(self, x: Any, points: Any = None) -> np.ndarray:
        """``I + grad u`` at ``points`` (the reference vertices by default), as ``(n, 3, 3)``.

        The field is differentiable, so the deformation is a local diffeomorphism wherever this matrix has a positive
        determinant: no vertex, element or interface can be turned inside out there, which is the check a preprocessor
        makes on a morphed mesh before it will build one."""
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self.n_parameters:
            raise ValueError(f"RBFMorph: expected {self.n_parameters} parameters, got {x.size}")
        P = self.reference if points is None else np.asarray(points, dtype=np.float64).reshape(-1, 3)
        n_handles = self.n_parameters // 3
        D = np.zeros((len(self._centres), 3))
        D[:n_handles] = x.reshape(-1, 3)
        S = self._sol[:len(self._centres), :3 * n_handles].reshape(len(self._centres), n_handles, 3)
        W = np.einsum("jir,ir->jr", S, D)                       # kernel weight of each centre, per component
        d = P[:, None, :] - self._centres[None, :, :]
        r = np.linalg.norm(d, axis=2)
        g = np.where(r > 0, _dkernel(self.kernel, r, self._c, self._support) / np.where(r > 0, r, 1.0), 0.0)
        J = np.einsum("jc,pj,pjl->pcl", W, g, d)
        J += np.eye(3)
        if not self._compact:                                   # the affine tail of a globally supported kernel
            A = self._sol[len(self._centres) + 1:, :3 * n_handles].reshape(3, n_handles, 3)
            J += np.einsum("air,ir->ra", A, D)[None, :, :]
        return J

    def invertible(self, x: Any, points: Any = None) -> dict[str, Any]:
        """``det(I + grad u)`` where the field is evaluated: positive everywhere means nothing was turned inside out."""
        det = np.linalg.det(self.jacobian(x, points))
        bad = int(np.sum(det <= 0.0))
        return {"min_determinant": float(det.min()) if det.size else float("nan"), "non_positive": bad,
                "points": int(det.size), "ok": bad == 0}

    def __repr__(self) -> str:
        return f"RBFMorph({len(self.handle_points)} handles, {len(self.fixed_points)} fixed, {self.kernel})"


def _is_index_list(obj: Any) -> bool:
    a = np.asarray(obj)
    return a.ndim <= 1 and (a.size == 0 or np.issubdtype(a.dtype, np.integer))


def _pdist(a: np.ndarray) -> np.ndarray:
    if len(a) < 2:
        return np.zeros(0)
    d = np.linalg.norm(a[:, None, :] - a[None, :, :], axis=2)
    return d[np.triu_indices(len(a), 1)]


def _pdist_mat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
