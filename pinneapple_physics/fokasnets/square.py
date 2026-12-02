"""The square construction of FokasNets: trace interpolation, the Coons lift, the gate and the lifted matrices.

Paper: K. C. Georgiou, K. Shukla, A. S. Fokas, G. E. Karniadakis, "FokasNets: Completing missing boundary data in
Physics-Informed Neural Networks and Operators via the Global Relation", arXiv:2611.33549 (2026), Sec. 5.1 and
Appendix B.2.

The lift encodes the unknown value trace on the two horizontal sides of the unit square ``(0, 1)^2`` (the Neumann
sides of the mixed partition ``M_sq``) and reproduces the Dirichlet data on the two vertical sides and at the four
corners. It is the Coons transfinite interpolant of the four side traces (eq. 116)::

    L[g](x, y) = (1 - x) gW(y) + x gE(y) + (1 - y) gS(x) + y gN(x)
                 - [(1 - x)(1 - y) c00 + x(1 - y) c10 + (1 - x) y c01 + x y c11]

Each side trace is the polynomial through its 32 Gauss values pinned to the two corner values, i.e. the Lagrange
interpolant at the 34 points ``[0, t_1, ..., t_32, 1]`` of eq. (115) (``Lambda_j``, ``Lambda_0``, ``Lambda_33``).
The gate is ``beta = 16 x(1 - x) y(1 - y)``; it vanishes on ``dOmega``, so the neural correction leaves every
boundary trace alone, and by construction ``L`` is affine in the 64 unknown nodal values ``z``, which is what the
Global Relation completes.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

__all__ = ["gauss_rule", "barycentric_weights", "cardinal_values", "cardinal_derivative", "SideTrace",
           "SquareTraces", "SquareConstruction", "gate", "gate_partials", "gate_normal_derivative"]


def gauss_rule(n: int) -> tuple[np.ndarray, np.ndarray]:
    """``n`` Gauss-Legendre nodes and weights on ``(0, 1)``."""
    x, w = np.polynomial.legendre.leggauss(int(n))
    return 0.5 * (x + 1.0), 0.5 * w


def barycentric_weights(nodes: np.ndarray) -> np.ndarray:
    """Barycentric weights of ``nodes``, scaled by their largest magnitude (log-safe for 34 Gauss nodes)."""
    x = np.asarray(nodes, dtype=np.float64)
    n = x.size
    signs = np.empty(n)
    logs = np.empty(n)
    for j in range(n):
        d = np.delete(x, j) - x[j]
        signs[j] = np.prod(np.sign(d))
        logs[j] = np.sum(np.log(np.abs(d)))
    w = signs * np.exp(-(logs - logs.max()))
    return w / np.max(np.abs(w))


def _terms(x: np.ndarray, nodes: np.ndarray, weights: np.ndarray):
    """``t_j = w_j / (x - x_j)`` and its first two derivatives along the last axis.

    A point that lands on a node produces an infinity here; the caller replaces those rows by the exact ones, so
    the division is not trapped.
    """
    diff = np.asarray(x, dtype=np.float64)[..., None] - nodes
    safe = np.where(diff == 0.0, 1.0, diff)      # a row that hits a node is replaced by the exact one
    return weights / safe, -weights / safe ** 2, 2.0 * weights / safe ** 3


def _node_rows(x: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Rows of ``x`` that sit on a node, with the index of that node (``-1`` otherwise)."""
    x = np.asarray(x, dtype=np.float64)
    hits = np.abs(x[..., None] - nodes) <= 1e-12 * np.maximum(1.0, np.abs(nodes))
    rows = np.argmax(hits, axis=-1)
    return hits, rows


def differentiation_matrix(nodes, weights, order: int = 1) -> np.ndarray:
    """Differentiation matrix of the polynomial through ``nodes`` (Berrut & Trefethen, 2004, Sec. 5).

    ``D1[k, j]`` is the derivative at node ``k`` of the cardinal function of node ``j``; ``D2`` follows from the
    first one, ``D2[k, j] = 2 D1[k, j] (D1[k, k] - 1 / (x_k - x_j))`` off the diagonal and minus its row sum on it.
    """
    x = np.asarray(nodes, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    n = x.size
    d1 = np.zeros((n, n))
    for k in range(n):
        off = np.arange(n) != k
        d1[k, off] = (w[off] / w[k]) / (x[k] - x[off])
        d1[k, k] = -np.sum(d1[k, off])
    if order == 1:
        return d1
    d2 = np.zeros((n, n))
    for k in range(n):
        off = np.arange(n) != k
        d2[k, off] = 2.0 * d1[k, off] * (d1[k, k] - 1.0 / (x[k] - x[off]))
        d2[k, k] = -np.sum(d2[k, off])
    return d2


def cardinal_values(x, nodes, weights) -> np.ndarray:
    """Cardinal (Lagrange) functions of ``nodes`` evaluated at ``x``: shape ``x.shape + (n,)``."""
    t, _, _ = _terms(x, nodes, weights)
    out = np.asarray(t / np.sum(t, axis=-1, keepdims=True))
    nodes = np.asarray(nodes)
    at, rows = _node_rows(np.asarray(x).reshape(-1), nodes)
    flat = out.reshape(at.shape[0], nodes.size)
    on_node = at.any(axis=-1)
    if np.any(on_node):
        flat[on_node] = np.eye(nodes.size)[rows[on_node]]
    return out


def cardinal_derivative(x, nodes, weights, order: int = 1) -> np.ndarray:
    """First or second derivative in ``x`` of every cardinal function: shape ``x.shape + (n,)``."""
    t, t1, t2 = _terms(x, nodes, weights)
    s = np.sum(t, axis=-1, keepdims=True)
    s1 = np.sum(t1, axis=-1, keepdims=True)
    s2 = np.sum(t2, axis=-1, keepdims=True)
    d1 = (t1 * s - t * s1) / s ** 2
    out = np.asarray(d1 if order == 1 else (t2 * s - t * s2) / s ** 2 - 2.0 * s1 * d1 / s)
    nodes = np.asarray(nodes)
    at, rows = _node_rows(np.asarray(x).reshape(-1), nodes)
    flat = out.reshape(at.shape[0], nodes.size)
    on_node = at.any(axis=-1)
    if np.any(on_node):
        flat[on_node] = differentiation_matrix(nodes, weights, order)[rows[on_node]]
    return out


class SideTrace:
    """One side trace ``g(t)`` on ``t in (0, 1)``: 32 Gauss nodal values pinned to the two corner values."""

    def __init__(self, nodes: np.ndarray, weights: np.ndarray, values: np.ndarray, c0: float, c1: float):
        self.nodes = np.asarray(nodes, dtype=np.float64)
        self.weights = np.asarray(weights, dtype=np.float64)
        self.aug = np.concatenate(([0.0], self.nodes, [1.0]))
        self.aug_w = barycentric_weights(self.aug)
        self.values = np.concatenate(([float(c0)], np.asarray(values, dtype=np.float64), [float(c1)]))

    def __call__(self, t) -> np.ndarray:
        return cardinal_values(t, self.aug, self.aug_w) @ self.values

    def derivative(self, t, order: int = 1) -> np.ndarray:
        return cardinal_derivative(t, self.aug, self.aug_w, order) @ self.values

    def first_derivative(self, at_node: float, x) -> np.ndarray:
        """``g'(at_node)`` (``at_node`` is 0 or 1) as a constant: one-sided, from the five nodes at that corner."""
        if not (at_node <= 0.0 or at_node >= 1.0):
            raise ValueError("at_node must be a corner, 0 or 1")
        idx = np.arange(0, 5) if at_node <= 0.0 else np.arange(self.aug.size - 5, self.aug.size)
        slope = np.polyval(np.polyder(np.polyfit(self.aug[idx], self.values[idx], 4)), at_node)
        return np.full(np.shape(np.asarray(x, dtype=np.float64)), float(slope))

    def basis(self, t) -> np.ndarray:
        """Cardinal values of the 34 augmented nodes at ``t``; columns 1..32 are the unknown nodal basis."""
        return cardinal_values(t, self.aug, self.aug_w)

    def basis_derivative(self, t, order: int = 1) -> np.ndarray:
        return cardinal_derivative(t, self.aug, self.aug_w, order)


class SquareTraces:
    """The four side traces of the unit square plus its four corner values.

    ``south`` and ``north`` are the unknown value traces (the completed ones); ``west`` and ``east`` are the
    prescribed Dirichlet data of the mixed partition ``M_sq``. All arrays hold the 32 Gauss values of their side.
    """

    def __init__(self, west, east, south, north, c00: float, c10: float, c01: float, c11: float):
        self.west = np.asarray(west, dtype=np.float64)
        self.east = np.asarray(east, dtype=np.float64)
        self.south = np.asarray(south, dtype=np.float64)
        self.north = np.asarray(north, dtype=np.float64)
        self.c00, self.c10, self.c01, self.c11 = float(c00), float(c10), float(c01), float(c11)

    def replace(self, **kwargs) -> SquareTraces:
        fields = dict(west=self.west, east=self.east, south=self.south, north=self.north,
                      c00=self.c00, c10=self.c10, c01=self.c01, c11=self.c11)
        fields.update(kwargs)
        return SquareTraces(**fields)


def gate(x, y):
    """``beta = 16 x(1 - x) y(1 - y)``: zero on ``dOmega``, positive inside (Table 11)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return 16.0 * x * (1.0 - x) * y * (1.0 - y)


def gate_partials(x, y):
    """``beta`` and its first and second partials, ``(beta, beta_x, beta_y, lap_beta)``.

    With ``beta = 16 x(1 - x) y(1 - y)``: ``beta_x = 16(1 - 2x) y(1 - y)``, ``beta_y = 16 x(1 - x)(1 - 2y)`` and
    ``lap_beta = -32 [x(1 - x) + y(1 - y)]``. These are the factors of the chain rule of eq. (79),
    ``lap(beta v) = beta lap(v) + 2 (beta_x v_x + beta_y v_y) + lap(beta) v``.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return (16.0 * x * (1.0 - x) * y * (1.0 - y),
            16.0 * (1.0 - 2.0 * x) * y * (1.0 - y),
            16.0 * x * (1.0 - x) * (1.0 - 2.0 * y),
            -32.0 * (x * (1.0 - x) + y * (1.0 - y)))


def gate_normal_derivative(x):
    """``d_n beta`` on the two horizontal sides: ``-16 x(1 - x)`` on both.

    ``beta`` vanishes on ``dOmega``, but its normal derivative does not: that is how the neural correction reaches
    the Neumann data, ``d_n u_theta = d_n L(z; d) + v_theta d_n beta`` (eq. 79).
    """
    x = np.asarray(x, dtype=np.float64)
    return -16.0 * x * (1.0 - x)


class SquareConstruction:
    """Trace basis, lift matrices and gate factors of the square construction, all linear in the unknown trace.

    The attributes below are the discretization of Sec. 5.1 (eqs. 71-79) for Appendix B.2:

    ``A``   ``(nA, m)``, ``A[a, j] = l_j(x_a)``; column ``j < n_side`` is the south nodal value ``j``, the next
            ``n_side`` columns are the north ones.
    ``l0``  ``(nA,)``, the lift at ``z = 0`` (the prescribed data only).
    ``dA``, ``dl0``  the same for the Laplacian ``Delta L``, column ``a`` of the interior Gauss grid.
    ``bA``, ``bn0``  the same for the normal derivative ``d_n L`` on the two Neumann sides (32 x 32 of Sec. 6).
    """

    def __init__(self, n_side: int = 32, n_tests: int = 64, n_boundary_quad: int = 400):
        self.n_side = int(n_side)
        self.n_tests = int(n_tests)
        self.n_boundary_quad = int(n_boundary_quad)
        self.nodes, self.weights = gauss_rule(self.n_side)
        self.aug = np.concatenate(([0.0], self.nodes, [1.0]))
        self.aug_w = barycentric_weights(self.aug)
        self.quad, self.quad_w = gauss_rule(self.n_boundary_quad)
        self.x_side, self.x_side_w = gauss_rule(self.n_side)
        # 2-D tensor Gauss grid (interior collocation points of the loss, Sec. B.2)
        self.X, self.Y = np.meshgrid(self.nodes, self.nodes, indexing="xy")
        self.grid_w = np.outer(self.weights, self.weights)
        self.x_grid = self.X.ravel()
        self.y_grid = self.Y.ravel()
        self.w_grid = self.grid_w.ravel()
        self.beta_grid = gate(self.x_grid, self.y_grid)
        self.beta_west = gate(np.zeros_like(self.quad), self.quad)
        self.beta_east = gate(np.ones_like(self.quad), self.quad)
        self.beta_south = gate(self.quad, np.zeros_like(self.quad))
        self.beta_north = gate(self.quad, np.ones_like(self.quad))

    # ---- side traces -------------------------------------------------------------------------------------------
    def traces_of(self, u: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> SquareTraces:
        """The traces of a callable ``u(x, y)``: nodal values on the four sides and the four corners."""
        t = self.nodes
        return SquareTraces(
            west=u(np.zeros_like(t), t), east=u(np.ones_like(t), t),
            south=u(t, np.zeros_like(t)), north=u(t, np.ones_like(t)),
            c00=float(u(0.0, 0.0)), c10=float(u(1.0, 0.0)), c01=float(u(0.0, 1.0)), c11=float(u(1.0, 1.0)),
        )

    def south(self, traces: SquareTraces) -> SideTrace:
        return SideTrace(self.nodes, self.weights, traces.south, traces.c00, traces.c10)

    def north(self, traces: SquareTraces) -> SideTrace:
        return SideTrace(self.nodes, self.weights, traces.north, traces.c01, traces.c11)

    def west(self, traces: SquareTraces) -> SideTrace:
        return SideTrace(self.nodes, self.weights, traces.west, traces.c00, traces.c01)

    def east(self, traces: SquareTraces) -> SideTrace:
        return SideTrace(self.nodes, self.weights, traces.east, traces.c10, traces.c11)

    # ---- the lift ----------------------------------------------------------------------------------------------
    def lift(self, x, y, traces: SquareTraces) -> np.ndarray:
        """``L[g](x, y)`` of eq. (116)."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        return ((1.0 - x) * self.west(traces)(y) + x * self.east(traces)(y)
                + (1.0 - y) * self.south(traces)(x) + y * self.north(traces)(x)
                - ((1.0 - x) * (1.0 - y) * traces.c00 + x * (1.0 - y) * traces.c10
                   + (1.0 - x) * y * traces.c01 + x * y * traces.c11))

    def lift_laplacian(self, x, y, traces: SquareTraces) -> np.ndarray:
        """``Delta L``: the bilinear corner term is harmonic, so only the side traces contribute (eq. 79)."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        return ((1.0 - x) * self.west(traces).derivative(y, 2) + x * self.east(traces).derivative(y, 2)
                + (1.0 - y) * self.south(traces).derivative(x, 2) + y * self.north(traces).derivative(x, 2))

    def lift_normal_derivative(self, x, side: str, traces: SquareTraces) -> np.ndarray:
        """``d_n L`` on the south (``y = 0``) or north (``y = 1``) side, outward normal included.

        Differentiating eq. (116) at the side and taking the outward normal::

            d_y L = (1 - x) gW'(y) + x gE'(y) - gS(x) + gN(x) + c_here(x) - c_there(x)

        with ``c_here``/``c_there`` the linear interpolants of the corner values of this side and of the other one
        (the sign of the corner block flips with the side, because the bilinear term is (1-x)(1-y)c00 + ...).
        """
        if side not in ("south", "north"):
            raise ValueError("side must be 'south' or 'north'")
        x = np.asarray(x, dtype=np.float64)
        y = 0.0 if side == "south" else 1.0
        across = ((1.0 - x) * self.west(traces).first_derivative(y, x)
                  + x * self.east(traces).first_derivative(y, x))
        here = (traces.c00, traces.c10) if side == "south" else (traces.c01, traces.c11)
        there = (traces.c01, traces.c11) if side == "south" else (traces.c00, traces.c10)
        corners = ((1.0 - x) * here[0] + x * here[1]) - ((1.0 - x) * there[0] + x * there[1])
        corners = corners if side == "south" else -corners     # d_y[(1 - y) ...] flips with the side
        dy = across - self.south(traces)(x) + self.north(traces)(x) + corners
        return -dy if side == "south" else dy

    # ---- the lifted matrices -----------------------------------------------------------------------------------
    def lift_matrices(self, traces_data: SquareTraces) -> dict[str, np.ndarray]:
        """``A, l0, dA, dl0, bA, bn0``: the lift and its Laplacian on the grid and ``d_n L`` on the two Neumann sides.

        ``traces_data`` carries the *prescribed* data (west, east, corners) and may hold any south/north values:
        they are dropped, because the unknown trace is the unknown ``z`` and the columns of ``A`` act on it.
        """
        x, y = self.x_grid, self.y_grid
        west, east = self.west(traces_data), self.east(traces_data)
        b_x = cardinal_values(x, self.aug, self.aug_w)
        b_x2 = cardinal_derivative(x, self.aug, self.aug_w, 2)

        # value basis of the south (1 - y) and north (y) nodal values, at the grid points
        A = np.zeros((x.size, 2 * self.n_side))
        A[:, : self.n_side] = (1.0 - y)[:, None] * b_x[:, 1:-1]
        A[:, self.n_side:] = y[:, None] * b_x[:, 1:-1]
        bilinear = ((1.0 - x) * (1.0 - y) * traces_data.c00 + x * (1.0 - y) * traces_data.c10
                    + (1.0 - x) * y * traces_data.c01 + x * y * traces_data.c11)
        l0 = ((1.0 - x) * west(y) + x * east(y)
              + (1.0 - y) * (b_x[:, 0] * traces_data.c00 + b_x[:, -1] * traces_data.c10)
              + y * (b_x[:, 0] * traces_data.c01 + b_x[:, -1] * traces_data.c11) - bilinear)

        dA = np.zeros((x.size, 2 * self.n_side))
        dA[:, : self.n_side] = (1.0 - y)[:, None] * b_x2[:, 1:-1]
        dA[:, self.n_side:] = y[:, None] * b_x2[:, 1:-1]
        dl0 = ((1.0 - x) * west.derivative(y, 2) + x * east.derivative(y, 2)
               + (1.0 - y) * (b_x2[:, 0] * traces_data.c00 + b_x2[:, -1] * traces_data.c10)
               + y * (b_x2[:, 0] * traces_data.c01 + b_x2[:, -1] * traces_data.c11))

        # d_n L on the Neumann sides, at the 32-node side rule of the loss (Sec. 6: 32 Gauss nodes per side)
        ts = self.nodes
        b_t = cardinal_values(ts, self.aug, self.aug_w)
        bA = np.zeros((ts.size * 2, 2 * self.n_side))
        bn0 = np.zeros(ts.size * 2)
        for k, (yy, sign) in enumerate(((0.0, -1.0), (1.0, 1.0))):
            sl = slice(k * ts.size, (k + 1) * ts.size)
            here = (traces_data.c00, traces_data.c10) if yy == 0.0 else (traces_data.c01, traces_data.c11)
            there = (traces_data.c01, traces_data.c11) if yy == 0.0 else (traces_data.c00, traces_data.c10)
            across = (1.0 - ts) * float(west.first_derivative(yy, ts[0:1])[0]) \
                + ts * float(east.first_derivative(yy, ts[-1:])[0])
            corners = ((1.0 - ts) * here[0] + ts * here[1]) - ((1.0 - ts) * there[0] + ts * there[1])
            bn0[sl] = sign * (across - sign * corners)
            # outward normal of the side times (-gS(x) + gN(x)): the unknown south values come first
            bA[sl, : self.n_side] = -sign * b_t[:, 1:-1]
            bA[sl, self.n_side:] = sign * b_t[:, 1:-1]
        return {"A": A, "l0": l0, "dA": dA, "dl0": dl0, "bA": bA, "bn0": bn0,
                "beta": self.beta_grid, "beta_side": np.concatenate(
                    (self.beta_south, self.beta_north))}
