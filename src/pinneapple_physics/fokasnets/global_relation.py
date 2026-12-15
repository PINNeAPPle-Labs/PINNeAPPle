"""The finite Global Relation of the square construction and its completion (FokasNets, Sec. 3.2-3.3 and App. B.2).

The Global Relation (eq. 14) tested against ``p = 128`` harmonic functions that vanish on the Dirichlet sides
(eq. 117) turns into the linear system of eq. (73)-(76)::

    r(z; theta, d) = K z - b + Q (R(u_A(z); lambda) - F),     u_A(z) = A z + a_theta,

with ``K`` the action of the unknown trace basis on the boundary integrals, ``Q`` the volume quadrature of the
tests, ``b`` the prescribed data, ``A`` the lift matrices of :mod:`pinneapple_physics.fokasnets.square` and
``a_theta`` everything in the lifted approximation that does not depend on ``z`` (initial/prescribed data plus the
gated neural correction).

The completion is a zero of the defining map ``C(z; theta, d)`` of eq. (42): rule (R) for a square system
(Newton) and rule (LS) for the rectangular one used on the square (Gauss-Newton on the least-squares objective,
followed by one Newton step on the stationarity condition ``Jr^T r = 0``, Sec. B.2).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .square import SquareConstruction, barycentric_weights, cardinal_values

__all__ = ["SquareCase", "SquareGlobalRelation", "CompletionResult", "CompletionRule"]


@dataclass(frozen=True)
class SquareCase:
    """A problem posed on the unit square with the mixed partition ``M_sq`` (eq. 96).

    ``source(x, y)`` is ``F``; ``reaction``, ``reaction_derivative`` and ``reaction_second`` are ``R``, ``R'`` and
    ``R''`` as callables of ``u``; ``exact`` and ``neumann`` are the manufactured solution and its prescribed flux on
    the two horizontal sides (``y = 0``, ``y = 1``), used for the targets and for the consistency check.
    """
    name: str
    source: object
    reaction: object
    reaction_derivative: object
    reaction_second: object
    exact: object | None = None
    neumann: object | None = None
    reference: str = ""


class CompletionRule:
    """The three completion rules of eq. (42)."""
    R = "R"      # root of the square Global Relation system (Newton)
    LS = "LS"    # nonlinear least squares: Gauss-Newton, then one Newton step on Jr^T r = 0
    P = "P"      # fixed compression, kept for callers that supply their own projector


@dataclass
class CompletionResult:
    """The completed coefficients and what the solve cost."""
    z: np.ndarray
    residual_norm: float
    iterations: int
    rule: str
    converged: bool


class SquareGlobalRelation:
    """Assembly (73)-(76), row scaling of App. B.2 and the completion solve of Sec. 3.3."""

    def __init__(self, construction: SquareConstruction, case: SquareCase, *, n_panel: int = 48):
        self.construction = construction
        self.case = case
        self.n_side = construction.n_side
        self.m = 2 * construction.n_side
        self.n_panel = int(n_panel)
        self.nu = np.arange(1, construction.n_tests + 1)
        self.test_kind = np.array(["c"] * construction.n_tests + ["s"] * construction.n_tests)[
            : 2 * construction.n_tests]
        self._build_volume_tables()
        self._build_system()
        self._build_targets()
        self._build_data()

    # ---- harmonic tests (eq. 117) -------------------------------------------------------------------------------
    def _test_y(self, nu, y, kind="c"):
        a = nu * np.pi * (np.asarray(y, dtype=np.float64) - 0.5)
        if kind == "c":
            return np.cosh(a) / np.cosh(nu * np.pi / 2)
        return np.sinh(a) / np.sinh(nu * np.pi / 2)

    def _test_y_derivative(self, nu, y, kind="c"):
        a = nu * np.pi * (np.asarray(y, dtype=np.float64) - 0.5)
        if kind == "c":
            return nu * np.pi * np.sinh(a) / np.cosh(nu * np.pi / 2)
        return nu * np.pi * np.cosh(a) / np.sinh(nu * np.pi / 2)

    # ---- volume quadrature of the tests against the sampled source (eq. 119) -------------------------------------
    def _panel_rule(self):
        nodes, weights = [], []
        edges = self.construction.aug
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            x, w = np.polynomial.legendre.leggauss(self.n_panel)
            nodes.append(0.5 * (b - a) * x + 0.5 * (a + b))
            weights.append(0.5 * (b - a) * w)
        return np.concatenate(nodes), np.concatenate(weights)

    def _build_volume_tables(self):
        c = self.construction
        q, wq = self._panel_rule()
        # the Lagrange basis of the 32 interior nodes (not the corner-pinned trace basis of the boundary terms):
        # the interpolant of the source through the grid is what Q integrates, and this basis reproduces a
        # constant, which the augmented one does not
        interior = barycentric_weights(c.nodes)
        basis = cardinal_values(q, c.nodes, interior)                     # (Nq, 32)
        self._qx, self._qw = q, wq
        self._basis_q = basis
        sine = np.sin(np.outer(self.nu, np.pi) * q[None, :])              # (64, Nq)
        self.Ix_basis = (sine * wq[None, :]) @ basis                      # (64, 32) boundary terms
        self.Ix = self.Ix_basis
        self.Iy_c = (self._test_y(self.nu[:, None], q[None, :], "c") * wq[None, :]) @ basis
        self.Iy_s = (self._test_y(self.nu[:, None], q[None, :], "s") * wq[None, :]) @ basis
        trace_basis = cardinal_values(q, c.aug, c.aug_w)[:, 1:-1]         # (Nq, 32) corner-pinned trace basis
        self.Ix_trace = (sine * wq[None, :]) @ trace_basis
        n = c.n_side
        self.Q = np.zeros((2 * self.nu.size, n * n))
        for k in range(self.nu.size):
            for j, kind_iy in ((0, self.Iy_c), (1, self.Iy_s)):
                iy = kind_iy[k]
                self.Q[j * self.nu.size + k] = np.outer(iy, self.Ix[k]).ravel()

    # ---- boundary quadrature of the tests (K and b) -------------------------------------------------------------
    def _build_system(self):
        """``K`` of eqs. (72)-(73): the tested boundary integral of the unknown value trace basis.

        The tests vanish on the Dirichlet sides, so the unknown flux there never enters (``B' = 0``, ``T = I``);
        what survives is ``K_kj = \\int_{dOmega} l_j d_n phi_k ds``, with ``d_n = -d_y`` on the south side and
        ``+d_y`` on the north one, and ``phi_k = sin(n pi x) C_n(y)``.
        """
        c = self.construction
        n = c.n_side
        K = np.zeros((2 * self.nu.size, self.m))
        for k, nu in enumerate(self.nu):
            for j, kind in ((0, "c"), (1, "s")):
                row = j * self.nu.size + k
                d0 = float(self._test_y_derivative(np.array([nu]), np.array([0.0]), kind)[0])
                d1 = float(self._test_y_derivative(np.array([nu]), np.array([1.0]), kind)[0])
                K[row, :n] = -d0 * self.Ix_trace[k]    # south: outward normal -e_y
                K[row, n:] = d1 * self.Ix_trace[k]     # north: outward normal +e_y
        self.K = K
        self.row_norm = np.linalg.norm(K, axis=1)

    def _build_targets(self):
        c = self.construction
        self.z_exact = None
        if self.case.exact is None:
            return
        traces = c.traces_of(self.case.exact)
        self.traces_exact = traces
        self.z_exact = np.concatenate((traces.south, traces.north))

    def _build_data(self):
        """``b`` of eq. (73): prescribed flux on the Neumann sides, Dirichlet data, and the corner values.

        ``b = \\int_{S,N} phi w_N ds - \\int_{W,E} g d_n phi ds + \\int_{S,N} t_corner d_n phi ds``, the last term
        being the corner values the side traces carry (the lift pins them, so they are data, not unknowns).
        """
        c = self.construction
        tq, wq = c.quad, c.quad_w
        if self.case.exact is None:
            raise ValueError("the square data require the exact solution or explicit boundary data")
        traces = c.traces_of(self.case.exact)
        self.traces_exact = traces
        gW, gE = c.west(traces)(tq), c.east(traces)(tq)
        lam = cardinal_values(tq, c.aug, c.aug_w)
        lam0, lam1 = lam[:, 0], lam[:, -1]
        corner_s = lam0 * traces.c00 + lam1 * traces.c10
        corner_n = lam0 * traces.c01 + lam1 * traces.c11
        w_south = np.asarray(self.case.neumann(tq, 0.0), dtype=np.float64)
        w_north = np.asarray(self.case.neumann(tq, 1.0), dtype=np.float64)
        b = np.zeros(2 * self.nu.size)
        for k, nu in enumerate(self.nu):
            for j, kind in ((0, "c"), (1, "s")):
                row = j * self.nu.size + k
                cy = self._test_y(np.array([nu]), tq, kind).reshape(-1)
                d0 = float(self._test_y_derivative(np.array([nu]), np.array([0.0]), kind)[0])
                d1 = float(self._test_y_derivative(np.array([nu]), np.array([1.0]), kind)[0])
                sine = np.sin(nu * np.pi * tq)
                c_at_0 = float(self._test_y(np.array([nu]), np.array([0.0]), kind)[0])
                c_at_1 = float(self._test_y(np.array([nu]), np.array([1.0]), kind)[0])
                b[row] += float(np.sum(wq * sine * (c_at_0 * w_south + c_at_1 * w_north)))
                b[row] += float(np.sum(wq * gW * nu * np.pi * cy))                 # -int_W gW (-d_x phi)
                b[row] -= float(np.sum(wq * gE * nu * np.pi * (-1.0) ** nu * cy))  # -int_E gE (+d_x phi)
                # the corner values are part of the unknown-side trace, so they enter with the sign of K
                b[row] += float(np.sum(wq * corner_s * d0 * sine))
                b[row] -= float(np.sum(wq * corner_n * d1 * sine))
        self.b = b
        self.K = self.K / self.row_norm[:, None]
        self.Q = self.Q / self.row_norm[:, None]
        self.b = self.b / self.row_norm

    # ---- the finite residual and its Jacobian (eqs. 76-77) ------------------------------------------------------
    def interior_source(self, u: np.ndarray) -> np.ndarray:
        """``q = R(u) - F`` at the 32 x 32 Gauss grid (flattened)."""
        x, y = self.construction.x_grid, self.construction.y_grid
        F = np.asarray(self.case.source(x, y), dtype=np.float64)
        return np.asarray(self.case.reaction(u), dtype=np.float64) - F

    def source_values(self) -> np.ndarray:
        return np.asarray(self.case.source(self.construction.x_grid, self.construction.y_grid), dtype=np.float64)

    def residual_from_values(self, z: np.ndarray, u_values: np.ndarray) -> np.ndarray:
        """``r = K z - b + Q (R(u_A) - F)`` for the sampled interior values ``u_A`` of the approximation."""
        return self.K @ z - self.b + self.Q @ self.interior_source(u_values)

    def jacobian_from_values(self, z: np.ndarray, u_values: np.ndarray, A: np.ndarray) -> np.ndarray:
        """``Jr = K + Q diag(R'(u_A)) A`` (eq. 77): the Gauss-Newton Jacobian of the residual in ``z``."""
        dR = np.asarray(self.case.reaction_derivative(u_values), dtype=np.float64)
        return self.K + self.Q @ (dR[:, None] * A)

    def hessian_correction(self, r: np.ndarray, u_values: np.ndarray, A: np.ndarray) -> np.ndarray:
        """``sum_k r_k Dz^2 r_k = A^T diag(R''(u_A) (Q^T r)) A``: the term (LS) adds in eq. (46)."""
        d2R = np.asarray(self.case.reaction_second(u_values), dtype=np.float64)
        weights = d2R * (self.Q.T @ r)
        return A.T @ (weights[:, None] * A)

    # ---- the completion ----------------------------------------------------------------------------------------
    def complete(self, z0: np.ndarray, u_values_of, *, rule: str = CompletionRule.LS, tol: float = 1e-12,
                 max_iter: int = 12) -> CompletionResult:
        """Solve ``C(z; theta, d) = 0`` for the coefficients of the unknown trace.

        ``u_values_of(z)`` returns the interior sampled values of the lifted approximation and the matrix ``A`` of
        the lift (``u_A = A z + a_theta`` frozen in the network weights), so the same routine serves the training
        loop and the time-stepping constructions.
        """
        z = np.asarray(z0, dtype=np.float64).copy()
        scale = max(1.0, float(np.linalg.norm(self.b)))
        iterations = 0
        for iterations in range(1, max_iter + 1):
            u, A = u_values_of(z)
            r = self.residual_from_values(z, u)
            norm = float(np.linalg.norm(r))
            if norm <= tol * scale:
                return CompletionResult(z, norm, iterations, rule, True)
            J = self.jacobian_from_values(z, u, A)
            step = np.linalg.solve(J, r) if rule == CompletionRule.R else np.linalg.lstsq(J, r, rcond=None)[0]
            z = z - step
        u, A = u_values_of(z)
        r = self.residual_from_values(z, u)
        if rule == CompletionRule.LS:
            # one Newton step on the stationarity condition Jr^T r = 0 (Sec. B.2), with the second-derivative term
            J = self.jacobian_from_values(z, u, A)
            try:
                z = z - np.linalg.solve(J.T @ J + self.hessian_correction(r, u, A), J.T @ r)
            except np.linalg.LinAlgError:  # pragma: no cover - a singular Hessian keeps the least-squares iterate
                pass
            u, _ = u_values_of(z)
            r = self.residual_from_values(z, u)
        norm = float(np.linalg.norm(r))
        return CompletionResult(z, norm, iterations, rule, norm <= tol * scale)

    # ---- the accuracy floor of the construction (Table 10) ------------------------------------------------------
    def trace_error_with_exact_solution(self) -> dict[str, float]:
        """The completion fed with the exact solution in the moments: the floor ``delta`` and ``cond(Jr)``.

        This is the check of App. B.2 and the last two columns of Table 10: insert the exact ``u*`` in the moments
        (the unknown trace never enters them), solve ``K z = b - Q (R(u*) - F)`` in the least-squares sense and
        compare ``z`` with the exact nodal values of the unknown trace.
        """
        if self.z_exact is None:
            raise ValueError("the case has no exact solution to compare with")
        u_star = np.asarray(self.case.exact(self.construction.x_grid, self.construction.y_grid), dtype=np.float64)
        rhs = self.b - self.Q @ self.interior_source(u_star)
        z, *_ = np.linalg.lstsq(self.K, rhs, rcond=None)
        A = self.construction.lift_matrices(self.traces_exact)["A"]
        J = self.jacobian_from_values(z, u_star, A)
        rel = float(np.linalg.norm(z - self.z_exact) / np.linalg.norm(self.z_exact))
        residual = float(np.linalg.norm(self.K @ self.z_exact - rhs) / np.linalg.norm(rhs))
        return {"trace_error": rel, "cond": float(np.linalg.cond(J)), "exact_residual": residual,
                "n": float(self.K.shape[0]), "m": float(self.K.shape[1])}
