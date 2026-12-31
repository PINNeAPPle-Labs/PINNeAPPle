"""Generalized inference-time PDE defect correction for additional PDE families (#3662, Pass 2).

Extends the 1-D semilinear parabolic defect correction engine in :mod:`.defect_correction`
to a shared outer Law-of-Defect driver (:func:`run_defect_correction`) and three new PDE
families:

1. :class:`Elliptic2DProblem`: 2-D variable-coefficient linear and semilinear elliptic PDEs
   ``-div(a(x, y) grad u) + c(u) - f(x, y) = 0`` (Dirichlet or periodic BCs).
2. :class:`Burgers1DProblem`: 1-D quasilinear viscous Burgers equation
   ``u_t + 0.5 (u^2)_x - nu u_xx - f(x, t) = 0`` (periodic or Dirichlet BCs).
3. :class:`CoupledReactionDiffusion1DProblem`: 2-species coupled nonlinear reaction-diffusion
   systems (FitzHugh-Nagumo, Gray-Scott, or custom) with full cross-species Jacobian coupling.

All families share the Pass 1 safeguards: exact signed equation-level defects, Newton and
SPD constrained normal-KKT (``"constrained_qp"``) formulations, sparse and matrix-free
Krylov solves (SciPy >= 1.10 compatible), trust-region scaling, Armijo backtracking,
admissibility enforcement before reporting convergence, safe fallback, and honest reference
evaluation via :func:`evaluate_defect_correction`.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg, gmres, splu, spsolve

from .defect_correction import (
    BoundaryKind,
    BoundarySpec,
    DefectComparisonResult,
    DefectConfig,
    DefectCorrectionResult,
    DefectDiagnostics,
    DefectIterationRecord,
    _build_prolongation_1d,
    _krylov_tol_kwargs,
    evaluate_defect_correction,
)

__all__ = [
    "BUILTIN_COUPLED_REACTIONS",
    "Burgers1DProblem",
    "CoupledReactionDiffusion1DProblem",
    "DefectProblemProtocol",
    "Elliptic2DProblem",
    "FrozenMultiFamilyCorrector",
    "run_defect_correction",
]


@runtime_checkable
class DefectProblemProtocol(Protocol):
    """Minimal contract any PDE family implements to use :func:`run_defect_correction`."""

    name: str
    bounds: tuple[float | None, float | None] | None

    @property
    def shape(self) -> tuple[int, ...]: ...

    def project_admissible(self, u: np.ndarray) -> np.ndarray: ...

    def compute_defect(
        self,
        u: np.ndarray,
        *,
        ic_weight: float = 1.0,
        bc_weight: float = 1.0,
    ) -> DefectDiagnostics: ...

    def solve_linear_defect(
        self,
        u: np.ndarray,
        defect: DefectDiagnostics,
        config: DefectConfig,
    ) -> tuple[np.ndarray, int, bool, str, str]:
        """Solve ``J(u) delta = -r(u)`` (or normal-KKT QP).

        Returns ``(delta, linear_iters, ok, solver_used, precond_used)``.
        """
        ...


def _bound_violation(
    u: np.ndarray,
    bounds: tuple[float | None, float | None] | None,
) -> float:
    if bounds is None:
        return 0.0
    lo, hi = bounds
    viol = 0.0
    if lo is not None:
        viol = max(viol, float(np.max(np.maximum(0.0, lo - u))))
    if hi is not None:
        viol = max(viol, float(np.max(np.maximum(0.0, u - hi))))
    return viol


def _clip_bounds(
    u: np.ndarray,
    bounds: tuple[float | None, float | None] | None,
) -> np.ndarray:
    if bounds is None:
        return u
    lo, hi = bounds
    return np.clip(u, lo, hi)


def _build_interior_prolongation_1d(m_fine: int) -> sparse.csc_matrix:
    """1-D linear prolongation on ``m_fine = 2 * m_coarse + 1`` homogeneous-Dirichlet interior nodes."""
    m_coarse = (m_fine - 1) // 2
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for j in range(m_coarse):
        f_center = 2 * j + 1
        rows.extend([f_center - 1, f_center, f_center + 1])
        cols.extend([j, j, j])
        vals.extend([0.5, 1.0, 0.5])
    return sparse.csc_matrix((vals, (rows, cols)), shape=(m_fine, m_coarse))


def _build_multigrid_hierarchy_2d(
    mat_csc: sparse.csc_matrix,
    ny: int,
    nx: int,
    kind: Literal["dirichlet", "interior", "periodic"],
    *,
    min_size: int = 5,
) -> list[tuple[sparse.csc_matrix, np.ndarray, sparse.csc_matrix | None, sparse.csc_matrix | None, Any]]:
    """Precompute Galerkin 2-D geometric multigrid levels ``(A, safe_diag, P, R, coarse_lu)``."""
    levels: list[
        tuple[sparse.csc_matrix, np.ndarray, sparse.csc_matrix | None, sparse.csc_matrix | None, Any]
    ] = []
    curr_mat = mat_csc
    cy, cx = ny, nx

    while True:
        diag = np.asarray(curr_mat.diagonal(), dtype=float)
        safe_diag = np.where(np.abs(diag) < 1e-10, np.where(diag >= 0.0, 1e-10, -1e-10), diag)
        if kind == "periodic":
            can_coarsen = min(cy, cx) > min_size and cy % 2 == 0 and cx % 2 == 0
        else:
            can_coarsen = min(cy, cx) > min_size and (cy - 1) % 2 == 0 and (cx - 1) % 2 == 0

        if not can_coarsen:
            try:
                coarse_lu = splu(curr_mat)
            except Exception:
                coarse_lu = None
            levels.append((curr_mat, safe_diag, None, None, coarse_lu))
            break

        if kind == "interior":
            py = _build_interior_prolongation_1d(cy)
            px = _build_interior_prolongation_1d(cx)
        else:
            py = _build_prolongation_1d(cy, kind)
            px = _build_prolongation_1d(cx, kind)
        prol = sparse.kron(py, px, format="csc")
        rest = (0.25 * prol.T).tocsc()
        levels.append((curr_mat, safe_diag, prol, rest, None))
        curr_mat = (rest @ curr_mat @ prol).tocsc()
        cy = py.shape[1]
        cx = px.shape[1]

    return levels


def _apply_multigrid_vcycle_2d(
    levels: list[
        tuple[sparse.csc_matrix, np.ndarray, sparse.csc_matrix | None, sparse.csc_matrix | None, Any]
    ],
    rhs: np.ndarray,
    level_idx: int = 0,
    *,
    omega: float = 2.0 / 3.0,
    nu_smooth: int = 2,
) -> np.ndarray:
    """Apply one symmetric Galerkin 2-D V-cycle from precomputed ``levels``."""
    mat, safe_diag, prol, rest, coarse_lu = levels[level_idx]
    if prol is None or rest is None:
        if coarse_lu is not None:
            return np.asarray(coarse_lu.solve(rhs), dtype=float)
        try:
            return np.asarray(spsolve(mat, rhs), dtype=float)
        except Exception:
            return rhs / safe_diag

    x = np.zeros_like(rhs, dtype=float)
    for _ in range(nu_smooth):
        x = x + omega * (rhs - np.asarray(mat @ x, dtype=float)) / safe_diag

    res_fine = rhs - np.asarray(mat @ x, dtype=float)
    res_coarse = np.asarray(rest @ res_fine, dtype=float)
    err_coarse = _apply_multigrid_vcycle_2d(
        levels, res_coarse, level_idx + 1, omega=omega, nu_smooth=nu_smooth
    )
    x = x + np.asarray(prol @ err_coarse, dtype=float)

    for _ in range(nu_smooth):
        x = x + omega * (rhs - np.asarray(mat @ x, dtype=float)) / safe_diag
    return x


def _apply_multigrid_cycles_2d(
    levels: list[
        tuple[sparse.csc_matrix, np.ndarray, sparse.csc_matrix | None, sparse.csc_matrix | None, Any]
    ],
    rhs: np.ndarray,
    *,
    n_cycles: int = 1,
) -> np.ndarray:
    """Apply ``n_cycles`` stationary 2-D V-cycles (preserving exact transpose symmetry)."""
    x = _apply_multigrid_vcycle_2d(levels, rhs)
    if n_cycles <= 1:
        return x
    mat0 = levels[0][0]
    for _ in range(n_cycles - 1):
        x = x + _apply_multigrid_vcycle_2d(levels, rhs - np.asarray(mat0 @ x, dtype=float))
    return x


def _solve_linear_operator_system(
    mat_csc: sparse.csc_matrix,
    rhs: np.ndarray,
    *,
    config: DefectConfig,
    row_weights: np.ndarray | None = None,
    mg_2d_spec: tuple[int, int, Literal["dirichlet", "interior", "periodic"], np.ndarray | None] | None = None,
) -> tuple[np.ndarray, int, bool, str, str]:
    """Solve ``A x = rhs`` (Newton) or ``(A^T W A + reg I) x = A^T W rhs`` (constrained_qp)."""
    n = mat_csc.shape[0]
    is_qp = config.formulation == "constrained_qp"
    solver_kind: Literal["sparse", "matrix_free"] = (
        "sparse" if config.linear_solver == "auto" else config.linear_solver
    )
    precond_kind = (
        "none"
        if solver_kind == "sparse"
        else ("jacobi" if config.preconditioner == "auto" else config.preconditioner)
    )
    if precond_kind == "multigrid" and mg_2d_spec is None:
        precond_kind = "jacobi"
    elif precond_kind not in ("none", "jacobi", "multigrid"):
        precond_kind = "jacobi"

    w = np.ones(n, dtype=float) if row_weights is None else np.asarray(row_weights, dtype=float)
    qp_reg = max(config.regularization, 1e-12) if is_qp else 0.0
    newton_reg = config.regularization if not is_qp else 0.0

    mat_eff = (
        (mat_csc + newton_reg * sparse.eye(n, format="csc")).tocsc()
        if newton_reg > 0.0
        else mat_csc
    )

    if solver_kind == "sparse":
        try:
            if is_qp:
                w_mat = sparse.diags(w, offsets=0, format="csc")
                normal_mat = (mat_eff.T @ w_mat @ mat_eff) + qp_reg * sparse.eye(n, format="csc")
                normal_rhs = mat_eff.T @ (w * rhs)
                sol = spsolve(normal_mat.tocsc(), normal_rhs)
            else:
                sol = spsolve(mat_eff, rhs)
            sol_arr = np.asarray(sol, dtype=float)
            return sol_arr, 1, bool(np.all(np.isfinite(sol_arr))), solver_kind, "none"
        except Exception:
            return np.zeros(n, dtype=float), 0, False, solver_kind, "none"

    # Matrix-free Krylov path using exact sparse matvec & transpose matvec
    mat_t = mat_eff.T.tocsc()

    def matvec_a(v: np.ndarray) -> np.ndarray:
        return np.asarray(mat_eff @ v, dtype=float)

    def rmatvec_a(v: np.ndarray) -> np.ndarray:
        return np.asarray(mat_t @ v, dtype=float)

    m_op: LinearOperator | None = None
    if precond_kind == "multigrid" and mg_2d_spec is not None:
        ny_mg, nx_mg, kind_mg, bnd_mask = mg_2d_spec
        if (
            kind_mg == "dirichlet"
            and bnd_mask is not None
            and np.any(bnd_mask)
            and ny_mg >= 4
            and nx_mg >= 4
        ):
            # Exact interior/boundary block factorization:
            # J = [[J_II, J_IB], [0, D_B]] so M_J^{-1} eliminates boundary rows exactly
            # and M_QP^{-1} = M_J^{-1} W^{-1} M_J^{-T} is guaranteed SPD for CG.
            int_idx = np.flatnonzero(~bnd_mask)
            bnd_idx = np.flatnonzero(bnd_mask)
            j_ii = mat_eff[int_idx, :][:, int_idx].tocsc()
            j_ib = mat_eff[int_idx, :][:, bnd_idx].tocsc()
            b_diag = np.asarray(mat_eff.diagonal(), dtype=float)[bnd_idx]
            safe_b = np.where(np.abs(b_diag) < 1e-10, 1.0, b_diag)
            levels_ii = _build_multigrid_hierarchy_2d(j_ii, ny_mg - 2, nx_mg - 2, "interior")

            if is_qp:
                j_ib_t = j_ib.T.tocsc()
                levels_ii_t = _build_multigrid_hierarchy_2d(
                    j_ii.T.tocsc(), ny_mg - 2, nx_mg - 2, "interior"
                )
                w_i = np.maximum(w[int_idx], 1e-12)
                w_b = np.maximum(w[bnd_idx], 1e-12)

                def _mg_qp_dirichlet(v: np.ndarray) -> np.ndarray:
                    y_i = _apply_multigrid_cycles_2d(levels_ii_t, v[int_idx], n_cycles=2)
                    y_b = (v[bnd_idx] - np.asarray(j_ib_t @ y_i, dtype=float)) / safe_b
                    z_i = y_i / w_i
                    z_b = y_b / w_b
                    out = np.empty(n, dtype=float)
                    x_b = z_b / safe_b
                    out[bnd_idx] = x_b
                    out[int_idx] = _apply_multigrid_cycles_2d(
                        levels_ii,
                        z_i - np.asarray(j_ib @ x_b, dtype=float),
                        n_cycles=2,
                    )
                    return out

                m_op = LinearOperator((n, n), matvec=_mg_qp_dirichlet, dtype=float)
            else:

                def _mg_newton_dirichlet(v: np.ndarray) -> np.ndarray:
                    out = np.empty(n, dtype=float)
                    x_b = v[bnd_idx] / safe_b
                    out[bnd_idx] = x_b
                    out[int_idx] = _apply_multigrid_vcycle_2d(
                        levels_ii, v[int_idx] - np.asarray(j_ib @ x_b, dtype=float)
                    )
                    return out

                m_op = LinearOperator((n, n), matvec=_mg_newton_dirichlet, dtype=float)
        else:
            levels_a = _build_multigrid_hierarchy_2d(mat_eff, ny_mg, nx_mg, kind_mg)
            if is_qp:
                levels_at = _build_multigrid_hierarchy_2d(mat_t, ny_mg, nx_mg, kind_mg)
                safe_w = np.maximum(w, 1e-12)

                def _mg_qp_full(v: np.ndarray) -> np.ndarray:
                    z = _apply_multigrid_cycles_2d(levels_at, v, n_cycles=2) / safe_w
                    return _apply_multigrid_cycles_2d(levels_a, z, n_cycles=2)

                m_op = LinearOperator((n, n), matvec=_mg_qp_full, dtype=float)
            else:
                m_op = LinearOperator(
                    (n, n), matvec=lambda v: _apply_multigrid_vcycle_2d(levels_a, v), dtype=float
                )
    elif precond_kind == "jacobi":
        if is_qp:
            col_sq = np.asarray(mat_eff.power(2).T @ w, dtype=float) + qp_reg
            safe_d = np.where(np.abs(col_sq) < 1e-10, 1e-10, col_sq)
            m_op = LinearOperator((n, n), matvec=lambda v: v / safe_d, dtype=float)
        else:
            diag = np.asarray(mat_eff.diagonal(), dtype=float)
            safe_d = np.where(np.abs(diag) < 1e-10, np.where(diag >= 0.0, 1e-10, -1e-10), diag)
            m_op = LinearOperator((n, n), matvec=lambda v: v / safe_d, dtype=float)

    iter_count = 0

    def _cb(_rk: Any) -> None:
        nonlocal iter_count
        iter_count += 1

    if is_qp:
        normal_op = LinearOperator(
            (n, n), matvec=lambda v: rmatvec_a(w * matvec_a(v)) + qp_reg * v, dtype=float
        )
        normal_rhs = rmatvec_a(w * rhs)
        sol_arr, info = cg(
            normal_op,
            normal_rhs,
            M=m_op,
            atol=1e-14,
            maxiter=config.krylov_maxiter,
            callback=_cb,
            **_krylov_tol_kwargs(cg, config.krylov_tol),
        )
    else:
        lin_op = LinearOperator((n, n), matvec=matvec_a, dtype=float)
        sol_arr, info = gmres(
            lin_op,
            rhs,
            M=m_op,
            atol=1e-14,
            maxiter=config.krylov_maxiter,
            callback=_cb,
            callback_type="legacy",
            **_krylov_tol_kwargs(gmres, config.krylov_tol),
        )

    sol_arr = np.asarray(sol_arr, dtype=float)
    ok = bool(info == 0 and np.all(np.isfinite(sol_arr)))
    return sol_arr, max(iter_count, 1), ok, solver_kind, precond_kind


def run_defect_correction(
    problem: DefectProblemProtocol,
    u_init: np.ndarray,
    config: DefectConfig | None = None,
) -> DefectCorrectionResult:
    """Unified inference-time physics-constrained defect correction loop for any PDE family.

    Enforces admissibility before reporting convergence, adaptive trust-region scaling,
    Armijo backtracking damping, and safe fallback to the best accepted state.
    """
    cfg = config or DefectConfig()
    t_start = time.perf_counter()

    u0_pred = np.asarray(u_init, dtype=float).copy()
    if u0_pred.shape != problem.shape:
        raise ValueError(f"u_init shape {u0_pred.shape} does not match problem grid {problem.shape}")
    if not np.all(np.isfinite(u0_pred)):
        raise ValueError("u_init contains non-finite values (NaN or Inf)")

    ic_w = cfg.ic_weight if cfg.enforce_ic else 0.0
    bc_w = cfg.bc_weight if cfg.enforce_bc else 0.0

    initial_defect = problem.compute_defect(u0_pred, ic_weight=ic_w, bc_weight=bc_w)
    r0 = initial_defect.total_residual

    def _is_admissible(defect: DefectDiagnostics) -> bool:
        if not cfg.enforce_bounds or problem.bounds is None:
            return True
        return defect.bound_violation <= 0.0

    best_u = u0_pred.copy()
    best_defect = initial_defect
    curr_u = u0_pred.copy()
    curr_defect = initial_defect

    residual_history: list[float] = [r0]
    pde_residual_history: list[float] = [initial_defect.pde_rms]
    history: list[DefectIterationRecord] = []

    converged = (r0 <= cfg.abs_tol) and _is_admissible(initial_defect)
    stalled = False
    fallback_triggered = False
    stall_reason = ""
    accepted_iters = 0
    attempted_iters = 0
    trust_radius = cfg.trust_radius
    solver_used = cfg.linear_solver
    precond_used = cfg.preconditioner

    if not _is_admissible(initial_defect) and cfg.max_iter > 0:
        curr_u = problem.project_admissible(u0_pred)
        curr_defect = problem.compute_defect(curr_u, ic_weight=ic_w, bc_weight=bc_w)
        best_u = curr_u.copy()
        best_defect = curr_defect
        if curr_defect.total_residual <= cfg.abs_tol and _is_admissible(curr_defect):
            accepted_iters = 1
            attempted_iters = 1
            residual_history.append(curr_defect.total_residual)
            pde_residual_history.append(curr_defect.pde_rms)
            step_proj = curr_u - u0_pred
            history.append(
                DefectIterationRecord(
                    iteration=1,
                    total_residual=curr_defect.total_residual,
                    pde_rms=curr_defect.pde_rms,
                    ic_rms=curr_defect.ic_rms,
                    bc_rms=curr_defect.bc_rms,
                    step_norm_l2=float(np.linalg.norm(step_proj)),
                    step_norm_linf=float(np.max(np.abs(step_proj))),
                    damping=1.0,
                    trust_radius=trust_radius,
                    accepted=True,
                    linear_iters=0,
                )
            )
            converged = True

    r_ref = max(r0, curr_defect.total_residual)

    if not converged and cfg.max_iter > 0:
        for k in range(1, cfg.max_iter + 1):
            attempted_iters = k
            delta, lin_iters, ok, solver_used, precond_used = problem.solve_linear_defect(
                curr_u, curr_defect, cfg
            )

            if not ok or not np.all(np.isfinite(delta)):
                stalled = True
                fallback_triggered = True
                stall_reason = f"linear defect solve failed or returned non-finite step at iter {k}"
                history.append(
                    DefectIterationRecord(
                        iteration=k,
                        total_residual=curr_defect.total_residual,
                        pde_rms=curr_defect.pde_rms,
                        ic_rms=curr_defect.ic_rms,
                        bc_rms=curr_defect.bc_rms,
                        step_norm_l2=0.0,
                        step_norm_linf=0.0,
                        damping=0.0,
                        trust_radius=trust_radius,
                        accepted=False,
                        linear_iters=lin_iters,
                    )
                )
                break

            raw_linf = float(np.max(np.abs(delta)))
            if raw_linf <= cfg.step_tol:
                converged = _is_admissible(curr_defect) and (
                    curr_defect.total_residual <= max(cfg.abs_tol, cfg.rel_tol * r_ref)
                )
                if not converged:
                    stalled = True
                    stall_reason = f"step norm {raw_linf:.3e} below step_tol before residual target"
                break

            if raw_linf > trust_radius:
                delta = delta * (trust_radius / raw_linf)

            accepted = False
            chosen_alpha = 0.0
            cand_u = curr_u
            cand_defect = curr_defect
            curr_res = curr_defect.total_residual

            alpha = 1.0
            for _bt in range(cfg.max_backtracks + 1):
                trial = curr_u + alpha * delta
                if cfg.enforce_bounds and problem.bounds is not None:
                    trial = problem.project_admissible(trial)
                if np.all(np.isfinite(trial)):
                    trial_defect = problem.compute_defect(trial, ic_weight=ic_w, bc_weight=bc_w)
                    trial_res = trial_defect.total_residual
                    armijo_rhs = (1.0 - cfg.armijo_c1 * alpha) * curr_res
                    if np.isfinite(trial_res) and (
                        trial_res <= armijo_rhs
                        or (_bt == cfg.max_backtracks and trial_res < curr_res)
                    ):
                        accepted = True
                        chosen_alpha = alpha
                        cand_u = trial
                        cand_defect = trial_defect
                        break
                alpha *= cfg.damping_factor

            if not accepted:
                trust_radius = max(cfg.min_trust_radius, trust_radius * cfg.damping_factor)
                fallback_triggered = True
                stalled = True
                stall_reason = (
                    f"backtracking failed to decrease residual at iter {k} "
                    f"(residual={curr_res:.3e}); reverted to best accepted state"
                )
                history.append(
                    DefectIterationRecord(
                        iteration=k,
                        total_residual=curr_res,
                        pde_rms=curr_defect.pde_rms,
                        ic_rms=curr_defect.ic_rms,
                        bc_rms=curr_defect.bc_rms,
                        step_norm_l2=0.0,
                        step_norm_linf=0.0,
                        damping=0.0,
                        trust_radius=trust_radius,
                        accepted=False,
                        linear_iters=lin_iters,
                    )
                )
                break

            step_applied = cand_u - curr_u
            step_l2 = float(np.linalg.norm(step_applied))
            step_linf = float(np.max(np.abs(step_applied)))
            rel_progress = (curr_res - cand_defect.total_residual) / max(curr_res, 1e-30)

            curr_u = cand_u
            curr_defect = cand_defect
            accepted_iters += 1
            residual_history.append(curr_defect.total_residual)
            pde_residual_history.append(curr_defect.pde_rms)

            if curr_defect.total_residual < best_defect.total_residual:
                best_u = curr_u.copy()
                best_defect = curr_defect

            if chosen_alpha == 1.0 and curr_defect.total_residual <= 0.5 * curr_res:
                trust_radius = min(cfg.max_trust_radius, 1.5 * trust_radius)
            elif chosen_alpha < 1.0:
                trust_radius = max(cfg.min_trust_radius, 0.5 * chosen_alpha * trust_radius)

            history.append(
                DefectIterationRecord(
                    iteration=k,
                    total_residual=curr_defect.total_residual,
                    pde_rms=curr_defect.pde_rms,
                    ic_rms=curr_defect.ic_rms,
                    bc_rms=curr_defect.bc_rms,
                    step_norm_l2=step_l2,
                    step_norm_linf=step_linf,
                    damping=chosen_alpha,
                    trust_radius=trust_radius,
                    accepted=True,
                    linear_iters=lin_iters,
                )
            )

            if _is_admissible(curr_defect) and (
                curr_defect.total_residual <= cfg.abs_tol
                or (r_ref > 0.0 and curr_defect.total_residual / r_ref <= cfg.rel_tol)
            ):
                converged = True
                break

            if rel_progress < cfg.min_relative_progress:
                stalled = True
                stall_reason = (
                    f"residual progress stalled at iter {k} "
                    f"(relative drop {rel_progress:.2e} < {cfg.min_relative_progress:.2e})"
                )
                break

            if trust_radius <= cfg.min_trust_radius:
                stalled = True
                stall_reason = f"trust radius reached minimum {cfg.min_trust_radius:.2e} at iter {k}"
                break

        if not converged and not stalled and attempted_iters >= cfg.max_iter:
            if best_defect.total_residual >= (1.0 - cfg.min_relative_progress) * r0:
                stalled = True
                stall_reason = f"no meaningful residual reduction within max_iter={cfg.max_iter}"

    if curr_defect.total_residual > best_defect.total_residual:
        curr_u = best_u
        curr_defect = best_defect
        fallback_triggered = True

    diff = curr_u - u0_pred
    init_norm = float(np.linalg.norm(u0_pred))
    corr_l2 = float(np.linalg.norm(diff) / max(init_norm, 1e-12))
    corr_linf = float(np.max(np.abs(diff)))
    elapsed = time.perf_counter() - t_start

    return DefectCorrectionResult(
        u_initial=u0_pred,
        u_corrected=curr_u,
        initial_defect=initial_defect,
        final_defect=curr_defect,
        residual_history=residual_history,
        pde_residual_history=pde_residual_history,
        history=history,
        iterations=accepted_iters,
        attempted_iterations=attempted_iters,
        converged=converged,
        stalled=stalled,
        fallback_triggered=fallback_triggered,
        stall_reason=stall_reason,
        correction_norm_l2=corr_l2,
        correction_norm_linf=corr_linf,
        correction_time_s=elapsed,
        linear_solver_used=solver_used,
        formulation_used=cfg.formulation,
        preconditioner_used=precond_used,
    )


# ===========================================================================
# Family 1: 2-D Variable-Coefficient Linear / Semilinear Elliptic PDE
# ===========================================================================


@dataclass
class Elliptic2DProblem:
    """2-D variable-coefficient elliptic PDE ``-div(a(x, y) grad u) + c(u) - f(x, y) = 0``.

    Discretized with conservative face-averaged 5-point finite volumes on a uniform
    ``(ny, nx)`` tensor grid. Supports Dirichlet boundaries (exact boundary value array or
    scalar) and periodic boundaries (requires positive ``c'(u)`` or Helmholtz shift for
    uniqueness).
    """

    x: np.ndarray
    y: np.ndarray
    forcing: np.ndarray
    diffusivity: float | np.ndarray = 1.0
    reaction: Callable[[np.ndarray], np.ndarray] | None = None
    reaction_prime: Callable[[np.ndarray], np.ndarray] | None = None
    boundary_kind: Literal["dirichlet", "periodic"] = "dirichlet"
    boundary_values: float | np.ndarray = 0.0
    bounds: tuple[float | None, float | None] | None = None
    name: str = "elliptic_2d"

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=float)
        self.y = np.asarray(self.y, dtype=float)
        if self.x.ndim != 1 or len(self.x) < 4 or self.y.ndim != 1 or len(self.y) < 4:
            raise ValueError("x and y must be 1-D arrays with at least 4 points each")
        dx_arr, dy_arr = np.diff(self.x), np.diff(self.y)
        if np.any(dx_arr <= 0) or np.any(dy_arr <= 0):
            raise ValueError("x and y must be strictly increasing")
        self.dx = float(dx_arr[0])
        self.dy = float(dy_arr[0])
        if not np.allclose(dx_arr, self.dx, rtol=1e-4, atol=1e-10) or not np.allclose(
            dy_arr, self.dy, rtol=1e-4, atol=1e-10
        ):
            raise ValueError("x and y must be uniform grids")

        ny, nx = len(self.y), len(self.x)
        self.forcing = np.asarray(self.forcing, dtype=float)
        if self.forcing.shape != (ny, nx):
            raise ValueError(f"forcing shape {self.forcing.shape} != {(ny, nx)}")

        if np.isscalar(self.diffusivity):
            self._a = np.full((ny, nx), float(self.diffusivity), dtype=float)
        else:
            self._a = np.asarray(self.diffusivity, dtype=float)
            if self._a.shape != (ny, nx):
                raise ValueError(f"diffusivity shape {self._a.shape} != {(ny, nx)}")
        if np.any(self._a <= 0.0):
            raise ValueError("diffusivity a(x, y) must be strictly positive")

        if self.boundary_kind not in ("dirichlet", "periodic"):
            raise ValueError("boundary_kind must be 'dirichlet' or 'periodic'")
        if np.isscalar(self.boundary_values):
            self._bc_grid = np.full((ny, nx), float(self.boundary_values), dtype=float)
        else:
            self._bc_grid = np.asarray(self.boundary_values, dtype=float)
            if self._bc_grid.shape != (ny, nx):
                raise ValueError(f"boundary_values shape {self._bc_grid.shape} != {(ny, nx)}")

        if self.reaction is None:
            self._c_fn: Callable[[np.ndarray], np.ndarray] = lambda u: np.zeros_like(u, dtype=float)
            self._cp_fn: Callable[[np.ndarray], np.ndarray] = lambda u: np.zeros_like(u, dtype=float)
        else:
            c_fn = self.reaction
            self._c_fn = c_fn
            if self.reaction_prime is not None:
                self._cp_fn = self.reaction_prime
            else:

                def _fd_cp(u: np.ndarray) -> np.ndarray:
                    eps = 1e-6 * np.maximum(1.0, np.abs(u))
                    return (c_fn(u + eps) - c_fn(u - eps)) / (2.0 * eps)

                self._cp_fn = _fd_cp

        self._boundary_mask = np.zeros((ny, nx), dtype=bool)
        if self.boundary_kind == "dirichlet":
            self._boundary_mask[0, :] = True
            self._boundary_mask[-1, :] = True
            self._boundary_mask[:, 0] = True
            self._boundary_mask[:, -1] = True

        self._div_grad_csc = self._build_elliptic_operator()

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.y), len(self.x))

    def project_admissible(self, u: np.ndarray) -> np.ndarray:
        return _clip_bounds(u, self.bounds)

    def _build_elliptic_operator(self) -> sparse.csc_matrix:
        """Assemble sparse matrix for ``-div(a grad u)`` (zero rows on Dirichlet boundary)."""
        ny, nx = self.shape
        n = ny * nx
        inv_dx2 = 1.0 / (self.dx * self.dx)
        inv_dy2 = 1.0 / (self.dy * self.dy)
        a = self._a

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []

        for j in range(ny):
            for i in range(nx):
                idx = j * nx + i
                if self._boundary_mask[j, i]:
                    continue
                im = (i - 1) % nx
                ip = (i + 1) % nx
                jm = (j - 1) % ny
                jp = (j + 1) % ny

                ae = 0.5 * (a[j, i] + a[j, ip]) * inv_dx2
                aw = 0.5 * (a[j, i] + a[j, im]) * inv_dx2
                an = 0.5 * (a[j, i] + a[jp, i]) * inv_dy2
                as_ = 0.5 * (a[j, i] + a[jm, i]) * inv_dy2

                rows.extend([idx, idx, idx, idx, idx])
                cols.extend([idx, j * nx + ip, j * nx + im, jp * nx + i, jm * nx + i])
                vals.extend([ae + aw + an + as_, -ae, -aw, -an, -as_])

        return sparse.csc_matrix((vals, (rows, cols)), shape=(n, n))

    def compute_defect(
        self,
        u: np.ndarray,
        *,
        ic_weight: float = 1.0,
        bc_weight: float = 1.0,
    ) -> DefectDiagnostics:
        del ic_weight  # steady elliptic problem has no initial condition
        u_arr = np.asarray(u, dtype=float)
        if u_arr.shape != self.shape:
            raise ValueError(f"u shape {u_arr.shape} != {self.shape}")

        u_flat = u_arr.ravel()
        elliptic_term = np.asarray(self._div_grad_csc @ u_flat, dtype=float).reshape(self.shape)
        pde_defect = elliptic_term + self._c_fn(u_arr) - self.forcing

        if self.boundary_kind == "dirichlet":
            bc_diff = u_arr[self._boundary_mask] - self._bc_grid[self._boundary_mask]
            pde_defect[self._boundary_mask] = 0.0
            interior = pde_defect[~self._boundary_mask]
            bc_rms = float(np.sqrt(np.mean(bc_diff**2)))
            bc_linf = float(np.max(np.abs(bc_diff)))
            bc_defect = bc_diff
        else:
            interior = pde_defect
            bc_rms = 0.0
            bc_linf = 0.0
            bc_defect = np.zeros(0, dtype=float)

        pde_rms = float(np.sqrt(np.mean(interior**2)))
        pde_linf = float(np.max(np.abs(interior)))
        merit_bc_w = bc_weight if self.boundary_kind == "dirichlet" else 0.0
        total_res = float(np.sqrt(pde_rms**2 + merit_bc_w * bc_rms**2))

        return DefectDiagnostics(
            pde_defect=pde_defect,
            ic_defect=np.zeros(0, dtype=float),
            bc_defect=bc_defect,
            pde_rms=pde_rms,
            pde_linf=pde_linf,
            ic_rms=0.0,
            ic_linf=0.0,
            bc_rms=bc_rms,
            bc_linf=bc_linf,
            total_residual=total_res,
            bound_violation=_bound_violation(u_arr, self.bounds),
        )

    def build_jacobian(self, u: np.ndarray, *, enforce_bc: bool = True) -> sparse.csc_matrix:
        """Assemble exact sparse Jacobian ``J(u)`` (identity rows on Dirichlet boundary).

        Dirichlet boundary rows always retain identity entries so the linear system stays
        non-singular when ``enforce_bc=False``; pairing with zero boundary RHS keeps the
        surrogate's boundary values fixed while correcting the interior PDE defect.
        """
        del enforce_bc
        u_arr = np.asarray(u, dtype=float)
        cp = self._cp_fn(u_arr).ravel()
        mask_flat = self._boundary_mask.ravel()
        diag_vals = cp.copy()
        if self.boundary_kind == "dirichlet":
            diag_vals[mask_flat] = 1.0
        return (self._div_grad_csc + sparse.diags(diag_vals, offsets=0, format="csc")).tocsc()

    def solve_linear_defect(
        self,
        u: np.ndarray,
        defect: DefectDiagnostics,
        config: DefectConfig,
    ) -> tuple[np.ndarray, int, bool, str, str]:
        u_arr = np.asarray(u, dtype=float)
        rhs = -defect.pde_defect.copy()
        mask = self._boundary_mask
        ny, nx = self.shape

        if self.boundary_kind == "dirichlet" and not config.enforce_bc:
            # Eliminate fixed Dirichlet boundary DOFs from the solve so boundary values
            # stay strictly unchanged (zero drift even under regularized constrained_qp).
            # Precedence: when enforce_bounds=True and an initial boundary value already
            # lies outside problem.bounds, run_defect_correction clips the initial state
            # into problem.bounds first; subsequent steps preserve that projected boundary.
            jac_full = self.build_jacobian(u_arr, enforce_bc=False)
            int_idx = np.flatnonzero(~mask.ravel())
            j_ii = jac_full[int_idx, :][:, int_idx].tocsc()
            rhs_i = rhs.ravel()[int_idx]
            sol_i, lin_iters, ok, solver_used, precond_used = _solve_linear_operator_system(
                j_ii,
                rhs_i,
                config=config,
                row_weights=np.ones(int_idx.size, dtype=float),
                mg_2d_spec=(ny - 2, nx - 2, "interior", None),
            )
            sol_flat = np.zeros(u_arr.size, dtype=float)
            sol_flat[int_idx] = sol_i
            return sol_flat.reshape(self.shape), lin_iters, ok, solver_used, precond_used

        row_weights = np.ones(u_arr.size, dtype=float)
        if self.boundary_kind == "dirichlet":
            rhs[mask] = self._bc_grid[mask] - u_arr[mask]
            row_weights[mask.ravel()] = max(config.bc_weight, 1.0)

        jac = self.build_jacobian(u_arr, enforce_bc=config.enforce_bc)
        bnd_mask = mask.ravel() if self.boundary_kind == "dirichlet" else None
        sol_flat, lin_iters, ok, solver_used, precond_used = _solve_linear_operator_system(
            jac,
            rhs.ravel(),
            config=config,
            row_weights=row_weights,
            mg_2d_spec=(ny, nx, self.boundary_kind, bnd_mask),
        )
        return sol_flat.reshape(self.shape), lin_iters, ok, solver_used, precond_used


# ===========================================================================
# Family 2: 1-D Quasilinear Viscous Burgers Equation
# ===========================================================================


@dataclass
class Burgers1DProblem:
    """1-D viscous Burgers equation ``u_t + 0.5 (u^2)_x - nu u_xx - f(x, t) = 0``.

    Conservative central-flux spatial discretization with theta-scheme in time
    (``theta=0.5`` Crank-Nicolson by default) and exact Fréchet derivative of the
    nonlinear convection flux ``D_u[0.5 (u^2)_x] delta = (u * delta)_x``.
    """

    x: np.ndarray
    t: np.ndarray
    u0: np.ndarray
    viscosity: float = 0.01
    forcing: np.ndarray | None = None
    boundary: BoundarySpec = field(default_factory=BoundarySpec)
    theta: float = 0.5
    bounds: tuple[float | None, float | None] | None = None
    name: str = "burgers_1d"

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=float)
        self.t = np.asarray(self.t, dtype=float)
        self.u0 = np.asarray(self.u0, dtype=float)
        if self.x.ndim != 1 or len(self.x) < 4:
            raise ValueError("x must be a 1-D array with at least 4 points")
        if self.t.ndim != 1 or len(self.t) < 2:
            raise ValueError("t must be a 1-D array with at least 2 time levels")
        if self.u0.shape != self.x.shape:
            raise ValueError("u0 shape must match x shape")
        if self.viscosity < 0.0:
            raise ValueError("viscosity must be non-negative")
        if not (0.0 < self.theta <= 1.0):
            raise ValueError("theta must be in (0, 1]")
        if self.boundary.kind not in ("periodic", "dirichlet"):
            raise ValueError("Burgers1DProblem supports 'periodic' or 'dirichlet' boundaries")

        dx_arr, dt_arr = np.diff(self.x), np.diff(self.t)
        if np.any(dx_arr <= 0) or np.any(dt_arr <= 0):
            raise ValueError("x and t must be strictly increasing")
        self.dx = float(dx_arr[0])
        if not np.allclose(dx_arr, self.dx, rtol=1e-4, atol=1e-10):
            raise ValueError("x must be uniform")
        self.dt = dt_arr

        nt, nx = len(self.t), len(self.x)
        if self.forcing is None:
            self._forcing = np.zeros((nt, nx), dtype=float)
        else:
            self._forcing = np.asarray(self.forcing, dtype=float)
            if self._forcing.shape != (nt, nx):
                raise ValueError(f"forcing shape {self._forcing.shape} != {(nt, nx)}")

        if self.boundary.kind == "dirichlet":
            self._bc_left = self._eval_bc(self.boundary.left, self.t)
            self._bc_right = self._eval_bc(self.boundary.right, self.t)
        else:
            self._bc_left = np.zeros(nt, dtype=float)
            self._bc_right = np.zeros(nt, dtype=float)

        self._lap_csc, self._grad_csc = self._build_operators(nx, self.dx, self.boundary.kind)

    @staticmethod
    def _eval_bc(val: Any, t: np.ndarray) -> np.ndarray:
        arr = np.asarray(val(t) if callable(val) else val, dtype=float)
        return np.full(t.shape, float(arr), dtype=float) if arr.ndim == 0 else arr

    @staticmethod
    def _build_operators(
        nx: int, dx: float, kind: BoundaryKind
    ) -> tuple[sparse.csc_matrix, sparse.csc_matrix]:
        inv_dx2 = 1.0 / (dx * dx)
        inv_2dx = 1.0 / (2.0 * dx)

        main = np.full(nx, -2.0 * inv_dx2, dtype=float)
        off = np.full(nx - 1, inv_dx2, dtype=float)
        lap = sparse.diags([off, main, off], offsets=[-1, 0, 1], format="lil")

        grad = sparse.diags(
            [np.full(nx - 1, -inv_2dx), np.full(nx - 1, inv_2dx)], offsets=[-1, 1], format="lil"
        )
        if kind == "periodic":
            lap[0, nx - 1] = inv_dx2
            lap[nx - 1, 0] = inv_dx2
            grad[0, nx - 1] = -inv_2dx
            grad[nx - 1, 0] = inv_2dx
        else:  # dirichlet: zero boundary rows
            lap[0, :] = 0.0
            lap[nx - 1, :] = 0.0
            grad[0, :] = 0.0
            grad[nx - 1, :] = 0.0
        return lap.tocsc(), grad.tocsc()

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.t), len(self.x))

    def project_admissible(self, u: np.ndarray) -> np.ndarray:
        return _clip_bounds(u, self.bounds)

    def _spatial_rhs(self, u_slice: np.ndarray, time_idx: int) -> np.ndarray:
        conv = 0.5 * np.asarray(self._grad_csc @ (u_slice**2), dtype=float)
        diff = self.viscosity * np.asarray(self._lap_csc @ u_slice, dtype=float)
        return diff - conv + self._forcing[time_idx]

    def _spatial_jacobian(self, u_slice: np.ndarray) -> sparse.csc_matrix:
        """Fréchet derivative ``d/du [nu L u - 0.5 D_x(u^2)] = nu L - D_x diag(u)``."""
        return (self.viscosity * self._lap_csc - self._grad_csc @ sparse.diags(u_slice, format="csc")).tocsc()

    def compute_defect(
        self,
        u: np.ndarray,
        *,
        ic_weight: float = 1.0,
        bc_weight: float = 1.0,
    ) -> DefectDiagnostics:
        u_arr = np.asarray(u, dtype=float)
        if u_arr.shape != self.shape:
            raise ValueError(f"u shape {u_arr.shape} != {self.shape}")
        nt, _ = self.shape
        ic_defect = u_arr[0] - self.u0

        bc_defect = np.zeros((nt, 2), dtype=float)
        if self.boundary.kind == "dirichlet":
            bc_defect[:, 0] = u_arr[:, 0] - self._bc_left
            bc_defect[:, 1] = u_arr[:, -1] - self._bc_right

        rhs_all = np.stack([self._spatial_rhs(u_arr[n], n) for n in range(nt)], axis=0)
        dt = self.dt[:, None]
        pde_defect = (u_arr[1:] - u_arr[:-1]) / dt - (
            self.theta * rhs_all[1:] + (1.0 - self.theta) * rhs_all[:-1]
        )
        if self.boundary.kind == "dirichlet":
            pde_defect[:, 0] = 0.0
            pde_defect[:, -1] = 0.0
            interior = pde_defect[:, 1:-1]
        else:
            interior = pde_defect

        pde_rms = float(np.sqrt(np.mean(interior**2)))
        pde_linf = float(np.max(np.abs(interior)))
        ic_rms = float(np.sqrt(np.mean(ic_defect**2)))
        ic_linf = float(np.max(np.abs(ic_defect)))
        bc_rms = float(np.sqrt(np.mean(bc_defect**2))) if self.boundary.kind == "dirichlet" else 0.0
        bc_linf = float(np.max(np.abs(bc_defect))) if self.boundary.kind == "dirichlet" else 0.0
        merit_bc_w = bc_weight if self.boundary.kind == "dirichlet" else 0.0
        total_res = float(np.sqrt(pde_rms**2 + ic_weight * ic_rms**2 + merit_bc_w * bc_rms**2))

        return DefectDiagnostics(
            pde_defect=pde_defect,
            ic_defect=ic_defect,
            bc_defect=bc_defect,
            pde_rms=pde_rms,
            pde_linf=pde_linf,
            ic_rms=ic_rms,
            ic_linf=ic_linf,
            bc_rms=bc_rms,
            bc_linf=bc_linf,
            total_residual=total_res,
            bound_violation=_bound_violation(u_arr, self.bounds),
        )

    def solve_linear_defect(
        self,
        u: np.ndarray,
        defect: DefectDiagnostics,
        config: DefectConfig,
    ) -> tuple[np.ndarray, int, bool, str, str]:
        nt, nx = self.shape
        delta = np.zeros((nt, nx), dtype=float)
        is_dir = self.boundary.kind == "dirichlet" and config.enforce_bc
        if config.enforce_ic:
            delta[0] = -defect.ic_defect
        if is_dir:
            delta[0, 0] = -float(defect.bc_defect[0, 0])
            delta[0, -1] = -float(defect.bc_defect[0, 1])

        eye = sparse.eye(nx, format="csc")
        row_weights = np.ones(nx, dtype=float)
        if is_dir:
            row_weights[0] = max(config.bc_weight, 1.0)
            row_weights[-1] = max(config.bc_weight, 1.0)

        total_lit = 0
        solver_used = config.linear_solver
        precond_used = config.preconditioner

        for n in range(nt - 1):
            inv_dt = 1.0 / float(self.dt[n])
            jac_curr = self._spatial_jacobian(u[n])
            jac_next = self._spatial_jacobian(u[n + 1])

            b_mat = inv_dt * eye + (1.0 - self.theta) * jac_curr
            rhs = -defect.pde_defect[n] + np.asarray(b_mat @ delta[n], dtype=float)

            a_mat = (inv_dt * eye - self.theta * jac_next).tolil()
            if is_dir:
                a_mat[0, :] = 0.0
                a_mat[0, 0] = 1.0
                a_mat[nx - 1, :] = 0.0
                a_mat[nx - 1, nx - 1] = 1.0
                rhs[0] = -float(defect.bc_defect[n + 1, 0])
                rhs[-1] = -float(defect.bc_defect[n + 1, 1])

            sol, lit, ok, solver_used, precond_used = _solve_linear_operator_system(
                a_mat.tocsc(), rhs, config=config, row_weights=row_weights
            )
            total_lit += lit
            if not ok:
                return delta, total_lit, False, solver_used, precond_used
            delta[n + 1] = sol

        return delta, total_lit, True, solver_used, precond_used


# ===========================================================================
# Family 3: Coupled 2-Species 1-D Nonlinear Reaction-Diffusion System
# ===========================================================================


def _fhn_reaction(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """FitzHugh-Nagumo excitable media: R_u = u - u^3 - v, R_v = 0.08 * (u + 0.7 - 0.8 * v)."""
    return u - u**3 - v, 0.08 * (u + 0.7 - 0.8 * v)


def _fhn_jacobian(
    u: np.ndarray, v: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    del v
    return (
        1.0 - 3.0 * u**2,
        -np.ones_like(u),
        np.full_like(u, 0.08),
        np.full_like(u, -0.064),
    )


def _gray_scott_reaction(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gray-Scott Turing system (F=0.04, k=0.06): R_u = -u v^2 + F(1-u), R_v = u v^2 - (F+k)v."""
    uv2 = u * (v**2)
    return -uv2 + 0.04 * (1.0 - u), uv2 - 0.10 * v


def _gray_scott_jacobian(
    u: np.ndarray, v: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (
        -(v**2) - 0.04,
        -2.0 * u * v,
        v**2,
        2.0 * u * v - 0.10,
    )


#: Built-in 2-species coupled reactions ``name -> (reaction_fn, jacobian_fn)``.
BUILTIN_COUPLED_REACTIONS: dict[
    str,
    tuple[
        Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
        Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    ],
] = {
    "fitzhugh_nagumo": (_fhn_reaction, _fhn_jacobian),
    "gray_scott": (_gray_scott_reaction, _gray_scott_jacobian),
}


@dataclass
class CoupledReactionDiffusion1DProblem:
    """Coupled 2-species 1-D reaction-diffusion system on shape ``(nt, 2, nx)``.

    .. math::

        u_t = D_u\\,u_{xx} + R_u(u, v) + f_u(x, t), \\qquad
        v_t = D_v\\,v_{xx} + R_v(u, v) + f_v(x, t)

    Uses a fully coupled ``(2 nx) x (2 nx)`` sparse block Jacobian per causal time slab
    so stiff cross-species coupling is resolved simultaneously in each Law-of-Defect step.
    """

    x: np.ndarray
    t: np.ndarray
    u0: np.ndarray  # shape (2, nx)
    diffusion: tuple[float, float] = (1e-2, 5e-3)
    reaction: str | Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] = (
        "fitzhugh_nagumo"
    )
    reaction_jacobian: (
        Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
        | None
    ) = None
    forcing: np.ndarray | None = None  # optional shape (nt, 2, nx)
    boundary_kind: Literal["periodic", "neumann"] = "periodic"
    theta: float = 0.5
    bounds: tuple[float | None, float | None] | None = None
    name: str = "coupled_reaction_diffusion_1d"

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=float)
        self.t = np.asarray(self.t, dtype=float)
        self.u0 = np.asarray(self.u0, dtype=float)
        if self.x.ndim != 1 or len(self.x) < 4:
            raise ValueError("x must be 1-D with at least 4 points")
        if self.t.ndim != 1 or len(self.t) < 2:
            raise ValueError("t must be 1-D with at least 2 time levels")
        if self.u0.shape != (2, len(self.x)):
            raise ValueError(f"u0 must have shape (2, {len(self.x)}), got {self.u0.shape}")
        if len(self.diffusion) != 2 or self.diffusion[0] < 0 or self.diffusion[1] < 0:
            raise ValueError("diffusion must be a pair of non-negative floats (D_u, D_v)")
        if self.boundary_kind not in ("periodic", "neumann"):
            raise ValueError("boundary_kind must be 'periodic' or 'neumann'")
        if not (0.0 < self.theta <= 1.0):
            raise ValueError("theta must be in (0, 1]")

        dx_arr, dt_arr = np.diff(self.x), np.diff(self.t)
        if np.any(dx_arr <= 0) or np.any(dt_arr <= 0):
            raise ValueError("x and t must be strictly increasing")
        self.dx = float(dx_arr[0])
        if not np.allclose(dx_arr, self.dx, rtol=1e-4, atol=1e-10):
            raise ValueError("x must be uniform")
        self.dt = dt_arr

        if isinstance(self.reaction, str):
            key = self.reaction.lower().strip()
            if key not in BUILTIN_COUPLED_REACTIONS:
                raise ValueError(
                    f"unknown coupled reaction {self.reaction!r}; choose {sorted(BUILTIN_COUPLED_REACTIONS)}"
                )
            self._r_fn, default_jac = BUILTIN_COUPLED_REACTIONS[key]
            self._j_fn = self.reaction_jacobian or default_jac
        elif callable(self.reaction):
            self._r_fn = self.reaction
            if self.reaction_jacobian is not None:
                self._j_fn = self.reaction_jacobian
            else:
                r_fn = self.reaction

                def _fd_jac(
                    u: np.ndarray, v: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                    eu = 1e-6 * np.maximum(1.0, np.abs(u))
                    ev = 1e-6 * np.maximum(1.0, np.abs(v))
                    ru_pu, rv_pu = r_fn(u + eu, v)
                    ru_mu, rv_mu = r_fn(u - eu, v)
                    ru_pv, rv_pv = r_fn(u, v + ev)
                    ru_mv, rv_mv = r_fn(u, v - ev)
                    return (
                        (ru_pu - ru_mu) / (2.0 * eu),
                        (ru_pv - ru_mv) / (2.0 * ev),
                        (rv_pu - rv_mu) / (2.0 * eu),
                        (rv_pv - rv_mv) / (2.0 * ev),
                    )

                self._j_fn = _fd_jac
        else:
            raise TypeError("reaction must be a built-in name or callable")

        nt, nx = len(self.t), len(self.x)
        if self.forcing is None:
            self._forcing = np.zeros((nt, 2, nx), dtype=float)
        else:
            self._forcing = np.asarray(self.forcing, dtype=float)
            if self._forcing.shape != (nt, 2, nx):
                raise ValueError(f"forcing shape {self._forcing.shape} != {(nt, 2, nx)}")

        self._lap_csc = self._build_laplacian(nx, self.dx, self.boundary_kind)

    @staticmethod
    def _build_laplacian(nx: int, dx: float, kind: Literal["periodic", "neumann"]) -> sparse.csc_matrix:
        inv_dx2 = 1.0 / (dx * dx)
        main = np.full(nx, -2.0 * inv_dx2, dtype=float)
        upper = np.full(nx - 1, inv_dx2, dtype=float)
        lower = np.full(nx - 1, inv_dx2, dtype=float)
        if kind == "neumann":
            upper[0] = 2.0 * inv_dx2
            lower[-1] = 2.0 * inv_dx2
            return sparse.diags([lower, main, upper], offsets=[-1, 0, 1], format="csc")
        mat = sparse.diags([lower, main, upper], offsets=[-1, 0, 1], format="lil")
        mat[0, nx - 1] = inv_dx2
        mat[nx - 1, 0] = inv_dx2
        return mat.tocsc()

    @property
    def shape(self) -> tuple[int, int, int]:
        return (len(self.t), 2, len(self.x))

    def project_admissible(self, u: np.ndarray) -> np.ndarray:
        return _clip_bounds(u, self.bounds)

    def _spatial_rhs(self, uv: np.ndarray, time_idx: int) -> np.ndarray:
        u_s, v_s = uv[0], uv[1]
        ru, rv = self._r_fn(u_s, v_s)
        du, dv = self.diffusion
        out_u = du * np.asarray(self._lap_csc @ u_s, dtype=float) + ru + self._forcing[time_idx, 0]
        out_v = dv * np.asarray(self._lap_csc @ v_s, dtype=float) + rv + self._forcing[time_idx, 1]
        return np.stack([out_u, out_v], axis=0)

    def compute_defect(
        self,
        u: np.ndarray,
        *,
        ic_weight: float = 1.0,
        bc_weight: float = 1.0,
    ) -> DefectDiagnostics:
        del bc_weight  # periodic and homogeneous Neumann are embedded in L_h
        uv = np.asarray(u, dtype=float)
        if uv.shape != self.shape:
            raise ValueError(f"u shape {uv.shape} != {self.shape}")
        nt = len(self.t)
        ic_defect = uv[0] - self.u0

        rhs_all = np.stack([self._spatial_rhs(uv[n], n) for n in range(nt)], axis=0)
        dt = self.dt[:, None, None]
        pde_defect = (uv[1:] - uv[:-1]) / dt - (
            self.theta * rhs_all[1:] + (1.0 - self.theta) * rhs_all[:-1]
        )

        pde_rms = float(np.sqrt(np.mean(pde_defect**2)))
        pde_linf = float(np.max(np.abs(pde_defect)))
        ic_rms = float(np.sqrt(np.mean(ic_defect**2)))
        ic_linf = float(np.max(np.abs(ic_defect)))
        total_res = float(np.sqrt(pde_rms**2 + ic_weight * ic_rms**2))

        return DefectDiagnostics(
            pde_defect=pde_defect,
            ic_defect=ic_defect,
            bc_defect=np.zeros((nt, 2), dtype=float),
            pde_rms=pde_rms,
            pde_linf=pde_linf,
            ic_rms=ic_rms,
            ic_linf=ic_linf,
            bc_rms=0.0,
            bc_linf=0.0,
            total_residual=total_res,
            bound_violation=_bound_violation(uv, self.bounds),
        )

    def solve_linear_defect(
        self,
        u: np.ndarray,
        defect: DefectDiagnostics,
        config: DefectConfig,
    ) -> tuple[np.ndarray, int, bool, str, str]:
        nt, _, nx = self.shape
        delta = np.zeros((nt, 2, nx), dtype=float)
        if config.enforce_ic:
            delta[0] = -defect.ic_defect

        du, dv = self.diffusion
        eye = sparse.eye(nx, format="csc")
        total_lit = 0
        solver_used = config.linear_solver
        precond_used = config.preconditioner

        for n in range(nt - 1):
            inv_dt = 1.0 / float(self.dt[n])

            # Propagate delta[n] through B_n
            juu0, juv0, jvu0, jvv0 = self._j_fn(u[n, 0], u[n, 1])
            d0u, d0v = delta[n, 0], delta[n, 1]
            b_u = inv_dt * d0u + (1.0 - self.theta) * (
                du * np.asarray(self._lap_csc @ d0u, dtype=float) + juu0 * d0u + juv0 * d0v
            )
            b_v = inv_dt * d0v + (1.0 - self.theta) * (
                dv * np.asarray(self._lap_csc @ d0v, dtype=float) + jvu0 * d0u + jvv0 * d0v
            )
            rhs = np.concatenate([-defect.pde_defect[n, 0] + b_u, -defect.pde_defect[n, 1] + b_v])

            # Assemble coupled 2x2 block matrix A_{n+1}
            juu1, juv1, jvu1, jvv1 = self._j_fn(u[n + 1, 0], u[n + 1, 1])
            a_uu = inv_dt * eye - self.theta * (du * self._lap_csc + sparse.diags(juu1, format="csc"))
            a_uv = -self.theta * sparse.diags(juv1, format="csc")
            a_vu = -self.theta * sparse.diags(jvu1, format="csc")
            a_vv = inv_dt * eye - self.theta * (dv * self._lap_csc + sparse.diags(jvv1, format="csc"))
            a_block = sparse.bmat([[a_uu, a_uv], [a_vu, a_vv]], format="csc")

            sol, lit, ok, solver_used, precond_used = _solve_linear_operator_system(
                a_block, rhs, config=config
            )
            total_lit += lit
            if not ok:
                return delta, total_lit, False, solver_used, precond_used
            delta[n + 1, 0] = sol[:nx]
            delta[n + 1, 1] = sol[nx:]

        return delta, total_lit, True, solver_used, precond_used


# ===========================================================================
# Model-agnostic frozen surrogate wrapper for Pass-2 PDE families
# ===========================================================================


class FrozenMultiFamilyCorrector:
    """Apply inference-time defect correction to frozen surrogates across Pass-2 PDE families.

    Supports ``mode="problem"`` (callable ``surrogate(problem) -> ndarray``) and
    ``mode="coords"`` (coordinate ``nn.Module`` / callable mapping ``(x, y)`` for
    :class:`Elliptic2DProblem` or ``(x, t)`` for :class:`Burgers1DProblem` and
    :class:`CoupledReactionDiffusion1DProblem`). Reuses
    :func:`pinneapple_neural.architectures.base.as_tensor` to unwrap native ``PINNOutput`` /
    ``ModelOutput`` objects while preserving parameter ``dtype``, ``device``, and
    ``training`` state.
    """

    def __init__(
        self,
        surrogate: Callable[..., Any],
        *,
        mode: Literal["problem", "coords"] = "problem",
        config: DefectConfig | None = None,
        name: str = "frozen_surrogate",
    ) -> None:
        if mode not in ("problem", "coords"):
            raise ValueError(f"mode must be 'problem' or 'coords', got {mode!r}")
        self.surrogate = surrogate
        self.mode = mode
        self.config = config or DefectConfig()
        self.name = name

    @staticmethod
    def _to_float64_numpy(obj: Any) -> np.ndarray:
        if hasattr(obj, "detach"):
            import torch

            return obj.detach().to(device="cpu", dtype=torch.float64).numpy()
        return np.asarray(obj, dtype=float)

    def _eval_coords(self, pts: np.ndarray) -> np.ndarray:
        try:
            import torch

            if isinstance(self.surrogate, torch.nn.Module):
                was_training = self.surrogate.training
                self.surrogate.eval()
                try:
                    with torch.no_grad():
                        ref_tensor = next(self.surrogate.parameters(), None)
                        if ref_tensor is None:
                            ref_tensor = next(self.surrogate.buffers(), None)
                        dtype = ref_tensor.dtype if ref_tensor is not None else torch.float32
                        device = ref_tensor.device if ref_tensor is not None else torch.device("cpu")
                        xt = torch.as_tensor(pts, dtype=dtype, device=device)
                        pred = self.surrogate(xt)
                        try:
                            from pinneapple_neural.architectures.base import as_tensor

                            pred_t: Any = as_tensor(pred)
                        except (ImportError, TypeError):
                            pred_t = pred[0] if isinstance(pred, tuple | list) else pred
                        return self._to_float64_numpy(pred_t)
                finally:
                    if was_training:
                        self.surrogate.train()
        except ImportError:
            pass
        return self._to_float64_numpy(self.surrogate(pts))

    def predict_raw(self, problem: DefectProblemProtocol) -> tuple[np.ndarray, float]:
        """Run only the frozen surrogate and return ``(u_hat, elapsed_seconds)``."""
        t0 = time.perf_counter()
        if self.mode == "problem":
            out = self._to_float64_numpy(self.surrogate(problem))
        elif isinstance(problem, Elliptic2DProblem):
            X, Y = np.meshgrid(problem.x, problem.y, indexing="xy")
            pts = np.stack([X.ravel(), Y.ravel()], axis=1)
            out = self._eval_coords(pts).reshape(problem.shape)
        elif isinstance(problem, Burgers1DProblem):
            X, T = np.meshgrid(problem.x, problem.t, indexing="xy")
            pts = np.stack([X.ravel(), T.ravel()], axis=1)
            out = self._eval_coords(pts).reshape(problem.shape)
        elif isinstance(problem, CoupledReactionDiffusion1DProblem):
            X, T = np.meshgrid(problem.x, problem.t, indexing="xy")
            pts = np.stack([X.ravel(), T.ravel()], axis=1)
            raw = self._eval_coords(pts).reshape(len(problem.t), len(problem.x), 2)
            out = np.transpose(raw, (0, 2, 1))
        elif hasattr(problem, "nodes"):
            out = self._eval_coords(np.asarray(problem.nodes, dtype=float)).reshape(problem.shape)
        else:
            raise TypeError(f"mode='coords' is not supported for {type(problem).__name__}")
        return out, time.perf_counter() - t0

    def predict(
        self,
        problem: DefectProblemProtocol,
        *,
        config: DefectConfig | None = None,
    ) -> tuple[DefectCorrectionResult, float]:
        u_hat, surr_time = self.predict_raw(problem)
        res = run_defect_correction(problem, u_hat, config=config or self.config)
        return res, surr_time

    def evaluate(
        self,
        problem: DefectProblemProtocol,
        u_reference: np.ndarray,
        *,
        case_name: str = "",
        config: DefectConfig | None = None,
    ) -> tuple[DefectComparisonResult, DefectCorrectionResult]:
        res, surr_time = self.predict(problem, config=config)
        comp = evaluate_defect_correction(
            res,
            u_reference,
            surrogate_time_s=surr_time,
            case_name=case_name or problem.name,
            surrogate_name=self.name,
        )
        return comp, res
