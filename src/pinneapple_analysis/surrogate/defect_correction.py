"""Inference-time physics-constrained PDE defect correction for frozen neural surrogates (#3662).

First-pass scope: 1-D semilinear parabolic (reaction-diffusion) PDEs of the form

.. math::

    \\partial_t u - D \\,\\partial_{xx} u - R(u) - f(x, t) = 0,
    \\qquad (x, t) \\in \\Omega \\times [t_0, T]

with periodic, Dirichlet, or Neumann boundary conditions, initial condition
``u(x, t_0) = u_0(x)``, and optional physical admissibility bounds ``u in [u_min, u_max]``.

Formulation
-----------
Given a frozen surrogate prediction ``u_hat`` (from a PINN, neural operator, GNN, or any
other callable predictor without retraining), the signed equation-level defect is

.. math::

    r(u) = \\mathcal{N}_h(u)

where ``\\mathcal{N}_h`` is the discrete space-time operator (theta-scheme in time,
second-order finite differences or Fourier spectral Laplacian in space) augmented with
initial- and boundary-condition defects.

Following the structure-preserving Law of Defect (SCaSML; Fan, Sun, Yang & Lu, ICLR 2026),
the true error ``\\delta u = u - u_hat`` obeys a semilinear parabolic PDE of the same
structure driven by ``-r(u_hat)``. Linearizing around the current iterate ``u^(k)`` gives
a causal block-lower-bidiagonal space-time defect system

.. math::

    A_{n+1}(u^{(k)})\\,\\delta u^{n+1}
    = -r_{\\text{PDE},n}(u^{(k)}) + B_n(u^{(k)})\\,\\delta u^n.

Two linearized step formulations are supported:

- ``"newton"``: direct causal Law-of-Defect solve ``A_{n+1} delta = rhs``, solved in
  ``O(N_t N_x)`` with sparse tridiagonal solves (FD2) or matrix-free GMRES with
  spectral, Jacobi, or 1-D geometric multigrid V-cycle preconditioning.
- ``"constrained_qp"``: NeuRLP-PDE-inspired regularized normal-KKT quadratic program
  ``min 0.5 ||W^{1/2}(A_{n+1} delta - rhs)||_2^2 + 0.5 lambda ||delta||_2^2``, leading to
  the strictly symmetric positive definite (SPD) normal equations
  ``(A_{n+1}^T W A_{n+1} + lambda I) delta = A_{n+1}^T W rhs``, solved via sparse direct
  factorization or matrix-free Conjugate Gradient (exact JVP + adjoint-JVP). This remains
  well-posed and descending even when stiff reactions make ``A_{n+1}`` indefinite.

Every outer iteration is guarded by trust-region step control, Armijo backtracking
damping, admissibility projection, and safe fallback to the best accepted state.

Honest evaluation contract
--------------------------
A lower PDE residual is useful, **but never counts as a win if the solution error against
the reference increases** (for example, when correcting a high-accuracy surrogate against
an under-resolved coarse discretization or misspecified PDE parameters).
:func:`evaluate_defect_correction` checks both solution error and PDE residual and flags
``"residual_only_error_degraded"``, ``"stalled"``, and ``"fallback"`` outcomes explicitly.

This is an independent Apache-2.0 implementation inspired by:
- Fan, Sun, Yang & Lu (2026), *Physics-Informed Inference Time Scaling for Solving
  High-Dimensional Partial Differential Equations* (ICLR 2026, SCaSML).
- Pervez, Locatello & Gavves (2024/2025), *Mechanistic Neural Networks / Mechanistic PDE
  Networks* (ICML 2024/2025).
"""
from __future__ import annotations

import inspect
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg, gmres, spsolve

__all__ = [
    "BUILTIN_REACTIONS",
    "BoundarySpec",
    "DefectComparisonResult",
    "DefectConfig",
    "DefectCorrectionResult",
    "DefectDiagnostics",
    "DefectIterationRecord",
    "FrozenSurrogateCorrector",
    "SemilinearParabolicProblem",
    "compute_defect",
    "correct_semilinear_parabolic",
    "evaluate_defect_correction",
]

BoundaryKind = Literal["periodic", "dirichlet", "neumann"]
SpatialScheme = Literal["fd2", "spectral"]
LinearSolverKind = Literal["auto", "sparse", "matrix_free"]
FormulationKind = Literal["newton", "constrained_qp"]
PreconditionerKind = Literal["auto", "none", "jacobi", "spectral", "multigrid"]
OutcomeStatus = Literal[
    "improved",
    "residual_only_error_degraded",
    "pde_residual_degraded",
    "stalled",
    "fallback",
    "unchanged",
]

#: Built-in reaction laws ``name -> (R(u), R'(u))``.
BUILTIN_REACTIONS: dict[
    str, tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]
] = {
    "allen_cahn": (
        lambda u: u - u**3,
        lambda u: 1.0 - 3.0 * u**2,
    ),
    "fisher": (
        lambda u: u * (1.0 - u),
        lambda u: 1.0 - 2.0 * u,
    ),
    "none": (
        lambda u: np.zeros_like(u, dtype=float),
        lambda u: np.zeros_like(u, dtype=float),
    ),
}


def _eval_boundary_series(
    value: float | np.ndarray | Callable[[np.ndarray], np.ndarray],
    t: np.ndarray,
) -> np.ndarray:
    """Evaluate a scalar, array, or callable boundary datum on time grid ``t``."""
    if callable(value):
        arr = np.asarray(value(t), dtype=float)
        if arr.ndim == 0:
            return np.full(t.shape, float(arr), dtype=float)
        if arr.shape != t.shape:
            raise ValueError(f"boundary callable returned shape {arr.shape}, expected {t.shape}")
        return arr
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return np.full(t.shape, float(arr), dtype=float)
    if arr.shape != t.shape:
        raise ValueError(f"boundary array has shape {arr.shape}, expected {t.shape}")
    return arr


@dataclass(frozen=True)
class BoundarySpec:
    """Boundary condition specification for 1-D semilinear parabolic problems.

    Attributes
    ----------
    kind : ``"periodic"``, ``"dirichlet"``, or ``"neumann"``
    left : value ``u(x_L, t)`` (Dirichlet) or flux ``u_x(x_L, t)`` (Neumann);
        ignored for periodic boundaries. May be a float, array of shape ``(nt,)``,
        or callable ``t -> (nt,)``.
    right : value ``u(x_R, t)`` (Dirichlet) or flux ``u_x(x_R, t)`` (Neumann).
    """

    kind: BoundaryKind = "periodic"
    left: float | np.ndarray | Callable[[np.ndarray], np.ndarray] = 0.0
    right: float | np.ndarray | Callable[[np.ndarray], np.ndarray] = 0.0

    def __post_init__(self) -> None:
        if self.kind not in ("periodic", "dirichlet", "neumann"):
            raise ValueError(
                f"boundary kind must be 'periodic', 'dirichlet', or 'neumann', got {self.kind!r}"
            )


@dataclass
class SemilinearParabolicProblem:
    """1-D semilinear parabolic (reaction-diffusion) PDE on a space-time tensor grid.

    Governing equation:

    .. math::

        u_t - D\\,u_{xx} - R(u) - f(x, t) = 0

    Parameters
    ----------
    x : 1-D uniform spatial grid of shape ``(nx,)``. For ``periodic`` boundaries,
        ``x`` follows the half-open convention ``[x_0, x_0 + L)`` with spacing
        ``dx = L / nx`` (matching :class:`ReactionDiffusion1D`). For ``dirichlet``
        and ``neumann`` boundaries, ``x`` includes both endpoints ``[x_L, x_R]``.
    t : 1-D strictly increasing temporal grid of shape ``(nt,)`` with ``nt >= 2``.
    u0 : initial condition of shape ``(nx,)`` at ``t[0]``.
    diffusion : diffusion coefficient ``D >= 0``.
    reaction : name in :data:`BUILTIN_REACTIONS` (``"allen_cahn"``, ``"fisher"``,
        ``"none"``) or callable ``R(u) -> ndarray``.
    reaction_prime : optional derivative ``R'(u) -> ndarray`` for custom reactions.
        If omitted for a callable ``reaction``, central finite differences are used.
    forcing : optional source term ``f(x, t)`` as ``(nt, nx)`` array or callable
        ``(X, T) -> (nt, nx)`` where ``X, T`` are ``(nt, nx)`` meshgrids.
    boundary : :class:`BoundarySpec` (defaults to periodic).
    spatial_scheme : ``"fd2"`` (second-order central finite differences) or
        ``"spectral"`` (exact Fourier second derivative; periodic boundaries only).
    theta : temporal discretization weight in ``(0, 1]`` (``0.5`` = Crank-Nicolson,
        ``1.0`` = Backward Euler).
    bounds : optional physical admissibility box ``(u_min, u_max)``; either entry
        may be ``None`` for a one-sided constraint.
    name : human-readable problem identifier for reports.
    """

    x: np.ndarray
    t: np.ndarray
    u0: np.ndarray
    diffusion: float = 1e-2
    reaction: str | Callable[[np.ndarray], np.ndarray] = "allen_cahn"
    reaction_prime: Callable[[np.ndarray], np.ndarray] | None = None
    forcing: np.ndarray | Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None
    boundary: BoundarySpec = field(default_factory=BoundarySpec)
    spatial_scheme: SpatialScheme = "fd2"
    theta: float = 0.5
    bounds: tuple[float | None, float | None] | None = None
    name: str = "reaction_diffusion_1d"

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=float)
        self.t = np.asarray(self.t, dtype=float)
        self.u0 = np.asarray(self.u0, dtype=float)

        if self.x.ndim != 1 or len(self.x) < 4:
            raise ValueError(f"x must be a 1-D array with at least 4 grid points, got {self.x.shape}")
        if self.t.ndim != 1 or len(self.t) < 2:
            raise ValueError(f"t must be a 1-D array with at least 2 time levels, got {self.t.shape}")
        if self.u0.shape != self.x.shape:
            raise ValueError(f"u0 shape {self.u0.shape} does not match x shape {self.x.shape}")
        if self.diffusion < 0.0:
            raise ValueError(f"diffusion must be non-negative, got {self.diffusion}")
        if not (0.0 < self.theta <= 1.0):
            raise ValueError(f"theta must be in (0, 1], got {self.theta}")

        dx_arr = np.diff(self.x)
        if np.any(dx_arr <= 0.0):
            raise ValueError("x must be strictly increasing")
        dx = float(dx_arr[0])
        if not np.allclose(dx_arr, dx, rtol=1e-4, atol=1e-10):
            raise ValueError("x must be a uniform grid")
        self.dx: float = dx

        dt_arr = np.diff(self.t)
        if np.any(dt_arr <= 0.0):
            raise ValueError("t must be strictly increasing")
        self.dt: np.ndarray = dt_arr

        if self.spatial_scheme not in ("fd2", "spectral"):
            raise ValueError(
                f"spatial_scheme must be 'fd2' or 'spectral', got {self.spatial_scheme!r}"
            )
        if self.spatial_scheme == "spectral" and self.boundary.kind != "periodic":
            raise ValueError("spatial_scheme='spectral' requires boundary.kind='periodic'")

        if self.bounds is not None:
            lo, hi = self.bounds
            if lo is not None and hi is not None and lo >= hi:
                raise ValueError(f"invalid admissibility bounds {self.bounds}: lower >= upper")

        # Resolve reaction and derivative callables
        if isinstance(self.reaction, str):
            key = self.reaction.lower().strip()
            if key not in BUILTIN_REACTIONS:
                raise ValueError(
                    f"unknown reaction {self.reaction!r}; choose one of {sorted(BUILTIN_REACTIONS)} "
                    "or pass a callable"
                )
            self._reaction_fn, default_prime = BUILTIN_REACTIONS[key]
            self._reaction_prime_fn = self.reaction_prime or default_prime
            self.reaction_name: str = key
        elif callable(self.reaction):
            self._reaction_fn = self.reaction
            if self.reaction_prime is not None:
                self._reaction_prime_fn = self.reaction_prime
            else:
                r_fn = self.reaction

                def _fd_prime(u: np.ndarray) -> np.ndarray:
                    eps = 1e-6 * np.maximum(1.0, np.abs(u))
                    return (r_fn(u + eps) - r_fn(u - eps)) / (2.0 * eps)

                self._reaction_prime_fn = _fd_prime
            self.reaction_name = getattr(self.reaction, "__name__", "custom")
        else:
            raise TypeError("reaction must be a built-in name or callable")

        # Precompute forcing on (nt, nx)
        nt, nx = len(self.t), len(self.x)
        if self.forcing is None:
            self._forcing_grid = np.zeros((nt, nx), dtype=float)
        elif callable(self.forcing):
            X, T = np.meshgrid(self.x, self.t, indexing="xy")
            f_arr = np.asarray(self.forcing(X, T), dtype=float)
            if f_arr.shape != (nt, nx):
                raise ValueError(f"forcing callable returned shape {f_arr.shape}, expected {(nt, nx)}")
            self._forcing_grid = f_arr
        else:
            f_arr = np.asarray(self.forcing, dtype=float)
            if f_arr.shape != (nt, nx):
                raise ValueError(f"forcing array has shape {f_arr.shape}, expected {(nt, nx)}")
            self._forcing_grid = f_arr

        # Precompute boundary series
        if self.boundary.kind in ("dirichlet", "neumann"):
            self._bc_left = _eval_boundary_series(self.boundary.left, self.t)
            self._bc_right = _eval_boundary_series(self.boundary.right, self.t)
        else:
            self._bc_left = np.zeros(nt, dtype=float)
            self._bc_right = np.zeros(nt, dtype=float)

        # Precompute spatial Laplacian operator
        self._k2: np.ndarray | None = None
        self._laplacian_csc: sparse.csc_matrix | None = None
        if self.spatial_scheme == "spectral":
            k = 2.0 * np.pi * np.fft.fftfreq(nx, d=self.dx)
            self._k2 = k**2
        else:
            self._laplacian_csc = self._build_fd2_laplacian(nx, self.dx, self.boundary.kind)

    @property
    def shape(self) -> tuple[int, int]:
        """Grid shape ``(nt, nx)``."""
        return (len(self.t), len(self.x))

    @staticmethod
    def _build_fd2_laplacian(nx: int, dx: float, kind: BoundaryKind) -> sparse.csc_matrix:
        inv_dx2 = 1.0 / (dx * dx)
        main = np.full(nx, -2.0 * inv_dx2, dtype=float)
        upper = np.full(nx - 1, inv_dx2, dtype=float)
        lower = np.full(nx - 1, inv_dx2, dtype=float)

        if kind == "dirichlet":
            # Boundary rows are replaced by Dirichlet constraints; keep them zero here.
            main[0] = 0.0
            main[-1] = 0.0
            upper[0] = 0.0
            lower[-1] = 0.0
            mat = sparse.diags([lower, main, upper], offsets=[-1, 0, 1], format="csc")
        elif kind == "neumann":
            # Ghost-point 2nd-order Neumann: u_{-1} = u_1 - 2*dx*q_L, u_{N} = u_{N-2} + 2*dx*q_R
            upper[0] = 2.0 * inv_dx2
            lower[-1] = 2.0 * inv_dx2
            mat = sparse.diags([lower, main, upper], offsets=[-1, 0, 1], format="csc")
        else:  # periodic
            mat = sparse.diags([lower, main, upper], offsets=[-1, 0, 1], format="lil")
            mat[0, nx - 1] = inv_dx2
            mat[nx - 1, 0] = inv_dx2
            mat = mat.tocsc()
        return mat

    def apply_laplacian(self, u: np.ndarray) -> np.ndarray:
        """Apply discrete spatial Laplacian ``L_h u`` to a 1-D ``(nx,)`` or 2-D ``(nt, nx)`` array."""
        arr = np.asarray(u, dtype=float)
        if self.spatial_scheme == "spectral":
            assert self._k2 is not None
            return np.fft.ifft(-self._k2 * np.fft.fft(arr, axis=-1), axis=-1).real
        assert self._laplacian_csc is not None
        if arr.ndim == 1:
            return np.asarray(self._laplacian_csc @ arr, dtype=float)
        return np.asarray((self._laplacian_csc @ arr.T).T, dtype=float)

    def apply_laplacian_transpose(self, v: np.ndarray) -> np.ndarray:
        """Apply the adjoint ``L_h^T v`` (needed for matrix-free normal-KKT solves)."""
        arr = np.asarray(v, dtype=float)
        if self.spatial_scheme == "spectral":
            # Spectral Laplacian is self-adjoint on periodic uniform grids.
            return self.apply_laplacian(arr)
        assert self._laplacian_csc is not None
        if arr.ndim == 1:
            return np.asarray(self._laplacian_csc.T @ arr, dtype=float)
        return np.asarray((self._laplacian_csc.T @ arr.T).T, dtype=float)

    def _neumann_rhs_term(self, time_idx: int) -> np.ndarray:
        """Ghost-point flux contribution ``D * (-2 q_L / dx, ..., +2 q_R / dx)`` at ``t[time_idx]``."""
        term = np.zeros(len(self.x), dtype=float)
        if self.boundary.kind == "neumann" and self.diffusion > 0.0:
            term[0] = -2.0 * self.diffusion * self._bc_left[time_idx] / self.dx
            term[-1] = 2.0 * self.diffusion * self._bc_right[time_idx] / self.dx
        return term

    def spatial_rhs(self, u_slice: np.ndarray, time_idx: int) -> np.ndarray:
        """Evaluate ``F(u, t_n) = D L_h u + R(u) + f(., t_n) + b_Neumann(t_n)``."""
        rhs = (
            self.diffusion * self.apply_laplacian(u_slice)
            + self._reaction_fn(u_slice)
            + self._forcing_grid[time_idx]
        )
        if self.boundary.kind == "neumann":
            rhs = rhs + self._neumann_rhs_term(time_idx)
        return rhs

    def reaction_value(self, u: np.ndarray) -> np.ndarray:
        """Evaluate ``R(u)``."""
        return np.asarray(self._reaction_fn(u), dtype=float)

    def reaction_derivative(self, u: np.ndarray) -> np.ndarray:
        """Evaluate ``R'(u)``."""
        return np.asarray(self._reaction_prime_fn(u), dtype=float)

    def project_admissible(self, u: np.ndarray) -> np.ndarray:
        """Project ``u`` onto the physical admissibility box ``self.bounds`` if configured."""
        if self.bounds is None:
            return u
        lo, hi = self.bounds
        return np.clip(u, lo, hi)


@dataclass(frozen=True)
class DefectDiagnostics:
    """Signed equation-level defect arrays and summary norms for a space-time field.

    Attributes
    ----------
    pde_defect : signed discrete PDE residual of shape ``(nt - 1, nx)``.
    ic_defect : signed initial-condition defect ``u[0] - u0`` of shape ``(nx,)``.
    bc_defect : signed boundary-condition defect of shape ``(nt, 2)`` (left, right);
        all zeros for periodic problems.
    pde_rms, pde_linf : RMS and L-infinity norms of ``pde_defect``.
    ic_rms, ic_linf : RMS and L-infinity norms of ``ic_defect``.
    bc_rms, bc_linf : RMS and L-infinity norms of ``bc_defect``.
    total_residual : combined weighted RMS residual used as the merit function.
    bound_violation : maximum violation of ``problem.bounds`` (``0.0`` when satisfied
        or no bounds are configured).
    """

    pde_defect: np.ndarray
    ic_defect: np.ndarray
    bc_defect: np.ndarray
    pde_rms: float
    pde_linf: float
    ic_rms: float
    ic_linf: float
    bc_rms: float
    bc_linf: float
    total_residual: float
    bound_violation: float

    def summary_dict(self) -> dict[str, float]:
        """JSON-serializable scalar residual summary."""
        return {
            "pde_rms": self.pde_rms,
            "pde_linf": self.pde_linf,
            "ic_rms": self.ic_rms,
            "ic_linf": self.ic_linf,
            "bc_rms": self.bc_rms,
            "bc_linf": self.bc_linf,
            "total_residual": self.total_residual,
            "bound_violation": self.bound_violation,
        }


def compute_defect(
    problem: SemilinearParabolicProblem,
    u: np.ndarray,
    *,
    ic_weight: float = 1.0,
    bc_weight: float = 1.0,
) -> DefectDiagnostics:
    """Compute signed equation-level PDE, IC, and BC defects for field ``u`` of shape ``(nt, nx)``."""
    u_arr = np.asarray(u, dtype=float)
    if u_arr.shape != problem.shape:
        raise ValueError(f"u shape {u_arr.shape} does not match problem grid {problem.shape}")

    nt, nx = problem.shape
    theta = problem.theta

    # Signed IC defect
    ic_defect = u_arr[0] - problem.u0

    # Signed BC defect: shape (nt, 2) for (left, right)
    bc_defect = np.zeros((nt, 2), dtype=float)
    if problem.boundary.kind == "dirichlet":
        bc_defect[:, 0] = u_arr[:, 0] - problem._bc_left
        bc_defect[:, 1] = u_arr[:, -1] - problem._bc_right
    elif problem.boundary.kind == "neumann":
        # 2nd-order one-sided finite-difference derivative check at endpoints
        du_left = (-3.0 * u_arr[:, 0] + 4.0 * u_arr[:, 1] - u_arr[:, 2]) / (2.0 * problem.dx)
        du_right = (3.0 * u_arr[:, -1] - 4.0 * u_arr[:, -2] + u_arr[:, -3]) / (2.0 * problem.dx)
        bc_defect[:, 0] = du_left - problem._bc_left
        bc_defect[:, 1] = du_right - problem._bc_right

    # Signed PDE defect per time slab n -> n + 1
    rhs_all = np.empty_like(u_arr)
    for n in range(nt):
        rhs_all[n] = problem.spatial_rhs(u_arr[n], n)

    dt = problem.dt[:, None]
    pde_defect = (u_arr[1:] - u_arr[:-1]) / dt - (
        theta * rhs_all[1:] + (1.0 - theta) * rhs_all[:-1]
    )
    if problem.boundary.kind == "dirichlet":
        # Dirichlet boundary nodes are governed by the BC equation, not the interior PDE.
        pde_defect[:, 0] = 0.0
        pde_defect[:, -1] = 0.0
        interior_pde = pde_defect[:, 1:-1]
    else:
        interior_pde = pde_defect

    pde_rms = float(np.sqrt(np.mean(interior_pde**2)))
    pde_linf = float(np.max(np.abs(interior_pde)))
    ic_rms = float(np.sqrt(np.mean(ic_defect**2)))
    ic_linf = float(np.max(np.abs(ic_defect)))
    bc_rms = float(np.sqrt(np.mean(bc_defect**2))) if problem.boundary.kind != "periodic" else 0.0
    bc_linf = float(np.max(np.abs(bc_defect))) if problem.boundary.kind != "periodic" else 0.0

    # For Neumann boundaries, the BC is embedded weakly via ghost points inside pde_defect;
    # only include explicit bc_rms in the merit function for Dirichlet (where BC rows
    # are part of the exact linear system).
    merit_bc_weight = bc_weight if problem.boundary.kind == "dirichlet" else 0.0
    total_residual = float(
        np.sqrt(pde_rms**2 + ic_weight * ic_rms**2 + merit_bc_weight * bc_rms**2)
    )

    bound_violation = 0.0
    if problem.bounds is not None:
        lo, hi = problem.bounds
        if lo is not None:
            bound_violation = max(bound_violation, float(np.max(np.maximum(0.0, lo - u_arr))))
        if hi is not None:
            bound_violation = max(bound_violation, float(np.max(np.maximum(0.0, u_arr - hi))))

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
        total_residual=total_residual,
        bound_violation=bound_violation,
    )


@dataclass(frozen=True)
class DefectConfig:
    """Configuration for inference-time physics-constrained defect correction.

    Parameters
    ----------
    max_iter : maximum outer Law-of-Defect iterations.
    abs_tol : absolute residual stopping tolerance on ``total_residual``.
    rel_tol : relative residual stopping tolerance (``r / r_0 <= rel_tol``).
    step_tol : stop if L-infinity correction step drops below this threshold.
    formulation : ``"newton"`` (direct causal Law-of-Defect solve ``A delta = rhs``)
        or ``"constrained_qp"`` (regularized SPD normal-KKT solve
        ``(A^T W A + lambda I) delta = A^T W rhs`` inspired by NeuRLP-PDE).
    linear_solver : ``"auto"`` (sparse direct for FD2, preconditioned matrix-free
        Krylov for spectral), ``"sparse"``, or ``"matrix_free"``.
    preconditioner : ``"auto"`` (spectral for spectral grids, Jacobi for FD2),
        ``"none"``, ``"jacobi"``, ``"spectral"``, or ``"multigrid"`` (1-D V-cycle
        for FD2 operators).
    krylov_tol : relative tolerance for matrix-free GMRES/CG solves.
    krylov_maxiter : maximum Krylov iterations per time slab.
    trust_radius : initial L-infinity trust-region radius limiting ``||delta u||_inf``.
    min_trust_radius : lower bound on trust-region radius before declaring stall.
    max_trust_radius : upper bound on trust-region radius expansion.
    damping_factor : backtracking multiplier ``beta in (0, 1)`` for line search.
    max_backtracks : maximum line-search halvings per outer iteration.
    armijo_c1 : sufficient-decrease constant for backtracking acceptance.
    enforce_ic : enforce ``u(x, t_0) = u_0(x)`` in the defect system.
    enforce_bc : enforce Dirichlet boundary conditions in the defect system.
    enforce_bounds : project iterates onto ``problem.bounds`` when configured.
    regularization : non-negative shift ``lambda`` (diagonal shift for ``"newton"``;
        Tikhonov / Levenberg-Marquardt damping for ``"constrained_qp"``).
    ic_weight, bc_weight : positive weights in the combined merit residual.
    min_relative_progress : minimum relative residual drop across a step before
        triggering stall detection when tolerance is not yet met.
    """

    max_iter: int = 8
    abs_tol: float = 1e-8
    rel_tol: float = 1e-6
    step_tol: float = 1e-10
    formulation: FormulationKind = "newton"
    linear_solver: LinearSolverKind = "auto"
    preconditioner: PreconditionerKind = "auto"
    krylov_tol: float = 1e-10
    krylov_maxiter: int = 120
    trust_radius: float = 2.0
    min_trust_radius: float = 1e-6
    max_trust_radius: float = 10.0
    damping_factor: float = 0.5
    max_backtracks: int = 8
    armijo_c1: float = 1e-4
    enforce_ic: bool = True
    enforce_bc: bool = True
    enforce_bounds: bool = True
    regularization: float = 0.0
    ic_weight: float = 1.0
    bc_weight: float = 1.0
    min_relative_progress: float = 1e-4

    def __post_init__(self) -> None:
        if self.max_iter < 0:
            raise ValueError(f"max_iter must be >= 0, got {self.max_iter}")
        if self.formulation not in ("newton", "constrained_qp"):
            raise ValueError(
                f"formulation must be 'newton' or 'constrained_qp', got {self.formulation!r}"
            )
        if self.linear_solver not in ("auto", "sparse", "matrix_free"):
            raise ValueError(
                f"linear_solver must be 'auto', 'sparse', or 'matrix_free', got {self.linear_solver!r}"
            )
        if self.preconditioner not in ("auto", "none", "jacobi", "spectral", "multigrid"):
            raise ValueError(f"unknown preconditioner {self.preconditioner!r}")
        if not (0.0 < self.damping_factor < 1.0):
            raise ValueError(f"damping_factor must be in (0, 1), got {self.damping_factor}")
        if self.trust_radius <= 0.0:
            raise ValueError(f"trust_radius must be positive, got {self.trust_radius}")
        if self.regularization < 0.0:
            raise ValueError(f"regularization must be non-negative, got {self.regularization}")


@dataclass(frozen=True)
class DefectIterationRecord:
    """Per-iteration convergence and trust-region telemetry."""

    iteration: int
    total_residual: float
    pde_rms: float
    ic_rms: float
    bc_rms: float
    step_norm_l2: float
    step_norm_linf: float
    damping: float
    trust_radius: float
    accepted: bool
    linear_iters: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DefectCorrectionResult:
    """Result of inference-time physics-constrained PDE defect correction.

    Attributes
    ----------
    u_initial : original frozen surrogate prediction ``(nt, nx)``.
    u_corrected : corrected prediction ``(nt, nx)`` (or best accepted fallback state).
    initial_defect : :class:`DefectDiagnostics` before correction.
    final_defect : :class:`DefectDiagnostics` of ``u_corrected``.
    residual_history : list of ``total_residual`` values starting at iteration 0
        (the frozen surrogate) followed by each accepted iterate.
    pde_residual_history : list of ``pde_rms`` values aligned with ``residual_history``.
    history : per-iteration :class:`DefectIterationRecord` entries.
    iterations : number of accepted outer defect correction iterations.
    attempted_iterations : total outer iterations attempted (including rejected/stalled).
    converged : whether the residual reached ``abs_tol`` or ``rel_tol``.
    stalled : whether correction stalled before reaching tolerance.
    fallback_triggered : whether a failed/divergent step triggered safe fallback to the
        best previously accepted state.
    stall_reason : human-readable reason when ``stalled`` or ``fallback_triggered`` is True.
    correction_norm_l2 : relative L2 magnitude ``||u_corrected - u_initial||_2 / max(||u_initial||_2, 1e-12)``.
    correction_norm_linf : L-infinity magnitude ``||u_corrected - u_initial||_inf``.
    correction_time_s : wall-clock time spent in defect correction (seconds).
    linear_solver_used : actual linear solver backend executed.
    formulation_used : ``"newton"`` or ``"constrained_qp"``.
    preconditioner_used : preconditioner executed when using matrix-free Krylov.
    """

    u_initial: np.ndarray
    u_corrected: np.ndarray
    initial_defect: DefectDiagnostics
    final_defect: DefectDiagnostics
    residual_history: list[float]
    pde_residual_history: list[float]
    history: list[DefectIterationRecord]
    iterations: int
    attempted_iterations: int
    converged: bool
    stalled: bool
    fallback_triggered: bool
    stall_reason: str
    correction_norm_l2: float
    correction_norm_linf: float
    correction_time_s: float
    linear_solver_used: str
    formulation_used: str = "newton"
    preconditioner_used: str = "none"

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable summary (excludes large field arrays)."""
        return {
            "iterations": self.iterations,
            "attempted_iterations": self.attempted_iterations,
            "converged": self.converged,
            "stalled": self.stalled,
            "fallback_triggered": self.fallback_triggered,
            "stall_reason": self.stall_reason,
            "initial_defect": self.initial_defect.summary_dict(),
            "final_defect": self.final_defect.summary_dict(),
            "residual_history": list(self.residual_history),
            "pde_residual_history": list(self.pde_residual_history),
            "correction_norm_l2": self.correction_norm_l2,
            "correction_norm_linf": self.correction_norm_linf,
            "correction_time_s": self.correction_time_s,
            "linear_solver_used": self.linear_solver_used,
            "formulation_used": self.formulation_used,
            "preconditioner_used": self.preconditioner_used,
            "history": [rec.to_dict() for rec in self.history],
        }


# ---------------------------------------------------------------------------
# 1-D geometric multigrid V-cycle preconditioner (independent textbook impl)
# ---------------------------------------------------------------------------


def _build_prolongation_1d(n_fine: int, kind: BoundaryKind) -> sparse.csc_matrix:
    """Linear interpolation operator ``P: R^{n_coarse} -> R^{n_fine}`` for 1-D grids."""
    if kind == "periodic":
        n_coarse = n_fine // 2
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        for j in range(n_coarse):
            f_even = (2 * j) % n_fine
            f_odd = (2 * j + 1) % n_fine
            j_next = (j + 1) % n_coarse
            rows.append(f_even)
            cols.append(j)
            vals.append(1.0)
            rows.extend([f_odd, f_odd])
            cols.extend([j, j_next])
            vals.extend([0.5, 0.5])
        return sparse.csc_matrix((vals, (rows, cols)), shape=(n_fine, n_coarse))

    # Closed grid with endpoints [0 .. n_fine - 1]
    n_coarse = (n_fine - 1) // 2 + 1
    rows = []
    cols = []
    vals = []
    for j in range(n_coarse):
        f_idx = min(2 * j, n_fine - 1)
        rows.append(f_idx)
        cols.append(j)
        vals.append(1.0)
        if j + 1 < n_coarse and 2 * j + 1 < n_fine:
            rows.extend([2 * j + 1, 2 * j + 1])
            cols.extend([j, j + 1])
            vals.extend([0.5, 0.5])
    return sparse.csc_matrix((vals, (rows, cols)), shape=(n_fine, n_coarse))


def _multigrid_vcycle_1d(
    mat: sparse.csc_matrix,
    rhs: np.ndarray,
    kind: BoundaryKind,
    *,
    omega: float = 2.0 / 3.0,
    nu_smooth: int = 2,
    min_size: int = 9,
) -> np.ndarray:
    """One Galerkin geometric V-cycle for 1-D FD2 slab matrix ``mat``."""
    n = mat.shape[0]
    if n <= min_size or (kind == "periodic" and n % 2 != 0) or (kind != "periodic" and (n - 1) % 2 != 0):
        try:
            sol = spsolve(mat, rhs)
            return np.asarray(sol, dtype=float)
        except Exception:
            return rhs.copy()

    diag = np.asarray(mat.diagonal(), dtype=float)
    safe_diag = np.where(np.abs(diag) < 1e-10, np.where(diag >= 0.0, 1e-10, -1e-10), diag)

    # Pre-smoothing (damped Jacobi)
    x = np.zeros_like(rhs, dtype=float)
    for _ in range(nu_smooth):
        x = x + omega * (rhs - mat @ x) / safe_diag

    # Coarse-grid Galerkin correction
    res_fine = rhs - mat @ x
    prol = _build_prolongation_1d(n, kind)
    rest = 0.5 * prol.T
    mat_coarse = (rest @ mat @ prol).tocsc()
    res_coarse = np.asarray(rest @ res_fine, dtype=float)
    err_coarse = _multigrid_vcycle_1d(
        mat_coarse,
        res_coarse,
        kind,
        omega=omega,
        nu_smooth=nu_smooth,
        min_size=min_size,
    )
    x = x + np.asarray(prol @ err_coarse, dtype=float)

    # Post-smoothing
    for _ in range(nu_smooth):
        x = x + omega * (rhs - mat @ x) / safe_diag
    return x


def _resolve_preconditioner(
    problem: SemilinearParabolicProblem,
    config: DefectConfig,
    solver_kind: Literal["sparse", "matrix_free"],
) -> PreconditionerKind:
    if solver_kind == "sparse":
        return "none"
    if config.preconditioner == "auto":
        return "spectral" if problem.spatial_scheme == "spectral" else "jacobi"
    if config.preconditioner == "spectral" and problem.spatial_scheme != "spectral":
        return "jacobi"
    if config.preconditioner == "multigrid" and problem.spatial_scheme != "fd2":
        return "spectral"
    return config.preconditioner


def _build_slab_matrix_fd2(
    problem: SemilinearParabolicProblem,
    diag_shift: np.ndarray,
    *,
    is_dirichlet: bool,
) -> sparse.csc_matrix:
    assert problem._laplacian_csc is not None
    nx = len(diag_shift)
    diag_mat = sparse.diags(diag_shift, offsets=0, format="csc")
    mat = (diag_mat - (problem.theta * problem.diffusion) * problem._laplacian_csc).tolil()
    if is_dirichlet:
        mat[0, :] = 0.0
        mat[0, 0] = 1.0
        mat[nx - 1, :] = 0.0
        mat[nx - 1, nx - 1] = 1.0
    return mat.tocsc()


def _krylov_tol_kwargs(solver_fn: Callable[..., Any], tol: float) -> dict[str, float]:
    """Return ``{'rtol': tol}`` on SciPy >= 1.12 or ``{'tol': tol}`` on SciPy 1.10-1.11."""
    params = inspect.signature(solver_fn).parameters
    if "rtol" in params:
        return {"rtol": tol}
    return {"tol": tol}


def _make_slab_matvecs(
    problem: SemilinearParabolicProblem,
    diag_shift: np.ndarray,
    *,
    is_dirichlet: bool,
) -> tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]:
    """Build matrix-free ``A v`` and exact adjoint ``A^T w`` callables for one time slab."""
    theta_d = problem.theta * problem.diffusion

    def matvec_a(v: np.ndarray) -> np.ndarray:
        out = diag_shift * v - theta_d * problem.apply_laplacian(v)
        if is_dirichlet:
            out[0] = v[0]
            out[-1] = v[-1]
        return out

    def rmatvec_a(w: np.ndarray) -> np.ndarray:
        w_int = w.copy()
        if is_dirichlet:
            w_int[0] = 0.0
            w_int[-1] = 0.0
        out = diag_shift * w_int - theta_d * problem.apply_laplacian_transpose(w_int)
        if is_dirichlet:
            # Preserve boundary-column contributions from adjacent interior rows (1 and nx - 2)
            # accumulated by apply_laplacian_transpose(w_int), and add the Dirichlet identity rows.
            out[0] += w[0]
            out[-1] += w[-1]
        return out

    return matvec_a, rmatvec_a


def _solve_slab_linear_system(
    problem: SemilinearParabolicProblem,
    u_next: np.ndarray,
    rhs: np.ndarray,
    dt_n: float,
    bc_delta_left: float,
    bc_delta_right: float,
    *,
    solver_kind: Literal["sparse", "matrix_free"],
    precond_kind: PreconditionerKind,
    config: DefectConfig,
) -> tuple[np.ndarray, int, bool]:
    """Solve one time-slab linearized defect equation (Newton or constrained normal-KKT).

    Returns ``(delta, linear_iters, ok)``.
    """
    nx = len(u_next)
    theta = problem.theta
    inv_dt = 1.0 / dt_n
    r_prime = problem.reaction_derivative(u_next)
    is_dirichlet = problem.boundary.kind == "dirichlet" and config.enforce_bc
    is_qp = config.formulation == "constrained_qp"

    # For direct Newton, regularization is an optional diagonal shift; for constrained_qp,
    # regularization is the Tikhonov / Levenberg-Marquardt penalty lambda in (A^T W A + lambda I).
    newton_shift = config.regularization if not is_qp else 0.0
    qp_reg = max(config.regularization, 1e-12) if is_qp else 0.0
    diag_shift = inv_dt - theta * r_prime + newton_shift

    rhs_work = rhs.copy()
    if is_dirichlet:
        rhs_work[0] = bc_delta_left
        rhs_work[-1] = bc_delta_right

    # Constraint row weights for constrained_qp (higher weight on hard Dirichlet BC rows)
    row_weights = np.ones(nx, dtype=float)
    if is_qp and is_dirichlet:
        row_weights[0] = max(config.bc_weight, 1.0)
        row_weights[-1] = max(config.bc_weight, 1.0)

    # ------------------------------------------------------------------ Sparse direct path
    if solver_kind == "sparse":
        if problem.spatial_scheme == "fd2":
            mat = _build_slab_matrix_fd2(problem, diag_shift, is_dirichlet=is_dirichlet)
            try:
                if is_qp:
                    w_mat = sparse.diags(row_weights, offsets=0, format="csc")
                    normal_mat = (mat.T @ w_mat @ mat) + qp_reg * sparse.eye(nx, format="csc")
                    normal_rhs = mat.T @ (row_weights * rhs_work)
                    sol = spsolve(normal_mat.tocsc(), normal_rhs)
                else:
                    sol = spsolve(mat, rhs_work)
                sol_arr = np.asarray(sol, dtype=float)
                ok = bool(np.all(np.isfinite(sol_arr)))
                return sol_arr, 1, ok
            except Exception:
                return np.zeros(nx, dtype=float), 0, False

        # Spectral dense direct solve when 'sparse' (direct) is explicitly requested
        assert problem._k2 is not None
        eye = np.eye(nx, dtype=float)
        lap_cols = np.fft.ifft(-problem._k2[:, None] * np.fft.fft(eye, axis=0), axis=0).real
        dense_mat = np.diag(diag_shift) - (theta * problem.diffusion) * lap_cols
        try:
            if is_qp:
                normal_mat = (dense_mat.T * row_weights) @ dense_mat + qp_reg * eye
                normal_rhs = dense_mat.T @ (row_weights * rhs_work)
                sol_arr = np.linalg.solve(normal_mat, normal_rhs)
            else:
                sol_arr = np.linalg.solve(dense_mat, rhs_work)
            ok = bool(np.all(np.isfinite(sol_arr)))
            return sol_arr, 1, ok
        except np.linalg.LinAlgError:
            return np.zeros(nx, dtype=float), 0, False

    # ---------------------------------------------------------- Matrix-free Krylov path
    matvec_a, rmatvec_a = _make_slab_matvecs(problem, diag_shift, is_dirichlet=is_dirichlet)

    # Build preconditioner M^{-1}
    m_op: LinearOperator | None = None
    if precond_kind == "spectral" and problem.spatial_scheme == "spectral":
        assert problem._k2 is not None
        mean_rp = float(np.mean(r_prime))
        denom = inv_dt + theta * problem.diffusion * problem._k2 - theta * mean_rp + newton_shift
        if is_qp:
            denom_eff = denom**2 + qp_reg
        else:
            denom_eff = np.where(np.abs(denom) < 1e-8, np.where(denom >= 0.0, 1e-8, -1e-8), denom)

        def _spec_precond(v: np.ndarray) -> np.ndarray:
            return np.fft.ifft(np.fft.fft(v) / denom_eff).real

        m_op = LinearOperator((nx, nx), matvec=_spec_precond, dtype=float)
    elif precond_kind == "multigrid" and problem.spatial_scheme == "fd2":
        slab_mat = _build_slab_matrix_fd2(problem, diag_shift, is_dirichlet=is_dirichlet)
        if is_qp:
            w_mat = sparse.diags(row_weights, offsets=0, format="csc")
            mg_mat = (slab_mat.T @ w_mat @ slab_mat + qp_reg * sparse.eye(nx, format="csc")).tocsc()
        else:
            mg_mat = slab_mat

        def _mg_precond(v: np.ndarray) -> np.ndarray:
            return _multigrid_vcycle_1d(mg_mat, v, problem.boundary.kind)

        m_op = LinearOperator((nx, nx), matvec=_mg_precond, dtype=float)
    elif precond_kind == "jacobi":
        if problem.spatial_scheme == "fd2":
            diag_est = diag_shift + theta * problem.diffusion * (2.0 / (problem.dx * problem.dx))
        else:
            assert problem._k2 is not None
            diag_est = diag_shift + theta * problem.diffusion * float(np.mean(problem._k2))
        if is_dirichlet:
            diag_est = diag_est.copy()
            diag_est[0] = 1.0
            diag_est[-1] = 1.0
        if is_qp:
            diag_eff = row_weights * (diag_est**2) + qp_reg
        else:
            diag_eff = np.where(
                np.abs(diag_est) < 1e-8, np.where(diag_est >= 0.0, 1e-8, -1e-8), diag_est
            )
        m_op = LinearOperator((nx, nx), matvec=lambda v: v / diag_eff, dtype=float)

    iter_count = 0

    def _cb(_rk: Any) -> None:
        nonlocal iter_count
        iter_count += 1

    if is_qp:
        # SPD normal-KKT system solved with matrix-free Conjugate Gradient
        def normal_matvec(v: np.ndarray) -> np.ndarray:
            return rmatvec_a(row_weights * matvec_a(v)) + qp_reg * v

        normal_op = LinearOperator((nx, nx), matvec=normal_matvec, dtype=float)
        normal_rhs = rmatvec_a(row_weights * rhs_work)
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
        lin_op = LinearOperator((nx, nx), matvec=matvec_a, dtype=float)
        sol_arr, info = gmres(
            lin_op,
            rhs_work,
            M=m_op,
            atol=1e-14,
            maxiter=config.krylov_maxiter,
            callback=_cb,
            callback_type="legacy",
            **_krylov_tol_kwargs(gmres, config.krylov_tol),
        )

    sol_arr = np.asarray(sol_arr, dtype=float)
    ok = bool(info == 0 and np.all(np.isfinite(sol_arr)))
    return sol_arr, max(iter_count, 1), ok


def _compute_defect_step(
    problem: SemilinearParabolicProblem,
    u: np.ndarray,
    defect: DefectDiagnostics,
    *,
    solver_kind: Literal["sparse", "matrix_free"],
    precond_kind: PreconditionerKind,
    config: DefectConfig,
) -> tuple[np.ndarray, int, bool]:
    """Solve the causal space-time linearized Law of Defect system ``J(u) delta_u = -r(u)``."""
    nt, nx = problem.shape
    theta = problem.theta
    delta = np.zeros((nt, nx), dtype=float)

    # Initial condition defect at t = t_0
    if config.enforce_ic:
        delta[0] = -defect.ic_defect

    total_linear_iters = 0
    for n in range(nt - 1):
        dt_n = float(problem.dt[n])
        inv_dt = 1.0 / dt_n
        rp_curr = problem.reaction_derivative(u[n])

        # Propagate delta[n] forward through B_n = (1/dt) I + (1 - theta) * (D L + R'(u^n))
        b_delta_n = (
            inv_dt * delta[n]
            + (1.0 - theta) * (
                problem.diffusion * problem.apply_laplacian(delta[n]) + rp_curr * delta[n]
            )
        )
        rhs = -defect.pde_defect[n] + b_delta_n

        bc_dl = -float(defect.bc_defect[n + 1, 0]) if problem.boundary.kind == "dirichlet" else 0.0
        bc_dr = -float(defect.bc_defect[n + 1, 1]) if problem.boundary.kind == "dirichlet" else 0.0

        delta_next, lit, ok = _solve_slab_linear_system(
            problem,
            u[n + 1],
            rhs,
            dt_n,
            bc_dl,
            bc_dr,
            solver_kind=solver_kind,
            precond_kind=precond_kind,
            config=config,
        )
        total_linear_iters += lit
        if not ok:
            return delta, total_linear_iters, False
        delta[n + 1] = delta_next

    return delta, total_linear_iters, True


def correct_semilinear_parabolic(
    problem: SemilinearParabolicProblem,
    u_init: np.ndarray,
    config: DefectConfig | None = None,
) -> DefectCorrectionResult:
    """Apply inference-time physics-constrained PDE defect correction to ``u_init``.

    Parameters
    ----------
    problem : :class:`SemilinearParabolicProblem` defining the PDE, IC, BCs, and bounds.
    u_init : frozen surrogate prediction of shape ``(nt, nx)``.
    config : optional :class:`DefectConfig` controlling formulation, linear solver,
        preconditioner, damping, trust-region, and stopping criteria.

    Returns
    -------
    :class:`DefectCorrectionResult` containing the corrected field, equation-level defects,
    convergence history, wall-clock overhead, and stall/fallback diagnostics.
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

    if cfg.linear_solver == "auto":
        solver_kind: Literal["sparse", "matrix_free"] = (
            "matrix_free" if problem.spatial_scheme == "spectral" else "sparse"
        )
    else:
        solver_kind = cfg.linear_solver
    precond_kind = _resolve_preconditioner(problem, cfg, solver_kind)

    initial_defect = compute_defect(problem, u0_pred, ic_weight=ic_w, bc_weight=bc_w)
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

    # If the initial prediction violates configured admissibility bounds and iterations are
    # allowed, project the working state onto the feasible box before running Newton/QP steps
    # so an out-of-bounds field with tiny equation residual cannot bypass admissibility.
    if not _is_admissible(initial_defect) and cfg.max_iter > 0:
        curr_u = problem.project_admissible(u0_pred)
        curr_defect = compute_defect(problem, curr_u, ic_weight=ic_w, bc_weight=bc_w)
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
            delta, lin_iters, ok = _compute_defect_step(
                problem,
                curr_u,
                curr_defect,
                solver_kind=solver_kind,
                precond_kind=precond_kind,
                config=cfg,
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

            # Trust-region scaling preserving Newton / KKT direction
            if raw_linf > trust_radius:
                delta = delta * (trust_radius / raw_linf)

            # Adaptive backtracking line search with admissibility projection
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
                    trial_defect = compute_defect(problem, trial, ic_weight=ic_w, bc_weight=bc_w)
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

            # Update trust region radius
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

    # Safe fallback guarantee: never return worse residual than best accepted (or initial) state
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
        linear_solver_used=solver_kind,
        formulation_used=cfg.formulation,
        preconditioner_used=precond_kind,
    )


@dataclass(frozen=True)
class DefectComparisonResult:
    """Before-vs-after comparison of a frozen surrogate against a known reference solution.

    Enforces the honest evaluation rule: a lower PDE residual is useful, but **never counts
    as a win if the solution error against the reference increases**.
    """

    case_name: str
    surrogate_name: str
    # Solution error against reference
    rel_l2_before: float
    rel_l2_after: float
    rmse_before: float
    rmse_after: float
    max_error_before: float
    max_error_after: float
    error_reduction_pct: float
    # PDE & constraint residuals
    pde_residual_before: float
    pde_residual_after: float
    ic_residual_before: float
    ic_residual_after: float
    bc_residual_before: float
    bc_residual_after: float
    total_residual_before: float
    total_residual_after: float
    residual_reduction_factor: float
    # Inference timing overhead
    surrogate_time_s: float
    correction_time_s: float
    total_time_s: float
    added_time_ms: float
    # Convergence & failure tracking
    iterations: int
    attempted_iterations: int
    converged: bool
    stalled: bool
    fallback_triggered: bool
    stall_reason: str
    residual_history: list[float]
    # Honest verdict
    residual_improved: bool
    pde_residual_improved: bool
    total_residual_improved: bool
    error_improved: bool
    win: bool
    status: OutcomeStatus
    note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _solution_errors(pred: np.ndarray, ref: np.ndarray) -> tuple[float, float, float]:
    """Return ``(rel_l2, rmse, max_error)`` of ``pred`` vs ``ref``."""
    err = np.asarray(pred, dtype=float) - np.asarray(ref, dtype=float)
    ref_arr = np.asarray(ref, dtype=float)
    l2_err = float(np.linalg.norm(err))
    l2_ref = float(np.linalg.norm(ref_arr))
    rel_l2 = l2_err / max(l2_ref, 1e-12)
    rmse = float(np.sqrt(np.mean(err**2)))
    max_err = float(np.max(np.abs(err)))
    return rel_l2, rmse, max_err


def evaluate_defect_correction(
    result: DefectCorrectionResult,
    u_reference: np.ndarray,
    *,
    surrogate_time_s: float = 0.0,
    case_name: str = "",
    surrogate_name: str = "frozen_surrogate",
    error_tol: float = 1e-12,
) -> DefectComparisonResult:
    """Compare frozen surrogate predictions before and after defect correction against a reference.

    A case is marked ``win=True`` **only** when both the PDE residual and the solution error
    against ``u_reference`` improve. If the PDE residual drops while the reference solution
    error worsens, ``win`` is ``False`` and ``status`` is ``"residual_only_error_degraded"``.
    """
    ref = np.asarray(u_reference, dtype=float)
    if ref.shape != result.u_initial.shape:
        raise ValueError(
            f"u_reference shape {ref.shape} does not match prediction shape {result.u_initial.shape}"
        )

    rel_b, rmse_b, max_b = _solution_errors(result.u_initial, ref)
    rel_a, rmse_a, max_a = _solution_errors(result.u_corrected, ref)
    err_red_pct = 100.0 * (rel_b - rel_a) / max(rel_b, 1e-12)

    pde_b = result.initial_defect.pde_rms
    pde_a = result.final_defect.pde_rms
    r_b = result.initial_defect.total_residual
    r_a = result.final_defect.total_residual
    res_factor = r_b / max(r_a, 1e-30)

    pde_residual_improved = pde_a < pde_b * (1.0 - 1e-12)
    pde_residual_degraded = pde_a > pde_b + 1e-12
    total_residual_improved = r_a < r_b * (1.0 - 1e-12)
    # Gate residual_improved and win strictly on actual PDE residual improvement,
    # keeping combined merit reduction (total_residual_improved) separate so an IC/BC
    # reduction cannot hide a PDE-residual regression.
    residual_improved = pde_residual_improved
    error_improved = rel_a < rel_b - error_tol
    error_degraded = rel_a > rel_b + error_tol

    if result.iterations == 0 and result.converged:
        status: OutcomeStatus = "unchanged"
        win = False
        note = "Frozen surrogate already satisfied residual tolerance; no correction applied."
    elif result.fallback_triggered and result.iterations == 0:
        status = "fallback"
        win = False
        note = result.stall_reason or "Correction step rejected; reverted to frozen surrogate."
    elif error_degraded:
        status = "residual_only_error_degraded"
        win = False
        note = (
            f"Lower residual ({r_b:.3e} -> {r_a:.3e}) NOT counted as a win: "
            f"relative L2 error increased ({rel_b:.3e} -> {rel_a:.3e})."
        )
    elif pde_residual_degraded:
        status = "pde_residual_degraded"
        win = False
        note = (
            f"PDE residual increased ({pde_b:.3e} -> {pde_a:.3e}) despite combined merit "
            f"({r_b:.3e} -> {r_a:.3e}); NOT counted as a win."
        )
    elif error_improved and pde_residual_improved:
        status = "improved"
        win = True
        note = (
            f"Both solution error (-{err_red_pct:.1f}%) and PDE residual "
            f"({pde_b:.3e} -> {pde_a:.3e}; total merit {res_factor:.1f}x reduction) improved."
        )
        if result.stalled:
            note += f" Note: terminated early ({result.stall_reason})."
    elif result.stalled:
        status = "stalled"
        win = False
        note = result.stall_reason or "Correction stalled without improving solution error."
    else:
        status = "unchanged"
        win = False
        note = "No simultaneous improvement in solution error and PDE residual."

    total_time = float(surrogate_time_s) + float(result.correction_time_s)
    return DefectComparisonResult(
        case_name=case_name,
        surrogate_name=surrogate_name,
        rel_l2_before=rel_b,
        rel_l2_after=rel_a,
        rmse_before=rmse_b,
        rmse_after=rmse_a,
        max_error_before=max_b,
        max_error_after=max_a,
        error_reduction_pct=err_red_pct,
        pde_residual_before=pde_b,
        pde_residual_after=pde_a,
        ic_residual_before=result.initial_defect.ic_rms,
        ic_residual_after=result.final_defect.ic_rms,
        bc_residual_before=result.initial_defect.bc_rms,
        bc_residual_after=result.final_defect.bc_rms,
        total_residual_before=r_b,
        total_residual_after=r_a,
        residual_reduction_factor=res_factor,
        surrogate_time_s=float(surrogate_time_s),
        correction_time_s=float(result.correction_time_s),
        total_time_s=total_time,
        added_time_ms=1e3 * float(result.correction_time_s),
        iterations=result.iterations,
        attempted_iterations=result.attempted_iterations,
        converged=result.converged,
        stalled=result.stalled,
        fallback_triggered=result.fallback_triggered,
        stall_reason=result.stall_reason,
        residual_history=list(result.residual_history),
        residual_improved=residual_improved,
        pde_residual_improved=pde_residual_improved,
        total_residual_improved=total_residual_improved,
        error_improved=error_improved,
        win=win,
        status=status,
        note=note,
    )


class FrozenSurrogateCorrector:
    """Model-agnostic wrapper applying inference-time PDE defect correction to any frozen surrogate.

    The wrapped ``predict_fn`` is never retrained or mutated. It may accept:
    - ``predict_fn(problem) -> ndarray[(nt, nx)]`` (default ``mode="problem"``),
    - a coordinate model ``model(xt) -> (N, 1)`` (``mode="coords"``, works directly with
      frozen PyTorch ``nn.Module`` PINNs under ``torch.no_grad()``), or
    - an autoregressive single-step callable ``step(u) -> u_next`` (``mode="stepper"``).
    """

    def __init__(
        self,
        surrogate: Callable[..., Any],
        *,
        mode: Literal["problem", "coords", "stepper"] = "problem",
        config: DefectConfig | None = None,
        name: str = "frozen_surrogate",
    ) -> None:
        if mode not in ("problem", "coords", "stepper"):
            raise ValueError(f"mode must be 'problem', 'coords', or 'stepper', got {mode!r}")
        self.surrogate = surrogate
        self.mode = mode
        self.config = config or DefectConfig()
        self.name = name

    def predict_raw(self, problem: SemilinearParabolicProblem) -> tuple[np.ndarray, float]:
        """Run only the frozen surrogate and return ``(u_hat, elapsed_seconds)``."""
        t0 = time.perf_counter()
        if self.mode == "problem":
            out = np.asarray(self.surrogate(problem), dtype=float)
        elif self.mode == "stepper":
            nt = len(problem.t)
            traj = np.empty(problem.shape, dtype=float)
            traj[0] = problem.u0
            for n in range(nt - 1):
                traj[n + 1] = np.asarray(self.surrogate(traj[n]), dtype=float)
            out = traj
        else:  # coords: (x, t) -> u(x, t)
            X, T = np.meshgrid(problem.x, problem.t, indexing="xy")
            pts = np.stack([X.ravel(), T.ravel()], axis=1)
            out = self._eval_coords(pts).reshape(problem.shape)
        elapsed = time.perf_counter() - t0
        return out, elapsed

    def _eval_coords(self, pts: np.ndarray) -> np.ndarray:
        """Evaluate coordinate model without modifying weights (supports PyTorch modules and callables)."""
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
                        if hasattr(pred_t, "detach"):
                            return pred_t.detach().cpu().numpy().astype(float)
                        return np.asarray(pred_t, dtype=float)
                finally:
                    if was_training:
                        self.surrogate.train()
        except ImportError:
            pass
        return np.asarray(self.surrogate(pts), dtype=float)

    def predict(
        self,
        problem: SemilinearParabolicProblem,
        *,
        config: DefectConfig | None = None,
    ) -> tuple[DefectCorrectionResult, float]:
        """Run frozen surrogate inference followed by defect correction.

        Returns ``(DefectCorrectionResult, surrogate_time_s)``.
        """
        u_hat, surrogate_time = self.predict_raw(problem)
        res = correct_semilinear_parabolic(problem, u_hat, config=config or self.config)
        return res, surrogate_time

    def evaluate(
        self,
        problem: SemilinearParabolicProblem,
        u_reference: np.ndarray,
        *,
        case_name: str = "",
        config: DefectConfig | None = None,
    ) -> tuple[DefectComparisonResult, DefectCorrectionResult]:
        """Predict, correct, and honestly compare before vs. after against ``u_reference``."""
        res, surrogate_time = self.predict(problem, config=config)
        comp = evaluate_defect_correction(
            res,
            u_reference,
            surrogate_time_s=surrogate_time,
            case_name=case_name or problem.name,
            surrogate_name=self.name,
        )
        return comp, res
