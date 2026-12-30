"""Native PINNeAPPle integrations, unstructured graph/FEM defect family, and audit bridges (#3662).

Pass-3 extension of inference-time physics-constrained PDE defect correction:

- :class:`GraphEllipticProblem`: unstructured 2-D P1 triangular finite-element and
  weighted graph-Laplacian semilinear elliptic defect problem compatible with frozen
  GNN / MeshGraphNet surrogates via :class:`DefectProblemProtocol`.
- :func:`measure_conservation_drift` & :func:`run_defect_correction_profiled`: discrete
  conservation-law drift and ``tracemalloc`` peak-memory profiling alongside residual
  and reference-error diagnostics.
- :func:`defect_correction_to_trust_report`: translates defect-correction outcomes into
  PINNeAPPle's canonical :class:`pinneapple_analysis.trust.TrustReport` (``APPROVED`` /
  ``REVIEW`` / ``REJECT``) using the ``supports`` / ``contradicts`` / ``not_run`` check
  vocabulary.
- :func:`problem_from_pde_declaration` & :func:`problem_from_physical_problem`: adapters
  from :class:`pinneapple_analysis.surrogate.pde.PDEDeclaration` and
  :class:`pinneapple.PhysicalProblem` presets directly into defect-correction problems.
"""

from __future__ import annotations

import tracemalloc
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse

from pinneapple_analysis.trust.trust_report import (
    CONTRADICTS,
    NOT_RUN,
    SUPPORTS,
    Check,
    TrustReport,
)

from .defect_correction import (
    BoundarySpec,
    DefectComparisonResult,
    DefectConfig,
    DefectCorrectionResult,
    DefectDiagnostics,
    SemilinearParabolicProblem,
    correct_semilinear_parabolic,
    evaluate_defect_correction,
)
from .defect_families import (
    Burgers1DProblem,
    DefectProblemProtocol,
    Elliptic2DProblem,
    _bound_violation,
    _clip_bounds,
    _solve_linear_operator_system,
    run_defect_correction,
)
from .pde import PDEDeclaration

__all__ = [
    "ConservationDiagnostics",
    "GraphEllipticProblem",
    "ProfiledDefectResult",
    "defect_correction_to_trust_report",
    "measure_conservation_drift",
    "problem_from_pde_declaration",
    "problem_from_physical_problem",
    "run_defect_correction_profiled",
]


# ===========================================================================
# Unstructured 2-D P1 FEM / Graph-Laplacian Elliptic Family (GNN-compatible)
# ===========================================================================


def _connectivity(values: Any, width: int, n_nodes: int, label: str) -> np.ndarray:
    """Reject malformed connectivity before NumPy can silently truncate indices."""
    indices = np.asarray(values)
    if indices.ndim != 2 or indices.shape[1] != width or len(indices) < 1:
        raise ValueError(f"{label} must have shape (N, {width}), got {indices.shape}")
    if not np.issubdtype(indices.dtype, np.integer):
        raise ValueError(f"{label} must contain integer indices")
    if np.any(indices < 0) or np.any(indices >= n_nodes):
        raise ValueError(f"{label} indices out of range for nodes")
    if np.any(np.diff(np.sort(indices, axis=1), axis=1) == 0):
        raise ValueError(f"{label} must not repeat an index within an element")
    return indices.astype(int, copy=False)


def _require_pinned_components(
    n_nodes: int, edges: np.ndarray, boundary_mask: np.ndarray,
) -> None:
    """Without an explicit nullspace treatment every component needs a Dirichlet pin."""
    from scipy.sparse.csgraph import connected_components

    graph = sparse.coo_matrix(
        (np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n_nodes, n_nodes)
    )
    n_components, labels = connected_components(graph, directed=False)
    if len(np.unique(labels[boundary_mask])) != n_components:
        raise ValueError("each connected component requires a Dirichlet boundary pin")


def _detect_triangulation_boundary(n_nodes: int, triangles: np.ndarray) -> np.ndarray:
    """Return boolean mask of nodes lying on boundary edges (shared by exactly 1 triangle)."""
    edge_counts: dict[tuple[int, int], int] = {}
    for tri in triangles:
        i, j, k = int(tri[0]), int(tri[1]), int(tri[2])
        for a, b in ((i, j), (j, k), (k, i)):
            key = (a, b) if a < b else (b, a)
            edge_counts[key] = edge_counts.get(key, 0) + 1
    mask = np.zeros(n_nodes, dtype=bool)
    for (a, b), count in edge_counts.items():
        if count > 2:
            raise ValueError("non-manifold triangulation edge shared by more than two triangles")
        if count == 1:
            mask[a] = True
            mask[b] = True
    return mask


@dataclass
class GraphEllipticProblem:
    """Semilinear elliptic PDE on an unstructured 2-D triangular mesh or weighted graph.

    Supports two discrete operators over ``N`` nodes:

    1. **2-D P1 triangular finite elements** (``triangles`` of shape ``(M, 3)``):
       assembles the exact linear-Lagrange stiffness matrix ``K`` and lumped dual-cell
       mass ``M`` for ``-div(a grad u) + c(u) - f = 0`` with strong-form lumped residual
       ``(K u)_i / M_i + c(u_i) - f_i = 0`` on interior nodes and exact Dirichlet BCs
       on boundary nodes.
    2. **Weighted undirected graph** (``edges`` of shape ``(E, 2)``):
       assembles the symmetric positive-semidefinite graph Laplacian ``L = D - W`` for
       ``(L u)_i + c(u_i) - f_i = 0`` on interior nodes and Dirichlet BCs on pinned
       boundary nodes.

    Implements :class:`DefectProblemProtocol` so frozen GNN / MeshGraphNet or coordinate
    surrogates can be corrected at inference time via :func:`run_defect_correction` or
    :class:`FrozenMultiFamilyCorrector`.
    """

    nodes: np.ndarray
    forcing: np.ndarray
    triangles: np.ndarray | None = None
    edges: np.ndarray | None = None
    edge_weights: np.ndarray | None = None
    diffusivity: float | np.ndarray = 1.0
    reaction: Callable[[np.ndarray], np.ndarray] | None = None
    reaction_prime: Callable[[np.ndarray], np.ndarray] | None = None
    boundary_mask: np.ndarray | None = None
    boundary_values: float | np.ndarray = 0.0
    bounds: tuple[float | None, float | None] | None = None
    name: str = "graph_elliptic"

    def __post_init__(self) -> None:
        self.nodes = np.asarray(self.nodes, dtype=float)
        if self.nodes.ndim != 2 or self.nodes.shape[0] < 3:
            raise ValueError(f"nodes must have shape (N, d) with N >= 3, got {self.nodes.shape}")
        if self.nodes.shape[1] < 1 or not np.all(np.isfinite(self.nodes)):
            raise ValueError("nodes must contain finite coordinates")
        n_nodes = self.nodes.shape[0]

        self.forcing = np.asarray(self.forcing, dtype=float)
        if self.forcing.shape != (n_nodes,):
            raise ValueError(f"forcing shape {self.forcing.shape} != {(n_nodes,)}")
        if not np.all(np.isfinite(self.forcing)):
            raise ValueError("forcing must contain finite values")
        raw_diff = np.asarray(self.diffusivity, dtype=float)
        if not np.all(np.isfinite(raw_diff)) or np.any(raw_diff <= 0.0):
            raise ValueError("diffusivity must be finite and strictly positive")

        if self.triangles is None and self.edges is None:
            raise ValueError("Specify either triangles (M, 3) for 2-D P1 FEM or edges (E, 2) for graph mode")

        if self.triangles is not None:
            if self.nodes.shape[1] != 2:
                raise ValueError(
                    f"2-D P1 triangular FEM requires nodes of shape (N, 2), got {self.nodes.shape}"
                )
            self.triangles = _connectivity(self.triangles, 3, n_nodes, "triangles")
            if len(np.unique(self.triangles)) != n_nodes:
                raise ValueError("triangulation contains orphan nodes")
            if len(np.unique(np.sort(self.triangles, axis=1), axis=0)) != len(self.triangles):
                raise ValueError("triangulation contains duplicate triangles")
            detected_boundary = _detect_triangulation_boundary(n_nodes, self.triangles)
            if self.boundary_mask is None:
                self._boundary_mask = detected_boundary
            else:
                self._boundary_mask = np.asarray(self.boundary_mask, dtype=bool)
            # FEM topology is authoritative; optional GNN edges must match it.
            fem_edges = np.unique(np.sort(np.concatenate([
                self.triangles[:, [0, 1]], self.triangles[:, [1, 2]],
                self.triangles[:, [2, 0]],
            ]), axis=1), axis=0)
            if self.edges is None:
                self.edges = fem_edges
            else:
                self.edges = _connectivity(self.edges, 2, n_nodes, "edges")
                supplied = np.unique(np.sort(self.edges, axis=1), axis=0)
                if not np.array_equal(supplied, fem_edges):
                    raise ValueError("supplied edges do not match FEM topology")
            self._mode = "fem_p1"
        else:
            assert self.edges is not None
            self.edges = _connectivity(self.edges, 2, n_nodes, "edges")
            if self.boundary_mask is None:
                self._boundary_mask = np.zeros(n_nodes, dtype=bool)
            else:
                self._boundary_mask = np.asarray(self.boundary_mask, dtype=bool)
            self._mode = "graph"

        if self._boundary_mask.shape != (n_nodes,):
            raise ValueError(f"boundary_mask shape {self._boundary_mask.shape} != {(n_nodes,)}")

        if np.isscalar(self.boundary_values):
            self._bc_vals = np.full(n_nodes, float(self.boundary_values), dtype=float)
        else:
            self._bc_vals = np.asarray(self.boundary_values, dtype=float)
            if self._bc_vals.shape != (n_nodes,):
                raise ValueError(f"boundary_values shape {self._bc_vals.shape} != {(n_nodes,)}")
        if not np.all(np.isfinite(self._bc_vals)):
            raise ValueError("boundary_values must contain finite values")
        if self.boundary_mask is not None and np.asarray(self.boundary_mask).dtype != np.dtype(bool):
            raise ValueError("boundary_mask must contain boolean values")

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

        if self._mode == "fem_p1":
            _require_pinned_components(n_nodes, self.edges, self._boundary_mask)
            self._op_csc, self._lumped_mass = self._build_fem_p1_operator()
        else:
            self._op_csc, self._lumped_mass = self._build_graph_laplacian()

    @classmethod
    def from_structured_triangulation(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        forcing: np.ndarray,
        *,
        diffusivity: float | np.ndarray = 1.0,
        reaction: Callable[[np.ndarray], np.ndarray] | None = None,
        reaction_prime: Callable[[np.ndarray], np.ndarray] | None = None,
        boundary_values: float | np.ndarray = 0.0,
        bounds: tuple[float | None, float | None] | None = None,
        name: str = "graph_elliptic_structured",
    ) -> GraphEllipticProblem:
        """Build a 2-D P1 triangular mesh from tensor-product axes ``(x, y)``."""
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        nx, ny = len(x_arr), len(y_arr)
        X, Y = np.meshgrid(x_arr, y_arr, indexing="xy")
        nodes = np.stack([X.ravel(), Y.ravel()], axis=1)

        tris: list[tuple[int, int, int]] = []
        for j in range(ny - 1):
            for i in range(nx - 1):
                n00 = j * nx + i
                n10 = j * nx + (i + 1)
                n01 = (j + 1) * nx + i
                n11 = (j + 1) * nx + (i + 1)
                tris.append((n00, n10, n11))
                tris.append((n00, n11, n01))

        f_arr = np.asarray(forcing, dtype=float).ravel()
        a_val = diffusivity if np.isscalar(diffusivity) else np.asarray(diffusivity, dtype=float).ravel()
        bc_val = (
            boundary_values
            if np.isscalar(boundary_values)
            else np.asarray(boundary_values, dtype=float).ravel()
        )
        return cls(
            nodes=nodes,
            forcing=f_arr,
            triangles=np.array(tris, dtype=int),
            diffusivity=a_val,
            reaction=reaction,
            reaction_prime=reaction_prime,
            boundary_values=bc_val,
            bounds=bounds,
            name=name,
        )

    @classmethod
    def from_delaunay(
        cls,
        nodes: np.ndarray,
        forcing: np.ndarray,
        *,
        diffusivity: float | np.ndarray = 1.0,
        reaction: Callable[[np.ndarray], np.ndarray] | None = None,
        reaction_prime: Callable[[np.ndarray], np.ndarray] | None = None,
        boundary_mask: np.ndarray | None = None,
        boundary_values: float | np.ndarray = 0.0,
        bounds: tuple[float | None, float | None] | None = None,
        name: str = "graph_elliptic_delaunay",
    ) -> GraphEllipticProblem:
        """Triangulate an arbitrary 2-D point cloud via ``scipy.spatial.Delaunay``."""
        from scipy.spatial import Delaunay

        pts = np.asarray(nodes, dtype=float)
        tri = Delaunay(pts)
        return cls(
            nodes=pts,
            forcing=forcing,
            triangles=tri.simplices,
            diffusivity=diffusivity,
            reaction=reaction,
            reaction_prime=reaction_prime,
            boundary_mask=boundary_mask,
            boundary_values=boundary_values,
            bounds=bounds,
            name=name,
        )

    def _build_fem_p1_operator(self) -> tuple[sparse.csc_matrix, np.ndarray]:
        """Assemble lumped-mass-normalized P1 FEM operator ``M^{-1} K`` (zero on Dirichlet rows)."""
        assert self.triangles is not None
        n_nodes = self.nodes.shape[0]
        n_tris = self.triangles.shape[0]

        if np.isscalar(self.diffusivity):
            a_tri = np.full(n_tris, float(self.diffusivity), dtype=float)
        else:
            a_arr = np.asarray(self.diffusivity, dtype=float)
            if a_arr.shape == (n_tris,):
                a_tri = a_arr
            elif a_arr.shape == (n_nodes,):
                a_tri = np.mean(a_arr[self.triangles], axis=1)
            else:
                raise ValueError(
                    f"diffusivity shape {a_arr.shape} must be scalar, (M,)={n_tris}, or (N,)={n_nodes}"
                )
        if not np.all(np.isfinite(a_tri)) or np.any(a_tri <= 0.0):
            raise ValueError("diffusivity must be finite and strictly positive")

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        mass = np.zeros(n_nodes, dtype=float)

        coords = self.nodes
        for t_idx in range(n_tris):
            v0, v1, v2 = int(self.triangles[t_idx, 0]), int(self.triangles[t_idx, 1]), int(self.triangles[t_idx, 2])
            x0, y0 = coords[v0, 0], coords[v0, 1]
            x1, y1 = coords[v1, 0], coords[v1, 1]
            x2, y2 = coords[v2, 0], coords[v2, 1]
            twice_area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            area = 0.5 * abs(twice_area)
            if not np.isfinite(area) or area <= 1e-15:
                raise ValueError(f"Degenerate triangle at index {t_idx} with area {area:.3e}")

            b = (y1 - y2, y2 - y0, y0 - y1)
            c = (x2 - x1, x0 - x2, x1 - x0)
            verts = (v0, v1, v2)
            coeff = float(a_tri[t_idx]) / (4.0 * area)
            third_area = area / 3.0
            for a_i in range(3):
                mass[verts[a_i]] += third_area
                for b_i in range(3):
                    rows.append(verts[a_i])
                    cols.append(verts[b_i])
                    vals.append(coeff * (b[a_i] * b[b_i] + c[a_i] * c[b_i]))

        stiff = sparse.csc_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes))
        if not np.all(np.isfinite(mass)) or np.any(mass <= 0.0):
            raise ValueError("FEM lumped mass must be finite and strictly positive")
        if not np.all(np.isfinite(stiff.data)):
            raise ValueError("FEM stiffness assembly is non-finite")
        inv_mass = np.where(self._boundary_mask, 0.0, 1.0 / mass)
        op = (sparse.diags(inv_mass, offsets=0, format="csc") @ stiff).tocsc()
        if not np.all(np.isfinite(op.data)):
            raise ValueError("FEM operator is non-finite")
        return op, mass

    def _build_graph_laplacian(self) -> tuple[sparse.csc_matrix, np.ndarray]:
        """Assemble weighted graph Laplacian ``L = D - W`` (zero on Dirichlet boundary rows)."""
        assert self.edges is not None
        n_nodes = self.nodes.shape[0]
        n_edges = self.edges.shape[0]

        if self.edge_weights is None:
            w_e = np.ones(n_edges, dtype=float)
        else:
            w_e = np.asarray(self.edge_weights, dtype=float)
            if w_e.shape != (n_edges,):
                raise ValueError(f"edge_weights shape {w_e.shape} != {(n_edges,)}")
        if not np.all(np.isfinite(w_e)) or np.any(w_e < 0.0):
            raise ValueError("edge_weights must be finite and non-negative")

        if np.isscalar(self.diffusivity):
            a_e = np.full(n_edges, float(self.diffusivity), dtype=float)
        else:
            a_arr = np.asarray(self.diffusivity, dtype=float)
            if a_arr.shape == (n_edges,):
                a_e = a_arr
            elif a_arr.shape == (n_nodes,):
                a_e = 0.5 * (a_arr[self.edges[:, 0]] + a_arr[self.edges[:, 1]])
            else:
                raise ValueError(
                    f"diffusivity shape {a_arr.shape} must be scalar, (E,)={n_edges}, or (N,)={n_nodes}"
                )
        if not np.all(np.isfinite(a_e)) or np.any(a_e <= 0.0):
            raise ValueError("diffusivity must be finite and strictly positive")

        eff_w = w_e * a_e
        if not np.all(np.isfinite(eff_w)):
            raise ValueError("effective graph weights must be finite")
        _require_pinned_components(n_nodes, self.edges[eff_w > 0.0], self._boundary_mask)
        u_idx = self.edges[:, 0]
        v_idx = self.edges[:, 1]
        rows = np.concatenate([u_idx, v_idx, u_idx, v_idx])
        cols = np.concatenate([u_idx, v_idx, v_idx, u_idx])
        vals = np.concatenate([eff_w, eff_w, -eff_w, -eff_w])
        lap = sparse.csc_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes))
        if not np.all(np.isfinite(lap.data)):
            raise ValueError("graph Laplacian is non-finite")
        row_scale = np.where(self._boundary_mask, 0.0, 1.0)
        op = (sparse.diags(row_scale, offsets=0, format="csc") @ lap).tocsc()
        return op, np.ones(n_nodes, dtype=float)

    @property
    def shape(self) -> tuple[int]:
        return (self.nodes.shape[0],)

    @property
    def boundary_indices(self) -> np.ndarray:
        return np.flatnonzero(self._boundary_mask)

    @property
    def interior_indices(self) -> np.ndarray:
        return np.flatnonzero(~self._boundary_mask)

    def project_admissible(self, u: np.ndarray) -> np.ndarray:
        return _clip_bounds(u, self.bounds)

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

        pde_defect = np.asarray(self._op_csc @ u_arr, dtype=float) + self._c_fn(u_arr) - self.forcing
        has_bc = bool(np.any(self._boundary_mask))
        if has_bc:
            bc_diff = u_arr[self._boundary_mask] - self._bc_vals[self._boundary_mask]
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

        pde_rms = float(np.sqrt(np.mean(interior**2))) if interior.size > 0 else 0.0
        pde_linf = float(np.max(np.abs(interior))) if interior.size > 0 else 0.0
        merit_bc_w = bc_weight if has_bc else 0.0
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
        """Assemble exact sparse Jacobian ``J(u)`` (identity rows on Dirichlet boundary nodes).

        Boundary rows retain identity entries when ``enforce_bc=False`` so the linear system
        remains non-singular while holding boundary values fixed at the surrogate prediction.
        """
        del enforce_bc
        u_arr = np.asarray(u, dtype=float)
        diag_vals = self._cp_fn(u_arr).copy()
        if np.any(self._boundary_mask):
            diag_vals[self._boundary_mask] = 1.0
        return (self._op_csc + sparse.diags(diag_vals, offsets=0, format="csc")).tocsc()

    def solve_linear_defect(
        self,
        u: np.ndarray,
        defect: DefectDiagnostics,
        config: DefectConfig,
    ) -> tuple[np.ndarray, int, bool, str, str]:
        u_arr = np.asarray(u, dtype=float)
        rhs = -defect.pde_defect.copy()
        has_bc = bool(np.any(self._boundary_mask))

        if has_bc and not config.enforce_bc:
            # Eliminate fixed Dirichlet boundary DOFs from the linear solve so boundary
            # values stay strictly unchanged (0.0 drift even under regularized constrained_qp).
            # Precedence: if enforce_bounds=True and an initial boundary value already lies
            # outside problem.bounds, run_defect_correction clips the initial state into
            # problem.bounds first; subsequent steps preserve that projected boundary.
            jac_full = self.build_jacobian(u_arr, enforce_bc=False)
            int_idx = self.interior_indices
            if int_idx.size == 0:
                return np.zeros_like(u_arr), 0, True, config.linear_solver, "none"
            j_ii = jac_full[int_idx, :][:, int_idx].tocsc()
            rhs_i = rhs[int_idx]
            sol_i, lin_iters, ok, solver_used, precond_used = _solve_linear_operator_system(
                j_ii,
                rhs_i,
                config=config,
                row_weights=np.ones(int_idx.size, dtype=float),
            )
            sol = np.zeros_like(u_arr)
            sol[int_idx] = sol_i
            return sol, lin_iters, ok, solver_used, precond_used

        row_weights = np.ones(u_arr.size, dtype=float)
        if has_bc:
            rhs[self._boundary_mask] = self._bc_vals[self._boundary_mask] - u_arr[self._boundary_mask]
            row_weights[self._boundary_mask] = max(config.bc_weight, 1.0)

        jac = self.build_jacobian(u_arr, enforce_bc=config.enforce_bc)
        sol, lin_iters, ok, solver_used, precond_used = _solve_linear_operator_system(
            jac,
            rhs,
            config=config,
            row_weights=row_weights,
        )
        return sol, lin_iters, ok, solver_used, precond_used


# ===========================================================================
# Conservation & Memory Profiling Diagnostics
# ===========================================================================


@dataclass(frozen=True)
class ConservationDiagnostics:
    """Discrete conservation-law drift before vs. after defect correction."""

    quantity_name: str
    initial_quantity: float
    series_before: np.ndarray
    series_after: np.ndarray
    max_abs_drift_before: float
    max_abs_drift_after: float
    max_rel_drift_before: float
    max_rel_drift_after: float
    conservation_improved: bool


@dataclass(frozen=True)
class ProfiledDefectResult:
    """Defect-correction result augmented with peak memory and conservation diagnostics."""

    result: DefectCorrectionResult
    comparison: DefectComparisonResult | None
    conservation: ConservationDiagnostics | None
    peak_memory_bytes: int | None
    current_memory_bytes: int


def _default_conservation_fn(
    problem: Any,
) -> tuple[str, Callable[[np.ndarray], np.ndarray]] | None:
    """Return a physically valid discrete invariant for conservative problem configurations."""
    if (
        isinstance(problem, Burgers1DProblem)
        and problem.boundary.kind == "periodic"
        and problem.forcing is None
    ):
        dx = float(problem.dx)
        return ("total_mass", lambda u: dx * np.sum(np.asarray(u, dtype=float), axis=1))
    if (
        isinstance(problem, SemilinearParabolicProblem)
        and problem.boundary.kind == "periodic"
        and problem.reaction == "none"
        and problem.forcing is None
    ):
        dx = float(problem.dx)
        return ("total_mass", lambda u: dx * np.sum(np.asarray(u, dtype=float), axis=1))
    return None


def measure_conservation_drift(
    problem: Any,
    u_before: np.ndarray,
    u_after: np.ndarray,
    *,
    quantity_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    quantity_name: str = "conserved_quantity",
    reference_initial: float | None = None,
) -> ConservationDiagnostics | None:
    """Measure discrete conservation drift before and after defect correction.

    Returns ``None`` when no conservation invariant applies to ``problem`` and no custom
    ``quantity_fn`` is provided. A custom invariant must be evaluable on physical
    ``problem.u0`` or supply an explicit finite ``reference_initial``; the predicted
    initial state is not an independent conservation reference.
    """
    inferred_mass = False
    if quantity_fn is None:
        inferred = _default_conservation_fn(problem)
        if inferred is None:
            return None
        quantity_name, quantity_fn = inferred
        inferred_mass = True

    q_before = np.asarray(quantity_fn(u_before), dtype=float)
    q_after = np.asarray(quantity_fn(u_after), dtype=float)
    if (q_before.ndim != 1 or q_after.ndim != 1
            or q_before.size < 2 or q_after.size != q_before.size):
        raise ValueError(
            f"quantity_fn must return a 1-D time series of length >= 2; got {q_before.shape} and {q_after.shape}"
        )
    if not np.all(np.isfinite(q_before)) or not np.all(np.isfinite(q_after)):
        raise ValueError("quantity_fn must return finite values")
    if hasattr(problem, "t") and q_before.size != len(problem.t):
        raise ValueError("quantity_fn time series must align with problem.t")

    if reference_initial is not None:
        q0 = float(reference_initial)
    elif inferred_mass and hasattr(problem, "u0") and hasattr(problem, "dx"):
        q0 = float(float(problem.dx) * np.sum(np.asarray(problem.u0, dtype=float)))
    elif hasattr(problem, "u0"):
        try:
            q0_arr = np.asarray(
                quantity_fn(np.expand_dims(np.asarray(problem.u0, dtype=float), axis=0)), dtype=float
            )
        except Exception as exc:
            raise ValueError("quantity_fn cannot evaluate physical u0; supply reference_initial") from exc
        if q0_arr.shape != (1,):
            raise ValueError("quantity_fn must return one value for physical u0; supply reference_initial")
        q0 = float(q0_arr[0])
    else:
        raise ValueError("no physical initial quantity is available; supply reference_initial")
    if not np.isfinite(q0):
        raise ValueError("reference_initial must be finite")

    denom = max(abs(q0), 1e-12)
    abs_before = float(np.max(np.abs(q_before - q0)))
    abs_after = float(np.max(np.abs(q_after - q0)))
    rel_before = abs_before / denom
    rel_after = abs_after / denom

    return ConservationDiagnostics(
        quantity_name=quantity_name,
        initial_quantity=q0,
        series_before=q_before,
        series_after=q_after,
        max_abs_drift_before=abs_before,
        max_abs_drift_after=abs_after,
        max_rel_drift_before=rel_before,
        max_rel_drift_after=rel_after,
        conservation_improved=bool(abs_after <= abs_before + 1e-15),
    )


def run_defect_correction_profiled(
    problem: SemilinearParabolicProblem | DefectProblemProtocol,
    u_init: np.ndarray,
    config: DefectConfig | None = None,
    *,
    reference: np.ndarray | None = None,
    surrogate_time_s: float = 0.0,
    case_name: str = "",
    surrogate_name: str = "frozen_surrogate",
    quantity_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    quantity_name: str = "conserved_quantity",
    reference_initial: float | None = None,
) -> ProfiledDefectResult:
    """Profile correction and conservation. Peak is unavailable when the caller is already tracing.

    The caller's high-water mark is never reset. Current bytes are the nonnegative
    net growth of traced allocations, not process RSS or native/GPU memory.
    """
    was_tracing = tracemalloc.is_tracing()
    if was_tracing:
        mem_start, _ = tracemalloc.get_traced_memory()
    else:
        tracemalloc.start()
        mem_start = 0

    try:
        if isinstance(problem, SemilinearParabolicProblem):
            res = correct_semilinear_parabolic(problem, u_init, config=config)
        else:
            res = run_defect_correction(problem, u_init, config=config)
        curr_mem, peak_mem = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()

    comp: DefectComparisonResult | None = None
    if reference is not None:
        comp = evaluate_defect_correction(
            res,
            reference,
            surrogate_time_s=surrogate_time_s,
            case_name=case_name or getattr(problem, "name", "case"),
            surrogate_name=surrogate_name,
        )

    cons = measure_conservation_drift(
        problem,
        res.u_initial,
        res.u_corrected,
        quantity_fn=quantity_fn,
        quantity_name=quantity_name,
        reference_initial=reference_initial,
    )
    return ProfiledDefectResult(
        result=res,
        comparison=comp,
        conservation=cons,
        peak_memory_bytes=None if was_tracing else max(0, int(peak_mem - mem_start)),
        current_memory_bytes=max(0, int(curr_mem - mem_start)),
    )


# ===========================================================================
# Native PINNeAPPle TrustReport Bridge
# ===========================================================================


def defect_correction_to_trust_report(
    result: DefectCorrectionResult,
    *,
    problem: Any = None,
    comparison: DefectComparisonResult | None = None,
    conservation: ConservationDiagnostics | None = None,
    pde_tol: float = 1e-4,
    bc_tol: float = 1e-4,
    ic_tol: float = 1e-4,
    rel_l2_tol: float = 1e-2,
    conservation_tol: float = 1e-3,
    bounds_enforced: bool | None = None,
    model_name: str = "",
    min_coverage: float | None = None,
    min_score: float | None = None,
) -> TrustReport:
    """Convert defect-correction diagnostics into a native :class:`TrustReport`.

    Uses PINNeAPPle's ``supports`` / ``contradicts`` / ``not_run`` vocabulary and enforces
    the honest no-degradation rule. Native TrustReport policy defaults are used unless
    explicit thresholds are supplied:

    - A PDE residual increase vs. initial prediction marks ``pde_residual`` as
      ``contradicts`` (critical -> ``REJECT``).
    - A reference-error increase (``comparison.win is False``) marks
      ``reference_accuracy`` as ``contradicts`` (critical -> ``REJECT``) even when the
      PDE residual dropped by orders of magnitude.
    """
    src = "pinneapple_analysis.surrogate.defect_correction"
    init_d = result.initial_defect
    fin_d = result.final_defect
    checks: list[Check] = []

    # 1. PDE residual (critical): must meet tolerance AND not degrade vs. initial PDE RMS
    pde_degraded = fin_d.pde_rms > init_d.pde_rms + 1e-15
    pde_ok = (fin_d.pde_rms <= pde_tol) and not pde_degraded
    pde_reason = ""
    if pde_degraded:
        pde_reason = f"PDE residual degraded ({init_d.pde_rms:.3e} -> {fin_d.pde_rms:.3e})"
    elif fin_d.pde_rms > pde_tol:
        pde_reason = f"final PDE RMS {fin_d.pde_rms:.3e} exceeds tolerance {pde_tol:.3e}"
    checks.append(
        Check(
            name="pde_residual",
            status=SUPPORTS if pde_ok else CONTRADICTS,
            critical=True,
            weight=1.5,
            value=fin_d.pde_rms,
            limit=pde_tol,
            source=src,
            reason=pde_reason,
        )
    )

    # 2. Boundary conditions (critical when active)
    if problem is not None:
        if hasattr(problem, "boundary") and hasattr(problem.boundary, "kind"):
            has_bc = str(problem.boundary.kind).lower() in ("dirichlet", "neumann")
        elif hasattr(problem, "boundary_kind"):
            has_bc = str(problem.boundary_kind).lower() == "dirichlet"
        elif hasattr(problem, "_boundary_mask"):
            has_bc = bool(np.any(problem._boundary_mask))
        else:
            has_bc = fin_d.bc_defect.size > 0 and (init_d.bc_rms > 0.0 or fin_d.bc_rms > 0.0)
    else:
        has_bc = fin_d.bc_defect.size > 0 and (
            init_d.bc_rms > 0.0 or fin_d.bc_rms > 0.0 or fin_d.bc_defect.ndim == 1
        )
    if has_bc:
        bc_ok = fin_d.bc_rms <= bc_tol
        checks.append(
            Check(
                name="boundary_condition",
                status=SUPPORTS if bc_ok else CONTRADICTS,
                critical=True,
                weight=1.0,
                value=fin_d.bc_rms,
                limit=bc_tol,
                source=src,
                reason="" if bc_ok else f"BC RMS {fin_d.bc_rms:.3e} > {bc_tol:.3e}",
            )
        )
    else:
        checks.append(
            Check(
                name="boundary_condition",
                status=NOT_RUN,
                critical=False,
                weight=1.0,
                source=src,
                reason="periodic or embedded boundary operator without explicit BC rows",
            )
        )

    # 3. Initial condition (critical for time-dependent problems)
    if fin_d.ic_defect.size > 0:
        ic_ok = fin_d.ic_rms <= ic_tol
        checks.append(
            Check(
                name="initial_condition",
                status=SUPPORTS if ic_ok else CONTRADICTS,
                critical=True,
                weight=1.0,
                value=fin_d.ic_rms,
                limit=ic_tol,
                source=src,
                reason="" if ic_ok else f"IC RMS {fin_d.ic_rms:.3e} > {ic_tol:.3e}",
            )
        )
    else:
        checks.append(
            Check(
                name="initial_condition",
                status=NOT_RUN,
                critical=False,
                weight=1.0,
                source=src,
                reason="steady-state problem without initial condition",
            )
        )

    # 4. Physical admissibility bounds
    if bounds_enforced is not None:
        check_bounds = bounds_enforced
    elif problem is not None and getattr(problem, "bounds", None) is not None:
        check_bounds = True
    else:
        check_bounds = init_d.bound_violation > 0.0 or fin_d.bound_violation > 0.0
    if check_bounds:
        bnd_ok = fin_d.bound_violation <= 0.0
        checks.append(
            Check(
                name="admissibility_bounds",
                status=SUPPORTS if bnd_ok else CONTRADICTS,
                critical=True,
                weight=1.0,
                value=fin_d.bound_violation,
                limit=0.0,
                source=src,
                reason="" if bnd_ok else f"bound violation {fin_d.bound_violation:.3e} > 0",
            )
        )
    else:
        checks.append(
            Check(
                name="admissibility_bounds",
                status=NOT_RUN,
                critical=False,
                weight=0.5,
                source=src,
                reason="no admissibility box bounds declared",
            )
        )

    # 5. Convergence & safe fallback status
    conv_ok = bool(result.converged and not result.fallback_triggered)
    conv_reason = ""
    if not conv_ok:
        conv_reason = result.stall_reason or (
            "fallback triggered" if result.fallback_triggered else "did not converge within max_iter"
        )
    checks.append(
        Check(
            name="convergence_and_fallback",
            status=SUPPORTS if conv_ok else CONTRADICTS,
            critical=False,
            weight=1.0,
            value=float(result.iterations),
            source=src,
            reason=conv_reason,
        )
    )

    # 6. Independent reference accuracy & no-degradation guard (critical when provided)
    if comparison is not None:
        ref_ok = bool(comparison.win and comparison.rel_l2_after <= rel_l2_tol)
        ref_reason = ""
        if not comparison.win:
            ref_reason = f"{comparison.status}: {comparison.note}"
        elif comparison.rel_l2_after > rel_l2_tol:
            ref_reason = f"corrected rel L2 {comparison.rel_l2_after:.3e} > {rel_l2_tol:.3e}"
        checks.append(
            Check(
                name="reference_accuracy",
                status=SUPPORTS if ref_ok else CONTRADICTS,
                critical=True,
                weight=2.0,
                value=comparison.rel_l2_after,
                limit=rel_l2_tol,
                source=src,
                reason=ref_reason,
            )
        )
    else:
        checks.append(
            Check(
                name="reference_accuracy",
                status=NOT_RUN,
                critical=False,
                weight=2.0,
                source=src,
                reason="no independent reference solution supplied",
            )
        )

    # 7. Conservation invariant (when measured)
    if conservation is not None:
        cons_ok = bool(
            conservation.max_rel_drift_after <= conservation_tol
            and conservation.conservation_improved
        )
        cons_reason = ""
        if not cons_ok:
            cons_reason = (
                f"{conservation.quantity_name} rel drift "
                f"{conservation.max_rel_drift_before:.3e} -> {conservation.max_rel_drift_after:.3e} "
                f"(limit {conservation_tol:.3e})"
            )
        checks.append(
            Check(
                name="conservation",
                status=SUPPORTS if cons_ok else CONTRADICTS,
                critical=False,
                weight=1.0,
                value=conservation.max_rel_drift_after,
                limit=conservation_tol,
                source=src,
                reason=cons_reason,
            )
        )
    else:
        checks.append(
            Check(
                name="conservation",
                status=NOT_RUN,
                critical=False,
                weight=1.0,
                source=src,
                reason="no conservation invariant declared or applicable",
            )
        )

    label = model_name or (comparison.surrogate_name if comparison is not None else "defect_corrected_surrogate")
    details: dict[str, Any] = {
        "linear_solver_used": result.linear_solver_used,
        "formulation_used": result.formulation_used,
        "preconditioner_used": result.preconditioner_used,
        "iterations": result.iterations,
        "correction_time_s": result.correction_time_s,
    }
    if comparison is not None:
        details["comparison_status"] = comparison.status
        details["win"] = comparison.win

    policy_overrides = {}
    if min_coverage is not None:
        policy_overrides["min_coverage"] = min_coverage
    if min_score is not None:
        policy_overrides["min_score"] = min_score
    return TrustReport(checks=checks, model=label, details=details, **policy_overrides)


# ===========================================================================
# Native PINNeAPPle PDE Definition Bridges
# ===========================================================================


def _resolve_decl_coef(decl: PDEDeclaration, key: str, params: np.ndarray | None) -> float:
    c = decl.coefficients[key]
    if isinstance(c, int):
        if params is None:
            raise ValueError(f"PDE coefficient {key!r} references input column {c}, so params must be supplied")
        return float(np.asarray(params, dtype=float).ravel()[c])
    return float(c)


def problem_from_pde_declaration(
    decl: PDEDeclaration | Mapping[str, Any],
    *,
    x: np.ndarray,
    t: np.ndarray | None = None,
    y: np.ndarray | None = None,
    u0: np.ndarray | None = None,
    params: np.ndarray | None = None,
    forcing: np.ndarray | None = None,
    boundary: BoundarySpec | None = None,
    boundary_values: float | np.ndarray = 0.0,
    bounds: tuple[float | None, float | None] | None = None,
    theta: float = 0.5,
) -> SemilinearParabolicProblem | Burgers1DProblem | Elliptic2DProblem:
    """Build a defect-correction problem directly from a :class:`PDEDeclaration` (or dict)."""
    if isinstance(decl, Mapping):
        pde_type = str(decl.get("type", "")).lower()
        coeffs = dict(decl.get("coefficients") or {})
        decl_obj = PDEDeclaration(type=pde_type, coord_index={}, coefficients=coeffs)
    else:
        decl_obj = decl

    x_arr = np.asarray(x, dtype=float)
    if decl_obj.type == "heat":
        if t is None or u0 is None:
            raise ValueError("PDE type 'heat' requires both t and u0")
        alpha = _resolve_decl_coef(decl_obj, "alpha", params)
        return SemilinearParabolicProblem(
            x=x_arr,
            t=np.asarray(t, dtype=float),
            u0=np.asarray(u0, dtype=float),
            diffusion=alpha,
            reaction="none",
            forcing=forcing,
            boundary=boundary or BoundarySpec("dirichlet"),
            theta=theta,
            bounds=bounds,
            name="heat_1d_from_decl",
        )

    if decl_obj.type == "burgers":
        if t is None or u0 is None:
            raise ValueError("PDE type 'burgers' requires both t and u0")
        nu = _resolve_decl_coef(decl_obj, "nu", params)
        return Burgers1DProblem(
            x=x_arr,
            t=np.asarray(t, dtype=float),
            u0=np.asarray(u0, dtype=float),
            viscosity=nu,
            forcing=forcing,
            boundary=boundary or BoundarySpec("dirichlet"),
            theta=theta,
            bounds=bounds,
            name="burgers_1d_from_decl",
        )

    if decl_obj.type == "laplace_2d":
        if y is None:
            raise ValueError("PDE type 'laplace_2d' requires y")
        y_arr = np.asarray(y, dtype=float)
        f_arr = np.zeros((len(y_arr), len(x_arr)), dtype=float) if forcing is None else np.asarray(forcing, dtype=float)
        return Elliptic2DProblem(
            x=x_arr,
            y=y_arr,
            forcing=f_arr,
            diffusivity=1.0,
            boundary_kind="dirichlet",
            boundary_values=boundary_values,
            bounds=bounds,
            name="laplace_2d_from_decl",
        )

    raise ValueError(
        f"PDEDeclaration type {decl_obj.type!r} is not yet mapped to a defect-correction family "
        "(supported: 'heat', 'burgers', 'laplace_2d')"
    )


def _extract_param_value(physical_problem: Any, name: str, default: float) -> float:
    params = getattr(physical_problem, "parameters", None) or {}
    if name in params:
        p = params[name]
        return float(p.value if hasattr(p, "value") else p)
    pde = getattr(physical_problem, "pde", None)
    pde_params = getattr(pde, "params", None) or {}
    if name in pde_params:
        return float(pde_params[name])
    return float(default)


def _native_condition_values(
    conditions: Any,
    kind: str,
    points: np.ndarray,
    ctx: dict[str, Any],
    field: str,
) -> np.ndarray:
    """Compose condition selectors on their native point set, never by condition names."""
    selected = np.zeros(len(points), dtype=bool)
    values = np.empty(len(points), dtype=float)
    for cond in conditions:
        if getattr(cond, "kind", "") != kind:
            continue
        if tuple(getattr(cond, "fields", ())) != (field,):
            raise ValueError(f"{kind} condition must select exactly field {field!r}")
        selector_type = getattr(cond, "selector_type", None)
        selector = getattr(cond, "selector", None)
        if selector_type == "all":
            mask = np.ones(len(points), dtype=bool)
        elif selector_type == "callable" and callable(selector):
            mask = np.asarray(selector(points, ctx))
            if mask.dtype != np.dtype(bool) or mask.shape != (len(points),):
                raise ValueError(f"{kind} selector must return a boolean mask for all points")
        elif selector_type == "tag" and isinstance(selector, Mapping) and (
            selector.get("tag") == ("boundary" if kind == "dirichlet" else "initial")
        ):
            # The supplied points are exactly the rectangular boundary or initial plane.
            mask = np.ones(len(points), dtype=bool)
        else:
            raise ValueError(f"unsupported {kind} selector {selector_type!r}; use a callable or all")
        if not np.any(mask):
            raise ValueError(f"{kind} condition selects no points on the requested grid")
        value_fn = getattr(cond, "value_fn", None)
        if not callable(value_fn):
            raise ValueError(f"{kind} condition has no callable value_fn")
        vals = np.asarray(value_fn(points[mask], ctx), dtype=float)
        if vals.ndim == 0:
            vals = np.full(int(mask.sum()), float(vals))
        elif vals.shape == (int(mask.sum()), 1):
            vals = vals[:, 0]
        if vals.shape != (int(mask.sum()),) or not np.all(np.isfinite(vals)):
            raise ValueError(f"{kind} value_fn must supply finite scalar field values")
        idx = np.flatnonzero(mask)
        overlap = selected[idx]
        if np.any(overlap) and not np.allclose(
            values[idx[overlap]], vals[overlap], rtol=1e-7, atol=1e-10
        ):
            raise ValueError(f"conflicting overlapping {kind} conditions")
        values[idx] = vals
        selected[idx] = True
    if not np.all(selected):
        raise ValueError(f"incomplete {kind} coverage on the requested grid")
    return values


def _native_axis(
    axis: np.ndarray | None, domain_bounds: Mapping[str, Any], name: str, n: int,
) -> np.ndarray:
    if name not in domain_bounds:
        raise ValueError(f"native problem must declare domain bounds for {name!r}")
    lo, hi = map(float, domain_bounds[name])
    arr = np.linspace(lo, hi, n) if axis is None else np.asarray(axis, dtype=float)
    if (arr.ndim != 1 or len(arr) < 2 or not np.all(np.isfinite(arr))
            or not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi
            or np.any(np.diff(arr) <= 0.0)
            or not np.isclose(arr[0], lo) or not np.isclose(arr[-1], hi)):
        raise ValueError(f"{name} grid must span the declared domain bounds with finite increasing points")
    return arr


def problem_from_physical_problem(
    physical_problem: Any,
    *,
    nx: int = 33,
    ny: int = 33,
    nt: int = 21,
    x: np.ndarray | None = None,
    y: np.ndarray | None = None,
    t: np.ndarray | None = None,
    u0: np.ndarray | None = None,
    forcing: np.ndarray | None = None,
    boundary_values: float | np.ndarray | None = None,
    ctx: dict[str, Any] | None = None,
    bounds: tuple[float | None, float | None] | None = None,
    theta: float = 0.5,
) -> SemilinearParabolicProblem | Burgers1DProblem | Elliptic2DProblem:
    """Bridge supported scalar rectangular native PDE specs without silently changing physics.

    Callable/all/generic boundary-tag selections must cover the requested Dirichlet
    boundary consistently. General geometries, mixed boundaries and unspecified
    reaction or coefficient semantics require an explicit defect problem instead.
    """
    pde = getattr(physical_problem, "pde", None)
    pde_kind = str(getattr(pde, "kind", "")).lower()
    domain_bounds = getattr(physical_problem, "domain_bounds", None) or {}
    conditions = getattr(physical_problem, "conditions", ()) or ()
    eval_ctx = dict(ctx or {})
    prob_name = str(getattr(physical_problem, "name", "physical_problem"))
    spatial = pde_kind in ("poisson", "laplace")
    transient = pde_kind in ("burgers", "heat", "diffusion")
    if not (spatial or transient):
        raise ValueError(
            f"PhysicalProblem {prob_name!r} (pde.kind={pde_kind!r}) is not supported; "
            "construct an explicit defect problem for other PDE/reaction families"
        )
    expected_coords = ("x", "y") if spatial else ("x", "t")
    fields = tuple(getattr(pde, "fields", ()))
    if (tuple(getattr(pde, "coords", ())) != expected_coords
            or tuple(getattr(physical_problem, "coords", ())) != expected_coords
            or len(fields) != 1
            or tuple(getattr(physical_problem, "fields", ())) != fields
            or getattr(physical_problem, "geometry", None) is not None
            or getattr(physical_problem, "geometry_ref", "") or getattr(physical_problem, "geometry_kind", None)):
        raise ValueError("native bridge requires a scalar rectangular PDE with canonical coordinate order")
    supported_conditions = {"dirichlet"} if spatial else {"dirichlet", "initial"}
    if any(getattr(c, "kind", "") not in supported_conditions for c in conditions):
        raise ValueError("unsupported native condition; only Dirichlet and transient initial conditions are supported")
    # A generic elliptic/reaction_diffusion descriptor can carry arbitrary terms.
    # Refuse unknown parameter keys rather than silently replacing those terms.
    if set(getattr(pde, "meta", None) or {}) - {"note"}:
        raise ValueError("unsupported native PDE metadata; construct an explicit defect problem")
    allowed_params = (
        {"nu"} if pde_kind == "burgers" else {"D", "alpha"} if transient else set()
    )
    pde_params = getattr(pde, "params", None) or {}
    native_params = getattr(physical_problem, "parameters", None) or {}
    if (set(pde_params) | set(native_params)) - allowed_params:
        raise ValueError("unsupported native PDE parameters; construct an explicit defect problem")
    if transient:
        x_arr = _native_axis(x, domain_bounds, "x", nx)
        t_arr = _native_axis(t, domain_bounds, "t", nt)
        if y is not None or boundary_values is not None:
            raise ValueError("transient bridge requires boundary values from native conditions")
        if forcing is None and "source_fn" in eval_ctx:
            raise ValueError("transient bridge requires source data through the explicit forcing argument")
        if u0 is None:
            ic_pts = np.column_stack([x_arr, np.full_like(x_arr, t_arr[0])])
            u0_arr = _native_condition_values(conditions, "initial", ic_pts, eval_ctx, fields[0])
        else:
            u0_arr = np.asarray(u0, dtype=float)
        bc_pts = np.vstack([
            np.column_stack([np.full_like(t_arr, x_arr[0]), t_arr]),
            np.column_stack([np.full_like(t_arr, x_arr[-1]), t_arr]),
        ])
        bv = _native_condition_values(conditions, "dirichlet", bc_pts, eval_ctx, fields[0])
        if not np.all(np.isfinite(u0_arr)):
            raise ValueError("initial values must be finite")
        boundary = BoundarySpec("dirichlet", left=bv[:len(t_arr)], right=bv[len(t_arr):])
        if pde_kind == "burgers":
            if "nu" not in (set(pde_params) | set(native_params)):
                raise ValueError("native Burgers bridge requires a viscosity nu")
            nu = _extract_param_value(physical_problem, "nu", 0.01)
            if not np.isfinite(nu) or nu < 0:
                raise ValueError("viscosity must be finite and nonnegative")
            return Burgers1DProblem(
                x=x_arr, t=t_arr, u0=u0_arr, viscosity=nu, forcing=forcing,
                boundary=boundary, theta=theta, bounds=bounds, name=prob_name,
            )
        coefficients = (set(pde_params) | set(native_params)) & {"D", "alpha"}
        if len(coefficients) != 1:
            raise ValueError("native heat/diffusion bridge requires an unambiguous D or alpha")
        diff = _extract_param_value(physical_problem, next(iter(coefficients)), 0.01)
        if not np.isfinite(diff) or diff < 0:
            raise ValueError("diffusivity must be finite and nonnegative")
        return SemilinearParabolicProblem(
            x=x_arr, t=t_arr, u0=u0_arr, diffusion=diff, reaction="none", forcing=forcing,
            boundary=boundary, theta=theta, bounds=bounds, name=prob_name,
        )

    if t is not None or u0 is not None:
        raise ValueError("steady native problem has no time axis or initial condition")
    x_arr = _native_axis(x, domain_bounds, "x", nx)
    y_arr = _native_axis(y, domain_bounds, "y", ny)
    X, Y = np.meshgrid(x_arr, y_arr, indexing="xy")
    if forcing is not None:
        f_arr = np.asarray(forcing, dtype=float)
    elif "source_fn" in eval_ctx and callable(eval_ctx["source_fn"]):
        xy = np.column_stack([X.ravel(), Y.ravel()])
        f_arr = np.asarray(eval_ctx["source_fn"](xy), dtype=float).reshape(X.shape)
    elif pde_kind == "laplace":
        f_arr = np.zeros_like(X)
    else:
        raise ValueError("native Poisson bridge requires forcing or ctx['source_fn']")
    if not np.all(np.isfinite(f_arr)):
        raise ValueError("forcing must be finite")
    if boundary_values is not None:
        bc_vals = np.asarray(boundary_values, dtype=float)
        if bc_vals.ndim == 0:
            bc_vals = float(bc_vals)
    else:
        mask = np.zeros_like(X, dtype=bool)
        mask[0, :] = mask[-1, :] = True
        mask[:, 0] = mask[:, -1] = True
        bpts = np.column_stack([X[mask], Y[mask]])
        bc_vals = np.zeros_like(X)
        bc_vals[mask] = _native_condition_values(conditions, "dirichlet", bpts, eval_ctx, fields[0])
    if not np.all(np.isfinite(bc_vals)):
        raise ValueError("boundary values must be finite")
    return Elliptic2DProblem(
        x=x_arr, y=y_arr, forcing=f_arr, diffusivity=1.0, boundary_kind="dirichlet",
        boundary_values=bc_vals, bounds=bounds, name=prob_name,
    )
