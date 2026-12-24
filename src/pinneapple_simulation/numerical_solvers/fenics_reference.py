"""Strict, opt-in DOLFINx scalar reference path for native ProblemSpecs.

The legacy FEniCSBridge accepts a different condition schema and may return an
empty field on failure. This adapter reuses its rectangular mesh and scalar
variational form, but translates and validates the physical contract explicitly.
Only homogeneous elliptic equations with full-wall Dirichlet data are admitted.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from .base import SolverOutput
from .fenics_bridge import FEnicsBridge


def _configuration(spec, params):
    if tuple(spec.coords) != ("x", "y") or len(spec.fields) != 1:
        raise NotImplementedError("FEniCS reference requires one scalar field on a 2D x,y rectangle")
    if tuple(spec.pde.fields) != tuple(spec.fields) or tuple(spec.pde.coords) != tuple(spec.coords):
        raise NotImplementedError("FEniCS reference requires matching PDE fields and coordinates")
    if set(spec.domain_bounds) != {"x", "y"}:
        raise NotImplementedError("FEniCS reference requires explicit x,y rectangle boundaries")
    x0, x1 = map(float, spec.domain_bounds["x"])
    y0, y1 = map(float, spec.domain_bounds["y"])
    if not np.isfinite([x0, x1, y0, y1]).all() or x0 >= x1 or y0 >= y1:
        raise ValueError("FEniCS reference requires finite increasing rectangle bounds")
    kind = spec.pde.kind
    p = spec.pde.params
    if kind in ("laplace", "poisson") and not p:
        k = 1.0
    elif kind == "heat_equation_steady" and set(p) <= {"k", "k_eff"}:
        k = float(p.get("k_eff", p.get("k", 1.0)))
    else:
        raise NotImplementedError("FEniCS reference supports only homogeneous Laplace, Poisson, and isotropic steady heat")
    if not np.isfinite(k) or k <= 0:
        raise ValueError("FEniCS reference requires positive finite conductivity")

    # The native academic rectangle presets declare a single all-wall
    # boundary tag. Other geometry/condition tags cannot be inferred.
    if len(spec.conditions) != 1:
        raise NotImplementedError("FEniCS reference requires one full-wall Dirichlet condition")
    bc = spec.conditions[0]
    if (bc.kind != "dirichlet" or bc.selector_type != "tag"
            or bc.selector != {"tag": "boundary"} or tuple(bc.fields) != tuple(spec.fields)
            or not callable(bc.value_fn)):
        raise NotImplementedError("FEniCS reference requires explicit Dirichlet values on the entire boundary")

    if set(params) - {"nx", "ny", "degree"}:
        raise NotImplementedError("FEniCS reference supports nx, ny and degree=1 only")
    nx, ny = int(params.get("nx", 32)), int(params.get("ny", 32))
    if nx < 2 or ny < 2 or params.get("degree", 1) != 1:
        raise ValueError("FEniCS reference requires P1 elements and at least two cells per dimension")

    cfg = SimpleNamespace(kind="heat_equation_steady", domain_bounds=(x0, y0, x1, y1),
                          conditions={}, parameters={"k": k, "f": 0.0})
    return cfg, bc, nx, ny


def _boundary_values(bc, xy, bounds):
    xy = np.asarray(xy, dtype=float)
    values = np.asarray(bc.values(xy, {"bounds": bounds}), dtype=float)
    if values.shape != (len(xy), 1) or not np.isfinite(values).all():
        raise ValueError("FEniCS reference boundary function must yield one finite scalar per point")
    return values[:, 0]


def _structured_field(points, values, x, y):
    """Reorder actual P1 vertex values into (x,y), checking a bijection."""
    points = np.asarray(points, dtype=float)
    values = np.asarray(values, dtype=float)
    if (points.shape != (len(x) * len(y), 2) or values.shape != (len(points),)
            or not np.isfinite(points).all() or not np.isfinite(values).all()):
        raise ValueError("FEniCS reference returned invalid P1 vertex coordinates or values")
    ix = np.rint((points[:, 0] - x[0]) / (x[1] - x[0])).astype(int)
    iy = np.rint((points[:, 1] - y[0]) / (y[1] - y[0])).astype(int)
    if (np.any(ix < 0) or np.any(ix >= len(x)) or np.any(iy < 0) or np.any(iy >= len(y))
            or not np.allclose(points[:, 0], x[ix], rtol=0, atol=1e-7 * (x[1] - x[0]))
            or not np.allclose(points[:, 1], y[iy], rtol=0, atol=1e-7 * (y[1] - y[0]))
            or len(np.unique(ix * len(y) + iy)) != len(points)):
        raise ValueError("FEniCS reference vertex locations do not match a unique rectangular grid")
    result = np.empty((len(x), len(y)), dtype=float)
    result[ix, iy] = values
    return result


def solve_fenics_reference(spec: Any, params: dict) -> SolverOutput:
    """Solve with real DOLFINx, never substitute a different numerical backend."""
    cfg, bc, nx, ny = _configuration(spec, params)
    from . import fenics_bridge

    if not fenics_bridge._DOLFINX_AVAILABLE:
        raise ImportError("FEniCS reference needs DOLFINx with PETSc/MPI; install fenics-dolfinx")
    from dolfinx import fem, mesh
    from dolfinx.fem.petsc import LinearProblem
    from mpi4py import MPI

    if MPI.COMM_WORLD.size != 1:
        raise NotImplementedError("FEniCS reference grid extraction currently requires serial MPI")

    class _StrictScalarBridge(FEnicsBridge):
        def _apply_bcs(self, problem_spec, V, msh):
            msh.topology.create_connectivity(msh.topology.dim - 1, msh.topology.dim)
            facets = mesh.exterior_facet_indices(msh.topology)
            dofs = fem.locate_dofs_topological(V, msh.topology.dim - 1, facets)
            if len(dofs) != 2 * (nx + ny):
                raise RuntimeError("DOLFINx did not locate every rectangular boundary vertex")
            data = fem.Function(V)
            data.interpolate(lambda X: _boundary_values(bc, X[:2].T, spec.domain_bounds))
            return [fem.dirichletbc(data, dofs)]

    # Reuse the native bridge's mesh and weak form, while keeping solver
    # convergence explicit (its broad forward() intentionally returns empty
    # output on backend errors for the legacy workflow).
    bridge = _StrictScalarBridge(mesh_nx=nx, mesh_ny=ny, element_degree=1, solver_backend="dolfinx")
    from basix.ufl import element

    msh = bridge._build_mesh(cfg)
    V = fem.functionspace(msh, element("Lagrange", msh.topology.cell_name(), 1))
    a, L = bridge._build_variational_form(cfg, V, msh)
    bcs = bridge._apply_bcs(cfg, V, msh)
    import inspect
    options = {"ksp_type": "preonly", "pc_type": "lu", "ksp_error_if_not_converged": True}
    kwargs = {"petsc_options": options}
    if "petsc_options_prefix" in inspect.signature(LinearProblem).parameters:
        kwargs["petsc_options_prefix"] = "pinneapple_scalar_reference_"
    problem = LinearProblem(a, L, bcs=bcs, **kwargs)
    uh = problem.solve()
    if problem.solver.getConvergedReason() <= 0:
        raise RuntimeError("DOLFINx scalar reference failed to converge")
    uh.x.scatter_forward()
    x0, y0, x1, y1 = cfg.domain_bounds
    x, y = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
    values = _structured_field(bridge._dof_coordinates(uh), uh.x.array, x, y)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    wall = np.ones_like(values, dtype=bool)
    wall[1:-1, 1:-1] = False
    exact_bc = _boundary_values(bc, np.column_stack((xx[wall], yy[wall])), spec.domain_bounds)
    if not np.allclose(values[wall], exact_bc, rtol=1e-9, atol=1e-10):
        raise RuntimeError("DOLFINx scalar reference disagrees with its prescribed boundary values")
    return SolverOutput(
        result=torch.from_numpy(values.astype(np.float32)), losses={},
        extras={"coords": {"x": x, "y": y}, "backend": "dolfinx", "method": "fenics_p1",
                "ksp_converged_reason": int(problem.solver.getConvergedReason())},
    )
