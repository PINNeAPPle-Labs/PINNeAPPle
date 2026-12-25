"""Generate PINN training datasets from ProblemSpec definitions.

This module bridges ``pinneapple_environment`` problem specifications with the
Arena's dict-batch format expected by the training pipeline.

It handles:
- Collocation point sampling in the problem domain
- Boundary / initial condition point sampling and target evaluation
- Optional reference data generation via registered FDM solvers
"""
from __future__ import annotations

from typing import Any

import numpy as np


def _sample_uniform(lo: float, hi: float, n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(lo, hi, n).astype(np.float32)


def _make_ctx(domain_bounds: dict[str, tuple[float, float]]) -> dict[str, Any]:
    """Build a ctx dict from domain_bounds, used by condition value_fns."""
    coords = list(domain_bounds.keys())
    bmin = [domain_bounds[c][0] for c in coords]
    bmax = [domain_bounds[c][1] for c in coords]
    return {
        "bounds": {
            "coords": coords,
            "min": bmin,
            "max": bmax,
            **{c: domain_bounds[c] for c in coords},
        }
    }


def _sample_collocation(
    domain_bounds: dict[str, tuple[float, float]],
    coord_names: tuple[str, ...],
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample n points uniformly in the rectangular domain."""
    dims = len(coord_names)
    pts = np.zeros((n, dims), dtype=np.float32)
    for i, c in enumerate(coord_names):
        lo, hi = domain_bounds.get(c, (0.0, 1.0))
        pts[:, i] = _sample_uniform(lo, hi, n, rng)
    return pts


def _sample_boundary_tag(
    tag: str,
    domain_bounds: dict[str, tuple[float, float]],
    coord_names: tuple[str, ...],
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample n points on the boundary region identified by tag.

    Supported tags for rectangular domains:
    - "boundary" : all boundary edges equally
    - "inlet"    : x = x_min face
    - "outlet"   : x = x_max face
    - "walls"    : y = y_min and y = y_max faces (2D)
    - "left", "right", "top", "bottom" : individual edges

    For 1D+time:
    - "ic" or "initial" : t = t_min
    """
    dims = len(coord_names)
    coords = list(coord_names)

    # Determine spatial and time axes
    spatial = [c for c in coords if c != "t"]
    has_time = "t" in coords

    def _face(fixed_coord: str, fixed_val: float, n_pts: int) -> np.ndarray:
        pts = np.zeros((n_pts, dims), dtype=np.float32)
        for i, c in enumerate(coords):
            if c == fixed_coord:
                pts[:, i] = fixed_val
            else:
                lo, hi = domain_bounds.get(c, (0.0, 1.0))
                pts[:, i] = _sample_uniform(lo, hi, n_pts, rng)
        return pts

    tag_lower = tag.lower()

    if tag_lower in ("ic", "initial"):
        if "t" not in coords:
            return np.zeros((0, dims), dtype=np.float32)
        t_lo, _ = domain_bounds.get("t", (0.0, 1.0))
        return _face("t", t_lo, n)

    if tag_lower == "inlet" or tag_lower == "left":
        x_coord = spatial[0] if spatial else coords[0]
        lo, _ = domain_bounds.get(x_coord, (0.0, 1.0))
        return _face(x_coord, lo, n)

    if tag_lower == "outlet" or tag_lower == "right":
        x_coord = spatial[0] if spatial else coords[0]
        _, hi = domain_bounds.get(x_coord, (0.0, 1.0))
        return _face(x_coord, hi, n)

    if tag_lower in ("walls", "top_bottom") and len(spatial) >= 2:
        y_coord = spatial[1]
        lo, hi = domain_bounds.get(y_coord, (0.0, 1.0))
        pts_lo = _face(y_coord, lo, n // 2)
        pts_hi = _face(y_coord, hi, n - n // 2)
        return np.concatenate([pts_lo, pts_hi], axis=0)

    if tag_lower == "bottom" and len(spatial) >= 2:
        y_coord = spatial[1]
        lo, _ = domain_bounds.get(y_coord, (0.0, 1.0))
        return _face(y_coord, lo, n)

    if tag_lower == "top" and len(spatial) >= 2:
        y_coord = spatial[1]
        _, hi = domain_bounds.get(y_coord, (0.0, 1.0))
        return _face(y_coord, hi, n)

    if tag_lower == "boundary":
        # All boundary faces combined
        n_each = max(1, n // (2 * len(spatial) + (1 if has_time else 0)))
        parts = []
        x_coord = spatial[0] if spatial else coords[0]
        lo_x, hi_x = domain_bounds.get(x_coord, (0.0, 1.0))
        parts.append(_face(x_coord, lo_x, n_each))
        parts.append(_face(x_coord, hi_x, n_each))
        if len(spatial) >= 2:
            y_coord = spatial[1]
            lo_y, hi_y = domain_bounds.get(y_coord, (0.0, 1.0))
            parts.append(_face(y_coord, lo_y, n_each))
            parts.append(_face(y_coord, hi_y, n_each))
        if has_time:
            t_lo, _ = domain_bounds.get("t", (0.0, 1.0))
            parts.append(_face("t", t_lo, n_each))
        combined = np.concatenate(parts, axis=0)
        # Resample to exactly n
        idx = rng.choice(len(combined), n, replace=(len(combined) < n))
        return combined[idx]

    # Fallback: random interior (should not happen for well-defined tags)
    return _sample_collocation(domain_bounds, coord_names, n, rng)


def _sample_callable_condition(
    selector_fn,
    domain_bounds: dict[str, tuple[float, float]],
    coord_names: tuple[str, ...],
    n: int,
    rng: np.random.Generator,
    ctx: dict[str, Any],
    oversample: int = 10,
) -> np.ndarray:
    """Points accepted by a callable selector, drawn inside the box and on its faces.

    Previously this rejection-sampled the interior only, so face selectors (``np.isclose(t, 0)``) found nothing and
    the function returned ``n`` copies of the origin -- a boundary condition imposed at a single interior point.
    A selector that raised was treated as "select everything". Both are gone: an error propagates, and when no
    point qualifies an empty array is returned (callers skip the condition).
    """
    from pinneapple_physics.pde_environment.condition_sampling import sample_condition_points

    pts = sample_condition_points(lambda X: selector_fn(X, ctx), domain_bounds, coord_names, n, rng)
    if 0 < len(pts) < n:
        pts = pts[rng.choice(len(pts), n, replace=True)]
    return pts


def generate_pinn_dataset(
    problem_spec: Any,
    *,
    n_col: int | None = None,
    n_bc: int | None = None,
    n_ic: int | None = None,
    n_data: int = 0,
    seed: int = 0,
    solver_cfg_override: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Generate a PINN training dataset from a ProblemSpec.

    Samples collocation points in the problem domain and boundary/initial
    condition points based on the conditions defined in the spec.

    Parameters
    ----------
    problem_spec : ProblemSpec from pinneapple_environment
    n_col : number of collocation points (defaults to sample_defaults["n_col"])
    n_bc : number of boundary condition points per condition
    n_ic : number of initial condition points
    n_data : number of reference data points (requires solver to run)
    seed : random seed
    solver_cfg_override : override solver_spec params

    Returns
    -------
    dict with keys: x_col, x_bc, y_bc, x_ic, y_ic, (x_data, y_data), ctx
    All values are float32 numpy arrays.
    """
    rng = np.random.default_rng(seed)

    domain_bounds: dict[str, tuple[float, float]] = dict(getattr(problem_spec, "domain_bounds", {}))
    coord_names: tuple[str, ...] = tuple(problem_spec.coords)
    fields: tuple[str, ...] = tuple(problem_spec.fields)
    conditions = problem_spec.conditions

    # Fill in missing bounds with defaults [0, 1]
    for c in coord_names:
        if c not in domain_bounds:
            domain_bounds[c] = (0.0, 1.0)

    ctx = _make_ctx(domain_bounds)

    # Defaults for sampling counts
    sample_defaults = dict(getattr(problem_spec, "sample_defaults", {}))
    if n_col is None:
        n_col = int(sample_defaults.get("n_col", 10_000))
    if n_bc is None:
        n_bc = int(sample_defaults.get("n_bc", 2_000))
    if n_ic is None:
        n_ic = int(sample_defaults.get("n_ic", 2_000))

    # 1. Collocation points
    x_col = _sample_collocation(domain_bounds, coord_names, n_col, rng)

    n_fields_out = len(fields)
    field_col: dict[str, int] = {f: i for i, f in enumerate(fields)}

    # 2. Boundary / initial condition points
    x_bc_list: list[np.ndarray] = []
    y_bc_list: list[np.ndarray] = []
    x_ic_list: list[np.ndarray] = []
    y_ic_list: list[np.ndarray] = []

    for cond in conditions:
        is_ic = getattr(cond, "kind", "") == "initial"
        target_list_x = x_ic_list if is_ic else x_bc_list
        target_list_y = y_ic_list if is_ic else y_bc_list
        n_pts = n_ic if is_ic else n_bc

        # Sample points on the condition's region
        sel_type = getattr(cond, "selector_type", None)
        sel = getattr(cond, "selector", None)
        pts: np.ndarray

        if sel_type == "tag" and isinstance(sel, dict):
            tag = sel.get("tag", "boundary")
            pts = _sample_boundary_tag(tag, domain_bounds, coord_names, n_pts, rng)
        elif sel_type == "callable" and callable(sel):
            pts = _sample_callable_condition(sel, domain_bounds, coord_names, n_pts, rng, ctx)
        elif is_ic:
            # Default IC: t = t_min
            pts = _sample_boundary_tag("ic", domain_bounds, coord_names, n_pts, rng)
        else:
            pts = _sample_boundary_tag("boundary", domain_bounds, coord_names, n_pts, rng)

        if len(pts) == 0:
            continue

        # Evaluate target values. Different conditions may only define a
        # subset of the problem's fields (cond.fields), so a condition's raw
        # value_fn output can be narrower than n_fields_out and different
        # conditions' outputs can therefore have different widths (e.g. an
        # "inlet" Dirichlet BC on 3 fields vs. an "outlet" BC on 1 field).
        # Per-condition arrays used to be collected at their own (differing)
        # width and concatenated directly, which raised a ValueError from
        # np.concatenate whenever two conditions covered different numbers of
        # fields (see cpu_heatsink_thermal / axial_compressor_meanline).
        #
        # The compiler (pinneapple_physics/pinn_solver/compiler/compile.py)
        # already expects a *full-width* y_bc/y_ic array that it slices down
        # to a condition's own fields by name when the width matches
        # len(field_names), so we build every condition's target at the full
        # global width here and scatter its own columns into the matching
        # global field positions (columns for fields this condition doesn't
        # touch stay zero).
        cond_fields = tuple(getattr(cond, "fields", fields))
        value_fn = getattr(cond, "value_fn", None)
        if value_fn is not None:
            try:
                raw = np.asarray(value_fn(pts, ctx), dtype=np.float32)
                if raw.ndim == 1:
                    raw = raw[:, None]
            except Exception:
                raw = np.zeros((len(pts), len(cond_fields)), dtype=np.float32)
        else:
            raw = np.zeros((len(pts), len(cond_fields)), dtype=np.float32)

        targets = np.zeros((len(pts), n_fields_out), dtype=np.float32)
        n_cols = min(raw.shape[1], len(cond_fields))
        for j in range(n_cols):
            col = field_col.get(cond_fields[j])
            if col is not None:
                targets[:, col] = raw[:, j]

        target_list_x.append(pts)
        target_list_y.append(targets)

    def _concat_or_empty(lst: list[np.ndarray], ncols: int) -> np.ndarray:
        if lst:
            return np.concatenate(lst, axis=0).astype(np.float32)
        return np.zeros((0, ncols), dtype=np.float32)

    n_dims = len(coord_names)

    x_bc = _concat_or_empty(x_bc_list, n_dims)
    y_bc = _concat_or_empty(y_bc_list, n_fields_out)
    x_ic = _concat_or_empty(x_ic_list, n_dims)
    y_ic = _concat_or_empty(y_ic_list, n_fields_out)

    batch: dict[str, Any] = {
        "x_col": x_col,
        "x_bc": x_bc,
        "y_bc": y_bc,
        "x_ic": x_ic,
        "y_ic": y_ic,
        "ctx": ctx,
    }

    # Optional reference data from solver
    if n_data > 0:
        try:
            ref = _run_reference_solver(problem_spec, solver_cfg_override, rng)
            if ref is not None:
                x_data, y_data = _sample_reference(ref, n_data, coord_names, fields, rng)
                batch["x_data"] = x_data
                batch["y_data"] = y_data
        except Exception:
            pass  # solver reference is optional

    return batch


def _run_reference_solver(
    problem_spec: Any,
    solver_cfg_override: dict[str, Any] | None,
    rng: np.random.Generator,
) -> dict[str, np.ndarray] | None:
    """Run the problem's associated solver and return a reference field dict.

    Routing priority:
      1. solver_spec["name"] in {"fdm", "fem", "fvm"} → agnostic solver
      2. Legacy method-string dispatch for backwards compatibility
      3. None if no solver configured
    """
    spec_dict = dict(getattr(problem_spec, "solver_spec", {}))
    if solver_cfg_override:
        spec_dict = {**spec_dict, **solver_cfg_override}

    solver_name = spec_dict.get("name", "").lower().strip()
    method = spec_dict.get("method", "")
    params = dict(spec_dict.get("params", {}))
    pde_kind = problem_spec.pde.kind.lower()

    # ── 1. Agnostic numerical solvers ──────────────────────────────────────
    nx = int(params.get("nx", params.get("nS", 64) if pde_kind == "black_scholes_1d" else 64))
    ny = int(params.get("ny", 64))
    nt = int(params.get("nt", params.get("ntau", 200) if pde_kind == "black_scholes_1d" else 200))

    if solver_name == "rectangular_duct_openfoam":
        from .rectangular_duct_openfoam import solve_rectangular_duct_openfoam_from_spec
        try:
            output = solve_rectangular_duct_openfoam_from_spec(problem_spec, params)
            ref = _solver_output_to_ref(output, problem_spec)
            if ref is not None:
                ref["_diagnostics"] = {k: v for k, v in output.extras.items()
                                       if k not in {"coords", "reference_field_axis", "reference_field_names"}}
            return ref
        except (NotImplementedError, ValueError, RuntimeError, ImportError, OSError):
            return None

    if solver_name in ("fenics", "fenicsx", "dolfinx"):
        # An explicitly selected backend must not inherit numerical options
        # (e.g. FDM iteration counts) from a different default backend.
        old_name = str(getattr(problem_spec, "solver_spec", {}).get("name", "")).lower()
        if solver_cfg_override and "params" not in solver_cfg_override and old_name != solver_name:
            params = {}
        from .fenics_reference import solve_fenics_reference
        try:
            output = solve_fenics_reference(problem_spec, params)
            ref = _solver_output_to_ref(output, problem_spec)
            if ref is not None:
                ref["_diagnostics"] = {k: v for k, v in output.extras.items() if k != "coords"}
            return ref
        except (NotImplementedError, ValueError, RuntimeError, ImportError):
            # No optional backend, unsupported geometry, or failed solve:
            # never generate a reference or retry as a different equation.
            return None

    if solver_name == "rectangular_duct_fem":
        from .rectangular_duct_fem import solve_rectangular_duct_from_spec
        try:
            output = solve_rectangular_duct_from_spec(problem_spec, params)
            ref = _solver_output_to_ref(output, problem_spec)
            if ref is not None:
                ref["_diagnostics"] = {k:v for k,v in output.extras.items()
                                        if k not in {"coords", "reference_field_axis", "reference_field_names"}}
            return ref
        except (NotImplementedError, ValueError, RuntimeError, ImportError):
            # An unsupported outlet, missing optional backend or unconverged
            # flow must never supply an approximate unrelated reference.
            return None

    if solver_name == "calculix":
        from pinneapple_simulation.external_solvers.calculix.reference import run_box_reference
        if set(params) - {"n", "threads", "max_dofs"}:
            return None
        try:
            ref, _ = run_box_reference(problem_spec, **params)
            return ref
        except (NotImplementedError, ValueError, RuntimeError, ImportError, OSError):
            return None

    if solver_name == "fdm":
        try:
            from .fdm import FDMSolver
            solver = FDMSolver.from_problem_spec(problem_spec, nx=nx, ny=ny, nt=nt)
            out = solver.solve_from_spec(problem_spec)
            return _solver_output_to_ref(out, problem_spec)
        except NotImplementedError:
            # Explicit FDM scope refusal must not be retried through a legacy
            # substring-based dispatcher (or used as PINN reference data).
            return None
        except Exception:
            pass

    if solver_name == "fem":
        try:
            from .fem import FEMSolver
            solver = FEMSolver.from_problem_spec(problem_spec, nx=nx, ny=ny)
            out = solver.solve_from_spec(problem_spec)
            return _solver_output_to_ref(out, problem_spec)
        except Exception:
            pass

    if solver_name == "fvm":
        try:
            from .fvm import FVMSolver
            solver = FVMSolver.from_problem_spec(problem_spec, nx=nx, ny=ny, nt=nt)
            out = solver.solve_from_spec(problem_spec)
            return _solver_output_to_ref(out, problem_spec)
        except Exception:
            pass

    # ── 2. Legacy method-string dispatch ───────────────────────────────────
    if not solver_name and not method:
        return None

    if "burgers" in pde_kind and method == "burgers_1d":
        return _solve_burgers_1d(problem_spec, params, rng)
    if ("laplace" in pde_kind or "poisson" in pde_kind) and "poisson" in method:
        return _solve_poisson_2d(problem_spec, params, rng)

    return None


def _checked_reference(ref, coord_names, fields):
    """Validate the coordinate/field contract without inventing any observations."""
    coords = ref.get("coords", {})
    if not isinstance(coords, dict) or set(coords) != set(coord_names):
        raise ValueError("reference grid coordinates must match the problem coordinates")
    axes = {}
    for name, values in coords.items():
        axis = np.asarray(values)
        if (axis.ndim != 1 or not axis.size or not np.isfinite(axis).all()
                or np.any(np.diff(axis) <= 0)):
            raise ValueError(f"reference axis {name!r} must be finite and strictly increasing")
        axes[name] = axis
    shape = tuple(len(axis) for axis in axes.values())
    arrays = {}
    for name in fields:
        if name not in ref:
            raise ValueError(f"reference field {name!r} is missing")
        arr = np.asarray(ref[name])
        if arr.shape != shape or not np.isfinite(arr).all():
            raise ValueError(f"reference field {name!r} must be finite with shape {shape}")
        arrays[name] = arr
    return axes, arrays


def _solver_output_to_ref(
    output: Any,
    problem_spec: Any,
) -> dict[str, np.ndarray] | None:
    """Convert grid outputs to named fields without assuming a vector layout.

    ``extras['coords']`` reports the array's ordered axes. A vector solver
    additionally declares ``reference_field_names`` and ``reference_field_axis``
    so all components are mapped explicitly. No unnamed vector is guessed.
    Legacy scalar outputs with structured ``xc``/``yc`` are still supported.
    """
    try:
        import torch
        extras = output.extras
        fields = tuple(problem_spec.fields)
        coord_names = tuple(problem_spec.coords)

        def _np(t):
            if isinstance(t, torch.Tensor):
                return t.detach().cpu().numpy().astype(np.float32)
            return np.asarray(t, dtype=np.float32)

        res = _np(output.result)
        ec = extras.get("coords")
        if isinstance(ec, dict) and ec:
            coords = {k: _np(v) for k, v in ec.items()}
        elif "xc" in extras and "yc" in extras:
            coords = {"x": _np(extras["xc"][:, 0]), "y": _np(extras["yc"][0, :])}
            shape = tuple(len(v) for v in coords.values())
            # Legacy FVM trajectory declares its time samples separately.
            if len(fields) == 1 and res.ndim == 3 and res.shape[1:] == shape:
                if set(coord_names) == {"x", "y"}:
                    res = res[-1]
                elif set(coord_names) == {"t", "x", "y"} and "t" in extras:
                    coords = {"t": _np(extras["t"]), **coords}
        else:
            # No reported axes: retain the old uniform scalar-grid contract,
            # but use each dimension's own size, never infer a partial grid.
            if len(fields) != 1 or res.ndim != len(coord_names) or "t" in coord_names:
                return None
            bounds = dict(getattr(problem_spec, "domain_bounds", {}))
            coords = {c: np.linspace(*bounds[c], res.shape[i], dtype=np.float32)
                      for i, c in enumerate(coord_names)}

        if "reference_field_names" in extras or "reference_field_axis" in extras:
            names = tuple(extras["reference_field_names"])
            axis = extras["reference_field_axis"]
            if not isinstance(axis, int) or len(names) != len(set(names)) or set(names) != set(fields):
                return None
            values = np.moveaxis(res, axis, 0)
            if values.shape[0] != len(names):
                return None
            ref = {"coords": coords, **dict(zip(names, values, strict=True))}
        elif len(fields) == 1:
            ref = {"coords": coords, fields[0]: res}
        else:
            return None
        _checked_reference(ref, coord_names, fields)
        return ref
    except (ValueError, TypeError, KeyError, IndexError, AttributeError):
        return None


def _solve_burgers_1d(
    problem_spec: Any,
    params: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, np.ndarray] | None:
    """Compatibility method dispatch: same conservative fixed-endpoint kernel.

    Respect supplied initial conditions, and never fabricate a reference on
    unsupported non-finite data or mismatched coordinate contracts.
    """
    from .burgers_conservative import conservative_trajectory, fixed_endpoint_initial
    from .fdm import _initial_values

    domain = dict(getattr(problem_spec, "domain_bounds", {}) or {})
    nu = float(params.get("nu", problem_spec.pde.params.get("nu", 0.01)))
    nx = int(params.get("nx", 256))
    nt = int(params.get("nt", 256))
    x_lo, x_hi = domain.get("x", (-1.0, 1.0))
    t_lo, t_hi = domain.get("t", (0.0, 1.0))
    if tuple(problem_spec.coords) != ("x", "t") or nx < 3 or nt < 1:
        return None
    x = np.linspace(x_lo, x_hi, nx, dtype=np.float64)
    t = np.linspace(t_lo, t_hi, nt + 1, dtype=np.float64)
    u0 = _initial_values(problem_spec.conditions, problem_spec.coords, "x", x, t_lo, {})
    if u0 is None:
        # Legacy canonical default, not a substitute for any other declared IC.
        if any(getattr(c, "kind", "") == "initial" for c in problem_spec.conditions):
            return None
        if (x_lo, x_hi) != (-1.0, 1.0):
            return None
        u0 = -np.sin(np.pi * x)
        u0[[0, -1]] = 0.0
    try:
        u0 = fixed_endpoint_initial(u0, problem_spec.conditions, problem_spec.coords, x, t)
        U, _ = conservative_trajectory(u0, nu, x[1]-x[0], t)
    except (ValueError, FloatingPointError, NotImplementedError):
        return None
    return {"coords": {"x": x.astype(np.float32), "t": t.astype(np.float32)},
            "u": U.astype(np.float32)}


def _solve_poisson_2d(
    problem_spec: Any,
    params: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Jacobi iterative solver for Laplace equation (nabla^2 u = 0) with u=0 BC."""
    domain_bounds = dict(getattr(problem_spec, "domain_bounds", {"x": (0.0, 1.0), "y": (0.0, 1.0)}))
    nx = int(params.get("nx", 64))
    ny = int(params.get("ny", 64))
    iters = int(params.get("iters", 2000))
    x_lo, x_hi = domain_bounds.get("x", (0.0, 1.0))
    y_lo, y_hi = domain_bounds.get("y", (0.0, 1.0))

    x = np.linspace(x_lo, x_hi, nx, dtype=np.float64)
    y = np.linspace(y_lo, y_hi, ny, dtype=np.float64)
    u = np.zeros((nx, ny), dtype=np.float64)

    # Example: u=sin(pi*x)*sin(pi*y) BC as a manufactured solution
    XX, YY = np.meshgrid(x, y, indexing="ij")
    # Dirichlet BC = 0 (homogeneous) -- so solution is trivially 0.
    # For a nontrivial case, set interior source f = -2*pi^2*sin(pi*x)*sin(pi*y)
    # giving u = sin(pi*x)*sin(pi*y)
    dx = (x_hi - x_lo) / (nx - 1)
    dy = (y_hi - y_lo) / (ny - 1)
    f = -2 * np.pi**2 * np.sin(np.pi * XX) * np.sin(np.pi * YY)

    for _ in range(iters):
        u[1:-1, 1:-1] = (
            (u[1:-1, 2:] + u[1:-1, :-2]) * dy**2
            + (u[2:, 1:-1] + u[:-2, 1:-1]) * dx**2
            - f[1:-1, 1:-1] * dx**2 * dy**2
        ) / (2 * (dx**2 + dy**2))

    return {
        "coords": {"x": x.astype(np.float32), "y": y.astype(np.float32)},
        "u": u.astype(np.float32),
    }


def _sample_reference(
    ref: dict[str, np.ndarray],
    n: int,
    coord_names: tuple[str, ...],
    fields: tuple[str, ...],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample corresponding coordinates and all fields on a strict N-D grid."""
    axes, arrays = _checked_reference(ref, coord_names, fields)
    shape = tuple(len(axis) for axis in axes.values())
    total = int(np.prod(shape))
    idx = rng.choice(total, min(n, total), replace=False)
    subscripts = np.unravel_index(idx, shape)
    # Use named axes to return the problem's declared coordinate order. No
    # dense meshgrid allocation is needed, even for large reference grids.
    flat = {c: axis[subs] for (c, axis), subs in zip(axes.items(), subscripts, strict=True)}
    x_data = np.column_stack([flat[c] for c in coord_names]).astype(np.float32)
    y_data = np.column_stack([arrays[f][subscripts] for f in fields]).astype(np.float32)
    return x_data, y_data
