"""``pp.solve`` and ``pp.compare``: one entry point to solve a problem by any method and compare methods.

>>> import pinneapple as pp
>>> sol = pp.solve("burgers_1d", method="pinn", epochs=2000)          # a PINN
>>> exact = pp.solve("burgers_1d", method="analytic")                 # Cole-Hopf closed form
>>> print(pp.compare("burgers_1d", methods=["pinn"], reference="analytic", options={"pinn": {"epochs": 2000}}))

``problem`` may be a ``PhysicalProblem``, a PDE ``ProblemSpec`` or a preset name. Built-in methods:

* ``"reference"`` -- the classical solver named in the problem's ``reference_solver`` (a preset's ``solver_spec``).
  Its grid output is interpolated linearly in between grid points. If that solver does not produce a field on a
  grid over **every** coordinate of the problem, ``solve`` raises ``MethodNotAvailable`` instead of returning a
  partial answer (for example a transient solver that keeps only the last time step).
* ``"pinn"`` -- a physics-informed network from the model registry trained with ``solve_pde``.
* ``"analytic"`` -- a closed-form solution the library knows for this problem (``list_analytic()``), for example the
  Cole-Hopf solution of the ``burgers_1d`` preset. Raises ``MethodNotAvailable`` when none is registered.
* ``"exact"`` -- a closed-form or manufactured solution passed as ``fn=lambda X: ...``.

* ``"fem"`` -- a classical P1 finite-element solve of steady ``poisson`` / ``laplace`` problems on a box with
  Dirichlet conditions (1D, 2D or 3D). The source ``f`` of ``laplace(u) = f`` comes from ``ctx={"source_fn": fn}``,
  the same ``ctx`` the PINN reads, so both backends solve the same problem through the same call.
* ``"external"`` -- any code that returns a field on a grid: ``runner=callable(problem) -> {"coords": {...}, field: array}``.

Every method has a ``kind`` (``classical``, ``neural``, ``analytic``, ``external``, ``reference`` or ``custom``) and every
``Solution`` has ``metadata()``, one dictionary with the same keys for all of them.

Add your own with ``@register_method("name", kind="classical")``; the function receives ``(problem, **options)`` and returns a
``Solution``. Every ``Solution`` has ``predict(X)`` with ``X`` of shape ``(N, len(problem.coords))`` returning
``(N, len(problem.fields))``, plus the wall time of the solve.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import metrics as _metrics
from .physical_problem import PhysicalProblem

__all__ = ["Solution", "Comparison", "MethodNotAvailable", "solve", "compare", "register_method", "list_methods",
           "register_analytic", "list_analytic", "analytic_for", "as_problem", "list_kinds"]


class MethodNotAvailable(RuntimeError):
    """The requested method cannot solve this problem (missing solver output, missing option, ...)."""


@dataclass
class Solution:
    problem: PhysicalProblem
    method: str
    predict_fn: Callable[[np.ndarray], np.ndarray]
    wall_time_s: float
    history: dict[str, Any] = field(default_factory=dict)
    info: dict[str, Any] = field(default_factory=dict)
    model: Any = None
    grid: dict[str, np.ndarray] | None = None  # coordinate axes of a grid solution, in problem.coords order
    kind: str = "custom"  # classical | neural | analytic | external | reference | custom

    def metadata(self) -> dict[str, Any]:
        """The same keys for every backend: what was solved, by which method, how long it took, and the
        backend's own details under ``info``."""
        return {"problem": self.problem.name, "fingerprint": self.problem.fingerprint(), "method": self.method,
                "kind": self.kind, "wall_time_s": self.wall_time_s, "fields": list(self.problem.fields),
                "coords": list(self.problem.coords), "on_grid": self.grid is not None, "info": dict(self.info)}

    def to_experiment(self, path: str, *, title: str | None = None, register: bool = False, lab: Any = None):
        """Save the result as an experiment manifest (``path``: a folder or an ``experiment.json``) and, with
        ``register=True``, import it into the Lab for curation. Returns the manifest path."""
        from pinneapple_lab.capture import register_manifest
        from pinneapple_lab.manifest import from_solution, save
        out = save(from_solution(self, title), path)
        if register:
            register_manifest(out, lab)
        return out

    def predict(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        if x.ndim != 2 or x.shape[1] != len(self.problem.coords):
            raise ValueError(f"x must have shape (N, {len(self.problem.coords)}) for coords {self.problem.coords}, "
                             f"got {x.shape}")
        y = np.asarray(self.predict_fn(x), dtype=np.float64)
        if y.ndim == 1:
            y = y[:, None]
        if y.shape != (x.shape[0], len(self.problem.fields)):
            raise RuntimeError(f"method '{self.method}' returned shape {y.shape}, expected "
                               f"({x.shape[0]}, {len(self.problem.fields)}) for fields {self.problem.fields}")
        return y

    def grid_points(self) -> np.ndarray | None:
        """All grid points ``(N, dim)`` of a grid solution, else ``None``."""
        if not self.grid:
            return None
        axes = [self.grid[c] for c in self.problem.coords]
        mesh = np.meshgrid(*axes, indexing="ij")
        return np.stack([m.ravel() for m in mesh], axis=1)

    def __repr__(self) -> str:
        return (f"Solution(problem={self.problem.name!r}, method={self.method!r}, kind={self.kind!r}, "
                f"wall_time_s={self.wall_time_s:.3g})")


# --------------------------------------------------------------------------- problems
def as_problem(problem: PhysicalProblem | Any | str, **preset_kwargs: Any) -> PhysicalProblem:
    """``PhysicalProblem`` from a ``PhysicalProblem``, a PDE ``ProblemSpec`` or a preset name."""
    if isinstance(problem, PhysicalProblem):
        if preset_kwargs:
            raise TypeError("preset keyword arguments only apply when problem is a preset name")
        return problem
    if isinstance(problem, str):
        return PhysicalProblem.from_preset(problem, **preset_kwargs)
    if hasattr(problem, "pde") and hasattr(problem, "conditions") and hasattr(problem, "coords"):
        return PhysicalProblem.from_pde_spec(problem)
    raise TypeError(f"cannot make a PhysicalProblem from {type(problem).__name__}; pass a PhysicalProblem, "
                    "a ProblemSpec or a preset name (pp.list_presets())")


# --------------------------------------------------------------------------- methods
_METHODS: dict[str, Callable[..., Solution]] = {}
_KINDS: dict[str, str] = {}


def register_method(name: str, kind: str = "custom"):
    """Decorator registering ``fn(problem, **options) -> Solution`` under ``name`` for ``solve``/``compare``.
    ``kind`` labels the family of the method (``classical``, ``neural``, ...) in every Solution it returns."""
    def deco(fn):
        if name in _METHODS:
            raise ValueError(f"method '{name}' is already registered")
        _METHODS[name] = fn
        _KINDS[name] = kind
        return fn
    return deco


def list_methods(kind: str | None = None) -> list[str]:
    """Registered method names, optionally only those of one ``kind``."""
    return sorted(n for n in _METHODS if kind is None or _KINDS[n] == kind)


def list_kinds() -> dict[str, list[str]]:
    """Methods grouped by kind."""
    out: dict[str, list[str]] = {}
    for n in sorted(_METHODS):
        out.setdefault(_KINDS[n], []).append(n)
    return out


def _warn_unused(method: str, unknown: Mapping[str, Any]) -> None:
    """Warn about options a deterministic method does not use (``seed`` is accepted by every method)."""
    extra = sorted(k for k in unknown if k != "seed")
    if extra:
        import warnings
        warnings.warn(f"method '{method}' ignores option(s) {extra}; preset parameters go in preset_kwargs={{...}}",
                      UserWarning, stacklevel=4)


@register_method("exact", kind="analytic")
def _exact(problem: PhysicalProblem, *, fn: Callable[[np.ndarray], np.ndarray] | None = None,
           **unknown: Any) -> Solution:
    _warn_unused("exact", unknown)
    if fn is None:
        raise MethodNotAvailable("method 'exact' needs fn=callable(X) -> values of shape (N, n_fields)")
    return Solution(problem, "exact", fn, 0.0, info={"source": getattr(fn, "__qualname__", "callable")})


# Closed-form solutions: (name, matcher(problem) -> bool, factory(problem) -> fn(X) -> (N, F)).
_ANALYTIC: list[tuple] = []


def register_analytic(name: str, matcher: Callable[[PhysicalProblem], bool]):
    """Decorator: ``factory(problem) -> fn(X)`` is the exact solution for every problem where ``matcher`` is True."""
    def deco(factory):
        _ANALYTIC.append((name, matcher, factory))
        return factory
    return deco


def list_analytic() -> list[str]:
    return [n for n, _, _ in _ANALYTIC]


def analytic_for(problem: PhysicalProblem | Any | str) -> str | None:
    """Name of the closed-form solution this library knows for ``problem``, or ``None``.

    Lets a caller answer "can I get an exact answer before training anything?" without catching an
    exception from :func:`solve`. ``problem`` is anything :func:`solve` accepts: a name, a PDE spec
    or a :class:`PhysicalProblem`.

    >>> from pinneapple_physics.solving import analytic_for
    >>> analytic_for("burgers_1d")
    'burgers_sine_cole_hopf'
    >>> analytic_for("poisson_2d") is None
    True
    """
    p = as_problem(problem)
    for name, matcher, _factory in _ANALYTIC:
        try:
            if matcher(p):
                return name
        except Exception:  # a matcher that cannot read this problem simply does not match it
            continue
    return None


def _is_burgers_sine(p: PhysicalProblem) -> bool:
    ic = (p.reference_solver.get("params") or {}).get("ic_type")
    return (p.pde is not None and p.pde.kind == "burgers" and tuple(p.coords) == ("x", "t")
            and tuple(p.fields) == ("u",) and tuple(p.domain_bounds.get("x", ())) == (-1.0, 1.0)
            and ic == "neg_sin_pi_x" and "nu" in p.parameter_values())


@register_analytic("burgers_sine_cole_hopf", _is_burgers_sine)
def _burgers_exact(p: PhysicalProblem):
    from .closed_form.burgers import burgers_sine_exact
    nu = float(p.parameter_values()["nu"])
    return lambda X: burgers_sine_exact(X[:, 0], X[:, 1], nu)[:, None]


def _register_closed_forms() -> None:
    from .closed_form import electromagnetics as _em
    from .closed_form import integral_equations as _ie

    for name, matcher, factory in list(_em.ANALYTIC) + list(_ie.ANALYTIC):
        register_analytic(name, matcher)(factory)


_register_closed_forms()


@register_method("analytic", kind="analytic")
def _analytic(problem: PhysicalProblem, **unknown: Any) -> Solution:
    _warn_unused("analytic", unknown)
    for name, matcher, factory in _ANALYTIC:
        if matcher(problem):
            return Solution(problem, "analytic", factory(problem), 0.0, info={"solution": name})
    raise MethodNotAvailable(f"no closed-form solution is registered for problem '{problem.name}' "
                             f"(known: {list_analytic()})")


@register_method("reference", kind="classical")
def _reference(problem: PhysicalProblem, *, solver_config: Mapping[str, Any] | None = None, seed: int = 0,
               **unknown: Any) -> Solution:
    _warn_unused("reference", unknown)
    cfg = {**problem.reference_solver, **dict(solver_config or {})}
    if cfg.get("name") == "calculix":
        params = dict(cfg.get("params", {}))
        if solver_config and "name" in solver_config and "params" not in solver_config and problem.reference_solver.get("name") != "calculix":
            params = {}
        if set(params) - {"n", "ctx", "workdir", "threads", "max_dofs"}:
            raise MethodNotAvailable("Unsupported CalculiX reference options")
        sol = _calculix(problem, **params)
        sol.method = "reference"
        return sol
    from pinneapple_simulation.numerical_solvers.problem_runner import _run_reference_solver

    if not problem.reference_solver and not (solver_config and solver_config.get("name")):
        raise MethodNotAvailable(f"problem '{problem.name}' names no reference solver")
    spec = problem.to_pde_spec()
    t0 = time.perf_counter()
    ref = _run_reference_solver(spec, dict(solver_config) if solver_config else None, np.random.default_rng(seed))
    elapsed = time.perf_counter() - t0
    name = (solver_config or {}).get("name", (problem.reference_solver or {}).get("name", "?"))
    is_fenics = name.lower() in ("fenics", "fenicsx", "dolfinx")
    if ref is None:
        hint = ("; FEniCS scalar references require serial DOLFINx and a supported homogeneous "
                "2D rectangular full-wall Dirichlet problem" if is_fenics else "")
        raise MethodNotAvailable(f"reference solver '{name}' returned nothing for problem '{problem.name}'{hint}")
    info = {"solver": name}
    if (name in {"rectangular_duct_fem", "rectangular_duct_openfoam"} or is_fenics) and "_diagnostics" in ref:
        info["diagnostics"] = ref["_diagnostics"]
    return _grid_solution(problem, ref, name, "reference", elapsed, info, "classical")


def _grid_solution(problem: PhysicalProblem, ref: Mapping[str, Any], solver_name: str, method: str, elapsed: float,
                   info: dict[str, Any], kind: str) -> Solution:
    """``Solution`` from a dict ``{"coords": {name: axis}, field: array}`` of a solver that returns grid fields."""
    from scipy.interpolate import RegularGridInterpolator

    name = solver_name
    coords = {k: np.asarray(v, dtype=np.float64) for k, v in ref.get("coords", {}).items()}
    if set(coords) != set(problem.coords):
        raise MethodNotAvailable(f"reference solver '{name}' returned a grid over {tuple(coords)}, but the problem "
                                 f"has coordinates {problem.coords}; a partial grid would be compared at the wrong points")
    missing = [f for f in problem.fields if f not in ref]
    if missing:
        raise MethodNotAvailable(f"reference solver '{name}' did not return field(s) {missing} of {problem.fields}")
    ref_order = list(coords)                      # axis order of the arrays as returned
    shape = tuple(len(coords[c]) for c in ref_order)
    perm = [ref_order.index(c) for c in problem.coords]
    interps = []
    for f in problem.fields:
        arr = np.asarray(ref[f], dtype=np.float64)
        if arr.shape != shape:
            raise MethodNotAvailable(f"reference field '{f}' has shape {arr.shape}, grid is {shape}")
        arr = np.transpose(arr, perm)
        interps.append(RegularGridInterpolator([coords[c] for c in problem.coords], arr, method="linear",
                                               bounds_error=False, fill_value=None))

    def predict(x: np.ndarray) -> np.ndarray:
        return np.stack([ip(x) for ip in interps], axis=1)

    return Solution(problem, method, predict, elapsed, info=info, grid={c: coords[c] for c in problem.coords}, kind=kind)




@register_method("calculix", kind="external")
def _calculix(problem: PhysicalProblem, *, n=8, ctx=None, workdir=None, threads=1, max_dofs=30000,
               seed: int = 0) -> Solution:
    """Explicit canonical SI box reference, with real CalculiX displacement output."""
    from pinneapple_simulation.external_solvers.calculix.reference import run_box_reference

    if problem.geometry is not None or problem.geometry_ref or any(unit != "m" for unit in problem.units.values()):
        raise MethodNotAvailable("CalculiX box reference supports canonical SI coordinates/displacement only")
    for key, param in problem.parameters.items():
        if param.unit not in (None, "", "1" if key == "nu" else "Pa"):
            raise MethodNotAvailable(f"CalculiX reference requires SI material parameters ({key})")
    t0 = time.perf_counter()
    try:
        ref, info = run_box_reference(problem.to_pde_spec(), n=n, ctx=ctx, workdir=workdir,
                                      threads=threads, max_dofs=max_dofs)
    except (NotImplementedError, ValueError) as exc:
        raise MethodNotAvailable(str(exc)) from exc
    result = _grid_solution(problem, ref, "calculix", "calculix", time.perf_counter()-t0, info, "external")
    interpolate = result.predict_fn
    lo, hi = (np.array([problem.domain_bounds[c][i] for c in problem.coords]) for i in (0, 1))

    def predict_inside(x):
        if not np.isfinite(x).all() or np.any(x < lo) or np.any(x > hi):
            raise ValueError("CalculiX reference does not extrapolate outside its mesh")
        return interpolate(x)

    result.predict_fn = predict_inside
    return result


@register_method("pinn", kind="neural")
def _pinn(problem: PhysicalProblem, *, architecture: str = "modified_mlp", hidden_dim: int | None = None,
          n_layers: int | None = None, epochs: int = 2000, lr: float = 1e-3, n_collocation: int = 2048,
          seed: int = 0, device: str = "cpu", weights=None, ctx: Mapping[str, Any] | None = None,
          cache_derivatives: bool = False, scaling=None, callback=None, plateau=None, **unknown: Any) -> Solution:
    """A registry architecture of ``hidden_dim`` x ``n_layers`` (default 64 x 4) trained with ``solve_pde``.

    An unknown option raises ``TypeError``, and an explicit size the architecture cannot take (``n_layers`` for the
    single-layer ``elm``, both for ``rbf``, ...) warns: a silently ignored option trains a different model from the
    one asked for. An architecture with no trainable parameter at build time (``elm``, whose readout only ``fit()``
    writes) raises ``NotSupported`` instead of running an Adam loop over nothing and returning the zero field."""
    import torch

    import pinneapple_neural.architectures  # noqa: F401  (registers the model zoo)
    from pinneapple_neural.architectures.registry import ModelRegistry

    from . import solve_pde

    if unknown:
        raise TypeError(f"method 'pinn' got unknown option(s) {sorted(unknown)}; it takes {sorted(_PINN_OPTIONS)}")
    spec = problem.to_pde_spec()
    # A preset whose boundaries are named geometry tags cannot be trained from its name alone, unless
    # the preset declares a canonical box or cylinder that the tags map onto unambiguously. That is
    # the preset's own geometry (pde_environment/presets/tag_geometry.py), not one invented here: when
    # there is no fixture the call still raises TagConditionsUnresolved with its instructions.
    geometry: dict[str, Any] = {}
    try:
        from .pde_environment.presets.tag_geometry import default_geometry, default_geometry_report

        geometry = dict(default_geometry(spec))
        geometry_note = default_geometry_report(spec) if geometry else ""
    except Exception:  # the fixtures are optional: never let them break a plain solve
        geometry_note = ""
    torch.manual_seed(seed)
    model, report = ModelRegistry.build_with_report(
        architecture, in_dim=len(problem.coords), out_dim=len(problem.fields),
        hidden_dim=64 if hidden_dim is None else hidden_dim, n_layers=4 if n_layers is None else n_layers)
    ignored = sorted(k for k, v in (("hidden_dim", hidden_dim), ("n_layers", n_layers))
                     if v is not None and k in report.dropped)
    if ignored:
        import warnings
        warnings.warn(f"architecture '{architecture}' does not take {ignored}: they are ignored and it builds its own "
                      f"size", UserWarning, stacklevel=3)
    # A closed-form architecture freezes its readout (``elm`` freezes every parameter, including ``W_out``, which
    # only ``fit()`` writes). Adam over an empty parameter list is a no-op, so this path used to return the zero
    # field with a loss history that looked like a run that had converged to u = 0: the exact failure the
    # ``architecture is not gradient-trained`` guard below exists to refuse. Measured before the guard: ``u`` was
    # 0.000e+00 everywhere on ``burgers_1d``, at any epoch count.
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        from pinneapple_core.errors import NotSupported

        raise NotSupported(
            f"architecture '{architecture}' has no trainable parameter before fit(): gradient descent cannot "
            f"change it, so the solution would be identically zero with a loss curve that looks like a run",
            fix="use a gradient-trained architecture ('modified_mlp', 'siren', 'vanilla_pinn', ...); for a "
                "closed-form readout use the path that actually fits it -- "
                "pinneapple_simulation.numerical_solvers.xtfc_general.solve_xtfc(..., constraints='rows') for a "
                "physics-informed least-squares solve, or pinneapple_arena.pointwise (CLOSED_FORM) for a "
                "supervised one",
            docs="docs/guides/pinn_validation.md")
    t0 = time.perf_counter()
    # The fixture brings its own ctx (the tag masks); a caller's ctx must not drop it, and the two
    # must not arrive as two keyword arguments.
    call_ctx: dict[str, Any] | None = None
    if ctx or "ctx" in geometry:
        call_ctx = dict(geometry.pop("ctx", {}) or {})
        call_ctx.update(dict(ctx or {}))
    out = solve_pde(spec, model, epochs=epochs, device=device, lr=lr, n_collocation=n_collocation, seed=seed,
                    weights=weights, ctx=call_ctx, cache_derivatives=cache_derivatives,
                    scaling=scaling, callback=callback, plateau=plateau, **geometry)
    elapsed = time.perf_counter() - t0
    trained = out["model"]
    trained.eval()

    def predict(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            p = next(trained.parameters())
            y = trained(torch.as_tensor(x, dtype=p.dtype, device=p.device))
            y = getattr(y, "y", y)
            return y.detach().cpu().numpy()

    n_par = int(sum(p.numel() for p in trained.parameters()))
    info = {"backend": "pinneapple.pinn", "architecture": architecture, "epochs": epochs,
            "n_collocation": n_collocation, "seed": seed, "n_parameters": n_par}
    if scaling is not None:
        info["physical_scaling"] = {"coordinates": dict(spec.domain_bounds), "fields": dict(scaling.fields),
                                    "pde": list(scaling.pde), "conditions": dict(scaling.conditions)}
    if plateau is not None:
        info["plateau"] = {"patience": plateau.patience, "factor": plateau.factor,
                           "threshold": plateau.threshold, "min_lr": plateau.min_lr}
    if geometry_note:
        info["geometry"] = geometry_note
    return Solution(problem, "pinn", predict, elapsed, history=out.get("history", {}), model=trained,
                    info=info, kind="neural")


_PINN_OPTIONS = ("architecture", "hidden_dim", "n_layers", "epochs", "lr", "n_collocation", "seed", "device", "weights",
                 "ctx", "cache_derivatives", "scaling", "callback", "plateau")


@register_method("fem", kind="classical")
def _fem(problem: PhysicalProblem, *, n: int | Sequence[int] | None = None, ctx: Mapping[str, Any] | None = None,
         max_dofs: int = 6000, **unknown: Any) -> Solution:
    """P1 finite elements for ``laplace(u) = f`` on a box with Dirichlet conditions (``poisson`` / ``laplace``).

    ``n`` is the number of cells per axis (default 32 in 1D/2D, 12 in 3D). Dense linear algebra: refuses more than
    ``max_dofs`` unknowns. Conditions must be ``dirichlet`` with callable selectors (``on="x_min"``, ``("x", "max")``,
    a function of the points, ...), ``all``, or the ``boundary`` tag for the entire exterior of the box.
    """
    import torch

    from pinneapple_core import Mesh
    from pinneapple_core.fem import solve_poisson

    _warn_unused("fem", unknown)

    if problem.pde is None or problem.pde.kind not in ("poisson", "laplace"):
        raise MethodNotAvailable(f"method 'fem' handles steady poisson/laplace problems, not "
                                 f"{getattr(problem.pde, 'kind', None)!r}")
    if len(problem.fields) != 1:
        raise MethodNotAvailable("method 'fem' solves one scalar field")
    d = len(problem.coords)
    if d not in (1, 2, 3) or set(problem.domain_bounds) != set(problem.coords):
        raise MethodNotAvailable("method 'fem' needs a box: domain_bounds for every coordinate, in 1, 2 or 3 dimensions")
    ctx_d = dict(ctx or {})
    lo = np.array([problem.domain_bounds[c][0] for c in problem.coords], dtype=np.float64)
    hi = np.array([problem.domain_bounds[c][1] for c in problem.coords], dtype=np.float64)
    cells = np.full(d, 12 if d == 3 else 32) if n is None else np.broadcast_to(np.asarray(n, dtype=int), (d,)).copy()
    if int(np.prod(cells + 1)) > max_dofs:
        raise MethodNotAvailable(f"method 'fem' uses dense matrices: {int(np.prod(cells + 1))} unknowns exceed "
                                 f"max_dofs={max_dofs}; lower n or raise max_dofs")
    dirichlet = [c for c in problem.conditions if c.kind == "dirichlet"]
    others = [c.name for c in problem.conditions if c.kind != "dirichlet"]
    if others:
        raise MethodNotAvailable(f"method 'fem' supports Dirichlet conditions only; got {others}")
    bad = [c.name for c in dirichlet if c.selector_type not in ("callable", "all")
           and not (c.selector_type == "tag" and c.selector == {"tag": "boundary"})]
    if bad:
        raise MethodNotAvailable(f"conditions {bad} use unsupported tag selectors; select the faces "
                                 f"with on='x_min', ('x', 'max'), or a function of the points")
    if not dirichlet:
        raise MethodNotAvailable("method 'fem' needs at least one Dirichlet condition")

    mesh = Mesh.structured(lo, hi, tuple(int(c) for c in cells))
    pts = mesh.points
    vals = np.full(mesh.n_points, np.nan)
    for c in dirichlet:
        if c.selector_type == "tag":  # Only the whole boundary passed validation above.
            mask = np.zeros(mesh.n_points, dtype=bool)
            mask[mesh.boundary_nodes()] = True
        elif c.selector_type == "all":
            mask = np.ones(mesh.n_points, dtype=bool)
        else:
            mask = np.asarray(c.selector(pts, ctx_d), dtype=bool)
        if mask.any():
            v = np.asarray(c.value_fn(pts[mask], ctx_d), dtype=np.float64)
            vals[mask] = v.reshape(v.shape[0], -1)[:, 0]
    nodes = np.flatnonzero(~np.isnan(vals))
    if nodes.size == 0:
        raise MethodNotAvailable("no mesh node lies on any Dirichlet selector; check the selectors and domain_bounds")

    f_fn = ctx_d.get("source_fn") or ctx_d.get("f_fn")
    f = np.zeros(mesh.n_points) if f_fn is None else np.asarray(f_fn(pts, ctx_d), dtype=np.float64).reshape(-1)
    t0 = time.perf_counter()
    # the problem convention is laplace(u) = f, the FEM form is -laplace(u) = -f
    u = solve_poisson(torch.as_tensor(pts), mesh.cells, torch.as_tensor(-f), nodes,
                      torch.as_tensor(vals[nodes])).numpy()
    elapsed = time.perf_counter() - t0
    axes = [np.linspace(lo[i], hi[i], cells[i] + 1) for i in range(d)]

    def predict(x: np.ndarray) -> np.ndarray:
        return mesh.interpolate(u, x, fill="nearest")

    return Solution(problem, "fem", predict, elapsed, kind="classical",
                    grid={c: axes[i] for i, c in enumerate(problem.coords)},
                    info={"backend": "pinneapple_core.fem", "discretization": "P1 finite elements",
                          "n_cells_per_axis": [int(c) for c in cells], "n_dof": int(mesh.n_points),
                          "n_dirichlet_nodes": int(nodes.size), "source": "ctx" if f_fn else "none"})


@register_method("external", kind="external")
def _external(problem: PhysicalProblem, *, runner: Callable[[PhysicalProblem], Mapping[str, Any]] | None = None,
              name: str = "external", **unknown: Any) -> Solution:
    """Any code that solves the problem and returns grid fields: ``runner(problem) -> {"coords": {coord: axis},
    field: array}``, arrays indexed in the order of ``coords``. Use it to put OpenFOAM, FEniCS, a legacy code or a
    script behind the same ``solve``/``compare`` calls."""
    _warn_unused("external", unknown)
    if runner is None:
        raise MethodNotAvailable("method 'external' needs runner=callable(problem) -> {'coords': {...}, field: array}")
    t0 = time.perf_counter()
    ref = runner(problem)
    elapsed = time.perf_counter() - t0
    if ref is None:
        raise MethodNotAvailable(f"external solver '{name}' returned nothing for problem '{problem.name}'")
    return _grid_solution(problem, ref, name, "external", elapsed, {"backend": name}, "external")


# --------------------------------------------------------------------------- solve
def _preflight(prob: PhysicalProblem) -> None:
    """The two passes that can be settled before anything expensive starts.

    ``validate`` asks whether the problem object is complete; these ask whether the *specification* is
    solvable as written — does it contradict itself, and does anything determine each field. Both are
    cheap, both are already available, and neither was being called from here, so a case that could not be
    solved still reached a compiler and failed there instead of here.
    """
    from .pde_environment.consistency import require_consistent
    from .pde_environment.identifiability import require_identifiable

    try:
        spec = prob.to_pde_spec()
    except Exception:  # noqa: BLE001 - a problem with no spec has nothing for these passes to read
        return
    if spec is None:
        return
    require_consistent(spec)
    require_identifiable(spec)


def solve(problem: PhysicalProblem | Any | str, method: str | Callable[..., Solution] = "pinn", *,
          preset_kwargs: Mapping[str, Any] | None = None, preflight: bool = True,
          **options: Any) -> Solution:
    """Solve ``problem`` with ``method`` (a registered name or a callable ``(problem, **options) -> Solution``).

    Raises ``MethodNotAvailable`` when the method cannot handle the problem, and ``ValueError`` when
    ``problem.validate()`` finds inconsistencies (a broken problem is never solved silently).

    ``preflight`` (default true) also runs the two specification passes — consistency and identifiability —
    before dispatching. Passing ``preflight=False`` is for the case where the caller has already run them
    or is deliberately solving a specification it knows to be incomplete.
    """
    prob = as_problem(problem, **dict(preset_kwargs or {}))
    issues = prob.validate()
    if issues:
        raise ValueError(f"problem '{prob.name}' is not consistent:\n  - " + "\n  - ".join(issues))
    if preflight:
        _preflight(prob)
    if callable(method):
        fn, name = method, getattr(method, "__name__", "custom")
    else:
        if method not in _METHODS:
            raise KeyError(f"unknown method '{method}'; available: {list_methods()}")
        fn, name = _METHODS[method], method
    sol = fn(prob, **options)
    if not isinstance(sol, Solution):
        raise TypeError(f"method '{name}' returned {type(sol).__name__}, expected a Solution")
    if sol.kind == "custom":
        sol.kind = _KINDS.get(name, "custom")
    return sol


# --------------------------------------------------------------------------- compare
@dataclass
class Comparison:
    problem: PhysicalProblem
    reference: str
    n_points: int
    rows: list[dict[str, Any]]

    def best(self, metric: str = "relative_l2") -> str | None:
        """Method with the lowest mean (over fields) value of ``metric`` among the methods that ran."""
        scored = [(np.nanmean(list(r["metrics"][metric].values())), r["method"]) for r in self.rows
                  if r["status"] == "ok" and metric in r["metrics"]]
        scored = [s for s in scored if np.isfinite(s[0])]
        return min(scored)[1] if scored else None

    def to_experiment(self, path: str, *, title: str | None = None, register: bool = False, lab: Any = None):
        """Save the comparison as an experiment manifest (every metric of every method that ran, against the stated
        reference) and, with ``register=True``, import it into the Lab. Returns the manifest path."""
        from pinneapple_lab.capture import register_manifest
        from pinneapple_lab.manifest import from_comparison, save
        out = save(from_comparison(self, title), path)
        if register:
            register_manifest(out, lab)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"problem": self.problem.name, "fingerprint": self.problem.fingerprint(), "reference": self.reference,
                "n_points": self.n_points, "rows": self.rows}

    def __str__(self) -> str:
        fields = self.problem.fields
        # cost columns of the benchmark protocol (D4): training (solve) time, inference per point, reference sims
        head = (f"{'method':<16}{'kind':<11}{'status':<10}{'train [s]':>10}{'infer [us/pt]':>15}{'ref sims':>10}  "
                + "  ".join(f"relL2({f})" for f in fields))
        lines = [f"Comparison on '{self.problem.name}' against '{self.reference}' at {self.n_points} points", head]
        for r in self.rows:
            if r["status"] == "ok":
                rel = r["metrics"]["relative_l2"]
                cells = "  ".join(f"{rel[f]:>{len('relL2()') + len(f)}.3e}" for f in fields)
                lines.append(f"{r['method']:<16}{r['kind']:<11}{'ok':<10}{r['wall_time_s']:>10.3g}"
                             f"{r.get('infer_us_per_point', float('nan')):>15.3g}{r.get('n_reference_sims', 0):>10d}  {cells}")
            else:
                lines.append(f"{r['method']:<16}{'':<11}{'failed':<10}{'':>35}  {r['error']}")
        return "\n".join(lines)


def _timed_predict(sol: Solution, points: np.ndarray):
    """Prediction at ``points`` and the best-of-3 wall time of one predict call (s)."""
    import time as _time
    pred, best = None, float("inf")
    for _ in range(3):
        t0 = _time.perf_counter()
        pred = sol.predict(points)
        best = min(best, _time.perf_counter() - t0)
    return pred, best


def compare(problem: PhysicalProblem | Any | str,
            methods: Sequence[str | Callable[..., Solution] | Solution], *,
            reference: str | Solution = "reference", options: Mapping[str, Mapping[str, Any]] | None = None,
            points: np.ndarray | None = None, n_points: int = 4096, seed: int = 0,
            metric_names: Sequence[str] = ("relative_l2", "rmse", "max_abs"),
            preset_kwargs: Mapping[str, Any] | None = None) -> Comparison:
    """Solve or reuse each method and score it against ``reference`` at the same points.

    Points: ``points`` if given; else up to ``n_points`` points of the reference grid (when the reference is a grid
    solution); else ``n_points`` uniform random points in ``domain_bounds``. A method that fails is reported with
    its error and does not stop the others. Entries can be registered method names, solver callables, or precomputed
    ``Solution`` objects. Precomputed solutions must have the same coordinates and fields as ``problem``.
    """
    prob = as_problem(problem, **dict(preset_kwargs or {}))
    opts = {str(k): dict(v) for k, v in (options or {}).items()}
    ref_sol = reference if isinstance(reference, Solution) else solve(prob, reference, **opts.get(reference, {}))
    rng = np.random.default_rng(seed)
    if points is None:
        grid = ref_sol.grid_points()
        if grid is not None:
            points = grid if len(grid) <= n_points else grid[rng.choice(len(grid), n_points, replace=False)]
        else:
            if set(prob.domain_bounds) != set(prob.coords):
                raise ValueError("give points=...: the problem has no box bounds for every coordinate and the "
                                 "reference is not a grid solution")
            lo = np.array([prob.domain_bounds[c][0] for c in prob.coords])
            hi = np.array([prob.domain_bounds[c][1] for c in prob.coords])
            points = lo + (hi - lo) * rng.random((n_points, len(prob.coords)))
    points = np.asarray(points, dtype=np.float64)
    truth = ref_sol.predict(points)
    rows: list[dict[str, Any]] = []
    method_names: dict[str, int] = {}
    for m in methods:
        name = m.method if isinstance(m, Solution) else m if isinstance(m, str) else getattr(m, "__name__", "custom")
        method_names[name] = method_names.get(name, 0) + 1
        row_name = name if method_names[name] == 1 else f"{name} ({method_names[name]})"
        if isinstance(m, Solution) and (m.problem.coords != prob.coords or m.problem.fields != prob.fields):
            raise ValueError(
                f"solution '{m.method}' has coordinates {m.problem.coords} and fields {m.problem.fields}, "
                f"but problem '{prob.name}' has coordinates {prob.coords} and fields {prob.fields}"
            )
        try:
            sol = m if isinstance(m, Solution) else solve(prob, m, **opts.get(name, {}))
            pred, infer_s = _timed_predict(sol, points)
            rows.append({"method": row_name, "status": "ok", "kind": sol.kind, "wall_time_s": sol.wall_time_s,
                         "infer_us_per_point": infer_s / max(len(points), 1) * 1e6,
                         "n_reference_sims": int((sol.info or {}).get("n_reference_simulations", 0)),
                         "metrics": _metrics.summary(pred, truth, prob.fields, metric_names), "info": sol.info})
        except Exception as exc:  # noqa: BLE001 - one failing method must not hide the others
            rows.append({"method": row_name, "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
    ref_name = reference if isinstance(reference, str) else reference.method
    return Comparison(prob, ref_name, len(points), rows)
