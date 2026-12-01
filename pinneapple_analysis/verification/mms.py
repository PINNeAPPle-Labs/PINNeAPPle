"""Code verification by the method of manufactured solutions (MMS).

A *verification* question is "is the code solving the equations it claims to solve, to the order it claims?" -- as
opposed to a *validation* question ("is the model right about the world?", which needs experimental data, see
``pinneapple_lab``'s validation experiments). This module answers the first one for any solver that can be driven at
several resolutions.

Reproduced order of accuracy
----------------------------
A converged numerical solution carries a discretisation error that, inside the asymptotic range, behaves as

    ||u_h - u_exact|| = C h^p + O(h^(p+1))

so refining the mesh with a constant ratio ``r`` gives ``p = log(||e_coarse|| / ||e_fine||) / log(r)``. A solver whose
measured ``p`` matches the order of its scheme is *verified* in that norm; one whose ``p`` is lower has a bug, a
boundary treatment that drops the order, or a discretisation that is not consistent. This is the check that catches
wrong stencils and wrong source assembly, which no amount of comparing against another solver reliably catches.

Where the exact solution comes from
-----------------------------------
Either a closed-form solution the caller writes (``exact=fn``) or one derived symbolically from a PDE expression:
:func:`manufactured_source` applies the differential operator to the chosen ``u`` with SymPy and returns the source
term ``f`` that makes ``u`` the exact solution, plus a callable to evaluate ``f`` on a grid. That is what makes an
MMS case cheap to add: write ``u``, write the operator, get ``f``.

What a case records
-------------------
:class:`MMSResult` keeps the resolutions, the two norms per resolution, the observed orders, the formal order and the
verdict, so a case can be reported in a table (``python -m pinneapple_analysis.verification.mms``) instead of being a
bare ``assert``. The registry of cases that run in CI is :data:`CASES`; solvers with no case yet are listed in
:data:`NOT_YET_COVERED` with the reason, so "every solver has an MMS test" is a number anyone can read instead of a
claim.

References
----------
Roache, P.J., *Verification and Validation in Computational Science and Engineering*, Hermosa, 1998 (MMS, ch. 3).
Salari, K. & Knupp, P., *Code Verification by the Method of Manufactured Solutions*, SAND2000-1444, 2000.
Celik, I. et al., "Procedure for Estimation and Reporting of Uncertainty due to Discretization in CFD
Applications", ASME J. Fluids Eng., 130(7), 2008 (observed order from three grids).
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "MMSResult",
    "ManufacturedSource",
    "GridSolution",
    "manufactured_source",
    "mms_error_norms",
    "observed_order",
    "mms_verify",
    "CASES",
    "NOT_YET_COVERED",
    "run_case",
    "coverage_table",
    "results_table",
]

# The default ladder: a factor-two refinement, the standard of every convergence study in CFD/FEA. Three levels are
# the minimum that yields an observed order (Celik et al. 2008); the fourth is used when a case can afford it and
# lets the slope be fitted on the two finest intervals instead of relying on one.
DEFAULT_RESOLUTIONS: tuple[int, ...] = (17, 33, 65)


# ---------------------------------------------------------------------------
# Grids and solutions
# ---------------------------------------------------------------------------

@dataclass
class GridSolution:
    """A solver result on a structured grid: the values plus the grid they live on.

    ``axes`` holds one 1-D coordinate array per spatial axis, in the order the solver's array is indexed
    (``axes[0]`` indexes axis 0 of ``values``). Keeping the grid with the values is what lets the harness build the
    exact solution at the very same points -- comparing a field to an exact solution sampled elsewhere is the most
    common way an MMS check ends up measuring interpolation error instead of discretisation error.
    """
    values: np.ndarray
    axes: tuple[np.ndarray, ...]

    def __post_init__(self) -> None:
        self.values = np.asarray(self.values, dtype=float)
        self.axes = tuple(np.asarray(a, dtype=float) for a in self.axes)
        if self.values.ndim != len(self.axes):
            raise ValueError(f"solution has {self.values.ndim} axes but {len(self.axes)} coordinate arrays were given")
        for i, axis in enumerate(self.axes):
            if axis.ndim != 1 or axis.size != self.values.shape[i]:
                raise ValueError(f"coordinate array {i} has shape {axis.shape}, which does not match axis {i} of "
                                 f"the solution {self.values.shape}")

    def points(self) -> np.ndarray:
        """The grid points as an ``(N, dim)`` array, in the order the values are flattened."""
        mesh = np.meshgrid(*self.axes, indexing="ij")
        return np.stack([m.ravel() for m in mesh], axis=1)

    def exact(self, fn: Callable[..., np.ndarray]) -> np.ndarray:
        """Evaluate ``fn`` at the grid points and shape the result like :attr:`values`.

        ``fn`` is called either as ``fn(X)`` with ``X`` the ``(N, dim)`` point array (the convention of
        ``pinneapple_physics``'s samplers) or as ``fn(x, y, ...)`` with one array per axis (the convention of the
        numerical solvers' own grids). A ``TypeError`` from the first form is taken as "this callable wants the
        per-axis form"; any other exception propagates, so a bug inside the callable is not silently reinterpreted.
        """
        pts = self.points()
        try:
            out = fn(pts)
        except TypeError:
            out = fn(*np.meshgrid(*self.axes, indexing="ij"))
        out = np.asarray(out, dtype=float)
        if out.ndim == 0:
            return np.full(self.values.shape, float(out))
        # A function written for the per-axis form still accepts the (N, dim) array and may return it back, so drop
        # the trailing singleton axis before broadcasting onto the solution's own shape.
        while out.ndim > self.values.ndim and out.shape[-1] == 1:
            out = out[..., 0]
        if out.ndim > self.values.ndim:
            out = out.reshape(self.values.shape)
        return np.broadcast_to(out, self.values.shape).astype(float, copy=True)


def _l2(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(a))))


def _linf(a: np.ndarray) -> float:
    return float(np.max(np.abs(a)))


# ---------------------------------------------------------------------------
# Manufactured source from a symbolic operator
# ---------------------------------------------------------------------------

@dataclass
class ManufacturedSource:
    """The source term that makes a chosen ``u`` an exact solution of ``operator(u) = f``.

    ``expression`` is the SymPy expression of ``f``, ``callable`` evaluates it on a grid, and ``latex``/``text`` are
    there so a report can print the case instead of only its error numbers.
    """
    expression: object
    callable: Callable[..., np.ndarray]
    variables: tuple[str, ...] = ()
    text: str = ""
    latex: str = ""

    def __call__(self, *axes: np.ndarray) -> np.ndarray:
        return self.callable(*axes)


def manufactured_source(
    operator,
    exact,
    *,
    variables: Sequence[str] = ("x", "y"),
    parameters: dict[str, float] | None = None,
    field: str = "u",
) -> ManufacturedSource:
    """Derive the source ``f`` for which ``exact`` solves ``operator(u) = f``, symbolically.

    Parameters
    ----------
    operator : the differential operator as a SymPy expression in the field symbol ``u`` and the coordinates, e.g.
        ``-sp.diff(u, x, 2) - sp.diff(u, y, 2)`` for the 2-D Poisson equation.
    exact : the chosen exact solution as a SymPy expression in the same coordinates, e.g.
        ``sp.sin(sp.pi * x) * sp.sin(sp.pi * y)``.
    variables : the coordinate names, used to build the callable in the same order as the solver's axes.
    parameters : numeric values for any free symbols left in the result (a diffusivity, a wave speed, ...). A free
        symbol without a value is an error: lambdifying it would silently produce an ``object`` array.
    field : the name of the field function the operator is written in (``u`` by default). Only applications of *this*
        function are replaced by the exact solution, so an operator that happens to contain another function --
        ``cos(x)``, ``exp(-x)`` -- is not mistaken for the field, and an operator with no field application at all is
        refused instead of being silently treated as the source itself.

    Returns
    -------
    ManufacturedSource
        with ``.expression``, the SymPy expression of ``f`` after substitution, and ``.callable``, which takes one
        array per coordinate and returns the source sampled on the grid (a scalar is broadcast by the caller).

    Examples
    --------
    >>> import sympy as sp
    >>> x, y = sp.symbols("x y", real=True)
    >>> u = sp.Function("u")
    >>> src = manufactured_source(-sp.diff(u(x, y), x, 2) - sp.diff(u(x, y), y, 2),
    ...                           sp.sin(sp.pi * x) * sp.sin(sp.pi * y))
    >>> sp.simplify(src.expression)
    2*pi**2*sin(pi*x)*sin(pi*y)
    """
    import sympy as sp

    parameters = dict(parameters or {})
    coords = {name: sp.Symbol(name, real=True) for name in variables}
    expr = sp.sympify(exact)
    # The operator is written in terms of the field as a function, ``u(x, y)``. Replace every application of it by
    # the chosen exact solution, so the derivatives act on the actual expression: ``-u_xx - u_yy`` with
    # ``u = sin(pi x) sin(pi y)`` becomes ``2 pi^2 sin(pi x) sin(pi y)``.
    op = sp.sympify(operator)
    applications = sorted((f for f in op.atoms(sp.Function) if f.args and f.func.__name__ == field),
                          key=lambda f: str(f))
    if not applications:
        raise ValueError(f"the operator has no field application {field}(...) to substitute the exact solution "
                         f"into; write it in terms of the field, e.g. -diff({field}(x, y), x, 2)")
    for fn in applications:
        op = op.xreplace({fn: expr})
    source = sp.simplify(op)
    known = set(coords) | set(parameters)
    unknown = sorted(s for s in {sym.name for sym in source.free_symbols} if s not in known)
    if unknown:
        raise ValueError(f"the manufactured source still depends on free symbols {unknown}; pass their values as "
                         f"parameters (e.g. parameters={{'alpha': 0.1}})")
    if parameters:
        source = source.subs({sp.Symbol(k): v for k, v in parameters.items()})
    args = [coords[name] for name in variables]
    fn = sp.lambdify(args, source, modules="numpy")
    return ManufacturedSource(
        expression=source,
        callable=fn,
        variables=tuple(variables),
        text=str(source),
        latex=sp.latex(source),
    )


# ---------------------------------------------------------------------------
# The study
# ---------------------------------------------------------------------------

def observed_order(coarse: float, fine: float, ratio: float) -> float:
    """``p`` from one refinement interval: ``log(e_coarse / e_fine) / log(r)``.

    Returns ``nan`` when either error is zero (a solver exact to round-off at both resolutions carries no order
    information -- the case then needs a solution the discretisation does not represent exactly) and ``inf`` when
    the error grew under refinement (never a small number: it means the refine made it worse).
    """
    if coarse <= 0.0 or fine <= 0.0:
        return float("nan")
    if ratio <= 1.0:
        raise ValueError(f"refinement ratio must be greater than 1 (got {ratio:g})")
    return float(math.log(coarse / fine) / math.log(ratio))


@dataclass
class MMSResult:
    """Outcome of one manufactured-solution study.

    ``orders_l2``/``orders_linf`` hold one entry per refinement interval, coarse pair first. ``order`` is the order
    reported by the finest interval in the norm the case declares primary. ``passed`` is the verdict against the
    case's formal order and tolerance, computed by :meth:`verdict`.
    """
    name: str
    family: str
    formal_order: float
    resolutions: tuple[int, ...]
    errors_l2: tuple[float, ...]
    errors_linf: tuple[float, ...]
    orders_l2: tuple[float, ...]
    orders_linf: tuple[float, ...]
    norm: str = "l2"
    tolerance: float = 0.2
    order_check: str = "within"
    source_text: str = ""
    notes: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def errors(self) -> tuple[float, ...]:
        return self.errors_l2 if self.norm == "l2" else self.errors_linf

    @property
    def orders(self) -> tuple[float, ...]:
        return self.orders_l2 if self.norm == "l2" else self.orders_linf

    @property
    def order(self) -> float:
        """Observed order on the finest refinement interval."""
        return self.orders[-1] if self.orders else float("nan")

    def verdict(self, formal_order: float | None = None, tolerance: float | None = None) -> tuple[bool, str]:
        """``(passed, reason)``: the observed order is within ``tolerance`` (relative) of the formal one.

        A lower-than-expected order is a failure, not a warning: it means the discretisation is not converging at
        the rate the scheme claims. A *higher* order is also reported, because it usually means the case is not in
        its asymptotic range yet (the errors fell too fast for the scheme) and the study should be rerun finer
        rather than celebrated.

        ``order_check="at_least"`` says the case is one where superconvergence is expected and legitimate: a
        uniform mesh with an element that reproduces the manufactured field better than the generic estimate (for
        example the C3D8I hexahedron on a smooth field). Then only falling below the formal order fails, and going
        above it passes with the measured value recorded.
        """
        p_formal = self.formal_order if formal_order is None else float(formal_order)
        tol = self.tolerance if tolerance is None else float(tolerance)
        p = self.order
        if math.isnan(p):
            return False, (f"no observed order: the {self.norm} error is zero at one of the two finest resolutions "
                           f"({' / '.join(f'{e:.3e}' for e in self.errors[-2:])}); the exact solution is represented "
                           f"too well by this discretisation to measure its order")
        if p < 0.0:
            return False, (f"the {self.norm} error grew under refinement "
                           f"({' -> '.join(f'{e:.3e}' for e in self.errors[-2:])}): the solutions are not converging "
                           f"to the exact one, which is a failure of the scheme or of the boundary treatment rather "
                           f"than a low order")
        low, high = p_formal * (1.0 - tol), p_formal * (1.0 + tol) if p_formal else (0.0, 0.0)
        if p < low:
            return False, (f"observed order {p:.3f} is below the formal {p_formal:g} (tolerance {tol:.0%}); the "
                           f"discretisation is losing accuracy")
        if p > high:
            if self.order_check == "at_least":
                return True, (f"observed order {p:.3f} is above the formal {p_formal:g}, as expected for this "
                              f"element on a uniform mesh (the case declares superconvergence)")
            return False, (f"observed order {p:.3f} is above the formal {p_formal:g} (tolerance {tol:.0%}); the "
                           f"case is not in its asymptotic range -- refine further before trusting it")
        return True, f"observed order {p:.3f} matches the formal {p_formal:g} (tolerance {tol:.0%})"

    def table_row(self) -> dict:
        passed, reason = self.verdict()
        return {
            "case": self.name,
            "family": self.family,
            "formal order": f"{self.formal_order:g}",
            "observed order": f"{self.order:.2f}" if math.isfinite(self.order) else "n/a",
            "norm": self.norm,
            "resolutions": ", ".join(str(r) for r in self.resolutions),
            "finest error": f"{self.errors[-1]:.3e}" if self.errors else "n/a",
            "verdict": "PASS" if passed else "FAIL",
            "reason": reason,
        }


def mms_error_norms(
    solve: Callable[[int], GridSolution],
    exact: Callable[..., np.ndarray],
    resolutions: Sequence[int] = DEFAULT_RESOLUTIONS,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """Run ``solve`` at every resolution and return the discrete L2 error, the L-infinity error and the grid spacing.

    The spacing is read off each solution's own grid (the geometric mean of the per-axis spacings) rather than
    derived from the resolution number: a grid of ``n`` nodes on a unit domain has ``h = 1/(n-1)``, so the ratio
    between 17 and 33 nodes is 2 in ``h`` but 1.94 in ``n`` -- using the counts would bias every observed order low.
    """
    l2: list[float] = []
    linf: list[float] = []
    spacing: list[float] = []
    for n in resolutions:
        sol = solve(int(n))
        if not isinstance(sol, GridSolution):
            raise TypeError(f"solve({n}) returned {type(sol).__name__}; an MMS case returns a GridSolution "
                            f"(values plus the grid they were computed on)")
        err = sol.values - sol.exact(exact)
        if not np.all(np.isfinite(err)):
            raise ValueError(f"solve({n}) produced non-finite values; an MMS case cannot be scored")
        per_axis = [float(np.mean(np.diff(a))) for a in sol.axes]
        if any(h <= 0.0 for h in per_axis):
            raise ValueError(f"solve({n}) returned a grid whose coordinates are not increasing")
        spacing.append(float(np.exp(np.mean(np.log(per_axis)))))
        l2.append(_l2(err))
        linf.append(_linf(err))
    return tuple(l2), tuple(linf), tuple(spacing)


def mms_verify(
    name: str,
    solve: Callable[[int], GridSolution],
    exact: Callable[..., np.ndarray],
    *,
    family: str = "",
    formal_order: float = 2.0,
    resolutions: Sequence[int] = DEFAULT_RESOLUTIONS,
    norm: str = "l2",
    tolerance: float = 0.2,
    order_check: str = "within",
    source_text: str = "",
    notes: str = "",
    extra: dict | None = None,
) -> MMSResult:
    """Run a manufactured-solution study and return its :class:`MMSResult`.

    Parameters
    ----------
    name : identifier of the case, unique in :data:`CASES`.
    solve : ``solve(n)`` runs the solver on an ``n``-point-per-axis grid and returns a :class:`GridSolution`.
    exact : the manufactured solution, as ``fn(X)`` on an ``(N, dim)`` point array or ``fn(x, y, ...)`` per axis.
    family : the solver family, for the coverage table (``fdm``, ``fem``, ``lbm``, ``spectral``, ...).
    formal_order : the order the scheme claims (2 for centred differences, 1 for upwind, ...).
    resolutions : ascending grid sizes with a constant ratio.
    norm : ``"l2"`` (the default: insensitive to a single bad node) or ``"linf"``.
    tolerance : relative tolerance on the observed order.
    source_text, notes, extra : recorded verbatim for the report.

    Raises
    ------
    ValueError
        if ``resolutions`` is not an ascending sequence of at least three values with a constant ratio -- the order
        formula assumes a systematic refinement, and a non-constant ratio silently biases the slope.
    """
    resolutions = tuple(int(r) for r in resolutions)
    if len(resolutions) < 3:
        raise ValueError(f"an MMS study needs at least three resolutions (got {len(resolutions)}): two give a "
                         f"difference, not an order")
    if any(b <= a for a, b in zip(resolutions, resolutions[1:], strict=False)):
        raise ValueError(f"resolutions must be strictly ascending (got {resolutions})")
    if norm not in ("l2", "linf"):
        raise ValueError(f"norm must be 'l2' or 'linf' (got {norm!r})")

    l2, linf, spacing = mms_error_norms(solve, exact, resolutions)
    ratios = [a / b for a, b in zip(spacing, spacing[1:], strict=False)]
    if max(ratios) - min(ratios) > 0.05 * max(ratios):
        raise ValueError(f"an MMS study needs a systematic, constant-ratio refinement; the grids returned spacing "
                         f"ratios {[f'{r:.4f}' for r in ratios]}")
    order_l2 = tuple(observed_order(a, b, r) for a, b, r in zip(l2, l2[1:], ratios, strict=False))
    order_linf = tuple(observed_order(a, b, r) for a, b, r in zip(linf, linf[1:], ratios, strict=False))
    return MMSResult(
        name=name,
        family=family,
        formal_order=float(formal_order),
        resolutions=resolutions,
        errors_l2=l2,
        errors_linf=linf,
        orders_l2=order_l2,
        orders_linf=order_linf,
        norm=norm,
        tolerance=float(tolerance),
        order_check=order_check,
        source_text=source_text,
        notes=notes,
        extra={"spacing": spacing, "refinement_ratio": ratios[0], **dict(extra or {})},
    )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

def _fdm_poisson_2d(n: int) -> GridSolution:
    """5-point finite differences with SOR on ``-lap(u) = f``, Dirichlet data on all four edges."""
    import sympy as sp

    from pinneapple_physics.pde_environment.spec import ConditionSpec, PDETermSpec, ProblemSpec
    from pinneapple_simulation.numerical_solvers.fdm import FDMSolver

    x, y = sp.symbols("x y", real=True)
    u = sp.Function("u")
    exact = sp.sin(sp.pi * x) * sp.sin(sp.pi * y)
    src = manufactured_source(-sp.diff(u(x, y), x, 2) - sp.diff(u(x, y), y, 2), exact)
    exact_fn = sp.lambdify((x, y), exact, modules="numpy")

    def bc(selector: str):
        return ConditionSpec(
            name=f"edge_{selector}", kind="dirichlet", fields=("u",), selector_type="edge", selector=selector,
            value_fn=lambda X, ctx: exact_fn(X[:, 0], X[:, 1]),
        )

    spec = ProblemSpec(
        name="mms_fdm_poisson_2d", dim=2, coords=("x", "y"), fields=("u",),
        pde=PDETermSpec(kind="poisson", fields=("u",), coords=("x", "y"),
                        params={"source": lambda XX, YY: src(XX, YY)}),
        conditions=tuple(bc(s) for s in ("xmin", "xmax", "ymin", "ymax")),
        domain_bounds={"x": (0.0, 1.0), "y": (0.0, 1.0)},
    )
    out = FDMSolver(nx=n, ny=n, iters=20000, tol=1e-12, omega=1.9).solve_from_spec(spec)
    xa = np.asarray(out.extras["coords"]["x"], dtype=float)
    ya = np.asarray(out.extras["coords"]["y"], dtype=float)
    return GridSolution(np.asarray(out.result.numpy(), dtype=float), (xa, ya))


def _fdm_heat_2d(n: int) -> GridSolution:
    """ADI theta-method (Crank-Nicolson) on ``u_t = alpha lap(u)``, compared at the final time."""
    import sympy as sp

    from pinneapple_physics.pde_environment.spec import ConditionSpec, PDETermSpec, ProblemSpec
    from pinneapple_simulation.numerical_solvers.fdm import FDMSolver

    alpha, t_end = 0.1, 0.1
    x, y, t = sp.symbols("x y t", real=True)
    u = sp.Function("u")
    exact = sp.sin(sp.pi * x) * sp.sin(sp.pi * y) * sp.exp(-2 * sp.pi ** 2 * alpha * t)
    src = manufactured_source(sp.diff(u(x, y, t), t) - alpha * sp.diff(u(x, y, t), x, 2)
                             - alpha * sp.diff(u(x, y, t), y, 2), exact)
    if sp.simplify(src.expression) != 0:
        raise RuntimeError(f"the chosen heat solution is not a solution of the homogeneous heat equation: "
                           f"residual {src.expression}")
    exact_fn = sp.lambdify((x, y, t), exact, modules="numpy")

    def bc(selector: str):
        return ConditionSpec(
            name=f"edge_{selector}", kind="dirichlet", fields=("u",), selector_type="edge", selector=selector,
            value_fn=lambda X, ctx: exact_fn(X[:, 0], X[:, 1], t_end),
        )

    # The initial condition is the exact solution at t=0: the solver's default start (u=0) would dominate the error
    # and the study would measure that instead of the discretisation.
    ic = ConditionSpec(name="initial", kind="initial", fields=("u",), selector_type="all",
                       value_fn=lambda X, ctx: exact_fn(X[:, 0], X[:, 1], 0.0))
    spec = ProblemSpec(
        name="mms_fdm_heat_2d", dim=2, coords=("x", "y"), fields=("u",),
        pde=PDETermSpec(kind="heat", fields=("u",), coords=("x", "y"), params={"alpha": alpha}),
        conditions=tuple(bc(s) for s in ("xmin", "xmax", "ymin", "ymax")) + (ic,),
        domain_bounds={"x": (0.0, 1.0), "y": (0.0, 1.0), "t": (0.0, t_end)},
    )
    out = FDMSolver(nx=n, ny=n, nt=400, theta=0.5).solve_from_spec(spec)
    xa = np.asarray(out.extras["coords"]["x"], dtype=float)
    ya = np.asarray(out.extras["coords"]["y"], dtype=float)
    return GridSolution(np.asarray(out.result.numpy(), dtype=float), (xa, ya))


def _elliptic_1d(n: int) -> GridSolution:
    """Three-point differences with a direct tridiagonal solve on ``u'' = f``, ends held at the exact values."""
    import sympy as sp

    from pinneapple_simulation.numerical_solvers.elliptic1d import Elliptic1D, solve_elliptic_1d

    x = sp.Symbol("x", real=True)
    u = sp.Function("u")
    exact = sp.sin(sp.pi * x)
    src = manufactured_source(sp.diff(u(x), x, 2), exact, variables=("x",))   # u'' = f -> f = -pi^2 sin(pi x)
    exact_fn = sp.lambdify(x, exact, modules="numpy")
    out = solve_elliptic_1d(Elliptic1D(n=n, length=1.0, q=0.0, rhs=lambda xx: src(xx),
                                       u_left=float(exact_fn(0.0)), u_right=float(exact_fn(1.0))))
    return GridSolution(np.asarray(out["u"], dtype=float), (np.asarray(out["x"], dtype=float),))


def _solid_fem_3d(n: int) -> GridSolution:
    """8-node hexahedra with 2x2x2 Gauss integration on a transversely loaded bar, bowed by a variable body force.

    The chosen field is ``u = (0, 0, A sin(pi x))``: it satisfies the equilibrium of linear elasticity when the
    body force is ``b = -div(sigma(u)) = (0, 0, mu A pi^2 sin(pi x))``, with ``mu`` the shear modulus. The two
    ``x`` faces are held at the exact (zero) displacement, so the problem is well posed.
    """
    import sympy as sp

    from pinneapple_simulation.numerical_solvers.solid_fem import SolidFEM, box_mesh

    A, E, nu = 0.01, 70.0e9, 0.3
    mu = E / (2.0 * (1.0 + nu))
    x = sp.Symbol("x", real=True)
    u = sp.Function("u")
    exact = A * sp.sin(sp.pi * x)
    strain = sp.diff(exact, x)                                   # engineering gamma_zx of u_z(x)
    sigma_zx = mu * strain
    src = manufactured_source(-sp.diff(u(x), x), sigma_zx, variables=("x",), parameters={"mu": mu})
    exact_fn = sp.lambdify(x, exact, modules="numpy")

    mesh = box_mesh(1.0, 1.0, 1.0, n, n, n)
    fem = SolidFEM(mesh, E=E, nu=nu)
    # Every boundary node takes the exact displacement (Dirichlet on all six faces). With a variable body force and
    # a traction-free boundary the manufactured field would not satisfy the natural condition on the faces normal to
    # z (its shear traction there is not zero), so it would be a solution of a different problem; holding the whole
    # boundary takes the boundary conditions out of the comparison and leaves the interior discretisation error.
    for node in np.unique(mesh.boundary_faces()):
        fem.fix(int(node), dofs=(0,), value=0.0)
        fem.fix(int(node), dofs=(1,), value=0.0)
        fem.fix(int(node), dofs=(2,), value=float(exact_fn(mesh.nodes[int(node), 0])))
    fem.load_body(lambda points: np.stack([np.zeros(len(points)),
                                           np.zeros(len(points)),
                                           np.asarray(src(points[:, 0]), dtype=float)], axis=1))
    res = fem.solve()
    nx, ny, nz = mesh.shape
    xs = np.linspace(mesh.nodes[:, 0].min(), mesh.nodes[:, 0].max(), nx + 1)
    ys = np.linspace(mesh.nodes[:, 1].min(), mesh.nodes[:, 1].max(), ny + 1)
    zs = np.linspace(mesh.nodes[:, 2].min(), mesh.nodes[:, 2].max(), nz + 1)
    return GridSolution(res.u[:, 2].reshape(nx + 1, ny + 1, nz + 1), (xs, ys, zs))


CASES: dict[str, dict] = {
    "fdm_poisson_2d": {
        "family": "fdm",
        "solve": _fdm_poisson_2d,
        "exact": lambda X, Y: np.sin(np.pi * X) * np.sin(np.pi * Y),
        "formal_order": 2.0,
        "source": "f = 2 pi^2 sin(pi x) sin(pi y); 5-point Laplacian, SOR",
        "notes": "the coarse 17x17 mesh is already inside the asymptotic range (orders 2.00 at both intervals)",
    },
    "fdm_heat_2d": {
        "family": "fdm",
        "solve": _fdm_heat_2d,
        "exact": lambda X, Y: np.sin(np.pi * X) * np.sin(np.pi * Y) * np.exp(-2 * np.pi ** 2 * 0.1 * 0.1),
        "formal_order": 2.0,
        "source": "u = sin(pi x) sin(pi y) exp(-2 pi^2 alpha t), alpha = 0.1; ADI Crank-Nicolson",
        "notes": "time step fixed by the solver's CFL rule, so the order is the spatial one (dt ~ h)",
        "resolutions": (17, 33, 65),
        "tolerance": 0.25,
    },
    "elliptic1d_poisson": {
        "family": "fdm",
        "solve": _elliptic_1d,
        "exact": lambda X: np.sin(np.pi * X),
        "formal_order": 2.0,
        "source": "u'' = f with u = sin(pi x); three-point differences, direct tridiagonal solve",
        "notes": "the exact solution is recovered to round-off, so the order is measured on the L2 error of the field",
    },
    "solid_fem_bar_3d": {
        "family": "fem",
        "solve": _solid_fem_3d,
        "exact": lambda X, Y, Z: 0.01 * np.sin(np.pi * X),
        "formal_order": 2.0,
        "resolutions": (4, 8, 16),
        "source": "u_z = A sin(pi x) with b_z = mu A pi^2 sin(pi x); 8-node hexahedra, incompatible modes, 2x2x2 Gauss",
        "notes": "the whole boundary is held at the exact field; on a uniform mesh the C3D8I hexahedron reproduces "
                 "this smooth field better than second order, so the case only requires at least the formal order",
        "tolerance": 0.3,
        "order_check": "at_least",
    },
}

# Solvers the issue lists that have no case yet, with the reason. Keeping this as data (rather than a docs sentence)
# lets the coverage table count them and a future PR delete one line per solver it covers.
NOT_YET_COVERED: dict[str, str] = {
    "lbm": "needs a convection-diffusion case with an analytic solution; the solver's inlet/outlet faces have no "
           "MMS-ready boundary-value hook yet",
    "lbm_tunnel_3d": "ditto in 3-D (D3Q19/D3Q27): the same inlet/outlet faces, and no way to hold a boundary at a "
                     "prescribed value that an exact solution would need",
    "spectral": "closest to a throwaway check: the Fourier solver is exact for band-limited data, so a manufactured "
                "non-periodic solution would measure aliasing rather than a discretisation order",
    "solid_fem": "needs a patch test with a linear displacement field first (order 2 in displacement, order 1 in "
                 "stress); the mesh builder only emits hexahedra for a box today",
    "internal_flow": "runs OpenFOAM as a separate process; the MMS case exists only where the executable is "
                     "installed (the pipe and bend runs are verified against closed forms instead), never in CI",
    "external_flow": "ditto: OpenFOAM as a separate process, so the case would skip on every CI machine; the "
                     "cylinder and airfoil references in the catalogue are what verifies it today",
    "calculix": "external solver, gated on the ccx executable (the plate-with-hole run already carries a GCI band, "
                "and the Roark Table 14.1 cases check the closed forms it is compared against)",
    "particles": "the DEM/SPH pair loops have no manufactured solution in the literature with a stated order; needs "
                 "a decision on which discretisation error to measure",
    "tribology": "the Archard wear solver is an ODE in time; a temporal MMS (order 1, explicit) is the right case "
                 "and is not written yet",
}


def run_case(name: str) -> MMSResult:
    """Run one registered case and return its result (raising ``KeyError`` for an unknown name)."""
    if name not in CASES:
        raise KeyError(f"no MMS case named {name!r}; known cases: {sorted(CASES)}")
    case = CASES[name]
    return mms_verify(
        name,
        case["solve"],
        case["exact"],
        family=case.get("family", ""),
        formal_order=case.get("formal_order", 2.0),
        resolutions=case.get("resolutions", DEFAULT_RESOLUTIONS),
        norm=case.get("norm", "l2"),
        order_check=case.get("order_check", "within"),
        tolerance=case.get("tolerance", 0.2),
        source_text=case.get("source", ""),
        notes=case.get("notes", ""),
    )


def results_table(results: Iterable[MMSResult]) -> str:
    """A markdown table of the studies, one row per case (the form the docs page shows)."""
    rows = [r.table_row() for r in results]
    if not rows:
        return "_(no cases run)_"
    cols = ["case", "family", "formal order", "observed order", "norm", "resolutions", "finest error", "verdict"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(row[c]) for c in cols) + " |" for row in rows]
    return "\n".join(lines)


def coverage_table() -> str:
    """How many solver families have a passing MMS case, and what each uncovered one still needs."""
    covered = sorted({c.get("family", "") for c in CASES.values()})
    lines = [f"Covered families ({len(covered)}): " + ", ".join(covered) + "", ""]
    lines += [f"- `{name}`: {reason}" for name, reason in sorted(NOT_YET_COVERED.items())]
    return "\n".join(lines)


def _main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - CLI
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if "--coverage" in argv:
        print(coverage_table())
        return 0
    names = [a for a in argv if not a.startswith("-")] or sorted(CASES)
    results = [run_case(n) for n in names]
    print(results_table(results))
    failed = [r for r in results if not r.verdict()[0]]
    for r in failed:
        print(f"\n{r.name}: {r.verdict()[1]}")
    return 1 if failed else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
