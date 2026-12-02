"""One ODE integration call, several back-ends: ``integrate(f, y0, t, backend=..., alg=...)`` (#506, #501).

The back-ends are chosen by name, not by a separate API each: ``"scipy"`` (the SciPy stiff and non-stiff methods
`pinneapple_simulation.numerical_solvers.stiff_kinetics_ode` wraps) and ``"julia"`` (DifferentialEquations.jl through
the shared Julia session, :mod:`pinneapple_simulation.julia`). #501 adds SUNDIALS and #484 adds the CFD solvers with
:func:`register_backend`, without a second entry point.

Two spellings of the right-hand side, and what each back-end accepts:

* ``f(t, y) -> dy/dt`` -- a Python callable, the same one ``solve_stiff_reaction_network`` takes;
* ``rhs="(u, p, t) -> [...]"`` -- Julia source, Julia back-end only. It is what sensitivities need (dual numbers
  cannot cross into a Python function) and it does not cross the bridge per step.

The result is a mapping with the keys ``solve_stiff_reaction_network`` returns -- ``"t"`` (m,), ``"y"`` (n, m),
``"success"`` -- plus the accounting a benchmark needs: ``backend``, ``alg``, ``nf`` (right-hand side evaluations),
``n_steps``, ``n_rejected``, ``runtime_s`` (the solve as the solver timed it, when it reports it) and ``message``.

    from pinneapple_simulation.numerical_solvers.ode_integrate import integrate

    robertson = lambda t, y: np.array([-0.04 * y[0] + 1e4 * y[1] * y[2],
                                       0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] ** 2,
                                       3e7 * y[1] ** 2])
    scipy_run = integrate(robertson, [1.0, 0.0, 0.0], (0.0, 1e5), backend="scipy", method="stiff")
    julia_run = integrate(robertson, [1.0, 0.0, 0.0], (0.0, 1e5), backend="julia", alg="Rodas5P")
    abs(julia_run["y"][-1] - scipy_run["y"][-1]).max()
"""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pinneapple_core.errors import BadValue, NotSupported, UnknownName

from ..julia import ode as julia_ode
from ..julia.arrays import state_matrix, to_julia

__all__ = [
    "Backend",
    "Integration",
    "METHOD_FAMILIES",
    "backends",
    "get_backend",
    "integrate",
    "register_backend",
    "scipy_backend",
]


# ---------------------------------------------------------------------------------------------- the call
@dataclass(frozen=True)
class Integration:
    """What every back-end receives: the problem, the options, and which spelling of the right-hand side was given.

    ``f`` is the Python callable (``None`` when ``rhs`` was given), ``rhs`` the Julia source (``None`` when ``f``
    was given). ``alg`` is the back-end's own algorithm name after :func:`integrate` resolved ``method`` through this
    back-end's family, so a back-end never has to know the neutral families.
    """

    y0: np.ndarray
    t: tuple[float, float]
    alg: str | None = None
    f: Callable[[float, np.ndarray], Any] | None = None
    rhs: str | None = None
    rtol: float = 1e-8
    atol: float = 1e-10
    t_eval: np.ndarray | None = None
    jac: Callable[[float, np.ndarray], Any] | None = None
    max_step: float | None = None
    clip_negative: bool = False
    params: np.ndarray | None = None
    sensitivity: str | None = None
    options: dict[str, Any] = field(default_factory=dict)


Backend = Callable[[Integration], dict]


# ---------------------------------------------------------------------------------------------- the registry
@dataclass
class _Entry:
    function: Backend
    description: str
    defaults: dict[str, str]


_BACKENDS: dict[str, _Entry] = {}

METHOD_FAMILIES = ("auto", "stiff", "bdf", "nonstiff", "explicit", "lsoda")
"""The neutral method families a caller may pass as ``method=``; a back-end maps each to its own algorithm."""


def register_backend(name: str, function: Backend, *, description: str = "",
                     defaults: dict[str, str] | None = None, replace: bool = False) -> None:
    """Make ``function`` the ``name`` back-end of :func:`integrate`.

    ``function(integration) -> dict`` receives an :class:`Integration` and returns the canonical mapping
    (``"t"``, ``"y"``, ``"success"`` and its own accounting). ``defaults`` maps a method family to this back-end's
    algorithm, which is how ``integrate(..., method="stiff")`` stays backend-neutral. This is the extension point for
    the SUNDIALS back-end (#501) and the CFD solvers (#484).
    """
    key = str(name).lower().strip()
    if key in _BACKENDS and not replace:
        raise ValueError(f"back-end {key!r} is already registered; pass replace=True to take it over")
    _BACKENDS[key] = _Entry(function=function, description=description or (function.__doc__ or "").strip(),
                            defaults=dict(defaults or {}))


def backends() -> dict[str, str]:
    """``{name: what it is}`` for every registered back-end."""
    _ensure_builtin()
    return {name: entry.description.splitlines()[0] for name, entry in sorted(_BACKENDS.items())}


def get_backend(name: str) -> Backend:
    """The back-end called ``name``; :class:`UnknownName` listing the registered ones when there is none."""
    _ensure_builtin()
    key = str(name).lower().strip()
    if key not in _BACKENDS:
        raise UnknownName(f"no ODE back-end named {name!r}",
                          fix=f"use one of {sorted(_BACKENDS)}; a new back-end is register_backend(name, function)")
    return _BACKENDS[key].function


def _resolve_alg(backend: str, method: str | None, alg: str | None) -> str | None:
    """The algorithm this back-end runs: ``alg`` verbatim, else ``method`` through the back-end's own family table."""
    if alg is not None:
        return str(alg)
    if method is None:
        return None
    key = str(method).lower().strip()
    defaults = _BACKENDS[backend].defaults
    if key in defaults:
        return defaults[key]
    if backend == "scipy":
        return str(method)          # SciPy's own method names pass through and it raises on an unknown one
    raise UnknownName(
        f"{method!r} is not a method family the {backend!r} back-end maps",
        fix=f"pass one of {METHOD_FAMILIES} as method=, or the back-end's own algorithm name as alg=",
    )


def _ensure_builtin() -> None:
    if "scipy" not in _BACKENDS:
        register_backend("scipy", scipy_backend, replace=True, description=(
            "SciPy's solve_ivp: Radau and BDF for stiff problems, RK45/DOP853 for non-stiff ones"),
            defaults={"auto": "Radau", "stiff": "Radau", "bdf": "BDF", "nonstiff": "RK45", "explicit": "RK45",
                      "lsoda": "LSODA"})
    if "julia" not in _BACKENDS:
        register_backend("julia", julia_backend, replace=True, description=(
            "DifferentialEquations.jl through the shared Julia session: Rodas5P by default, and the rest by name"),
            defaults={"auto": "Rodas5P", "stiff": "Rodas5P", "bdf": "FBDF", "nonstiff": "Tsit5",
                      "explicit": "Tsit5"})


# ---------------------------------------------------------------------------------------------- the back-ends
def scipy_backend(problem: Integration) -> dict:
    """``scipy.integrate.solve_ivp`` with the method this call resolved; a Python right-hand side only."""
    from scipy.integrate import solve_ivp

    if problem.rhs is not None:
        raise NotSupported(
            "rhs= is Julia source and only the 'julia' back-end evaluates it",
            fix="pass backend='julia' with rhs=..., or write the same function as a Python callable f(t, y)")
    if problem.sensitivity is not None:
        raise NotSupported(
            f"the SciPy back-end does not produce sensitivities (asked for {problem.sensitivity!r})",
            fix="pass backend='julia' with rhs=... (Julia source), params=..., sensitivity='forward'")
    if problem.f is None:
        raise BadValue("integrate needs f (a Python callable f(t, y)) or rhs (Julia source)")

    def rhs(t, y):
        y_eval = np.maximum(y, 0.0) if problem.clip_negative else y
        return np.asarray(problem.f(t, y_eval), dtype=np.float64)

    jac = None
    if problem.jac is not None:
        def jac(t, y):
            y_eval = np.maximum(y, 0.0) if problem.clip_negative else y
            return np.asarray(problem.jac(t, y_eval), dtype=np.float64)

    kwargs: dict[str, Any] = {"method": problem.alg or "Radau", "rtol": float(problem.rtol),
                              "atol": float(problem.atol), "jac": jac}
    kwargs.update(problem.options.pop("solve_ivp", {}) if "solve_ivp" in problem.options else {})
    if problem.max_step is not None:
        kwargs["max_step"] = float(problem.max_step)
    if problem.t_eval is not None:
        kwargs["t_eval"] = np.asarray(problem.t_eval, dtype=np.float64)

    started = time.perf_counter()
    sol = solve_ivp(rhs, problem.t, problem.y0, **kwargs)
    elapsed = time.perf_counter() - started
    return {
        "t": np.ascontiguousarray(sol.t, dtype=np.float64),
        "y": state_matrix(sol.y, n_states=len(problem.y0)),
        "success": bool(sol.success),
        "backend": "scipy",
        "alg": kwargs["method"],
        "message": str(sol.message),
        "retcode": "Success" if sol.success else "Failure",
        "nf": int(getattr(sol, "nfev", 0) or 0),
        "n_steps": max(int(sol.t.size) - 1, 0),
        "n_rejected": 0,
        "runtime_s": elapsed,
    }


def julia_backend(problem: Integration) -> dict:
    """DifferentialEquations.jl: the Python callable per step, or ``rhs`` as Julia source without the crossing."""
    if problem.f is not None and problem.rhs is not None:
        raise BadValue("pass either f (Python callable) or rhs (Julia source) to the julia back-end, not both")
    if problem.jac is not None and problem.rhs is None:
        raise BadValue(
            "a Jacobian cannot cross the Julia bridge for a Python right-hand side",
            fix="write the right-hand side as Julia source (rhs=...) and let DifferentialEquations recompute the "
                "Jacobian in Julia; it does so autodiff by default")
    if problem.max_step is not None:
        raise NotSupported(
            "max_step is a SciPy option; the Julia back-end bounds the output with t_eval instead",
            fix="pass t_eval=... to bound the output times, or backend='scipy' for max_step")
    if problem.rhs is not None:
        return julia_ode.integrate_expression(
            problem.rhs, problem.y0, problem.t, problem.alg or "Rodas5P", rtol=problem.rtol, atol=problem.atol,
            t_eval=problem.t_eval, params=problem.params, sensitivity=problem.sensitivity)
    if problem.sensitivity is not None:
        raise NotSupported(
            "a Python right-hand side cannot carry the dual numbers forward sensitivities need",
            fix="write the same model as Julia source, rhs=\"(u, p, t) -> [...]\", and pass params=[...]")
    return julia_ode.integrate_python(problem.f, problem.y0, problem.t, problem.alg or "Rodas5P",
                                      rtol=problem.rtol, atol=problem.atol, t_eval=problem.t_eval)


# ---------------------------------------------------------------------------------------------- the call
def integrate(
    f: Callable[[float, np.ndarray], Any] | None = None,
    y0: Sequence[float] | None = None,
    t: tuple[float, float] | None = None,
    method: str | None = None,
    *,
    backend: str = "scipy",
    alg: str | None = None,
    rtol: float = 1e-8,
    atol: float = 1e-10,
    t_eval: Sequence[float] | None = None,
    jac: Callable[[float, np.ndarray], Any] | None = None,
    max_step: float | None = None,
    clip_negative: bool = False,
    rhs: str | None = None,
    params: Sequence[float] | None = None,
    sensitivity: str | None = None,
    **options: Any,
) -> dict:
    """Integrate ``dy/dt = f(t, y)``, ``y(t0) = y0``, over ``t = (t0, t_end)`` with the back-end named.

    ``method`` is backend-neutral and is what most callers want: ``"auto"``, ``"stiff"``, ``"bdf"``, ``"nonstiff"``
    or ``"explicit"``, each mapped by the back-end to its own algorithm (SciPy: Radau, BDF, RK45; Julia: Rodas5P,
    FBDF, Tsit5). ``alg`` is the back-end's own name (``"LSODA"``, ``"Rodas5P"``) and wins over ``method``.

    ``clip_negative`` clips the state to >= 0 before every right-hand-side evaluation, the convention
    ``solve_stiff_reaction_network`` defaults to for concentrations; here it is off, because it changes the right-hand
    side for any state that is legitimately negative.

    ``rhs`` is the right-hand side written as Julia source (``"(u, p, t) -> [...]"``), Julia back-end only; with
    ``params`` and ``sensitivity="forward"`` the result also carries ``"s"``, d(state)/d(parameter), shape
    ``(n_states, n_params, n_times)``.

    Returns the mapping ``{"t", "y", "success"}`` of ``solve_stiff_reaction_network`` plus the accounting
    (``backend``, ``alg``, ``nf``, ``n_steps``, ``n_rejected``, ``runtime_s``, ``message``). A solve that fails does
    **not** raise: ``success`` is False and ``message`` says why, so a benchmark can record the failure -- check it.
    """
    _ensure_builtin()
    key = str(backend).lower().strip()
    function = get_backend(key)
    if y0 is None or t is None:
        raise BadValue("integrate needs y0 and t=(t0, t_end)",
                       fix="integrate(f, y0, (t0, t_end), backend=...)")
    if f is None and rhs is None:
        raise BadValue("integrate needs a right-hand side",
                       fix="pass f (a Python callable f(t, y)) or rhs (Julia source, backend='julia')")
    y0_array = to_julia(y0)
    if y0_array.ndim != 1:
        raise BadValue(f"y0 must be one-dimensional, got shape {y0_array.shape}")
    span = (float(t[0]), float(t[1]))
    if span[0] == span[1]:
        raise BadValue(f"t must span a non-zero interval, got {span}")
    problem = Integration(
        y0=y0_array, t=span, alg=_resolve_alg(key, method, alg), f=f, rhs=rhs,
        rtol=float(rtol), atol=float(atol),
        t_eval=None if t_eval is None else to_julia(t_eval), jac=jac, max_step=max_step,
        clip_negative=bool(clip_negative),
        params=None if params is None else to_julia(params), sensitivity=sensitivity, options=dict(options))
    return function(problem)
