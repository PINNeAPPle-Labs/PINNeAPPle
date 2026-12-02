"""DifferentialEquations.jl behind the shared Julia session (#506): the solver set, and the bridge's accounting.

The whole of the bridge is one Julia module, :data:`JULIA_SOURCE`, loaded once into the session. It takes a
right-hand side in either of two forms:

* a **Python callable** ``f(t, y) -> dy/dt`` -- the same function the SciPy back-ends take. Every evaluation crosses
  the bridge (Julia calls Python, Python returns an array), which is exactly what a bridge costs, and
  :func:`pinneapple_simulation.numerical_solvers.hairer_wanner.benchmark` measures it rather than hides it;
* **Julia source** for ``f(u, p, t)``, evaluated once -- no crossing per step. Sensitivities and the work-precision
  diagrams use this form, because forward-mode dual numbers cannot cross into a Python function that knows nothing
  about them.

What is supported, and what is not (measured on this machine, see :func:`capabilities` for the live answer):

* stiff (``Rodas5P``, ``Rodas4``, ``Rosenbrock23``, ``KenCarp4``, ``QBDF``, ``FBDF``, ``CVODE_BDF`` when Sundials is
  loaded), non-stiff (``Tsit5``, ``Vern7``, ``DP5``), auto-switching (``AutoTsit5(Rosenbrock23())``), implicit for
  DAEs (``IDA``) and the SDE and delay solvers DifferentialEquations brings -- by name, passed to ``alg=``;
* ``sensitivity="forward"``: d(state)/d(parameter) at every output time, by forward-mode AD of the whole solve
  (:class:`ForwardDiff`), which is the differentiable-programming route DifferentialEquations documents. It needs
  the Julia-source RHS and ``params``. **Not** supported yet: ``sensitivity="adjoint"`` (SciMLSensitivity's adjoint
  methods produce gradients of a scalar cost, not the state Jacobian this API returns) and sensitivities of a
  Python callable (the dual numbers cannot cross the bridge). Both raise instead of returning zeros.
"""
from __future__ import annotations

import json
import time
from typing import Any

import numpy as np

from pinneapple_core.errors import NotSupported

from .runtime import JuliaNotAvailable, session

__all__ = [
    "JULIA_SOURCE",
    "JuliaSensitivityUnsupported",
    "available",
    "capabilities",
    "integrate_expression",
    "integrate_python",
    "known_algorithms",
]

PACKAGE = "DifferentialEquations"


class JuliaSensitivityUnsupported(NotSupported):
    """A sensitivity request the bridge cannot serve, with what to do instead (``NotImplementedError``)."""


JULIA_SOURCE = r'''
module PinneappleBridge

import DifferentialEquations as DE
import ForwardDiff
using PythonCall: pyconvert

"""A solver by name, or by Julia expression (`AutoTsit5(Rosenbrock23())`)."""
const _ALGORITHMS = Dict{String,Any}()

function algorithm(name::AbstractString)
    key = String(name)
    isempty(key) && return nothing
    get!(_ALGORITHMS, key) do
        alg = Core.eval(DE, Meta.parse(key))     # the names live in DifferentialEquations' namespace
        alg isa Type ? alg() : alg               # `Rodas5P` is a type: `solve` wants the instance
    end
end

_success(sol) = try
    DE.SciMLBase.successful_retcode(sol)
catch
    occursin("Success", string(sol.retcode))
end

function _nf(stats)
    for k in (:nf, :nf_nl, :nf_nlin)
        if hasproperty(stats, k)
            v = getproperty(stats, k)
            return v isa Tuple ? Int(sum(v)) : Int(v)
        end
    end
    return 0
end

function _naccept(stats)
    hasproperty(stats, :naccept) ? Int(stats.naccept) : 0
end

function _nreject(stats)
    hasproperty(stats, :nreject) ? Int(stats.nreject) : 0
end

function _matrix(sol)
    y = Array(sol)
    return y isa Matrix{Float64} ? y : Matrix{Float64}(y)
end

function _result(sol, alg_name::AbstractString, elapsed::Float64)
    stats = hasproperty(sol, :stats) ? sol.stats : sol.destats      # `destats` was renamed to `stats`
    return Dict{String,Any}(
        "t" => Float64.(collect(sol.t)),
        "y" => _matrix(sol),
        "success" => Bool(_success(sol)),
        "retcode" => string(sol.retcode),
        "message" => string(sol.retcode),
        "nf" => _nf(stats),
        "n_steps" => _naccept(stats),
        "n_rejected" => _nreject(stats),
        "runtime_s" => elapsed,
        "alg" => String(alg_name),
    )
end

_options(reltol, abstol, saveat, maxiters) = begin
    kw = (reltol=Float64(reltol), abstol=Float64(abstol), maxiters=Int(maxiters))
    saveat === nothing ? kw : (; kw..., saveat=Vector{Float64}(saveat))
end

_solve(prob, alg, kw) = alg === nothing ? DE.solve(prob; kw...) : DE.solve(prob, alg; kw...)

"""A right-hand side evaluated from parsed source, callable from already-compiled code.

`Core.eval` defines the function in a newer world than the one the solver was compiled in, so calling it directly
raises a world-age `MethodError`; `invokelatest` is the entry point Julia documents for exactly this.
"""
struct EvaluatedRHS
    f::Any
end

(w::EvaluatedRHS)(u, p, t) = Base.invokelatest(w.f, u, p, t)

"""A Jacobian by finite differences of `f`, for a Poisson-solver's worth of evaluations and no AD.

A right-hand side that lives in Python cannot carry dual numbers across the bridge, so the implicit solvers' default
(`ForwardDiff`) fails on it. This is the same fallback DifferentialEquations documents (`AutoFiniteDiff`) on the
Jacobian itself, written here so it does not depend on which AD package the environment resolved.
"""
function fd_jacobian(u, p, t, f)
    du = f(u, p, t)
    J = similar(du, length(du), length(du))
    for j in eachindex(u)
        h = sqrt(eps(Float64)) * max(1.0, abs(u[j]))
        up = copy(u)
        up[j] += h
        J[:, j] = (f(up, p, t) .- du) ./ h
    end
    return J
end

"""Integrate a Python right-hand side `rhs(t, u)` (`dy/dt` as a sequence of the same length as `u`)."""
function integrate_python(rhs, u0, tspan, alg_name, reltol, abstol, saveat, maxiters)
    f = (u, p, t) -> pyconvert(Vector{Float64}, rhs(t, u))
    fun = DE.SciMLBase.ODEFunction(f; jac=(u, p, t) -> fd_jacobian(u, p, t, f))
    prob = DE.ODEProblem(fun, Vector{Float64}(u0), (Float64(tspan[1]), Float64(tspan[2])))
    alg = algorithm(alg_name)
    kw = _options(reltol, abstol, saveat, maxiters)
    started = time()
    sol = _solve(prob, alg, kw)
    return _result(sol, alg_name, time() - started)
end

"""Integrate a right-hand side given as Julia source for `f(u, p, t)`, optionally with forward sensitivities."""
function integrate_expression(source, u0, tspan, alg_name, reltol, abstol, saveat, maxiters,
                              params, sensitivity_name)
    f = EvaluatedRHS(Core.eval(Main, Meta.parse(String(source))))
    u = Vector{Float64}(u0)
    span = (Float64(tspan[1]), Float64(tspan[2]))
    p = params === nothing ? nothing : Vector{Float64}(params)
    alg = algorithm(alg_name)
    kw = _options(reltol, abstol, saveat, maxiters)

    started = time()
    sol = _solve(DE.ODEProblem(f, u, span, p), alg, kw)
    elapsed = time() - started
    result = _result(sol, alg_name, elapsed)

    if !isempty(sensitivity_name)
        if String(sensitivity_name) != "forward"
            error("unknown sensitivity $(sensitivity_name): the bridge implements \"forward\"")
        end
        p === nothing && error("forward sensitivities need params: they are taken with respect to them")
        # `pv` carries Dual numbers, so the trajectory must stay in their element type: converting to Float64 here
        # is what "Float64(::Dual)" complains about, and `_matrix` converts
        g = pv -> Array(_solve(DE.ODEProblem(f, u, span, pv), alg, kw))
        jac = ForwardDiff.jacobian(pv -> vec(g(pv)), p)        # (n * nt, np)
        n, nt = size(result["y"])
        result["s"] = permutedims(reshape(jac, n, nt, length(p)), (1, 3, 2))   # (n, np, nt)
        result["sensitivity"] = "forward"
    end
    return result
end

end # module
'''

_BRIDGE = None


def _bridge():
    """The loaded ``PinneappleBridge`` module (starts Julia and installs the pinned environment on first use)."""
    global _BRIDGE
    if _BRIDGE is None:
        jl = session(PACKAGE)
        jl.eval(JULIA_SOURCE)
        _BRIDGE = jl.eval("PinneappleBridge")
    return _BRIDGE


def available() -> bool:
    """True when the bridge can run here: ``juliacall`` imports and DifferentialEquations loads from the pin."""
    try:
        _bridge()
        return True
    except (JuliaNotAvailable, Exception):                        # noqa: BLE001 - an availability probe
        return False


def capabilities() -> dict[str, Any]:
    """What this machine's Julia actually offers, read from Julia itself (never assumed).

    ``{"julia", "packages", "algorithms", "sensitivities", "bridge"}``: the Julia version, the versions of the
    pinned packages resolved here, the solver names the catalog below advertised and Julia confirmed, the
    sensitivity modes implemented, and the file `Manifest.toml` that records the install.
    """
    from .runtime import manifest_path

    jl = session(PACKAGE)
    versions = jl.resolved_versions()
    names = sorted(_CATALOG)
    found = [name for name in names if _algorithm_exists(jl, name)]
    return {
        "julia": jl.version,
        "packages": {k: versions[k] for k in ("DifferentialEquations", "ForwardDiff") if k in versions},
        "algorithms": found,
        "sensitivities": ["forward"],
        "bridge": str(manifest_path()),
    }


def _algorithm_exists(jl: Any, name: str) -> bool:
    try:
        jl.eval(f"PinneappleBridge.algorithm({json.dumps(name)})")
        return True
    except Exception:                                             # noqa: BLE001 - the answer is the point
        return False


_CATALOG = {
    "Rodas5P": "Rosenbrock, 5th order, L-stable: the default for stiff problems",
    "Rodas4": "Rosenbrock, 4th order, L-stable",
    "Rosenbrock23": "Rosenbrock, 2nd/3rd order, cheap: also the stiff half of AutoTsit5",
    "KenCarp4": "implicit-explicit, 4th order: stiff and non-stiff terms split",
    "QBDF": "BDF (quasi-constant step), the counterpart of SciPy's BDF",
    "FBDF": "BDF (fully variable step and order)",
    "Tsit5": "explicit Runge-Kutta, 5th order: non-stiff",
    "Vern7": "explicit Runge-Kutta, 7th order: non-stiff, tight tolerances",
    "DP5": "Dormand-Prince, 5th order: the SciPy RK45 counterpart",
    "AutoTsit5(Rosenbrock23())": "auto-switching between the non-stiff and stiff halves",
}


def known_algorithms() -> dict[str, str]:
    """The algorithms this bridge documents, with what each one is for (not a check that they load)."""
    return dict(_CATALOG)


def _prepare(y0, t, t_eval):
    y0 = np.ascontiguousarray(y0, dtype=np.float64)
    if y0.ndim != 1:
        raise ValueError(f"y0 must be a one-dimensional state vector, got shape {y0.shape}")
    t = tuple(float(v) for v in t)
    if len(t) != 2 or t[0] == t[1]:
        raise ValueError(f"t must be (t0, t_end) with t0 != t_end, got {t}")
    t_eval = None if t_eval is None else np.ascontiguousarray(t_eval, dtype=np.float64)
    return y0, t, t_eval


def integrate_python(f, y0, t, alg: str = "Rodas5P", *, rtol: float = 1e-8, atol: float = 1e-10,
                     t_eval=None) -> dict:
    """Integrate ``f(t, y) -> dy/dt`` with DifferentialEquations, the Python callable crossing the bridge each step.

    Returns the same mapping every ``integrate`` backend returns: ``t`` (m,), ``y`` (n, m), ``success``, plus the
    Julia accounting -- ``retcode``, ``nf`` (right-hand side evaluations), ``n_steps``, ``n_rejected``,
    ``runtime_s`` (the solve as Julia timed it, without the crossing back into Python) and ``alg``.
    """
    y0, t, t_eval = _prepare(y0, t, t_eval)
    result = _bridge().integrate_python(f, y0, t, str(alg), float(rtol), float(atol), t_eval, 10 ** 7)
    return _as_canonical(result, backend="julia", alg=alg)


def integrate_expression(source: str, y0, t, alg: str = "Rodas5P", *, rtol: float = 1e-8,
                         atol: float = 1e-10, t_eval=None, params=None,
                         sensitivity: str | None = None) -> dict:
    """Integrate a right-hand side written as Julia source, without crossing the bridge per step.

    ``source`` is Julia source for ``f(u, p, t)``, for example ``"(u, p, t) -> [-p[1] * u[1]]"``. With
    ``sensitivity="forward"`` and ``params``, the result also carries ``s``: the derivative of every state at every
    output time with respect to every parameter, shape ``(n_states, n_params, n_times)``, from forward-mode AD of the
    whole solve.
    """
    y0, t, t_eval = _prepare(y0, t, t_eval)
    if sensitivity not in (None, "forward"):
        raise JuliaSensitivityUnsupported(
            f"sensitivity={sensitivity!r} is not implemented by the Julia bridge (only 'forward' is).",
            fix="pass sensitivity='forward' with params=[...] to get d(state)/d(parameter) at every output time",
        )
    if sensitivity == "forward" and params is None:
        raise JuliaSensitivityUnsupported(
            "forward sensitivities are taken with respect to `params`, which was not given.",
            fix="pass params=[...]: the sensitivities are the derivatives of the states with respect to those values",
        )
    p = None if params is None else np.ascontiguousarray(params, dtype=np.float64)
    result = _bridge().integrate_expression(str(source), y0, t, str(alg), float(rtol), float(atol), t_eval,
                                            10 ** 7, p, "" if sensitivity is None else str(sensitivity))
    out = _as_canonical(result, backend="julia", alg=alg)
    if "s" in out:
        out["s"] = np.ascontiguousarray(np.asarray(out["s"], dtype=np.float64))
    return out


def _as_canonical(result: dict, *, backend: str, alg: str) -> dict:
    """A Julia result dict as the back-end contract's mapping (numpy arrays, plain Python scalars)."""
    out = {
        "t": np.ascontiguousarray(result["t"], dtype=np.float64),
        "y": np.ascontiguousarray(result["y"], dtype=np.float64),
        "success": bool(result["success"]),
        "backend": backend,
        "alg": alg,
        "message": str(result.get("message", result.get("retcode", ""))),
        "retcode": str(result.get("retcode", "")),
        "nf": int(result.get("nf", 0)),
        "n_steps": int(result.get("n_steps", 0)),
        "n_rejected": int(result.get("n_rejected", 0)),
        "runtime_s": float(result.get("runtime_s", float("nan"))),
    }
    if "s" in result:
        out["s"] = result["s"]
        out["sensitivity"] = str(result.get("sensitivity", "forward"))
    return out


def timed(fn, *args, **kwargs) -> tuple[dict, float]:
    """Run a solve and return ``(result, wall seconds)`` as Python measured it, bridge included."""
    started = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - started
