"""Optional native JAX numerical solver adapters (Diffrax and Optimistix).

These are generic mathematical solver interfaces, not an Arena one-off
runner, a trained model, or a substitute backend. Native Solution PyTrees
are returned unchanged so caller transformations can retain differentiation.
No global JAX precision/device setting is changed. Artifact export is an
explicit host-side, fail-closed boundary outside jit/grad/vmap.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

__all__ = [
    "ODEConfig",
    "RootConfig",
    "LeastSquaresConfig",
    "solve_ode",
    "solve_root",
    "solve_least_squares",
    "export_ode",
    "export_nonlinear",
]


def _positive(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive finite static number")


def _steps(n):
    if type(n) is not int or n < 1:
        raise ValueError("max_steps must be a positive static integer")


def _diffrax():
    try:
        import diffrax
        import equinox
        import jax
        import jax.numpy as jnp
    except ImportError as exc:
        raise ImportError(
            "Native Diffrax adapter requires optional JAX, Diffrax and Equinox "
            "packages; see compute_backends/jax_solvers.md for tested pins."
        ) from exc
    return diffrax, equinox, jax, jnp


def _optimistix():
    try:
        import jax
        import optimistix
    except ImportError as exc:
        raise ImportError(
            "Native Optimistix adapter requires optional JAX and Optimistix "
            "packages; see compute_backends/jax_solvers.md for tested pins."
        ) from exc
    return optimistix, jax


@dataclass(frozen=True)
class ODEConfig:
    """Static adaptive ODE options. All methods are actual native solvers."""

    method: str = "tsit5"
    rtol: float = 1e-7
    atol: float = 1e-9
    dt0: float | None = None
    max_steps: int = 4096
    adjoint: str = "checkpoint"
    dense: bool = False

    def __post_init__(self):
        if self.method not in ("tsit5", "dopri5", "dopri8", "kvaerno5"):
            raise ValueError("Unknown Diffrax ODE method")
        if self.adjoint not in ("checkpoint", "forward", "direct"):
            raise ValueError("Unknown Diffrax adjoint")
        for name in ("rtol", "atol"):
            _positive(getattr(self, name), name)
        if self.dt0 is not None:
            _positive(self.dt0, "dt0")
        _steps(self.max_steps)
        if type(self.dense) is not bool:
            raise ValueError("dense must be a static bool")


def solve_ode(
    rhs: Callable,
    y0: Any,
    args: Any = None,
    *,
    t0: Any,
    t1: Any,
    save_times: Any,
    config: ODEConfig = ODEConfig(),
    throw: bool = True,
):
    """Solve a forward-time IVP with `rhs(t, y, args)` and explicit save times.

    `y0`/args may be PyTrees of numeric leaves; the RHS returns the same
    state tree. No value-dependent Python conversion of traced inputs.
    Returns the native Diffrax Solution, including its status, statistics
    and optional dense interpolator. Non-success raises by default; pass
    `throw=False` only to explicitly inspect native failure. Static config
    should be closed over when using `jax.jit`. Checkpoint adjoint is for
    reverse mode; forward/direct are explicit alternatives.
    """
    if not isinstance(config, ODEConfig) or type(throw) is not bool:
        raise TypeError("config must be ODEConfig and throw a static bool")
    d, eqx, _, jnp = _diffrax()
    ts = jnp.asarray(save_times)
    start, end = jnp.asarray(t0), jnp.asarray(t1)
    if ts.ndim != 1 or ts.size == 0 or start.ndim != 0 or end.ndim != 0:
        raise ValueError("save_times must be a nonempty vector; t0 and t1 scalars")
    for a in (ts, start, end):
        if not (jnp.issubdtype(a.dtype, jnp.floating) or jnp.issubdtype(a.dtype, jnp.integer)):
            raise ValueError("Integration times must be real numeric")
    # JIT-compatible bounds/order check, without host tracer conversion.
    ts = eqx.error_if(
        ts,
        (~jnp.isfinite(start))
        | (~jnp.isfinite(end))
        | (end <= start)
        | jnp.any(~jnp.isfinite(ts))
        | jnp.any(jnp.diff(ts) <= 0)
        | (ts[0] < start)
        | (ts[-1] > end),
        "Forward IVP requires finite t0<t1 and strictly increasing save times inside interval",
    )
    solver = {"tsit5": d.Tsit5, "dopri5": d.Dopri5, "dopri8": d.Dopri8, "kvaerno5": d.Kvaerno5}[
        config.method
    ]()
    adjoint = {
        "checkpoint": d.RecursiveCheckpointAdjoint,
        "forward": d.ForwardMode,
        "direct": d.DirectAdjoint,
    }[config.adjoint]()
    return d.diffeqsolve(
        d.ODETerm(rhs),
        solver,
        t0=start,
        t1=end,
        dt0=config.dt0,
        y0=y0,
        args=args,
        saveat=d.SaveAt(ts=ts, dense=config.dense),
        stepsize_controller=d.PIDController(rtol=config.rtol, atol=config.atol),
        adjoint=adjoint,
        max_steps=config.max_steps,
        throw=throw,
    )


@dataclass(frozen=True)
class RootConfig:
    """Static options for the native nonlinear root solver."""

    method: str = "newton"
    rtol: float = 1e-8
    atol: float = 1e-10
    max_steps: int = 128

    def __post_init__(self):
        if self.method not in ("newton", "chord"):
            raise ValueError("Unknown Optimistix root method")
        _positive(self.rtol, "rtol")
        _positive(self.atol, "atol")
        _steps(self.max_steps)


@dataclass(frozen=True)
class LeastSquaresConfig:
    """Static options for native nonlinear least squares."""

    method: str = "levenberg_marquardt"
    rtol: float = 1e-8
    atol: float = 1e-10
    max_steps: int = 128

    def __post_init__(self):
        if self.method not in ("levenberg_marquardt", "gauss_newton"):
            raise ValueError("Unknown Optimistix least-squares method")
        _positive(self.rtol, "rtol")
        _positive(self.atol, "atol")
        _steps(self.max_steps)


def solve_root(
    residual: Callable,
    y0: Any,
    args: Any = None,
    *,
    config: RootConfig = RootConfig(),
    throw: bool = True,
):
    """Native root/equilibrium of `residual(y, args)=0`, matching state tree.

    Uses Optimistix's implicit adjoint. The returned native Solution contains
    value, status and statistics. A successful native termination is not a
    proof of uniqueness, a small residual or global convergence. Evaluate
    the residual independently for the problem's numerical acceptance.
    """
    if not isinstance(config, RootConfig) or type(throw) is not bool:
        raise TypeError("config must be RootConfig and throw a static bool")
    o, _ = _optimistix()
    solver = {"newton": o.Newton, "chord": o.Chord}[config.method](
        rtol=config.rtol, atol=config.atol
    )
    return o.root_find(
        residual,
        solver,
        y0,
        args=args,
        max_steps=config.max_steps,
        adjoint=o.ImplicitAdjoint(),
        throw=throw,
    )


def solve_least_squares(
    residual: Callable,
    y0: Any,
    args: Any = None,
    *,
    config: LeastSquaresConfig = LeastSquaresConfig(),
    throw: bool = True,
):
    """Native nonlinear least squares of `residual(y, args)` (numeric PyTree).

    Uses Optimistix's implicit adjoint. Unlike root finding, nonzero optimal
    residuals are legitimate. Return native Solution, no fabricated fit,
    convergence or parameter confidence interval.
    """
    if not isinstance(config, LeastSquaresConfig) or type(throw) is not bool:
        raise TypeError("config must be LeastSquaresConfig and throw a static bool")
    o, _ = _optimistix()
    solver = {"levenberg_marquardt": o.LevenbergMarquardt, "gauss_newton": o.GaussNewton}[
        config.method
    ](rtol=config.rtol, atol=config.atol)
    return o.least_squares(
        residual,
        solver,
        y0,
        args=args,
        max_steps=config.max_steps,
        adjoint=o.ImplicitAdjoint(),
        throw=throw,
    )


def _package_versions():
    """Report actual installed library versions, not a guessed solver label."""
    versions = {}
    for name in ("jax", "jaxlib", "diffrax", "optimistix", "equinox", "lineax"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def _host_success(solution, successful):
    import numpy as np

    status = np.asarray(solution.result == successful)
    if status.shape != ():
        raise ValueError("Export one unbatched native solution at a time")
    if not bool(status):
        raise ValueError(f"Refusing to export unsuccessful native solution: {solution.result}")


def _tree_arrays(tree, prefix, jax, arrays, *, length=None):
    import numpy as np

    leaves, _ = jax.tree_util.tree_flatten_with_path(tree)
    result = []
    if not leaves:
        raise ValueError("Expected a nonempty numeric PyTree")
    for i, (path, leaf) in enumerate(leaves):
        value = np.asarray(jax.device_get(leaf))
        if value.dtype.kind not in "biufc" or not np.isfinite(value).all():
            raise ValueError("Cannot export nonfinite or nonnumeric PyTree leaf")
        if length is not None and (value.ndim < 1 or len(value) != length):
            raise ValueError("ODE state leaf does not match saved time axis")
        key = f"{prefix}_{i:04d}"
        arrays[key] = value
        result.append(
            {
                "key": key,
                "path": jax.tree_util.keystr(path),
                "shape": list(value.shape),
                "dtype": str(value.dtype),
            }
        )
    return result


def _host_stats(solution, jax):
    import numpy as np

    result = {}
    for key, val in solution.stats.items():
        if val is None:
            result[key] = None
            continue
        a = np.asarray(jax.device_get(val))
        if a.dtype.kind in "biuf" and np.isfinite(a).all():
            result[key] = a.item() if a.shape == () else a.tolist()
    return result


def _write_artifacts(path, arrays, info):
    import numpy as np

    p = Path(path)
    if p.suffix != ".npz":
        raise ValueError("Artifact path must end in .npz")
    sidecar = p.with_suffix(".json")
    if p.exists() or sidecar.exists():
        raise FileExistsError("Refusing to overwrite existing solver evidence")
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("xb") as f:
        np.savez_compressed(f, **arrays)
    info["npz_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    with sidecar.open("x", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    return p, sidecar


def export_ode(solution, path, *, config: ODEConfig | None = None):
    """Export successful eager native saved states into numeric NPZ + JSON.

    Tree path/shape/dtype and actual native statistics are recorded; supplied
    config is a caller declaration, not inferred from a native solution.
    The schema is inspection/export only, not pickled executable PyTrees or
    a serialized dense interpolator. Failure or NaN is rejected.
    """
    import numpy as np

    if config is not None and not isinstance(config, ODEConfig):
        raise TypeError("config must be ODEConfig")
    d, _, jax, _ = _diffrax()
    _host_success(solution, d.RESULTS.successful)
    ts = np.asarray(jax.device_get(solution.ts))
    if ts.ndim != 1 or not len(ts) or not np.isfinite(ts).all() or np.any(np.diff(ts) <= 0):
        raise ValueError("Native saved time vector is invalid")
    arrays = {"t": ts}
    leaves = _tree_arrays(solution.ys, "state", jax, arrays, length=len(ts))
    return _write_artifacts(
        path,
        arrays,
        {
            "schema": "pinneapple.jax_native_solver/1",
            "backend": "diffrax",
            "kind": "ode",
            "native_status": "successful",
            "versions": _package_versions(),
            "caller_declared_config": asdict(config) if config is not None else None,
            "statistics": _host_stats(solution, jax),
            "state_leaves": leaves,
            "time": {"key": "t", "dtype": str(ts.dtype), "shape": list(ts.shape)},
        },
    )


def export_nonlinear(solution, path, *, kind: str, config=None, residual=None):
    """Export successful eager Optimistix value and optional actual residual.

    Kind/config are caller declarations; optional residual is independently
    evaluated by the caller. Native success does not certify the residual,
    uniqueness, identifiability, uncertainty or physical validity.
    """
    if kind not in ("root", "least_squares"):
        raise ValueError("kind must be root or least_squares")
    expected = RootConfig if kind == "root" else LeastSquaresConfig
    if config is not None and not isinstance(config, expected):
        raise TypeError("config must match declared nonlinear kind")
    o, jax = _optimistix()
    _host_success(solution, o.RESULTS.successful)
    arrays = {}
    leaves = _tree_arrays(solution.value, "value", jax, arrays)
    residual_leaves = None if residual is None else _tree_arrays(residual, "residual", jax, arrays)
    return _write_artifacts(
        path,
        arrays,
        {
            "schema": "pinneapple.jax_native_solver/1",
            "backend": "optimistix",
            "kind": kind,
            "native_status": "successful",
            "versions": _package_versions(),
            "caller_declared_config": asdict(config) if config is not None else None,
            "statistics": _host_stats(solution, jax),
            "value_leaves": leaves,
            "caller_evaluated_residual_leaves": residual_leaves,
        },
    )
