"""Native XLB JAX D2Q9 periodic channel benchmark in lattice units.

The periodic x axis and halfway no-slip y walls are explicit, not inferred
from geometric corners. A steady planar Poiseuille analytical reference is
evaluated independently. This is not a general industrial CFD solver.
"""

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from threading import RLock

import numpy as np

from .jax_scientific import JAXGridResult

VERSIONS = {"xlb": "0.3.2", "jax": "0.12.2", "warp-lang": "1.20.1"}
_LOCK = RLock()


def native_channel(*, nx=16, ny=16, viscosity=0.1, peak_speed=0.025, steps=None):
    """Run native XLB BGK/EDM solver, periodic x, no-slip y, low Mach.

    All quantities are nondimensional lattice units. XLB's returned velocity is
    a post-force macroscopic moment, so both raw and half-impulse-corrected
    comparisons are reported, with no choice of metric after seeing the result.
    """
    for value, name in ((nx, "nx"), (ny, "ny")):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or not 8 <= value <= 64
        ):
            raise ValueError(f"{name} must be an integer in [8,64]")
    if (
        not np.isfinite([viscosity, peak_speed]).all()
        or not 0.05 <= viscosity <= 0.2
        or not 0 < peak_speed <= 0.05
    ):
        raise ValueError("validated viscosity [.05,.2], peak lattice speed (0,.05]")
    if steps is None:
        steps = int(np.ceil(6 * ny**2 / viscosity))
    if (
        isinstance(steps, bool)
        or not isinstance(steps, (int, np.integer))
        or not 1 <= steps <= 600000
    ):
        raise ValueError("steps must be an integer in [1,600000]")
    for name, expected in VERSIONS.items():
        try:
            actual = version(name)
        except PackageNotFoundError as exc:
            raise ImportError(f"Install optional {name}=={expected}") from exc
        if actual != expected:
            raise RuntimeError(
                f"Unvalidated version {name}=={actual}; expected {expected}"
            )
    jax = import_module("jax")
    import jax.numpy as jnp

    with _LOCK:
        old_x64 = jax.config.jax_enable_x64
        jax.config.update("jax_enable_x64", True)
        try:
            xlb = import_module("xlb")
            from xlb.grid import grid_factory
            from xlb.operator.boundary_condition import HalfwayBounceBackBC
            from xlb.operator.stepper import IncompressibleNavierStokesStepper
            from xlb.velocity_set import D2Q9

            keys = (
                "velocity_set",
                "default_backend",
                "default_precision_policy",
                "enable_backward",
            )
            defaults = {k: getattr(xlb.DefaultConfig, k) for k in keys}
            try:
                backend = xlb.ComputeBackend.JAX
                precision = xlb.PrecisionPolicy.FP64FP64
                v = D2Q9(precision, backend)
                xlb.init(v, backend, precision)
                grid = grid_factory((nx, ny))
                # Use native boundary operator with explicitly marked missing
                # populations. In particular no missing x neighbors at corners.
                wall = HalfwayBounceBackBC(indices=[[], []])
                a = 8 * viscosity * peak_speed / ny**2
                stepper = IncompressibleNavierStokesStepper(
                    grid, [wall], collision_type="BGK", force_vector=np.array([a, 0.0])
                )
                initial = stepper.equilibrium(
                    jnp.ones((1, nx, ny)), jnp.zeros((2, nx, ny))
                )
                masks = (
                    jnp.zeros((1, nx, ny), dtype=jnp.int32)
                    .at[:, :, 0]
                    .set(wall.id)
                    .at[:, :, -1]
                    .set(wall.id)
                )
                missing = jnp.zeros((9, nx, ny), dtype=bool)
                missing = missing.at[:, :, 0].set(
                    jnp.broadcast_to((v.c[1] > 0)[:, None], (9, nx))
                )
                missing = missing.at[:, :, -1].set(
                    jnp.broadcast_to((v.c[1] < 0)[:, None], (9, nx))
                )
                omega = 1 / (3 * viscosity + 0.5)

                def advance(f, i):
                    _, next_f = stepper(f, f, masks, missing, omega, i)
                    return next_f, None

                final, _ = jax.lax.scan(advance, initial, jnp.arange(steps))
                rho, u = stepper.macroscopic(final)
                rho, u = np.asarray(rho), np.asarray(u)
                populations = np.asarray(final)
            finally:
                for k, value in defaults.items():
                    setattr(xlb.DefaultConfig, k, value)
        finally:
            jax.config.update("jax_enable_x64", old_x64)
    if (
        rho.shape != (1, nx, ny)
        or u.shape != (2, nx, ny)
        or not all(np.isfinite(v).all() for v in (rho, u, populations))
    ):
        raise RuntimeError("Invalid XLB native result")
    if np.min(rho) <= 0 or np.min(populations) <= 0:
        raise RuntimeError("Non-positive density or distribution populations")
    x = np.arange(nx) + 0.5
    y = np.arange(ny) + 0.5
    ref = np.broadcast_to(a * y * (ny - y) / (2 * viscosity), (nx, ny))
    centered = u[0] - 0.5 * a
    diagnostic = dict(
        steps=int(steps),
        omega=omega,
        acceleration=a,
        raw_relative_l2=float(np.linalg.norm(u[0] - ref) / np.linalg.norm(ref)),
        centered_relative_l2=float(
            np.linalg.norm(centered - ref) / np.linalg.norm(ref)
        ),
        transverse_velocity_max=float(np.max(np.abs(u[1]))),
        density_mass_drift=float(abs(rho.mean() - 1.0)),
        streamwise_nonuniformity=float(np.max(np.ptp(u[0], axis=0))),
        mach_max=float(np.max(np.linalg.norm(u, axis=0)) * np.sqrt(3.0)),
        scope="steady analytical channel benchmark, not experimental validation",
    )
    return JAXGridResult(
        fields={
            "density": rho[0],
            "velocity_x_post_force": u[0],
            "velocity_x_centered": centered,
            "velocity_y": u[1],
            "reference_velocity_x": ref,
        },
        coords={"x_lattice": x, "y_lattice": y},
        diagnostics=diagnostic,
        backend="XLB JAX D2Q9",
        backend_version=VERSIONS["xlb"],
        equation="isothermal BGK LBM exact difference force",
        boundary="periodic x / halfway bounce-back no-slip y",
        units={
            name: "1"
            for name in (
                "density",
                "velocity_x_post_force",
                "velocity_x_centered",
                "velocity_y",
                "reference_velocity_x",
            )
        },
    )
