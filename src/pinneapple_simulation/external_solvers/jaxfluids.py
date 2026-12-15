"""JAX-Fluids: a compressible case written from PINNeAPPle values, the run read back, and the gradient through it.

What this module is
-------------------
`JAX-Fluids <https://github.com/tumaer/JAXFLUIDS>`_ (Bezgin et al., *JAX-FLUIDS: A fully-differentiable
high-order solver for compressible two-phase flow*, Computer Physics Communications 285, 2023) is a
finite-volume solver for the compressible Euler and Navier-Stokes equations in JAX, with WENO reconstruction,
HLLC/Godunov fluxes and a level-set two-phase model. Two things make it worth a bridge: it runs the compressible
cases this house does not have in a differentiable code, and, because the whole integration is JAX, a scalar
functional of the solution can be differentiated with respect to the initial condition.

The module does four things and nothing else:

* :func:`case_setup` and :func:`numerical_setup` build the two dictionaries JAX-Fluids wants, **from the numbers**
  -- the cell count and extent of the domain, the left and right states of a 1-D Riemann problem, the end time, the
  CFL, and the gas as an ideal gas with a single adiabatic index. No case file is copied from the upstream
  repository: the schema was read off its ``sod.json``, the values are ours.
* :func:`run_case` runs one case through ``InputManager`` / ``InitializationManager`` / ``SimulationManager`` and
  :func:`latest_solution` / :func:`read_solution` read the newest ``data_<t>.h5`` back into arrays.
* :func:`results` hands the newest frame over as :class:`~pinneapple_simulation.external_solvers.contract.SolverResults`,
  the neutral schema every external solver in this library answers in, so the frame can be compared with an
  OpenFOAM or a SU2 answer and converted to a ``PhysicalSample`` with ``.to_upd()``.
* :func:`forward_and_grad` advances a parameterised initial condition for a fixed number of steps with
  ``SimulationManager._feed_forward`` and returns the trajectory, a scalar functional of it, and the exact gradient
  of that functional with respect to the parameters.

The GPL-3.0 boundary, and why calling it is safe
------------------------------------------------
JAX-Fluids is distributed under GPL-3.0 and **is not on PyPI** (``pip install jaxfluids`` downloads nothing: the
name is not there), so it is installed from its git repository:

    pip install "git+https://github.com/tumaer/JAXFLUIDS.git"        # or pip install "pinneapple[jaxfluids]"

Nothing from that repository is copied, ported or paraphrased here. This module imports the installed package at
call time (never at import time), hands it two dictionaries of numbers, and reads the HDF5 it writes; the GPL code
stays in its own distribution, is not linked into this library and is not redistributed with it, which is what keeps
an Apache-2.0 project able to offer an optional adapter to a GPL-3.0 program. The exact Riemann solution the Sod
acceptance test is judged against is this repository's own
(:func:`pinneapple_physics.pde_environment.presets.astrophysics.sod_exact_solution`, Toro's construction), not
JAX-Fluids'. Installing the extra is therefore an explicit opt-in GPL-3.0 install, and the base install never touches
it. See ``docs/guides/jaxfluids.md``.

What is measured
----------------
Measured on 2026-12-11 on this machine (CPU, no GPU), ``jaxfluids`` 0.2.1 from git master ``b9774a1`` with
``jax`` 0.10.2. The Sod shock tube to ``t = 0.2`` costs 2.4 s to 2.9 s of wall clock per resolution from 100 to 400
cells, and 4.0 s for the first, which pays for the import and the trace. The L1 error against the exact solution
falls from 7.192e-3 at 50 cells to 3.972e-3, 2.040e-3 and 1.038e-3 at 100, 200 and 400 cells -- observed order
0.86, 0.96 and 0.97, first order as it must be in a norm taken over a discontinuity, whatever the order of the
scheme. The gradient of a smooth functional with respect to the six initial-condition parameters agrees with a
central finite difference to 1.9e-8 after one step and to 2.9e-3 after 200: the reverse pass drifts and the forward
pass does not, see :func:`forward_and_grad`. ``benchmarks/jaxfluids/RESULTS.md`` holds the tables and the commands
that regenerate them.

What it does not cover
----------------------
Single-phase compressible flow in one dimension, run and read; two-phase flow (the level-set and diffuse-interface
models JAX-Fluids also has) is **not** bridged here, nor is viscous flow, 3-D geometry, or the machine-learning
callbacks. The bridge is not registered in :mod:`pinneapple_simulation.external_solvers.contract` yet -- that file is
owned by another change in flight, and registering the class is the follow-up that makes this solver reachable
through ``get_solver("jaxfluids")``.

References
----------
Bezgin, D. A., Buhendwa, A. B., & Adams, N. A. (2023). JAX-FLUIDS: A fully-differentiable high-order
computational fluid dynamics solver for compressible two-phase flows. *Computer Physics Communications*, 282, 108527.

Toro, E. F. (2009). *Riemann Solvers and Numerical Methods for Fluid Dynamics*, 3rd ed. Springer, ch. 4.
"""
from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "GIT_URL", "INSTALL_HINT", "LICENCE", "PINNED_VERSION", "PARAMETERS",
    "RiemannProblem", "Sod",
    "available", "version", "case_setup", "numerical_setup", "write_case",
    "run_case", "JaxFluidsRun", "latest_solution", "read_solution", "results",
    "compare_to_exact", "l1_error",
    "initial_condition", "feed_forward", "FeedForwardResult", "forward_and_grad", "GradientResult",
    "forward_and_tangent", "finite_difference",
]

#: Where the optional dependency comes from. It is not on PyPI, so the extra points at the git repository.
GIT_URL = "git+https://github.com/tumaer/JAXFLUIDS.git"

#: The one command that installs the backend, quoted verbatim in the error the bridge raises when it is missing.
INSTALL_HINT = f'pip install "{GIT_URL}"    # or: pip install "pinneapple[jaxfluids]"'

#: The licence of the optional package. Named because the boundary it draws is the reason this module only calls it.
LICENCE = "GPL-3.0"

#: The version the reader, the case schema and the ``_feed_forward`` signature were measured against, and the commit.
PINNED_VERSION = "0.2.1"
PINNED_COMMIT = "b9774a1"

#: The order of the parameters :func:`initial_condition` takes: the two states of the 1-D Riemann problem, as
#: ``(density, velocity, pressure)`` on each side, flattened.
PARAMETERS = ("density_left", "density_right", "velocity_left", "velocity_right",
              "pressure_left", "pressure_right")

_SOLUTION = re.compile(r"data_(?P<t>[0-9]+\.[0-9]+)\.h5$")


# --------------------------------------------------------------------------- the optional dependency
def available() -> bool:
    """Whether ``jaxfluids`` can be imported by this interpreter. Never raises.

    The check happens once per call and imports nothing at module import time, so the base library works on a machine
    that has never heard of JAX-Fluids. :func:`version` answers the follow-up question without running a case.
    """
    try:
        import jaxfluids  # noqa: F401
    except Exception:                                  # ImportError, or a broken install raising on import
        return False
    return True


def version() -> str | None:
    """The installed ``jaxfluids`` version, or ``None`` when it is not installed. Never raises."""
    try:
        import jaxfluids
    except Exception:
        return None
    found = getattr(jaxfluids, "__version__", None)
    if found:
        return str(found)
    try:
        from importlib.metadata import version as _dist_version

        return _dist_version("jaxfluids")
    except Exception:                                  # pragma: no cover - metadata missing on a source install
        return None


def _require_jaxfluids() -> Any:
    """The imported module, or an ``ImportError`` that names the install command (it is not a PyPI name)."""
    try:
        import jaxfluids
    except Exception as exc:                           # pragma: no cover - exercised by the skip path
        raise ImportError(f"the JAX-Fluids bridge needs the optional {LICENCE} package jaxfluids, which is not on "
                          f"PyPI: {INSTALL_HINT}") from exc
    return jaxfluids


def _configure_precision() -> None:
    """Double precision, set before JAX builds the case (in float32 the Sod plateau is 7 digits, not 15).

    Called by every entry point that hands numbers to JAX-Fluids rather than left to the caller: a finite difference
    of a gradient taken in float32 would be measuring the rounding, not the derivative.
    """
    import jax

    jax.config.update("jax_enable_x64", True)


# --------------------------------------------------------------------------- the case, from the numbers
@dataclass(frozen=True)
class RiemannProblem:
    """A 1-D Riemann problem: two constant states ``(density, velocity, pressure)`` and the gas between them.

    The same object feeds the case writer and the differentiable path, so the run whose answer is compared with the
    exact solution and the run whose gradient is measured describe the same physical problem.
    """

    left: tuple[float, float, float] = (1.0, 0.0, 1.0)
    right: tuple[float, float, float] = (0.125, 0.0, 0.1)
    interface: float = 0.5
    gamma: float = 1.4
    gas_constant: float = 1.0
    end_time: float = 0.2

    def __post_init__(self) -> None:
        for name, state in (("left", self.left), ("right", self.right)):
            if len(state) != 3:
                raise ValueError(f"{name} must be (density, velocity, pressure), got {state!r}")
            rho, _, p = state
            if rho <= 0.0:
                raise ValueError(f"the {name} density must be positive, got {rho}")
            if p <= 0.0:
                raise ValueError(f"the {name} pressure must be positive, got {p}")
        if self.gamma <= 1.0:
            raise ValueError(f"an ideal gas needs gamma > 1, got {self.gamma}")
        if self.gas_constant <= 0.0:
            raise ValueError(f"the specific gas constant must be positive, got {self.gas_constant}")
        if self.end_time <= 0.0:
            raise ValueError(f"the end time must be positive, got {self.end_time}")

    @property
    def parameters(self) -> tuple[float, ...]:
        """The six numbers in :data:`PARAMETERS` order -- what :func:`initial_condition` consumes."""
        rho_l, u_l, p_l = self.left
        rho_r, u_r, p_r = self.right
        return (rho_l, rho_r, u_l, u_r, p_l, p_r)

    def with_parameters(self, values: Any) -> RiemannProblem:
        """A copy whose states are read off a parameter vector (what the gradient is taken with respect to)."""
        rho_l, rho_r, u_l, u_r, p_l, p_r = (float(v) for v in values)
        return RiemannProblem(left=(rho_l, u_l, p_l), right=(rho_r, u_r, p_r), interface=self.interface,
                              gamma=self.gamma, gas_constant=self.gas_constant, end_time=self.end_time)


#: The Sod shock tube of Sod (1978), whose exact solution is a rarefaction, a contact and a shock: the case the
#: acceptance measurement uses. The numbers are the ones every compressible code is published against.
Sod = RiemannProblem()


def _initial_condition_expression(left: float, right: float, interface: float) -> str:
    """The one-line expression JAX-Fluids evaluates for a piecewise-constant field.

    The stair is written with ``x <= interface`` on the left, matching :func:`initial_condition` to the bit, so the
    case file and the differentiable path start from the same vector when both are used on the same problem.
    """
    return f"lambda x: {left!r}*(x <= {interface!r}) + {right!r}*(x > {interface!r})"


def case_setup(problem: RiemannProblem = Sod, *, cells: int = 200, x_range: tuple[float, float] = (0.0, 1.0),
               case_name: str | None = None, save_path: str = ".", save_dt: float = 0.01,
               boundary: str = "ZEROGRADIENT") -> dict[str, Any]:
    """The ``case_setup`` dictionary of a 1-D Riemann problem, from the physical values.

    ``cells`` and ``x_range`` are the domain in the direction of the flow; the other two directions are one cell and
    ``INACTIVE``, which is how the 1-D solvers of JAX-Fluids are driven. ``save_dt`` is the interval between the
    ``data_<t>.h5`` frames it writes, not the integrator step: the step size follows the CFL number of the numerical
    setup.
    """
    if cells < 2:
        raise ValueError(f"a Riemann problem needs at least two cells, got {cells}")
    lo, hi = (float(v) for v in x_range)
    if not hi > lo:
        raise ValueError(f"the domain range must increase, got {x_range!r}")
    if not lo <= problem.interface <= hi:
        raise ValueError(f"the interface {problem.interface} is outside the domain {x_range!r}")
    if save_dt <= 0.0:
        raise ValueError(f"save_dt must be positive, got {save_dt}")
    rho_l, u_l, p_l = problem.left
    rho_r, u_r, p_r = problem.right
    name = case_name if case_name is not None else ("sod" if problem == Sod else "riemann")
    return {
        "general": {
            "case_name": name,
            "save_path": str(save_path),
            "end_time": float(problem.end_time),
            "save_dt": float(save_dt),
        },
        "domain": {
            "x": {"cells": int(cells), "range": [lo, hi]},
            "y": {"cells": 1, "range": [0.0, 1.0]},
            "z": {"cells": 1, "range": [0.0, 1.0]},
        },
        "boundary_conditions": {
            "east": {"type": str(boundary)},
            "west": {"type": str(boundary)},
            "north": {"type": "INACTIVE"},
            "south": {"type": "INACTIVE"},
            "top": {"type": "INACTIVE"},
            "bottom": {"type": "INACTIVE"},
        },
        "initial_condition": {
            "rho": _initial_condition_expression(rho_l, rho_r, problem.interface),
            "u": _initial_condition_expression(u_l, u_r, problem.interface),
            "v": 0.0,
            "w": 0.0,
            "p": _initial_condition_expression(p_l, p_r, problem.interface),
        },
        "material_properties": {
            "equation_of_state": {
                "model": "IdealGas",
                "specific_heat_ratio": float(problem.gamma),
                "specific_gas_constant": float(problem.gas_constant),
            }
        },
        "output": {"primitives": ["density", "velocity", "pressure"]},
    }


def numerical_setup(*, cfl: float = 0.5, integrator: str = "RK3", riemann_solver: str = "HLLC",
                    signal_speed: str = "EINFELDT", reconstruction: str = "WENO5-Z",
                    reconstruction_variable: str = "CHAR-PRIMITIVE", halo_cells: int = 5,
                    double_precision: bool = True) -> dict[str, Any]:
    """The ``numerical_setup`` dictionary: an explicit Runge-Kutta in time, a Godunov flux in space.

    The defaults are the scheme the Sod measurement is reported with: RK3 with WENO5-Z characteristic
    reconstruction, HLLC fluxes and Einfeldt signal speeds. ``double_precision`` sets both the compute and the output
    precision; the trajectory in :func:`forward_and_grad` follows the same flag, because a gradient taken in float32
    is a measurement of the rounding.
    """
    if not 0.0 < cfl <= 1.0:
        raise ValueError(f"the CFL number must be in (0, 1], got {cfl}")
    if halo_cells < 1:
        raise ValueError(f"the halo needs at least one cell, got {halo_cells}")
    return {
        "conservatives": {
            "halo_cells": int(halo_cells),
            "time_integration": {"integrator": str(integrator), "CFL": float(cfl)},
            "convective_fluxes": {
                "convective_solver": "GODUNOV",
                "godunov": {
                    "riemann_solver": str(riemann_solver),
                    "signal_speed": str(signal_speed),
                    "reconstruction_stencil": str(reconstruction),
                    "reconstruction_variable": str(reconstruction_variable),
                },
            },
        },
        "active_physics": {
            "is_convective_flux": True,
            "is_viscous_flux": False,
            "is_heat_flux": False,
            "is_volume_force": False,
        },
        "precision": {
            "is_double_precision_compute": bool(double_precision),
            "is_double_precision_output": bool(double_precision),
        },
        "output": {"is_xdmf": False, "derivative_stencil": "CENTRAL4"},
    }


def write_case(directory: str | Path, *, case: dict[str, Any] | None = None,
               numerical: dict[str, Any] | None = None, problem: RiemannProblem = Sod,
               cells: int = 200) -> dict[str, Path]:
    """Write both JSON files into ``directory`` and return their paths, keyed ``case`` and ``numerical``.

    The files are what a person inspects when a run disagrees with them; the run itself takes the dictionaries
    directly, so nothing here is required for :func:`run_case` to work.
    """
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    case_path = out / "case_setup.json"
    numerical_path = out / "numerical_setup.json"
    case_path.write_text(json.dumps(case if case is not None else case_setup(problem, cells=cells), indent=2),
                         encoding="utf-8")
    numerical_path.write_text(json.dumps(numerical if numerical is not None else numerical_setup(), indent=2),
                              encoding="utf-8")
    return {"case": case_path, "numerical": numerical_path}


# --------------------------------------------------------------------------- running and reading back
@dataclass
class JaxFluidsRun:
    """One finished run: where it wrote, what it wrote, how long it took, and the version that produced it."""

    directory: Path
    case_name: str
    solutions: list[Path] = field(default_factory=list)
    seconds: float = 0.0
    version: str | None = None
    case_setup: dict[str, Any] = field(default_factory=dict)

    @property
    def newest(self) -> Path:
        """The last frame written -- the state at (or just past) the end time."""
        if not self.solutions:
            raise FileNotFoundError(f"{self.directory} holds no data_<t>.h5 frame")
        return self.solutions[-1]

    @property
    def frame_times(self) -> list[float]:
        """The physical time of each frame, read off the file name (the order the files are listed in)."""
        return [float(_SOLUTION.search(p.name).group("t")) for p in self.solutions]  # type: ignore[union-attr]

    def results(self) -> Any:
        """The newest frame in the neutral :class:`SolverResults` schema."""
        return results(self.newest)

    def summary(self) -> dict[str, Any]:
        return {"backend": "jaxfluids", "version": self.version, "case_name": self.case_name,
                "frames": len(self.solutions), "seconds": self.seconds, "directory": str(self.directory)}


def _solution_files(directory: Path) -> list[Path]:
    """Every ``data_<t>.h5`` under ``directory``, ordered by the physical time in the name, not by name or mtime."""
    found = [p for p in directory.rglob("data_*.h5") if _SOLUTION.search(p.name)]
    return sorted(found, key=lambda p: float(_SOLUTION.search(p.name).group("t")))  # type: ignore[union-attr]


def latest_solution(directory: str | Path) -> Path:
    """The newest ``data_<t>.h5`` under ``directory`` (searched recursively). Raises when there is none."""
    files = _solution_files(Path(directory))
    if not files:
        raise FileNotFoundError(f"no data_<t>.h5 under {directory}; the case writes "
                                f"<save_path>/<case_name>/domain/data_<t>.h5")
    return files[-1]


def run_case(directory: str | Path, *, case: dict[str, Any] | None = None,
             numerical: dict[str, Any] | None = None, problem: RiemannProblem = Sod, cells: int = 200,
             clean: bool = True) -> JaxFluidsRun:
    """Run one case in ``directory`` and return the frames it wrote.

    The dictionaries go straight to ``InputManager`` -- ``case_setup`` first, as the constructor demands -- so a
    wrong key is refused by JAX-Fluids itself rather than silently ignored here. The run writes
    ``<directory>/<case_name>/domain/data_<t>.h5`` and an ``output.log`` beside it; ``general.save_path`` is rewritten
    to ``directory`` so the files land where the caller asked whatever the case initially said.

    ``clean`` removes ``<directory>/<case_name>`` first, so the frames of one run are never mixed with the frames of
    the previous one -- which is what :func:`latest_solution` would otherwise silently pick up.
    """
    _require_jaxfluids()
    _configure_precision()
    from jaxfluids import InitializationManager, InputManager, SimulationManager

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    case_dict = dict(case if case is not None else case_setup(problem, cells=cells))
    case_dict["general"] = {**case_dict["general"], "save_path": str(root)}
    numerical_dict = numerical if numerical is not None else numerical_setup()
    case_name = str(case_dict["general"]["case_name"])
    if clean:
        import shutil

        shutil.rmtree(root / case_name, ignore_errors=True)

    started = time.perf_counter()
    input_manager = InputManager(case_dict, numerical_dict)
    buffers = InitializationManager(input_manager).initialization()
    SimulationManager(input_manager).simulate(buffers)
    seconds = time.perf_counter() - started

    run = JaxFluidsRun(directory=root, case_name=case_name, solutions=_solution_files(root),
                       seconds=seconds, version=version(), case_setup=case_dict)
    if not run.solutions:
        raise RuntimeError(f"the run in {root} finished in {seconds:.1f} s without writing a data_<t>.h5 frame; "
                           f"check {root / run.case_name / 'domain'}")
    return run


def read_solution(path: str | Path) -> dict[str, Any]:
    """One ``data_<t>.h5`` as arrays: the cell centres, the primitives and the time the frame stands at.

    The layout read here is the one the installed version writes and was verified against it: ``/domain/gridX`` is
    the cell-centre grid (``nx`` values) while ``/domain/gridFX`` is the face grid (``nx+1``), and the primitives are
    stored with the singleton axes of a 3-D array -- ``(1, 1, nx)`` for density and pressure, ``(1, 1, nx, ncomp)``
    for velocity. The 2-D parts are dropped so the caller gets 1-D arrays of ``nx`` values.
    """
    import h5py

    with h5py.File(path, "r") as handle:
        x = np.asarray(handle["domain/gridX"][()], dtype=np.float64).reshape(-1)
        faces = handle["domain/gridFX"][()] if "domain/gridFX" in handle else None
        density = np.asarray(handle["primitives/density"][()], dtype=np.float64).reshape(-1)
        pressure = np.asarray(handle["primitives/pressure"][()], dtype=np.float64).reshape(-1)
        velocity = np.asarray(handle["primitives/velocity"][()], dtype=np.float64)
        frames = {"time": float(np.asarray(handle["time"][()])),
                  "x": x,
                  "x_faces": np.asarray(faces, dtype=np.float64).reshape(-1) if faces is not None else None,
                  "density": density,
                  "pressure": pressure,
                  # one row per cell, one column per momentum component the case actually solved
                  "velocity": velocity.reshape(-1, velocity.shape[-1])}
    if not (frames["density"].size == frames["pressure"].size == frames["x"].size):
        raise ValueError(f"{path}: {frames['x'].size} cell centres for {frames['density'].size} densities and "
                         f"{frames['pressure'].size} pressures")
    frames["velocity_x"] = frames["velocity"][:, 0]
    return frames


def results(path: str | Path) -> Any:
    """One frame as :class:`~pinneapple_simulation.external_solvers.contract.SolverResults`.

    ``fields`` carries ``density``, ``pressure`` and ``velocity`` (one column per momentum equation the case solved,
    so one column for a 1-D run), ``coords`` the cell centres, and ``scalars`` the time of the frame and the cell
    count. ``units`` is left empty on purpose: a JAX-Fluids case is written without a unit system, so the fields are
    in whatever units the two states were given, and claiming SI would be an invention.
    """
    from pinneapple_simulation.external_solvers.contract import SolverResults

    frame = read_solution(path)
    return SolverResults(
        backend="jaxfluids",
        version=version(),
        fields={"density": frame["density"], "pressure": frame["pressure"], "velocity": frame["velocity"]},
        scalars={"time": frame["time"], "cells": int(frame["x"].size)},
        coords={"x": frame["x"]},
        units={},
        provenance={"solver": "jaxfluids", "licence": LICENCE, "frame": Path(path).name,
                    "note": "the case carries no unit system: the fields are in the units of its two states"},
    )


# --------------------------------------------------------------------------- judging the answer
def l1_error(numeric: Any, exact: Any, x: Any) -> float:
    """The integral ``L1`` error ``sum |q - q_exact| dx`` on a uniform or non-uniform grid.

    The integral form, not the mean, is what a convergence order is read from: it is the norm the truncation error
    of a finite-volume scheme lives in, and it has an ``h`` factor built in that a mean would divide away.
    """
    q = np.asarray(numeric, dtype=np.float64).reshape(-1)
    e = np.asarray(exact, dtype=np.float64).reshape(-1)
    if q.shape != e.shape:
        raise ValueError(f"the numeric field has {q.size} points and the exact one {e.size}")
    grid = np.asarray(x, dtype=np.float64).reshape(-1)
    if grid.size != q.size:
        raise ValueError(f"{grid.size} grid points for {q.size} values")
    if grid.size < 2:
        raise ValueError("an integral error needs at least two grid points")
    edges = np.concatenate([[grid[0] - 0.5 * (grid[1] - grid[0])],
                            0.5 * (grid[1:] + grid[:-1]),
                            [grid[-1] + 0.5 * (grid[-1] - grid[-2])]])
    widths = np.diff(edges)
    return float(np.sum(np.abs(q - e) * widths))


def compare_to_exact(field_data: dict[str, Any], *, problem: RiemannProblem = Sod,
                     time: float | None = None) -> dict[str, float]:
    """The L1 error of a frame's density, velocity and pressure against the exact Riemann solution at its own time.

    The time is taken **from the frame**, not from the case's end time: JAX-Fluids stops on a save interval and the
    last frame can stand slightly past ``end_time`` (0.2009 rather than 0.2 in the 200-cell measurement), and judging
    a solution against the exact one at a different instant would charge that difference to the scheme.
    """
    from pinneapple_physics.pde_environment.presets.astrophysics import sod_exact_solution

    moment = float(field_data["time"] if time is None else time)
    x = np.asarray(field_data["x"], dtype=np.float64)
    exact = sod_exact_solution(x, moment, gamma=problem.gamma, rho_l=problem.left[0], u_l=problem.left[1],
                               p_l=problem.left[2], rho_r=problem.right[0], u_r=problem.right[1],
                               p_r=problem.right[2], x0=problem.interface)
    velocity = np.asarray(field_data["velocity_x"], dtype=np.float64)
    return {"time": moment,
            "l1_density": l1_error(field_data["density"], exact["rho"], x),
            "l1_velocity": l1_error(velocity, exact["u"], x),
            "l1_pressure": l1_error(field_data["pressure"], exact["p"], x)}


# --------------------------------------------------------------------------- the differentiable path
def initial_condition(params: Any, x: Any, *, interface: float = 0.5, dtype: Any = None) -> Any:
    """The primitive vector ``[density, u, v, w, pressure]`` from six numbers and a grid, as ``(5, *x.shape)``.

    ``params`` is in :data:`PARAMETERS` order. It is written in JAX so the vector stays differentiable: the gradient
    of a functional of the solution with respect to these six numbers is the whole point of the path, and the stair
    is a ``where`` rather than a Python branch so ``jax.grad`` can walk through it. ``dtype`` is left to the JAX
    configuration by default -- the entry points of this module enable double precision before they get here, so a
    gradient is not taken of a float32 shadow of the state.
    """
    import jax.numpy as jnp

    values = jnp.asarray(params) if dtype is None else jnp.asarray(params, dtype=dtype)
    if values.shape != (len(PARAMETERS),):
        raise ValueError(f"expected {len(PARAMETERS)} parameters {PARAMETERS}, got shape {values.shape}")
    grid = jnp.asarray(x)
    left = grid <= float(interface)
    density = jnp.where(left, values[0], values[1])
    velocity = jnp.where(left, values[2], values[3])
    pressure = jnp.where(left, values[4], values[5])
    zeros = jnp.zeros_like(density)
    return jnp.stack([density, velocity, zeros, zeros, pressure], axis=0)


@dataclass
class FeedForwardResult:
    """The trajectory of one fixed-step advance, and the times it stands at."""

    primitives: Any
    times: Any
    version: str | None = None
    seconds: float = 0.0

    def frame(self, index: int = -1) -> Any:
        """One frame as ``(5, nx)``: the components ``[density, u, v, w, pressure]``."""
        return np.asarray(self.primitives[index]).reshape(5, -1)

    def as_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """``(primitives, times)`` as NumPy; the trajectory keeps the solver's own axis order."""
        return np.asarray(self.primitives), np.asarray(self.times).reshape(-1)


def _simulation(case: dict[str, Any], numerical: dict[str, Any]) -> Any:
    """The ``SimulationManager`` of a case: the object that holds the domain and runs the integration."""
    from jaxfluids import InputManager, SimulationManager

    return SimulationManager(InputManager(case, numerical))


def feed_forward(params: Any = None, *, problem: RiemannProblem = Sod, cells: int = 200,
                 x_range: tuple[float, float] = (0.0, 1.0), numerical: dict[str, Any] | None = None,
                 dt: float = 1e-3, outer_steps: int = 200) -> FeedForwardResult:
    """Advance a parameterised Riemann problem by ``outer_steps`` steps of ``dt`` and return the trajectory.

    This wraps ``SimulationManager._feed_forward``, which is a **private** method of the installed version -- the
    differentiable entry point its own tutorial uses, and the only one that returns the trajectory rather than
    writing frames to disk. Because it is private, ``tests/test_jaxfluids_bridge.py`` asserts what this wrapper
    relies on: the first frame reproduces the initial condition, the trajectory has ``outer_steps`` frames, and the
    times are the fixed step times.

    ``dt`` is fixed by the caller and not by the CFL number: a fixed step is what makes the trajectory
    differentiable through a fixed graph. The CFL number of the numerical setup still bounds the scheme's own
    internal stability; ``dt = 1e-3`` with 200 cells is the step the upstream tutorial uses for this case.
    """
    _require_jaxfluids()
    _configure_precision()
    import jax.numpy as jnp
    from jaxfluids.feed_forward.data_types import FeedForwardSetup

    if outer_steps < 1:
        raise ValueError(f"outer_steps must be at least 1, got {outer_steps}")
    if dt <= 0.0:
        raise ValueError(f"the time step must be positive, got {dt}")
    values = jnp.asarray(problem.parameters if params is None else params)
    numerical_dict = numerical if numerical is not None else numerical_setup()
    manager = _simulation(case_setup(problem, cells=cells, x_range=x_range), numerical_dict)
    # the cell centres keep the solver's own shape (nx, 1, 1): the primitive buffer it fills is (5, nx, 1, 1),
    # and a flat (nx,) grid would fail the scatter rather than broadcast into it
    grid = np.asarray(manager.domain_information.get_device_cell_centers()[0])
    if grid.size != cells:
        raise ValueError(f"the domain was built with {grid.size} cells, {cells} were asked for")
    setup = FeedForwardSetup(outer_steps=int(outer_steps), inner_steps=1, is_include_halos=False)
    state = initial_condition(values, grid, interface=problem.interface)

    started = time.perf_counter()
    data, times = manager._feed_forward(state, float(dt), 0.0, setup)      # noqa: SLF001 - see the docstring
    seconds = time.perf_counter() - started
    return FeedForwardResult(primitives=data["primitives"], times=times, version=version(), seconds=seconds)


@dataclass
class GradientResult:
    """A functional of a trajectory, its gradient with respect to the initial condition, and how it was obtained."""

    value: float
    gradient: np.ndarray
    parameters: np.ndarray
    times: np.ndarray
    trajectory: np.ndarray | None = None
    seconds: float = 0.0
    version: str | None = None

    def summary(self) -> dict[str, Any]:
        return {"value": self.value, "gradient": dict(zip(PARAMETERS, (float(v) for v in self.gradient),
                                                          strict=True)),
                "parameters": dict(zip(PARAMETERS, (float(v) for v in self.parameters), strict=True)),
                "final_time": float(self.times[-1]) if len(self.times) else None,
                "frames": int(len(self.times)), "seconds": self.seconds, "version": self.version}


def _objective(functional: Callable[..., Any], problem: RiemannProblem, *, cells: int,
               x_range: tuple[float, float], numerical: dict[str, Any] | None, dt: float,
               outer_steps: int) -> Callable[[Any], tuple[Any, Any]]:
    """The traced map from the six parameters to the functional and the trajectory, built once.

    Shared by :func:`forward_and_grad` and :func:`forward_and_tangent`, so the reverse-mode gradient and the
    forward-mode tangent are taken through exactly the same graph -- which is the only way the disagreement between
    them, reported in ``benchmarks/jaxfluids/RESULTS.md``, can be attributed to the differentiation and not to two
    different setups.
    """
    _require_jaxfluids()
    _configure_precision()
    from jaxfluids.feed_forward.data_types import FeedForwardSetup

    if outer_steps < 1:
        raise ValueError(f"outer_steps must be at least 1, got {outer_steps}")
    if dt <= 0.0:
        raise ValueError(f"the time step must be positive, got {dt}")
    numerical_dict = numerical if numerical is not None else numerical_setup()
    manager = _simulation(case_setup(problem, cells=cells, x_range=x_range), numerical_dict)
    # the cell centres keep the solver's own shape (nx, 1, 1): the primitive buffer it fills is (5, nx, 1, 1),
    # and a flat (nx,) grid would fail the scatter rather than broadcast into it
    grid = np.asarray(manager.domain_information.get_device_cell_centers()[0])
    if grid.size != cells:
        raise ValueError(f"the domain was built with {grid.size} cells, {cells} were asked for")
    setup = FeedForwardSetup(outer_steps=int(outer_steps), inner_steps=1, is_include_halos=False)

    def objective(values: Any) -> tuple[Any, Any]:
        state = initial_condition(values, grid, interface=problem.interface)
        data, times = manager._feed_forward(state, float(dt), 0.0, setup)   # noqa: SLF001
        primitives = data["primitives"]
        return functional(primitives, times), (primitives, times)

    return objective


def forward_and_grad(functional: Callable[..., Any], *, params: Any = None, problem: RiemannProblem = Sod,
                     cells: int = 200, x_range: tuple[float, float] = (0.0, 1.0),
                     numerical: dict[str, Any] | None = None, dt: float = 1e-3, outer_steps: int = 200,
                     keep_trajectory: bool = True) -> GradientResult:
    """Advance the initial condition, apply ``functional`` to the trajectory, and differentiate it with ``jax.grad``.

    ``functional(primitives, times)`` takes the whole trajectory -- ``(frames, 5, nx)` after the solver's singleton
    axes -- in ``[density, u, v, w, pressure]`` and returns one scalar. It must be written in JAX, because the
    gradient is taken by reverse-mode automatic differentiation through the entire integration: the six numbers of
    the initial condition go in, the functional comes out, and ``jax.grad`` walks back through every step.

    **The number this returns agrees with a finite difference to about 1e-3 on a long horizon, not to machine
    precision.** Measured on the Sod problem with a smooth quadratic functional and a central difference at step
    1e-6: after one step the reverse-mode gradient and the difference agree to 1.9e-8, after 5 steps to 1.7e-10,
    after 20 to 1.7e-7, after 100 to 5.7e-4 and after 200 (to ``t = 0.2``) to 2.9e-3. The drift is the adjoint's,
    not the run's: :func:`forward_and_tangent` (``jax.jvp``) through the same graph agrees with the same difference
    to 2.0e-8 at 200 steps, and shrinking the difference's step moves it towards the tangent and never towards the
    reverse-mode value. A scheme with WENO weights, limiters and Riemann-solver switches is smooth only piecewise,
    and the reverse pass accumulates those kinks while the forward pass does not; the tables in
    ``benchmarks/jaxfluids/RESULTS.md`` are the measurement. A caller who needs the derivative to better than that
    should use the tangent, or a shorter horizon.

    The trajectory is returned alongside, so the same call answers "what did it do" and "which way does the answer
    move if the left density moves". With ``keep_trajectory=False`` only the scalars are kept, which is what a
    parameter-fitting loop wants.
    """
    _require_jaxfluids()
    import jax
    import jax.numpy as jnp

    objective = _objective(functional, problem, cells=cells, x_range=x_range, numerical=numerical, dt=dt,
                           outer_steps=outer_steps)
    start = jnp.asarray(problem.parameters if params is None else params, dtype=jnp.float64)
    started = time.perf_counter()
    (value, (primitives, times)), gradient = jax.value_and_grad(objective, has_aux=True)(start)
    seconds = time.perf_counter() - started
    trajectory = np.asarray(primitives) if keep_trajectory else None
    return GradientResult(value=float(value), gradient=np.asarray(gradient, dtype=np.float64),
                          parameters=np.asarray(start, dtype=np.float64), times=np.asarray(times).reshape(-1),
                          trajectory=trajectory, seconds=seconds, version=version())


def forward_and_tangent(functional: Callable[..., Any], *, direction: Any = None, params: Any = None,
                        problem: RiemannProblem = Sod, cells: int = 200,
                        x_range: tuple[float, float] = (0.0, 1.0), numerical: dict[str, Any] | None = None,
                        dt: float = 1e-3, outer_steps: int = 200) -> float:
    """The directional derivative of ``functional`` along ``direction``, by ``jax.jvp`` through the same graph.

    Forward mode instead of reverse: it pushes the perturbation through the integration rather than pulling the
    adjoint back through it. The two are the same number for an exactly differentiable map and, measured on Sod,
    they are not: this one agrees with a central difference to eight digits where :func:`forward_and_grad` is off by
    0.3 % after 200 steps (see that function). ``direction`` defaults to all ones, the sum of the six derivatives.

    It is a scalar, not a gradient: ``n + 1`` of these would be the whole gradient at ``n`` times the cost. It is here
    as the second opinion to hold the first one against.
    """
    _require_jaxfluids()
    import jax
    import jax.numpy as jnp

    objective = _objective(functional, problem, cells=cells, x_range=x_range, numerical=numerical, dt=dt,
                           outer_steps=outer_steps)
    point = jnp.asarray(problem.parameters if params is None else params, dtype=jnp.float64)
    tangent = jnp.ones_like(point) if direction is None else jnp.asarray(direction, dtype=jnp.float64)
    _, derivative = jax.jvp(lambda values: objective(values)[0], (point,), (tangent,))
    return float(derivative)


def finite_difference(functional: Callable[..., Any], params: Any, *, step: float = 1e-5,
                      problem: RiemannProblem = Sod, cells: int = 200, x_range: tuple[float, float] = (0.0, 1.0),
                      numerical: dict[str, Any] | None = None, dt: float = 1e-3,
                      outer_steps: int = 200) -> np.ndarray:
    """Central finite differences of ``functional`` in the six parameters, for judging :func:`forward_and_grad`.

    Central, at ``step``: the scheme is second order, so the difference between it and an exact gradient falls as
    ``step**2`` until rounding takes over -- which is how the benchmark tells a truncation artifact from a real
    disagreement (a real one does not move when the step shrinks). It is here rather than only in the benchmark
    because a gradient without a second opinion is a number that agrees with itself.

    This path is deliberately eager and independent of the traced objective: it runs the solver the way a user who
    has never heard of ``jax.grad`` would.
    """
    _require_jaxfluids()
    _configure_precision()
    import jax.numpy as jnp
    from jaxfluids.feed_forward.data_types import FeedForwardSetup

    if step <= 0.0:
        raise ValueError(f"the finite-difference step must be positive, got {step}")
    numerical_dict = numerical if numerical is not None else numerical_setup()
    manager = _simulation(case_setup(problem, cells=cells, x_range=x_range), numerical_dict)
    # the cell centres keep the solver's own shape (nx, 1, 1): the primitive buffer it fills is (5, nx, 1, 1),
    # and a flat (nx,) grid would fail the scatter rather than broadcast into it
    grid = np.asarray(manager.domain_information.get_device_cell_centers()[0])
    setup = FeedForwardSetup(outer_steps=int(outer_steps), inner_steps=1, is_include_halos=False)
    base = np.asarray(params if params is not None else problem.parameters, dtype=np.float64)

    def evaluate(values: Any) -> float:
        state = initial_condition(jnp.asarray(values, dtype=jnp.float64), grid, interface=problem.interface)
        data, times = manager._feed_forward(state, float(dt), 0.0, setup)   # noqa: SLF001
        return float(functional(data["primitives"], times))

    out = np.zeros_like(base)
    for i in range(base.size):
        plus = base.copy()
        minus = base.copy()
        plus[i] += step
        minus[i] -= step
        out[i] = (evaluate(plus) - evaluate(minus)) / (2.0 * step)
    return out
