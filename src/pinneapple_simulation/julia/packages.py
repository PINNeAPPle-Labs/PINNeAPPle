"""Opt-in native Julia package adapters for periodic flow and passive thermal networks.

Uses a separate explicit Julia project, never changes the existing SciML bridge's project,
and passes only numeric data to fixed shipped Julia source, never caller-provided code.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .runtime import JuliaNotAvailable

PROJECT = Path(__file__).with_name("PhysicsPackages.toml")
_SCRIPT = Path(__file__).with_name("physics_packages.jl")


@dataclass(frozen=True)
class PackageRuntime:
    """Existing Julia executable and independently instantiated optional project."""

    project: str | Path
    executable: str = "julia"
    timeout: float = 300.0

    def _run(self, case: str, arrays: dict[str, Any], *, script: Path = _SCRIPT) -> tuple[np.ndarray, dict[str, str]]:
        script = script.resolve()
        if script.parent != _SCRIPT.parent.resolve() or script.name not in {"physics_packages.jl", "gridap_heat.jl"}:
            raise ValueError("Only shipped native Julia adapter scripts are supported")
        executable = shutil.which(self.executable)
        project = Path(self.project).expanduser().resolve()
        if executable is None or not (project / "Project.toml").is_file():
            raise JuliaNotAvailable(
                "Julia executable or optional physics package project is unavailable.",
                fix="Install Julia and instantiate PhysicsPackages.toml as described in the Julia package guide.",
            )
        if not np.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        with tempfile.TemporaryDirectory(prefix="pinneapple-julia-packages-") as dirname:
            path = Path(dirname)
            for name, values in arrays.items():
                np.savetxt(path / name, np.atleast_2d(values), fmt="%.17g")
            command = [executable, "--startup-file=no", "--history-file=no",
                       f"--project={project}", str(script), case, dirname]
            try:
                completed = subprocess.run(command, check=False, capture_output=True,
                                           text=True, timeout=self.timeout,
                                           env=dict(os.environ, JULIA_LOAD_PATH=os.pathsep.join(("@", "@stdlib"))))
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise JuliaNotAvailable(
                    f"Native Julia {case} execution unavailable: {exc}",
                    fix="Check Julia executable, package installation and timeout.",
                ) from exc
            if completed.returncode != 0:
                if "not found in current path" in completed.stderr or "is required but does not seem to be installed" in completed.stderr:
                    raise JuliaNotAvailable(
                        "Optional Julia physics packages are not installed in the selected project.",
                        fix="Instantiate the selected project with Julia Pkg.instantiate() and retry.",
                    )
                raise RuntimeError(f"Julia {case} failed (exit {completed.returncode}): "
                                   + completed.stderr[-4000:])
            values = np.loadtxt(path / "result.txt", ndmin=2)
            metadata = dict(line.split("=", 1) for line in
                            (path / "metadata.txt").read_text().splitlines())
            if not np.all(np.isfinite(values)):
                raise RuntimeError(f"Julia {case} returned nonfinite values")
            return values, metadata


def periodic_shear_flow(runtime: PackageRuntime, *, n: int = 32, reynolds: float = 100.0,
                        end_time: float = 0.5) -> dict[str, Any]:
    """WaterLily 2-D periodic incompressible unit-box shear decay, nondimensional.

    Initially u=sin(2πy), v=0, periodic both axes, ν=1/Re. Coordinates are
    cell centers, velocity is the average of adjacent MAC face velocities, and
    the divergence is the actual face-flux divergence. Returns actual solver time.
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 16 or n > 512 or n & (n - 1):
        raise ValueError("n must be a power of two between 16 and 512")
    if not np.isfinite(reynolds) or not 10 <= reynolds <= 1000:
        raise ValueError("reynolds must be finite in [10,1000]")
    if not np.isfinite(end_time) or not 0 < end_time <= 5:
        raise ValueError("end_time must be finite in (0,5]")
    a, meta = runtime._run("shear", {"parameters.txt": [n, reynolds, end_time]})
    if a.shape != (n*n, 5):
        raise RuntimeError("invalid WaterLily output shape")
    t = float(meta["time"])
    if not np.isfinite(t) or t < end_time or t > end_time + 0.1:
        raise RuntimeError("WaterLily failed to reach requested time")
    xy, velocity, divergence = a[:, :2], a[:, 2:4], a[:, 4]
    expected = np.sin(2*np.pi*xy[:, 1])*np.exp(-4*np.pi**2*t/reynolds)
    ref = np.column_stack((expected, np.zeros_like(expected)))
    return {"backend": "WaterLily.jl", "metadata": meta, "time": t,
            "points": xy, "velocity": velocity, "divergence": divergence,
            "reference": ref, "relative_l2": float(np.linalg.norm(velocity-ref)/np.linalg.norm(ref)),
            "max_abs_divergence": float(np.max(np.abs(divergence))),
            "kinetic_energy": float(np.mean(np.sum(velocity**2, axis=1))/2),
            "exact_kinetic_energy": float(np.exp(-8*np.pi**2*t/reynolds)/4)}


def passive_thermal_network(runtime: PackageRuntime, *, capacity, temperature, edges,
                            conductance, end_time: float = 10.0, n_points: int = 101) -> dict[str, Any]:
    """NetworkDynamics.jl conservative lumped heat diffusion, SI units.

    Each vertex has capacity [J/K] and temperature [K]; undirected indexed
    edges carry k*(T_source-T_destination) [W], k [W/K]. Closed insulated
    network, no forcing; duplicate/self edges and nonpositive values rejected.
    Edge endpoints are zero-based. Time-major temperatures and signed edge
    flows are returned in user input order. Independent exact matrix-exponential
    reference is evaluated by scipy (not used for Julia simulation).
    """
    c = np.asarray(capacity, dtype=float)
    initial = np.asarray(temperature, dtype=float)
    k = np.asarray(conductance, dtype=float)
    e = np.asarray(edges)
    if c.ndim != 1 or not 2 <= len(c) <= 128 or initial.shape != c.shape:
        raise ValueError("capacity and temperature must match (2-128 vertices)")
    if any(not np.all(np.isfinite(v)) or np.any(v <= 0) for v in (c, initial, k)):
        raise ValueError("capacity, temperature and conductance must be positive and finite")
    if k.ndim != 1 or len(k) < 1 or e.shape != (len(k), 2) or not np.issubdtype(e.dtype, np.integer):
        raise ValueError("edges must be an integer (n_edges,2) array, with matching conductance")
    if (np.any(e < 0) or np.any(e >= len(c)) or np.any(e[:,0] == e[:,1]) or
            len({tuple(sorted(row)) for row in e.tolist()}) != len(e)):
        raise ValueError("invalid edge indices, self or duplicate edge")
    if (isinstance(n_points, bool) or not isinstance(n_points, (int, np.integer))
            or not 2 <= n_points <= 1001 or not np.isfinite(end_time) or end_time <= 0):
        raise ValueError("invalid time interval or number of points")
    raw, meta = runtime._run("thermal", {"nodes.txt": np.column_stack((c, initial)),
                                        "edges.txt": np.column_stack((e+1, k)),
                                        "parameters.txt": [end_time, n_points]})
    if raw.shape != (n_points, len(c)+1):
        raise RuntimeError("invalid NetworkDynamics output shape")
    t, temp = raw[:,0], raw[:,1:]
    expected_t = np.linspace(0, end_time, n_points)
    if not np.allclose(t, expected_t, rtol=1e-10, atol=1e-12):
        raise RuntimeError("NetworkDynamics did not return requested time grid")
    # independently assembled linear diffusion reference, no contribution to the solver
    from scipy.linalg import expm
    incidence = np.zeros((len(c), len(e)))
    incidence[e[:,0], np.arange(len(e))] = -1
    incidence[e[:,1], np.arange(len(e))] = 1
    A = -(incidence*k) @ incidence.T / c[:,None]
    reference = np.stack([expm(A*step) @ initial for step in t])
    heat = temp @ c
    # Check each connected component (isolated vertices included), not just global heat.
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    graph = csr_matrix((np.ones(2*len(e)), (np.r_[e[:,0],e[:,1]], np.r_[e[:,1],e[:,0]])),
                       shape=(len(c),len(c)))
    _, labels = connected_components(graph, directed=False)
    component_error = 0.0
    for label in np.unique(labels):
        h = temp[:,labels==label] @ c[labels==label]
        component_error = max(component_error,float(np.max(np.abs(h-h[0]))/h[0]))
    edge_heat = (temp[:,e[:,0]]-temp[:,e[:,1]])*k
    return {"backend": "NetworkDynamics.jl", "metadata": meta, "time": t,
            "temperature": temp, "edge_heat": edge_heat, "reference": reference,
            "thermal_energy": heat, "relative_energy_error": float(np.max(np.abs(heat-heat[0]))/heat[0]),
            "max_component_energy_error": component_error,
            "max_abs_temperature_error": float(np.max(np.abs(temp-reference))),
            "maximum_principle_violation": float(max(0, np.max(temp)-max(initial), min(initial)-np.min(temp)))}
