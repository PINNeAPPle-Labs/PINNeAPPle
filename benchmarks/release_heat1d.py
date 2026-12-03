"""Release preflight: reproducible numerical benchmark for civilian 1-D conduction."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
from pathlib import Path
from statistics import median
import time

import numpy as np
import pinneapple
import scipy
from pinneapple_simulation.numerical_solvers.heat1d import Heat1D

LENGTH_M = 0.2
DIFFUSIVITY_M2_S = 1e-4
WALL_K = 300.0
AMPLITUDE_K = 10.0
FINAL_S = 20.0
GRIDS = (21, 41, 81)
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def _ftcs(values: np.ndarray, r: float, steps: int) -> np.ndarray:
    """Independent explicit centered-space heat reference, using NumPy only."""
    if not 0 < r <= 0.5:
        raise ValueError("FTCS requires a stable diffusion ratio in (0, 0.5]")
    out = values.copy()
    for _ in range(steps):
        out[1:-1] += r * (out[:-2] - 2.0 * out[1:-1] + out[2:])
    return out


def _timed(solve, repeat: int) -> tuple[np.ndarray, float]:
    sample = solve()  # warm-up outside measurement
    timings = []
    for _ in range(repeat):
        begin = time.perf_counter()
        solve()
        timings.append(time.perf_counter() - begin)
    return sample, median(timings)


def _metric(out: np.ndarray, exact: np.ndarray, elapsed: float) -> dict:
    err = out - exact
    return {
        "relative_l2_excess": float(np.linalg.norm(err) / np.linalg.norm(exact - WALL_K)),
        "rmse_k": float(np.sqrt(np.mean(err**2))),
        "max_abs_k": float(np.max(np.abs(err))),
        "boundary_max_abs_k": float(np.max(np.abs(out[[0, -1]] - WALL_K))),
        "median_wall_s": elapsed,
    }


def _hardware() -> dict:
    cpu = platform.processor()
    if not cpu:
        try:
            labels = Path("/proc/cpuinfo").read_text(encoding="utf-8")
            cpu = next((line.split(":", 1)[1].strip() for line in labels.splitlines()
                        if line.startswith("model name")), "")
        except OSError:
            pass
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": cpu or "unreported",
        "visible_logical_cpus": os.cpu_count(),
        "thread_environment": {k: os.environ.get(k) for k in THREAD_VARS},
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": importlib.metadata.version("torch"),
        "pinneapple": pinneapple.__version__,
    }


def benchmark(repeat: int, source_revision: str) -> dict:
    if repeat <= 0:
        raise ValueError("repeat must be a positive integer")
    rows = []
    for count in GRIDS:
        x = np.linspace(0.0, LENGTH_M, count)
        dx = float(x[1] - x[0])
        steps = int(np.ceil(FINAL_S * DIFFUSIVITY_M2_S / (0.4 * dx**2)))
        dt = FINAL_S / steps
        r = DIFFUSIVITY_M2_S * dt / dx**2
        initial = WALL_K + AMPLITUDE_K * np.sin(np.pi * x / LENGTH_M)
        exact = WALL_K + (
            AMPLITUDE_K * np.exp(-DIFFUSIVITY_M2_S * (np.pi / LENGTH_M) ** 2 * FINAL_S)
            * np.sin(np.pi * x / LENGTH_M)
        )
        case = Heat1D(alpha=DIFFUSIVITY_M2_S, length=LENGTH_M, nx=count, dt=dt, nt=steps,
                      T_left=WALL_K, T_right=WALL_K, T_init=initial)
        cn, cn_wall = _timed(case.solve, repeat)
        ftcs, ftcs_wall = _timed(lambda: _ftcs(initial, r, steps), repeat)
        rows.append({
            "grid_nodes": count, "dx_m": dx, "dt_s": dt, "steps": steps, "diffusion_ratio": r,
            "pinneapple_crank_nicolson": _metric(cn, exact, cn_wall),
            "numpy_ftcs": _metric(ftcs, exact, ftcs_wall),
        })
    gates = {}
    for key in ("pinneapple_crank_nicolson", "numpy_ftcs"):
        errors = [row[key]["relative_l2_excess"] for row in rows]
        orders = [float(np.log2(a / b)) for a, b in zip(errors[:-1], errors[1:], strict=True)]
        gates[key] = {
            "observed_orders": orders,
            "passes": (
                all(1.8 <= order <= 2.2 for order in orders)
                and all(row[key]["boundary_max_abs_k"] <= 1e-12 for row in rows)
                and errors[-1] <= 2e-4
            ),
        }
    return {
        "schema": "pinneapple.release-benchmark/1",
        "protocol": "heat1d-dirichlet-decay-v1",
        "release_target": "1.0.0",
        "status": "preflight_not_a_release",
        "base_source_revision": source_revision,
        "environment": _hardware(),
        "problem": {
            "length_m": LENGTH_M, "thermal_diffusivity_m2_s": DIFFUSIVITY_M2_S,
            "wall_temperature_k": WALL_K, "initial_sine_amplitude_k": AMPLITUDE_K,
            "final_time_s": FINAL_S, "seed": None, "repeats": repeat,
            "reference": "300 + 10 exp(-alpha (pi/L)^2 t) sin(pi x/L)",
        },
        "baselines_not_run": ["DeepXDE", "PhysicsNeMo", "PhysicsNeMo-Sym", "neuraloperator"],
        "rows": rows,
        "gates": gates,
        "passed": all(item["passes"] for item in gates.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--source-revision", default="unspecified",
                        help="Base Git commit for this source tree; use git rev-parse HEAD")
    parser.add_argument("--output", type=Path, help="Write the measured JSON here instead of stdout")
    args = parser.parse_args()
    if args.repeat <= 0:
        parser.error("--repeat must be a positive integer")
    result = benchmark(args.repeat, args.source_revision)
    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
