"""Dimensionless Allen-Cahn protocol audit, not applied physics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.fft import dst, idst
from scipy.integrate import solve_ivp

from pinneapple_data.datasets.physics import _load_allen_cahn_1d
from pinneapple_tools.benchmark_suite.crossframework.problems import (
    allen_cahn_reference,
)
from pinneapple_tools.benchmark_suite.tasks.allen_cahn_1d import AllenCahn1DTask
from pinneapple_veriphysics.verify import Check, Report


def solve(eps, n, periodic, spectral=False, rtol=1e-9):
    """Independent DOP853 integration, finite difference or spectral Laplacian."""
    x = np.linspace(-1, 1, n + (not periodic), endpoint=not periodic)
    t = np.linspace(0, 1, 51)
    u0 = x**2 * np.cos(np.pi * x)
    dx = 2 / n
    if periodic:
        k2 = (2 * np.pi * np.fft.fftfreq(n, dx)) ** 2

        def lap(u):
            if spectral:
                return np.fft.ifft(-k2 * np.fft.fft(u)).real
            return (np.roll(u, 1) - 2 * u + np.roll(u, -1)) / dx**2
    else:
        k2 = (np.pi * np.arange(1, n) / 2) ** 2

        def lap(u):
            if spectral:
                return idst(-k2 * dst(u + 1, type=1), type=1)
            v = np.r_[-1.0, u, -1.0]
            return (v[:-2] - 2 * u + v[2:]) / dx**2

    def rhs(_, u):
        return eps**2 * lap(u) + 5 * (u - u**3)

    sol = solve_ivp(
        rhs,
        (0, 1),
        u0 if periodic else u0[1:-1],
        method="DOP853",
        t_eval=t,
        rtol=rtol,
        atol=rtol * 0.01,
    )
    if not sol.success or len(sol.t) != len(t):
        raise RuntimeError(sol.message)
    u = sol.y.T
    if not periodic:
        u = np.pad(u, ((0, 0), (1, 1)), constant_values=-1)
    return x, t, u


def energy(u, eps, periodic):
    """Independent discrete Lyapunov functional (trapezoid for Dirichlet)."""
    n = u.shape[-1] - (not periodic)
    dx = 2 / n
    jump = np.roll(u, -1, axis=-1) - u if periodic else np.diff(u, axis=-1)
    potential = 1.25 * (1 - u**2) ** 2
    pot = dx * (
        potential.sum(axis=-1)
        if periodic
        else potential[:, 1:-1].sum(axis=-1)
        + 0.5 * (potential[:, 0] + potential[:, -1])
    )
    return 0.5 * eps**2 / dx * (jump**2).sum(axis=-1) + pot


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    # fixed independently declared parameter sweep, both protocols per group
    eps_values = np.linspace(0.006, 0.024, 10)
    fields = []
    metrics = []
    checks = []
    for i, eps in enumerate(eps_values):
        for periodic in (False, True):
            grids = [solve(eps, n, periodic) for n in (64, 128, 256)]
            x, t, ref = solve(eps, 512, periodic, spectral=True)
            errors = [
                rel(u, ref[:, :: 512 // n])
                for n, (_, _, u) in zip((64, 128, 256), grids, strict=True)
            ]
            # store the full grid+time state, not interpolated labels
            es = energy(grids[-1][2], eps, periodic)
            growth = float(max(0.0, np.max(np.diff(es))))
            bound = float(max(0.0, np.max(np.abs(grids[-1][2])) - 1))
            name = f"eps{i:02d}_{'periodic' if periodic else 'dirichlet'}"
            m = {
                "id": name,
                "eps": float(eps),
                "periodic": periodic,
                "errors": errors,
                "max_energy_growth": growth,
                "energy_initial": float(es[0]),
                "energy_final": float(es[-1]),
                "overshoot": bound,
            }
            metrics.append(m)
            fields.append(
                {
                    "x": x,
                    "t": t,
                    "reference": ref,
                    "fd64": grids[0][2],
                    "fd128": grids[1][2],
                    "fd256": grids[2][2],
                    "energy": es,
                }
            )
            for key, value, limit in (
                ("fine_error", errors[-1], 0.015),
                ("decreasing_error", errors[-1] / errors[-2], 1.0),
                ("energy_growth", growth, 1e-9),
                ("bound", bound, 1e-9),
            ):
                checks.append(
                    Check(
                        name + "." + key,
                        "passed" if value <= limit else "failed",
                        value,
                        limit,
                    )
                )
    # Exact legacy defaults and deliberately nonintegral output cadence.
    task = AllenCahn1DTask(build_reference=False)
    task._build_reference(N=257, nt_store=37, T=0.913)
    # compare independent integration of same FD system at requested times via
    # solve_ivp; independent solver supplies dense output, not nearest samples.
    x = task._ref_x
    dx = x[1] - x[0]

    def f(_, u):
        v = np.r_[-1.0, u, -1.0]
        return 0.01**2 * np.diff(v, n=2) / dx**2 + 5 * (u - u**3)

    alt = solve_ivp(
        f,
        (0, 0.913),
        x[1:-1] ** 2 * np.cos(np.pi * x[1:-1]),
        t_eval=task._ref_t,
        method="DOP853",
        rtol=1e-11,
        atol=1e-13,
    )
    time_error = rel(task._ref_u[:, 1:-1], alt.y.T)
    ds = _load_allen_cahn_1d(Nx=128, Nt=51)
    _xp, _tp, up = solve(0.01, 128, True)
    dataset_error = rel(ds["u"], up)
    xc, tc, uc = allen_cahn_reference(n=512, dt=0.0002, n_save=50)
    _, _, independently = solve(0.01, 512, True, spectral=True)
    cross_error = rel(uc, independently)
    seam_error = float(np.max(np.abs(uc[:, 0] + 1)))
    for key, value, lim in (
        ("rk4_time_alignment", time_error, 1e-8),
        ("periodic_loader", dataset_error, 1e-4),
        ("crossframework_spectral_time", cross_error, 1e-7),
    ):
        checks.append(Check(key, "passed" if value <= lim else "failed", value, lim))
    checks.append(
        Check(
            "crossframework_fixed_boundary_vs_periodic_reference",
            "failed" if seam_error > 1e-8 else "passed",
            seam_error,
            1e-8,
            "Periodic reference is not exactly constant Dirichlet; legacy protocol retained.",
        )
    )
    checks.append(
        Check("learned_model", "not run", detail="Numerical protocol audit; no new NN.")
    )
    # Genuine independent datasets, with differing endpoint counts kept separate.
    for m, arrays in zip(metrics, fields, strict=True):
        np.savez_compressed(out / (m["id"] + ".npz"), **arrays)
    np.savez_compressed(
        out / "legacy.npz",
        task_x=x,
        task_t=task._ref_t,
        task_u=task._ref_u,
        task_independent=alt.y.T,
        dataset_x=ds["x"],
        dataset_t=ds["t"],
        dataset_u=ds["u"],
        dataset_independent=up,
        cross_x=xc,
        cross_t=tc,
        cross_u=uc,
        cross_independent=independently,
    )
    report = {
        "cases": metrics,
        "time_alignment_error": time_error,
        "dataset_error": dataset_error,
        "crossframework_error": cross_error,
        "crossframework_seam_mismatch": seam_error,
        "verification": Report("evaluation", checks).to_dict(),
        "status": "REJECT" if any(c.status == "failed" for c in checks) else "REVIEW",
        "scope": "Dimensionless numerical benchmark only; no new neural model or physical validation.",
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    for a, field, label in zip(
        ax, fields[8:10], ("Dirichlet", "Periodic"), strict=True
    ):
        im = a.pcolormesh(
            field["x"], field["t"], field["reference"], vmin=-1, vmax=1, cmap="coolwarm"
        )
        a.set(title=label, xlabel="x (dimensionless)", ylabel="t (dimensionless)")
    fig.colorbar(im, ax=ax, label="u (dimensionless)")
    fig.savefig(out / "fields.png", dpi=150)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("cases", "verification")},
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
