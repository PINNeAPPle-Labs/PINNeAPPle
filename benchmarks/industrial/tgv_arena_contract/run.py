"""Cross-check the original dimensionless Arena Taylor–Green protocol.

This is a reference audit, not a new model benchmark or physical simulation.
Reuse the numerical operators from preset #63 at the distinct original
Arena viscosity and coordinate phase; do not train its existing model again.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import solve_ivp

from pinneapple_simulation.numerical_solvers.academic_periodic_taylor_green import (
    dx,
    dy,
    jacobian,
    lap,
    poisson,
    velocity_pressure,
)
from pinneapple_tools.benchmark_suite.benchmark import BenchmarkConfig
from pinneapple_tools.benchmark_suite.tasks.navier_stokes_tgv_2d import (
    NavierStokesTGV2DTask,
)
from pinneapple_veriphysics.verify import Check, Report


class Exact(torch.nn.Module):
    """Independent manufactured solution, not fitted weights."""

    def __init__(self, nu):
        super().__init__()
        self.nu = nu

    def forward(self, q):
        x, y, t = q.unbind(-1)
        d = torch.exp(-2 * self.nu * t)
        return torch.stack(
            (
                -torch.cos(x) * torch.sin(y) * d,
                torch.sin(x) * torch.cos(y) * d,
                -(torch.cos(2 * x) + torch.cos(2 * y)) * d**2 / 4,
            ),
            dim=-1,
        )


def relative(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def integrate(n, nu=0.01):
    """Actual adaptive DOP853 vorticity integration on periodic FD grid."""
    h = 2 * np.pi / n
    axis = np.arange(n) * h
    x, y = np.meshgrid(axis, axis)
    omega0 = 2 * np.cos(x) * np.cos(y)
    times = np.linspace(0.0, 1.0, 21)

    def rhs(_, flat):
        w = flat.reshape(n, n)
        psi = poisson(-w, h)
        return (jacobian(psi, w, h) + nu * lap(w, h)).ravel()

    sol = solve_ivp(
        rhs,
        (0, 1),
        omega0.ravel(),
        t_eval=times,
        method="DOP853",
        rtol=1e-11,
        atol=1e-13,
    )
    if not sol.success or len(sol.t) != len(times):
        raise RuntimeError(sol.message)
    w = sol.y.T.reshape(-1, n, n)
    uvp = np.array([velocity_pressure(a, h)[1:] for a in w])
    task = NavierStokesTGV2DTask(nu)
    exact = np.array([task.exact_uvp(x, y, t) for t in times])
    lam = -8 * np.sin(np.pi / n) ** 2 / h**2
    semidiscrete = np.exp(nu * lam * times[:, None, None]) * omega0
    divergence = max(float(np.max(np.abs(dx(a[0], h) + dy(a[1], h)))) for a in uvp)
    p_res = []
    for u, v, p in uvp:
        q = -(dx(u, h) ** 2 + 2 * dy(u, h) * dx(v, h) + dy(v, h) ** 2)
        q -= q.mean()
        p_res.append(relative(lap(p, h), q))
    en = np.mean(w * w, axis=(1, 2)) / 2
    ke = np.mean(uvp[:, 0] ** 2 + uvp[:, 1] ** 2, axis=(1, 2)) / 2
    metrics = {
        "n": n,
        "nu": nu,
        "velocity_l2": relative(uvp[:, :2], exact[:, :2]),
        "pressure_l2": relative(uvp[:, 2], exact[:, 2]),
        "semidiscrete_l2": relative(w, semidiscrete),
        "divergence": divergence,
        "pressure_poisson_l2": max(p_res),
        "circulation": float(np.max(abs(w.mean(axis=(1, 2))))),
        "gauge": float(np.max(abs(uvp[:, 2].mean(axis=(1, 2))))),
        "enstrophy_growth": float(max(0, np.max(np.diff(en)))),
        "kinetic_growth": float(max(0, np.max(np.diff(ke)))),
        "kinetic_decay_error": float(abs(ke[-1] / ke[0] - np.exp(-4 * nu))),
        "rhs_evaluations": int(sol.nfev),
    }
    arrays = {
        "x": x,
        "y": y,
        "t": times,
        "omega": w,
        "uvp": uvp,
        "exact_uvp": exact,
        "semidiscrete_omega": semidiscrete,
        "enstrophy": en,
        "kinetic_energy": ke,
    }
    return metrics, arrays


def time_study():
    """Independent first-order Euler time convergence at fixed coarse grid.

    The reference is the exact semidiscrete mode, so spatial error is not
    confused with temporal convergence. This does not validate RK4 anew.
    """
    n = 8
    nu = 0.01
    h = 2 * np.pi / n
    x, y = np.meshgrid(np.arange(n) * h, np.arange(n) * h)
    w0 = 2 * np.cos(x) * np.cos(y)
    lam = -8 * np.sin(np.pi / n) ** 2 / h**2
    target = w0 * np.exp(nu * lam)
    rows = []
    for steps in (4, 8, 16, 32):
        w = w0.copy()
        for _ in range(steps):
            w += (jacobian(poisson(-w, h), w, h) + nu * lap(w, h)) / steps
        rows.append({"steps": steps, "error": relative(w, target)})
    return rows


def original_protocol():
    task = NavierStokesTGV2DTask()
    cfg = BenchmarkConfig()
    # Preserve exact _train_benchmark default seed, counts and API.
    xc = task.sample_collocation(cfg.n_col, cfg.seed)
    xb, yb = task.sample_boundary(cfg.n_bc, cfg.seed)
    xi, yi = task.sample_ic(cfg.n_ic, cfg.seed)
    xe, ye = task.eval_grid(5000)  # original overridden evaluate()
    extra = task.sample_collocation(1200, 20261225)
    model = Exact(task.nu)
    with torch.no_grad():
        pred = model(torch.tensor(xe, dtype=torch.float64)).numpy()
        pred_b = model(torch.tensor(xb, dtype=torch.float64)).numpy()
        pred_i = model(torch.tensor(xi, dtype=torch.float64)).numpy()
    res = task.pde_residual(
        model, torch.tensor(extra, dtype=torch.float64, requires_grad=True)
    ).item()
    # Exact coordinate tuple intersection does not mean independent realizations.
    train = {tuple(row) for row in np.concatenate((xc, xb, xi))}
    overlap = sum(tuple(row) in train for row in xe)
    extra_overlap = sum(tuple(row) in train for row in extra)
    # Same geometric x sequence is reused by IC and collocation under original seed.
    reused_x = float(np.mean(xc[: len(xi), 0] == xi[:, 0]))
    metrics = {
        "seed": cfg.seed,
        "collocation_count": len(xc),
        "bc_count": len(xb),
        "ic_count": len(xi),
        "eval_count": len(xe),
        "extra_seed": 20261225,
        "extra_count": len(extra),
        "exact_eval_relative": relative(pred, ye),
        "boundary_relative": relative(pred_b, yb),
        "ic_relative": relative(pred_i, yi),
        "autograd_pde_loss": res,
        "eval_exact_tuple_overlap": overlap,
        "extra_exact_tuple_overlap": extra_overlap,
        "reused_ic_x_fraction": reused_x,
        "original_group_holdout": False,
    }
    return metrics, {
        "X_col": xc,
        "X_bc": xb,
        "Y_bc": yb,
        "X_ic": xi,
        "Y_ic": yi,
        "X_eval": xe,
        "Y_eval": ye,
        "X_extra": extra,
        "independent_eval": pred,
    }


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    checks = []
    for n in (8, 16, 32, 64):
        m, a = integrate(n)
        rows.append(m)
        np.savez_compressed(out / f"native_n{n}.npz", **a)
        for key, lim in (
            ("velocity_l2", 0.02),
            ("pressure_l2", 0.02),
            ("semidiscrete_l2", 1e-8),
            ("divergence", 1e-10),
            ("pressure_poisson_l2", 1e-10),
            ("circulation", 1e-10),
            ("gauge", 1e-10),
            ("enstrophy_growth", 1e-12),
            ("kinetic_growth", 1e-12),
            ("kinetic_decay_error", 0.01),
        ):
            checks.append(
                Check(
                    f"n{n}.{key}", "passed" if m[key] <= lim else "failed", m[key], lim
                )
            )
    orders = {
        key: float(np.log2(rows[-2][key] / rows[-1][key]))
        for key in ("velocity_l2", "pressure_l2")
    }
    temporal = time_study()
    temporal_order = float(np.log2(temporal[-2]["error"] / temporal[-1]["error"]))
    for k, v in list(orders.items()) + [("euler_temporal", temporal_order)]:
        limit = 0.85 if k == "euler_temporal" else 1.8
        checks.append(
            Check(k + ".order", "passed" if v >= limit else "failed", v, limit)
        )
    protocol, pdata = original_protocol()
    np.savez_compressed(out / "original_protocol.npz", **pdata)
    for key, lim in (
        ("exact_eval_relative", 1e-6),
        ("boundary_relative", 1e-6),
        ("ic_relative", 1e-6),
        ("autograd_pde_loss", 1e-15),
        ("eval_exact_tuple_overlap", 0),
        ("extra_exact_tuple_overlap", 0),
    ):
        checks.append(
            Check(
                "protocol." + key,
                "passed" if protocol[key] <= lim else "failed",
                protocol[key],
                lim,
            )
        )
    checks.append(
        Check(
            "learned_model",
            "not run",
            detail="Existing #63 model retained; no duplicate fit.",
        )
    )
    checks.append(
        Check(
            "group_holdout",
            "not run",
            detail="Original deterministic pointwise protocol; no new design holdout.",
        )
    )
    report = {
        "case": "arena:ns_tgv_2d",
        "scope": "dimensionless mathematical, single periodic mode",
        "prior": "#3910 (phase translated and distinct parameterized campaign; no model reused)",
        "native": rows,
        "spatial_orders": orders,
        "temporal": temporal,
        "temporal_order": temporal_order,
        "original_protocol": protocol,
        "verification": Report("evaluation", checks).to_dict(),
        "status": "REJECT" if any(c.status == "failed" for c in checks) else "REVIEW",
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(10, 3), constrained_layout=True)
    for i, (axis, label) in enumerate(zip(ax, ("u", "v", "p"), strict=True)):
        im = axis.pcolormesh(a["x"], a["y"], a["uvp"][-1, i], cmap="coolwarm")
        axis.set(
            xlabel="x", ylabel="y", title=label + " (dimensionless)", aspect="equal"
        )
        fig.colorbar(im, ax=axis)
    fig.savefig(out / "native_fields.png", dpi=150)
    print(
        json.dumps({k: v for k, v in report.items() if k != "verification"}, indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
