"""Cross-protocol audit of the exact dimensionless Kovasznay classroom solution.

No CFD device, solver timing, learned model or industrial verification claim.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

RE_GROUPS = (20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80)


def exact_callable(re):
    import torch

    # Rationalized root is independently evaluated, unlike legacy subtraction.
    k = 2 * math.pi
    lam = -2 * k * k / (re + math.sqrt(re * re + 4 * k * k))

    def field(xy):
        x, y = xy.unbind(1)
        a = torch.exp(lam * x)
        return torch.stack(
            [
                1 - a * torch.cos(k * y),
                lam / k * a * torch.sin(k * y),
                (1 - a.square()) / 2,
            ],
            dim=1,
        )

    return field


def independent_fd(data):
    """Centered finite differences on sampled analytical data, not a PDE solver."""
    x, y = data["x"], data["y"]
    u, v, p = (data[k] for k in ("u", "v", "p"))
    dx, dy = x[1] - x[0], y[1] - y[0]

    def d1(f, axis):
        return (
            (f[2:, 1:-1] - f[:-2, 1:-1]) / (2 * dx)
            if axis == 0
            else (f[1:-1, 2:] - f[1:-1, :-2]) / (2 * dy)
        )

    def lap(f):
        c = f[1:-1, 1:-1]
        return (f[2:, 1:-1] - 2 * c + f[:-2, 1:-1]) / dx**2 + (
            f[1:-1, 2:] - 2 * c + f[1:-1, :-2]
        ) / dy**2

    a, b = u[1:-1, 1:-1], v[1:-1, 1:-1]
    r = np.stack(
        [
            a * d1(u, 0) + b * d1(u, 1) + d1(p, 0) - lap(u) / data["Re"],
            a * d1(v, 0) + b * d1(v, 1) + d1(p, 1) - lap(v) / data["Re"],
            d1(u, 0) + d1(v, 1),
        ]
    )
    flux = np.trapz(u[-1, :] - u[0, :], y) + np.trapz(v[:, -1] - v[:, 0], x)
    return float(np.sqrt(np.mean(r**2))), float(abs(flux))


def audit(re, out=None):
    import torch

    from pinneapple_analysis.validation.pinn import kovasznay, validate_pinn
    from pinneapple_arena.dataset_problems import _kovasznay_residual
    from pinneapple_arena.problems import KovasznayNS
    from pinneapple_data.datasets import load_dataset

    field = exact_callable(re)
    problem = kovasznay(re)
    d = load_dataset("kovasznay_ns", N=65, Re=re)
    x, y = np.meshgrid(d["x"], d["y"], indexing="ij")
    X = np.column_stack([x.ravel(), y.ravel()])
    Y = np.column_stack([d[k].ravel() for k in ("u", "v", "p")])
    Z = field(torch.tensor(X, dtype=torch.float64)).numpy()
    p = KovasznayNS().analytical(X[:, 0], X[:, 1], re=re)
    arena = np.column_stack([p[k] for k in ("u", "v", "p")])
    Xb, Yb = problem.boundary(128, np.random.default_rng(187))
    # Explicit gauge: the validator prescribes velocity only; arena uses three labels.
    if not (np.isnan(Yb[:, 2]).all() and tuple(problem.gauge) == (2,)):
        raise ValueError("validation pressure boundary/gauge contract changed")
    xb = torch.tensor(Xb, dtype=torch.float64)
    xi = torch.tensor(X[::31], dtype=torch.float64)
    labels = field(xb).detach()
    rd, bd = _kovasznay_residual(re)(field, xi, xb, labels)
    ra, ba = KovasznayNS().pinn_residuals(field, xi, xb, labels, re=re)
    vp = validate_pinn(field, problem, n_points=256, grid=(33, 33), seed=187)
    levels = []
    for n in (33, 65, 129):
        sampled = load_dataset("kovasznay_ns", N=n, Re=re)
        fd, flux = independent_fd(sampled)
        levels.append({"n": n, "fd_rms": fd, "net_flux": flux})
    row = {
        "Re": re,
        "dataset_error": float(np.max(abs(Y - Z))),
        "arena_error": float(np.max(abs(arena - Z))),
        "validation_exact_error": float(np.max(abs(problem.exact(X) - Z))),
        "velocity_boundary_error": float(
            np.max(abs(field(torch.tensor(Xb)).numpy()[:, :2] - Yb[:, :2]))
        ),
        "dataset_pde_mse": float(rd.detach()),
        "dataset_bc_mse": float(bd.detach()),
        "arena_pde_mse": float(ra.detach()),
        "arena_bc_mse": float(ba.detach()),
        "fd_levels": levels,
        "vp_checks": vp.checks,
    }
    if out is not None:
        np.savez_compressed(
            out / f"case_{re}.npz",
            x=d["x"],
            y=d["y"],
            u=d["u"],
            v=d["v"],
            p=d["p"],
            Re=d["Re"],
            boundary_x=Xb,
            boundary_target=Yb,
        )
        (out / f"case_{re}.json").write_text(json.dumps(row, indent=2))
    return row


def campaign(out):
    from pinneapple_veriphysics.surrogate_gates import (
        SurrogateGateReport,
        SurrogateGateResult,
    )

    out.mkdir(parents=True, exist_ok=False)
    report = SurrogateGateReport(
        model="exact analytical callable, no learned model",
        bundle_id="kovasznay_protocol_audit",
        field="dimensionless steady mathematical field",
    )

    def gate(name, value, threshold):
        report.results.append(
            SurrogateGateResult(
                name, bool(value <= threshold), float(value), float(threshold)
            )
        )

    rows = []
    for re in RE_GROUPS:
        row = audit(re, out)
        rows.append(row)
        for name in (
            "dataset_error",
            "arena_error",
            "validation_exact_error",
            "velocity_boundary_error",
        ):
            gate(f"{re}.{name}", row[name], 1e-12)
        for name in (
            "dataset_pde_mse",
            "dataset_bc_mse",
            "arena_pde_mse",
            "arena_bc_mse",
        ):
            gate(f"{re}.{name}", row[name], 1e-20)
        levels = row["fd_levels"]
        gate(f"{re}.flux", max(v["net_flux"] for v in levels), 1e-12)
        gate(
            f"{re}.fd_ratio",
            max(levels[i + 1]["fd_rms"] / levels[i]["fd_rms"] for i in (0, 1)),
            0.35,
        )
        for v in row["vp_checks"]:
            report.results.append(
                SurrogateGateResult(
                    f"{re}.{v['id']}",
                    {"pass": True, "fail": False, "not-applicable": None}[v["status"]],
                    detail=v["summary"],
                )
            )
    report.results.append(
        SurrogateGateResult(
            "learned_model", None, detail="Analytical callable only; no training"
        )
    )
    report.results.append(
        SurrogateGateResult(
            "experiment", None, detail="Mathematical manufactured solution only"
        )
    )
    (out / "report.json").write_text(
        json.dumps(
            {
                "status": "REJECT" if report.failed else "REVIEW",
                "gates": [r.to_dict() for r in report.results],
                "rows": rows,
                "training": None,
            },
            indent=2,
        )
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for row in rows:
        ax.loglog(
            [v["n"] - 1 for v in row["fd_levels"]],
            [v["fd_rms"] for v in row["fd_levels"]],
            "o-",
            lw=0.8,
            label=str(row["Re"]),
        )
    ax.set(
        xlabel="Grid intervals",
        ylabel="Centered FD residual RMS",
        title="Kovasznay analytical cross-protocol audit",
    )
    ax.legend(ncol=4, fontsize=7, title="Re (dimensionless)")
    fig.savefig(out / "convergence.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    campaign(Path(sys.argv[1]))
