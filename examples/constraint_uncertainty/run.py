"""Uncertainty under a hard and a soft physics constraint: seven estimators, one benchmark.

A PINN with a soft boundary condition (the data are a penalty in the loss) and one with a hard boundary condition
(a distance-function ansatz makes the condition exact at every evaluation) are trained on the same manufactured
problem, with the same architecture, optimiser, collocation points and seed. On top of each, the seven uncertainty
estimators of :mod:`pinneapple_analysis.uncertainty.constrained_benchmark` are fitted on the same calibration split
and measured on the same held-out points: training cost, latency, coverage, calibration and the physics.

The script runs the 1-D case with a small budget so it stays a quick check; the 2-D case and the full budget are one
argument away (``--case poisson_2d_sine --epochs 800``) and are the numbers in ``docs/dev/UQ_RESTRICOES.md``.

Run:  python examples/constraint_uncertainty/run.py
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from pinneapple_analysis.uncertainty.constrained_benchmark import (  # noqa: E402
    BenchmarkConfig,
    plot_benchmark,
    run_benchmark,
)
from pinneapple_lab import experiment  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--case", default="poisson_1d_lift", choices=["poisson_1d_lift", "poisson_2d_sine"])
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--n-test", type=int, default=400)
    ap.add_argument("--n-boundary", type=int, default=160)
    ap.add_argument("--n-cal", type=int, default=160)
    ap.add_argument("--mc-samples", type=int, default=32)
    ap.add_argument("--max-fit-points", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    cfg = BenchmarkConfig(epochs=args.epochs, n_test=args.n_test, n_boundary=args.n_boundary, n_cal=args.n_cal,
                          mc_samples=args.mc_samples, max_fit_points=args.max_fit_points, seed=args.seed)
    out = os.path.dirname(os.path.abspath(__file__))
    figures = os.path.join(out, "figures")
    os.makedirs(figures, exist_ok=True)

    with experiment(
        "examples/constraint_uncertainty",
        title="Uncertainty under hard and soft physics constraints",
        description=("Seven uncertainty estimators (last-layer Laplace, diagonal Laplace, MC dropout, split conformal, "
                     "conformal on the PDE residual, ensembles of 3 and 5) on one PINN with a soft and one with a "
                     "hard boundary condition, scored on cost, latency, coverage, calibration and physics "
                     "violation against a manufactured exact solution."),
        domain="uncertainty quantification",
        methods=["pinneapple_analysis.uncertainty.constrained_benchmark",
                 "pinneapple_analysis.uncertainty.laplace",
                 "pinneapple_analysis.uncertainty.physics_residual",
                 "pinneapple_physics.symbolic_pde.bc.HardBC"],
        modules=["pinneapple_analysis.uncertainty", "pinneapple_physics"],
        params={"case": args.case, "epochs": cfg.epochs, "seed": cfg.seed, "alpha": cfg.alpha,
                "n_cal": cfg.n_cal, "n_test": cfg.n_test, "n_boundary": cfg.n_boundary,
                "mc_samples": cfg.mc_samples, "hidden_dim": cfg.hidden_dim, "n_layers": cfg.n_layers},
        references=["docs/dev/UQ_RESTRICOES.md"],
        # the manifest is the artifact; importing it into a Lab store is the caller's choice, and doing it by
        # default would write to whatever store this machine happens to have
        register=False,
    ) as ex:
        result = run_benchmark(case=args.case, config=cfg, progress=print)
        print()
        print(result.to_table())

        for row in result.rows:
            tag = f"{row.constraint}_{row.method}"
            ex.log_metric(f"{tag}_coverage", row.coverage, "-",
                          f"fraction of {cfg.n_test} held-out exact values inside the method's own "
                          f"{1 - cfg.alpha:.0%} interval")
            ex.log_metric(f"{tag}_mean_width", row.mean_width, "-",
                          f"mean interval width over the same {cfg.n_test} points")
            ex.log_metric(f"{tag}_ece", row.ece, "-",
                          "expected calibration error of the standardized residual, width / z(0.90) as the scale")
            ex.log_metric(f"{tag}_train_time", row.train_time_s, "s",
                          f"wall time of the {1 + row.extra_models} PINN(s) this method needs, "
                          f"{cfg.epochs} epochs each")
            ex.log_metric(f"{tag}_latency_ms_per_1k", row.latency_ms_per_1k, "ms",
                          "wall time to produce a mean and a width for 1000 points, best of three")
            ex.log_metric(f"{tag}_boundary_width_ratio", row.boundary_width_ratio, "-",
                          f"mean width on {cfg.n_boundary} boundary points divided by the mean width on the interior")

        soft = {r.method: r for r in result.by_constraint("soft")}
        hard = {r.method: r for r in result.by_constraint("hard")}
        ex.check("the hard ansatz makes the boundary condition exact",
                 value=max(r.bc_violation_max for r in result.by_constraint("hard")), max=1e-5,
                 detail="max |u - g| over the boundary points, hard-constraint model")
        ex.check("the soft penalty leaves a residual boundary error",
                 value=max(r.bc_violation_max for r in result.by_constraint("soft")), min=1e-6,
                 detail="max |u - g| over the boundary points, soft-penalty model (it must not be zero)")
        ex.check("every interval is finite and non-negative",
                 all(r.mean_width > 0 and r.mean_width == r.mean_width for r in result.rows),
                 detail="no method produced a NaN or a zero width")
        ex.check("split conformal covers within 5 points of nominal",
                 abs(soft["conformal"].coverage - (1 - cfg.alpha)) <= 0.05,
                 value=soft["conformal"].coverage, detail="measured on points the calibration never saw")
        ex.check("the hard constraint shrinks the Laplace width on the boundary",
                 hard["laplace_last_layer"].boundary_width_ratio < 0.5,
                 value=hard["laplace_last_layer"].boundary_width_ratio,
                 detail="last-layer Laplace with the ansatz factor in the design: the Jacobian vanishes where the "
                        "constraint is active")
        ex.check("conformal width ignores the constraint",
                 abs(hard["conformal"].boundary_width_ratio - 1.0) < 1e-9,
                 value=hard["conformal"].boundary_width_ratio,
                 detail="a constant-width interval cannot shrink where the model is exact by construction")

        fig = plot_benchmark(result, os.path.join(figures, f"benchmark_{args.case}.png"), nominal=1 - cfg.alpha)
        ex.add_file(fig)
        print(f"\nwrote {fig}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
