"""Reproduce the FokasNets paper (Georgiou, Shukla, Fokas & Karniadakis, arXiv:2611.33549) on its elliptic square
example, with the protocol frozen in TARGETS.md.

    python examples/reproductions/fokasnets_georgiou2026/run_fokasnets.py --smoke      # minutes, 1 seed
    python examples/reproductions/fokasnets_georgiou2026/run_fokasnets.py              # the committed budget
    python examples/reproductions/fokasnets_georgiou2026/run_fokasnets.py --report     # RESULTS.md + manifest
    python examples/reproductions/fokasnets_georgiou2026/run_fokasnets.py --construction-check

Three models (standard PINN, lifted PINN, Fokas-PINN) trained under the same network, collocation, optimizer and
budget, as Sec. 6.1 of the paper fixes, on `-Delta u + u^3 = F` with the mixed partition `M_sq` and the
manufactured solution of eq. (102). Every number in RESULTS.md is measured by this script; the paper's numbers are
the frozen targets of TARGETS.md.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import pinneapple_lab  # noqa: E402
from pinneapple_analysis.reproduction import status  # noqa: E402
from pinneapple_physics.fokasnets import SQUARE_CASES, SquareConstruction, SquareGlobalRelation  # noqa: E402
from pinneapple_physics.fokasnets.neural import (  # noqa: E402
    FokasPINN,
    LiftedPINN,
    TrainBudget,
    VanillaPINN,
    evaluate,
    train_model,
)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
METHODS = (VanillaPINN, LiftedPINN, FokasPINN)
METRICS = ("E_test", "E_interior", "E_dirichlet", "E_neumann", "E_missed")

# Table 1 (p. 29), row `-Delta u + u^3 = F`, M_sq, u* = S: (paper value per metric)
PAPER = {
    "PINN": {"E_test": 1.6e-8, "E_interior": 1.1e-8, "E_dirichlet": 4.2e-8, "E_neumann": 2.6e-8, "E_missed": 2.3e-8},
    "lifted PINN": {"E_test": 2.8e-9, "E_interior": 2.5e-9, "E_dirichlet": 3.1e-16, "E_neumann": 1.1e-7,
                    "E_missed": 7.9e-9},
    "Fokas-PINN": {"E_test": 2.4e-10, "E_interior": 2.5e-10, "E_dirichlet": 3.1e-16, "E_neumann": 3.3e-9,
                   "E_missed": 2.8e-12},
}
# Table 10 (p. 42), row `square`: the accuracy floor of the construction and its condition number
PAPER_CONSTRUCTION = {"trace_error": 3.1e-12, "cond": 6.0e3, "n": 128, "m": 64}


def build(case: str = "square_cubic", *, n_side: int = 32) -> tuple[SquareConstruction, SquareGlobalRelation]:
    construction = SquareConstruction(n_side=n_side)
    return construction, SquareGlobalRelation(construction, SQUARE_CASES[case]())


def construction_check(case: str = "square_cubic") -> dict:
    """The Table 10 row: the completion fed with the exact solution in the moments."""
    construction, gr = build(case)
    t0 = time.perf_counter()
    out = gr.trace_error_with_exact_solution()
    out["seconds"] = time.perf_counter() - t0
    out["case"] = case
    return out


def run_one(method_cls, construction, gr, *, seed: int, adam: int, quasi_newton: int, newton_steps: int):
    import torch

    torch.manual_seed(seed)
    model = method_cls(construction, gr, hidden=(32, 32), seed=seed, newton_steps=newton_steps) \
        if method_cls is FokasPINN else method_cls(construction, gr, hidden=(32, 32), seed=seed)
    budget = TrainBudget(adam_iterations=adam, quasi_newton_iterations=quasi_newton, seed=seed,
                         newton_steps=newton_steps, log_every=0)
    result = train_model(model, budget)
    metrics = evaluate(model)
    metrics.update({"method": model.method, "seed": seed, "seconds": result.seconds,
                    "iterations": result.iterations, "final_loss": result.final["loss"]})
    metrics["u_grid"] = snapshot(model, construction).ravel().round(12).tolist()
    if hasattr(model, "trace_values"):
        metrics["trace"] = np.asarray(model.trace_values(), dtype=float).round(14).tolist()
    return model, metrics


def snapshot(model, construction, n: int = 40) -> np.ndarray:
    """The model's field on an n x n Gauss grid, for the figures (kept in the results, not recomputed later)."""
    gx, _ = np.polynomial.legendre.leggauss(n)
    xi = 0.5 * (gx + 1.0)
    X, Y = np.meshgrid(xi, xi, indexing="xy")
    return np.asarray(model.values(X.ravel(), Y.ravel()), dtype=float).reshape(n, n)


def part_runs(args) -> dict:
    construction, gr = build(args.case)
    out = {"case": args.case, "adam": args.adam, "quasi_newton": args.quasi_newton, "seeds": args.seeds,
           "construction": construction_check(args.case), "runs": {}}
    for name, cls in ((c.method, c) for c in METHODS):
        rows = []
        for seed in args.seeds:
            t0 = time.perf_counter()
            _, metrics = run_one(cls, construction, gr, seed=seed, adam=args.adam,
                                 quasi_newton=args.quasi_newton, newton_steps=args.newton_steps)
            rows.append(metrics)
            print(f"  {name:12s} seed {seed}: " + "  ".join(f"{k} {metrics[k]:.2e}" for k in METRICS)
                  + f"  ({time.perf_counter() - t0:.0f} s)", flush=True)
        out["runs"][name] = rows
    _save("runs", out)
    return out


def _save(name: str, data: dict) -> None:
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, f"{name}.json"), "w") as fh:
        json.dump(data, fh, indent=1)


def _load(name: str) -> dict:
    with open(os.path.join(RESULTS, f"{name}.json")) as fh:
        return json.load(fh)


def _median(rows: list[dict], key: str) -> float:
    return float(np.median([r[key] for r in rows]))


def _verdict(ours: float, paper: float) -> str:
    return status(ours, paper)


def report() -> None:
    runs = _load("runs")
    construction, gr = build(runs["case"])
    paper_budget = runs["adam"] >= 1000 and runs["quasi_newton"] >= 10_000
    note = ""
    if not paper_budget:
        note = (" (**reduced scale**: the paper runs 1000 + 10 000, TARGETS.md deviation 1)")
    elif len(runs["seeds"]) < 5:
        note = f" ({len(runs['seeds'])} of the paper's 5 seeds, TARGETS.md deviation 1)"
    rows = ["# FokasNets reproduction: measured results", "",
            f"Generated by `run_fokasnets.py --report` from `results/runs.json`. Machine: {platform.platform()}, "
            f"Python {platform.python_version()}. Budget: {runs['adam']} Adam + {runs['quasi_newton']} "
            f"quasi-Newton iterations per model, seeds {runs['seeds']}{note}.", "",
            "Problem: `-Delta u + u^3 = F` on the unit square, mixed partition `M_sq`, `u* = S` of eq. (102).", "",
            "## The three methods against Table 1", "",
            "Median over the seeds of each method; the paper's value is the frozen target of TARGETS.md.", "",
            "| method | quantity | ours (median) | paper | verdict |", "|---|---|---|---|---|"]
    for name in runs["runs"]:
        for metric in METRICS:
            ours = _median(runs["runs"][name], metric)
            paper = PAPER[name][metric]
            rows.append(f"| {name} | `{metric}` | {ours:.3g} | {paper:.3g} | {_verdict(ours, paper)} |")
    rows += ["", "## The construction against Table 10", "",
             "The completion fed with the exact solution in the moments: the accuracy floor of the finite Global "
             "Relation (no network involved).", "",
             "| quantity | ours | paper |", "|---|---|---|",
             f"| size `n x m` | {int(runs['construction']['n'])} x {int(runs['construction']['m'])} | 128 x 64 |",
             f"| trace error from exact data | {runs['construction']['trace_error']:.3g} | 3.1e-12 |",
             f"| condition number of `Jr` at the exact solution | {runs['construction']['cond']:.3g} | 6.0e3 |",
             "", "The trace error is the number that matters, and it is "
             f"{3.1e-12 / runs['construction']['trace_error']:.0f} times smaller than the paper's. The "
             "condition number is not comparable in magnitude: it is measured here on the row-scaled system of "
             "App. B.2 at the exact solution, and the paper does not state the scaling its 6.0e3 refers to.",
             "", "## Ordering the paper claims", ""]
    medians = {name: {m: _median(runs['runs'][name], m) for m in METRICS} for name in runs["runs"]}
    claims = [
        ("Fokas-PINN is the most accurate on the completed trace", medians["Fokas-PINN"]["E_missed"]
         < min(medians["PINN"]["E_missed"], medians["lifted PINN"]["E_missed"])),
        ("Fokas-PINN is the most accurate on `E_test`", medians["Fokas-PINN"]["E_test"]
         < min(medians["PINN"]["E_test"], medians["lifted PINN"]["E_test"])),
        ("the two lifted models impose the Dirichlet data exactly",
         max(medians["lifted PINN"]["E_dirichlet"], medians["Fokas-PINN"]["E_dirichlet"]) < 1e-12),
    ]
    for label, ok in claims:
        rows.append(f"- {'**holds**' if ok else 'does not hold'}: {label}")
    ratio = {name: medians[name]["E_test"] / medians["Fokas-PINN"]["E_test"] for name in medians}
    off = [f"{m}" for m in METRICS if _verdict(medians["PINN"][m], PAPER["PINN"][m]) != "reproduced"]
    if off:
        rows += ["", f"The standard PINN is outside the factor-2 band on {', '.join('`' + m + '`' for m in off)}: it "
                     "is the baseline this reproduction is least faithful to, and the reported checkpoint is the "
                     "final iterate rather than the best validation one (TARGETS.md deviation 2)."]
    rows += ["", f"`E_test` of the Fokas-PINN against the two baselines: {ratio['PINN']:.0f}x better than the PINN "
                 f"and {ratio['lifted PINN']:.0f}x better than the lifted PINN (the paper reports up to 2-5 orders "
                 "of magnitude on the elliptic problems).", ""]
    _figure(runs, construction, gr, medians)
    rows += ["", "![errors](errors.png)", "", "![completed trace](completed_trace.png)", ""]
    with open(os.path.join(HERE, "RESULTS.md"), "w") as fh:
        fh.write("\n".join(rows))
    with pinneapple_lab.experiment(
            "examples/reproductions/fokasnets_georgiou2026",
            title="FokasNets reproduction (Georgiou, Shukla, Fokas & Karniadakis)",
            description="The elliptic square example of arXiv:2611.33549: the finite Global Relation of the Fokas "
                        "method completes the missing boundary data inside training, compared with a standard and a "
                        "lifted PINN under the same budget.",
            domain="physics-informed ML",
            methods=["Fokas-PINN", "lifted PINN", "PINN"],
            modules=["pinneapple_physics.fokasnets", "pinneapple_physics.fokasnets.neural",
                     "pinneapple_analysis.reproduction"],
            out_dir=HERE, register=False,
            links={"targets": "examples/reproductions/fokasnets_georgiou2026/TARGETS.md"}) as ex:
        plt.close("all")
        for name in runs["runs"]:
            for metric in METRICS:
                ex.log_metric(f"{name.replace(' ', '_')}_{metric}", _median(runs["runs"][name], metric), "",
                              f"median over seeds {runs['seeds']} of the relative {metric} of eqs. (97)-(98)")
            ex.check(f"{name}: reproduced E_test", _verdict(_median(runs['runs'][name], 'E_test'),
                                                          PAPER[name]['E_test']) == "reproduced",
                     kind="reference", label="reproduction")
        ex.log_metric("construction_trace_error", runs["construction"]["trace_error"], "",
                      "the completion fed with the exact solution (Table 10 row square: 3.1e-12)")
        ex.log_metric("construction_cond", runs["construction"]["cond"], "",
                      "condition number of Jr at the exact solution (Table 10 row square: 6.0e3)")
        ex.check("construction: trace error below 1e-10", runs["construction"]["trace_error"] < 1e-10,
                 kind="physics")
        for label, ok in claims:
            ex.check(f"ordering: {label}", bool(ok), kind="physics")
        ex.check("Dirichlet data exact in the two lifted models",
                 max(medians["lifted PINN"]["E_dirichlet"], medians["Fokas-PINN"]["E_dirichlet"]) < 1e-12,
                 kind="physics")
    print("\n".join(rows))


def _figure(runs, construction, gr, medians) -> None:
    gx, _ = np.polynomial.legendre.leggauss(40)
    xi = 0.5 * (gx + 1.0)
    X, Y = np.meshgrid(xi, xi, indexing="xy")
    exact = np.asarray(gr.case.exact(X.ravel(), Y.ravel())).reshape(X.shape)
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    xs = np.arange(len(METRICS))
    for i, name in enumerate(runs["runs"]):
        vals = [max(medians[name][m], 1e-17) for m in METRICS]
        axes[0].bar(xs + i * 0.26, vals, width=0.25, label=name)
    axes[0].set_yscale("log")
    axes[0].set_xticks(xs + 0.26)
    axes[0].set_xticklabels([m.replace("E_", "") for m in METRICS], fontsize=8)
    axes[0].set_ylabel("relative error (median)")
    axes[0].legend(fontsize=8)
    axes[0].set_title("three methods, same budget", fontsize=9)
    for ax, name in zip(axes[1:], runs["runs"], strict=True):
        seed_rows = [r for r in runs["runs"][name]]
        best = min(seed_rows, key=lambda r: r["E_test"])
        err = np.abs(np.asarray(best["u_grid"]).reshape(X.shape) - exact)
        mesh = ax.pcolormesh(X, Y, np.log10(np.maximum(err, 1e-16)), shading="auto", cmap="viridis")
        ax.set_title(f"{name}: log10|u - u*|, seed {best['seed']}\nE_test {best['E_test']:.2g}", fontsize=9)
        ax.set_aspect("equal")
        fig.colorbar(mesh, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "errors.png"), dpi=120)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    t = construction.nodes
    ax.plot(t, np.asarray(gr.case.exact(t, np.zeros_like(t))), "k-", lw=1, label="u* on y = 0")
    ax.plot(t, np.asarray(gr.case.exact(t, np.ones_like(t))), "k--", lw=1, label="u* on y = 1")
    for name in runs["runs"]:
        if name == "PINN":
            continue
        traces = [r["trace"] for r in runs["runs"][name] if "trace" in r]
        z = np.median(np.asarray(traces), axis=0) if traces else np.empty(0)
        if z.size:
            ax.plot(t, z[: t.size], lw=1, label=f"{name}, completed (y = 0)")
    ax.legend(fontsize=8)
    ax.set_xlabel("x")
    ax.set_title("the missing boundary data the Global Relation fills in", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "completed_trace.png"), dpi=120)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", default="square_cubic", choices=sorted(SQUARE_CASES))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--adam", type=int, default=1000)
    ap.add_argument("--quasi-newton", type=int, default=2000)
    ap.add_argument("--newton-steps", type=int, default=3)
    ap.add_argument("--smoke", action="store_true", help="one seed, 100 Adam + 50 quasi-Newton iterations")
    ap.add_argument("--report", action="store_true", help="write RESULTS.md and the experiment manifest")
    ap.add_argument("--construction-check", action="store_true", help="only the Table 10 row")
    args = ap.parse_args()
    if args.smoke:
        args.seeds, args.adam, args.quasi_newton = [0], 100, 50
    if args.construction_check:
        print(json.dumps(construction_check(args.case), indent=1, default=float))
        return
    if args.report:
        report()
        return
    part_runs(args)


if __name__ == "__main__":
    main()
