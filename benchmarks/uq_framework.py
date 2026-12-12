"""Calibration, coverage, cost and the reliability of the verdict of the unified UQ framework, measured on three
model families: a PINN, a neural operator and a tabular surrogate.

What is measured, and on what
-----------------------------
Each family trains or builds a model, splits its reference data three ways (calibration / evaluation / reference
inputs for the applicability domain), fits the methods of
:mod:`pinneapple_analysis.uncertainty.framework` and records, per method:

* **calibration** -- expected calibration error of the standardised residuals, the mean ``|z|`` (0.798 when Gaussian
  and calibrated), the Gaussian NLL;
* **coverage** -- the empirical coverage of the interval at the nominal level, per element and per case, with its
  exact one-sided binomial lower bound (the number the verdict compares with the requirement), plus the coverage
  across a curve of levels;
* **cost** -- the model calls counted by a forward hook, the case evaluations, and the wall time per case;
* **reliability** -- the rank correlation between the width and the error (does the bar track the mistake?), the
  width-to-error ratio, and, when the evaluation set carries cases outside the reference domain, the gate's recall,
  false-positive rate and rank AUROC against those labels;
* **the verdict and its faithfulness** -- a controlled experiment on the same predictions: the width is scaled by
  0.25 (over-confident), 1 (as fitted) and 4 (under-confident) and the framework's acceptance is applied to each. A
  decision layer that accepts an interval 4x too narrow is not measuring anything, and the accept/reject pattern per
  scale is what shows it.

Families
--------
``pinn``
    ``burgers_1d`` (the viscous Burgers equation from a sine initial condition) trained with ``pp.solve`` at three
    seeds: the ensemble, MC dropout of the trained networks and split conformal on one of them, plus the ensemble
    with its width recalibrated. Reference values come from the preset's own finite-difference solve, so the
    comparison is against an answer independent of the network.
``operator``
    ``FNO2d`` on the Darcy flow of Li et al. (2021), at 16x16 and a reduced budget, three members; the evaluation set
    includes coefficient fields drawn with a different correlation length, labelled as outside the reference domain,
    so the applicability gate is measured against truth and the reference solution exists for every one of them.
``surrogate``
    A 1-D heteroscedastic regression (known mean and known noise), a five-member ensemble, MC dropout and a variance
    head -- the family where aleatoric and epistemic can both be checked against the noise they were generated with;
    the evaluation set includes points outside the training range, labelled.

Results go to ``benchmarks/_out/uq_framework.json``. This is a reduced CPU budget on purpose: the subject is the
framework's measurement, not the accuracy of the models.

    python -m benchmarks.uq_framework            # about 5 minutes on 4 cores
    python -m benchmarks.uq_framework --quick    # about 2 minutes, smaller budgets
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pinneapple_analysis.uncertainty.framework import UQAcceptance, UQFramework
from pinneapple_analysis.uncertainty.recalibration import VarianceScaling
from pinneapple_veriphysics.uncertainty_gate import gate_from_assessment

OUT = Path(__file__).resolve().parent / "_out" / "uq_framework.json"
LEVEL = 0.9
#: The acceptance every family is judged by: the exact bound of the coverage must reach 0.85 at the 0.90 interval,
#: the calibration error must stay under 0.10, and the mean interval must be narrower than the spread of the
#: held-out reference values themselves (an interval as wide as the data already varies is not a prediction -- for a
#: 0.90 interval it is the requirement that the surrogate explains about 90 % of the variance). Stated once and
#: applied to every method of every family, so the rows are comparable.
ACCEPTANCE = UQAcceptance(min_coverage=0.85, max_ece=0.10, min_samples=150)
WIDTH_SCALES = (0.25, 1.0, 4.0)


def acceptance_for(y_test: np.ndarray) -> UQAcceptance:
    """``ACCEPTANCE`` with the sharpness criterion scaled to the quantity under test."""
    return UQAcceptance(min_coverage=ACCEPTANCE.min_coverage, max_ece=ACCEPTANCE.max_ece,
                        min_samples=ACCEPTANCE.min_samples, max_mean_width=2.0 * float(np.std(y_test)))


def _as_cases(a: np.ndarray) -> np.ndarray:
    """``(n,)`` predictions scored per case; ``(n, m)`` fields kept as they are."""
    a = np.asarray(a, dtype=float)
    return a.reshape(-1, 1) if a.ndim == 1 else a


# ======================================================================================================= families
def pinn_family(quick: bool) -> dict[str, Any]:
    """``burgers_1d`` trained at three seeds; reference values from the preset's own finite-difference solve."""
    import pinneapple as pp

    t0 = time.time()
    ref = pp.solve("burgers_1d", method="reference")
    rng = np.random.default_rng(11)
    X = rng.uniform(-1.0, 1.0, (900, 2))
    X[:, 1] = rng.uniform(0.0, 1.0, 900)
    y = _as_cases(np.asarray(ref.predict(X), dtype=float))
    epochs = 120 if quick else 250
    models = [pp.solve("burgers_1d", method="pinn", epochs=epochs, seed=s).model for s in (1, 2, 3)]
    return {"name": "pinn", "problem": f"burgers_1d, {epochs} epochs x 3 seeds",
            "models": models, "X_cal": X[:300], "y_cal": y[:300], "X_test": X[300:], "y_test": y[300:],
            "X_ref": X[:300],
            "methods": ("ensemble", "mc_dropout", "conformal"),
            "train_seconds": time.time() - t0}


def operator_family(quick: bool) -> dict[str, Any]:
    """FNO2d on Darcy flow, 16x16, three members, with shifted coefficient fields in the evaluation set."""
    from pinneapple_neural.architectures.neural_operators.fno import FNO2d
    from pinneapple_simulation.numerical_solvers import operator_benchmarks as ob

    t0 = time.time()
    n, n_train, n_cal, n_test, n_ood = 16, 120, 40, 40, 20
    epochs, batch = (40, 40) if quick else (100, 40)
    grf = ob.periodic_grf(n_train + n_cal + n_test, (n, n), alpha=2.0, tau=3.0, seed=7)
    a = ob.threshold_coefficient(grf)
    u = np.stack([ob.darcy_2d(c) for c in a])
    shifted = ob.threshold_coefficient(ob.periodic_grf(n_ood, (n, n), alpha=1.0, tau=5.0, seed=99))
    u_shift = np.stack([ob.darcy_2d(c) for c in shifted])
    a_all = np.concatenate([a, shifted])
    u_all = np.concatenate([u, u_shift])

    scale_a, scale_u, scale_in = a_all.mean(), u_all.std(), float(a_all.std())
    x_in = torch.tensor((a_all - scale_a) / a_all.std(), dtype=torch.float32)[:, None]
    y_all = torch.tensor(u_all / scale_u, dtype=torch.float32)[:, None]
    members = []
    for seed in (1, 2, 3):
        torch.manual_seed(seed)
        model = FNO2d(1, 1, width=8, modes1=4, modes2=4, layers=2, padding=4)
        opt = torch.optim.Adam(model.parameters(), 2e-3, weight_decay=1e-4)
        gen = torch.Generator().manual_seed(seed)
        for _ in range(epochs):
            perm = torch.randperm(n_train, generator=gen)
            for i in range(0, n_train, batch):
                b = perm[i:i + batch]
                opt.zero_grad()
                loss = ((model(x_in[b]).y - y_all[b]) ** 2).mean()
                loss.backward()
                opt.step()
        model.eval()

        def predict(X, _m=model, _sa=scale_a, _ssd=scale_in, _su=scale_u):
            with torch.no_grad():
                out = _m(torch.as_tensor((np.asarray(X, dtype=float) - _sa) / _ssd,
                                         dtype=torch.float32)[:, None])
            return np.asarray(out.y.squeeze(1), dtype=float) * _su

        members.append(predict)
    idx_cal = np.arange(n_train, n_train + n_cal)
    idx_test = np.arange(n_train + n_cal, a.shape[0])
    idx_ood = np.arange(a.shape[0], a_all.shape[0])
    return {"name": "operator", "problem": f"FNO2d Darcy {n}x{n}, {epochs} epochs x batch {batch} x 3 members",
            "models": members, "X_cal": a_all[idx_cal], "y_cal": u_all[idx_cal],
            "X_test": a_all[idx_test], "y_test": u_all[idx_test],
            "X_ood": a_all[idx_ood], "y_ood": u_all[idx_ood],
            "X_ref": a_all[:n_train], "methods": ("ensemble", "conformal"),
            "train_seconds": time.time() - t0}


def _scalar_net(seed: int, heteroscedastic: bool) -> torch.nn.Module:
    """A small MLP: two outputs (mean, log-variance) when ``heteroscedastic``, one otherwise; dropout in both."""
    torch.manual_seed(seed)
    out = 2 if heteroscedastic else 1
    return torch.nn.Sequential(torch.nn.Linear(1, 32), torch.nn.Tanh(), torch.nn.Dropout(0.1),
                               torch.nn.Linear(32, 32), torch.nn.Tanh(), torch.nn.Dropout(0.1),
                               torch.nn.Linear(32, out))


def scalar_family(quick: bool) -> dict[str, Any]:
    """1-D regression with input-dependent noise, five ensemble members and one variance head."""
    t0 = time.time()
    rng = np.random.default_rng(5)

    def mean(x):
        return np.sin(3.0 * x) + 0.3 * x

    def sigma(x):
        return 0.05 + 0.15 * np.abs(x)

    def sample(n, low=-1.0, high=1.0):
        X = rng.uniform(low, high, (n, 1))
        return X, _as_cases(mean(X) + rng.normal(0.0, 1.0, X.shape) * sigma(X))

    X_tr, y_tr = sample(400)
    X_cal, y_cal = sample(250)
    X_te, y_te = sample(250, -0.95, 0.95)
    X_ood, y_ood = sample(60, 1.05, 1.5)
    epochs = 400 if quick else 800
    xt, yt = torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32)
    members = []
    for seed in (1, 2, 3, 4, 5):
        net = _scalar_net(seed, heteroscedastic=False)
        opt = torch.optim.Adam(net.parameters(), 1e-2)
        for _ in range(epochs):
            opt.zero_grad()
            ((net(xt) - yt) ** 2).mean().backward()
            opt.step()
        net.eval()
        members.append(net)
    het = _scalar_net(9, heteroscedastic=True)
    opt = torch.optim.Adam(het.parameters(), 1e-2)
    for _ in range(epochs):
        opt.zero_grad()
        m, log_var = het(xt).split(1, dim=1)
        loss = (0.5 * (log_var + (yt - m) ** 2 / torch.exp(log_var))).mean()
        loss.backward()
        opt.step()
    het.eval()
    return {"name": "surrogate", "problem": f"heteroscedastic 1-D, {epochs} epochs x 5 members + 1 variance head",
            "models": members, "heteroscedastic": het,
            "X_cal": X_cal, "y_cal": y_cal, "X_test": X_te, "y_test": y_te,
            "X_ood": X_ood, "y_ood": y_ood,
            "X_ref": X_tr, "methods": ("ensemble", "mc_dropout", "conformal", "aleatoric"),
            "train_seconds": time.time() - t0}


# ====================================================================================================== the run
def _method_args(family: dict[str, Any], method: str) -> dict[str, Any]:
    if method == "ensemble":
        return {"members": family["models"]}
    if method == "mc_dropout":
        return {"model": family["models"][0], "n_samples": 50}
    if method == "aleatoric":
        return {"model": family["heteroscedastic"]}
    return {"model": family["models"][0]}


def evaluate_family(family: dict[str, Any]) -> dict[str, Any]:
    """Fit each method of the family, assess it on the held-out split and record the width-scale experiment."""
    # the claim under test is the one a validation makes: the coverage *inside* the domain the evidence covers, so
    # the in-domain evaluation split is what the verdict is decided on; the labelled outside cases are a second
    # measurement, of the gate that is supposed to keep them out
    X, y = family["X_test"], family["y_test"]
    acceptance = acceptance_for(y)
    rows: dict[str, Any] = {}
    specs = [(method, {}) for method in family["methods"]]
    if "ensemble" in family["methods"]:
        # the same ensemble with its width fitted to the calibration split: what recalibration buys when the
        # members agree with each other and the truth is elsewhere
        specs.append(("ensemble+var", {"recalibrate_width": "variance"}))
    for method, extra in specs:
        base = method.split("+")[0]
        fw = UQFramework.fit(method=base, X_cal=family["X_cal"], y_cal=family["y_cal"],
                             X_ref=family["X_ref"], level=LEVEL, **_method_args(family, base), **extra)
        report = fw.assess(X, y, acceptance=acceptance)
        gate = gate_from_assessment(report, subject=f"{family['name']}: {method}")
        scaled = {}
        fitted_factor = fw.recalibrator.factor if isinstance(fw.recalibrator, VarianceScaling) else 1.0
        for factor in WIDTH_SCALES:
            # the width is multiplied through the framework's own recalibration factor: the same predictions, the
            # same domain, only the claim on the width changed -- which is what a mis-calibrated model is
            recal = None if factor == 1.0 and fitted_factor == 1.0 else VarianceScaling(factor=fitted_factor * factor)
            trial = UQFramework(head=fw.head, method=f"{method} x{factor:g}", level=fw.level, domain=fw.domain,
                                recalibrator=recal)
            scaled[f"x{factor:g}"] = trial.assess(X, y, acceptance=acceptance).verdict
        ood = None
        if family.get("X_ood") is not None:
            labels = np.concatenate([np.zeros(len(X), bool), np.ones(len(family["X_ood"]), bool)])
            mixed = fw.assess(np.concatenate([X, family["X_ood"]]), np.concatenate([y, family["y_ood"]]),
                              acceptance=acceptance, ood_labels=labels)
            ood = {"share_outside": mixed.ood["share_outside"], "recall": mixed.ood["recall"],
                   "false_positive_rate": mixed.ood["false_positive_rate"], "auroc": mixed.ood["auroc"],
                   "coverage_inside": mixed.ood["coverage_inside"],
                   "coverage_outside": mixed.ood["coverage_outside"],
                   "labelled": mixed.ood["labelled"]}
        rows[method] = {"assessment": report.to_dict(),
                        "gate": {"approved": gate.approved, "status": gate.status,
                                 "evidence": gate.evidence.to_dict()},
                        "ood": ood, "width_scales": scaled, "render": report.render()}
    return {"name": family["name"], "problem": family["problem"], "acceptance": acceptance.to_dict(),
            "train_seconds": family.get("train_seconds"), "methods": rows}


def run(families: tuple[str, ...] = ("pinn", "operator", "surrogate"), quick: bool = False) -> dict[str, Any]:
    builders = {"pinn": pinn_family, "operator": operator_family, "surrogate": scalar_family}
    out: dict[str, Any] = {"schema": "pinneapple-uq-framework-benchmark/v1", "level": LEVEL,
                           "acceptance": ACCEPTANCE.to_dict(), "quick": bool(quick),
                           "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "families": []}
    for name in families:
        family = builders[name](quick)
        out["families"].append(evaluate_family(family))
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    return out


def _table(result: dict[str, Any]) -> str:
    head = (f"{'family':10} {'method':18} {'coverage':>8} {'bound':>7} {'ECE':>7} {'width':>9} "
            f"{'calls':>6} {'ms/case':>8} {'AUROC':>6}  verdict        scaled x0.25 / x1 / x4")
    lines = [head, "-" * len(head)]
    for fam in result["families"]:
        for method, row in fam["methods"].items():
            a, g = row["assessment"], row["gate"]
            o = row.get("ood") or {}
            auroc = o.get("auroc")
            pattern = " ".join(("A" if v["approved"] else "R") for v in row["width_scales"].values())
            lines.append(f"{fam['name']:10} {method:18} {a['coverage']['empirical_case']:8.3f} "
                         f"{a['coverage']['lower_bound']:7.3f} {a['calibration']['ece']:7.4f} "
                         f"{a['coverage']['mean_width']:9.4g} {a['cost']['n_calls']:6d} "
                         f"{a['cost']['ms_per_case']:8.3f} "
                         f"{('n/a' if auroc is None else f'{auroc:.3f}'):>6}  "
                         f"{'ACCEPT' if g['approved'] else 'REJECT':14} {pattern}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--quick", action="store_true", help="smaller training budgets")
    p.add_argument("--only", default="", help="comma-separated families (pinn, operator, surrogate)")
    p.add_argument("--out", default=str(OUT))
    args = p.parse_args(argv)
    families = tuple(f.strip() for f in args.only.split(",") if f.strip()) or ("pinn", "operator", "surrogate")
    t0 = time.time()
    result = run(families, quick=args.quick)
    result["wall_seconds"] = time.time() - t0
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    print(_table(result))
    print(f"\n{path} ({result['wall_seconds']:.1f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
