"""Stage 2: two models of the same flow, and what each of them got wrong on designs it never saw.

    python examples/end_to_end/veriphysics_trust_challenge/02_models.py

Builds the dataset from the local campaign, holds the six measured slant angles back as a block, fits

* **A** -- POD-GP on every training design (the model with the most evidence behind it);
* **B** -- the same machinery on the designs whose slant is at most 30 degrees, which is what the campaign looked like
  before the separated-slant band was measured;

and measures both on the held-out block and by k-fold cross-validation (the evidence the validated domain is built
from). Writes ``results/models.json`` and the fitted pipelines to ``_runs/models/``.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [HERE, ROOT]

from vp_trust import config, models, scenarios, volume  # noqa: E402
from vp_trust.checks import FieldCase, battery  # noqa: E402


def ref_case(ds, rid: str) -> FieldCase:
    return models.reference_case(ds, rid)


def evaluate(ds, pipe, ids: list[str]) -> dict[str, dict[str, float]]:
    out = {}
    for rid in ids:
        ref = ref_case(ds, rid)
        pred = pipe.query(ref.params, rid=f"{pipe.name}:{rid}", inside=ref.inside)
        checks = {c.name: c for c in battery(pred, ref)}
        out[rid] = {"cd_pred": pred.cd, "cd_ref": ref.cd, "cd_error": abs(pred.cd - ref.cd) / abs(ref.cd),
                    # an absolute difference in lift coefficient, not a relative one: CL crosses zero between the
                    # attached and the separated regime, so a relative error there measures the crossing, not the model
                    "cl_delta": abs(float(pred.cl) - float(ref.cl)),
                    "field": checks["validation/reference_field"].value,
                    "mass": checks["conservation/mass_balance"].value,
                    "continuity": checks["conservation/continuity"].value,
                    "momentum": checks["physics/momentum_balance"].value,
                    "pressure_out": checks["physics/pressure_bounds"].value,
                    "field_scalar": checks["consistency/field_against_scalars"].value,
                    "params": ref.params}
    return out


def main() -> int:
    t0 = time.perf_counter()
    ds = models.build_dataset()
    sp = models.split(ds)
    print("designs:", {k: len(v) for k, v in sp.items()})

    # the deployed models: A on every design the campaign solved (the query design always held out), B on the
    # separated-slant half of it. The accuracy numbers come from a separate fit that holds the measured sweep back, so
    # the reported error is measured on designs the fitted model never saw.
    holdout = str(config.load()["campaign"].get("holdout", ""))
    known = [i for i in ds.ids if i != holdout]
    b_min = float(config.load()["campaign"].get("model_b_min_slant_deg", 20.0))
    high = [i for i in known if float(ds.X[ds.ids.index(i), 0]) >= b_min]
    pipe_a = models.fit(ds, known, name="A", family="pod_gp", max_modes=14)
    pipe_b = models.fit(ds, high, name="B", family="pod_gp", max_modes=12)
    print(f"A trained on {len(known)} designs, B on {len(high)} (slant >= {b_min:g} deg); "
          f"{holdout} held out of both")

    cv_a = models.fit(ds, sp["train"], name="A_cv", family="pod_gp", max_modes=14)
    cv_b = models.fit(ds, [i for i in sp["train"] if float(ds.X[ds.ids.index(i), 0]) >= b_min], name="B_cv",
                      family="pod_gp", max_modes=12)
    test_a = evaluate(ds, cv_a, sp["test"])
    test_b = evaluate(ds, cv_b, sp["test"])
    # the query design is the only design neither deployed model saw: the comparison the three decisions rest on
    val_a = evaluate(ds, pipe_a, [holdout]) if holdout else {}
    val_b = evaluate(ds, pipe_b, [holdout]) if holdout else {}
    print("test CD error A:", {k: round(v["cd_error"], 3) for k, v in test_a.items()})
    print("test CD error B:", {k: round(v["cd_error"], 3) for k, v in test_b.items()})

    # what one inference costs, measured and not assumed: the field and the scalars of one design, repeated, with the
    # reference case's own body mask so the two sides of the comparison do the same work
    timing = {}
    if holdout:
        ref = ref_case(ds, holdout)
        for label, pipe in (("A", pipe_a), ("B", pipe_b)):
            pipe.query(ref.params, rid="warmup", inside=ref.inside)
            t = []
            for _ in range(9):
                t1 = time.perf_counter()
                pipe.query(ref.params, rid="timing", inside=ref.inside)
                t.append(time.perf_counter() - t1)
            t.sort()
            timing[label] = {"median_s": t[len(t) // 2], "min_s": t[0], "max_s": t[-1], "repeats": len(t),
                             "n_points": int(len(ref.U)),
                             "what": "one design: U (three components), p and cp on the lattice, "
                                     "plus CD, CL and CD_pressure"}
            print(f"inference {label}: {1e3 * timing[label]['median_s']:.1f} ms median "
                  f"({1e3 * timing[label]['min_s']:.1f}-{1e3 * timing[label]['max_s']:.1f} ms)")

    # the held-out evidence every design carries, from a model that did not see it
    loo = scenarios.leave_one_out(ds, family="pod_gp", k=6)
    rule = scenarios.domain_rule(ds, loo)
    print("domain radius", round(rule["radius"], 3), "designs with >=2 neighbours",
          rule["designs_with_two_neighbours"], "of", rule["designs"])

    os.makedirs(os.path.join(config.RUNS, "models"), exist_ok=True)
    for name, pipe in (("A", pipe_a), ("B", pipe_b)):
        with open(os.path.join(config.RUNS, "models", f"{name}.pkl"), "wb") as f:
            pickle.dump(pipe, f)

    import platform
    out = {
        "dataset": {"ids": ds.ids, "split": sp, "n_fields": int(len(volume.lattice().points)),
                    "bounds": {k: list(v) for k, v in ds.bounds.items()},
                    "train_ids": sp["train"], "model_b_min_slant_deg": b_min,
                    "deployed": {"A": pipe_a.train_ids, "B": pipe_b.train_ids}}, 
        "models": {
            "A": {"family": "pod_gp", "n_modes": pipe_a.n_modes, "fit_s": pipe_a.fit_s,
                  "train_ids": pipe_a.train_ids, "energy": 0.999, "max_modes": 14,
                  "definition": "POD-GP on every design the campaign solved except the query design"},
            "B": {"family": "pod_gp", "n_modes": pipe_b.n_modes, "fit_s": pipe_b.fit_s,
                  "train_ids": pipe_b.train_ids, "energy": 0.999, "max_modes": 12,
                  "definition": f"POD-GP on the designs with slant >= {b_min:g} deg only, query design held out"},
        },
        "test": {rid: {"A": test_a[rid], "B": test_b[rid]} for rid in sp["test"]},
        "val": {rid: {"A": val_a[rid], "B": val_b[rid]} for rid in val_a},
        "holdout": holdout,
        "loo": loo, "domain_rule": rule, "timing": timing,
        "hardware": {"platform": platform.platform(), "machine": platform.machine(), "cpu": os.cpu_count(),
                     "python": platform.python_version(), "seconds": time.perf_counter() - t0},
    }
    os.makedirs(config.RESULTS, exist_ok=True)
    with open(os.path.join(config.RESULTS, "models.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(f"done in {time.perf_counter() - t0:.0f} s -> results/models.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
