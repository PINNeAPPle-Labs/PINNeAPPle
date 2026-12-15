"""Stage 4b (optional): the fallback -- refuse to decide, solve the case, decide again.

    python examples/end_to_end/veriphysics_trust_challenge/04b_fallback.py

Model C is asked about a design no campaign run covers, and the answer comes back *unverified*: not wrong, simply
without evidence. This stage does what the pipeline is supposed to do about that -- it runs the solver on that design,
records the measurement, and asks the same contract again with the new evidence in the domain.

It is the mechanism, executed for real: the case is solved here (OpenFOAM, the same simulator), the field is sampled on
the same lattice, the model's error at that design is measured against it, and the validated domain is rebuilt with
the new evidence. What the verdict becomes is whatever the evidence says -- if the prediction fails a check against
the new reference, it stays rejected, and this stage reports that instead of hiding it.
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [HERE, ROOT]

from vp_trust import campaign, config, models, scenarios  # noqa: E402
from vp_trust.checks import battery  # noqa: E402


def _linter(case_dir: str) -> dict:
    """The physics linter on the case itself -- the wall condition and the boundary conditions it can only see there.

    Runs only when the case is on disk: the linter reads the OpenFOAM case (fields, patches, log), not the sampled
    lattice, which is why the verifying run is the one that keeps its directory.
    """
    if not os.path.isdir(case_dir):
        return {"ran": False, "reason": "the case directory was not kept"}
    try:
        from pinneapple_check import run as lint

        report = lint([case_dir])
        outcomes = [{"rule": o.rule, "passed": bool(o.passed), "severity": o.severity,
                     "subject": o.subject, "message": o.message} for o in report.outcomes]
        return {"ran": True, "errors": len(report.errors), "warnings": len(report.warnings),
                "outcomes": outcomes}
    except Exception as e:  # noqa: BLE001 - a linter that cannot run is reported, not hidden
        return {"ran": False, "reason": f"{type(e).__name__}: {e}"}


def main() -> int:
    path = os.path.join(config.RESULTS, "scenarios.json")
    with open(path) as f:
        scen = json.load(f)
    c = scen.get("C")
    if not c:
        raise SystemExit("no scenario C in results/scenarios.json: run 04_scenarios.py first")
    params = {k: float(v) for k, v in c["params"].items()}
    rid = "verify_C"
    print("solving the design model C was asked about:", params)
    rec = campaign.run_one({"id": rid, "purpose": "verification", **params}, keep=True)
    if not rec["ok"]:
        print("the verifying run failed:", rec["message"])
        out = {"requested": params, "solved": False, "message": rec["message"], "decision_before": c,
               "decision_after": None}
        with open(os.path.join(config.RESULTS, "fallback.json"), "w") as f:
            json.dump(out, f, indent=1, default=float)
        return 0

    ds = models.build_dataset(include_verification=True)
    with open(os.path.join(config.RESULTS, "models.json")) as f:
        mj = json.load(f)
    pipe = models.load_pipeline("A")
    pred = pipe.query(params, rid="C", inside=models.body_mask(ds, params))
    ref = models.reference_case(ds, rid)
    checks = {ch.name: ch for ch in battery(pred, ref)}
    loo = dict(mj["loo"])
    loo[rid] = {"cd_error": abs(pred.cd - ref.cd) / abs(ref.cd),
                "mass": float(checks["conservation/mass_balance"].value),
                "continuity": float(checks["conservation/continuity"].value),
                "momentum": float(checks["physics/momentum_balance"].value),
                "field": float(checks["validation/reference_field"].value),
                "params": params}
    domain = scenarios.build_domain(ds, loo, mj["domain_rule"])
    after = scenarios.decide(pred, ref, domain, rec["meta"], label="model A, after the verifying run")
    after["design_id"] = rid
    print("before:", c["state"], "->", c["reason"])
    print("after: ", after["state"], "->", after["reason"])
    out = {"requested": params, "solved": True, "reference_id": rid, "cost_s": rec["cost_s"],
           "CD_reference": ref.cd, "CD_model": pred.cd,
           "decision_before": c, "decision_after": after,
           "domain_before": c["domain"], "domain_after": after["domain"],
           "case": os.path.join(config.RUNS, "cases", rid),
           "linter": _linter(os.path.join(config.RUNS, "cases", rid))}
    with open(os.path.join(config.RESULTS, "fallback.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
