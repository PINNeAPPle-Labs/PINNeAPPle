"""Stage 4: the three decisions, and the fault campaign that measures what the checks can see.

    python examples/end_to_end/veriphysics_trust_challenge/04_scenarios.py

* **A** -- model A on the held-out design where its answer agrees with the reference: the prediction the evidence
  supports.
* **B** -- model B on the same design: the model trained before the separated-slant band was measured. Same geometry,
  same conditions, same camera. The question the film asks is which of the two to trust.
* **C** -- model A on a design inside the declared envelope but with no measured company: the evidence does not reach
  it, and the answer is *unverified* unless a physical check actually fails.

Then every perturbation of A's own good answer -- scaled velocity, biased pressure, filled wake, noise, blur -- through
the same battery, at five intensities, to measure what each check family can and cannot see.

Writes ``results/scenarios.json`` and ``results/faults.json``.
"""
from __future__ import annotations

import itertools
import json
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [HERE, ROOT]

import numpy as np  # noqa: E402
from vp_trust import campaign, config, models, scenarios  # noqa: E402
from vp_trust.checks import FieldCase  # noqa: E402


def load_pipe(name: str):
    with open(os.path.join(config.RUNS, "models", f"{name}.pkl"), "rb") as f:
        return pickle.load(f)


def ref_case(ds, rid: str) -> tuple[FieldCase, dict]:
    rec = {r.id: r for r in campaign.records()}[rid]
    return models.reference_case(ds, rid), rec.meta


def pick_query(models_json: dict) -> str:
    """The held-out design where A is good and B is not: the one the comparison is about.

    Restricted to designs strictly inside the declared box, because a design on a face of the box cannot be bracketed
    by measured designs in that coordinate, and the validated domain is deliberately conservative about that.
    """
    space = config.load()["design_space"]
    tol = config.tolerance("reference_agreement_cd")
    held = {**models_json.get("val", {}), **models_json.get("test", {})}
    scored = []
    for rid, v in held.items():
        p = v["A"]["params"]
        interior = all(space[k][0] < p[k] < space[k][1] for k in models.INPUTS)
        scored.append((rid, v["A"]["cd_error"], v["B"]["cd_error"], interior))
    # the comparison the film is about: A well inside its tolerance and B outside it, on a design neither model saw
    crisp = [s for s in scored if s[3] and s[1] <= tol and s[2] > tol]
    if crisp:
        return max(crisp, key=lambda t: t[2] - t[1])[0]
    good = [s for s in scored if s[1] <= tol and s[3]]
    if good:
        return max(good, key=lambda t: t[2])[0]
    inside = [s for s in scored if s[3]] or scored
    return min(inside, key=lambda t: t[1])[0]


def pick_unverified(models_json: dict, pipe, ds) -> tuple[dict[str, float], dict]:
    """A design inside the declared box with no measured company, chosen by geometry, not by verdict.

    The candidates are the eight corners and twelve edge midpoints of the declared design box. Each is predicted and
    run through every check that needs no reference, and the one kept is the candidate furthest from every measured
    design *among those whose prediction violates nothing we can test without one*. That restriction is the point of
    scenario C: a design where an internal check already fails is a REJECT, not an absence of evidence, and mixing
    the two is exactly the confusion the challenge is about. What was rejected on internal grounds is recorded.
    """
    from vp_trust import scenarios as S

    space = config.load()["design_space"]
    lo = np.array([space[k][0] for k in models.INPUTS])
    hi = np.array([space[k][1] for k in models.INPUTS])
    corners = np.array(list(itertools.product(*zip(lo, hi, strict=True))))
    mids = np.array([0.5 * (corners[i] + corners[j]) for i in range(8) for j in range(i + 1, 8)
                     if int(np.sum(corners[i] != corners[j])) == 1])
    cand = np.vstack([corners, mids])
    measured = np.array([[v["params"][k] for k in models.INPUTS] for v in models_json["loo"].values()])
    unit = (cand - lo) / (hi - lo)
    mu = (measured - lo) / (hi - lo)
    d = np.min(np.linalg.norm(unit[:, None, :] - mu[None, :, :], axis=-1), axis=1)
    kept, dropped = [], []
    for point, dist in zip(cand, d, strict=True):
        params = {k: float(v) for k, v in zip(models.INPUTS, point, strict=True)}
        pred = pipe.query(params, rid="C", inside=models.body_mask(ds, params))
        checks = S.battery(pred, None)
        failed = [c.name for c in checks if c.status == "fail"]
        (dropped if failed else kept).append({"params": params, "distance": float(dist), "failed": failed})
    pool = kept or dropped
    best = max(pool, key=lambda c: c["distance"])
    return best["params"], {"candidates": len(cand), "kept": kept, "dropped": dropped, "chosen": best["params"]}


def main() -> int:
    ds = models.build_dataset()
    with open(os.path.join(config.RESULTS, "models.json")) as f:
        models_json = json.load(f)
    pipe_a, pipe_b = load_pipe("A"), load_pipe("B")
    loo = models_json["loo"]
    rule = models_json["domain_rule"]
    domain = scenarios.build_domain(ds, loo, rule)

    rid = pick_query(models_json)
    ref, ref_meta = ref_case(ds, rid)
    a = pipe_a.query(ref.params, rid="A", inside=ref.inside)
    b = pipe_b.query(ref.params, rid="B", inside=ref.inside)
    c_params, c_choice = pick_unverified(models_json, pipe_a, ds)
    c = pipe_a.query(c_params, rid="C", inside=models.body_mask(ds, c_params))

    out = {
        "A": scenarios.decide(a, ref, domain, ref_meta, label=f"POD-GP on every design, at {rid}"),
        "B": scenarios.decide(b, ref, domain, ref_meta, label=f"POD-GP trained before the separated band, at {rid}"),
        "C": scenarios.decide(c, None, domain, None, label="POD-GP asked about a design with no measured company"),
    }
    out["A"]["design_id"] = out["B"]["design_id"] = rid
    out["A"]["evidence_model"] = "A"
    out["B"]["evidence_model"] = "B"
    out["C"]["evidence_model"] = "A"
    out["C"]["design_id"] = "unmeasured"
    for k in ("A", "B", "C"):
        print(k, out[k]["state"], "-", out[k]["reason"])

    faults = scenarios.fault_campaign(a, ref, other=b)
    print("clean accepted:", faults["clean_acceptance"],
          "| detection:", {k: round(v["detection_rate"], 2) for k, v in faults["summary"].items()})
    out["_faults"] = faults
    out["_unverified_choice"] = c_choice
    os.makedirs(config.RESULTS, exist_ok=True)
    with open(os.path.join(config.RESULTS, "faults.json"), "w") as f:
        json.dump(faults, f, indent=1, default=float)
    with open(os.path.join(config.RESULTS, "unverified_choice.json"), "w") as f:
        json.dump(c_choice, f, indent=1, default=float)
    with open(os.path.join(config.RESULTS, "scenarios.json"), "w") as f:
        json.dump({k: v for k, v in out.items() if not k.startswith("_")}, f, indent=1, default=float)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
